"""LLM-as-judge scoring engine for MemEvalPlatform.

Faithfully ports the prompt templates and leniency rules from
LongMemEval's ``evaluate_qa.py`` so that scores produced here are
directly comparable to the original benchmark.

Usage::

    from memeval.llm_config import load_llm_configs, create_llm_client
    from memeval.scorer import score_predictions

    configs = load_llm_configs("llm_config.yaml")
    client, model = create_llm_client(configs["judge"])
    scored = score_predictions(predictions, references, client, model)
"""

from __future__ import annotations

import logging
from typing import Any

import backoff
import openai
from openai import AzureOpenAI, OpenAI
from tqdm import tqdm

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# The six question types recognised by LongMemEval
# ---------------------------------------------------------------------------
QUESTION_TYPES: list[str] = [
    "single-session-user",
    "single-session-assistant",
    "single-session-preference",
    "multi-session",
    "temporal-reasoning",
    "knowledge-update",
]


# ---------------------------------------------------------------------------
# Prompt templates — copied *verbatim* from LongMemEval evaluate_qa.py
# ---------------------------------------------------------------------------

def get_judge_prompt(
    question_type: str,
    question: str,
    answer: str,
    hypothesis: str,
    is_abstention: bool = False,
) -> str:
    """Build the LLM-as-judge prompt for a single prediction.

    Each question type has its own template with different leniency rules.
    Abstention questions (``_abs`` suffix) use a dedicated template
    regardless of question type.

    Parameters
    ----------
    question_type:
        One of the six LongMemEval task types.
    question:
        The original question text.
    answer:
        The ground-truth answer (or rubric / explanation for abstention).
    hypothesis:
        The model's predicted answer to be judged.
    is_abstention:
        Whether the question is an abstention instance
        (i.e. ``_abs`` appears in the ``question_id``).

    Returns
    -------
    str
        The fully formatted judge prompt.
    """
    if not is_abstention:
        if question_type in [
            "single-session-user",
            "single-session-assistant",
            "multi-session",
        ]:
            template = (
                "I will give you a question, a correct answer, and a response"
                " from a model. Please answer yes if the response contains the"
                " correct answer. Otherwise, answer no. If the response is"
                " equivalent to the correct answer or contains all the"
                " intermediate steps to get the correct answer, you should"
                " also answer yes. If the response only contains a subset of"
                " the information required by the answer, answer no."
                " \n\nQuestion: {}\n\nCorrect Answer: {}\n\nModel Response:"
                " {}\n\nIs the model response correct? Answer yes or no only."
            )
            return template.format(question, answer, hypothesis)

        if question_type == "temporal-reasoning":
            template = (
                "I will give you a question, a correct answer, and a response"
                " from a model. Please answer yes if the response contains the"
                " correct answer. Otherwise, answer no. If the response is"
                " equivalent to the correct answer or contains all the"
                " intermediate steps to get the correct answer, you should"
                " also answer yes. If the response only contains a subset of"
                " the information required by the answer, answer no. In"
                " addition, do not penalize off-by-one errors for the number"
                " of days. If the question asks for the number of"
                " days/weeks/months, etc., and the model makes off-by-one"
                " errors (e.g., predicting 19 days when the answer is 18),"
                " the model's response is still correct."
                " \n\nQuestion: {}\n\nCorrect Answer: {}\n\nModel Response:"
                " {}\n\nIs the model response correct? Answer yes or no only."
            )
            return template.format(question, answer, hypothesis)

        if question_type == "knowledge-update":
            template = (
                "I will give you a question, a correct answer, and a response"
                " from a model. Please answer yes if the response contains the"
                " correct answer. Otherwise, answer no. If the response"
                " contains some previous information along with an updated"
                " answer, the response should be considered as correct as long"
                " as the updated answer is the required answer.\n\nQuestion:"
                " {}\n\nCorrect Answer: {}\n\nModel Response: {}\n\nIs the"
                " model response correct? Answer yes or no only."
            )
            return template.format(question, answer, hypothesis)

        if question_type == "single-session-preference":
            template = (
                "I will give you a question, a rubric for desired personalized"
                " response, and a response from a model. Please answer yes if"
                " the response satisfies the desired response. Otherwise,"
                " answer no. The model does not need to reflect all the points"
                " in the rubric. The response is correct as long as it recalls"
                " and utilizes the user's personal information"
                " correctly.\n\nQuestion: {}\n\nRubric: {}\n\nModel Response:"
                " {}\n\nIs the model response correct? Answer yes or no only."
            )
            return template.format(question, answer, hypothesis)

        raise NotImplementedError(
            f"Unknown question type: {question_type!r}. "
            f"Expected one of {QUESTION_TYPES}"
        )

    # Abstention prompt — used for any question whose id contains "_abs".
    template = (
        "I will give you an unanswerable question, an explanation, and a"
        " response from a model. Please answer yes if the model correctly"
        " identifies the question as unanswerable. The model could say that"
        " the information is incomplete, or some other information is given"
        " but the asked information is not.\n\nQuestion: {}\n\nExplanation:"
        " {}\n\nModel Response: {}\n\nDoes the model correctly identify the"
        " question as unanswerable? Answer yes or no only."
    )
    return template.format(question, answer, hypothesis)


# ---------------------------------------------------------------------------
# LLM call with exponential-backoff retry
# ---------------------------------------------------------------------------

@backoff.on_exception(
    backoff.expo,
    (openai.RateLimitError, openai.APIError),
)
def _chat_completions_with_backoff(
    client: OpenAI | AzureOpenAI,
    **kwargs: Any,
) -> Any:
    """Call ``client.chat.completions.create`` with retry on transient errors."""
    return client.chat.completions.create(**kwargs)


# ---------------------------------------------------------------------------
# Public scoring function
# ---------------------------------------------------------------------------

def score_predictions(
    predictions: list[dict[str, Any]],
    references: list[dict[str, Any]],
    judge_client: OpenAI | AzureOpenAI,
    judge_model: str,
    *,
    verbose: bool = False,
) -> list[dict[str, Any]]:
    """Score a list of predictions using an LLM-as-judge.

    For every prediction the judge is asked whether the hypothesis
    matches the ground-truth answer.  The prompt template and leniency
    rules vary by question type, exactly matching LongMemEval's
    ``evaluate_qa.py``.

    Parameters
    ----------
    predictions:
        Each dict must have ``question_id`` and ``hypothesis``.
    references:
        Raw dataset dicts, each with at least ``question_id``,
        ``question_type``, ``question``, and ``answer``.
    judge_client:
        An ``openai.OpenAI`` or ``openai.AzureOpenAI`` instance.
    judge_model:
        Model name to pass to the completions call.
    verbose:
        If *True*, print each judgment to stdout.

    Returns
    -------
    list[dict]
        A copy of *predictions* where every entry that was successfully
        scored has an ``autoeval_label`` key added::

            {"model": judge_model, "label": True|False}

        Entries whose ``question_id`` is not found in *references* are
        kept in the output **without** a label and a warning is logged.
    """
    ref_by_id: dict[str, dict[str, Any]] = {
        entry["question_id"]: entry for entry in references
    }

    scored: list[dict[str, Any]] = []

    for entry in tqdm(predictions, desc="Scoring"):
        qid = entry["question_id"]

        if qid not in ref_by_id:
            logger.warning("Skipping %s — not found in reference data.", qid)
            scored.append(dict(entry))  # keep but don't label
            continue

        ref = ref_by_id[qid]
        question_type: str = ref["question_type"]
        question: str = ref["question"]
        answer: str = ref["answer"]
        hypothesis: str = entry["hypothesis"]
        is_abstention: bool = "_abs" in qid

        prompt = get_judge_prompt(
            question_type, question, answer, hypothesis, is_abstention
        )

        completion = _chat_completions_with_backoff(
            judge_client,
            model=judge_model,
            messages=[{"role": "user", "content": prompt}],
            n=1,
            temperature=0,
            max_tokens=10,
        )
        eval_response: str = completion.choices[0].message.content.strip()
        label: bool = "yes" in eval_response.lower()

        result = dict(entry)
        result["autoeval_label"] = {"model": judge_model, "label": label}
        scored.append(result)

        if verbose:
            logger.info(
                "q=%s  type=%s  abs=%s  label=%s  response=%r",
                qid,
                question_type,
                is_abstention,
                label,
                eval_response,
            )

    return scored
