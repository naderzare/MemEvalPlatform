"""Load and resolve LLM configurations from a YAML file.

The YAML file maps human-friendly names to the parameters needed to
create an OpenAI-compatible client.  Values wrapped in ``${…}`` are
resolved from environment variables **lazily** — only when a specific
config is actually used via :func:`create_llm_client`.

Example ``llm_config.yaml``::

    my_azure:
      driver: azure
      api_key: "${AZURE_OPENAI_API_KEY}"
      endpoint: "https://my-resource.openai.azure.com/"
      deployment: "gpt-4.1-mini"
      api_version: "2024-12-01-preview"

Usage::

    configs = load_llm_configs("llm_config.yaml")
    client, model = create_llm_client(configs["my_azure"])
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

import yaml
from openai import AzureOpenAI, OpenAI

# Pattern for ${ENV_VAR} references inside YAML values.
_ENV_RE = re.compile(r"\$\{([^}]+)\}")


# ---------------------------------------------------------------------------
# Public helpers
# ---------------------------------------------------------------------------

def load_llm_configs(path: str | Path) -> dict[str, dict[str, Any]]:
    """Load the YAML config file and return raw config dicts.

    ``${ENV_VAR}`` placeholders are **not** resolved here — they are
    resolved lazily when :func:`create_llm_client` is called.  This
    means unused configs (e.g. ``my_openai``) won't crash the loader
    if their env vars are not set.

    Returns a mapping of *config-name* → *raw config dict*.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"LLM config file not found: {path}\n"
            "Copy llm_config.example.yaml to llm_config.yaml and fill in your credentials."
        )
    with open(path, encoding="utf-8") as fh:
        raw: dict = yaml.safe_load(fh)

    if not isinstance(raw, dict):
        raise ValueError(f"Expected a YAML mapping at the top level of {path}")

    return dict(raw)


def create_llm_client(config: dict[str, Any]) -> tuple[OpenAI | AzureOpenAI, str]:
    """Create an OpenAI-compatible client from a config dict.

    ``${ENV_VAR}`` placeholders in string values are resolved here
    (not at load time), so only the config you actually use needs its
    env vars set.

    Returns ``(client, model_name)`` where *model_name* is the string to
    pass as the ``model`` parameter in chat completions calls.
    """
    cfg = _resolve_env(config)
    driver = cfg.get("driver", "openai")

    if driver == "azure":
        client = AzureOpenAI(
            azure_endpoint=cfg["endpoint"],
            api_key=cfg["api_key"],
            api_version=cfg.get("api_version", "2024-12-01-preview"),
            azure_deployment=cfg["deployment"],
        )
        model = cfg["deployment"]
        return client, model

    if driver == "openai":
        client = OpenAI(api_key=cfg["api_key"])
        model = cfg["model"]
        return client, model

    if driver == "openai_compatible":
        client = OpenAI(
            api_key=cfg.get("api_key", "not-needed"),
            base_url=cfg["base_url"],
        )
        model = cfg["model"]
        return client, model

    raise ValueError(f"Unknown LLM driver: {driver!r}  (expected azure|openai|openai_compatible)")


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _resolve_env(cfg: dict) -> dict:
    """Recursively replace ``${VAR}`` with ``os.environ[VAR]`` in all string values."""
    resolved = {}
    for key, value in cfg.items():
        if isinstance(value, str):
            resolved[key] = _ENV_RE.sub(_env_replacer, value)
        elif isinstance(value, dict):
            resolved[key] = _resolve_env(value)
        else:
            resolved[key] = value
    return resolved


def _env_replacer(match: re.Match) -> str:
    var = match.group(1)
    val = os.environ.get(var)
    if val is None:
        raise EnvironmentError(
            f"Environment variable {var!r} referenced in llm_config.yaml is not set."
        )
    return val

