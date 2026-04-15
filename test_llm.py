#!/usr/bin/env python
"""Quick LLM connectivity test for MemEvalPlatform.

Tests each config entry in llm_config.yaml with a simple chat completion call.

Usage:
    # Test a specific config
    python test_llm.py my_azure

    # Test all configs
    python test_llm.py --all

    # Use a custom config file
    python test_llm.py my_azure --config path/to/llm_config.yaml
"""

from __future__ import annotations

import argparse
import sys
import time

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from memeval.llm_config import load_llm_configs, create_llm_client


def test_config(name: str, config: dict) -> bool:
    """Test a single LLM config. Returns True if successful."""
    print(f"\n{'='*60}")
    print(f"Testing: {name}")
    print(f"  driver:     {config.get('driver', '(not set)')}")
    print(f"  endpoint:   {config.get('endpoint', config.get('base_url', '(not set)'))}")
    print(f"  deployment: {config.get('deployment', config.get('model', '(not set)'))}")
    print(f"{'='*60}")

    try:
        client, model = create_llm_client(config)
        print(f"  Client created OK  (model={model})")
    except Exception as e:
        print(f"  FAILED to create client: {e}")
        return False

    try:
        print(f"  Sending test message...")
        start = time.time()
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": "Say hello in exactly 3 words."}],
            temperature=0,
            max_tokens=20,
        )
        elapsed = time.time() - start
        answer = response.choices[0].message.content.strip()
        print(f"  Response: {answer!r}")
        print(f"  Latency:  {elapsed:.2f}s")
        print(f"  Model:    {response.model}")
        print(f"  Tokens:   prompt={response.usage.prompt_tokens}, "
              f"completion={response.usage.completion_tokens}")
        print(f"  PASSED")
        return True
    except Exception as e:
        print(f"  FAILED: {e}")
        return False


def main() -> None:
    parser = argparse.ArgumentParser(description="Test LLM configs from llm_config.yaml")
    parser.add_argument("name", nargs="?", help="Config name to test (e.g. my_azure)")
    parser.add_argument("--all", action="store_true", help="Test all configs")
    parser.add_argument("--config", default="llm_config.yaml", help="Path to config file")
    args = parser.parse_args()

    if not args.name and not args.all:
        parser.print_help()
        print("\nExample: python test_llm.py my_azure")
        sys.exit(1)

    configs = load_llm_configs(args.config)
    print(f"Loaded {len(configs)} config(s) from {args.config}: {', '.join(configs)}")

    names = list(configs.keys()) if args.all else [args.name]
    passed, failed = 0, 0

    for name in names:
        if name not in configs:
            print(f"\nERROR: Config {name!r} not found. Available: {', '.join(configs)}")
            failed += 1
            continue
        if test_config(name, configs[name]):
            passed += 1
        else:
            failed += 1

    print(f"\n{'='*60}")
    print(f"Results: {passed} passed, {failed} failed")
    sys.exit(0 if failed == 0 else 1)


if __name__ == "__main__":
    main()
