"""Offline Qwen inference over JSON-lines stdin/stdout on Windows/macOS/Linux."""

import argparse
from contextlib import redirect_stdout
import json
import sys

from .runtime import CHAT_TEMPLATE_KWARGS


def fixed_prefix(prompt, messages):
    """Prompt text before the last user turn's content: the system turn, the same for every
    request of one task. None when that content cannot be located exactly once."""
    content = messages[-1].get("content") if messages and messages[-1].get("role") == "user" else None
    if not isinstance(content, str) or not content or prompt.count(content) != 1:
        return None
    return prompt[:prompt.index(content)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--adapter")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--quantization", choices=("none", "4bit"), default="none")
    args = parser.parse_args()
    output = sys.stdout
    try:
        with redirect_stdout(sys.stderr):
            from .torch_model import PrefixCache, generate_text, load_model, rank_continuations
            model, tokenizer = load_model(args.model, args.adapter, args.device, args.quantization)
            prefixes = PrefixCache()
        print('{"ready":true}', file=output, flush=True)
        for line in sys.stdin:
            try:
                request = json.loads(line)
                messages = request["messages"]
                max_tokens = max(16, min(256, int(request.get("max_tokens", 96))))
                with redirect_stdout(sys.stderr):
                    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                                           **CHAT_TEMPLATE_KWARGS)
                    if "rank" in request:
                        # Score candidate continuations after the answer's opening text instead of generating.
                        continuations, opening = request["rank"], request.get("answer_prefix", "")
                        terminator = request.get("terminator")
                        if (not isinstance(continuations, list) or not 1 <= len(continuations) <= 256
                                or not all(isinstance(c, str) for c in continuations) or not isinstance(opening, str)
                                or not (terminator is None or (isinstance(terminator, str) and 1 <= len(terminator) <= 4))):
                            raise ValueError("Invalid rank request")
                        scores = rank_continuations(model, tokenizer, prompt + opening, continuations,
                                                    prefix_cache=prefixes, prefix=fixed_prefix(prompt, messages),
                                                    terminator=terminator)
                        reply = {"scores": scores}
                    else:
                        reply = {"text": generate_text(model, tokenizer, prompt, max_tokens=max_tokens,
                                                       prefix_cache=prefixes, prefix=fixed_prefix(prompt, messages))}
                print(json.dumps(reply, ensure_ascii=False), file=output, flush=True)
            except Exception as error:
                # Class name only: exception text could echo request content.
                print(f"generation_failed: {type(error).__name__}", file=sys.stderr, flush=True)
                print('{"error":"generation_failed"}', file=output, flush=True)
    except Exception as error:
        print(f"model_load_failed: {type(error).__name__}", file=sys.stderr, flush=True)
        print('{"error":"model_load_failed"}', file=output, flush=True)


if __name__ == "__main__":
    main()
