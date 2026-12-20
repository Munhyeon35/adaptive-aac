"""Verify a staged team model through the real worker, without writing user records."""

import json
from pathlib import Path
import sys

from aac.local_model import LocalModelProvider, recommend_prompt_version, sentence_enabled
from aac.prediction import recommend
from aac.sentences import generate_sentence


def verify(config, timeout=300):
    provider = LocalModelProvider(config["model_path"], config["adapter_path"],
                                  backend=config["backend"], quantization=config.get("quantization", "none"),
                                  device=config.get("device", "auto"), load_timeout=timeout,
                                  sentence_adapter_path=config.get("sentence_adapter_path"),
                                  sentence=sentence_enabled(config), recommend_prompt=recommend_prompt_version(config))
    first_board = None
    try:
        for selected, category in (("eat", "eat"), ("drink", "drink"), ("hurt", "pain")):
            seen = set()
            for _ in range(2):
                result = recommend([selected], category=category, soft_category=True, provider=provider, excluded=seen)
                board = [card["id"] for card in result["symbols"]]
                if first_board is None:
                    first_board = board
                ids = set(board)
                if result["source"] != "local_llm" or len(board) != 6 or len(ids) != 6 or selected in ids or ids & seen:
                    raise RuntimeError(f"Invalid recommendations for {category}")
                seen.update(ids)
            print(f"{category}: two valid AI boards")
        if provider.supports_sentence and generate_sentence(["want", "water"], provider)["source"] != "local_llm":
            raise RuntimeError("The installed adapter wrote no valid sentence")
        return first_board
    finally:
        provider.close()


if __name__ == "__main__":
    verify(json.loads(Path(sys.argv[1]).read_text(encoding="utf-8")))
