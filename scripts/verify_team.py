"""Verify a staged team model through the real worker, without writing user records."""

import json
from pathlib import Path
import sys

from aac.local_model import LocalModelProvider, recommend_prompt_version, sentence_enabled
from aac.prediction import recommend


def verify(config):
    provider = LocalModelProvider(config["model_path"], config["adapter_path"],
                                  backend=config["backend"], quantization=config.get("quantization", "none"),
                                  sentence=sentence_enabled(config), recommend_prompt=recommend_prompt_version(config))
    try:
        for selected, category in (("eat", "eat"), ("drink", "drink"), ("hurt", "pain")):
            seen = set()
            for _ in range(2):
                result = recommend([selected], category=category, soft_category=True, provider=provider, excluded=seen)
                ids = {card["id"] for card in result["symbols"]}
                if result["source"] != "local_llm" or len(ids) != 6 or selected in ids or ids & seen:
                    raise RuntimeError(f"Invalid recommendations for {category}")
                seen.update(ids)
            print(f"{category}: two valid AI boards")
    finally:
        provider.close()


if __name__ == "__main__":
    verify(json.loads(Path(sys.argv[1]).read_text(encoding="utf-8")))
