"""Context evidence for small local adapters with a strong input-independent ID bias."""

from collections import Counter, defaultdict
from functools import lru_cache
import json
from math import log2

from .config import ROOT
from .vocabulary import BY_ID


@lru_cache(maxsize=1)
def _transitions():
    """Count next symbols in the bundled synthetic training sequences only."""
    records = []
    for name, kind in (("recommend", "synthetic-handwritten-recommend-sequences"),
                       ("sentences", "synthetic-handwritten-sentences")):
        path = ROOT / f"data/{name}.synthetic.json"
        if path.is_file():
            data = json.loads(path.read_text(encoding="utf-8"))
            if data.get("kind") == kind:
                records.extend(data["records"])
    counts = defaultdict(Counter)
    for row in records:
        seq = row["symbols"]
        for pos, target in enumerate(seq[1:], 1):
            # Back off to the last selection when a longer prefix has no examples.
            for prefix in {tuple(seq[:pos]), (seq[pos - 1],)}:
                counts[None, prefix][target] += 1
                if row["context"] != "any":
                    counts[row["context"], prefix][target] += 1
    return counts


def evidence(selected, candidates, context, personal):
    """Combine intent, learned transitions and confirmed personal use within the allowed pool."""
    last = selected[-1]
    previous = BY_ID[last]
    examples = _transitions()
    prefix = tuple(selected)
    pairs = examples.get((None, (last,)), {})
    exact = examples.get((None, prefix), {}) if len(prefix) > 1 else {}
    situation = examples.get((context, prefix), {})
    # A generic follow-up such as "please" should not erase the previous intent.
    earlier = [BY_ID[i] for i in reversed(selected[:-1])]
    scores = {}
    for symbol in candidates:
        item = BY_ID[symbol]
        direct = (item["category"] in previous["tags"] or symbol in previous["tags"]
                  or last in item["tags"])
        # Direct links such as drink -> beverage carry more evidence than sharing a tab.
        shared = bool(set(previous["categories"]) & set(item["categories"]))
        prior_link = max((4 / distance for distance, card in enumerate(earlier, 1)
                          if symbol in card["tags"] or card["id"] in item["tags"]), default=0)
        scores[symbol] = (2 * direct + shared + prior_link + 2.5 * log2(1 + pairs.get(symbol, 0))
                          + 2 * log2(1 + exact.get(symbol, 0)) + log2(1 + situation.get(symbol, 0))
                          + personal.get(symbol, 0))
    return scores


def continuations(selected, context):
    """Retrieve cross-tab continuations before the bounded pool discards them."""
    counts = _transitions()
    prefix = tuple(selected)
    return dict.fromkeys(i for key in ((context, prefix), (None, prefix), (None, prefix[-1:]))
                         for i in counts.get(key, {}) if i in BY_ID)
