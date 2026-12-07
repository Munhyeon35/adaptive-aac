"""Transparent template examples for a smoke-training run, not collected AAC data."""

import json

from aac.config import ROOT
from aac.vocabulary import VOCABULARY

# Feeling-led chains give the model prompts whose answer is not a modifier. Without them
# most prompts were "[action, item] -> more/not" and adapters collapsed to answering "not".
CHAINS = {
    "hungry": [["hungry", "eat", symbol] for symbol in ("rice", "bread", "noodles", "soup", "egg", "apple")],
    "thirsty": [["thirsty", "drink", symbol] for symbol in ("water", "milk", "juice", "tea")],
    "tired": [["tired", "rest"], ["tired", "go", "bed"], ["tired", "go", "home"]],
    "hot": [["hot", "want", "fan"], ["hot", "drink", "water"]],
    "cold": [["cold", "want", "blanket"], ["cold", "go", "home"]],
    "hurt": [["hurt", "head", "help"], ["hurt", "stomach", "help"], ["hurt", "go", "hospital"]],
    "sad": [["sad", "help"], ["sad", "go", "home"]],
    "play": [["play", "outside"], ["play", "want", "toy"]],
    "bathroom": [["go", "bathroom", "want", "tissue"]],
}
CHAIN_CONTEXTS = {"hungry": ("any", "meal"), "thirsty": ("any", "meal"), "tired": ("any", "home"),
                  "hot": ("any", "school"), "cold": ("any", "home"), "hurt": ("any", "school"),
                  "sad": ("any", "home"), "play": ("home", "school"), "bathroom": ("any", "school")}


def synthetic_records():
    rows = []
    # action, contexts, and the single context that also gets more/negation variants
    settings = {"food": ("eat", ["any", "meal"], "meal", [["more"], ["not"]]),
                "drink": ("drink", ["any", "meal"], "meal", [["more"], ["not"]]),
                "place": ("go", ["any", "home"], "any", [["not"]]),
                "object": ("want", ["any", "school"], "any", [["not"]])}
    for symbol in VOCABULARY:
        if symbol["category"] not in settings:
            continue
        action, contexts, modifier_context, modifiers = settings[symbol["category"]]
        for context in contexts:
            rows.append({"symbols": [action, symbol["id"]], "context": context})
        rows.extend({"symbols": [action, symbol["id"], *modifier], "context": modifier_context} for modifier in modifiers)
    for name, sequences in CHAINS.items():
        for context in CHAIN_CONTEXTS[name]:
            rows.extend({"symbols": sequence, "context": context} for sequence in sequences)
    for context in ("any", "home"):
        rows.extend({"symbols": [symbol], "context": context} for symbol in ("help", "thanks", "yes", "no", "stop"))
    return {"kind": "synthetic-template-smoke-training", "records": rows,
            "notice": "Generated from explicit vocabulary/grammar templates. No real-user records; not clinical or independent efficacy evidence."}


def development_records(recommend_path=ROOT / "data/recommend.synthetic.json",
                        sentences_path=ROOT / "data/sentences.synthetic.json"):
    """Default next-symbol training source: varied hand-written sequences plus the templates.

    Templates alone were mostly "[action, item] -> more/not", so adapters answered more/not after
    anything ("부모" included). The hand-written sequences cover people, feelings, time, questions,
    routines and greetings, and every selection behind a hand-written sentence is a sequence too.
    Templates are kept for core items only. One template row per Mulberry food, drink, place and
    object (설탕, 와인, 맥주 ...) made those the answers after "먹고 싶어요" and "마시고 싶어요", and their
    more/not endings made more/not the answer for a third of all prompts. Mulberry symbols still
    appear where the hand-written sequences use them.
    """
    records = []
    for path in (recommend_path, sentences_path):
        payload = json.loads(path.read_text(encoding="utf-8"))
        if "synthetic" not in str(payload.get("kind")):
            raise ValueError("Training sequences must be labeled synthetic; personal history stays in var/")
        records.extend({"symbols": r["symbols"], "context": r.get("context", "any")} for r in payload["records"])
    seen = {(tuple(r["symbols"]), r["context"]) for r in records}
    for record in synthetic_records()["records"]:
        symbols = record["symbols"]
        if any(i.startswith("mulberry:") for i in symbols):
            continue
        key = (tuple(symbols), record["context"])
        if key not in seen:
            seen.add(key)
            records.append(record)
    return {"kind": "synthetic-development-training", "records": records,
            "notice": "Hand-written synthetic sequences and explicit templates. No real-user records; "
                      "not clinical or independent efficacy evidence."}
