"""Small synthetic/reviewed-data splits with no identical prompts across splits."""

from collections import defaultdict
import hashlib
import json
from pathlib import Path
import random

from aac.local_model import local_messages, sentence_messages
from aac.prediction import model_candidates
from aac.sentences import sentence_options, validate_sentence
from aac.vocabulary import BY_ID, validate_ids

CONTEXTS = ("any", "home", "school", "meal")


def build_examples(records):
    grouped = {}
    for record in records:
        sequence = validate_ids(record["symbols"], allow_empty=False)
        context = record.get("context", "any")
        if context not in ("any", "home", "school", "meal"):
            raise ValueError("Invalid context")
        for index, next_id in enumerate(sequence):
            targets = grouped.setdefault((tuple(sequence[:index]), context), [])
            if next_id not in targets:
                targets.append(next_id)
    for (selected, context), targets in grouped.items():
        # Same bounded allowed list as serving. Targets are always included so reviewed
        # Mulberry choices remain learnable; local_messages sorts IDs, so no position leak.
        targets = targets[:6]
        allowed = model_candidates(list(selected), context=context, required=targets)
        messages = local_messages(list(selected), [], allowed, context)
        # A partial intention can have several correct next choices.
        yield {"messages": messages + [{"role": "assistant", "content": json.dumps({"ids": targets})}]}


def _labels(symbols):
    # The sentence prompt shows labels only, and distinct IDs can share one ("새우").
    return tuple(BY_ID[i]["label"] for i in symbols)


def sentence_records(records, handwritten=()):
    """Sentence targets: hand-written ones first, then rule sentences where the rules actually
    composed a phrase (they offer a "저는 ..." variant only then), never verbatim label lists."""
    result, seen = [], set()
    for record in handwritten:
        symbols = validate_ids(record["symbols"], allow_empty=False)
        context = record.get("context", "any")
        if context not in CONTEXTS:
            raise ValueError("Invalid context")
        key = (_labels(symbols), context)
        if key not in seen:
            seen.add(key)
            result.append({"symbols": symbols, "context": context,
                           "sentence": validate_sentence(record["sentence"], symbols), "origin": "handwritten"})
    rule = []
    for record in records:
        symbols = validate_ids(record["symbols"], allow_empty=False)
        context = record.get("context", "any")
        key = (_labels(symbols), context)
        options = sentence_options(symbols)
        if key in seen or len(options) < 2:
            continue
        seen.add(key)
        rule.append({"symbols": symbols, "context": context, "sentence": options[0], "origin": "rule"})
    # Template records repeat one frame over ~130 Mulberry foods ("○○를 먹고 싶어요"). Uncapped they
    # outnumber the hand-written targets about 3:1 and the model learns only the frame, so keep at
    # most as many rule targets as hand-written ones, core-symbol sentences first, the rest spread
    # evenly over the template list.
    limit = len(result) if handwritten else len(rule)
    core = [r for r in rule if not any(i.startswith("mulberry:") for i in r["symbols"])]
    other = [r for r in rule if r not in core]
    room = max(0, limit - len(core))
    step = max(1, len(other) // room) if room else 0
    return result + core[:limit] + (other[::step][:room] if room else [])


def build_sentence_examples(records):
    for record in records:
        messages = sentence_messages(record["symbols"], record["context"])
        # `task` and `symbols` are for evaluation; training reads only `messages`.
        yield {"task": "sentence", "symbols": record["symbols"],
               "messages": messages + [{"role": "assistant",
                                        "content": json.dumps({"sentence": record["sentence"]}, ensure_ascii=False)}]}


def task_of(row):
    return row.get("task", "recommend")


def prompt_key(example):
    return json.dumps(example["messages"][:-1], ensure_ascii=False, sort_keys=True)


def _sentence_splits(records, seed):
    # The same set of symbols in any order or context stays in one split, so a test sentence
    # is never a reordering of a training one.
    families = defaultdict(list)
    for record in records:
        families[tuple(sorted(_labels(record["symbols"])))].append(record)
    keys = sorted(families)
    random.Random(seed).shuffle(keys)
    holdout = max(1, len(keys) // 10)
    assignments = {"train": keys[2 * holdout:], "valid": keys[holdout:2 * holdout], "test": keys[:holdout]}
    return {split: [r for key in family_keys for r in families[key]] for split, family_keys in assignments.items()}


def prepare_splits(input_path, output_dir, seed=42, sentences_path=None):
    payload = json.loads(Path(input_path).read_text(encoding="utf-8"))
    records = payload.get("records", payload.get("scenarios"))
    if not isinstance(records, list):
        raise ValueError("Expected records or scenarios")
    families = defaultdict(list)
    for record in records:
        sequence = validate_ids(record["symbols"], allow_empty=False)
        # The same intention with more/negation and different contexts stays together.
        families[tuple(sequence[:2])].append(record)
    keys = sorted(families)
    if len(keys) < 6:
        raise ValueError("At least six distinct intention families are required for train/valid/test splits")
    random.Random(seed).shuffle(keys)
    holdout = max(1, len(keys) // 5)
    assignments = {"train": keys[2 * holdout:], "valid": keys[holdout:2 * holdout], "test": keys[:holdout]}
    seen, outputs, dropped = set(), {}, {}
    for split, family_keys in assignments.items():
        examples = list(build_examples([record for key in family_keys for record in families[key]]))
        rows = [row for row in examples if prompt_key(row) not in seen]
        dropped[split] = len(examples) - len(rows)
        if not rows:
            raise ValueError(f"No independent {split} prompts remain; provide more diverse records")
        outputs[split] = rows
        seen.update(prompt_key(row) for row in rows)
    sentence_counts, sentence_kind = {}, None
    if sentences_path is not None:
        sentence_payload = json.loads(Path(sentences_path).read_text(encoding="utf-8"))
        sentence_kind = sentence_payload.get("kind")
        if "synthetic" not in str(sentence_kind):
            raise ValueError("Sentence targets must be labeled synthetic; personal history stays in var/")
        targets = sentence_records(records, sentence_payload["records"])
        for split, split_records in _sentence_splits(targets, seed).items():
            rows = list(build_sentence_examples(split_records))
            outputs[split].extend(rows)
            sentence_counts[split] = {"handwritten": sum(r["origin"] == "handwritten" for r in split_records),
                                      "rule": sum(r["origin"] == "rule" for r in split_records)}
        for rows in outputs.values():
            random.Random(seed).shuffle(rows)  # Interleave tasks so training never runs one task in a block.
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for split, rows in outputs.items():
        content = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
        (output / f"{split}.jsonl").write_text(content, encoding="utf-8")
        hashes[split] = hashlib.sha256(content.encode()).hexdigest()
    manifest = {"kind": payload.get("kind", "reviewed-user-export"), "seed": seed,
                "source_records": len(records), "family_counts": {k: len(v) for k, v in assignments.items()},
                "example_counts": {k: len(v) for k, v in outputs.items()}, "shared_prompts_removed": dropped,
                "sha256": hashes,
                "tasks": ["recommend", "sentence"] if sentences_path is not None else ["recommend"],
                "sentence_source": sentence_kind, "sentence_counts": sentence_counts,
                "notice": "Development-only split by first two symbols, not a participant-held-out clinical evaluation."}
    (output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest
