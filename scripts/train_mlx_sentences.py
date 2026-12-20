"""Stage an independently validated MLX sentence adapter beside a recommendation adapter."""

import json
import os
from pathlib import Path
import subprocess
import sys

from aac.config import ROOT
from scripts.local_dataset import _sentence_splits, build_sentence_examples, sentence_records
from scripts.train_local import adapter_tasks, measure_sentences


def prepare(data):
    payload = json.loads((ROOT / "data/sentences.synthetic.json").read_text(encoding="utf-8"))
    if "synthetic" not in payload["kind"]:
        raise ValueError("Expected synthetic sentence targets")
    data.mkdir(parents=True, exist_ok=True)
    records = sentence_records([], payload["records"])
    for split, group in _sentence_splits(records, 42).items():
        rows = list(build_sentence_examples(group))
        if not rows:
            raise ValueError("Empty sentence split")
        (data / f"{split}.jsonl").write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def train(manifest):
    from mlx_lm import generate, load
    from mlx_lm.sample_utils import make_sampler

    config = json.loads(manifest.read_text(encoding="utf-8"))
    if config["backend"] != "mlx":
        raise ValueError("Expected MLX")
    folder = manifest.parent / "sentences"
    data, adapter = folder / "data", folder / "adapter"
    prepare(data)
    rows = [json.loads(line) for line in (data / "test.jsonl").read_text(encoding="utf-8").splitlines()]

    def evaluate(stage, path=None):
        model, tokenizer = load(config["model_path"], adapter_path=path, tokenizer_config={"trust_remote_code": False})
        metrics = measure_sentences(model, tokenizer, rows, generate, make_sampler(temp=0))
        (folder / f"{stage}-sentences.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2),
                                                         encoding="utf-8")
        return metrics

    before = evaluate("before")
    command = [sys.executable, "-m", "mlx_lm.lora", "--model", config["model_path"], "--train",
               "--data", str(data), "--adapter-path", str(adapter), "--iters", "400", "--batch-size", "4",
               "--num-layers", "8", "--learning-rate", "0.00015", "--max-seq-length", "512", "--mask-prompt",
               "--steps-per-report", "20", "--steps-per-eval", "100", "--save-every", "100", "--val-batches", "4"]
    with (folder / "train.log").open("w") as log:
        subprocess.run(command, cwd=ROOT, check=True, stdout=log, stderr=subprocess.STDOUT,
                       env=dict(os.environ, HF_HUB_OFFLINE="1"))
    if not (adapter / "adapters.safetensors").stat().st_size:
        raise RuntimeError("No sentence weights saved")
    after = evaluate("after", str(adapter))
    config["tasks"] = adapter_tasks(before, after)
    if "sentence" not in config["tasks"]:
        raise RuntimeError("Sentence validation failed. See sentences/after-sentences.json")
    config["sentence_adapter_path"] = str(adapter.resolve())
    manifest.write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    train(Path(sys.argv[1]).resolve())
