"""Share a trained Transformers adapter so teammates can skip training.

    python -m scripts.shared_adapter export [--run-dir var/local-runs/<run>]   # any Python env
    python setup_local.py --install-adapter var/shared/<file>.zip             # on the other computer

The archive holds only the LoRA adapter (~35 MB), a portable manifest and the training data
manifest; the base model is downloaded at the pinned revision during installation. Installation
verifies checksums, loads the adapter in the serving worker and checks one recommendation (and
one sentence when the adapter writes sentences) before it replaces the active model. Archives are
not committed: weights stay in ignored var/ (share them through a release or a shared drive).
"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import shutil
import sys
import zipfile

from aac.config import ROOT

FORMAT = "adaptive-aac-shared-adapter/1"
ADAPTER_FILES = ("adapter/adapter_config.json", "adapter/adapter_model.safetensors")
MEMBERS = {"manifest.json", "data-manifest.json", *ADAPTER_FILES}
MAX_BYTES = {"adapter/adapter_model.safetensors": 512 * 1024 * 1024}
MAX_JSON_BYTES = 1024 * 1024
# Copied from the run's model.json; local paths are rebuilt on the installing computer.
PORTABLE_KEYS = ("model_repo", "model_revision", "lora", "tasks", "recommend_prompt", "trained_at")
DOWNLOAD_PATTERNS = ["*.json", "*.safetensors", "*.txt", "*.model", "*.jinja", "LICENSE*", "*.md"]


def _sha256(data):
    return hashlib.sha256(data).hexdigest()


def export_adapter(run_dir, output=None):
    run_dir = Path(run_dir).resolve()
    config = json.loads((run_dir / "model.json").read_text(encoding="utf-8"))
    if config.get("backend") != "transformers":
        raise ValueError("Only Transformers (PEFT) adapters can be shared; MLX adapters are trained per Mac.")
    if config.get("quantization", "none") != "none":
        raise ValueError("Share a CPU LoRA adapter (quantization none); 4-bit QLoRA adapters need CUDA to serve.")
    files = {name: (run_dir / name).read_bytes() for name in ADAPTER_FILES}
    # PEFT records the local base model path; serving passes the base model explicitly, so the
    # repository name replaces it and no path of this computer leaves it.
    adapter_config = json.loads(files["adapter/adapter_config.json"])
    adapter_config["base_model_name_or_path"] = config["model_repo"]
    files["adapter/adapter_config.json"] = (json.dumps(adapter_config, indent=2) + "\n").encode()
    if not files["adapter/adapter_model.safetensors"]:
        raise ValueError("Adapter weights are empty")
    data_manifest = run_dir / "data/manifest.json"
    files["data-manifest.json"] = data_manifest.read_bytes() if data_manifest.is_file() else b"{}"
    manifest = {"format": FORMAT, "backend": "transformers", "source_run": run_dir.name,
                **{key: config[key] for key in PORTABLE_KEYS if key in config},
                "sha256": {name: _sha256(data) for name, data in files.items()}}
    output = Path(output) if output else ROOT / "var/shared" / f"adaptive-aac-adapter-{run_dir.name}.zip"
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
        for name, data in files.items():
            archive.writestr(name, data)
    return output


def read_archive(path):
    """Validated archive contents: (manifest, {member: bytes}). Rejects anything unexpected."""
    from aac.torch_model import SUPPORTED_MODELS
    with zipfile.ZipFile(path) as archive:
        infos = {info.filename: info for info in archive.infolist()}
        if set(infos) != MEMBERS or len(archive.infolist()) != len(MEMBERS):
            raise ValueError("Unexpected files in the shared adapter archive")
        for name, info in infos.items():
            if info.file_size > MAX_BYTES.get(name, MAX_JSON_BYTES):
                raise ValueError(f"{name} is larger than allowed")
        files = {name: archive.read(name) for name in MEMBERS}
    manifest = json.loads(files.pop("manifest.json").decode("utf-8"))
    if manifest.get("format") != FORMAT or manifest.get("backend") != "transformers":
        raise ValueError("Not an Adaptive AAC shared adapter")
    if manifest.get("model_repo") not in SUPPORTED_MODELS:
        raise ValueError("The adapter's base model is not supported")
    if not re.fullmatch(r"[0-9a-f]{40}", str(manifest.get("model_revision", ""))):
        raise ValueError("The adapter must pin its base model revision")
    if manifest.get("recommend_prompt", 1) not in (1, 2):
        raise ValueError("Unknown recommendation prompt version")
    tasks = manifest.get("tasks", ["recommend"])
    if not isinstance(tasks, list) or not set(tasks) <= {"recommend", "sentence"} or "recommend" not in tasks:
        raise ValueError("Invalid adapter tasks")
    if manifest.get("sha256") != {name: _sha256(data) for name, data in files.items()}:
        raise ValueError("Checksum mismatch: the archive is damaged or was changed")
    return manifest, files


def validate_installed(config, timeout=300):
    """One recommendation (and one sentence) through the serving worker; raises on any failure."""
    from aac.local_model import LocalModelProvider, recommend_prompt_version, sentence_enabled
    from aac.prediction import model_candidates
    from aac.sentences import generate_sentence
    provider = LocalModelProvider(config["model_path"], config["adapter_path"], backend="transformers",
                                  device=config.get("device", "auto"), sentence=sentence_enabled(config),
                                  recommend_prompt=recommend_prompt_version(config), load_timeout=timeout)
    try:
        allowed = model_candidates(["eat"])
        ids = provider.recommend(["eat"], [], allowed, "meal", 6)
        if not ids or any(i not in allowed for i in ids):
            raise RuntimeError("The installed adapter returned no valid recommendation")
        if provider.supports_sentence and generate_sentence(["want", "water"], provider)["source"] != "local_llm":
            raise RuntimeError("The installed adapter wrote no valid sentence")
        return ids
    finally:
        provider.close()


def install_adapter(path, device="auto"):
    from huggingface_hub import snapshot_download
    manifest, files = read_archive(path)
    print(f"Downloading {manifest['model_repo']} at {manifest['model_revision'][:12]}…", flush=True)
    model_path = Path(snapshot_download(manifest["model_repo"], revision=manifest["model_revision"],
                                        cache_dir=ROOT / "var/huggingface/hub", allow_patterns=DOWNLOAD_PATTERNS))
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run_dir = ROOT / "var/local-runs" / f"shared-{stamp}"
    (run_dir / "adapter").mkdir(parents=True)
    (run_dir / "data").mkdir()
    try:
        for name in ADAPTER_FILES:
            (run_dir / name).write_bytes(files[name])
        (run_dir / "data/manifest.json").write_bytes(files["data-manifest.json"])
        config = {"backend": "transformers", **{key: manifest[key] for key in PORTABLE_KEYS if key in manifest},
                  "model_path": str(model_path), "adapter_path": str(run_dir / "adapter"), "quantization": "none",
                  "run_dir": str(run_dir), "shared_from": manifest.get("source_run"),
                  "installed_at": datetime.now(timezone.utc).isoformat()}
        print("Checking the adapter in the serving worker…", flush=True)
        ids = validate_installed(dict(config, device=device))
    except BaseException:
        shutil.rmtree(run_dir, ignore_errors=True)
        raise
    (run_dir / "model.json").write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    active = ROOT / "var/active-model.json"
    if active.exists():
        backup = ROOT / f"var/active-model.{stamp}.backup.json"
        shutil.copyfile(active, backup)
        print(f"Previous active model saved to {backup}", flush=True)
    temporary = ROOT / "var/active-model.json.tmp"
    temporary.write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(active)
    print(f"Installed and activated (check after 먹고 싶어요: {', '.join(ids)}).", flush=True)
    return config


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    export = commands.add_parser("export", help="Pack an adapter (default: the active model's run)")
    export.add_argument("--run-dir", type=Path)
    export.add_argument("--output", type=Path)
    install = commands.add_parser("install", help="Install an archive (run with the .venv-torch Python)")
    install.add_argument("archive", type=Path)
    install.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    try:
        if args.command == "export":
            run_dir = args.run_dir
            if run_dir is None:
                active = ROOT / "var/active-model.json"
                if not active.exists():
                    raise ValueError("No active model; pass --run-dir")
                run_dir = Path(json.loads(active.read_text(encoding="utf-8"))["run_dir"])
            output = export_adapter(run_dir, args.output)
            print(f"Wrote {output} ({output.stat().st_size / 1e6:.1f} MB). Share it outside git, then run on the "
                  f"other computer: python setup_local.py --install-adapter {output.name}")
        else:
            install_adapter(args.archive, args.device)
    except (OSError, ValueError, RuntimeError, KeyError, zipfile.BadZipFile) as error:
        print(f"Stopped: {error}. The active model was not changed.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
