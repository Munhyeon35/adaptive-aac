"""One-command team setup. Uses the repository's existing installers and training defaults."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import platform
import shutil
import subprocess
import sys
import tempfile
from urllib.request import urlopen
import venv

from aac.config import ROOT
from aac.runtime import environment_dir, environment_python, select_backend
import setup_local


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def archive_for(source, checksum):
    if not source.startswith("https://"):
        path = Path(source).expanduser().resolve()
        if not path.is_file() or (checksum and digest(path) != checksum):
            raise ValueError("Check the team ZIP path and SHA-256.")
        return path
    if not re.fullmatch("[a-f0-9]{64}", checksum or ""):
        raise ValueError("An HTTPS adapter URL requires --sha256.")
    path = ROOT / "var/shared" / f"{checksum}.zip"
    if path.exists() and digest(path) == checksum:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        download = Path(tmp) / "download.zip"
        with urlopen(source, timeout=60) as response, download.open("wb") as stream:
            if not response.geturl().startswith("https://"):
                raise ValueError("Expected HTTPS.")
            while chunk := response.read(1024 * 1024):
                if stream.tell() + len(chunk) > 520 * 1024 * 1024:
                    raise ValueError("Oversized adapter.")
                stream.write(chunk)
        if digest(download) != checksum:
            raise ValueError("Adapter checksum mismatch.")
        download.replace(path)
    return path


def recipe(backend, archive):
    files = ["requirements.txt", "requirements-local.txt" if backend == "mlx" else "requirements-torch.txt"]
    if not archive:
        files += ["data/recommend.synthetic.json", "data/sentences.synthetic.json", "aac/mulberry_symbols.csv",
                  "scripts/local_dataset.py", "scripts/synthetic_data.py", "aac/local_model.py",
                  "scripts/train_local.py" if backend == "mlx" else "scripts/train_transformers.py", "setup_local.py"]
        if backend == "mlx":
            files += ["scripts/train_mlx_sentences.py", "aac/sentences.py"]
    return {"backend": backend, "adapter": digest(archive) if archive else None,
            "inputs": {name: digest(ROOT / name) for name in files}}


def verify(python, manifest):
    subprocess.run([str(python), "-m", "scripts.verify_team", str(manifest)], cwd=ROOT, check=True)


def setup(args):
    archive = archive_for(args.adapter, args.sha256) if args.adapter else None
    backend = "transformers" if archive else select_backend()
    env = environment_dir(backend)
    python = environment_python(env)
    active = ROOT / "var/active-model.json"
    cache = ROOT / "var/team-setup.json"
    key = recipe(backend, archive)
    print(f"Backend: {backend}. " + ("Team adapter." if archive else "Repository training recipe."), flush=True)
    if python.exists() and subprocess.run([str(python), "-V"], capture_output=True).returncode:
        # Homebrew upgrades can invalidate copied venv binaries. Keep the environment intact.
        venv.EnvBuilder(with_pip=True, upgrade=True).create(env)
    if not args.rebuild and cache.is_file() and active.is_file():
        saved = json.loads(cache.read_text(encoding="utf-8"))
        if saved.get("recipe") == key and saved.get("active") == digest(active) and python.exists():
            print("Rechecking the existing model without retraining.", flush=True)
            verify(python, active)
            return
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    if archive:
        if setup_local.main(["--install-adapter", str(archive)]):
            raise RuntimeError("Team adapter installation failed.")
    else:
        if setup_local.main(["--backend", backend, "--no-activate"], run_id=stamp):
            raise RuntimeError("Local training failed.")
        candidate = ROOT / "var/local-runs" / stamp / "model.json"
        if not candidate.is_file():
            raise RuntimeError("Training did not produce a model manifest.")
        if backend == "mlx":
            print("Training and validating the local sentence adapter.", flush=True)
            subprocess.run([str(python), "-m", "scripts.train_mlx_sentences", str(candidate)], cwd=ROOT, check=True)
        verify(python, candidate)
        if active.exists():
            shutil.copyfile(active, active.with_name(f"active-model.{stamp}.backup.json"))
        temp = active.with_suffix(f".{stamp}.tmp")
        shutil.copyfile(candidate, temp)
        temp.replace(active)
    temp = cache.with_suffix(f".{stamp}.tmp")
    temp.write_text(json.dumps({"recipe": key, "active": digest(active)}), encoding="utf-8")
    temp.replace(cache)


def main():
    # macOS may expose the system Python 3.9 first even with Homebrew Python installed.
    intel_mac = platform.system() == "Darwin" and platform.machine() == "x86_64"
    versions = (12, 11) if intel_mac else (12, 11, 13, 14)
    if sys.version_info[:2] < (3, 11) or (intel_mac and sys.version_info[:2] >= (3, 13)):
        for minor in versions:
            binary = shutil.which(f"python3.{minor}")
            if binary and subprocess.run([binary, "-c", f"import sys; sys.exit(sys.version_info[:2] != (3, {minor}))"],
                                         capture_output=True).returncode == 0:
                os.execv(binary, [binary, *sys.argv])
        print("Install Python 3.11 or 3.12 and run this command again.", file=sys.stderr)
        return 1
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", default=os.environ.get("AAC_TEAM_ADAPTER"), help="PEFT ZIP path or HTTPS URL")
    parser.add_argument("--sha256", default=os.environ.get("AAC_TEAM_SHA256"))
    parser.add_argument("--rebuild", action="store_true", help="Ignore a previously verified installation")
    parser.add_argument("--serve", action="store_true")
    args = parser.parse_args()
    if args.sha256 and not args.adapter:
        parser.error("--sha256 requires --adapter")
    try:
        setup(args)
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
        print(f"Setup stopped: {error}", file=sys.stderr)
        return 1
    if args.serve:
        os.execv(sys.executable, [sys.executable, str(ROOT / "run.py")])
    print("Ready. Start with python run.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
