"""One command: prepare data, install MLX, download Qwen, train, evaluate, activate."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import venv

from aac.runtime import select_backend, environment_dir, environment_python

ROOT = Path(__file__).resolve().parent


def install_shared(args):
    """Set up the Transformers environment and install a shared adapter instead of training.

    Shared adapters are PEFT (Transformers) adapters, so this path uses Transformers on every
    computer, Apple Silicon included; serving follows the manifest's backend."""
    archive = args.install_adapter.resolve()
    if not archive.is_file():
        print(f"Shared adapter not found: {archive}", file=sys.stderr)
        return 1
    if platform.system() == "Darwin" and platform.machine() == "x86_64" and sys.version_info >= (3, 13):
        print("Intel Mac requires Python 3.11 or 3.12 for the PyTorch 2.2.2 wheels.", file=sys.stderr)
        return 1
    env_path = environment_dir("transformers")
    python = environment_python(env_path)
    env = dict(os.environ, HF_HOME=str(ROOT / "var/huggingface"), HF_HUB_DISABLE_TELEMETRY="1",
               TOKENIZERS_PARALLELISM="false", PIP_DISABLE_PIP_VERSION_CHECK="1", PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
    try:
        if not python.exists():
            if args.skip_install:
                raise RuntimeError(f"{env_path.name} is missing; run without --skip-install first")
            venv.EnvBuilder(with_pip=True).create(env_path)
        if not args.skip_install:
            print("Installing local transformers dependencies…", flush=True)
            subprocess.run([str(python), "-m", "pip", "install", "--retries", "2", "--timeout", "30",
                            "--cache-dir", str(ROOT / "var/pip-cache"), "-r", str(ROOT / "requirements-torch.txt")],
                           cwd=ROOT, env=env, check=True)
        subprocess.run([str(python), "-m", "scripts.shared_adapter", "install", str(archive), "--device", args.device],
                       cwd=ROOT, env=env, check=True)
    except (OSError, RuntimeError, subprocess.CalledProcessError) as error:
        print(f"Shared adapter was not installed: {error}\nNo new model was activated.", file=sys.stderr)
        return 1
    if args.serve:
        os.execv(str(python), [str(python), str(ROOT / "run.py")])
    print("Start with: python " + str(ROOT / "run.py"), flush=True)
    return 0


def main(argv=None, *, run_id=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iters", type=int, default=80)
    parser.add_argument("--data", type=Path, help="Reviewed export JSON; defaults to the synthetic development sequences")
    parser.add_argument("--prepare-only", action="store_true", help="Build data splits without downloading or training")
    parser.add_argument("--sentences", type=Path, nargs="?", const=ROOT / "data/sentences.synthetic.json",
                        help="Also train the sentence task (Transformers only) from synthetic targets; "
                             "default file: data/sentences.synthetic.json")
    parser.add_argument("--skip-install", action="store_true", help="Use the selected backend's existing environment")
    parser.add_argument("--serve", action="store_true", help="Start AAC after successful training")
    parser.add_argument("--backend", choices=("auto", "mlx", "transformers"), default="auto")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto", help="Transformers device")
    parser.add_argument("--training", choices=("auto", "lora", "qlora"), default="auto")
    parser.add_argument("--no-activate", action="store_true", help="Evaluate and save weights without replacing the active model")
    parser.add_argument("--model-repo", help="Transformers base model (see aac.torch_model.SUPPORTED_MODELS)")
    parser.add_argument("--lora-rank", type=int, help="Transformers LoRA rank (default 8)")
    parser.add_argument("--lora-layers", type=int, help="Adapt the last N layers, 0 = all (default 4)")
    parser.add_argument("--lora-targets", choices=("attention", "all"), help="q/v only, or all linear projections")
    parser.add_argument("--learning-rate", type=float, help="Transformers LoRA learning rate (default 1e-4)")
    parser.add_argument("--final-fit", action="store_true",
                        help="Also train on the test split (for an adapter to deploy or share); valid stays held out")
    parser.add_argument("--install-adapter", type=Path, metavar="ZIP",
                        help="Skip training: install a teammate's shared adapter (scripts/shared_adapter.py export)")
    args = parser.parse_args(argv)
    if args.install_adapter is not None:
        return install_shared(args)
    if not 1 <= args.iters <= 10000:
        parser.error("--iters must be between 1 and 10000")
    if args.no_activate and args.serve:
        parser.error("--serve cannot be combined with --no-activate")
    from scripts.local_dataset import prepare_splits
    run_id = run_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run_dir = ROOT / "var/local-runs" / run_id
    run_dir.mkdir(parents=True)
    status_path = run_dir / "setup-status.json"
    state = {"run_id": run_id, "state": "running", "stage": "prepare_data", "requested_iterations": args.iters}

    def status(**values):
        state.update(values)
        status_path.write_text(json.dumps(state, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    try:
        status()
        input_path = args.data
        if input_path is None:
            from scripts.synthetic_data import development_records
            input_path = run_dir / "source-synthetic.json"
            input_path.write_text(json.dumps(development_records(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        if args.sentences is not None and args.backend == "mlx":
            raise ValueError("--sentences is supported on the Transformers backend only.")
        manifest = prepare_splits(input_path, run_dir / "data", sentences_path=args.sentences)
        if args.final_fit:
            from scripts.local_dataset import merge_test_into_train
            manifest = merge_test_into_train(run_dir / "data")
        print(f"Prepared data: {manifest['example_counts']}\nRun directory: {run_dir}", flush=True)
        if args.prepare_only:
            status(state="prepared_only")
            return 0
        status(stage="check_platform")
        backend = select_backend(args.backend)
        tuning = (args.model_repo, args.lora_rank, args.lora_layers, args.lora_targets, args.learning_rate)
        if backend != "transformers" and any(value is not None for value in tuning):
            raise ValueError("--model-repo and LoRA options apply to the Transformers backend; MLX uses its pinned recipe.")
        if backend == "mlx" and (args.device != "auto" or args.training == "lora"):
            raise ValueError("The MLX backend uses Apple GPU QLoRA. Use --backend transformers for CPU/CUDA LoRA.")
        if backend == "transformers" and platform.system() == "Darwin" and platform.machine() == "x86_64" and sys.version_info >= (3, 13):
            raise RuntimeError("Intel Mac requires Python 3.11 or 3.12 for the PyTorch 2.2.2 wheels.")
        if args.sentences is not None and backend != "transformers":
            raise ValueError("--sentences is supported on the Transformers backend only; use --backend transformers.")
        status(backend=backend)
        print(f"Local backend: {backend}", flush=True)
        env_path = environment_dir(backend)
        python = environment_python(env_path)
        if not python.exists():
            if args.skip_install:
                raise RuntimeError(f"{env_path.name} is missing; run without --skip-install first")
            status(stage="create_environment")
            venv.EnvBuilder(with_pip=True).create(env_path)
        env = dict(os.environ, HF_HOME=str(ROOT / "var/huggingface"), HF_HUB_DISABLE_TELEMETRY="1",
                   TOKENIZERS_PARALLELISM="false", PIP_DISABLE_PIP_VERSION_CHECK="1",
                   PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
        if not args.skip_install:
            status(stage="install_dependencies")
            print(f"Installing local {backend} training dependencies…", flush=True)
            requirements = "requirements-local.txt" if backend == "mlx" else "requirements-torch.txt"
            subprocess.run([str(python), "-m", "pip", "install", "--retries", "2", "--timeout", "30",
                            "--cache-dir", str(ROOT / "var/pip-cache"), "-r", str(ROOT / requirements)],
                           cwd=ROOT, env=env, check=True)
            if backend == "transformers" and args.training != "lora":
                device = subprocess.check_output([str(python), "-c", "from aac.torch_model import resolve_device; "
                                                 f"print(resolve_device({args.device!r}))"], cwd=ROOT, env=env, text=True).strip()
                if device == "cuda":
                    subprocess.run([str(python), "-m", "pip", "install", "--cache-dir", str(ROOT / "var/pip-cache"),
                                    "bitsandbytes>=0.45,<2"], cwd=ROOT, env=env, check=True)
        status(stage="download_train_evaluate")
        module = "scripts.train_local" if backend == "mlx" else "scripts.train_transformers"
        command = [str(python), "-m", module, "--run-dir", str(run_dir), "--iters", str(args.iters)]
        if backend == "transformers":
            command += ["--device", args.device, "--training", args.training]
            for flag in ("model_repo", "lora_rank", "lora_layers", "lora_targets", "learning_rate"):
                if getattr(args, flag) is not None:
                    command += ["--" + flag.replace("_", "-"), str(getattr(args, flag))]
        if args.no_activate:
            command.append("--no-activate")
        subprocess.run(command, cwd=ROOT, env=env, check=True)
        status(state="completed", stage="evaluated" if args.no_activate else "activated")
        print("Local model training completed." + (" Active model unchanged." if args.no_activate else
              " Start with: python " + str(ROOT / "run.py")), flush=True)
    except (OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as error:
        status(state="failed", error=str(error))
        print(f"Stopped at {state['stage']}: {error}\nStatus: {status_path}\nNo new model was activated.", file=sys.stderr)
        return 1
    if args.serve:
        os.execv(str(python), [str(python), str(ROOT / "run.py")])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
