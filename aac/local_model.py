"""Local inference in a bounded worker, using portable pipe I/O on every OS."""

import atexit
from collections import OrderedDict
import json
import math
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading
import time

from .config import ROOT
from .runtime import active_backend
from .vocabulary import BY_ID

MODEL_REPO = "mlx-community/Qwen2.5-0.5B-Instruct-4bit"


def local_instructions(limit=6):
    # The limit=6 text is byte-identical to the prompt existing adapters were trained on.
    return ('Predict the next AAC symbols. Return only JSON: {"ids":["id",...]}. '
            f"Choose 1 to {limit} unique IDs from allowed. Use the user's selections, context, and history. "
            "Preserve negation. Never choose an already selected ID. The user makes the final choice.")


LOCAL_INSTRUCTIONS = local_instructions(6)


# Opening of every trained recommendation answer (json.dumps({"ids": [...]}) in local_dataset.py).
RANK_ANSWER_PREFIX = '{"ids": ["'


def output_token_budget(limit):
    # Mulberry IDs ("mulberry:Advent_calendar") need ~10 tokens each; 96 covers six base IDs.
    return min(256, max(96, 16 + 10 * limit))


def _prompt_aliases():
    # "mulberry:pork_chop" is shown as "pork_chop" unless that name is also a core ID
    # ("hungry", "thirsty"); those keep the full ID. Vocabulary IDs themselves never change.
    core = {i for i in BY_ID if ":" not in i}
    short = {}
    for symbol_id in BY_ID:
        name = symbol_id.split(":", 1)[1] if ":" in symbol_id else None
        if name and name not in core:
            short[symbol_id] = name
    if len(set(short.values())) != len(short):
        raise ValueError("Ambiguous short prompt IDs")
    return short, {name: symbol_id for symbol_id, name in short.items()}


PROMPT_ID, FROM_PROMPT_ID = _prompt_aliases()


def prompt_id(symbol_id):
    return PROMPT_ID.get(symbol_id, symbol_id)


def from_prompt_id(value):
    """Map a short prompt ID back to the vocabulary ID; full IDs map to themselves."""
    return FROM_PROMPT_ID.get(value, value)


# Recommendation prompt formats. A manifest without "recommend_prompt" means 1, the format every
# adapter before 2026-12-08 was trained on, so those keep working unchanged.
#   1: allowed is {id: Korean label} (about 670 tokens for 80 candidates)
#   2: allowed is a sorted list of short IDs, with no labels (about 245 tokens), so prefill is about 2x faster
RECOMMEND_PROMPT_VERSION = 2


def local_messages(selected, history, candidates, context, limit=6, version=1):
    if version == 1:
        payload = {"selected": selected, "context": context, "limit": limit,
                   "history": [row["symbols"] for row in history[:6]],
                   "allowed": {i: BY_ID[i]["label"] for i in sorted(candidates)}}
    elif version == 2:
        payload = {"selected": [prompt_id(i) for i in selected], "context": context, "limit": limit,
                   "history": [[prompt_id(i) for i in row["symbols"]] for row in history[:6]],
                   "allowed": sorted(prompt_id(i) for i in candidates)}
    else:
        raise ValueError("Unknown recommendation prompt version")
    return [{"role": "system", "content": local_instructions(limit)},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False, separators=(",", ":"))}]


# Sentence task. Training examples must use `sentence_messages` byte for byte, with the
# assistant turn {"sentence": "..."} as the target, so serving and training share one prompt.
SENTENCE_INSTRUCTIONS = (
    'Write one short Korean sentence for an AAC user from their selected symbols. Return only JSON: '
    '{"sentence":"..."}. Speak as the user, politely (해요체). Keep the selection order where natural. '
    "Use every selected meaning, keep negation exactly, and add no new facts, people, places, or reasons. "
    "The user edits and confirms the sentence.")
SENTENCE_TOKEN_BUDGET = 64


def sentence_messages(selected, context="any"):
    payload = {"selected": [BY_ID[i]["label"] for i in selected], "context": context}
    return [{"role": "system", "content": SENTENCE_INSTRUCTIONS},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False, separators=(",", ":"))}]


def parse_sentence(text):
    if not isinstance(text, str) or len(text) > 1000:
        raise ValueError("Invalid local model output")
    text = text.strip()
    if text.startswith("```json\n") and text.endswith("```"):
        text = text[8:-3].strip()
    result = json.loads(text)
    sentence = result.get("sentence") if isinstance(result, dict) else None
    if not isinstance(sentence, str):
        raise ValueError("Local model returned no sentence")
    return sentence


def parse_ids(text, candidates, limit=6):
    if not isinstance(text, str) or len(text) > 4000:
        raise ValueError("Invalid local model output")
    text = text.strip()
    if text.startswith("```json\n") and text.endswith("```"):
        text = text[8:-3].strip()
    result = json.loads(text)
    ids = result.get("ids") if isinstance(result, dict) else None
    if not isinstance(ids, list) or any(not isinstance(i, str) for i in ids):
        raise ValueError("Local model returned invalid IDs")
    # Either prompt format: short IDs map back to vocabulary IDs, and `candidates` may be given
    # in either form (a stored prompt's allowed list, or the serving candidates).
    ids = [from_prompt_id(i) for i in ids]
    allowed = {from_prompt_id(i) for i in candidates}
    if not 1 <= len(ids) <= limit or any(i not in allowed for i in ids) or len(set(ids)) != len(ids):
        raise ValueError("Local model returned invalid IDs")
    return ids


class WorkerGenerationError(ValueError):
    """One request failed inside a healthy worker; the loaded model is kept."""


# Greedy decoding makes a prompt's output fixed for a loaded model, so repeated requests (the
# same daily message, the same screen again) are answered from memory instead of the CPU model.
# In-process only: nothing is written to disk, and it is lost when the server stops.
RESPONSE_CACHE_SIZE = 256

# Waiting for a busy worker. Recommendations refresh on every tap, so a busy model falls back to
# the board after 1 s. A sentence is an explicit request, so it waits for the running
# recommendation (about 4 s on CPU) instead of returning the verbatim draft; 10 s stays inside the
# browser's 12 s limit for non-recommendation requests.
RECOMMEND_LOCK_WAIT = 1
SENTENCE_LOCK_WAIT = 10

WORKER_LOG = ROOT / "var/logs/local-worker.log"
WORKER_LOG_LIMIT = 1_000_000


class LocalModelProvider:
    source = "local_llm"

    def __init__(self, model_path, adapter_path=None, timeout=None, backend="mlx", device="auto", quantization="none",
                 load_timeout=None, sentence=False, recommend_prompt=1, sentence_adapter_path=None):
        # Only a model trained on the sentence task writes sentences; a prediction-only adapter
        # leaves them to the verbatim label fallback (see `sentence_enabled`).
        self.supports_sentence = bool(sentence)
        if recommend_prompt not in (1, 2):
            raise ValueError("Unknown recommendation prompt version")
        self.recommend_prompt = recommend_prompt
        if backend not in {"mlx", "transformers"}:
            raise ValueError("Unknown local inference backend")
        if device not in {"auto", "cpu", "cuda"} or quantization not in {"none", "4bit"}:
            raise ValueError("Invalid local model device or quantization")
        self.backend, self.device, self.quantization = backend, device, quantization
        self.model_path = Path(model_path).resolve()
        self.adapter_path = Path(adapter_path).resolve() if adapter_path else None
        if not (self.model_path / "config.json").is_file():
            raise ValueError("Local model is not downloaded. Run setup_local.py first.")
        weights = "adapters.safetensors" if backend == "mlx" else "adapter_model.safetensors"
        if self.adapter_path and not (self.adapter_path / weights).is_file():
            raise ValueError("Local adapter file is missing.")
        # Generation and model loading have separate budgets: a cold CPU load must not
        # be mistaken for a hung generation (which previously killed and reloaded the model).
        self.timeout = timeout if timeout is not None else (25 if backend == "mlx" else 120)
        self.load_timeout = load_timeout if load_timeout is not None else 300
        self._process = None
        self._responses = None
        self._log = None
        self._lock = threading.Lock()
        self._retry_at = 0
        self._cache = OrderedDict()
        self._cache_lock = threading.Lock()
        self._writer = None
        if sentence and sentence_adapter_path:
            # Keep the ranking adapter and its cache independent of free-text generation.
            self._writer = LocalModelProvider(model_path, sentence_adapter_path, backend=backend,
                                              device=device, quantization=quantization, sentence=True,
                                              timeout=timeout, load_timeout=load_timeout)
        atexit.register(self.close)

    def _open_log(self):
        # Diagnostics only: library warnings and exception class names. Workers never print
        # prompts, selections, or history, so no communication content reaches this file.
        try:
            WORKER_LOG.parent.mkdir(parents=True, exist_ok=True)
            mode = "wb" if WORKER_LOG.exists() and WORKER_LOG.stat().st_size > WORKER_LOG_LIMIT else "ab"
            return open(WORKER_LOG, mode)
        except OSError:
            return None

    def _start(self):
        if self._process and self._process.poll() is None:
            return
        module = "aac.mlx_worker" if self.backend == "mlx" else "aac.transformers_worker"
        command = [sys.executable, "-u", "-m", module, "--model", str(self.model_path)]
        if self.backend == "transformers":
            command += ["--device", self.device, "--quantization", self.quantization]
        if self.adapter_path:
            command.extend(["--adapter", str(self.adapter_path)])
        env = dict(os.environ, HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", TOKENIZERS_PARALLELISM="false",
                   PYTHONUTF8="1", PYTHONIOENCODING="utf-8", HF_HOME=str(ROOT / "var/huggingface"))
        self._log = self._open_log()
        self._process = subprocess.Popen(command, cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                         stderr=self._log or subprocess.DEVNULL, env=env)
        self._responses = queue.Queue(maxsize=1)
        threading.Thread(target=self._read_output, args=(self._process.stdout, self._responses), daemon=True).start()
        try:
            ready = self._read_response(self.load_timeout, "Local model load timed out")
        except (OSError, ValueError, TypeError):
            self.close()
            raise
        if ready.get("ready") is not True:
            self.close()
            raise OSError("Local model failed to load")

    def _read_response(self, timeout, timeout_message):
        try:
            line = self._responses.get(timeout=timeout)
        except queue.Empty:
            raise TimeoutError(timeout_message) from None
        if not line or len(line) > 16000:
            raise ValueError("Local worker closed or returned an oversized response")
        response = json.loads(line)
        if not isinstance(response, dict):
            raise ValueError("Invalid local worker response")
        return response

    def preload(self):
        """Load the worker in the background so the first recommendation is not a cold start.

        Requests arriving meanwhile find the lock busy and use the deterministic board.
        """
        if self._writer:
            self._writer.preload()

        def load():
            if not self._lock.acquire(timeout=1):
                return
            try:
                self._start()
            except (OSError, ValueError, TypeError):
                self._retry_at = time.monotonic() + 10
            finally:
                self._lock.release()
        threading.Thread(target=load, daemon=True).start()

    @staticmethod
    def _read_output(stream, responses):
        # select() cannot read subprocess pipes on Windows. One reader belongs to
        # each worker; killing that worker unblocks it without contaminating a restart.
        try:
            while True:
                line = stream.readline(16001)
                responses.put_nowait(line)
                if not line or len(line) > 16000:
                    return
        except (OSError, ValueError, queue.Full):
            return

    def close(self):
        if self._writer:
            self._writer.close()
        process, self._process = self._process, None
        if process:
            if process.poll() is None:
                process.kill()
            process.wait()
            process.stdin.close()
            process.stdout.close()
        log, self._log = self._log, None
        if log:
            log.close()
        self._responses = None

    def _cached(self, key, compute):
        with self._cache_lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                return self._cache[key]
        value = compute()
        with self._cache_lock:
            self._cache[key] = value
            while len(self._cache) > RESPONSE_CACHE_SIZE:
                self._cache.popitem(last=False)
        return value

    def _generate(self, messages, max_tokens=96, wait=RECOMMEND_LOCK_WAIT):
        key = json.dumps([messages, max_tokens], ensure_ascii=False, sort_keys=True)
        return self._cached(key, lambda: self._request(messages, max_tokens, wait))

    def _rank(self, messages, continuations, answer_prefix, terminator=None, wait=RECOMMEND_LOCK_WAIT):
        key = json.dumps(["rank", messages, continuations, answer_prefix, terminator], ensure_ascii=False, sort_keys=True)
        payload = {"messages": messages, "rank": continuations, "answer_prefix": answer_prefix}
        if terminator:
            payload["terminator"] = terminator
        return self._cached(key, lambda: self._request(messages, 0, wait, payload))

    def _request(self, messages, max_tokens, wait=RECOMMEND_LOCK_WAIT, payload=None):
        if time.monotonic() < self._retry_at:
            raise OSError("Local model is cooling down after an error")
        if not self._lock.acquire(timeout=wait):
            raise TimeoutError("Local model busy")
        try:
            self._start()
            payload = payload or {"messages": messages, "max_tokens": max_tokens}
            self._process.stdin.write((json.dumps(payload, ensure_ascii=False) + "\n").encode())
            self._process.stdin.flush()
            response = self._read_response(self.timeout, "Local generation timed out")
            if response.get("error") == "generation_failed":
                raise WorkerGenerationError("Local generation failed")
            if "rank" in payload:
                scores = response.get("scores")
                if (not isinstance(scores, list) or len(scores) != len(payload["rank"])
                        or any(s is not None and (type(s) not in (int, float) or not math.isfinite(s)) for s in scores)):
                    raise ValueError("Invalid local ranking response")
                return scores
            if not isinstance(response.get("text"), str):
                raise ValueError("Invalid local generation response")
            return response["text"]
        except WorkerGenerationError:
            raise  # The worker answered, so its pipe and loaded model are still usable.
        except (OSError, ValueError, TypeError):
            self.close()
            self._retry_at = time.monotonic() + 10
            raise
        finally:
            self._lock.release()

    @property
    def ranks_candidates(self):
        """MLX supports both manifest formats. Legacy Transformers adapters still generate."""
        return self.backend == "mlx" or self.recommend_prompt == 2

    def recommend(self, selected, history, candidates, context, limit, *, personal=None):
        prior = {}
        if personal is not None and selected:
            from .context_rank import evidence
            prior = evidence(selected, candidates, context, personal)
            # Both ranking workers score at most 16 full IDs. Shortlist before first-token pruning so
            # IDs with a common Mulberry prefix can compete on their complete scores.
            if any(prior.values()):
                candidates = sorted(candidates, key=prior.get, reverse=True)[:16]
        messages = local_messages(selected, history, candidates, context, limit, self.recommend_prompt)
        if self.ranks_candidates:
            # The likeliest first answer IDs, in order: a full screen even when greedy decoding would
            # stop after one ID. Candidates the worker did not score in full are left to the board.
            # Each ID ends at its closing quote, which the tokenizer fuses with what follows.
            ids = [prompt_id(i) for i in candidates] if self.recommend_prompt == 2 else candidates
            scores = self._rank(messages, ids, RANK_ANSWER_PREFIX, '"')
            scored = sorted((k for k, s in enumerate(scores) if s is not None), key=lambda k: -scores[k])
            if prior:
                # Model rank contributes up to two points. Bounding its influence keeps
                # a high-probability but unrelated ID from dominating every board.
                bonus = {k: 2 * (1 - rank / len(scored)) for rank, k in enumerate(scored)}
                scored.sort(key=lambda k: -(prior[candidates[k]] + bonus[k]))
            ranked = [candidates[k] for k in scored][:limit]
            if not ranked:
                raise ValueError("Local model scored no candidates")
            return ranked
        return parse_ids(self._generate(messages, output_token_budget(limit)), candidates, limit)

    def sentence(self, selected, options, context="any"):
        if self._writer:
            from .sentences import validate_sentence
            try:
                draft = self._writer.sentence(selected, options, context)
                return validate_sentence(draft, selected)
            except ValueError:
                # One retry in Korean object-first order for a single leading intent.
                # Keep all objects and modifiers in their original relative order.
                verbs = {"drink", "eat", "want", "go", "play"}
                if (len(selected) < 2 or selected[0] not in verbs
                        or any(i in verbs for i in selected[1:])):
                    raise
                reordered = [*selected[1:], selected[0]]
                return self._writer.sentence(reordered, options, context)
        # `options` (the verbatim label draft) are not shown to the model; the caller validates the
        # returned text against `selected` and falls back to options[0].
        return parse_sentence(self._generate(sentence_messages(selected, context), SENTENCE_TOKEN_BUDGET,
                                             SENTENCE_LOCK_WAIT))


class LocalMLXProvider(LocalModelProvider):
    """Backward-compatible name for existing MLX callers."""


def sentence_enabled(config):
    """The manifest lists the tasks its adapter was trained on; manifests without the key (all
    existing ones) are prediction-only. AAC_LOCAL_SENTENCE=1 forces it on for experiments."""
    if os.environ.get("AAC_LOCAL_SENTENCE") in {"0", "1"}:
        return os.environ["AAC_LOCAL_SENTENCE"] == "1"
    tasks = config.get("tasks", ["recommend"])
    return isinstance(tasks, list) and "sentence" in tasks


def recommend_prompt_version(config):
    """The prompt format the manifest's adapter was trained on; manifests without the key are 1."""
    version = config.get("recommend_prompt", 1)
    if version not in (1, 2):
        raise ValueError("Unknown recommendation prompt version in the model manifest")
    return version


def configured_local_provider():
    mode = os.environ.get("AAC_LOCAL_MODEL", "auto")
    if mode == "off":
        return None
    manifest = ROOT / "var/active-model.json"
    if mode == "auto":
        if not manifest.exists():
            return None
        config = json.loads(manifest.read_text(encoding="utf-8"))
        return LocalModelProvider(config["model_path"], config.get("adapter_path"), backend=active_backend(),
                                  sentence=sentence_enabled(config),
                                  sentence_adapter_path=config.get("sentence_adapter_path"),
                                  recommend_prompt=recommend_prompt_version(config),
                                  device=os.environ.get("AAC_LOCAL_DEVICE", "auto"),
                                  quantization=config.get("quantization", "none"))
    path = Path(mode)
    if not path.is_absolute():
        path = ROOT / path
    adapter = os.environ.get("AAC_LOCAL_ADAPTER")
    if adapter and not Path(adapter).is_absolute():
        adapter = str(ROOT / adapter)
    # An adapter from a local run keeps its prompt format in the run's model.json beside it.
    run_manifest = Path(adapter).parent / "model.json" if adapter else None
    run_config = (json.loads(run_manifest.read_text(encoding="utf-8"))
                  if run_manifest and run_manifest.is_file() else {})
    return LocalModelProvider(path, adapter, backend=active_backend(), device=os.environ.get("AAC_LOCAL_DEVICE", "auto"),
                              sentence=sentence_enabled(run_config),
                              sentence_adapter_path=run_config.get("sentence_adapter_path"),
                              recommend_prompt=recommend_prompt_version(run_config))
