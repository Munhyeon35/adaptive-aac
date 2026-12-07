"""Optional Transformers/PEFT runtime. Imported only inside the model worker/trainer."""

import os

from .runtime import CHAT_TEMPLATE_KWARGS

MODEL_REPO = "Qwen/Qwen2.5-0.5B-Instruct"
# Vetted for this pipeline: text-only causal LM, safetensors, no remote code, q/v projections
# in every layer (the LoRA target), and fits CPU FP32 memory on an 8 GB machine.
SUPPORTED_MODELS = ("Qwen/Qwen2.5-0.5B-Instruct", "Qwen/Qwen3-0.6B", "LGAI-EXAONE/EXAONE-4.0-1.2B")


def resolve_device(requested="auto"):
    import torch
    if requested not in {"auto", "cpu", "cuda"}:
        raise ValueError("Device must be auto, cpu, or cuda")
    cuda = torch.cuda.is_available() and torch.version.cuda is not None
    if requested == "cuda" and not cuda:
        raise RuntimeError("CUDA is unavailable. Install a compatible CUDA PyTorch build in .venv-torch "
                           "(https://pytorch.org/get-started/locally/), or use --device cpu.")
    return ("cuda" if cuda else "cpu") if requested == "auto" else requested


# CPU threads. Measured on a 12-thread hybrid laptop CPU (i5-1235U), 8 beat 4, 6 and 12 for both
# the long recommendation prefill and sentence decoding; AAC_TORCH_THREADS overrides it.
DEFAULT_THREADS = 8


def cpu_threads():
    try:
        requested = int(os.environ.get("AAC_TORCH_THREADS", "0"))
    except ValueError:
        requested = 0
    return max(1, min(requested or DEFAULT_THREADS, os.cpu_count() or 1))


def load_model(path, adapter=None, device="auto", quantization="none", full_precision=False):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    device = resolve_device(device)
    torch.set_num_threads(cpu_threads())
    if quantization not in {"none", "4bit"}:
        raise ValueError("Unknown quantization")
    if quantization == "4bit" and device != "cuda":
        raise ValueError("This 4-bit configuration requires CUDA; set up a CPU LoRA model on this computer.")
    # `full_precision` (LoRA training on CUDA): fp16 activations of a 0.5B model can overflow, and
    # fp32 still fits a 16 GB GPU. Serving keeps half precision on CUDA.
    dtype = (torch.float32 if device == "cpu" or (full_precision and quantization == "none")
             else (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16))
    kwargs = {"local_files_only": True, "trust_remote_code": False, "use_safetensors": True,
              "torch_dtype": dtype, "attn_implementation": "sdpa"}
    if quantization == "4bit":
        kwargs.update(device_map={"": 0}, quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype))
    model = AutoModelForCausalLM.from_pretrained(str(path), **kwargs)
    if quantization == "none":
        model.to(device)
    tokenizer = AutoTokenizer.from_pretrained(str(path), local_files_only=True, trust_remote_code=False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(adapter), local_files_only=True, is_trainable=False)
        if quantization == "none":
            # Inference only: folding the LoRA deltas into the base weights removes the extra
            # low-rank matmuls on every adapted layer, with the same greedy outputs. 4-bit weights
            # are left unmerged because merging into NF4 would round the adapter away.
            model = model.merge_and_unload()
    model.eval()
    return model, tokenizer


def generate_text(model, tokenizer, prompt, sampler=None, max_tokens=96, verbose=False, prefix_cache=None, prefix=None):
    """Greedy generation. With `prefix_cache` and the prompt's fixed `prefix` text (the system turn),
    the prefix's attention keys/values are computed once and reused, so only the changing part of
    the prompt is prefilled."""
    import torch
    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False, return_token_type_ids=False).to(model.device)
    if inputs["input_ids"].shape[1] > 2048:
        raise ValueError("Local prompt exceeds 2048 tokens")
    extra = {}
    if prefix_cache is not None and prefix:
        cache = prefix_cache.get(model, tokenizer, prefix, inputs["input_ids"])
        if cache is not None:
            extra["past_key_values"] = cache
    with torch.inference_mode():
        output = model.generate(**inputs, max_new_tokens=max_tokens, do_sample=False, temperature=1.0, top_p=1.0, top_k=50,
                                pad_token_id=tokenizer.pad_token_id, use_cache=True, **extra)
    return tokenizer.decode(output[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)


_TERMINATOR_TOKENS = {}


def _tokens_starting_with(tokenizer, text):
    """Vocabulary IDs whose text starts with `text` (computed once per tokenizer)."""
    key = (id(tokenizer), text)
    if key not in _TERMINATOR_TOKENS:
        pieces = tokenizer.batch_decode([[i] for i in range(len(tokenizer))])
        _TERMINATOR_TOKENS[key] = [i for i, piece in enumerate(pieces) if piece.startswith(text)]
    return _TERMINATOR_TOKENS[key]


def rank_continuations(model, tokenizer, prompt, continuations, top=16, prefix_cache=None, prefix=None,
                       terminator=None):
    """Log-probability of each continuation directly after `prompt`, highest is likeliest.

    One prefill scores every continuation by its first token. Only the `top` best are then scored
    in full, in one batch that shares the prompt's keys/values; the others get None. With
    `terminator`, a continuation must also end there: its score adds the probability of any token
    that starts with the terminator. An ID's closing quote is fused with what follows ('",', '"]}'),
    so scoring a lone '"' token would add a large, arbitrary penalty to every candidate; and
    without an end, "go" would also count the probability of "go_home". Used to rank candidate IDs
    as the first item of the answer, so every screen gets a full ordering instead of the one or two
    IDs greedy generation tends to stop at."""
    import torch
    from transformers import DynamicCache
    ids = tokenizer(prompt, return_tensors="pt", add_special_tokens=False,
                    return_token_type_ids=False)["input_ids"].to(model.device)
    if ids.shape[1] > 2048:
        raise ValueError("Local prompt exceeds 2048 tokens")
    tokens = [tokenizer(text, add_special_tokens=False)["input_ids"] for text in continuations]
    if not tokens or any(not t or len(t) > 32 for t in tokens):
        raise ValueError("Invalid continuations")
    ends = _tokens_starting_with(tokenizer, terminator) if terminator else None
    cache = prefix_cache.get(model, tokenizer, prefix, ids) if prefix_cache is not None and prefix else None
    cached = cache.get_seq_length() if cache is not None else 0
    cache = cache if cache is not None else DynamicCache()
    with torch.inference_mode():
        logits = model(input_ids=ids[:, cached:], past_key_values=cache, use_cache=True, logits_to_keep=1).logits
        first = torch.log_softmax(logits[0, -1].float(), -1)
        scores = [first[t[0]].item() for t in tokens]
        best = sorted(range(len(tokens)), key=lambda k: -scores[k])[:top]
        # Rows to run: every token of a continuation when its end is scored, else all but the last.
        rows = [k for k in best if ends or len(tokens[k]) > 1]
        if rows:
            feed = {k: tokens[k] if ends else tokens[k][:-1] for k in rows}
            width = max(len(feed[k]) for k in rows)
            batch = torch.full((len(rows), width), tokenizer.pad_token_id, dtype=torch.long)
            mask = torch.zeros((len(rows), width), dtype=torch.long)
            for row, k in enumerate(rows):
                batch[row, :len(feed[k])] = torch.tensor(feed[k])
                mask[row, :len(feed[k])] = 1
            cache.batch_repeat_interleave(len(rows))
            attention = torch.cat([torch.ones((len(rows), ids.shape[1]), dtype=torch.long), mask], 1)
            logp = torch.log_softmax(model(input_ids=batch.to(model.device), past_key_values=cache,
                                           attention_mask=attention.to(model.device)).logits.float(), -1)
            for row, k in enumerate(rows):
                scores[k] += sum(logp[row, j - 1, tokens[k][j]].item() for j in range(1, len(tokens[k])))
                if ends:
                    scores[k] += torch.logsumexp(logp[row, len(tokens[k]) - 1, ends], 0).item()
    chosen = set(best)
    return [round(s, 4) if k in chosen else None for k, s in enumerate(scores)]


class PrefixCache:
    """Key/value cache of fixed prompt prefixes (one per system prompt; there are only a few).

    `get` returns a private copy for one generation, or None when the prompt's tokens do not start
    with the prefix's tokens (then the whole prompt is prefilled as before)."""

    def __init__(self, size=4):
        self.size = size
        self._entries = {}

    def get(self, model, tokenizer, prefix, input_ids):
        import copy
        import torch
        from transformers import DynamicCache
        entry = self._entries.get(prefix)
        if entry is None:
            ids = tokenizer(prefix, return_tensors="pt", add_special_tokens=False,
                            return_token_type_ids=False)["input_ids"].to(model.device)
            cache = DynamicCache()
            with torch.inference_mode():
                model(input_ids=ids, past_key_values=cache, use_cache=True, logits_to_keep=1)
            if len(self._entries) >= self.size:
                self._entries.pop(next(iter(self._entries)))
            entry = self._entries[prefix] = (ids, cache)
        ids, cache = entry
        length = ids.shape[1]
        # At least one prompt token must remain to produce the first output token.
        if input_ids.shape[1] <= length or not torch.equal(input_ids[0, :length], ids[0]):
            return None
        return copy.deepcopy(cache)


def encode_example(tokenizer, row):
    messages = row["messages"]
    prefix = tokenizer.apply_chat_template(messages[:-1], tokenize=True, add_generation_prompt=True, **CHAT_TEMPLATE_KWARGS)
    tokens = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=False, **CHAT_TEMPLATE_KWARGS)
    if len(tokens) > 2048 or tokens[:len(prefix)] != prefix or len(tokens) <= len(prefix):
        raise ValueError("Training example is too long or its completion cannot be safely masked")
    return tokens, [-100] * len(prefix) + tokens[len(prefix):]
