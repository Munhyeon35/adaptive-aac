"""Score candidate IDs on Apple Silicon without generating a JSON list."""

from functools import lru_cache


@lru_cache(maxsize=4)
def _ending_tokens(tokenizer, terminator):
    # Qwen may encode the closing quote together with a comma or closing bracket.
    return [i for piece, i in tokenizer.get_vocab().items() if piece.startswith(terminator)]


def rank_continuations(model, tokenizer, prompt, continuations, top=16, terminator=None):
    """Match Transformers scoring: shortlist by first token, then score complete IDs."""
    import mlx.core as mx
    from mlx_lm.models.cache import make_prompt_cache

    ids = tokenizer.encode(prompt, add_special_tokens=False)
    tokens = [tokenizer.encode(text, add_special_tokens=False) for text in continuations]
    if not ids or len(ids) > 2048 or not 1 <= top <= 16:
        raise ValueError("Invalid ranking prompt or batch size")
    if not tokens or any(not t or len(t) > 32 for t in tokens):
        raise ValueError("Invalid continuations")
    ends = _ending_tokens(tokenizer, terminator) if terminator else []
    if terminator and not ends:
        raise ValueError("Unknown ID terminator")

    cache = make_prompt_cache(model)
    first = model(mx.array([ids]), cache=cache)[0, -1].astype(mx.float32)
    scores = (first[mx.array([t[0] for t in tokens])] - mx.logsumexp(first)).tolist()
    best = sorted(range(len(tokens)), key=lambda k: -scores[k])[:top]
    rows = [k for k in best if ends or len(tokens[k]) > 1]
    if rows:
        # Right padding comes after every scored position in this causal model.
        feed = [tokens[k] if ends else tokens[k][:-1] for k in rows]
        width = max(map(len, feed))
        batch = mx.array([row + [0] * (width - len(row)) for row in feed])
        shared = [layer.merge([layer] * len(rows)) for layer in cache]
        logits = model(batch, cache=shared).astype(mx.float32)
        logp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        for row, k in enumerate(rows):
            for j, token in enumerate(tokens[k][1:]):
                scores[k] += logp[row, j, token].item()
            if ends:
                scores[k] += mx.logsumexp(logp[row, len(tokens[k]) - 1, mx.array(ends)]).item()
    return [round(s, 4) if k in best else None for k, s in enumerate(scores)]
