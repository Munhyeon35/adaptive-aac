"""Model-led symbol recommendation with a personal-usage fallback (no semantic rules)."""

from datetime import datetime, timezone

from .vocabulary import BY_ID, VOCABULARY


# Model prompts stay far below the 2048-token local limit even with the Mulberry board.
MODEL_CANDIDATE_LIMIT = 80


# Personal usage is the only fallback signal. Every term saturates and is tied to a position in
# the message, so one heavily used symbol does not flood unrelated screens.
USAGE_HALF_LIFE_DAYS = 30
TRANSITION_WEIGHT = 12.0  # x n/(n+2): "what this person picks after the last tile"
START_WEIGHT = 12.0       # x n/(n+2): first tile when nothing is selected
PREFIX_WEIGHT = 6.0       # x n/(n+1): exact multi-tile prefix continuation


def _decay(created_at, now):
    try:
        moment = datetime.fromisoformat(created_at)
    except (TypeError, ValueError):
        return 1.0  # Undated rows (fixtures, simulations) count fully.
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    age_days = max(0.0, (now - moment).total_seconds() / 86400)
    return 0.5 ** (age_days / USAGE_HALF_LIFE_DAYS)


def usage_profile(history, now=None):
    """Recency-weighted usage statistics for one profile.

    This dict is the contract for a future DB aggregate: a store may return the same keys
    directly (any key may be omitted). Values are decayed use counts.
      symbols:       {symbol_id: w}                      symbol used in a confirmed message
      starts:        {symbol_id: w}                      first symbol of a message
      transitions:   {previous_id: {next_id: w}}         consecutive pair
      continuations: {(prefix ids...): {next_id: w}}     full prefix of length >= 2
    """
    now = now or datetime.now(timezone.utc)
    usage = {"symbols": {}, "starts": {}, "transitions": {}, "continuations": {}}
    for entry in history[:100]:
        sequence = [i for i in entry["symbols"] if i in BY_ID]
        if not sequence:
            continue
        weight = _decay(entry.get("created_at"), now)
        for symbol_id in set(sequence):
            usage["symbols"][symbol_id] = usage["symbols"].get(symbol_id, 0) + weight
        usage["starts"][sequence[0]] = usage["starts"].get(sequence[0], 0) + weight
        for index in range(1, len(sequence)):
            following = usage["transitions"].setdefault(sequence[index - 1], {})
            following[sequence[index]] = following.get(sequence[index], 0) + weight
            if index >= 2:
                following = usage["continuations"].setdefault(tuple(sequence[:index]), {})
                following[sequence[index]] = following.get(sequence[index], 0) + weight
    return usage


def _apply_usage(scores, selected, usage):
    # Overall frequency (`symbols`) is not ranked: with no semantic scores beside it, one habit
    # ("eat rice" x100) would lead every unrelated screen. Only position-specific use counts.
    if not selected:
        following, weight, smoothing = usage.get("starts", {}), START_WEIGHT, 2
    else:
        following, weight, smoothing = usage.get("transitions", {}).get(selected[-1], {}), TRANSITION_WEIGHT, 2
    for symbol_id, uses in following.items():
        if symbol_id in scores:
            scores[symbol_id] += weight * uses / (uses + smoothing)
    if len(selected) >= 2:
        for symbol_id, uses in usage.get("continuations", {}).get(tuple(selected), {}).items():
            if symbol_id in scores:
                scores[symbol_id] += PREFIX_WEIGHT * uses / (uses + 1)


def score_symbols(selected, history=(), context="any", usage=None):
    """Personal usage only: no hand-written semantic rules. Ties keep the fixed board order.

    `context` is accepted for API compatibility; the model, not a rule table, interprets it.
    """
    scores = {s["id"]: 0.0 for s in VOCABULARY if s["id"] not in selected}
    # Only user-confirmed sequences contribute to personalisation.
    _apply_usage(scores, selected, usage if usage is not None else usage_profile(history))
    return scores


def _order(scores, category=None):
    # `category` is one of the 16 intent categories the board shows (vocabulary `categories`),
    # not the semantic `category` field. A symbol may belong to several.
    # Stable tie order (vocabulary file order) keeps motor location predictable.
    return sorted((i for i in scores if not category or category in BY_ID[i]["categories"]),
                  key=lambda i: -scores[i])


def _personal_next(selected, usage):
    """Symbols this person has confirmed at this point of a message: first tile, after the last tile,
    or after the exact prefix."""
    if not selected:
        return set(usage.get("starts", {}))
    following = set(usage.get("transitions", {}).get(selected[-1], {}))
    if len(selected) >= 2:
        following |= set(usage.get("continuations", {}).get(tuple(selected), {}))
    return following


def _related(selected):
    """Vocabulary tag links to the selection, used only to choose which symbols the model sees.

    This is retrieval, not ranking: the model orders the candidates, and the fallback board never
    uses it. Later selections count more so the pool follows the latest tile.
    """
    related = {}
    for position, previous_id in enumerate(selected):
        previous = BY_ID[previous_id]
        tags = set(previous["tags"])
        weight = 1 + position
        for candidate in VOCABULARY:
            candidate_id = candidate["id"]
            if candidate_id in selected:
                continue
            links = ((candidate_id in tags) + (candidate["category"] in tags)
                     + (previous_id in candidate["tags"]) + bool(tags & set(candidate["tags"])))
            if links:
                related[candidate_id] = related.get(candidate_id, 0) + links * weight
    return related


def rank_symbols(selected, history=(), category=None, context="any", usage=None):
    return _order(score_symbols(selected, history, context, usage), category)


def model_candidates(selected, history=(), category=None, context="any", excluded=(),
                     limit=MODEL_CANDIDATE_LIMIT, required=(), scores=None, usage=None, soft_category=False, learned=()):
    """Bounded allowed list shared by serving and training prompts.

    Seats are filled in priority order, and shown to the model in that order:
      1. symbols this person confirmed at this point of a message, so tag links cannot push
         history out;
      2. the core board (non-Mulberry), so "not", "more", "help" and the other core words
         stay choosable however many Mulberry symbols share a tag;
      3. Mulberry symbols linked to the selection by vocabulary tags, strongest link first.
         Unlinked ones carry no signal and would fill the prompt in file order.
    The full vocabulary stays reachable through the board.

    A category limits the pool to its symbols. A soft category (carried over from an intent
    tile such as "엄마·아빠", not chosen by the user) keeps the whole core board after a selection,
    because the next word after "부모" is more often "도와주세요" than another family member;
    the category's symbols then take the seats left, strongest tag link first. Categories hold up
    to hundreds of symbols, so they never push core words out.
    """
    usage = usage_profile(history) if usage is None else usage
    scores = score_symbols(selected, history, context, usage) if scores is None else scores
    personal = _personal_next(selected, usage)
    related = _related(selected)
    soft = bool(soft_category and category and selected)
    ordered = [i for i in _order(scores, None if soft else category) if i not in excluded]
    first = [i for i in ordered if i in personal]
    core = [i for i in ordered if i not in personal and not i.startswith("mulberry:")]
    members = (sorted((i for i in _order(scores, category) if i not in excluded and i not in personal and i not in core),
                      key=lambda i: -related.get(i, 0)) if soft else [])
    linked = sorted((i for i in ordered if i not in personal and i not in members
                     and i.startswith("mulberry:") and i in related), key=lambda i: -related[i])
    # Intersect learned cross-tab continuations with the same access and exclusion filters.
    available = set(ordered)
    suggested = [i for i in learned if i in available]
    pool = _distinct_labels(first + core + suggested + members + linked)[:limit]
    pool += [i for i in required if i in BY_ID and i not in pool and i not in selected]
    return pool


def _distinct_labels(ids):
    """First symbol per label: "의사" exists as four Mulberry pictures, and showing it twice on one
    screen wastes a seat. The others stay reachable on the full board."""
    seen, result = set(), []
    for i in ids:
        label = BY_ID[i]["label"]
        if label not in seen:
            seen.add(label)
            result.append(i)
    return result


def validate_proposal(proposed, allowed, limit):
    """Serving acceptance rule for model output; benchmarks reuse it so both judge identically."""
    if (not isinstance(proposed, list) or not proposed or len(proposed) > limit
            or any(not isinstance(i, str) or i not in allowed for i in proposed)
            or len(proposed) != len(set(proposed))):
        raise ValueError("Invalid model recommendations")
    return proposed


def recommend(selected, history=(), category=None, context="any", excluded=(), limit=6, provider=None, usage=None,
              soft_category=False):
    usage = usage_profile(history) if usage is None else usage
    scores = score_symbols(selected, history, context, usage)
    # The board without a model always follows the category; with a soft category the model may
    # also lead with core words outside it (see `model_candidates`).
    candidates = [i for i in _order(scores, category) if i not in excluded]
    source, reason = "local", None
    contextual = getattr(provider, "ranks_candidates", False) and bool(selected)
    learned = ()
    if contextual:
        from .context_rank import continuations
        learned = continuations(selected, context)
    allowed = (model_candidates(selected, history, category, context, excluded, scores=scores, usage=usage,
                                soft_category=soft_category, learned=learned)
               if provider else [])
    # Only widen a sparse model pool. Keep every original candidate and its
    # ranking, even when the rest of the category has hundreds of symbols.
    reserve = []
    if provider and len(allowed) < limit:
        reserve = _distinct_labels(allowed + candidates)[len(allowed):][:MODEL_CANDIDATE_LIMIT]
    if allowed or reserve:
        try:
            options = {"personal": scores} if contextual else {}
            proposed = []
            for pool in (allowed, reserve):
                if pool and len(proposed) < limit:
                    slots = limit - len(proposed)
                    proposal = provider.recommend(selected, history, pool, context, slots, **options)
                    proposed.extend(validate_proposal(proposal, pool, slots))
            # A soft category fills the seats after the model's picks in the model pool's order
            # (personal, then core words), so a one-word answer is not followed by more family tiles.
            rest = allowed if soft_category and category and selected else []
            candidates = proposed + [i for i in dict.fromkeys(rest + candidates) if i not in proposed]
            source = getattr(provider, "source", "llm")
        except (ValueError, OSError, TimeoutError, KeyError, TypeError):
            source, reason = "fallback", "추천 연결이 잠시 어려워 기본 추천을 보여드려요."
    candidates = _distinct_labels(candidates)
    return {"symbols": [BY_ID[i] for i in candidates[:limit]], "source": source,
            "notice": reason, "remaining": max(0, len(candidates) - limit)}
