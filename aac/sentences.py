"""Conservative Korean realization: all selected concepts must remain visible."""

import re

from .vocabulary import BY_ID


def particle(word, consonant, vowel):
    char = ord(word[-1])
    has_final = 0xAC00 <= char <= 0xD7A3 and (char - 0xAC00) % 28 != 0
    return word + (consonant if has_final else vowel)


def sentence_options(selected):
    if not selected:
        raise ValueError("먼저 그림을 선택해 주세요.")
    remaining = list(selected)
    phrases = []
    negative = "not" in remaining
    more = "more" in remaining
    if negative:
        remaining.remove("not")
    if more:
        remaining.remove("more")
    actions = [i for i in remaining if BY_ID[i]["category"] == "action"]
    nouns = [i for i in remaining if BY_ID[i]["category"] in {"food", "drink", "place", "object"}]
    consumed_modifiers = False
    if len(actions) == 1:
        action = actions[0]
        compatible = {"eat": {"food"}, "drink": {"drink"}, "go": {"place"},
                      "want": {"food", "drink", "object"}}.get(action, set())
        if nouns and all(BY_ID[i]["category"] in compatible for i in nouns):
            subject = ", ".join(BY_ID[i]["label"] for i in nouns)
            subject = subject + "에" if action == "go" else particle(subject, "을", "를")
            verb = {"eat": "먹고 싶어요", "drink": "마시고 싶어요", "go": "가고 싶어요", "want": "주세요"}[action]
            if negative:
                verb = {"eat": "먹고 싶지 않아요", "drink": "마시고 싶지 않아요", "go": "가고 싶지 않아요", "want": "원하지 않아요"}[action]
            phrases.append(f"{subject} {'더 ' if more else ''}{verb}.")
            for item in nouns + [action]:
                remaining.remove(item)
            consumed_modifiers = True
        elif not nouns and action in {"eat", "drink", "go", "rest", "play"}:
            verb = BY_ID[action]["label"]
            if negative:
                verb = verb.replace("고 싶어요", "고 싶지 않아요")
            phrases.append(f"{'더 ' if more else ''}{verb}.")
            remaining.remove(action)
            consumed_modifiers = True
    if "hurt" in remaining and any(i in remaining for i in ("head", "stomach")) and not negative:
        parts = [i for i in ("head", "stomach") if i in remaining]
        phrases.append(particle(", ".join(BY_ID[i]["label"] for i in parts), "이", "가") + " 아파요.")
        for item in parts + ["hurt"]:
            remaining.remove(item)
    # Unusual combinations are kept verbatim rather than guessing an intention.
    phrases.extend(BY_ID[i]["label"] + "." for i in remaining)
    if not consumed_modifiers:
        if more:
            phrases.append("더.")
        if negative:
            phrases.append("싫어요 / 안 할래요.")
    sentence = " ".join(phrases)
    return [sentence, "저는 " + sentence] if len(phrases) == 1 and consumed_modifiers else [sentence]


# Model-written sentences are proposals. They are accepted only when every selected meaning
# stays visible, negation is neither dropped nor added, and nothing much longer than the
# selection was invented; otherwise the rule-based sentence above is used.

NEGATION_IDS = {"not", "no", "stop"}
# Any of these in an unnegated selection means the model added a negation (conservative: "아니면" counts).
NEGATION_MARKERS = ("않", "안 ", "안해", "안할", "안 할", "싫", "못", "말아", "말고", "아니", "그만")
# Proof that "not" was kept. Narrower: "아니면요?" must not pass for "I don't want it".
NEGATION_FORMS = ("않", "안 ", "안해", "안할", "안 할", "싫", "못", "말아", "말고", "그만")

# Predicates conjugate, so a fixed label ("먹고 싶어요") cannot be matched literally. Each
# symbol lists groups of forms: one form from every group must appear. Nouns and Mulberry
# labels use the generic word rule in `_label_stems`.
GO_FORMS = ("가고", "가요", "갈", "가자", "가서", "가기", "가야", "가는", "가려")
CORE_FORMS = {
    "eat": [("먹",)], "drink": [("마시", "마실", "마셔")], "go": [GO_FORMS],
    "want": [("주세요", "줘", "주실", "주시", "원해", "원하", "갖고 싶", "필요")],
    "help": [("도와주", "도와 주", "도와줘", "도움")],  # "도와드릴게요" offers help instead of asking.
    "rest": [("쉬",)], "play": [("놀", "노는", "노니")],
    "go_home": [("집",), GO_FORMS], "go_out": [("밖", "나가", "나갈")],
    "hungry": [("배고프", "배고파", "배가 고")], "thirsty": [("목마르", "목말라", "목이 마")],
    "hurt": [("아파", "아프", "아픈", "아퍼")], "tired": [("피곤",)],
    "happy": [("기뻐", "기쁘", "기쁜", "기뻤")], "sad": [("슬퍼", "슬프", "슬픈")],
    "hot": [("더워", "덥")], "cold": [("추워", "춥")],
    "yes": [("네", "예", "응")], "no": [("아니요", "아니에요", "아뇨")], "not": [NEGATION_FORMS], "more": [("더",)],
    "thanks": [("고마", "감사")], "stop": [("그만",)], "like": [("좋아", "좋")],
}
# Mulberry feelings are nouns ("신남", "화남") whose natural sentence form differs from the
# label, so the generic word rule would reject "신나요" or "화가 나요". Keyed by label.
LABEL_FORMS = {
    "기쁨": CORE_FORMS["happy"], "슬픔": CORE_FORMS["sad"], "신남": [("신나", "신났", "신이 나")],
    "화남": [("화나", "화가 나", "화났", "화가 났")], "놀람": [("놀라", "놀랐", "놀람")],
    "웃음": [("웃",)], "걱정": [("걱정",)], "두려움": [("두려", "무서")],
}
SENTENCE_EXTRA_CHARS = set(" .,!?~")
SENTENCE_PUNCTUATION = ".,!?~"
# A sentence cannot open with a bare particle ("랑 놀고 싶어요"): the noun it attached to is missing.
LEADING_PARTICLES = {"랑", "이랑", "을", "를", "은", "는", "가", "에", "에서", "에게", "한테", "도", "와", "과",
                     "하고", "로", "으로", "의", "만", "께"}


def _label_stems(label):
    """Every word of a label must appear: "얼굴 닦기" needs 얼굴 and 닦, "두려움" needs 두려."""
    stems = []
    for word in label.split():
        for suffix in ("하기", "기"):
            if word.endswith(suffix) and len(word) > len(suffix):
                word = word[:-len(suffix)]
                break
        stems.append(word[:2] if len(word) > 2 else word)
    return stems


def _grounded(symbol_id, text):
    compact = text.replace(" ", "")
    groups = CORE_FORMS.get(symbol_id)
    if groups:
        return all(any(form in text or form.replace(" ", "") in compact for form in group) for group in groups)
    label = BY_ID[symbol_id]["label"]
    forms = LABEL_FORMS.get(label, [])
    if forms and all(any(form in text or form.replace(" ", "") in compact for form in group) for group in forms):
        return True
    return all(stem in compact for stem in _label_stems(label))


def _repeats(text):
    """True when one clause is, word for word, the ending of another (or the same clause twice)."""
    clauses = [c.split() for c in re.split(r"[.!?~,]+", text) if c.strip()]
    return any(len(a) <= len(b) and b[len(b) - len(a):] == a
               for n, a in enumerate(clauses) for m, b in enumerate(clauses) if n != m)


def validate_sentence(text, selected):
    """Return the cleaned model sentence, or raise ValueError when it is not grounded in `selected`."""
    if not isinstance(text, str):
        raise ValueError("Sentence is not text")
    text = " ".join(text.split())
    # Room for particles and an ending per symbol, not for invented clauses.
    if not 1 <= len(text) <= min(160, 12 + sum(len(BY_ID[i]["label"]) + 6 for i in selected)):
        raise ValueError("Sentence length out of range")
    allowed = SENTENCE_EXTRA_CHARS | {c for i in selected for c in BY_ID[i]["label"]}
    if any(not ("가" <= c <= "힣" or c.isdigit() or c in allowed) for c in text):
        raise ValueError("Sentence uses unexpected characters")
    if not all(_grounded(i, text) for i in selected):
        raise ValueError("Sentence drops a selected symbol")
    label_words = {w for i in selected for w in BY_ID[i]["label"].split()}
    if text.split()[0].strip(SENTENCE_PUNCTUATION) in LEADING_PARTICLES - label_words:
        raise ValueError("Sentence starts with a dangling particle")
    # "마시고 싶어요. 물을 마시고 싶어요." says one thing twice. Picking both "go" and "go_home" makes
    # the rule draft repeat too, so only a repeat the draft avoids is rejected.
    if _repeats(text) and not _repeats(sentence_options(selected)[0]):
        raise ValueError("Sentence repeats a clause")
    if not NEGATION_IDS & set(selected):
        # Labels such as "연못" or "닿지 않는 컵" contain markers themselves; look only outside them.
        rest = text
        for label in sorted((BY_ID[i]["label"] for i in selected), key=len, reverse=True):
            for word in sorted(label.split(), key=len, reverse=True):
                rest = rest.replace(word, " ")
        if any(marker in rest for marker in NEGATION_MARKERS):
            raise ValueError("Sentence adds a negation")
    return text


def generate_sentence(selected, provider=None, context="any"):
    """A grounded model sentence when available, otherwise the rule-based one.

    `provider` may be one provider or several tried in order (cloud, then local). The result is
    only a proposal: the user edits and confirms it before it is spoken or saved.
    """
    options = sentence_options(selected)
    providers = [p for p in (provider if isinstance(provider, (list, tuple)) else [provider])
                 if p and getattr(p, "supports_sentence", True)]
    for candidate in providers:
        try:
            sentence = validate_sentence(candidate.sentence(selected, options, context), selected)
        except (ValueError, OSError, TimeoutError, KeyError, TypeError):
            continue
        return {"sentence": sentence, "alternatives": [sentence] + [o for o in options if o != sentence],
                "source": getattr(candidate, "source", "llm")}
    return {"sentence": options[0], "alternatives": options, "source": "fallback" if providers else "local"}
