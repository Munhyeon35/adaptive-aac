"""Shared vocabulary loaded from the unified symbol CSV."""

import csv
from pathlib import Path


# 16 intent categories for the initial AAC board.
CATEGORIES = [
    {"id": "eat", "label": "먹고 싶어요", "icon": "🍽️"},
    {"id": "drink", "label": "마시고 싶어요", "icon": "🥤"},
    {"id": "caregiver", "label": "엄마·아빠", "icon": "👪"},
    {"id": "toilet", "label": "화장실", "icon": "🚻"},
    {"id": "go_home", "label": "집에 가고 싶어요", "icon": "🏠"},
    {"id": "go_out", "label": "밖에 나가고 싶어요", "icon": "🌳"},
    {"id": "play", "label": "놀고 싶어요", "icon": "🪁"},
    {"id": "rest", "label": "쉬고 싶어요", "icon": "🛋️"},
    {"id": "pain", "label": "아파요", "icon": "🤕"},
    {"id": "happy", "label": "기분이 좋아요", "icon": "😊"},
    {"id": "unhappy", "label": "기분이 안 좋아요", "icon": "😢"},
    {"id": "help", "label": "도와주세요", "icon": "🙋"},
    {"id": "dislike", "label": "싫어요", "icon": "🙅"},
    {"id": "like", "label": "좋아요", "icon": "👍"},
    {"id": "want", "label": "주세요", "icon": "🤲"},
    {"id": "other", "label": "기타", "icon": "💬"},
]

CATEGORY_IDS = {category["id"] for category in CATEGORIES}


def _split_tags(value):
    return [
        tag.strip()
        for tag in value.split("|")
        if tag.strip()
    ]


# Load all symbols from the unified CSV.
def _load_vocabulary():
    path = Path(__file__).with_name("mulberry_symbols.csv")
    result = []

    with path.open(encoding="utf-8-sig", newline="") as stream:
        for record in csv.DictReader(stream):
            symbol_id = record["id"].strip()
            label = record["label_ko"].strip()
            categories = _split_tags(record["intent_tags"])
            semantic_category = record["semantic_category"].strip()

            if not symbol_id or not label:
                raise ValueError("Invalid symbol: " + symbol_id)

            if not semantic_category:
                raise ValueError(
                    "Missing semantic category: " + symbol_id
                )

            if not categories or not set(categories) <= CATEGORY_IDS:
                raise ValueError(
                    "Invalid intent categories: " + symbol_id
                )

            result.append(
                dict(
                    id=symbol_id,
                    label=label,
                    icon=record["icon"],

                    # Legacy compatibility with prediction.py
                    # and sentences.py.
                    category=semantic_category,

                    # New intent and semantic categories.
                    categories=categories,
                    semantic_category=semantic_category,

                    tags=_split_tags(record["tags"]),
                    searchText=record["tags_ko"],
                    image=record["image"].strip() or None,
                )
            )

    return result


VOCABULARY = _load_vocabulary()

BY_ID = {
    symbol["id"]: symbol
    for symbol in VOCABULARY
}

if len(BY_ID) != len(VOCABULARY):
    raise ValueError("Duplicate symbol IDs")


# Temporarily retained for compatibility with prediction.py.
STARTERS = ["eat", "drink", "go", "want", "hurt", "help"]


# Retrieve symbols belonging to an intent category.
def get_symbols_by_category(category_id):
    if category_id not in CATEGORY_IDS:
        raise ValueError("등록되지 않은 카테고리입니다.")

    return [
        symbol
        for symbol in VOCABULARY
        if category_id in symbol["categories"]
    ]


# Validate selected symbol IDs.
def validate_ids(value, *, maximum=12, allow_empty=True):
    if not isinstance(value, list) or len(value) > maximum:
        raise ValueError(
            f"그림은 최대 {maximum}개까지 선택할 수 있어요."
        )

    if not allow_empty and not value:
        raise ValueError("먼저 그림을 선택해 주세요.")

    if any(
        not isinstance(item, str) or item not in BY_ID
        for item in value
    ):
        raise ValueError("등록되지 않은 그림입니다.")

    if len(value) != len(set(value)):
        raise ValueError("같은 그림을 두 번 선택할 수 없어요.")

    return value