"""My-page statistics computed from confirmed messages. Pure functions, so they are easy to test."""

from collections import Counter
from datetime import date, datetime, timedelta, timezone

# Korea has no daylight saving time, so a fixed offset needs no tz database (absent on Windows and slim images).
LOCAL_TZ = timezone(timedelta(hours=9), "KST")
PERIODS = ("week", "month", "year", "all")
RANKING_SIZE = 10
PAIR_SIZE = 5
PERSONALIZED_SIZE = 5
MAX_ALL_MONTHS = 60


def local_date(created_at):
    moment = datetime.fromisoformat(created_at)
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(LOCAL_TZ).date()


def _month_start(day, months_back=0):
    month_index = day.year * 12 + day.month - 1 - months_back
    return date(month_index // 12, month_index % 12 + 1, 1)


def _streak(days, today):
    """Consecutive active days ending today, or yesterday when today has no message yet."""
    current = today if today in days else today - timedelta(days=1)
    streak = 0
    while current in days:
        streak += 1
        current -= timedelta(days=1)
    return streak


def _buckets(period, today, first_day):
    """(key, label, start, end) per bar. Days for week/month, months for year/all; end is exclusive."""
    if period in ("week", "month"):
        count = 7 if period == "week" else 30
        days = [today - timedelta(days=offset) for offset in range(count - 1, -1, -1)]
        return [(d.isoformat(), f"{d.month}/{d.day}", d, d + timedelta(days=1)) for d in days]
    if period == "year":
        count = 12
    else:
        first = first_day or today
        count = min(MAX_ALL_MONTHS, (today.year - first.year) * 12 + today.month - first.month + 1)
    starts = [_month_start(today, back) for back in range(count - 1, -1, -1)]
    buckets = []
    for start in starts:
        end = _month_start(start, -1)
        label = f"{start.month}월" if period == "year" else f"{start.year % 100:02d}.{start.month:02d}"
        buckets.append((start.strftime("%Y-%m"), label, start, end))
    return buckets


def mypage_stats(messages, personal_weights, period="week", now=None):
    """messages: dicts with symbols (list), created_at (ISO), elapsed_ms. personal_weights: {symbol_id: weight}."""
    if period not in PERIODS:
        raise ValueError("기간을 확인해 주세요.")
    today = (now or datetime.now(timezone.utc)).astimezone(LOCAL_TZ).date()
    dated = [(local_date(m["created_at"]), m) for m in messages]
    active_days = {day for day, _ in dated}
    first_day = min(active_days) if active_days else None
    summary = {
        "messages": len(messages),
        "symbols": sum(len(m["symbols"]) for m in messages),
        "active_days": len(active_days),
        "streak_days": _streak(active_days, today),
        "first_used": first_day.isoformat() if first_day else None,
        "average_seconds": round(sum(m["elapsed_ms"] for m in messages) / len(messages) / 1000, 1) if messages else None,
    }

    buckets = _buckets(period, today, first_day)
    period_start = buckets[0][2]
    in_period = [(day, m) for day, m in dated if day >= period_start]
    activity = []
    for key, label, start, end in buckets:
        rows = [m for day, m in in_period if start <= day < end]
        activity.append({"key": key, "label": label, "messages": len(rows),
                         "symbols": sum(len(m["symbols"]) for m in rows)})

    counts, last_used, pairs = Counter(), {}, Counter()
    for day, message in in_period:
        sequence = message["symbols"]
        counts.update(sequence)
        for symbol_id in sequence:
            last_used[symbol_id] = max(last_used.get(symbol_id, day), day)
        pairs.update(zip(sequence, sequence[1:]))
    # Ties keep the most recently used symbol first, then a stable ID order.
    ranked = sorted(counts.items(), key=lambda item: (-item[1], -last_used[item[0]].toordinal(), item[0]))
    ranking = [{"id": symbol_id, "count": count, "last_used": last_used[symbol_id].isoformat()}
               for symbol_id, count in ranked[:RANKING_SIZE]]
    top_pairs = sorted(pairs.items(), key=lambda item: (-item[1], item[0]))[:PAIR_SIZE]
    personalized = sorted(personal_weights.items(), key=lambda item: (-item[1], item[0]))[:PERSONALIZED_SIZE]

    return {
        "period": period,
        "period_start": period_start.isoformat(),
        "summary": summary,
        "period_summary": {"messages": len(in_period), "symbols": sum(counts.values())},
        "activity": activity,
        "ranking": ranking,
        "pairs": [{"from": first, "to": second, "count": count} for (first, second), count in top_pairs],
        "personalized": [{"id": symbol_id, "weight": round(weight, 2)} for symbol_id, weight in personalized],
    }
