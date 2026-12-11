"""Prep-quantity recommendations.

The idea: for each item, what was actually *used* on a day is
``prepped - surplus waste`` (overproduction + spoilage). Looking at the same
weekday over the last few weeks gives a demand distribution. We recommend
preparing the ``service_level`` quantile of that distribution (default 85%), so
the kitchen still covers most days but stops making the long tail of extras
that ends up in the bin.

Days where nothing was left over are *censored*: the item sold out, so true
demand may have been higher than what we saw. If an item sells out often we
never recommend cutting it.

Everything here is pure Python over plain records so it is easy to test and
explain in the demo.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from datetime import date, timedelta
from typing import Iterable, Sequence

WEEKDAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


@dataclass(frozen=True)
class DayRecord:
    day: date
    prepped: float
    surplus_waste: float  # overproduction + spoilage on that day

    @property
    def used(self) -> float:
        return max(self.prepped - self.surplus_waste, 0.0)

    @property
    def sold_out(self) -> bool:
        return self.surplus_waste <= 1e-9


@dataclass(frozen=True)
class ItemInfo:
    id: int
    name: str
    unit: str
    unit_cost: float
    kg_per_unit: float


@dataclass
class Recommendation:
    item_id: int
    name: str
    unit: str
    day: str
    weekday: str
    usual_prep: float
    recommended_prep: float
    change: float
    waste_now: float
    waste_expected: float
    savings_cost: float
    savings_kg: float
    stockout_risk: float
    sample_days: int
    sellout_days: int
    action: str  # "cut" | "keep" | "raise" | "no-data"
    rationale: str

    def to_dict(self) -> dict:
        return asdict(self)


def quantile(values: Sequence[float], q: float) -> float:
    """Linear-interpolated quantile, q in [0, 1]."""
    if not values:
        raise ValueError("quantile of empty sequence")
    xs = sorted(values)
    if len(xs) == 1:
        return xs[0]
    pos = q * (len(xs) - 1)
    lo, hi = math.floor(pos), math.ceil(pos)
    return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)


def round_up(qty: float, unit: str) -> float:
    if unit == "kg" or unit == "l":
        return math.ceil(qty * 10 - 1e-9) / 10
    return float(math.ceil(qty - 1e-9))


def _fmt(qty: float, unit: str) -> str:
    if unit in ("kg", "l"):
        return f"{qty:.1f} {unit}"
    n = int(qty) if float(qty).is_integer() else qty
    return f"{n} {'portion' if n == 1 else 'portions'}" if unit == "portion" else f"{n} {unit}"


def select_history(
    history: Iterable[DayRecord], target: date, lookback_weeks: int = 6, min_same_weekday: int = 3
) -> tuple[list[DayRecord], bool]:
    """Pick same-weekday days from the lookback window; fall back to all days.

    Returns (records, used_same_weekday).
    """
    start = target - timedelta(weeks=lookback_weeks)
    window = [r for r in history if start <= r.day < target]
    same = [r for r in window if r.day.weekday() == target.weekday()]
    if len(same) >= min_same_weekday:
        return same, True
    return window, False


def recommend_item(
    item: ItemInfo,
    history: Iterable[DayRecord],
    target: date,
    service_level: float = 0.85,
    lookback_weeks: int = 6,
    sellout_guard: float = 0.3,
) -> Recommendation:
    records, same_weekday = select_history(history, target, lookback_weeks)
    weekday = WEEKDAYS[target.weekday()]
    base = dict(item_id=item.id, name=item.name, unit=item.unit, day=target.isoformat(), weekday=weekday)

    if not records:
        return Recommendation(
            **base, usual_prep=0, recommended_prep=0, change=0, waste_now=0, waste_expected=0,
            savings_cost=0, savings_kg=0, stockout_risk=0, sample_days=0, sellout_days=0,
            action="no-data", rationale="No prep history yet. Log a few days of prep and waste first.",
        )

    demands = [r.used for r in records]
    usual = quantile([r.prepped for r in records], 0.5)
    sellouts = sum(r.sold_out for r in records)
    sellout_share = sellouts / len(records)

    rec = round_up(quantile(demands, service_level), item.unit)
    if sellout_share >= sellout_guard:
        # Demand is censored too often to trust; never cut, suggest a nudge up.
        rec = max(rec, round_up(usual * 1.1, item.unit))

    waste_now = sum(r.surplus_waste for r in records) / len(records)
    waste_expected = sum(max(rec - d, 0.0) for d in demands) / len(demands)
    stockout = sum(d > rec + 1e-9 for d in demands) / len(demands)
    saved_units = max(waste_now - waste_expected, 0.0)
    change = rec - usual

    if sellout_share >= sellout_guard:
        action = "raise" if change > 0 else "keep"
        why = (
            f"Sold out on {sellouts} of {len(records)} similar days, so real demand is probably higher "
            f"than what we saw. Keep at least {_fmt(rec, item.unit)}."
        )
    elif change < 0:
        action = "cut"
        why = (
            f"On {'past ' + weekday + 's' if same_weekday else 'recent days'} you usually make "
            f"{_fmt(usual, item.unit)} but use at most {_fmt(rec, item.unit)} on "
            f"{round(service_level * 100)}% of days. Cutting to {_fmt(rec, item.unit)} avoids about "
            f"{_fmt(round(saved_units, 1), item.unit)} of waste."
        )
    elif change > 0:
        action = "raise"
        why = f"Demand has run above the usual {_fmt(usual, item.unit)}; plan {_fmt(rec, item.unit)}."
    else:
        action = "keep"
        why = f"{_fmt(usual, item.unit)} already matches demand."

    return Recommendation(
        **base,
        usual_prep=round(usual, 2),
        recommended_prep=rec,
        change=round(change, 2),
        waste_now=round(waste_now, 2),
        waste_expected=round(waste_expected, 2),
        savings_cost=round(saved_units * item.unit_cost, 2),
        savings_kg=round(saved_units * item.kg_per_unit, 3),
        stockout_risk=round(stockout, 2),
        sample_days=len(records),
        sellout_days=sellouts,
        action=action,
        rationale=why,
    )
