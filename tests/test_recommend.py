from datetime import date, timedelta

from binsnap.recommend import DayRecord, ItemInfo, quantile, recommend_item

ITEM = ItemInfo(1, "Croissant", "portion", 1.0, 0.07)
TARGET = date(2026, 12, 14)  # a Monday


def mondays(used, prepped=40):
    return [DayRecord(TARGET - timedelta(weeks=i + 1), prepped, prepped - u) for i, u in enumerate(used)]


def test_quantile_interpolates():
    assert quantile([1, 2, 3, 4], 0.5) == 2.5
    assert quantile([5], 0.9) == 5


def test_cuts_when_prep_far_above_use():
    rec = recommend_item(ITEM, mondays([24, 26, 25, 27, 23, 25]), TARGET)
    assert rec.action == "cut"
    assert rec.recommended_prep < 40
    assert rec.waste_expected < rec.waste_now
    assert rec.savings_cost > 0
    assert rec.sample_days == 6


def test_never_cuts_items_that_sell_out():
    rec = recommend_item(ITEM, mondays([40, 40, 38, 40, 40, 39]), TARGET)
    assert rec.action in ("keep", "raise")
    assert rec.recommended_prep >= 40


def test_no_history():
    rec = recommend_item(ITEM, [], TARGET)
    assert rec.action == "no-data"


def test_falls_back_to_all_days_when_few_same_weekday():
    hist = [DayRecord(TARGET - timedelta(days=d), 30, 10) for d in range(1, 6)]
    rec = recommend_item(ITEM, hist, TARGET)
    assert rec.sample_days == 5
    assert rec.recommended_prep == 20


def test_kg_items_round_to_tenth():
    item = ItemInfo(2, "Soup", "kg", 3.0, 1.0)
    rec = recommend_item(item, mondays([4.12, 4.05, 3.9], prepped=6.0), TARGET)
    assert rec.recommended_prep == round(rec.recommended_prep, 1)
