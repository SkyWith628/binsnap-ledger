"""Synthetic demo data: five weeks of a small staff canteen that preps the same amount every day.

Nothing here is measured. Demand follows a weekday pattern with noise; prep stays
flat at "the amount we always make", which is exactly the habit that creates
end-of-day waste. The UI labels this data as synthetic.
Run: ``python -m binsnap.seed``
"""
from __future__ import annotations

import random
import sqlite3
from datetime import date, timedelta

from . import db, service

# name, category, unit, unit_cost ($ per kg), kg_per_unit, flat prep (kg), mean demand Mon..Sun (kg)
DEMO_ITEMS = [
    ("Hot protein", "hot", "kg", 9.50, 1.0, 12.0, [9.4, 9.8, 9.1, 10.2, 8.3, 4.9, 4.2]),
    ("Eggs & breakfast", "hot", "kg", 4.20, 1.0, 6.0, [4.6, 4.4, 4.7, 4.5, 4.1, 5.4, 5.6]),
    ("Cooked vegetables", "sides", "kg", 3.80, 1.0, 9.0, [6.2, 6.5, 6.0, 6.8, 5.6, 3.4, 3.0]),
    ("Rice, potatoes & grains", "sides", "kg", 1.90, 1.0, 10.0, [8.9, 9.2, 8.7, 9.4, 9.6, 6.1, 5.5]),
    ("Salad bar", "cold", "kg", 5.60, 1.0, 5.0, [3.3, 3.5, 3.6, 3.4, 2.9, 1.8, 1.6]),
    ("Cut fruit", "cold", "kg", 4.90, 1.0, 4.0, [3.7, 3.8, 3.6, 3.9, 4.0, 3.2, 3.1]),
]


def seed(conn: sqlite3.Connection, end: date | None = None, weeks: int = 5, rng_seed: int = 7) -> None:
    rng = random.Random(rng_seed)
    end = end or (date.today() - timedelta(days=1))
    start = end - timedelta(days=weeks * 7 - 1)
    db.clear(conn)
    for name, cat, unit, cost, kg, prep, means in DEMO_ITEMS:
        item = service.add_item(conn, name, cat, unit, cost, kg)
        day = start
        while day <= end:
            mean = means[day.weekday()]
            demand = max(rng.gauss(mean, mean * 0.12), 0)
            if unit == "portion":
                demand = round(demand)
            else:
                demand = round(demand, 1)
            used = min(demand, prep)
            leftover = round(prep - used, 1)
            conn.execute(
                "INSERT INTO prep_logs (item_id, day, qty) VALUES (?, ?, ?)",
                (item["id"], day.isoformat(), prep),
            )
            if leftover > 0:
                reason = "spoilage" if cat == "cold" else "overproduction"
                conn.execute(
                    "INSERT INTO waste_logs (item_id, day, qty, reason) VALUES (?, ?, ?, ?)",
                    (item["id"], day.isoformat(), leftover, reason),
                )
            # occasional plate waste / accidents, which prep changes can't fix
            if cat in ("sides", "hot") and rng.random() < 0.35:
                conn.execute(
                    "INSERT INTO waste_logs (item_id, day, qty, reason) VALUES (?, ?, ?, ?)",
                    (item["id"], day.isoformat(), 1 if unit == "portion" else 0.3, "plate_waste"),
                )
            if rng.random() < 0.05:
                conn.execute(
                    "INSERT INTO waste_logs (item_id, day, qty, reason, note) VALUES (?, ?, ?, ?, ?)",
                    (item["id"], day.isoformat(), 1 if unit == "portion" else 0.2, "damaged", "dropped"),
                )
            day += timedelta(days=1)
    conn.commit()


if __name__ == "__main__":
    conn = db.connect()
    seed(conn)
    print(f"Seeded synthetic demo canteen into {db.default_path()}")
