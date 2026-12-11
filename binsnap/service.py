"""Queries that turn raw logs into dashboard numbers and recommendations."""
from __future__ import annotations

import sqlite3
from collections import defaultdict
from datetime import date, timedelta

from .impact import REASONS, SURPLUS_REASONS, co2e_kg
from .recommend import DayRecord, ItemInfo, recommend_item


# ---------- items & logs ----------

def list_items(conn: sqlite3.Connection) -> list[dict]:
    return [dict(r) for r in conn.execute("SELECT * FROM items ORDER BY name")]


def get_item(conn: sqlite3.Connection, item_id: int) -> dict | None:
    row = conn.execute("SELECT * FROM items WHERE id = ?", (item_id,)).fetchone()
    return dict(row) if row else None


def add_item(conn, name, category, unit, unit_cost, kg_per_unit) -> dict:
    cur = conn.execute(
        "INSERT INTO items (name, category, unit, unit_cost, kg_per_unit) VALUES (?, ?, ?, ?, ?)",
        (name, category, unit, unit_cost, kg_per_unit),
    )
    conn.commit()
    return get_item(conn, cur.lastrowid)


def upsert_prep(conn, item_id: int, day: str, qty: float) -> None:
    conn.execute(
        "INSERT INTO prep_logs (item_id, day, qty) VALUES (?, ?, ?) "
        "ON CONFLICT(item_id, day) DO UPDATE SET qty = excluded.qty",
        (item_id, day, qty),
    )
    conn.commit()


def add_waste(conn, item_id: int, day: str, qty: float, reason: str, note: str = "") -> int:
    if reason not in REASONS:
        raise ValueError(f"unknown reason {reason!r}")
    cur = conn.execute(
        "INSERT INTO waste_logs (item_id, day, qty, reason, note) VALUES (?, ?, ?, ?, ?)",
        (item_id, day, qty, reason, note),
    )
    conn.commit()
    return cur.lastrowid


def recent_waste(conn, limit: int = 20) -> list[dict]:
    rows = conn.execute(
        "SELECT w.id, w.day, w.qty, w.reason, w.note, i.name, i.unit "
        "FROM waste_logs w JOIN items i ON i.id = w.item_id ORDER BY w.day DESC, w.id DESC LIMIT ?",
        (limit,),
    )
    return [dict(r) for r in rows]


def latest_day(conn) -> date:
    row = conn.execute(
        "SELECT MAX(d) AS d FROM (SELECT MAX(day) AS d FROM waste_logs UNION SELECT MAX(day) FROM prep_logs)"
    ).fetchone()
    return date.fromisoformat(row["d"]) if row and row["d"] else date.today()


# ---------- dashboard ----------

def summary(conn, days: int = 28, end: date | None = None) -> dict:
    end = end or latest_day(conn)
    start = end - timedelta(days=days - 1)
    rows = conn.execute(
        "SELECT w.day, w.qty, w.reason, i.name, i.unit_cost, i.kg_per_unit "
        "FROM waste_logs w JOIN items i ON i.id = w.item_id WHERE w.day BETWEEN ? AND ?",
        (start.isoformat(), end.isoformat()),
    ).fetchall()

    by_item: dict[str, dict] = defaultdict(lambda: {"kg": 0.0, "cost": 0.0})
    by_reason: dict[str, dict] = {k: {"kg": 0.0, "cost": 0.0} for k in REASONS}
    daily: dict[str, dict] = {
        (start + timedelta(days=i)).isoformat(): {"kg": 0.0, "cost": 0.0} for i in range(days)
    }
    total_kg = total_cost = 0.0
    for r in rows:
        kg = r["qty"] * r["kg_per_unit"]
        cost = r["qty"] * r["unit_cost"]
        total_kg += kg
        total_cost += cost
        for bucket in (by_item[r["name"]], by_reason[r["reason"]], daily[r["day"]]):
            bucket["kg"] += kg
            bucket["cost"] += cost

    def rnd(d):
        return {k: round(v, 2) for k, v in d.items()}

    weeks = days / 7
    return {
        "start": start.isoformat(),
        "end": end.isoformat(),
        "days": days,
        "total_kg": round(total_kg, 2),
        "total_cost": round(total_cost, 2),
        "total_co2e_kg": co2e_kg(total_kg),
        "per_week": {
            "kg": round(total_kg / weeks, 2),
            "cost": round(total_cost / weeks, 2),
            "co2e_kg": co2e_kg(total_kg / weeks),
        },
        "by_item": sorted(
            ({"name": k, **rnd(v)} for k, v in by_item.items()), key=lambda x: -x["cost"]
        ),
        "by_reason": [
            {"reason": k, "label": REASONS[k], **rnd(v)} for k, v in by_reason.items()
        ],
        "daily": [{"day": k, **rnd(v)} for k, v in daily.items()],
    }


# ---------- recommendations ----------

def item_history(conn, item_id: int) -> list[DayRecord]:
    placeholders = ",".join("?" for _ in SURPLUS_REASONS)
    rows = conn.execute(
        f"""
        SELECT p.day, p.qty AS prepped,
               COALESCE((SELECT SUM(w.qty) FROM waste_logs w
                         WHERE w.item_id = p.item_id AND w.day = p.day
                           AND w.reason IN ({placeholders})), 0) AS surplus
        FROM prep_logs p WHERE p.item_id = ? ORDER BY p.day
        """,
        (*SURPLUS_REASONS, item_id),
    ).fetchall()
    return [DayRecord(date.fromisoformat(r["day"]), r["prepped"], r["surplus"]) for r in rows]


def _info(item: dict) -> ItemInfo:
    return ItemInfo(item["id"], item["name"], item["unit"], item["unit_cost"], item["kg_per_unit"])


def recommendations(conn, target: date, service_level: float = 0.85) -> list[dict]:
    out = []
    for item in list_items(conn):
        rec = recommend_item(_info(item), item_history(conn, item["id"]), target, service_level)
        out.append(rec.to_dict())
    order = {"cut": 0, "raise": 1, "keep": 2, "no-data": 3}
    return sorted(out, key=lambda r: (order[r["action"]], -r["savings_cost"]))


def weekly_plan(conn, start: date, service_level: float = 0.85) -> dict:
    """Recommendations for the next 7 days plus projected weekly savings."""
    days = []
    total_cost = total_kg = 0.0
    for i in range(7):
        target = start + timedelta(days=i)
        recs = recommendations(conn, target, service_level)
        cost = sum(r["savings_cost"] for r in recs)
        kg = sum(r["savings_kg"] for r in recs)
        total_cost += cost
        total_kg += kg
        days.append({"day": target.isoformat(), "weekday": recs[0]["weekday"] if recs else "",
                     "savings_cost": round(cost, 2), "savings_kg": round(kg, 2), "items": recs})
    return {
        "start": start.isoformat(),
        "service_level": service_level,
        "projected_week": {
            "cost": round(total_cost, 2),
            "kg": round(total_kg, 2),
            "co2e_kg": co2e_kg(total_kg),
        },
        "days": days,
    }
