"""Photo snaps: estimate, decide (accept or weigh), log, and learn from scale readings."""
from __future__ import annotations

import io
import json
import sqlite3
from datetime import date
from pathlib import Path

import numpy as np
from PIL import Image

from . import service
from .vision import itemizer
from .vision.head import Estimate, MassHead
from .vision.kitchen import SPOT_CHECK_EVERY, WARMUP_READINGS, Kitchen, Reading

SAMPLES = Path(__file__).parent / "samples"
THUMB = 360
_reader_calls: dict[str, int] = {}


def _reader_budget_left() -> bool:
    """A public demo with a key attached must not become an open bill."""
    import os
    limit = int(os.environ.get("BINSNAP_READER_DAILY_LIMIT") or 200)
    today = date.today().isoformat()
    _reader_calls[today] = _reader_calls.get(today, 0) + 1
    return _reader_calls[today] <= limit


class Vision:
    """Lazy holder for the embedder + mass head, so the ledger still runs if they can't load."""

    def __init__(self):
        self._emb = self._head = None
        self.error: str | None = None

    def load(self) -> bool:
        if self._head is not None:
            return True
        if self.error:
            return False
        try:
            from .vision.embedder import Embedder
            self._head = MassHead.load()
            self._emb = Embedder()
            return True
        except Exception as exc:  # missing model file or onnxruntime
            self.error = f"{type(exc).__name__}: {exc}"
            return False

    @property
    def head(self) -> MassHead:
        self.load()
        return self._head

    def embed(self, img: Image.Image) -> np.ndarray:
        self.load()
        return self._emb.embed(img)


def _blob(z: np.ndarray) -> bytes:
    return np.asarray(z, dtype=np.float32).tobytes()


def _thumb(img: Image.Image) -> bytes:
    t = img.copy()
    t.thumbnail((THUMB, THUMB))
    buf = io.BytesIO()
    t.save(buf, "JPEG", quality=80)
    return buf.getvalue()


def kitchen(conn: sqlite3.Connection, head: MassHead) -> Kitchen:
    """Rebuild the kitchen's memory from the scale-confirmed snaps."""
    kit = Kitchen(head)
    rows = conn.execute(
        "SELECT z, log_pred, difficulty, est_grams, final_grams, source, demo FROM snaps "
        "WHERE status = 'logged' ORDER BY id").fetchall()
    for r in rows:
        if r["source"] == "scale":
            shown = None if r["demo"] else float(np.log(r["est_grams"]))
            kit.readings.append(Reading(np.frombuffer(r["z"], dtype=np.float32).astype(np.float64), r["log_pred"],
                                        float(np.log(r["final_grams"])), shown, r["difficulty"]))
            kit.snaps_since_check = 0
        else:
            kit.snaps_since_check += 1
    return kit


def kitchen_status(conn, head: MassHead) -> dict:
    kit = kitchen(conn, head)
    c = conn.execute(
        "SELECT SUM(source = 'photo') AS photo, SUM(source = 'scale' AND demo = 0) AS scale, "
        "SUM(demo) AS demo FROM snaps WHERE status = 'logged'").fetchone()
    errs = [abs(np.exp(r.log_shown) - np.exp(r.log_true)) / np.exp(r.log_true)
            for r in kit.readings if r.log_shown is not None]
    bias = kit.recent_bias()
    k = len(kit.readings)
    return {
        "scale_readings": k,
        "demo_readings": int(c["demo"] or 0),
        "logged_from_photo": int(c["photo"] or 0),
        "logged_from_scale": int(c["scale"] or 0),
        "warmup_needed": WARMUP_READINGS,
        "calibrated": k >= WARMUP_READINGS,
        "spot_check_every": SPOT_CHECK_EVERY,
        "next_spot_check_in": max(SPOT_CHECK_EVERY - 1 - kit.snaps_since_check, 0) if k >= WARMUP_READINGS else None,
        "median_error_pct_on_checks": round(float(np.median(errs)) * 100, 1) if errs else None,
        "checks_with_estimate": len(errs),
        "recent_bias_pct": round(float(np.expm1(bias)) * 100, 1) if bias is not None else None,
    }


def create(conn, vision: Vision, img: Image.Image, label: str = "", read_items: bool = True) -> dict:
    """Estimate one photo and store it as a pending snap."""
    head = vision.head
    kit = kitchen(conn, head)
    ref = kit.kitchen_ref()
    est = head.estimate(vision.embed(img), ref if len(ref) else None)
    dec = kit.decide(est, count=False)
    reading = None
    if read_items and itemizer.enabled() and _reader_budget_left():
        out = itemizer.read_photo(img, [i["name"] for i in service.list_items(conn)])
        reading = {"model": out["model"], "error": out["error"], "usage": out["usage"],
                   **(out["reading"].model_dump() if out["reading"] else {})}
    cur = conn.execute(
        "INSERT INTO snaps (label, thumb, z, log_pred, difficulty, novelty, est_grams, lo, hi, action, reason, reading_json) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (label, _thumb(img), _blob(est.z), est.log_grams, est.difficulty, est.novelty, dec.grams, dec.lo, dec.hi,
         dec.action, dec.reason, json.dumps(reading) if reading else ""))
    conn.commit()
    return get(conn, cur.lastrowid)


def get(conn, snap_id: int) -> dict | None:
    r = conn.execute(
        "SELECT s.id, s.created_at, s.status, s.label, s.est_grams, s.lo, s.hi, s.action, s.reason, s.novelty, "
        "s.reading_json, s.final_grams, s.source, s.waste_log_id, i.name AS item_name "
        "FROM snaps s LEFT JOIN waste_logs w ON w.id = s.waste_log_id LEFT JOIN items i ON i.id = w.item_id "
        "WHERE s.id = ?", (snap_id,)).fetchone()
    if not r:
        return None
    from .vision.kitchen import REASON_TEXT
    d = dict(r)
    d["reading"] = json.loads(d.pop("reading_json")) if d["reading_json"] else None
    d["message"] = REASON_TEXT[d["reason"]]
    for k in ("est_grams", "lo", "hi"):
        d[k] = round(d[k], 1)
    return d


def thumb(conn, snap_id: int) -> bytes | None:
    r = conn.execute("SELECT thumb FROM snaps WHERE id = ?", (snap_id,)).fetchone()
    return r["thumb"] if r else None


def confirm(conn, snap_id: int, item_id: int, reason: str, day: date, scale_grams: float | None) -> dict:
    """Write the snap to the ledger. With ``scale_grams`` it also becomes a calibration reading."""
    snap = conn.execute("SELECT * FROM snaps WHERE id = ?", (snap_id,)).fetchone()
    if not snap:
        raise KeyError(snap_id)
    if snap["status"] != "pending":
        raise ValueError("snap already logged")
    item = service.get_item(conn, item_id)
    grams = float(scale_grams) if scale_grams else float(snap["est_grams"])
    qty = round(grams / 1000.0 / item["kg_per_unit"], 3)
    src = "scale" if scale_grams else "photo"
    note = f"snap #{snap_id} · " + (f"scale {grams:.0f} g (photo said {snap['est_grams']:.0f} g)" if scale_grams
                                    else f"photo estimate {grams:.0f} g ({snap['lo']:.0f}–{snap['hi']:.0f})")
    wid = service.add_waste(conn, item_id, day.isoformat(), qty, reason, note)
    conn.execute("UPDATE snaps SET status = 'logged', final_grams = ?, source = ?, waste_log_id = ? WHERE id = ?",
                 (grams, src, wid, snap_id))
    conn.commit()
    return get(conn, snap_id)


def recent(conn, limit: int = 12) -> list[dict]:
    ids = [r["id"] for r in conn.execute(
        "SELECT id FROM snaps WHERE status = 'logged' AND demo = 0 ORDER BY id DESC LIMIT ?", (limit,))]
    return [get(conn, i) for i in ids]


def discard_pending(conn) -> None:
    conn.execute("DELETE FROM snaps WHERE status = 'pending'")
    conn.commit()


def load_demo_calibration(conn) -> int:
    """Pre-calibrate the demo kitchen with 6 Nutrition5k test dishes and their real scale weights."""
    path = SAMPLES / "demo_calibration.npz"
    if not path.exists():
        return 0
    with np.load(path) as d:
        for z, lp, diff, g in zip(d["z"], d["log_pred"], d["difficulty"], d["grams"]):
            conn.execute(
                "INSERT INTO snaps (status, label, z, log_pred, difficulty, novelty, est_grams, lo, hi, action, reason, "
                "final_grams, source, demo) VALUES ('logged', 'demo calibration', ?, ?, ?, 0, ?, ?, ?, 'weigh', "
                "'calibrating', ?, 'scale', 1)",
                (_blob(z), float(lp), float(diff), float(np.exp(lp)), float(np.exp(lp)), float(np.exp(lp)), float(g)))
        conn.commit()
        return len(d["grams"])


def samples() -> dict:
    path = SAMPLES / "manifest.json"
    return json.loads(path.read_text()) if path.exists() else {"samples": []}
