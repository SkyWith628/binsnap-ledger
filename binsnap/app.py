"""FastAPI app: JSON API + a single-page dashboard.

Run: ``uvicorn binsnap.app:create_app --factory`` then open http://127.0.0.1:8000
"""
from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path
from typing import Literal

import json

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import db, seed, service, snap
from .vision import itemizer
from .impact import CO2E_PER_KG_FOOD, REASONS

STATIC = Path(__file__).parent / "static"
RESULTS = Path(__file__).parent.parent / "eval" / "results" / "results.json"
MAX_UPLOAD = 12 * 1024 * 1024
Unit = Literal["portion", "kg", "l"]
Reason = Literal["overproduction", "spoilage", "plate_waste", "damaged"]


class ItemIn(BaseModel):
    name: str = Field(min_length=1, max_length=80)
    category: str = "other"
    unit: Unit = "portion"
    unit_cost: float = Field(ge=0)
    kg_per_unit: float = Field(gt=0)


class PrepIn(BaseModel):
    item_id: int
    day: date
    qty: float = Field(ge=0)


class SnapConfirm(BaseModel):
    item_id: int
    reason: Reason
    day: date | None = None
    scale_grams: float | None = Field(default=None, gt=0, le=100000)


class WasteIn(BaseModel):
    item_id: int
    day: date
    qty: float = Field(gt=0)
    reason: Reason
    note: str = Field(default="", max_length=200)


def create_app(db_path: str | None = None, seed_if_empty: bool = True) -> FastAPI:
    conn = db.connect(db_path)
    vision = snap.Vision()

    def seed_demo() -> None:
        seed.seed(conn)
        snap.load_demo_calibration(conn)

    if seed_if_empty and not service.list_items(conn):
        seed_demo()

    app = FastAPI(title="BinSnap Ledger", version="0.2.0")
    app.state.conn = conn
    app.state.vision = vision

    def require_vision() -> None:
        if not vision.load():
            raise HTTPException(503, f"Photo estimation is unavailable ({vision.error}). Manual logging still works.")

    def require_item(item_id: int) -> dict:
        item = service.get_item(conn, item_id)
        if not item:
            raise HTTPException(404, f"item {item_id} not found")
        return item

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(STATIC / "index.html")

    @app.get("/api/meta")
    def meta():
        return {
            "reasons": REASONS,
            "co2e_per_kg": CO2E_PER_KG_FOOD,
            "latest_day": service.latest_day(conn).isoformat(),
            "today": date.today().isoformat(),
            "photo_estimates": vision.load(),
            "photo_reader": {"enabled": itemizer.enabled(), "model": itemizer.model_name() if itemizer.enabled() else None},
        }

    @app.get("/api/items")
    def items():
        return service.list_items(conn)

    @app.post("/api/items", status_code=201)
    def create_item(body: ItemIn):
        try:
            return service.add_item(conn, body.name, body.category, body.unit, body.unit_cost, body.kg_per_unit)
        except Exception as exc:  # unique name
            raise HTTPException(409, str(exc)) from exc

    @app.post("/api/prep", status_code=201)
    def log_prep(body: PrepIn):
        require_item(body.item_id)
        service.upsert_prep(conn, body.item_id, body.day.isoformat(), body.qty)
        return {"ok": True}

    @app.post("/api/waste", status_code=201)
    def log_waste(body: WasteIn):
        require_item(body.item_id)
        wid = service.add_waste(conn, body.item_id, body.day.isoformat(), body.qty, body.reason, body.note)
        return {"id": wid}

    @app.get("/api/waste")
    def waste(limit: int = Query(20, ge=1, le=200)):
        return service.recent_waste(conn, limit)

    @app.get("/api/summary")
    def summary(days: int = Query(28, ge=1, le=366)):
        return service.summary(conn, days)

    @app.get("/api/recommendations")
    def recs(day: date | None = None, service_level: float = Query(0.85, ge=0.5, le=0.99)):
        target = day or service.latest_day(conn) + timedelta(days=1)
        return {"day": target.isoformat(), "items": service.recommendations(conn, target, service_level)}

    @app.get("/api/plan")
    def plan(start: date | None = None, service_level: float = Query(0.85, ge=0.5, le=0.99)):
        first = start or service.latest_day(conn) + timedelta(days=1)
        return service.weekly_plan(conn, first, service_level)

    # ---------- photo snaps ----------

    def _snap_from_image(img, label: str) -> dict:
        snap.discard_pending(conn)
        return snap.create(conn, vision, img, label)

    @app.post("/api/snap", status_code=201)
    async def create_snap(photo: UploadFile = File(...)):
        require_vision()
        data = await photo.read(MAX_UPLOAD + 1)
        if len(data) > MAX_UPLOAD:
            raise HTTPException(413, "Photo is larger than 12 MB.")
        try:
            from .vision.embedder import load_image
            img = load_image(data)
        except Exception as exc:
            raise HTTPException(400, "That file is not an image I can read.") from exc
        return _snap_from_image(img, photo.filename or "upload")

    @app.get("/api/samples")
    def samples():
        return snap.samples()

    @app.post("/api/snap/sample", status_code=201)
    def create_sample_snap(file: str = Form(...)):
        require_vision()
        entry = next((s for s in snap.samples()["samples"] if s["file"] == file), None)
        if not entry:
            raise HTTPException(404, "unknown sample")
        from .vision.embedder import load_image
        out = _snap_from_image(load_image(snap.SAMPLES / entry["file"]), entry["file"])
        item = next((i for i in service.list_items(conn) if i["name"] == entry["suggest_item"]), None)
        out["sample"] = {**entry, "suggest_item_id": item["id"] if item else None}
        return out

    @app.get("/api/snap/{snap_id}/thumb", include_in_schema=False)
    def snap_thumb(snap_id: int):
        data = snap.thumb(conn, snap_id)
        if not data:
            raise HTTPException(404, "no thumbnail")
        return Response(data, media_type="image/jpeg")

    @app.post("/api/snap/{snap_id}/confirm")
    def confirm_snap(snap_id: int, body: SnapConfirm):
        require_item(body.item_id)
        require_vision()
        try:
            return snap.confirm(conn, snap_id, body.item_id, body.reason, body.day or date.today(), body.scale_grams)
        except KeyError as exc:
            raise HTTPException(404, f"snap {snap_id} not found") from exc
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.get("/api/snaps")
    def snaps(limit: int = Query(12, ge=1, le=100)):
        return snap.recent(conn, limit)

    @app.get("/api/kitchen")
    def kitchen():
        require_vision()
        return snap.kitchen_status(conn, vision.head)

    @app.post("/api/kitchen/reset")
    def reset_kitchen():
        """Forget every calibration reading: shows the cold-start behaviour."""
        conn.execute("DELETE FROM snaps")
        conn.commit()
        return {"ok": True}

    @app.get("/api/evidence")
    def evidence():
        if not RESULTS.exists():
            raise HTTPException(404, "evaluation results are not bundled")
        return json.loads(RESULTS.read_text())

    @app.get("/healthz", include_in_schema=False)
    def healthz():
        return {"ok": True}

    @app.post("/api/demo/reset")
    def reset_demo():
        seed_demo()
        return {"ok": True}

    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    if snap.SAMPLES.exists():
        app.mount("/samples", StaticFiles(directory=snap.SAMPLES), name="samples")
    return app

