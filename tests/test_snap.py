"""End-to-end photo flow against the shipped model and sample photos."""
import io

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from binsnap.app import create_app
from binsnap.vision import kitchen as K

pytest.importorskip("onnxruntime")


@pytest.fixture()
def c(tmp_path, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
    return TestClient(create_app(str(tmp_path / "t.db")))


def sample(c, i=0):
    s = c.get("/api/samples").json()["samples"][i]
    r = c.post("/api/snap/sample", data={"file": s["file"]})
    assert r.status_code == 201, r.text
    return r.json()


def test_demo_kitchen_is_precalibrated_and_estimates_a_sample(c):
    k = c.get("/api/kitchen").json()
    assert k["calibrated"] and k["scale_readings"] == k["demo_readings"] == 6
    s = sample(c)
    assert s["action"] in ("accept", "weigh")
    assert 0 < s["lo"] < s["est_grams"] < s["hi"]
    assert s["sample"]["scale_grams"] > 0 and s["sample"]["suggest_item_id"]
    assert c.get(f"/api/snap/{s['id']}/thumb").headers["content-type"] == "image/jpeg"


def test_confirming_a_photo_estimate_writes_the_ledger(c):
    before = c.get("/api/summary?days=60").json()["total_kg"]
    s = sample(c)
    r = c.post(f"/api/snap/{s['id']}/confirm", json={"item_id": s["sample"]["suggest_item_id"], "reason": "overproduction"})
    assert r.status_code == 200 and r.json()["source"] == "photo"
    after = c.get("/api/summary?days=60").json()["total_kg"]
    assert after - before == pytest.approx(s["est_grams"] / 1000, abs=0.011)
    assert c.post(f"/api/snap/{s['id']}/confirm", json={"item_id": 1, "reason": "damaged"}).status_code == 409


def test_scale_reading_becomes_calibration(c):
    s = sample(c, 1)
    grams = s["sample"]["scale_grams"]
    r = c.post(f"/api/snap/{s['id']}/confirm",
               json={"item_id": s["sample"]["suggest_item_id"], "reason": "plate_waste", "scale_grams": grams})
    assert r.json()["source"] == "scale" and r.json()["final_grams"] == grams
    k = c.get("/api/kitchen").json()
    assert k["scale_readings"] == 7 and k["logged_from_scale"] == 1 and k["checks_with_estimate"] == 1


def test_cold_kitchen_abstains_until_calibrated(c):
    c.post("/api/kitchen/reset")
    for i in range(K.WARMUP_READINGS):
        s = sample(c, i)
        assert (s["action"], s["reason"]) == ("weigh", "calibrating")
        assert "scale" in s["message"]
        c.post(f"/api/snap/{s['id']}/confirm",
               json={"item_id": 1, "reason": "overproduction", "scale_grams": s["sample"]["scale_grams"]})
    assert sample(c, K.WARMUP_READINGS)["reason"] != "calibrating"


def test_upload_rejects_non_images_and_flags_non_food(c):
    assert c.post("/api/snap", files={"photo": ("x.txt", b"not an image", "text/plain")}).status_code == 400
    buf = io.BytesIO()
    Image.new("RGB", (640, 480), (20, 20, 20)).save(buf, "PNG")
    r = c.post("/api/snap", files={"photo": ("dark.png", buf.getvalue(), "image/png")})
    assert r.status_code == 201
    assert r.json()["action"] == "weigh"     # a black frame must not be accepted as food
