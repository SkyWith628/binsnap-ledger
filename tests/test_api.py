from fastapi.testclient import TestClient

from binsnap.app import create_app


def client(tmp_path):
    return TestClient(create_app(str(tmp_path / "t.db")))


def test_seeded_dashboard_and_plan(tmp_path):
    c = client(tmp_path)
    s = c.get("/api/summary").json()
    assert s["total_kg"] > 0 and s["total_cost"] > 0
    assert abs(s["total_co2e_kg"] - s["total_kg"] * 2.5) < 0.05
    plan = c.get("/api/plan").json()
    assert len(plan["days"]) == 7
    assert plan["projected_week"]["cost"] > 0
    actions = {r["name"]: r["action"] for r in plan["days"][0]["items"]}
    assert actions["Hot protein"] == "cut"
    assert actions["Cut fruit"] in ("keep", "raise")


def test_log_waste_updates_summary(tmp_path):
    c = client(tmp_path)
    before = c.get("/api/summary").json()["total_cost"]
    item = c.get("/api/items").json()[0]
    day = c.get("/api/meta").json()["latest_day"]
    r = c.post("/api/waste", json={"item_id": item["id"], "day": day, "qty": 5, "reason": "damaged"})
    assert r.status_code == 201
    after = c.get("/api/summary").json()["total_cost"]
    assert round(after - before, 2) == round(5 * item["unit_cost"], 2)


def test_validation(tmp_path):
    c = client(tmp_path)
    assert c.post("/api/waste", json={"item_id": 999, "day": "2026-12-01", "qty": 1, "reason": "damaged"}).status_code == 404
    assert c.post("/api/waste", json={"item_id": 1, "day": "2026-12-01", "qty": 1, "reason": "nope"}).status_code == 422
    assert c.post("/api/items", json={"name": "Bagel", "unit_cost": 0.5, "kg_per_unit": 0.1}).status_code == 201
