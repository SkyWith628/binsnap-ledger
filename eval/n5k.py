"""Nutrition5k access: metadata, official splits, overhead RGB photos.

Nutrition5k (Thames et al., CVPR 2021) is published by Google Research under
CC BY 4.0: https://github.com/google-research-datasets/Nutrition5k
Each dish was photographed from above on a tray in one of two real cafeterias
and weighed on a scale. We use the 3,490 dishes that have an overhead RGB photo.
"""
from __future__ import annotations

import csv
import subprocess
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

BASE = "https://storage.googleapis.com/nutrition5k_dataset/nutrition5k_dataset"
CACHE = Path(__file__).resolve().parent / "cache"
META_FILES = [
    "metadata/dish_metadata_cafe1.csv", "metadata/dish_metadata_cafe2.csv",
    "dish_ids/splits/rgb_train_ids.txt", "dish_ids/splits/rgb_test_ids.txt",
]
# The list of dishes that have an overhead photo comes from the bucket listing
# (gs://nutrition5k_dataset/nutrition5k_dataset/imagery/realsense_overhead/);
# we keep a copy so the evaluation set is pinned.
OVERHEAD_IDS = Path(__file__).resolve().parent / "overhead_ids.txt"


@dataclass(frozen=True)
class Dish:
    id: str
    grams: float
    cafe: int
    split: str          # "train" | "test" | "none" (official RGB split)
    ingredients: tuple  # ((name, grams), ...)


def _get(url: str, dest: Path) -> bool:
    if dest.exists() and dest.stat().st_size > 0:
        return True
    dest.parent.mkdir(parents=True, exist_ok=True)
    for _ in range(4):
        try:
            # curl honours the proxy / CA settings of locked-down environments
            subprocess.run(["curl", "-sf", "--retry", "3", "-o", str(dest), url], check=True)
            return True
        except Exception:
            try:
                urllib.request.urlretrieve(url, dest)
                return True
            except Exception:
                continue
    return False


def fetch_metadata() -> None:
    for f in META_FILES:
        if not _get(f"{BASE}/{f}", CACHE / "meta" / Path(f).name):
            raise RuntimeError(f"could not download {f}")


def image_path(dish_id: str) -> Path:
    return CACHE / "rgb" / f"{dish_id}.png"


def fetch_images(ids: list[str], workers: int = 24) -> int:
    def one(d):
        return _get(f"{BASE}/imagery/realsense_overhead/{d}/rgb.png", image_path(d))
    with ThreadPoolExecutor(workers) as ex:
        return sum(ex.map(one, ids))


def load_dishes() -> list[Dish]:
    fetch_metadata()
    meta = CACHE / "meta"
    train = set(meta.joinpath("rgb_train_ids.txt").read_text().split())
    test = set(meta.joinpath("rgb_test_ids.txt").read_text().split())
    rows = {}
    for cafe in (1, 2):
        with open(meta / f"dish_metadata_cafe{cafe}.csv", newline="") as fh:
            for r in csv.reader(fh):
                ingr = tuple((r[i + 1], float(r[i + 2])) for i in range(6, len(r) - 6, 7))
                rows[r[0]] = (float(r[2]), cafe, ingr)
    out = []
    for d in OVERHEAD_IDS.read_text().split():
        if d not in rows:
            continue
        g, cafe, ingr = rows[d]
        if g <= 0:
            continue
        out.append(Dish(d, g, cafe, "train" if d in train else "test" if d in test else "none", ingr))
    return out
