"""Pick the demo photos: a seeded random draw from the Nutrition5k test split.

Not hand-picked: the first 8 of the draw become the sample buttons in the app
(whatever their error turns out to be), the next 6 pre-calibrate the demo kitchen.

    python -m eval.make_samples
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from binsnap.vision.embedder import default_embedder, load_image
from binsnap.vision.head import MassHead

from . import n5k
from .run_eval import SEED

OUT = Path(__file__).resolve().parent.parent / "binsnap" / "samples"
# demo canteen item per dominant ingredient (from the dataset's own ingredient labels)
ITEM_FOR = {
    "sweet potato": "Rice, potatoes & grains", "berries": "Cut fruit", "beef": "Hot protein",
    "cantaloupe": "Cut fruit", "green beans": "Cooked vegetables", "raspberries": "Cut fruit",
    "salmon": "Hot protein", "corn on the cob": "Cooked vegetables",
}


def main() -> None:
    test = [d for d in n5k.load_dishes() if d.split == "test"]
    pick = np.random.default_rng(SEED).choice(len(test), 14, replace=False)
    head, emb = MassHead.load(), default_embedder()
    manifest, calib = [], {"z": [], "log_pred": [], "difficulty": [], "grams": []}
    for rank, i in enumerate(pick):
        d = test[i]
        img = load_image(n5k.image_path(d.id))
        top = sorted(d.ingredients, key=lambda x: -x[1])[:3]
        if rank < 8:
            name = f"sample{rank + 1}.jpg"
            img.save(OUT / name, "JPEG", quality=88)
            manifest.append({
                "file": name, "dish_id": d.id, "scale_grams": round(d.grams, 1),
                "label": " + ".join(n for n, _ in top[:2]),
                "ingredients": [{"name": n, "grams": round(g, 1)} for n, g in top],
                "suggest_item": ITEM_FOR.get(top[0][0]),
            })
        else:
            est = head.estimate(emb.embed(img))
            calib["z"].append(est.z); calib["log_pred"].append(est.log_grams)
            calib["difficulty"].append(est.difficulty); calib["grams"].append(d.grams)
    (OUT / "manifest.json").write_text(json.dumps({
        "source": "Nutrition5k (Google Research), CC BY 4.0, official RGB test split",
        "selection": f"first 8 of a seeded random draw (seed {SEED}); not hand-picked",
        "samples": manifest}, indent=1))
    np.savez(OUT / "demo_calibration.npz", **{k: np.array(v, dtype=np.float32) for k, v in calib.items()})
    print(json.dumps(manifest, indent=1)[:600])


if __name__ == "__main__":
    main()
