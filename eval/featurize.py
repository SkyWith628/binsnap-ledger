"""Download the overhead photos (about 1.4 GB) and embed them once.

    python -m eval.featurize            # -> eval/cache/emb.npz
    python -m eval.featurize --shift    # also embed the "phone held closer" variant of the test photos
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from PIL import Image

from . import n5k

CLOSER = 0.7  # keep the central 70% of the frame = phone held ~30% closer


def closer(img: Image.Image, keep: float = CLOSER) -> Image.Image:
    w, h = img.size
    cw, ch = int(w * keep), int(h * keep)
    return img.crop(((w - cw) // 2, (h - ch) // 2, (w + cw) // 2, (h + ch) // 2)).resize((w, h), Image.BILINEAR)


def _work(args):
    ids, shift = args
    from binsnap.vision.embedder import Embedder, load_image
    emb = Embedder()
    out = []
    for d in ids:
        img = load_image(n5k.image_path(d))
        out.append(emb.embed(closer(img) if shift else img))
    return out


def embed_all(ids: list[str], shift: bool = False, procs: int = 4) -> np.ndarray:
    chunks = [ids[i::procs * 2] for i in range(procs * 2)]
    with ProcessPoolExecutor(procs) as ex:
        res = list(ex.map(_work, [(c, shift) for c in chunks]))
    by_id = {d: e for c, r in zip(chunks, res) for d, e in zip(c, r)}
    return np.stack([by_id[d] for d in ids])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shift", action="store_true")
    args = ap.parse_args()
    dishes = n5k.load_dishes()
    ids = [d.id for d in dishes]
    got = n5k.fetch_images(ids)
    print(f"images: {got}/{len(ids)}")
    out = n5k.CACHE / "emb.npz"
    if not out.exists():
        np.savez(out, ids=np.array(ids), emb=embed_all(ids).astype(np.float16))
        print("wrote", out)
    if args.shift:
        out = n5k.CACHE / "emb_closer.npz"
        sub = [d.id for d in dishes if d.split == "test" or d.cafe == 2]
        np.savez(out, ids=np.array(sub), emb=embed_all(sub, shift=True).astype(np.float16))
        print("wrote", out)


if __name__ == "__main__":
    main()
