"""Second arm: how well does Claude estimate grams from the same photos?

Needs ANTHROPIC_API_KEY (or `ant auth login`). Costs real money, so it prints an
estimate and stops unless you pass --yes.

    python -m eval.llm_arm                 # show the plan and the cost estimate
    python -m eval.llm_arm --yes           # run on the fixed 300-dish sample
    python -m eval.llm_arm --yes --model claude-haiku-5-5

It calls the exact function the app uses (binsnap.vision.itemizer.read_photo), on a
fixed, seeded sample: 200 dishes of the official test split + 100 from the unseen
cafeteria. Raw answers are cached in eval/cache/ so a rerun costs nothing. Output:
eval/results/llm_<model>.json with the same metrics as run_eval, plus the average of
the two estimators and what their disagreement is worth as an abstention signal.
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from binsnap.vision import itemizer
from binsnap.vision.embedder import load_image
from binsnap.vision.head import MassHead

from . import n5k
from .run_eval import B, SEED, accuracy

# $ per million tokens (input, output), list prices at the time of writing; check before a big run
PRICES = {"claude-opus-5-5": (4.0, 20.0), "claude-sonnet-5-5": (2.0, 10.0), "claude-haiku-5-5": (0.10, 0.50)}
EST_IN, EST_OUT = 1900, 450   # rough tokens per photo: 1024px image + prompt; short JSON + brief thinking


def sample_ids() -> list[n5k.Dish]:
    dishes = n5k.load_dishes()
    rng = np.random.default_rng(SEED)
    test = [d for d in dishes if d.split == "test"]
    cafe2 = [d for d in dishes if d.cafe == 2]
    return [test[i] for i in rng.choice(len(test), 200, replace=False)] + \
           [cafe2[i] for i in rng.choice(len(cafe2), 100, replace=False)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=itemizer.DEFAULT_MODEL)
    ap.add_argument("--yes", action="store_true", help="actually call the API")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    dishes = sample_ids()
    cache_path = n5k.CACHE / f"llm_{args.model}.jsonl"
    cache = {}
    if cache_path.exists():
        cache = {r["id"]: r for r in map(json.loads, cache_path.read_text().splitlines())}
    todo = [d for d in dishes if d.id not in cache]
    pin, pout = PRICES.get(args.model, (None, None))
    est = None if pin is None else len(todo) * (EST_IN * pin + EST_OUT * pout) / 1e6
    print(f"{len(dishes)} dishes, {len(todo)} not cached, model {args.model}, "
          f"estimated cost {'unknown' if est is None else f'${est:.2f}'}")
    if todo and not args.yes:
        print("Dry run. Pass --yes to call the API.")
        return

    def one(d: n5k.Dish) -> dict:
        out = itemizer.read_photo(load_image(n5k.image_path(d.id)), [], model=args.model)
        r = out["reading"]
        return {"id": d.id, "grams": r.grams if r else None, "confident": r.confident if r else None,
                "description": r.description if r else None, "error": out["error"], "usage": out["usage"]}

    if todo:
        n5k.fetch_images([d.id for d in todo])
        with ThreadPoolExecutor(args.workers) as ex, open(cache_path, "a") as fh:
            for rec in ex.map(one, todo):
                if rec["error"] is None:        # failed calls are retried on the next run
                    fh.write(json.dumps(rec) + "\n")
                cache[rec["id"]] = rec

    ok = [d for d in dishes if cache.get(d.id, {}).get("grams")]
    z = np.load(n5k.CACHE / "emb.npz")
    row = {str(i): k for k, i in enumerate(z["ids"])}
    head = MassHead.load()
    lp, _ = head.project(z["emb"][[row[d.id] for d in ok]].astype(np.float32))
    ours, llm = np.exp(lp), np.array([cache[d.id]["grams"] for d in ok], float)
    true = np.array([d.grams for d in ok])
    cafe2 = np.array([d.cafe == 2 for d in ok])
    rng = np.random.default_rng(SEED)
    res = {"model": args.model, "n_requested": len(dishes), "n_answered": len(ok), "bootstrap": B,
           "tokens": {k: int(sum(cache[d.id]["usage"].get(k, 0) for d in ok)) for k in ("input_tokens", "output_tokens")}}
    if pin is not None:
        res["cost_usd_per_photo"] = (res["tokens"]["input_tokens"] * pin + res["tokens"]["output_tokens"] * pout) / 1e6 / max(len(ok), 1)
    for name, mask in (("same_kitchen_test", ~cafe2), ("unseen_kitchen", cafe2)):
        t = true[mask]
        both = np.sqrt(ours[mask] * llm[mask])     # geometric mean of the two estimates
        gap = np.abs(np.log(ours[mask] / llm[mask]))
        keep = gap <= np.quantile(gap, 0.7)        # drop the 30% where the two disagree most
        res[name] = {
            "binsnap": accuracy(ours[mask], t, rng), "claude": accuracy(llm[mask], t, rng),
            "average_of_both": accuracy(both, t, rng),
            "average_of_both_when_they_agree_70pct": accuracy(both[keep], t[keep], rng),
            "claude_not_confident_pct": float(np.mean([not cache[d.id]["confident"] for d, m in zip(ok, mask) if m]) * 100),
        }
    out = Path(__file__).resolve().parent / "results" / f"llm_{args.model}.json"
    out.write_text(json.dumps(res, indent=1))
    for k in ("same_kitchen_test", "unseen_kitchen"):
        print(k, {a: round(res[k][a]["mae_pct_of_mean"], 1) for a in ("binsnap", "claude", "average_of_both")})
    print("wrote", out)


if __name__ == "__main__":
    main()
