"""Train the mass head on the Nutrition5k training split and evaluate it.

    python -m eval.featurize --shift   # once
    python -m eval.run_eval            # -> binsnap/models/mass_head.npz, eval/results/results.json

Protocol (fixed before looking at test numbers; see eval/RESULTS.md):
- Train: official RGB train split, cafeteria 1 only.
- Same-kitchen test: the whole official RGB test split (all cafeteria 1). No sampling.
- Unseen kitchen: every cafeteria-2 dish (none are in the official splits or in training).
- Model selection (ridge lambda, features) used 5-fold CV inside the training split only.
- All randomness is seeded; bootstrap CIs use 2,000 resamples of dishes.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from binsnap.vision.head import Estimate, MassHead
from binsnap.vision import kitchen as K

from . import n5k

OUT = Path(__file__).resolve().parent / "results" / "results.json"
SEED = 20261221
B = 2000


def boot_ci(fn, n, rng, b=B):
    stats = np.array([fn(rng.integers(0, n, n)) for _ in range(b)])
    return [float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))]


def accuracy(pred, true, rng, base=None):
    ae = np.abs(pred - true)
    out = {
        "n": int(len(true)),
        "mean_true_g": float(true.mean()),
        "mae_g": float(ae.mean()), "mae_g_ci": boot_ci(lambda i: ae[i].mean(), len(true), rng),
        "mae_pct_of_mean": float(ae.mean() / true.mean() * 100),
        "mae_pct_of_mean_ci": boot_ci(lambda i: ae[i].mean() / true[i].mean() * 100, len(true), rng),
        "median_ape_pct": float(np.median(ae / true) * 100),
        "median_ape_pct_ci": boot_ci(lambda i: np.median(ae[i] / true[i]) * 100, len(true), rng),
        "bias_g": float((pred - true).mean()),
    }
    if base is not None:
        be = np.abs(base - true)
        out["mae_reduction_vs_baseline_pct"] = float((1 - ae.mean() / be.mean()) * 100)
        out["mae_reduction_vs_baseline_pct_ci"] = boot_ci(lambda i: (1 - ae[i].mean() / be[i].mean()) * 100, len(true), rng)
    return out


def totals(pred, true, rng, group=30, reps=5000):
    errs = []
    for _ in range(reps):
        g = rng.choice(len(true), group, replace=False)
        errs.append(abs(pred[g].sum() - true[g].sum()) / true[g].sum() * 100)
    return {"group": group, "median_abs_err_pct": float(np.median(errs)), "p90_abs_err_pct": float(np.percentile(errs, 90))}


def intervals(head, lp, Z, true):
    d = head.difficulty(Z)
    out = {}
    for lvl, q in head.q.items():
        lo, hi = np.exp(lp - q * d), np.exp(lp + q * d)
        out[f"{int(lvl * 100)}"] = {"coverage_pct": float(((true >= lo) & (true <= hi)).mean() * 100),
                                    "median_hi_over_lo": float(np.median(hi / lo))}
    return out


def risk_coverage(head, lp, Z, true):
    order = np.argsort(head.difficulty(Z))          # most confident first
    ae = np.abs(np.exp(lp) - true)[order]
    t = true[order]
    rows = []
    for keep in (1.0, 0.9, 0.8, 0.7, 0.6, 0.5):
        n = int(round(len(t) * keep))
        rows.append({"kept_pct": keep * 100, "mae_pct_of_mean": float(ae[:n].mean() / t[:n].mean() * 100),
                     "median_ape_pct": float(np.median(ae[:n] / t[:n]) * 100)})
    return rows


def calibration_curve(head, lp, Z, true, rng, ks=(0, 3, 5, 10, 20, 50, 100), reps=200):
    """Per-photo error on the kitchen's remaining photos after k scale readings."""
    d = head.difficulty(Z)
    rows = []
    for k in ks:
        vals = []
        for _ in range(reps if k else 1):
            sel = rng.choice(len(true), k, replace=False)
            rest = np.setdiff1d(np.arange(len(true)), sel)
            kit = K.Kitchen(head)
            for i in sel:
                kit.add_reading(Estimate(lp[i], d[i], 0.0, Z[i]), true[i])
            c = kit._coef()
            corr = 0.0 if c is None else c[0] + Z[rest] @ c[1:]
            p = np.exp(lp[rest] + corr)
            vals.append(np.abs(p - true[rest]).mean() / true[rest].mean() * 100)
        rows.append({"k": k, "mae_pct_of_mean": float(np.mean(vals)),
                     "p2_5": float(np.percentile(vals, 2.5)), "p97_5": float(np.percentile(vals, 97.5))})
    return rows


def simulate_policy(head, lp, Z, true, rng, length=150, reps=200):
    """Replay the app's accept / weigh rule on random streams of one kitchen's photos."""
    d = head.difficulty(Z)
    segs = [(0, 10), (10, 30), (30, 75), (75, 150)]
    weigh = np.zeros((reps, length), bool)
    reasons: dict[str, int] = {}
    acc_ape, cover, ledger_err, photo_only_err, late_ledger_err = [], [], [], [], []
    for r in range(reps):
        idx = rng.choice(len(true), length, replace=False)
        kit = K.Kitchen(head)
        logged = np.zeros(length)
        for t, i in enumerate(idx):
            ref = kit.kitchen_ref()
            est = Estimate(lp[i], d[i], float(head.novelty(Z[i], ref if len(ref) else None)[0]), Z[i])
            dec = kit.decide(est)
            reasons[dec.reason] = reasons.get(dec.reason, 0) + 1
            if dec.action == "weigh":
                weigh[r, t] = True
                logged[t] = true[i]
                kit.add_reading(est, true[i], dec.grams)
            else:
                logged[t] = dec.grams
                acc_ape.append(abs(dec.grams - true[i]) / true[i])
                cover.append(dec.lo <= true[i] <= dec.hi)
        tt = true[idx]
        ledger_err.append(abs(logged.sum() - tt.sum()) / tt.sum() * 100)
        late_ledger_err.append(abs(logged[30:].sum() - tt[30:].sum()) / tt[30:].sum() * 100)
        photo_only_err.append(abs(np.exp(lp[idx]).sum() - tt.sum()) / tt.sum() * 100)
    total = sum(reasons.values())
    return {
        "stream_length": length, "streams": reps,
        "weigh_rate_pct": float(weigh.mean() * 100),
        "weigh_rate_by_segment_pct": [{"snaps": f"{a + 1}-{b}", "pct": float(weigh[:, a:b].mean() * 100)} for a, b in segs],
        "reasons_pct": {k: v / total * 100 for k, v in sorted(reasons.items())},
        "accepted_median_ape_pct": float(np.median(acc_ape) * 100),
        "accepted_interval_coverage_pct": float(np.mean(cover) * 100),
        "ledger_total_abs_err_pct_median": float(np.median(ledger_err)),
        "ledger_total_abs_err_pct_p90": float(np.percentile(ledger_err, 90)),
        "ledger_total_after_30_abs_err_pct_median": float(np.median(late_ledger_err)),
        "photo_only_total_abs_err_pct_median": float(np.median(photo_only_err)),
        "photo_only_total_abs_err_pct_p90": float(np.percentile(photo_only_err, 90)),
    }


def main() -> None:
    rng = np.random.default_rng(SEED)
    dishes = {d.id: d for d in n5k.load_dishes()}
    z = np.load(n5k.CACHE / "emb.npz")
    ids = [str(i) for i in z["ids"]]
    E = z["emb"].astype(np.float32)
    grams = np.array([dishes[i].grams for i in ids])
    split = np.array([dishes[i].split for i in ids])
    cafe = np.array([dishes[i].cafe for i in ids])
    tr = (split == "train") & (cafe == 1)
    te = (split == "test") & (cafe == 1)
    c2 = cafe == 2
    assert not (c2 & (split != "none")).any(), "cafe2 must be outside the official splits"

    # capture sessions: dishes photographed within 10 minutes of each other (ids are unix times)
    stamps = np.array([int(i.split("_")[1]) for i in ids])
    order = np.argsort(stamps)
    session = np.empty(len(ids), int)
    session[order] = np.cumsum(np.r_[0, np.diff(stamps[order]) > 600])
    head = MassHead.fit(E[tr], grams[tr], seed=SEED, groups=session[tr],
                        note="Nutrition5k official RGB train split, cafeteria 1, overhead RGB")
    head.save()
    head = MassHead.load()  # evaluate exactly what ships (float32 / float16 rounding included)

    base = float(np.median(grams[tr]))
    res: dict = {
        "dataset": {"name": "Nutrition5k overhead RGB", "license": "CC BY 4.0",
                    "url": "https://github.com/google-research-datasets/Nutrition5k",
                    "n_overhead": len(ids), "n_train": int(tr.sum()), "n_test": int(te.sum()), "n_cafe2": int(c2.sum())},
        "seed": SEED, "bootstrap": B,
        "model": {k: head.meta[k] for k in ("lambda", "n_train", "cv_mae_pct_of_mean", "conformal_q", "grouped_cv")},
        "baseline_train_median_g": base,
        "policy": {k: getattr(K, k) for k in ("WARMUP_READINGS", "SPOT_CHECK_EVERY", "DRIFT_WINDOW", "DRIFT_BIAS")},
    }
    sets = {}
    for name, mask in (("same_kitchen_test", te), ("unseen_kitchen", c2)):
        lp, Z = head.project(E[mask])
        t = grams[mask]
        sets[name] = (lp, Z, t)
        res[name] = {
            "baseline": accuracy(np.full(len(t), base), t, rng),
            "photo": accuracy(np.exp(lp), t, rng, base=np.full(len(t), base)),
            "totals_30": totals(np.exp(lp), t, rng),
            "intervals": intervals(head, lp, Z, t),
            "risk_coverage": risk_coverage(head, lp, Z, t),
            "novelty_flag_rate_pct": float((head.novelty(Z) > head.novelty_tau).mean() * 100),
        }

    lp, Z, t = sets["unseen_kitchen"]
    res["calibration_unseen_kitchen"] = calibration_curve(head, lp, Z, t, rng)
    res["policy_unseen_kitchen"] = simulate_policy(head, lp, Z, t, rng)

    # semi-synthetic habit shift: the same real photos, phone held ~30% closer (central 70% crop)
    zc = np.load(n5k.CACHE / "emb_closer.npz")
    cid = [str(i) for i in zc["ids"]]
    Ec = zc["emb"].astype(np.float32)
    gc = np.array([dishes[i].grams for i in cid])
    cc2 = np.array([dishes[i].cafe == 2 for i in cid])
    shift = {}
    for name, mask in (("same_kitchen_test", ~cc2), ("unseen_kitchen", cc2)):
        lp, Z = head.project(Ec[mask])
        shift[name] = {"photo": accuracy(np.exp(lp), gc[mask], rng),
                       "novelty_flag_rate_pct": float((head.novelty(Z) > head.novelty_tau).mean() * 100),
                       "calibration": calibration_curve(head, lp, Z, gc[mask], rng),
                       "policy": simulate_policy(head, lp, Z, gc[mask], rng)}
    res["closer_phone_shift"] = {"keep_fraction": 0.7, **shift}

    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(res, indent=1))
    s, u = res["same_kitchen_test"], res["unseen_kitchen"]
    print(f"same kitchen : MAE {s['photo']['mae_g']:.1f} g = {s['photo']['mae_pct_of_mean']:.1f}% of mean "
          f"(baseline {s['baseline']['mae_pct_of_mean']:.1f}%)")
    print(f"unseen kitchen: MAE {u['photo']['mae_g']:.1f} g = {u['photo']['mae_pct_of_mean']:.1f}% of mean "
          f"(baseline {u['baseline']['mae_pct_of_mean']:.1f}%)")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
