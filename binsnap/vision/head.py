"""Embedding -> grams, with an honest interval.

A ridge regression on log-mass over standardized embeddings. Everything is
plain numpy so the shipped model is a 3 MB ``.npz`` and the fit is reproducible.

Besides the point estimate the head carries three things the app needs to say
"I'm not sure":

- a *difficulty* model (ridge on the log of out-of-fold absolute residuals) that
  widens the interval for photos that look like ones it got wrong in training;
- conformal quantiles of ``|residual| / difficulty`` from out-of-fold predictions,
  which turn the difficulty into an interval with a measured coverage;
- the 64 leading principal components of the training embeddings, used for a
  novelty score (distance to the nearest known photos) and by the per-kitchen
  correction in ``kitchen.py``.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

HEAD_PATH = Path(__file__).resolve().parent.parent / "models" / "mass_head.npz"
PCA_DIM = 64
LAMBDAS = (300.0, 1000.0, 3000.0, 10000.0)
DIFF_LAMBDA = 30.0
DIFF_FLOOR = 0.05          # log units; keeps log|residual| finite
LEVELS = (0.8, 0.9)
NOVELTY_K = 5


def _dual_ridge(S_tr: np.ndarray, y: np.ndarray, lam: float) -> tuple[np.ndarray, float]:
    """Ridge with an unpenalized intercept, solved in the n x n dual (n << d)."""
    b = float(y.mean())
    a = np.linalg.solve(S_tr @ S_tr.T + lam * np.eye(len(y)), y - b)
    return S_tr.T @ a, b


def _folds(n: int, k: int, seed: int, groups: np.ndarray | None = None) -> np.ndarray:
    """Fold index per row. With ``groups``, rows of one group always share a fold."""
    rng = np.random.default_rng(seed)
    if groups is None:
        return rng.permutation(n) % k
    uniq, inv = np.unique(groups, return_inverse=True)
    return (rng.permutation(len(uniq)) % k)[inv]


def cv_residuals(E: np.ndarray, y: np.ndarray, lam: float, folds: np.ndarray) -> np.ndarray:
    """Out-of-fold log residuals (true - predicted); standardization refit per fold."""
    k = int(folds.max()) + 1
    res = np.zeros(len(y))
    for f in range(k):
        tr, te = folds != f, folds == f
        mu, sd = E[tr].mean(0), E[tr].std(0) + 1e-6
        w, b = _dual_ridge((E[tr] - mu) / sd, y[tr], lam)
        res[te] = y[te] - (((E[te] - mu) / sd) @ w + b)
    return res


def _small_ridge(F: np.ndarray, t: np.ndarray, lam: float) -> np.ndarray:
    """Primal ridge for low-dimensional features; column 0 is the intercept."""
    R = np.eye(F.shape[1]) * lam
    R[0, 0] = 1e-6
    return np.linalg.solve(F.T @ F + R, F.T @ t)


def _knn_novelty(z: np.ndarray, ref: np.ndarray, k: int = NOVELTY_K, exclude_self: bool = False) -> np.ndarray:
    """Mean cosine distance to the k nearest reference points (rows are unit vectors)."""
    sim = z @ ref.T
    if exclude_self:
        np.fill_diagonal(sim, -np.inf)
    top = -np.partition(-sim, k - 1, axis=1)[:, :k]
    return 1.0 - top.mean(axis=1)


def _unit(z: np.ndarray) -> np.ndarray:
    return z / (np.linalg.norm(z, axis=-1, keepdims=True) + 1e-12)


@dataclass
class Estimate:
    log_grams: float        # global model, before any kitchen correction
    difficulty: float       # predicted |log error| scale for this photo
    novelty: float          # distance to the nearest training photos
    z: np.ndarray           # 64-d whitened PCA coordinates


class MassHead:
    def __init__(self, arrays: dict):
        self.mu = arrays["mu"].astype(np.float64)
        self.sd = arrays["sd"].astype(np.float64)
        self.w = arrays["w"].astype(np.float64)
        self.b = float(arrays["b"])
        self.pca = arrays["pca"].astype(np.float64)            # (d, 64), already whitened
        self.train_z = arrays["train_z"].astype(np.float64)    # unit rows
        self.diff_w = arrays["diff_w"].astype(np.float64)
        self.novelty_tau = float(arrays["novelty_tau"])
        self.meta = json.loads(str(arrays["meta"]))
        self.q = {float(k): float(v) for k, v in self.meta["conformal_q"].items()}
        self.diff_tau = float(self.meta["difficulty_tau"])

    # ---- fit ----
    @classmethod
    def fit(cls, E: np.ndarray, grams: np.ndarray, seed: int = 0, note: str = "",
            groups: np.ndarray | None = None) -> "MassHead":
        """``groups`` marks photos that must not be split across CV folds (e.g. one
        capture session: Nutrition5k re-photographs the same plate as items are added,
        and near-duplicates across folds would make the intervals too narrow)."""
        E = E.astype(np.float64)
        y = np.log(grams.astype(np.float64))
        n = len(y)
        folds = _folds(n, 5, seed, groups)
        # 1. choose lambda by 5-fold CV on the training data only
        cv = {lam: cv_residuals(E, y, lam, folds) for lam in LAMBDAS}
        cv_mae = {lam: float(np.abs(np.exp(y - r) - np.exp(y)).mean()) for lam, r in cv.items()}
        lam = min(cv_mae, key=cv_mae.get)
        r_cv = cv[lam]
        # 2. final point model on all training data
        mu, sd = E.mean(0), E.std(0) + 1e-6
        S = (E - mu) / sd
        w, b = _dual_ridge(S, y, lam)
        # 3. whitened PCA coordinates
        _, s, Vt = np.linalg.svd(S, full_matrices=False)
        pca = (Vt[:PCA_DIM].T / s[:PCA_DIM]) * np.sqrt(n)
        Z = S @ pca
        F = np.hstack([np.ones((n, 1)), Z])
        # 4. difficulty model, with its own out-of-fold predictions for the conformal scores
        t = np.log(np.abs(r_cv) + DIFF_FLOOR)
        d_cv = np.zeros(n)
        for f in range(5):
            d_cv[folds == f] = np.exp(F[folds == f] @ _small_ridge(F[folds != f], t[folds != f], DIFF_LAMBDA))
        diff_w = _small_ridge(F, t, DIFF_LAMBDA)
        scores = np.abs(r_cv) / d_cv
        q = {lvl: float(np.quantile(scores, min(1.0, lvl * (1 + 1 / n)))) for lvl in LEVELS}
        # 5. thresholds for "please weigh": the hardest 10% by predicted difficulty, and photos
        #    further from everything known than 99% of held-out training photos were
        diff_tau = float(np.quantile(d_cv, 0.9))
        Zu = _unit(Z)
        nov = np.zeros(n)
        for f in range(5):
            nov[folds == f] = _knn_novelty(Zu[folds == f], Zu[folds != f])
        tau = float(np.quantile(nov, 0.99))
        meta = {
            "lambda": lam, "cv_mae_g_by_lambda": cv_mae, "n_train": n, "conformal_q": q,
            "difficulty_tau": diff_tau, "grouped_cv": groups is not None,
            "cv_mae_pct_of_mean": float(cv_mae[lam] / np.exp(y).mean() * 100),
            "cv_abs_log_residual_median": float(np.median(np.abs(r_cv))), "note": note,
        }
        head = cls({"mu": mu, "sd": sd, "w": w, "b": np.float64(b), "pca": pca, "train_z": Zu,
                    "diff_w": diff_w, "novelty_tau": np.float64(tau), "meta": np.array(json.dumps(meta))})
        head.cv_residuals_ = r_cv
        return head

    # ---- io ----
    def save(self, path: str | Path = HEAD_PATH) -> None:
        np.savez_compressed(
            path, mu=self.mu.astype(np.float32), sd=self.sd.astype(np.float32), w=self.w.astype(np.float32),
            b=np.float64(self.b), pca=self.pca.astype(np.float32), train_z=self.train_z.astype(np.float16),
            diff_w=self.diff_w.astype(np.float32), novelty_tau=np.float64(self.novelty_tau),
            meta=np.array(json.dumps(self.meta)),
        )

    @classmethod
    def load(cls, path: str | Path = HEAD_PATH) -> "MassHead":
        with np.load(path, allow_pickle=False) as z:
            return cls({k: z[k] for k in z.files})

    # ---- predict ----
    def project(self, E: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (log-gram predictions, whitened PCA coords) for a batch."""
        S = (np.atleast_2d(E).astype(np.float64) - self.mu) / self.sd
        return S @ self.w + self.b, S @ self.pca

    def difficulty(self, Z: np.ndarray) -> np.ndarray:
        Z = np.atleast_2d(Z)
        return np.exp(np.hstack([np.ones((len(Z), 1)), Z]) @ self.diff_w)

    def novelty(self, Z: np.ndarray, extra_ref: np.ndarray | None = None) -> np.ndarray:
        """Distance to the nearest known photos: training set plus, optionally, this kitchen's own."""
        ref = self.train_z if extra_ref is None or len(extra_ref) == 0 else np.vstack([self.train_z, _unit(extra_ref)])
        return _knn_novelty(_unit(np.atleast_2d(Z)), ref)

    def estimate(self, emb: np.ndarray, extra_ref: np.ndarray | None = None) -> Estimate:
        lp, Z = self.project(emb)
        return Estimate(float(lp[0]), float(self.difficulty(Z)[0]), float(self.novelty(Z, extra_ref)[0]), Z[0])
