"""The photo -> grams pieces that don't need the image model."""
import numpy as np
import pytest

from binsnap.vision import kitchen as K
from binsnap.vision.head import Estimate, MassHead, _folds


def toy_head(n=400, d=120, seed=0):
    rng = np.random.default_rng(seed)
    E = rng.normal(size=(n, d))
    w = rng.normal(size=d) * 0.08
    grams = np.exp(5 + E @ w + rng.normal(scale=0.15, size=n))
    return MassHead.fit(E, grams, seed=seed), E, grams, rng


def test_head_learns_and_roundtrips(tmp_path):
    head, E, grams, _ = toy_head()
    lp, Z = head.project(E)
    err = np.median(np.abs(np.exp(lp) - grams) / grams)
    baseline = np.median(np.abs(np.median(grams) - grams) / grams)
    assert err < 0.7 * baseline
    assert Z.shape == (len(E), 64)
    head.save(tmp_path / "h.npz")
    again = MassHead.load(tmp_path / "h.npz")
    lp2, _ = again.project(E)
    assert np.allclose(lp, lp2, atol=1e-3)
    assert again.q[0.9] > again.q[0.8] > 0


def test_conformal_interval_covers_fresh_data():
    head, _, _, rng = toy_head(seed=1)
    rng2 = np.random.default_rng(1)
    E = rng2.normal(size=(400, 120)); w = rng2.normal(size=120) * 0.08   # same generator as toy_head(seed=1)
    Enew = rng.normal(size=(2000, 120))
    gnew = np.exp(5 + Enew @ w + rng.normal(scale=0.15, size=2000))
    lp, Z = head.project(Enew)
    half = head.q[0.9] * head.difficulty(Z)
    cover = np.mean(np.abs(np.log(gnew) - lp) <= half)
    assert 0.85 <= cover <= 0.97


def test_grouped_folds_keep_groups_together():
    groups = np.repeat(np.arange(50), 4)
    folds = _folds(200, 5, 0, groups)
    for g in range(50):
        assert len(set(folds[groups == g])) == 1


def est(log_grams=5.0, difficulty=0.2, novelty=0.0, z=None):
    return Estimate(log_grams, difficulty, novelty, np.zeros(64) if z is None else z)


def test_cold_kitchen_asks_for_scale_then_accepts():
    head, *_ = toy_head()
    kit = K.Kitchen(head)
    for _ in range(K.WARMUP_READINGS):
        d = kit.decide(est())
        assert (d.action, d.reason) == ("weigh", "calibrating")
        kit.add_reading(est(), float(np.exp(5.0)), d.grams)
    d = kit.decide(est(difficulty=head.diff_tau * 0.5))
    assert (d.action, d.reason) == ("accept", "ok")
    assert d.lo < d.grams < d.hi


def test_bias_is_detected_and_corrected():
    """A kitchen whose photos read 50% heavy: flagged as drift, then corrected."""
    head, *_ = toy_head()
    kit = K.Kitchen(head)
    true_log = 5.0 - np.log(1.5)
    for _ in range(K.WARMUP_READINGS):
        shown, _, _ = kit.predict(est())
        kit.add_reading(est(), float(np.exp(true_log)), shown)
    assert kit.decide(est(difficulty=0.01)).reason == "drift"
    for _ in range(20):
        shown, _, _ = kit.predict(est())
        kit.add_reading(est(), float(np.exp(true_log)), shown)
    grams, _, _ = kit.predict(est())
    assert abs(grams - np.exp(true_log)) / np.exp(true_log) < 0.05
    assert kit.decide(est(difficulty=0.01)).reason in ("ok", "spot_check")


def test_spot_check_cadence_and_abstentions():
    head, *_ = toy_head()
    kit = K.Kitchen(head)
    for _ in range(K.WARMUP_READINGS):
        kit.add_reading(est(), float(np.exp(5.0)), float(np.exp(5.0)))
    easy = est(difficulty=head.diff_tau * 0.5)
    reasons = [kit.decide(easy).reason for _ in range(K.SPOT_CHECK_EVERY)]
    assert reasons == ["ok"] * (K.SPOT_CHECK_EVERY - 1) + ["spot_check"]
    assert kit.decide(est(difficulty=head.diff_tau * 1.5)).reason == "uncertain"
    assert kit.decide(est(novelty=head.novelty_tau + 0.1)).reason == "novel"
