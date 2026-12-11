"""Documented numbers must be the measured ones."""
import json
import re
from pathlib import Path

from eval import make_report
from binsnap.vision.head import MassHead

ROOT = Path(__file__).resolve().parent.parent
R = json.loads((ROOT / "eval" / "results" / "results.json").read_text())


def test_readme_results_block_is_current():
    readme = (ROOT / "README.md").read_text()
    assert make_report.readme_block(R) in readme


def test_results_md_is_current():
    assert (ROOT / "eval" / "RESULTS.md").read_text() == make_report.results_md(R)


def test_readme_prose_numbers_match_results():
    readme = (ROOT / "README.md").read_text()
    n = R["same_kitchen_test"]["photo"]["n"] + R["unseen_kitchen"]["photo"]["n"]
    assert f"Evaluated on {n} real dishes" in readme
    for key in ("same_kitchen_test", "unseen_kitchen"):
        assert f"{R[key]['intervals']['90']['coverage_pct']:.1f}%" in readme
    n_tests = sum(len(re.findall(r"^def test_", p.read_text(), flags=re.M)) for p in (ROOT / "tests").glob("test_*.py"))
    assert f"# {n_tests} tests" in readme


def test_shipped_model_is_the_evaluated_one():
    head = MassHead.load()
    assert head.meta["lambda"] == R["model"]["lambda"]
    assert head.meta["n_train"] == R["dataset"]["n_train"]


def test_sample_manifest_matches_files():
    samples = ROOT / "binsnap" / "samples"
    manifest = json.loads((samples / "manifest.json").read_text())["samples"]
    assert len(manifest) == 8
    for s in manifest:
        assert (samples / s["file"]).exists() and s["scale_grams"] > 0
