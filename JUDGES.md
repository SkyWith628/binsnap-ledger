# For judges

**One sentence.** BinSnap Ledger measures food waste with the phone a small kitchen already has: a photo gives grams and cost,
and when a photo isn't enough it asks for the scale instead of inventing a number.

**Two minutes.** Open the live demo, click a sample photo, click *Use the dataset's scale reading*, log it. Then
*Manual log → Forget calibration* and click another sample to see it refuse to guess. Steps with detail: [README](README.md#try-it-in-two-minutes).
No account, key or camera needed.

## Against the Theme Track rubric

### Impact on the waste problem (35)
- Target: food waste in small commercial and institutional kitchens that cannot justify a connected scale-and-camera system.
- Mechanism with outside evidence: measurement itself is what reduces kitchen waste (about 50% at Winnow's customers,
  about 60% in Leanpath's CIA study; sources in the README). BinSnap removes the hardware cost of measuring.
- The output is an operating decision, not a chart: tomorrow's prep quantity per item, with the expected saving and the stock-out risk.
- What we do not claim: a measured reduction. No kitchen has used it yet. The pilot and its success metric
  (kg of waste per cover, weeks 3 and 4 against weeks 1 and 2) are defined in the README.

### Technical execution (25)
- Photo-to-weight error measured on public data with held-out test sets, a baseline, bootstrap confidence intervals and a
  kitchen never seen in training: [eval/RESULTS.md](eval/RESULTS.md).
- Conformal ranges with measured coverage (92.5% and 90.8% against a 90% target).
- An explicit abstention rule, replayed on held-out data, including a simulated bias it has to catch.
- Negative results are reported next to the positive ones (slow calibration, weak per-photo confidence).
- 29 tests. Two of them fail if a number in the README or RESULTS.md differs from the results file.
- `make eval` reproduces every number from the public dataset.

### Feasibility (20)
- Hardware: a phone. Inference: about 40 ms on one CPU core, 105 MB of memory, 14 MB of model files, no GPU.
- Cost per photo: zero without the optional Claude reader. The whole app runs without any API key.
- One Docker image; deployed on Deployxa with a Render mirror.
- Staff workflow is one photo and two taps. The scale is asked for only when a stated rule fires.

### Presentation (20)
- [README](README.md) with the two-minute path, figures and limits; this page; the video linked from the README.

## Where to look in the code

| What | File |
|---|---|
| Image embedder and crops | `binsnap/vision/embedder.py` |
| Regression, ranges, novelty | `binsnap/vision/head.py` |
| Kitchen calibration and the accept-or-weigh rule | `binsnap/vision/kitchen.py` |
| Optional Claude reader | `binsnap/vision/itemizer.py` |
| Snap flow and ledger | `binsnap/snap.py`, `binsnap/service.py` |
| Prep recommendations | `binsnap/recommend.py` |
| Evaluation | `eval/run_eval.py`, `eval/RESULTS.md` |
