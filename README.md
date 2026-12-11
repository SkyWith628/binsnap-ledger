# BinSnap Ledger

**Photograph the food you're about to bin. Get grams and cost. When the photo isn't enough, BinSnap says "put this one on the scale" instead of guessing.**

Built for [Arbiter Hacks V1](https://arbiter-hacks-v1.devpost.com/), Theme Track: Rethinking Waste.

- Live demo: https://binsnap-ledger.deployxa.online (mirror: https://binsnap-ledger.onrender.com, free tier, first load can take about a minute)
- 2-minute video: https://youtu.be/78uStOILCQk
- For judges in a hurry: [JUDGES.md](JUDGES.md)

| The photo is enough | "Please weigh this one" |
|---|---|
| ![A snap with its estimate, range and the scale reading revealed](docs/snap.jpg) | ![A cold-start kitchen being asked for the scale](docs/weigh.jpg) |

## The problem

Kitchens that measure what they throw away cut it roughly in half. Winnow reports that its commercial-kitchen customers
reduce food waste by about 50% on average, and that before measuring they underestimated their waste by about half
([Ellen MacArthur Foundation case study](https://www.ellenmacarthurfoundation.org/circular-examples/winnow)). In a Leanpath
study with the Culinary Institute of America, tracking alone cut waste by about 60% in 16 weeks
([Leanpath](https://blog.leanpath.com/new-research-holds-promise-for-reducing-food-waste)).

Those systems are a connected scale and camera bolted above the bin. A school canteen or a 20-seat café does not buy one, so it
keeps guessing. Every other waste tool we found for small kitchens starts from sales or order records and asks staff to
type the waste in by hand. BinSnap fills in the missing input: **what was actually thrown away, measured with the phone
that is already in the kitchen.**

## Try it in two minutes

No account, no API key, no camera needed.

1. Open the live demo (or run it locally, below). You land on **Snap**.
2. Click any of the eight sample photos. They are real cafeteria dishes from Google's Nutrition5k dataset, drawn at random
   from the test split (not picked for looking good). In a few seconds you get an estimate in grams, a range, the cost, and a verdict:
   *the photo is enough* or *please weigh this one*.
3. Click **Use the dataset's scale reading** to reveal the true weight on the range bar, then **Log the scale weight**.
   The entry lands in the ledger and BinSnap learns from the difference.
4. Open **Manual log → Forget calibration (cold start)** and snap again: a kitchen it has never been checked in gets
   "Still learning this kitchen: please put this one on the scale" for its first five snaps.
5. **Ledger** shows kilograms, dollars and CO₂e by day, reason and item. **Prep plan** turns the surplus into tomorrow's
   quantities. **Evidence** shows how wrong the photos are.

On a phone, **Take or choose a photo** opens the camera.

## How wrong is a photo? We measured it.

Evaluated on 735 real dishes that were photographed from above and weighed on a scale
([Nutrition5k](https://github.com/google-research-datasets/Nutrition5k), Google Research, CC BY 4.0), none of them used for training.

![Photo-to-weight error against the baseline in a seen and an unseen kitchen](eval/figures/accuracy.svg)

<!-- results:start -->
Error is the mean absolute error as a percentage of the mean dish weight; brackets are 95% bootstrap intervals.

| | Kitchen seen in training | Kitchen never seen |
|---|---|---|
| Dishes (none used for training) | 507 | 228 |
| Always guess the usual weight | 58.2% | 51.2% |
| **BinSnap, one photo** | **19.8%** (18.1 to 21.5) | **31.1%** (28.1 to 34.4) |
| The same in grams | 39 g of a 199 g average dish | 50 g of 160 g |
| Total of 30 snaps is off by (median) | 3.7% | 4.8% |
| True weight inside the 90% range shown | 92.5% of the time | 90.8% |

- **A biased habit is caught and fixed fast.** Holding the phone 30% closer pushes error to 54.1%; after 5 scale readings it is down to 31.8%, after 20 to 29.3%.
- **The accept-or-weigh rule protects the ledger.** Replayed on 200 random sequences of 150 snaps in the unseen kitchen with the phone held closer, photos alone would have put the ledger total off by 29.8%. With the rule it is off by 3.6%, and 61% of snaps never touch a scale.
- **What did not work as hoped.** In a new kitchen with no bias, 100 scale readings only move error from 31.1% to 28.6%, and the rule sends 45% of snaps to the scale. Guessing which single photo is wrong is hard: dropping the least confident 40% improves error from 19.8% to 18.9%.
<!-- results:end -->

![Error after k scale readings](eval/figures/calibration.svg)

Full protocol and every table: [eval/RESULTS.md](eval/RESULTS.md). One command reproduces all of it from the public data: `make eval`.

## How it works

```
photo ──► 7 fixed crops ──► frozen MobileNetV3 embedder (11 MB, CPU) ──► ridge regression on log-grams
                                                                   │
              this kitchen's own scale readings ──► correction ────┤
                                                                   ▼
                                       grams + 90% range + accept / "please weigh"
                                                                   │
        item and reason (staff tap, or Claude reads the photo) ────┤
                                                                   ▼
                              ledger: kg, $, CO₂e by reason ──► tomorrow's prep quantities
```

- **Estimate** ([binsnap/vision/embedder.py](binsnap/vision/embedder.py), [head.py](binsnap/vision/head.py)).
  About 40 ms on one CPU core and 105 MB of memory, measured on our build machine. No GPU, no API key, no per-photo cost.
- **Range.** Split-conformal intervals from out-of-fold training residuals. The 90% range held the true weight 92.5% of
  the time on the test split and 90.8% in the unseen kitchen.
- **Accept or weigh** ([kitchen.py](binsnap/vision/kitchen.py)). Five rules, each with a plain sentence shown to staff:
  weigh the first five snaps in a new kitchen; weigh anything unlike what it has been checked on; weigh the hardest tenth;
  weigh everything while recent checks show a bias; and a routine spot check every fifth snap.
- **Kitchen memory.** Every scale reading corrects the estimates for that kitchen. This is what catches "the phone is always held closer".
- **Optional Claude reader** ([itemizer.py](binsnap/vision/itemizer.py)). With `ANTHROPIC_API_KEY` set, Claude names the
  food, matches it to the kitchen's item list and gives its own independent gram estimate. The app works fully without it.
- **Ledger and prep plan** ([service.py](binsnap/service.py), [recommend.py](binsnap/recommend.py)). For each item,
  prep the 85th percentile of what was actually used on that weekday. Items that often sell out are never cut.

Stack: Python, FastAPI, SQLite, numpy, onnxruntime, a dependency-free HTML/JS front end.

## Limits

- **Plates, not bins.** The evidence is for food photographed from above on a tray or plate. A top-down photo of a deep bin
  hides most of what is in it, so BinSnap asks for a photo of the food before it is tipped in. We have not yet tested bin photos.
- **One photo is off by a fifth to a third.** Good for ranking what is wasted and for weekly totals, not for billing by the gram.
- **Two cafeterias of one company.** Other cuisines, plates and cameras will be worse until the kitchen has weighed some of its own.
- **Calibration learns slowly.** It fixes a bias in about five readings; it does not quickly learn a new kitchen's dishes.
- **No measured waste reduction yet.** The demo ledger is synthetic. The claim that measuring cuts waste comes from the Winnow
  and Leanpath evidence above, not from BinSnap.

## Run it

```bash
pip install -r requirements.txt
uvicorn binsnap.app:create_app --factory        # http://127.0.0.1:8000
python -m pytest -q tests                        # 29 tests
```

or `docker build -t binsnap . && docker run -p 8000:8000 binsnap`. The model files are in the repository, so nothing is downloaded at start-up.

Optional: copy `.env.example` to `.env` and set `ANTHROPIC_API_KEY` to turn on the Claude photo reader.

## Reproduce the numbers

```bash
make eval    # downloads 3,490 overhead photos (1.4 GB), retrains, re-evaluates, redraws the figures, rewrites the tables
```

A few minutes of CPU time after the download. `tests/test_docs.py` fails if the numbers in this README differ from `eval/results/results.json`.
`python -m eval.llm_arm` runs the same test for Claude's own gram estimates (needs a key; prints the cost first).

## What's next

1. Bin and tray photos from a real kitchen with scale weights, to measure the gap this README can only warn about.
2. A four-week pilot in one canteen. Success is defined in advance: kilograms of food waste per cover, weeks 3 and 4 against weeks 1 and 2.
3. Use the disagreement between the on-device estimate and Claude's as a second "please weigh" signal, if the measurement supports it.

## Data and licences

Code: MIT. Sample photos and the trained weights derive from Nutrition5k (Google Research, CC BY 4.0). The image embedder is
MediaPipe's MobileNetV3-Large (Apache 2.0). Details in [NOTICE.md](NOTICE.md).
