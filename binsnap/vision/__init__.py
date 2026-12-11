"""Photo -> grams.

- ``embedder``: a frozen MobileNetV3 image embedder (ONNX, runs on CPU).
- ``head``: a ridge regression from embeddings to log-mass, with a conformal
  interval and a novelty score. Trained and evaluated on Nutrition5k (see ``eval/``).
- ``kitchen``: what the app learns from one kitchen's own scale readings, and
  the rule that decides between "accept the photo" and "please weigh this one".
- ``itemizer``: optional Claude vision call that names what is in the photo.
"""
