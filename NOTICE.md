# Third-party data and models

**Nutrition5k**: Thames et al., "Nutrition5k: Towards Automatic Nutritional Understanding of Generic Food", CVPR 2021.
Google Research, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). https://github.com/google-research-datasets/Nutrition5k
- `binsnap/samples/sample*.jpg` are overhead RGB photos from its official test split, re-encoded as JPEG.
  `manifest.json` lists each dish id, its scale weight and its main ingredients as given in the dataset.
- `binsnap/samples/demo_calibration.npz` holds features and scale weights of six further test dishes.
- `binsnap/models/mass_head.npz` is a regression fitted on its training split (cafeteria 1).
- `eval/overhead_ids.txt` lists the dish ids that have an overhead photo.

**MobileNetV3-Large image embedder**: from Google's MediaPipe model collection
(`mediapipe-models/image_embedder/mobilenet_v3_large/float32/1`), Apache License 2.0. Converted from TFLite to ONNX with
tf2onnx, weights unchanged: `binsnap/models/mobilenet_v3_large_embedder.onnx`.

**Fonts**: Bricolage Grotesque and Figtree, SIL Open Font License, loaded from Google Fonts.

The ledger history in the demo is synthetic (`binsnap/seed.py`).
