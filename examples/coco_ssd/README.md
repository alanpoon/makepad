# COCO object detection (SSD MobileNet v2 FPNLite)

Runs a COCO detector on `makepad-ggml` via Metal and draws a box per object,
colored by class.

```
cargo run -p makepad-example-coco-ssd -- \
  examples/coco_ssd/assets/scene.jpg examples/coco_ssd/model
```

Both arguments are optional and default to those paths.

## What it does

* SSD MobileNet v2 **FPNLite**, 256x256 input, 90 COCO classes
* 12276 anchors across five pyramid levels (strides 8..128), 9 per cell
* `FasterRcnnBoxCoder` decoding, then greedy NMS **per class**, so a person in
  front of a car does not suppress the car
* ~90 ms per frame on Metal

On the bundled photo it reports `person 0.97`.

## How the decode works

The model exports raw heads — the usual `TFLite_Detection_PostProcess` custom
op is absent — so everything after the graph lives in `src/ssd.rs`:

1. **Anchors** (`build_anchors`) reproduce TensorFlow's
   `multiscale_grid_anchor_generator`: per level, one cell per stride and 9
   anchors per cell (3 octave scales x 3 aspect ratios 1, 2, 1/2), base size 4
   strides. The count is checked against the model at load time.
2. **Box decoding** applies the `FasterRcnnBoxCoder` variances — centers
   divided by 10, log-sizes by 5 — against each anchor.
3. **Scores are already probabilities.** The graph ends in a `LOGISTIC`.
   Applying a sigmoid again squashes everything toward 0.5 and destroys the
   ranking; that bug produced "tennis racket 0.52 / frisbee 0.52" noise before
   it was fixed.
4. Class 0 is background and is never emitted; COCO ids run to 90 with gaps,
   so `labels.rs` is indexed directly rather than compacted.

## Getting the model

```
curl -L -o ssd_mobilenet_v2.tflite \
  "https://storage.googleapis.com/mediapipe-models/object_detector/ssd_mobilenet_v2/float32/1/ssd_mobilenet_v2.tflite"

pip install tflite numpy
python3 ../../libs/nn_graph/tools/convert_tflite.py ssd_mobilenet_v2.tflite \
  -o model/ --name coco_ssd_mobilenet_v2
mv model/movenet.json model/coco_ssd.json
mv model/movenet.safetensors model/coco_ssd.safetensors
```

It converts with no new ops — the graph vocabulary built for the pose and hand
examples already covers it (203 layers, 338 tensors, 12.9 MB).

## Known limitations

* **Anchors are hard-coded** for this levels-3..7, 9-per-cell layout. Another
  SSD export needs the constants at the top of `ssd.rs` changed; the anchor
  count is validated against the model and fails loudly on a mismatch.
* **Plain greedy NMS**, not soft- or weighted-NMS.
* **Not diffed against TFLite.** The top detection is right on the bundled
  photo, but coordinates have not been compared against the reference runtime
  the way the MoveNet example was.
* `efficientdet_lite0` converts too (263 layers, 320x320, 19206 anchors), but
  this example does not run it: its anchor layout and label indexing differ
  from SSD MobileNet v2. The graph side is done; only the decode constants
  would need adding.

## Tests

```
cargo test -p makepad-example-coco-ssd
```

Unit tests cover the anchor layout (count, centering, aspect-ratio area
preservation), box decoding (identity encoding reproduces the anchor; shifts
and log-scales apply correctly), background suppression, per-class NMS and its
cap, the label table including id gaps, and the overlay. An integration test
runs the real model on the bundled photo and asserts the top detection is a
person with a non-degenerate box.
