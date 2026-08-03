//! EfficientDet-Lite0 through the same decode path.
//!
//! KNOWN BROKEN — ignored on purpose. The graph builds and runs, the anchor
//! count matches (19206) and the scores come out in 0..1, but the classes are
//! wrong: on `assets/scene.jpg` the TFLite reference reports class 0 (person)
//! at 0.940 on anchor 18494, while this path reports "dining table" ~0.97.
//!
//! Suspects, all three original ones now cleared by targeted tests:
//!   1. ~~`Op::Pool2d`~~ CLEARED -- `libs/ggml/tests/pool_2d.rs` pins max
//!      pooling against a CPU reference across padding, non-square windows,
//!      channels and batches.
//!   2. ~~Label mapping~~ CLEARED by inspection: class 0 is "person" under
//!      both the dense and the gapped reading, so it cannot produce class 66.
//!   3. ~~Non-integer nearest resize~~ CLEARED --
//!      `libs/ggml/tests/upscale_nearest.rs` matches TFLite's
//!      `floor(dst * in/out)` rule at 3->5 and at the integer ratios.
//!
//! Still open. The remaining candidates, untested:
//!   4. The class head's `reshape`: [1, H, W, 810] -> [1, N, 90] groups 9
//!      anchors x 90 classes per cell. The permute-then-reshape path is only
//!      proven for the palm detector's 18-wide rows, not for this grouping.
//!   5. Anchor ordering across levels or within a cell (scale-major vs
//!      ratio-major). The reference's best anchor is 18494, in the last
//!      level; a different nesting would pair the right scores with the
//!      wrong boxes.
//!
//! Un-ignore once the top detection is a person.
use makepad_example_coco_ssd::{image_io, ssd::CocoSsd};

#[test]
#[ignore = "EfficientDet decodes to the wrong classes; see the module comment"]
fn efficientdet_top_detection_is_the_person() {
    let dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let model = dir.join("model_effdet");
    if !model.join("coco_ssd.json").exists() {
        eprintln!("skipping: no converted efficientdet");
        return;
    }
    let net = match CocoSsd::load(&model) {
        Ok(n) => n,
        Err(e) => {
            eprintln!("skipping: {e}");
            return;
        }
    };
    assert_eq!(net.input_size(), 320);
    assert_eq!(net.num_anchors(), 19206);

    let bytes = std::fs::read(dir.join("assets/scene.jpg")).unwrap();
    let img = image_io::decode(&bytes).unwrap();
    let found = net.detect(&img.rgb, img.width, img.height).unwrap();

    for d in found.iter().take(5) {
        eprintln!("  {:>14} {:.3}  x[{:.3},{:.3}]", d.label, d.score, d.left, d.right);
    }
    assert!(!found.is_empty());
    // the reference gets person 0.940 here
    assert_eq!(found[0].label, "person", "top detection was {}", found[0].label);
}
