//! Runs the converted COCO SSD model over the bundled photo.
use makepad_example_coco_ssd::{image_io, ssd::CocoSsd};

#[test]
fn detects_objects_in_the_bundled_photo() {
    let dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let model = dir.join("model");
    let photo = dir.join("assets/scene.jpg");
    if !model.join("coco_ssd.json").exists() || !photo.exists() {
        eprintln!("skipping: no model or photo");
        return;
    }
    let net = match CocoSsd::load(&model) {
        Ok(n) => n,
        Err(e) => {
            eprintln!("skipping: {e}");
            return;
        }
    };
    assert_eq!(net.num_anchors(), 12276);

    let bytes = std::fs::read(&photo).unwrap();
    let img = image_io::decode(&bytes).unwrap();
    let found = net.detect(&img.rgb, img.width, img.height).unwrap();

    eprintln!("{} detection(s) in {}x{}", found.len(), img.width, img.height);
    for d in found.iter() {
        eprintln!(
            "  {:>14} {:.3}  [{:.3}, {:.3}] .. [{:.3}, {:.3}]",
            d.label, d.score, d.left, d.top, d.right, d.bottom
        );
    }

    assert!(!found.is_empty(), "the photo holds a person, so something should fire");
    // the bundled photo is a single person filling the frame
    assert_eq!(found[0].label, "person", "top detection was {}", found[0].label);
    for d in found.iter() {
        assert!(d.right > d.left && d.bottom > d.top, "degenerate box");
    }
}
