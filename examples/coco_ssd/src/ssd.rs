//! COCO object detection with SSD MobileNet v2 FPNLite.
//!
//! The model emits raw heads — `[1, 12276, 4]` box encodings and
//! `[1, 12276, 91]` class scores — over a fixed anchor set. The usual
//! `TFLite_Detection_PostProcess` op is absent, so anchors, box decoding and
//! per-class NMS all live here, matching the TensorFlow Object Detection API
//! configuration the model was exported with. Note the score head is already
//! through a sigmoid in-graph.

use makepad_ggml::backend::metal::{
    prepare_graph, BufferStorageMode, MetalGraphSession, MetalGraphTensorWrite, MetalRuntime,
};
use makepad_ggml::{Context, Graph, InitParams, TensorId};
use makepad_nn_graph::{graph, preprocess, spec, weights, Letterbox, NnError};
use std::path::Path;

use crate::labels::label_for;

/// Feature-pyramid levels the model predicts on: stride 2^level.
const MIN_LEVEL: u32 = 3;
const MAX_LEVEL: u32 = 7;
/// Three scales per octave and three aspect ratios gives 9 anchors per cell.
const SCALES_PER_OCTAVE: u32 = 3;
const ASPECT_RATIOS: [f32; 3] = [1.0, 2.0, 0.5];

/// The parts of the post-processing that differ between exports. Both models
/// share the anchor *generator*; they disagree on how boxes are encoded and
/// whether a background class exists.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ModelConfig {
    /// Base anchor size as a multiple of the level's stride.
    pub anchor_scale: f32,
    /// Box-coder variances. SSD MobileNet v2 uses the `FasterRcnnBoxCoder`
    /// values (10 for centers, 5 for log-sizes); EfficientDet does not scale
    /// at all, so both are 1.
    pub center_variance: f32,
    pub size_variance: f32,
    /// Whether class 0 is background. SSD emits 91 classes with background at
    /// 0; EfficientDet emits 90 real classes and no background slot.
    pub has_background: bool,
    /// Pixel scaling applied to the 0..1 decoded image before the graph.
    pub input_scale: f32,
}

impl ModelConfig {
    /// SSD MobileNet v2 FPNLite, 256x256, 91 classes.
    pub const SSD_MOBILENET_V2: Self = Self {
        anchor_scale: 4.0,
        center_variance: 10.0,
        size_variance: 5.0,
        has_background: true,
        input_scale: 1.0,
    };

    /// EfficientDet-Lite0, 320x320, 90 classes.
    pub const EFFICIENTDET_LITE: Self = Self {
        anchor_scale: 4.0,
        center_variance: 1.0,
        size_variance: 1.0,
        has_background: false,
        input_scale: 255.0,
    };

    /// COCO label id for a model class index.
    pub fn label_id(&self, class_index: usize) -> usize {
        if self.has_background {
            class_index
        } else {
            class_index + 1
        }
    }

    /// First class index worth considering.
    fn first_class(&self) -> usize {
        if self.has_background {
            1
        } else {
            0
        }
    }
}

/// An anchor box, center form, normalized to the model input square.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Anchor {
    pub cx: f32,
    pub cy: f32,
    pub w: f32,
    pub h: f32,
}

/// One detection, in normalized source-image coordinates.
#[derive(Clone, Debug, PartialEq)]
pub struct Detection {
    pub class_id: usize,
    pub label: &'static str,
    pub score: f32,
    pub left: f32,
    pub top: f32,
    pub right: f32,
    pub bottom: f32,
}

impl Detection {
    pub fn width(&self) -> f32 {
        self.right - self.left
    }
    pub fn height(&self) -> f32 {
        self.bottom - self.top
    }
    pub fn area(&self) -> f32 {
        self.width().max(0.0) * self.height().max(0.0)
    }
}

#[derive(Clone, Copy, Debug)]
pub struct DetectParams {
    pub min_score: f32,
    pub iou_threshold: f32,
    pub max_detections: usize,
}

impl Default for DetectParams {
    fn default() -> Self {
        Self {
            min_score: 0.4,
            iou_threshold: 0.5,
            max_detections: 20,
        }
    }
}

/// TensorFlow's `multiscale_grid_anchor_generator`: for each pyramid level,
/// one cell per stride, and 9 anchors per cell (3 octave scales x 3 aspect
/// ratios). Grid order is row-major with the anchor index varying fastest,
/// which is the order the model's reshape+concat produces.
pub fn build_anchors(input_size: usize, config: ModelConfig) -> Vec<Anchor> {
    let mut anchors = Vec::new();
    let size = input_size as f32;

    for level in MIN_LEVEL..=MAX_LEVEL {
        let stride_px = 1usize << level;
        let stride = stride_px as f32;
        // grids round *up*: 320 at stride 128 gives 3 cells, not 2
        let grid = input_size.div_ceil(stride_px).max(1);
        let base = config.anchor_scale * stride;

        for gy in 0..grid {
            for gx in 0..grid {
                // anchor centers sit at cell centers
                let cx = (gx as f32 + 0.5) * stride / size;
                let cy = (gy as f32 + 0.5) * stride / size;
                for octave in 0..SCALES_PER_OCTAVE {
                    let scale = 2f32.powf(octave as f32 / SCALES_PER_OCTAVE as f32);
                    for ratio in ASPECT_RATIOS {
                        let root = ratio.sqrt();
                        anchors.push(Anchor {
                            cx,
                            cy,
                            w: base * scale * root / size,
                            h: base * scale / root / size,
                        });
                    }
                }
            }
        }
    }
    anchors
}

pub struct CocoSsd {
    ctx: Context,
    session: MetalGraphSession,
    input: TensorId,
    outputs: [TensorId; 2],
    input_size: usize,
    input_scale: f32,
    input_bias: f32,
    anchors: Vec<Anchor>,
    num_classes: usize,
    config: ModelConfig,
    name: String,
    pub params: DetectParams,
}

impl CocoSsd {
    pub fn load(dir: impl AsRef<Path>) -> Result<Self, NnError> {
        let dir = dir.as_ref();
        let spec_path = dir.join("coco_ssd.json");
        let weights_path = dir.join("coco_ssd.safetensors");
        let spec_text = std::fs::read_to_string(&spec_path)
            .map_err(|e| NnError::Io(format!("cannot read {}: {e}", spec_path.display())))?;
        let weight_bytes = std::fs::read(&weights_path)
            .map_err(|e| NnError::Io(format!("cannot read {}: {e}", weights_path.display())))?;
        let spec = spec::ModelSpec::from_json(&spec_text)?;
        let weights = weights::Weights::from_bytes(&weight_bytes)?;
        Self::from_parts(&spec, &weights)
    }

    pub fn from_parts(
        spec: &spec::ModelSpec,
        weights: &weights::Weights,
    ) -> Result<Self, NnError> {
        let mut measure = Context::new(InitParams {
            mem_size: 0,
            mem_buffer: None,
            no_alloc: true,
        });
        graph::build(&mut measure, spec, weights)?;
        let measured: usize = measure
            .tensors()
            .iter()
            .map(|t| makepad_ggml::ggml_pad(t.nbytes(), makepad_ggml::GGML_MEM_ALIGN))
            .sum();
        drop(measure);

        let mut ctx = Context::new(InitParams {
            mem_size: measured + measured / 8 + (8 << 20),
            mem_buffer: None,
            no_alloc: false,
        });
        let built = graph::build(&mut ctx, spec, weights)?;

        // Identify the heads by shape, not by position: SSD MobileNet v2
        // exports boxes first, EfficientDet exports scores first, and reading
        // one as the other yields "scores" above 1.0 and nonsense classes.
        let a = built.output("out0")?;
        let b = built.output("out1")?;
        let width_of = |id| -> Result<i64, NnError> {
            Ok(ctx
                .tensor(id)
                .ok_or_else(|| NnError::Graph("model output vanished".to_string()))?
                .ne[0])
        };
        let outputs = if width_of(a)? == 4 {
            [a, b]
        } else if width_of(b)? == 4 {
            [b, a]
        } else {
            return Err(NnError::Spec(format!(
                "neither model output is 4 wide, so the box head cannot be identified \
                 (got {} and {})",
                width_of(a)?,
                width_of(b)?
            )));
        };

        let mut g = Graph::new();
        for out in outputs {
            g.build_forward_expand(&ctx, out).map_err(NnError::Graph)?;
        }

        let runtime =
            MetalRuntime::new().map_err(|e| NnError::Backend(format!("no Metal runtime: {e}")))?;
        let prepared = prepare_graph(&ctx, &g, runtime.features()).map_err(NnError::Backend)?;
        let session = MetalGraphSession::from_runtime(
            runtime,
            &ctx,
            &prepared,
            BufferStorageMode::Shared,
            BufferStorageMode::Shared,
        )
        .map_err(NnError::Backend)?;

        let input_size = spec.input_width as usize;

        let scores = ctx
            .tensor(outputs[1])
            .ok_or_else(|| NnError::Graph("score output vanished".to_string()))?;
        let (num_classes, num_boxes) = (scores.ne[0] as usize, scores.ne[1] as usize);

        // pick the export this is: the class count tells background apart,
        // and the anchor count has to agree before we trust the choice
        let config = if num_classes > 90 {
            ModelConfig::SSD_MOBILENET_V2
        } else {
            ModelConfig::EFFICIENTDET_LITE
        };
        let anchors = build_anchors(input_size, config);
        if num_boxes != anchors.len() {
            return Err(NnError::Spec(format!(
                "model predicts {num_boxes} boxes over {num_classes} classes, but the anchor \
                 layout produces {} -- the model is not one this example knows how to decode",
                anchors.len()
            )));
        }

        Ok(Self {
            ctx,
            session,
            input: built.input,
            outputs,
            input_size,
            input_scale: config.input_scale,
            input_bias: spec.input_bias.unwrap_or(0.0),
            anchors,
            num_classes,
            config,
            name: spec.name.clone(),
            params: DetectParams::default(),
        })
    }

    pub fn name(&self) -> &str {
        &self.name
    }
    pub fn input_size(&self) -> usize {
        self.input_size
    }
    pub fn num_anchors(&self) -> usize {
        self.anchors.len()
    }
    pub fn config(&self) -> ModelConfig {
        self.config
    }

    pub fn detect(
        &self,
        rgb: &[u8],
        width: usize,
        height: usize,
    ) -> Result<Vec<Detection>, NnError> {
        let (planes, letterbox) = preprocess::letterbox_rgb8(
            rgb,
            width,
            height,
            self.input_size,
            self.input_scale,
            self.input_bias,
        )
        .map_err(NnError::Input)?;

        let bytes: Vec<u8> = planes.iter().flat_map(|v| v.to_le_bytes()).collect();
        let execution = self
            .session
            .execute(
                &self.ctx,
                &[MetalGraphTensorWrite {
                    tensor_id: self.input,
                    bytes: &bytes,
                }],
                &self.outputs,
            )
            .map_err(NnError::Backend)?;

        let read = |id: TensorId, what: &str| -> Result<Vec<f32>, NnError> {
            let raw = execution
                .outputs
                .get(&id)
                .ok_or_else(|| NnError::Backend(format!("{what} was not returned")))?;
            Ok(raw
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect())
        };

        let boxes = read(self.outputs[0], "boxes")?;
        let scores = read(self.outputs[1], "scores")?;

        let mut found = decode(
            &boxes,
            &scores,
            &self.anchors,
            self.num_classes,
            self.params,
            self.config,
        )?;
        found = per_class_nms(found, self.params);

        for d in found.iter_mut() {
            to_source(d, &letterbox, width, height);
        }
        Ok(found)
    }
}

/// Raw heads -> detections in normalized model space, strongest first.
pub fn decode(
    boxes: &[f32],
    scores: &[f32],
    anchors: &[Anchor],
    num_classes: usize,
    params: DetectParams,
    config: ModelConfig,
) -> Result<Vec<Detection>, NnError> {
    if boxes.len() < anchors.len() * 4 || scores.len() < anchors.len() * num_classes {
        return Err(NnError::Input(format!(
            "model returned {} box values and {} scores for {} anchors x {num_classes} classes",
            boxes.len(),
            scores.len(),
            anchors.len()
        )));
    }

    let mut out = Vec::new();
    for (i, anchor) in anchors.iter().enumerate() {
        // find this anchor's best non-background class before decoding a box.
        // This graph ends in a LOGISTIC, so these are already probabilities --
        // squashing them again would push everything towards 0.5 and make the
        // ranking meaningless.
        let row = &scores[i * num_classes..(i + 1) * num_classes];
        let mut best_class = 0usize;
        let mut score = f32::NEG_INFINITY;
        for (c, p) in row.iter().enumerate().skip(config.first_class()) {
            if *p > score {
                score = *p;
                best_class = c;
            }
        }
        if score < params.min_score {
            continue;
        }

        // FasterRcnnBoxCoder: encodings are (ty, tx, th, tw)
        let b = &boxes[i * 4..i * 4 + 4];
        let cy = b[0] / config.center_variance * anchor.h + anchor.cy;
        let cx = b[1] / config.center_variance * anchor.w + anchor.cx;
        let h = (b[2] / config.size_variance).exp() * anchor.h;
        let w = (b[3] / config.size_variance).exp() * anchor.w;

        let label_id = config.label_id(best_class);
        out.push(Detection {
            class_id: label_id,
            label: label_for(label_id),
            score,
            left: cx - w * 0.5,
            top: cy - h * 0.5,
            right: cx + w * 0.5,
            bottom: cy + h * 0.5,
        });
    }

    out.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap_or(std::cmp::Ordering::Equal));
    Ok(out)
}

pub fn iou(a: &Detection, b: &Detection) -> f32 {
    let x0 = a.left.max(b.left);
    let y0 = a.top.max(b.top);
    let x1 = a.right.min(b.right);
    let y1 = a.bottom.min(b.bottom);
    let inter = (x1 - x0).max(0.0) * (y1 - y0).max(0.0);
    let union = a.area() + b.area() - inter;
    if union <= 0.0 {
        0.0
    } else {
        inter / union
    }
}

/// Greedy NMS, run independently per class so a person standing in front of a
/// car does not suppress the car.
pub fn per_class_nms(sorted: Vec<Detection>, params: DetectParams) -> Vec<Detection> {
    let mut kept: Vec<Detection> = Vec::new();
    for candidate in sorted {
        if kept.len() >= params.max_detections {
            break;
        }
        let overlaps = kept
            .iter()
            .any(|k| k.class_id == candidate.class_id && iou(k, &candidate) > params.iou_threshold);
        if !overlaps {
            kept.push(candidate);
        }
    }
    kept
}

fn to_source(d: &mut Detection, letterbox: &Letterbox, width: usize, height: usize) {
    let (l, t) = letterbox.to_source_normalized(d.left, d.top, width, height);
    let (r, b) = letterbox.to_source_normalized(d.right, d.bottom, width, height);
    d.left = l;
    d.top = t;
    d.right = r;
    d.bottom = b;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn efficientdet_anchor_layout_matches_its_model() {
        // 320 input, ceil grids 40, 20, 10, 5, 3
        let anchors = build_anchors(320, ModelConfig::EFFICIENTDET_LITE);
        assert_eq!(anchors.len(), (1600 + 400 + 100 + 25 + 9) * 9);
        assert_eq!(anchors.len(), 19206);
    }

    #[test]
    fn label_ids_shift_when_there_is_no_background_class() {
        // EfficientDet class 0 is "person", which is COCO id 1
        assert_eq!(ModelConfig::EFFICIENTDET_LITE.label_id(0), 1);
        assert_eq!(label_for(ModelConfig::EFFICIENTDET_LITE.label_id(0)), "person");
        // SSD keeps its own indexing
        assert_eq!(ModelConfig::SSD_MOBILENET_V2.label_id(1), 1);
    }

    #[test]
    fn efficientdet_applies_no_variance_scaling() {
        let anchors = build_anchors(320, ModelConfig::EFFICIENTDET_LITE);
        let cfg = ModelConfig::EFFICIENTDET_LITE;
        let mut boxes = vec![0.0f32; anchors.len() * 4];
        let mut scores = vec![0.0f32; anchors.len() * 90];
        let a = anchors[77];
        boxes[77 * 4] = 1.0; // ty: a whole anchor height, unscaled
        scores[77 * 90] = 0.9;
        let found = decode(&boxes, &scores, &anchors, 90, DetectParams::default(), cfg).unwrap();
        let d = &found[0];
        let cy = (d.top + d.bottom) * 0.5;
        assert!((cy - (a.cy + a.h)).abs() < 1e-5, "cy {cy} vs {}", a.cy + a.h);
        assert_eq!(d.label, "person");
    }

    #[test]
    fn anchor_count_matches_the_model() {
        let anchors = build_anchors(256, ModelConfig::SSD_MOBILENET_V2);
        // 32^2 + 16^2 + 8^2 + 4^2 + 2^2 cells, 9 anchors each
        assert_eq!(anchors.len(), (1024 + 256 + 64 + 16 + 4) * 9);
        assert_eq!(anchors.len(), 12276);
    }

    #[test]
    fn anchors_are_centered_on_their_cells() {
        let anchors = build_anchors(256, ModelConfig::SSD_MOBILENET_V2);
        // level 3: stride 8, first cell center at 4/256
        assert!((anchors[0].cx - 4.0 / 256.0).abs() < 1e-6);
        assert!((anchors[0].cy - 4.0 / 256.0).abs() < 1e-6);
        // the 9 anchors of a cell share a center
        for a in &anchors[..9] {
            assert!((a.cx - anchors[0].cx).abs() < 1e-6);
        }
        // next cell steps one stride across
        assert!((anchors[9].cx - 12.0 / 256.0).abs() < 1e-6);
        // base size is 4 strides, so the square anchor is 32px of 256
        assert!((anchors[0].w - 32.0 / 256.0).abs() < 1e-5);
        assert!((anchors[0].h - 32.0 / 256.0).abs() < 1e-5);
    }

    #[test]
    fn aspect_ratios_widen_and_heighten_around_the_square() {
        let anchors = build_anchors(256, ModelConfig::SSD_MOBILENET_V2);
        let square = anchors[0];
        let wide = anchors[1]; // ratio 2.0
        let tall = anchors[2]; // ratio 0.5
        assert!(wide.w > square.w && wide.h < square.h);
        assert!(tall.w < square.w && tall.h > square.h);
        // area is preserved across ratios
        assert!((wide.w * wide.h - square.w * square.h).abs() < 1e-6);
    }

    fn raw_for(anchor: usize, anchors: &[Anchor], classes: usize, class_id: usize) -> (Vec<f32>, Vec<f32>) {
        let mut boxes = vec![0.0f32; anchors.len() * 4];
        let mut scores = vec![0.0f32; anchors.len() * classes];
        // identity encoding: the box is exactly its anchor
        for v in boxes[anchor * 4..anchor * 4 + 4].iter_mut() {
            *v = 0.0;
        }
        // the head is post-sigmoid, so these are probabilities
        scores[anchor * classes + class_id] = 0.98;
        (boxes, scores)
    }

    #[test]
    fn a_zero_encoding_reproduces_the_anchor_box() {
        let anchors = build_anchors(256, ModelConfig::SSD_MOBILENET_V2);
        let (boxes, scores) = raw_for(100, &anchors, 91, 1);
        let found = decode(&boxes, &scores, &anchors, 91, DetectParams::default(), ModelConfig::SSD_MOBILENET_V2).unwrap();
        assert_eq!(found.len(), 1);
        let d = &found[0];
        let a = anchors[100];
        assert!((d.left - (a.cx - a.w * 0.5)).abs() < 1e-6);
        assert!((d.right - (a.cx + a.w * 0.5)).abs() < 1e-6);
        assert_eq!(d.class_id, 1);
        assert_eq!(d.label, "person");
        assert!((d.score - 0.98).abs() < 1e-6);
    }

    #[test]
    fn box_encodings_shift_and_scale_the_anchor() {
        let anchors = build_anchors(256, ModelConfig::SSD_MOBILENET_V2);
        let (mut boxes, scores) = raw_for(5, &anchors, 91, 3);
        let a = anchors[5];
        boxes[5 * 4] = 10.0; // ty: one anchor height down
        boxes[5 * 4 + 1] = 0.0;
        boxes[5 * 4 + 2] = 5.0; // th: e^1 taller
        boxes[5 * 4 + 3] = 0.0;

        let found = decode(&boxes, &scores, &anchors, 91, DetectParams::default(), ModelConfig::SSD_MOBILENET_V2).unwrap();
        let d = &found[0];
        let cy = (d.top + d.bottom) * 0.5;
        assert!((cy - (a.cy + a.h)).abs() < 1e-5, "cy {cy}");
        assert!((d.height() - a.h * std::f32::consts::E).abs() < 1e-4);
    }

    #[test]
    fn background_never_wins_a_box() {
        let anchors = build_anchors(256, ModelConfig::SSD_MOBILENET_V2);
        let classes = 91;
        let mut scores = vec![0.0f32; anchors.len() * classes];
        // overwhelming background, weaker but real "dog"
        scores[0] = 0.99; // background
        scores[18] = 0.6;
        let boxes = vec![0.0f32; anchors.len() * 4];
        let found = decode(&boxes, &scores, &anchors, classes, DetectParams::default(), ModelConfig::SSD_MOBILENET_V2).unwrap();
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].class_id, 18);
    }

    fn det(class_id: usize, score: f32, l: f32, t: f32, r: f32, b: f32) -> Detection {
        Detection {
            class_id,
            label: label_for(class_id),
            score,
            left: l,
            top: t,
            right: r,
            bottom: b,
        }
    }

    #[test]
    fn nms_suppresses_within_a_class_but_not_across_classes() {
        let input = vec![
            det(1, 0.95, 0.1, 0.1, 0.5, 0.9),
            det(1, 0.80, 0.12, 0.11, 0.52, 0.9), // same person
            det(3, 0.75, 0.11, 0.10, 0.51, 0.9), // a car in the same place
            det(1, 0.70, 0.6, 0.1, 0.9, 0.9),    // a second person
        ];
        let kept = per_class_nms(input, DetectParams::default());
        assert_eq!(kept.len(), 3);
        assert_eq!(kept[0].score, 0.95);
        assert_eq!(kept[1].class_id, 3);
        assert!((kept[2].left - 0.6).abs() < 1e-6);
    }

    #[test]
    fn nms_honours_the_detection_cap() {
        let input: Vec<Detection> = (0..10)
            .map(|i| det(1, 0.9 - i as f32 * 0.01, i as f32 * 0.1, 0.0, i as f32 * 0.1 + 0.05, 0.1))
            .collect();
        let params = DetectParams { max_detections: 3, ..Default::default() };
        assert_eq!(per_class_nms(input, params).len(), 3);
    }

    #[test]
    fn rejects_short_output_tensors() {
        let anchors = build_anchors(256, ModelConfig::SSD_MOBILENET_V2);
        assert!(decode(&[0.0; 8], &[0.0; 8], &anchors, 91, DetectParams::default(), ModelConfig::SSD_MOBILENET_V2).is_err());
    }
}
