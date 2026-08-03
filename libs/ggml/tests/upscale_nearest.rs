//! Pins nearest-neighbour upscaling against TFLite's rule.
//!
//! EfficientDet's BiFPN resizes 3x3 -> 5x5 (and 5->10, 10->20, 20->40) with
//! `align_corners=false, half_pixel_centers=false`, for which TFLite maps a
//! destination index to `floor(dst * in / out)`. The non-integer ratios are
//! the interesting ones: an off-by-one there silently corrupts the pyramid.
use makepad_ggml::backend::metal::{
    prepare_graph, BufferStorageMode, MetalGraphSession, MetalRuntime,
};
use makepad_ggml::{BufferUsage, Context, Graph, InitParams, ScaleMode, TensorType};

/// TFLite `ResizeNearestNeighbor`, align_corners=false, half_pixel=false.
fn tflite_nearest(input: &[f32], iw: usize, ih: usize, ow: usize, oh: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; ow * oh];
    for y in 0..oh {
        let sy = (y * ih) / oh; // floor(y * ih/oh)
        for x in 0..ow {
            let sx = (x * iw) / ow;
            out[y * ow + x] = input[sy * iw + sx];
        }
    }
    out
}

fn run_case(iw: i64, ih: i64, ow: i64, oh: i64) {
    let Ok(runtime) = MetalRuntime::new() else {
        return;
    };
    let mut ctx = Context::new(InitParams {
        mem_size: 1 << 20,
        mem_buffer: None,
        no_alloc: false,
    });
    let src = ctx
        .new_tensor_4d(TensorType::F32, iw, ih, 1, 1, BufferUsage::Activations)
        .unwrap();
    // distinct values so any mis-mapped cell is visible
    let values: Vec<f32> = (0..(iw * ih) as usize).map(|i| i as f32 + 1.0).collect();
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    ctx.write_tensor_data(src, &bytes).unwrap();

    let out = ctx
        .upscale_ext(src, ow, oh, 1, 1, ScaleMode::Nearest, false, false, BufferUsage::Activations)
        .unwrap();
    let mut g = Graph::new();
    g.build_forward_expand(&ctx, out).unwrap();
    let prepared = prepare_graph(&ctx, &g, runtime.features()).unwrap();
    let session = MetalGraphSession::from_runtime(
        runtime, &ctx, &prepared, BufferStorageMode::Shared, BufferStorageMode::Shared,
    )
    .unwrap();
    let exec = session.execute(&ctx, &[], &[out]).unwrap();
    let got: Vec<f32> = exec.outputs[&out]
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();

    let want = tflite_nearest(&values, iw as usize, ih as usize, ow as usize, oh as usize);
    assert_eq!(got.len(), want.len(), "{iw}x{ih} -> {ow}x{oh}: size");
    for y in 0..oh as usize {
        let g: Vec<String> = (0..ow as usize).map(|x| format!("{:4.0}", got[y * ow as usize + x])).collect();
        let w: Vec<String> = (0..ow as usize).map(|x| format!("{:4.0}", want[y * ow as usize + x])).collect();
        assert_eq!(g, w, "{iw}x{ih} -> {ow}x{oh}, row {y}\n  ggml   [{}]\n  tflite [{}]", g.join(" "), w.join(" "));
    }
}

#[test]
fn non_integer_ratio_matches_tflite() {
    // the BiFPN case that could not convert before
    run_case(3, 3, 5, 5);
}

#[test]
fn integer_ratios_match_tflite() {
    run_case(5, 5, 10, 10);
    run_case(10, 10, 20, 20);
    run_case(20, 20, 40, 40);
}

#[test]
fn awkward_ratios_match_tflite() {
    run_case(3, 5, 7, 9);
    run_case(2, 2, 5, 5);
}
