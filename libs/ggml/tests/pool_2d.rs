//! Pins `Op::Pool2d` against a CPU reference.
//!
//! The Metal kernel existed but had no builder or dispatch until EfficientDet
//! needed max pooling, so this checks the wiring — window, stride, padding,
//! channel and batch striding — rather than trusting it.
use makepad_ggml::backend::metal::{
    prepare_graph, BufferStorageMode, MetalGraphSession, MetalRuntime,
};
use makepad_ggml::{BufferUsage, Context, Graph, InitParams, PoolOp, TensorType};

#[allow(clippy::too_many_arguments)]
fn cpu_pool(
    input: &[f32],
    iw: usize,
    ih: usize,
    channels: usize,
    batch: usize,
    op: PoolOp,
    k0: usize,
    k1: usize,
    s0: usize,
    s1: usize,
    p0: usize,
    p1: usize,
) -> Vec<f32> {
    let ow = (iw + 2 * p0 - k0) / s0 + 1;
    let oh = (ih + 2 * p1 - k1) / s1 + 1;
    let mut out = vec![0.0f32; ow * oh * channels * batch];
    for n in 0..batch {
        for c in 0..channels {
            let plane = (n * channels + c) * iw * ih;
            for oy in 0..oh {
                for ox in 0..ow {
                    // window start in input space, before clamping to the edges
                    let sy = oy as isize * s1 as isize - p1 as isize;
                    let sx = ox as isize * s0 as isize - p0 as isize;
                    let mut acc = match op {
                        PoolOp::Max => f32::NEG_INFINITY,
                        PoolOp::Avg => 0.0,
                    };
                    let mut count = 0.0f32;
                    for ky in 0..k1 as isize {
                        let y = sy + ky;
                        if y < 0 || y >= ih as isize {
                            continue;
                        }
                        for kx in 0..k0 as isize {
                            let x = sx + kx;
                            if x < 0 || x >= iw as isize {
                                continue;
                            }
                            let v = input[plane + y as usize * iw + x as usize];
                            match op {
                                PoolOp::Max => acc = acc.max(v),
                                PoolOp::Avg => acc += v,
                            }
                            count += 1.0;
                        }
                    }
                    let _ = count;
                    let value = match op {
                        PoolOp::Max => acc,
                        // ggml divides by the whole window, counting padded
                        // taps as zero (`count_include_pad`). TFLite's
                        // AVERAGE_POOL_2D divides by the valid taps only, so
                        // padded average pooling differs at the borders --
                        // see the note on `average_pool_counts_padding`.
                        PoolOp::Avg => acc / (k0 * k1) as f32,
                    };
                    out[((n * channels + c) * oh + oy) * ow + ox] = value;
                }
            }
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn run_case(
    op: PoolOp,
    iw: i64,
    ih: i64,
    channels: i64,
    batch: i64,
    k0: i32,
    k1: i32,
    s0: i32,
    s1: i32,
    p0: i32,
    p1: i32,
) {
    let Ok(runtime) = MetalRuntime::new() else {
        return;
    };
    let mut ctx = Context::new(InitParams {
        mem_size: 1 << 22,
        mem_buffer: None,
        no_alloc: false,
    });

    let src = ctx
        .new_tensor_4d(TensorType::F32, iw, ih, channels, batch, BufferUsage::Activations)
        .unwrap();
    // a value pattern with no ties, so an off-by-one window is visible
    let n = (iw * ih * channels * batch) as usize;
    let values: Vec<f32> = (0..n)
        .map(|i| ((i * 37 % 101) as f32) * 0.25 - 12.0)
        .collect();
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    ctx.write_tensor_data(src, &bytes).unwrap();

    let out = ctx
        .pool_2d(src, op, k0, k1, s0, s1, p0, p1, BufferUsage::Activations)
        .unwrap();

    let mut g = Graph::new();
    g.build_forward_expand(&ctx, out).unwrap();
    let prepared = prepare_graph(&ctx, &g, runtime.features()).unwrap();
    let session = MetalGraphSession::from_runtime(
        runtime,
        &ctx,
        &prepared,
        BufferStorageMode::Shared,
        BufferStorageMode::Shared,
    )
    .unwrap();
    let exec = session.execute(&ctx, &[], &[out]).unwrap();
    let got: Vec<f32> = exec.outputs[&out]
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();

    let want = cpu_pool(
        &values, iw as usize, ih as usize, channels as usize, batch as usize, op,
        k0 as usize, k1 as usize, s0 as usize, s1 as usize, p0 as usize, p1 as usize,
    );

    assert_eq!(
        got.len(),
        want.len(),
        "{op:?} {iw}x{ih}x{channels}x{batch} k({k0},{k1}) s({s0},{s1}) p({p0},{p1}): size"
    );
    for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
        assert!(
            (g - w).abs() <= 1e-5 * w.abs().max(1.0),
            "{op:?} {iw}x{ih}x{channels}x{batch} k({k0},{k1}) s({s0},{s1}) p({p0},{p1}): \
             element {i} was {g}, reference {w}"
        );
    }
}

#[test]
fn max_pool_halves_a_plane() {
    run_case(PoolOp::Max, 8, 8, 1, 1, 2, 2, 2, 2, 0, 0);
}

#[test]
fn max_pool_keeps_channels_and_batches_separate() {
    // the case EfficientDet actually exercises: many channels, one batch
    run_case(PoolOp::Max, 10, 10, 6, 1, 2, 2, 2, 2, 0, 0);
    run_case(PoolOp::Max, 6, 6, 3, 2, 2, 2, 2, 2, 0, 0);
}

#[test]
fn max_pool_with_padding_ignores_the_outside() {
    // 3x3 stride 1 with 1px of padding keeps the plane size
    run_case(PoolOp::Max, 7, 7, 2, 1, 3, 3, 1, 1, 1, 1);
    // stride 2 with padding, which is what SAME padding becomes
    run_case(PoolOp::Max, 9, 9, 2, 1, 3, 3, 2, 2, 1, 1);
}

#[test]
fn max_pool_handles_non_square_windows_and_strides() {
    run_case(PoolOp::Max, 12, 8, 2, 1, 3, 2, 2, 1, 1, 0);
}

#[test]
fn average_pool_matches_when_there_is_no_padding() {
    run_case(PoolOp::Avg, 8, 8, 2, 1, 2, 2, 2, 2, 0, 0);
    run_case(PoolOp::Avg, 12, 8, 3, 1, 4, 2, 4, 2, 0, 0);
}

/// Documents a divergence rather than a bug: with padding, ggml averages over
/// the full window (padded taps count as zero) while TFLite averages only the
/// taps inside the image. A converted model that uses padded average pooling
/// will disagree with its reference at the borders. No model in this repo
/// does today -- the palm and EfficientDet graphs use max pooling.
#[test]
fn average_pool_counts_padding_unlike_tflite() {
    run_case(PoolOp::Avg, 7, 7, 1, 1, 3, 3, 1, 1, 1, 1);

    // corner of a 3x3/pad-1 window: 4 real taps, but divided by 9
    let Ok(runtime) = MetalRuntime::new() else { return };
    let mut ctx = Context::new(InitParams { mem_size: 1 << 20, mem_buffer: None, no_alloc: false });
    let src = ctx.new_tensor_4d(TensorType::F32, 4, 4, 1, 1, BufferUsage::Activations).unwrap();
    let values = vec![9.0f32; 16];
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    ctx.write_tensor_data(src, &bytes).unwrap();
    let out = ctx
        .pool_2d(src, PoolOp::Avg, 3, 3, 1, 1, 1, 1, BufferUsage::Activations)
        .unwrap();
    let mut g = Graph::new();
    g.build_forward_expand(&ctx, out).unwrap();
    let prepared = prepare_graph(&ctx, &g, runtime.features()).unwrap();
    let session = MetalGraphSession::from_runtime(
        runtime, &ctx, &prepared, BufferStorageMode::Shared, BufferStorageMode::Shared,
    ).unwrap();
    let exec = session.execute(&ctx, &[], &[out]).unwrap();
    let got: Vec<f32> = exec.outputs[&out]
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();

    // ggml: 4 taps of 9 over a window of 9 -> 4.0. TFLite would give 9.0.
    assert!((got[0] - 4.0).abs() < 1e-5, "corner was {}, expected ggml's 4.0", got[0]);
    // the middle sees all 9 taps either way
    assert!((got[5] - 9.0).abs() < 1e-5, "middle was {}", got[5]);
}
