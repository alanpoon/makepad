//! EfficientDet's BiFPN resamples feature maps by ratios that are not whole
//! numbers (3x3 -> 5x5). The spec carries an explicit target size for those,
//! and this checks ggml actually produces it.
use makepad_ggml::backend::metal::{
    prepare_graph, BufferStorageMode, MetalGraphSession, MetalRuntime,
};
use makepad_ggml::{Context, Graph, InitParams, TensorType};
use makepad_nn_graph::{graph, spec::ModelSpec, weights::Weights};

fn weights_file(entries: &[(&str, Vec<usize>, Vec<f32>)]) -> Weights {
    let mut header = String::from("{");
    let mut blob: Vec<u8> = Vec::new();
    for (i, (name, shape, values)) in entries.iter().enumerate() {
        let start = blob.len();
        for v in values {
            blob.extend_from_slice(&v.to_le_bytes());
        }
        if i > 0 {
            header.push(',');
        }
        let dims = shape.iter().map(|d| d.to_string()).collect::<Vec<_>>().join(",");
        header.push_str(&format!(
            "\"{name}\":{{\"dtype\":\"F32\",\"shape\":[{dims}],\"data_offsets\":[{start},{}]}}",
            blob.len()
        ));
    }
    header.push('}');
    let mut file = Vec::new();
    file.extend_from_slice(&(header.len() as u64).to_le_bytes());
    file.extend_from_slice(header.as_bytes());
    file.extend_from_slice(&blob);
    Weights::from_bytes(&file).unwrap()
}

#[test]
fn upsamples_three_to_five_like_the_bifpn_does() {
    let Ok(runtime) = MetalRuntime::new() else {
        return;
    };

    // a 6x6 input, halved to 3x3 by a stride-2 conv, then resized up to 5x5
    let spec = ModelSpec::from_json(
        r#"{
            "name": "resample",
            "input_width": 6,
            "input_height": 6,
            "layers": [
                {"op":"conv2d","inputs":["image"],"output":"half",
                 "weight":"w","stride":[2,2],"activation":"none"},
                {"op":"upsample","inputs":["half"],"output":"up",
                 "out_size":[5,5],"mode":"bilinear"}
            ],
            "outputs": {"out": "up"}
        }"#,
    )
    .unwrap();

    // 1x1 identity kernel on the first channel
    let weights = weights_file(&[("w", vec![1, 3, 1, 1], vec![1.0, 0.0, 0.0])]);

    let mut ctx = Context::new(InitParams {
        mem_size: 1 << 20,
        mem_buffer: None,
        no_alloc: false,
    });
    let built = graph::build(&mut ctx, &spec, &weights).unwrap();
    let out = built.output("out").unwrap();

    let shape = ctx.tensor(out).unwrap().ne;
    assert_eq!(
        [shape[0], shape[1]],
        [5, 5],
        "expected a 5x5 target, got {shape:?}"
    );

    // a ramp across x so the interpolation is checkable
    let mut input = vec![0.0f32; 6 * 6 * 3];
    for y in 0..6 {
        for x in 0..6 {
            input[y * 6 + x] = x as f32;
        }
    }
    let bytes: Vec<u8> = input.iter().flat_map(|v| v.to_le_bytes()).collect();
    ctx.write_tensor_data(built.input, &bytes).unwrap();
    assert_eq!(ctx.tensor(built.input).unwrap().desc.ty, TensorType::F32);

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

    assert_eq!(got.len(), 25, "expected 5x5 values");
    // the 3x3 map holds columns 0, 2, 4 of the ramp; resampled to 5 columns it
    // must stay monotonic across x and keep the endpoints
    let row = &got[..5];
    assert!((row[0] - 0.0).abs() < 1e-4, "left edge was {}", row[0]);
    assert!((row[4] - 4.0).abs() < 1e-4, "right edge was {}", row[4]);
    for w in row.windows(2) {
        assert!(w[1] > w[0], "row is not monotonic: {row:?}");
    }
}
