//! The quantized GGUF loaders keep `token_embd.weight` as a QTensor and gather rows
//! per forward (`quantized_nn::QuantizedEmbedding`) instead of holding a dense F32
//! table. These tests check that the gathered rows equal the dense lookup, and that
//! tiny tied-head qwen3 / llama GGUFs give the same logits as their untied twins
//! (output.weight present as a copy of token_embd.weight).

use candle::quantized::{gguf_file, GgmlDType, QTensor};
use candle::{DType, Device, Module, Result, Tensor};
use candle_transformers::models::{quantized_llama, quantized_qwen3};
use candle_transformers::quantized_nn::QuantizedEmbedding;
use std::io::Cursor;
use std::sync::Arc;

const VOCAB: usize = 64;
const HIDDEN: usize = 256;
const HEADS: usize = 2;
const KV_HEADS: usize = 1;
const HEAD_DIM: usize = 128;
const FFN: usize = 256;

fn values(len: usize, mut seed: u64, scale: f32) -> Vec<f32> {
    (0..len)
        .map(|_| {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((seed >> 33) as u32 as f32 / (1u64 << 31) as f32 - 0.5) * scale
        })
        .collect()
}

fn quantized(shape: (usize, usize), seed: u64, dtype: GgmlDType) -> Result<QTensor> {
    let t = Tensor::from_vec(values(shape.0 * shape.1, seed, 1.0), shape, &Device::Cpu)?;
    QTensor::quantize(&t, dtype)
}

fn norm(len: usize, seed: u64) -> Result<QTensor> {
    let v: Vec<f32> = values(len, seed, 0.2).iter().map(|x| 1.0 + x).collect();
    QTensor::quantize(&Tensor::from_vec(v, len, &Device::Cpu)?, GgmlDType::F32)
}

fn dense_lookup(q: &QTensor, ids: &Tensor) -> Result<Tensor> {
    let mut dims = ids.dims().to_vec();
    dims.push(q.shape().dims2()?.1);
    q.dequantize(&Device::Cpu)?
        .index_select(&ids.to_device(&Device::Cpu)?.flatten_all()?, 0)?
        .reshape(dims)
}

/// The same quantized bytes on another device (re-quantizing is not idempotent).
#[allow(dead_code)]
fn same_bytes_on(q: &QTensor, device: &Device) -> Result<QTensor> {
    let storage = candle::quantized::QStorage::from_data(q.data()?, device, q.dtype())?;
    QTensor::new(storage, q.shape().clone())
}

fn max_abs_diff(a: &Tensor, b: &Tensor) -> Result<f32> {
    let a = a.to_device(&Device::Cpu)?.flatten_all()?.to_vec1::<f32>()?;
    let b = b.to_device(&Device::Cpu)?.flatten_all()?.to_vec1::<f32>()?;
    assert_eq!(a.len(), b.len());
    Ok(a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0f32, f32::max))
}

const EMBED_DTYPES: [GgmlDType; 6] = [
    GgmlDType::F16,
    GgmlDType::Q4_0,
    GgmlDType::Q8_0,
    GgmlDType::Q4K,
    GgmlDType::Q5K,
    GgmlDType::Q6K,
];

#[test]
fn quantized_embedding_matches_dense_lookup_cpu() -> Result<()> {
    let ids = Tensor::new(&[[3u32, 0, 63], [7, 7, 1]], &Device::Cpu)?;
    for dtype in EMBED_DTYPES {
        let q = quantized((VOCAB, HIDDEN), 11, dtype)?;
        let expected = dense_lookup(&q, &ids)?;
        let emb = QuantizedEmbedding::new(Arc::new(q))?;
        assert!(!emb.is_dense(), "{dtype:?} should gather from the QTensor");
        assert_eq!(emb.hidden_size(), HIDDEN);
        let got = emb.forward(&ids)?;
        assert_eq!(got.dims(), &[2, 3, HIDDEN]);
        assert_eq!(got.dtype(), DType::F32);
        assert_eq!(max_abs_diff(&got, &expected)?, 0.0, "{dtype:?}");
    }
    Ok(())
}

#[cfg(feature = "metal")]
#[test]
fn quantized_embedding_matches_dense_lookup_metal() -> Result<()> {
    let device = Device::new_metal(0)?;
    let ids_cpu = Tensor::new(&[[3u32, 0, 63], [7, 7, 1]], &Device::Cpu)?;
    let ids = ids_cpu.to_device(&device)?;
    for dtype in EMBED_DTYPES {
        let q_cpu = quantized((VOCAB, HIDDEN), 11, dtype)?;
        let expected = dense_lookup(&q_cpu, &ids_cpu)?;
        let q = same_bytes_on(&q_cpu, &device)?;
        let emb = QuantizedEmbedding::new(Arc::new(q))?;
        assert!(!emb.is_dense(), "{dtype:?} should gather on Metal");
        let got = emb.forward(&ids)?;
        assert_eq!(got.dims(), &[2, 3, HIDDEN]);
        let diff = max_abs_diff(&got, &expected)?;
        // The Metal get_rows kernels use the same f32 dequantize math as the CPU path,
        // but fused multiply-adds can differ in the last bit.
        assert!(diff <= 1e-6, "{dtype:?} Metal gather differs by {diff}");
    }
    // Q8K has no Metal gather kernel: the table is held dense instead.
    let q = QTensor::quantize_onto(
        &Tensor::from_vec(
            values(VOCAB * HIDDEN, 5, 1.0),
            (VOCAB, HIDDEN),
            &Device::Cpu,
        )?,
        GgmlDType::Q8K,
        &device,
    )?;
    let emb = QuantizedEmbedding::new(Arc::new(q))?;
    assert!(emb.is_dense());
    assert_eq!(emb.forward(&ids)?.dims(), &[2, 3, HIDDEN]);
    Ok(())
}

fn write_gguf(
    metadata: &[(&str, gguf_file::Value)],
    tensors: &[(String, QTensor)],
) -> Result<Vec<u8>> {
    let md: Vec<(&str, &gguf_file::Value)> = metadata.iter().map(|(k, v)| (*k, v)).collect();
    let ts: Vec<(&str, &QTensor)> = tensors.iter().map(|(k, v)| (k.as_str(), v)).collect();
    let mut buf = Cursor::new(Vec::new());
    gguf_file::write(&mut buf, &md, &ts)?;
    Ok(buf.into_inner())
}

/// Tensors for one decoder layer plus the embedding and final norm, shared by both archs.
fn tiny_tensors(arch: &str, untied: bool) -> Result<Vec<(String, QTensor)>> {
    let mut t = vec![
        (
            "token_embd.weight".to_string(),
            quantized((VOCAB, HIDDEN), 1, GgmlDType::Q6K)?,
        ),
        ("output_norm.weight".to_string(), norm(HIDDEN, 2)?),
    ];
    if untied {
        t.push((
            "output.weight".to_string(),
            quantized((VOCAB, HIDDEN), 1, GgmlDType::Q6K)?,
        ));
    }
    let p = "blk.0";
    let q8 = GgmlDType::Q8_0;
    t.push((
        format!("{p}.attn_q.weight"),
        quantized((HEADS * HEAD_DIM, HIDDEN), 3, q8)?,
    ));
    t.push((
        format!("{p}.attn_k.weight"),
        quantized((KV_HEADS * HEAD_DIM, HIDDEN), 4, q8)?,
    ));
    t.push((
        format!("{p}.attn_v.weight"),
        quantized((KV_HEADS * HEAD_DIM, HIDDEN), 5, q8)?,
    ));
    t.push((
        format!("{p}.attn_output.weight"),
        quantized((HIDDEN, HEADS * HEAD_DIM), 6, q8)?,
    ));
    t.push((
        format!("{p}.ffn_gate.weight"),
        quantized((FFN, HIDDEN), 7, q8)?,
    ));
    t.push((
        format!("{p}.ffn_up.weight"),
        quantized((FFN, HIDDEN), 8, q8)?,
    ));
    t.push((
        format!("{p}.ffn_down.weight"),
        quantized((HIDDEN, FFN), 9, q8)?,
    ));
    t.push((format!("{p}.attn_norm.weight"), norm(HIDDEN, 10)?));
    t.push((format!("{p}.ffn_norm.weight"), norm(HIDDEN, 12)?));
    if arch == "qwen3" || arch == "qwen3moe" {
        t.push((format!("{p}.attn_q_norm.weight"), norm(HEAD_DIM, 13)?));
        t.push((format!("{p}.attn_k_norm.weight"), norm(HEAD_DIM, 14)?));
    }
    Ok(t)
}

fn tiny_gguf(arch: &str, untied: bool) -> Result<Vec<u8>> {
    use gguf_file::Value;
    let k = |s: &str| format!("{arch}.{s}");
    let keys = [
        k("attention.head_count"),
        k("attention.head_count_kv"),
        k("attention.key_length"),
        k("block_count"),
        k("embedding_length"),
        k("context_length"),
        k("attention.layer_norm_rms_epsilon"),
        k("rope.freq_base"),
        k("rope.dimension_count"),
    ];
    let moe_keys = [
        k("expert_count"),
        k("expert_used_count"),
        k("expert_feed_forward_length"),
    ];
    let mut md = vec![
        ("general.architecture", Value::String(arch.to_string())),
        (keys[0].as_str(), Value::U32(HEADS as u32)),
        (keys[1].as_str(), Value::U32(KV_HEADS as u32)),
        (keys[2].as_str(), Value::U32(HEAD_DIM as u32)),
        (keys[3].as_str(), Value::U32(1)),
        (keys[4].as_str(), Value::U32(HIDDEN as u32)),
        (keys[5].as_str(), Value::U32(128)),
        (keys[6].as_str(), Value::F32(1e-6)),
        (keys[7].as_str(), Value::F32(10000.0)),
        (keys[8].as_str(), Value::U32(HEAD_DIM as u32)),
    ];
    if arch == "qwen3moe" {
        // expert_count = 0: every layer is the dense MoeOrMlp::Mlp, which runs on CPU.
        for key in &moe_keys {
            md.push((key.as_str(), Value::U32(0)));
        }
    }
    write_gguf(&md, &tiny_tensors(arch, untied)?)
}

fn logits(arch: &str, untied: bool, device: &Device) -> Result<Tensor> {
    let bytes = tiny_gguf(arch, untied)?;
    let mut reader = Cursor::new(bytes);
    let ct = gguf_file::Content::read(&mut reader)?;
    let input = Tensor::new(&[[5u32, 17, 63, 0]], device)?;
    match arch {
        "qwen3" => {
            let mut m = quantized_qwen3::ModelWeights::from_gguf(ct, &mut reader, device)?;
            m.forward(&input, 0)
        }
        _ => {
            let mut m = quantized_llama::ModelWeights::from_gguf(ct, &mut reader, device)?;
            m.forward(&input, 0)
        }
    }
}

fn check_tied_matches_untied(device: &Device) -> Result<()> {
    for arch in ["qwen3", "llama"] {
        let tied = logits(arch, false, device)?;
        let untied = logits(arch, true, device)?;
        assert_eq!(tied.dims(), &[1, VOCAB], "{arch}");
        let v = tied.flatten_all()?.to_vec1::<f32>()?;
        assert!(v.iter().all(|x| x.is_finite()), "{arch} logits not finite");
        assert!(v.iter().any(|x| *x != 0.0), "{arch} logits all zero");
        assert_eq!(max_abs_diff(&tied, &untied)?, 0.0, "{arch} tied vs untied");
    }
    Ok(())
}

#[test]
fn tied_head_shares_quantized_embedding_cpu() -> Result<()> {
    check_tied_matches_untied(&Device::Cpu)
}

#[cfg(feature = "metal")]
#[test]
fn tied_head_shares_quantized_embedding_metal() -> Result<()> {
    check_tied_matches_untied(&Device::new_metal(0)?)
}

/// `GGUFQWenMoE::clear_kv_cache` resets every layer: after more tokens went through the cache,
/// clearing and re-running the prompt at offset 0 gives the first run's logits exactly.
#[test]
fn quantized_qwen3_moe_clear_kv_cache_cpu() -> Result<()> {
    use candle_transformers::models::quantized_qwen3_moe::GGUFQWenMoE;
    let device = Device::Cpu;
    let bytes = tiny_gguf("qwen3moe", true)?;
    let mut reader = Cursor::new(bytes);
    let ct = gguf_file::Content::read(&mut reader)?;
    let mut m = GGUFQWenMoE::from_gguf(ct, &mut reader, &device, DType::F32)?;
    let prompt = Tensor::new(&[[5u32, 17, 63, 0]], &device)?;
    let first = m.forward(&prompt, 0)?;
    let next = m.forward(&Tensor::new(&[[9u32]], &device)?, 4)?;
    assert_eq!(next.dims(), &[1, VOCAB]);
    // Without a reset the prompt would attend over the stale 5-entry cache.
    m.clear_kv_cache();
    let again = m.forward(&prompt, 0)?;
    assert_eq!(
        max_abs_diff(&first, &again)?,
        0.0,
        "logits after clear_kv_cache"
    );
    let v = first.flatten_all()?.to_vec1::<f32>()?;
    assert!(v.iter().all(|x| x.is_finite()) && v.iter().any(|x| *x != 0.0));
    Ok(())
}
