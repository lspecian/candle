//! Utilities for quanitized network layers
//!
//! This module contains various implementations of standard neural network layers, modules and
//! utilities including embedding, linear layers, and various normalization techniques.
//! Most implementations provide quantized weights support.

use crate::models::with_tracing::QMatMul;
use crate::quantized_var_builder::VarBuilder;
use candle::quantized::QTensor;
use candle::{Module, Result, Tensor};

#[derive(Debug, Clone)]
pub struct Embedding {
    inner: candle_nn::Embedding,
    span: tracing::Span,
}

impl Embedding {
    pub fn new(d1: usize, d2: usize, vb: VarBuilder) -> Result<Self> {
        let embeddings = vb.get((d1, d2), "weight")?.dequantize(vb.device())?;
        let inner = candle_nn::Embedding::new(embeddings, d2);
        let span = tracing::span!(tracing::Level::TRACE, "embedding");
        Ok(Self { inner, span })
    }

    pub fn embeddings(&self) -> &Tensor {
        self.inner.embeddings()
    }
}

impl Module for Embedding {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let _enter = self.span.enter();
        self.inner.forward(xs)
    }
}

/// Token embedding that keeps a GGUF table quantized.
///
/// `forward` gathers only the looked-up rows and dequantizes them to F32 on the
/// table's device (`QTensor::embedding`: CPU, Metal `get_rows`, CUDA `get_rows`).
/// The table therefore costs its quantized size in memory, and loading it does
/// not dequantize the whole `[vocab, hidden]` matrix. Models with a tied output
/// head can share the same `Arc<QTensor>` with their `QMatMul`.
///
/// Dtypes that have no device gather kernel (Q8_1 and Q8K on Metal or CUDA), and
/// hidden sizes that do not divide into whole blocks, fall back to a dense F32
/// table, which is what the loaders did before.
#[derive(Debug, Clone)]
pub struct QuantizedEmbedding {
    weight: std::sync::Arc<QTensor>,
    dense: Option<Tensor>,
    hidden_size: usize,
    span: tracing::Span,
}

impl QuantizedEmbedding {
    pub fn new(weight: std::sync::Arc<QTensor>) -> Result<Self> {
        use candle::quantized::GgmlDType;
        let (_, hidden_size) = weight.shape().dims2()?;
        let dtype = weight.dtype();
        let device = weight.device();
        let has_gather = match dtype {
            GgmlDType::Q8_1 | GgmlDType::Q8K => device.is_cpu(),
            _ => true,
        };
        let dense = if has_gather && hidden_size.is_multiple_of(dtype.block_size()) {
            None
        } else {
            Some(weight.dequantize(&device)?)
        };
        let span = tracing::span!(tracing::Level::TRACE, "qembedding");
        Ok(Self {
            weight,
            dense,
            hidden_size,
            span,
        })
    }

    pub fn from_qtensor(weight: QTensor) -> Result<Self> {
        Self::new(std::sync::Arc::new(weight))
    }

    /// The quantized table, for sharing with a tied output projection.
    pub fn weight(&self) -> &std::sync::Arc<QTensor> {
        &self.weight
    }

    pub fn hidden_size(&self) -> usize {
        self.hidden_size
    }

    /// True when the table is held dequantized (no gather kernel for its dtype).
    pub fn is_dense(&self) -> bool {
        self.dense.is_some()
    }
}

impl Module for QuantizedEmbedding {
    fn forward(&self, ids: &Tensor) -> Result<Tensor> {
        let _enter = self.span.enter();
        match &self.dense {
            None => self.weight.embedding(ids),
            Some(table) => {
                let mut dims = ids.dims().to_vec();
                dims.push(self.hidden_size);
                let ids = ids.flatten_all()?;
                table.index_select(&ids, 0)?.reshape(dims)
            }
        }
    }
}

#[derive(Debug, Clone)]
pub struct Linear {
    weight: QMatMul,
    bias: Option<Tensor>,
}

impl Linear {
    pub fn from_arc(weight: std::sync::Arc<QTensor>, bias: Option<Tensor>) -> Result<Self> {
        let weight = QMatMul::from_weights(weight)?;
        Ok(Self { weight, bias })
    }

    pub fn from_weights(weight: QMatMul, bias: Option<Tensor>) -> Self {
        Self { weight, bias }
    }
}

impl Module for Linear {
    fn forward(&self, x: &Tensor) -> candle::Result<Tensor> {
        let x = x.apply(&self.weight)?;
        match &self.bias {
            None => Ok(x),
            Some(bias) => x.broadcast_add(bias),
        }
    }
}

pub fn linear_b(in_dim: usize, out_dim: usize, bias: bool, vb: VarBuilder) -> Result<Linear> {
    let bias = if bias {
        Some(vb.get(out_dim, "bias")?.dequantize(vb.device())?)
    } else {
        None
    };
    let weight = QMatMul::new(in_dim, out_dim, vb)?;
    Ok(Linear { weight, bias })
}

pub fn linear(in_dim: usize, out_dim: usize, vb: VarBuilder) -> Result<Linear> {
    let bias = vb.get(out_dim, "bias")?.dequantize(vb.device())?;
    let weight = QMatMul::new(in_dim, out_dim, vb)?;
    Ok(Linear {
        weight,
        bias: Some(bias),
    })
}

pub fn layer_norm(size: usize, eps: f64, vb: VarBuilder) -> Result<candle_nn::LayerNorm> {
    let weight = vb.get(size, "weight")?.dequantize(vb.device())?;
    let bias = vb.get(size, "bias")?.dequantize(vb.device())?;
    Ok(candle_nn::LayerNorm::new(weight, bias, eps))
}

pub fn layer_norm_no_bias(size: usize, eps: f64, vb: VarBuilder) -> Result<candle_nn::LayerNorm> {
    let weight = vb.get(size, "weight")?.dequantize(vb.device())?;
    Ok(candle_nn::LayerNorm::new_no_bias(weight, eps))
}

pub fn linear_no_bias(in_dim: usize, out_dim: usize, vb: VarBuilder) -> Result<Linear> {
    let weight = QMatMul::new(in_dim, out_dim, vb)?;
    Ok(Linear { weight, bias: None })
}

#[derive(Debug, Clone)]
pub struct RmsNorm {
    weight: Tensor,
    eps: f64,
    span: tracing::Span,
}

impl RmsNorm {
    pub fn new(size: usize, eps: f64, vb: VarBuilder) -> Result<Self> {
        let span = tracing::span!(tracing::Level::TRACE, "rms-norm");
        let weight = vb.get(size, "weight")?.dequantize(vb.device())?;
        Ok(Self { weight, eps, span })
    }

    pub fn from_qtensor(weight: QTensor, eps: f64) -> Result<Self> {
        let span = tracing::span!(tracing::Level::TRACE, "rms-norm");
        let weight = weight.dequantize(&weight.device())?;
        Ok(Self { weight, eps, span })
    }
}

impl Module for RmsNorm {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let _enter = self.span.enter();
        candle_nn::ops::rms_norm(x, &self.weight, self.eps as f32)
    }
}
