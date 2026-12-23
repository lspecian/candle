#![cfg(feature = "metal")]
//! Metal quantized matrix-matrix matmul (the `mul_mm` path, used for more than one row) against the
//! CPU dequantized F32 reference, for the 4-bit types whose Metal dequant used to compute the
//! high-nibble scale `d / 16` in half precision. For typical Q4_K super-block scales (`d` around
//! 1e-4) `d / 16` is subnormal in half, so the high nibbles lost about 1% precision and Q4_K
//! prefill was ~10x less accurate than Q8_0 / Q6_K. The remaining error is the half staging of the
//! activations and weights in threadgroup memory (same for every type).

use candle_core::quantized::{GgmlDType, QMatMul, QTensor};
use candle_core::{DType, Device, Module, Result, Tensor};

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
    fn tensor(&mut self, shape: &[usize], scale: f32) -> Result<Tensor> {
        let n: usize = shape.iter().product();
        let v: Vec<f32> = (0..n).map(|_| self.next() * scale).collect();
        Tensor::from_vec(v, shape, &Device::Cpu)
    }
}

fn max_abs(a: &Tensor) -> Result<f32> {
    a.abs()?.flatten_all()?.max(0)?.to_scalar::<f32>()
}

#[test]
fn metal_q4_matmul_rows_match_dequantized_cpu() -> Result<()> {
    let Ok(dev) = Device::new_metal(0) else {
        eprintln!("no Metal device; skipping");
        return Ok(());
    };
    let (n, k) = (768usize, 256usize);
    let mut rng = Rng(0x5EED_04);
    let mut worst = Vec::new();
    for dtype in [GgmlDType::Q4_0, GgmlDType::Q4_1, GgmlDType::Q4K, GgmlDType::Q8_0, GgmlDType::Q6K] {
        // 0.02 is a realistic LLM weight scale; 0.1 keeps d normal for the legacy types.
        for scale in [0.1f32, 0.02] {
            let w = QTensor::quantize(&rng.tensor(&[n, k], scale)?, dtype)?;
            let wd = w.dequantize(&Device::Cpu)?;
            let wm = candle_core::quantized::ggml_file::qtensor_from_ggml(dtype, &w.data()?, vec![n, k], &dev)?;
            let mm = QMatMul::from_qtensor(wm)?;
            for t in [1usize, 16, 64] {
                let x = rng.tensor(&[t, k], 1.0)?;
                let want = x.matmul(&wd.t()?)?;
                let got = mm.forward(&x.to_device(&dev)?)?.to_device(&Device::Cpu)?.to_dtype(DType::F32)?;
                let rel = max_abs(&(&got - &want)?)? / max_abs(&want)?;
                eprintln!("{dtype:?} scale {scale} rows {t}: max|diff| / max|ref| = {rel:.3e}");
                // Half staging alone gives ~3e-4; the half d/16 bug gave 2e-3 .. 2e-2 for Q4_K.
                assert!(rel <= 1e-3, "{dtype:?} scale {scale} rows {t}: relative error {rel:e}");
                worst.push(rel);
            }
        }
    }
    eprintln!("worst relative error {:.3e}", worst.iter().cloned().fold(0f32, f32::max));
    Ok(())
}
