#![cfg(feature = "metal")]
//! The Metal buffer pools keep unused buffers across a CPU readback (up to
//! `CANDLE_METAL_POOL_RETAIN_BYTES`), so a decode-style loop that reads back once per step
//! stops creating new `MTLBuffer`s after the first step. An explicit `synchronize` still sweeps.

use candle_core::{Device, Result, Tensor};

fn step(x: &Tensor) -> Result<f32> {
    let h = ((x * 2.0)? + 1.0)?.tanh()?;
    let w = h.matmul(&h.t()?)?;
    let y = (w.exp()?.max_keepdim(1)? * 3.0)?.sum_keepdim(1)?;
    // readback, like sampling one token per decode step
    y.sum_all()?.to_vec0::<f32>()
}

#[test]
fn metal_pool_reuses_buffers_across_readbacks() -> Result<()> {
    if std::env::var("CANDLE_METAL_POOL_RETAIN_BYTES").as_deref() == Ok("0") {
        eprintln!("CANDLE_METAL_POOL_RETAIN_BYTES=0 restores sweep-on-readback; skipping");
        return Ok(());
    }
    let Ok(dev) = Device::new_metal(0) else {
        eprintln!("no Metal device; skipping");
        return Ok(());
    };
    let Device::Metal(metal) = &dev else {
        unreachable!()
    };
    let x = Tensor::arange(0f32, 64. * 128., &dev)?.reshape((64, 128))?;
    let x = (x / 8192.0)?;
    let first = step(&x)?;
    let _ = step(&x)?;
    let warm = metal.fresh_allocation_count();
    for i in 0..20 {
        let v = step(&x)?;
        assert_eq!(v, first, "step {i} result");
    }
    let after = metal.fresh_allocation_count();
    assert_eq!(
        after, warm,
        "steady-state steps with one readback each must reuse pooled buffers ({warm} -> {after})"
    );

    // An explicit wait (synchronize / release_unused_buffers) still empties the pools.
    dev.synchronize()?;
    let _ = step(&x)?;
    assert!(
        metal.fresh_allocation_count() > after,
        "synchronize must sweep unused pooled buffers"
    );
    Ok(())
}
