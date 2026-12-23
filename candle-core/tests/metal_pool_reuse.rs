#![cfg(feature = "metal")]
//! `MetalDevice::fresh_allocation_count` counts pool misses (new `MTLBuffer`s):
//! - between readbacks, a freed buffer is reused (GPU-ordered) for the next same-size output;
//! - every readback (`flush_and_wait_current`) and `synchronize` sweeps unused pooled buffers,
//!   so work after it allocates again. This is the behaviour a decode loop pays every step
//!   (Phase 21-02 measurement; a retention policy is left to a later change).

use candle_core::{Device, Result, Tensor};

#[test]
fn metal_pool_miss_counter() -> Result<()> {
    let Ok(dev) = Device::new_metal(0) else {
        eprintln!("no Metal device; skipping");
        return Ok(());
    };
    let Device::Metal(metal) = &dev else {
        unreachable!()
    };
    let x = Tensor::arange(0f32, 64. * 128., &dev)?.reshape((64, 128))?;
    let _ = x.sum_all()?.to_vec0::<f32>()?;

    // Without a readback, dropped outputs are reused: no new MTLBuffers after the first pass.
    let mut y = (&x * 2.0)?;
    drop(y);
    let a = metal.fresh_allocation_count();
    for _ in 0..50 {
        y = (&x * 2.0)?;
        drop(y);
    }
    assert_eq!(
        metal.fresh_allocation_count(),
        a,
        "same-size outputs reuse the pool"
    );

    // A readback sweeps unused buffers, so the next output is a miss again.
    let _ = x.sum_all()?.to_vec0::<f32>()?;
    let b = metal.fresh_allocation_count();
    let _y = (&x * 2.0)?;
    assert!(
        metal.fresh_allocation_count() > b,
        "an output after a readback is a pool miss"
    );

    // synchronize sweeps too.
    drop(_y);
    dev.synchronize()?;
    let c = metal.fresh_allocation_count();
    let _z = (&x * 2.0)?;
    assert!(
        metal.fresh_allocation_count() > c,
        "synchronize sweeps the pool"
    );
    Ok(())
}
