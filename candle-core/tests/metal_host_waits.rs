#![cfg(feature = "metal")]
//! `MetalDevice::host_wait_count` counts host waits: readbacks raise it, enqueue-only work
//! does not. The counter is per device, so parallel tests on other devices do not interfere.

use candle_core::{Device, Result, Tensor};

#[test]
fn metal_host_wait_counter() -> Result<()> {
    let Ok(dev) = Device::new_metal(0) else {
        eprintln!("no Metal device; skipping");
        return Ok(());
    };
    let Device::Metal(metal) = &dev else {
        unreachable!()
    };
    let a = Tensor::arange(0f32, 4096., &dev)?.reshape((64, 64))?;
    let b = (a.matmul(&a.t()?)? + 1.0)?;
    let c = b.exp()?.sum_keepdim(1)?;

    // Enqueue-only work (uploads, matmul, unary, reduce, sort): no host wait.
    let w0 = metal.host_wait_count();
    let mut x = c.clone();
    for _ in 0..200 {
        x = ((x * 0.5)? + &c)?.sqrt()?;
    }
    let _idx = x.flatten_all()?.arg_sort_last_dim(false)?;
    let _up = Tensor::new(&[1u32, 2, 3], &dev)?;
    assert_eq!(
        metal.host_wait_count(),
        w0,
        "enqueue-only ops must not wait"
    );

    // One readback: at least one wait.
    let v = x.flatten_all()?.to_vec1::<f32>()?;
    assert_eq!(v.len(), 64);
    let w1 = metal.host_wait_count();
    assert!(w1 > w0, "to_vec1 must count a host wait ({w0} -> {w1})");

    // Explicit synchronize counts too.
    dev.synchronize()?;
    assert!(
        metal.host_wait_count() > w1,
        "synchronize must count a host wait"
    );
    Ok(())
}
