#![cfg(feature = "metal")]

use candle_core::{Device, Result, Storage, Tensor};

fn buffer_addr(t: &Tensor) -> usize {
    let (storage, _) = t.storage_and_layout();
    match &*storage {
        Storage::Metal(s) => s.buffer().contents() as usize,
        _ => unreachable!("metal tensor expected"),
    }
}

// A pooled upload buffer must not be overwritten from the CPU while queued GPU work still reads it.
#[test]
fn upload_does_not_overwrite_buffer_read_by_pending_work() -> Result<()> {
    let device = Device::new_metal(0)?;
    for round in 0..16u32 {
        let n = 4096 + round as usize;
        let a_vals: Vec<f32> = (0..n).map(|i| i as f32).collect();
        let b_vals: Vec<f32> = vec![-7.0; n];
        let a = Tensor::from_vec(a_vals.clone(), n, &device)?;
        // Encoded but not committed: reads `a`'s buffer later on the GPU.
        let out = a.affine(2.0, 1.0)?;
        drop(a);
        // Same byte size as `a`: must not reuse its buffer while `out` is pending.
        let b = Tensor::from_vec(b_vals.clone(), n, &device)?;
        let got = out.to_vec1::<f32>()?;
        let want: Vec<f32> = a_vals.iter().map(|x| 2.0 * x + 1.0).collect();
        let bad = got.iter().zip(&want).filter(|(g, w)| g != w).count();
        assert_eq!(
            bad,
            0,
            "round {round}: {bad}/{n} outputs saw the later upload, e.g. {:?}",
            &got[..4]
        );
        assert!(
            b.to_vec1::<f32>()? == b_vals,
            "round {round}: later upload corrupted"
        );
    }
    Ok(())
}

// Once the device is idle, a same-size upload still reuses the pooled allocation (iOS reload path).
#[test]
fn upload_reuses_pooled_buffer_when_idle() -> Result<()> {
    let device = Device::new_metal(0)?;
    let n = 12345usize;
    let a = Tensor::from_vec(vec![1f32; n], n, &device)?;
    let out = a.affine(3.0, 0.0)?;
    assert_eq!(out.to_vec1::<f32>()?, vec![3f32; n]);
    let a_addr = buffer_addr(&a);
    drop(out);
    drop(a);
    let b = Tensor::from_vec(vec![5f32; n], n, &device)?;
    assert_eq!(
        buffer_addr(&b),
        a_addr,
        "idle same-size upload should reuse the pool"
    );
    assert_eq!(b.to_vec1::<f32>()?, vec![5f32; n]);
    Ok(())
}
