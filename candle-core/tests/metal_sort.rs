#![cfg(feature = "metal")]
//! Metal `arg_sort_last_dim` / `sort_last_dim` against the CPU reference for last dims on both
//! sides of the 1024-thread threadgroup limit of the bitonic kernel.

use candle_core::{DType, Device, IndexOp, Result, Tensor, D};

const NS: [usize; 13] = [
    1, 2, 7, 128, 1000, 1024, 1025, 1500, 2048, 4097, 8192, 16384, 65536,
];

fn metal() -> Option<Device> {
    Device::new_metal(0).ok()
}

/// Deterministic xorshift so the test needs no rand dependency.
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}

#[derive(Clone, Copy, Debug)]
enum Data {
    /// f32 values with roughly 30% duplicates.
    F32Dups,
    /// u32 in [0, 128): heavy duplicates, like routing expert ids.
    U32Small,
    /// f16 values (exactly representable, with duplicates).
    F16,
}

fn make(data: Data, rows: usize, n: usize, seed: u64) -> Result<Tensor> {
    let mut rng = Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
    let len = rows * n;
    match data {
        Data::F32Dups => {
            let mut v: Vec<f32> = Vec::with_capacity(len);
            for i in 0..len {
                let r = rng.next();
                if i > 0 && r % 10 < 3 {
                    // duplicate an earlier value of the same row when there is one
                    let row_start = (i / n) * n;
                    if i > row_start {
                        let j = row_start + (rng.next() as usize % (i - row_start));
                        v.push(v[j]);
                        continue;
                    }
                }
                v.push(((r >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0) as f32 * 1000.0);
            }
            Tensor::from_vec(v, (rows, n), &Device::Cpu)
        }
        Data::U32Small => {
            let v: Vec<u32> = (0..len).map(|_| (rng.next() % 128) as u32).collect();
            Tensor::from_vec(v, (rows, n), &Device::Cpu)
        }
        Data::F16 => {
            // multiples of 1/8 in [-256, 256): exact in f16, ~4096 distinct values
            let v: Vec<f32> = (0..len)
                .map(|_| ((rng.next() % 4096) as f32 - 2048.0) / 8.0)
                .collect();
            Tensor::from_vec(v, (rows, n), &Device::Cpu)?.to_dtype(DType::F16)
        }
    }
}

fn as_f64_rows(t: &Tensor) -> Result<Vec<Vec<f64>>> {
    t.to_device(&Device::Cpu)?.to_dtype(DType::F64)?.to_vec2()
}

fn check_case(dev: &Device, data: Data, rows: usize, n: usize, asc: bool) -> Result<()> {
    let ctx = format!("{data:?} rows={rows} n={n} asc={asc}");
    let cpu = make(data, rows, n, (n * 31 + rows) as u64)?;
    let gpu = cpu.to_device(dev)?;

    let (cpu_sorted, _) = cpu.sort_last_dim(asc)?;
    let want = as_f64_rows(&cpu_sorted)?;

    let idx = gpu.arg_sort_last_dim(asc)?;
    assert_eq!(idx.dims(), &[rows, n], "{ctx}: index shape");
    assert_eq!(idx.dtype(), DType::U32, "{ctx}: index dtype");
    let idx_rows: Vec<Vec<u32>> = idx.to_device(&Device::Cpu)?.to_vec2()?;
    for (r, row) in idx_rows.iter().enumerate() {
        let mut seen = vec![false; n];
        for &i in row {
            let i = i as usize;
            assert!(i < n, "{ctx}: row {r} index {i} out of range");
            assert!(
                !seen[i],
                "{ctx}: row {r} index {i} repeated (not a permutation)"
            );
            seen[i] = true;
        }
    }
    let gathered = as_f64_rows(&gpu.gather(&idx, D::Minus1)?)?;
    for r in 0..rows {
        if gathered[r] != want[r] {
            let first = (0..n).find(|&i| gathered[r][i] != want[r][i]).unwrap();
            panic!(
                "{ctx}: row {r} gather(src, idx) differs from CPU sort at {first}: got {} want {}",
                gathered[r][first], want[r][first]
            );
        }
    }

    let (vals, _) = gpu.sort_last_dim(asc)?;
    assert_eq!(as_f64_rows(&vals)?, want, "{ctx}: sort_last_dim values");
    Ok(())
}

#[test]
fn metal_sort_matches_cpu_all_sizes() -> Result<()> {
    let Some(dev) = metal() else {
        eprintln!("no Metal device; skipping");
        return Ok(());
    };
    let mut failures = vec![];
    for data in [Data::F32Dups, Data::U32Small, Data::F16] {
        for rows in [1usize, 3] {
            for n in NS {
                for asc in [true, false] {
                    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        check_case(&dev, data, rows, n, asc)
                    }));
                    match r {
                        Ok(Ok(())) => {}
                        Ok(Err(e)) => failures
                            .push(format!("{data:?} rows={rows} n={n} asc={asc}: error {e}")),
                        Err(p) => {
                            let msg = p
                                .downcast_ref::<String>()
                                .cloned()
                                .or_else(|| p.downcast_ref::<&str>().map(|s| s.to_string()))
                                .unwrap_or_default();
                            failures.push(msg)
                        }
                    }
                }
            }
        }
    }
    for f in &failures {
        eprintln!("FAIL {f}");
    }
    assert!(failures.is_empty(), "{} failing cases", failures.len());
    Ok(())
}

/// Inputs that start at a non-zero buffer offset (a contiguous narrow) take the same paths.
#[test]
fn metal_sort_offset_input() -> Result<()> {
    let Some(dev) = metal() else {
        return Ok(());
    };
    for n in [1000usize, 1025, 4097, 8192] {
        for asc in [true, false] {
            let cpu = make(Data::F32Dups, 4, n, n as u64)?;
            let cpu_view = cpu.i(1..4)?;
            let gpu_view = cpu.to_device(&dev)?.i(1..4)?;
            assert!(gpu_view.is_contiguous());
            let (want, _) = cpu_view.sort_last_dim(asc)?;
            let idx = gpu_view.arg_sort_last_dim(asc)?;
            let got = gpu_view.gather(&idx, D::Minus1)?;
            assert_eq!(
                as_f64_rows(&got)?,
                as_f64_rows(&want)?,
                "offset n={n} asc={asc}"
            );
        }
    }
    Ok(())
}

/// Dtypes the multi-block sort does not cover must error above 1024, never return garbage.
#[test]
fn metal_sort_unsupported_dtype_errors_above_1024() -> Result<()> {
    let Some(dev) = metal() else {
        return Ok(());
    };
    let mut exercised = 0;
    for dtype in [DType::F64, DType::I32, DType::I16] {
        let v: Vec<f32> = (0..2048).map(|i| ((i * 7919) % 2048) as f32).collect();
        let Ok(t) = Tensor::from_vec(v, (1, 2048), &Device::Cpu)?
            .to_dtype(dtype)
            .and_then(|t| t.to_device(&dev))
        else {
            // dtype not available on this Metal device at all
            continue;
        };
        exercised += 1;
        for asc in [true, false] {
            match t.arg_sort_last_dim(asc) {
                Err(e) => assert!(
                    e.to_string().contains("is not supported for"),
                    "{dtype:?} asc={asc}: unexpected error: {e}"
                ),
                Ok(idx) => panic!(
                    "{dtype:?} asc={asc}: expected an error, got {:?}",
                    idx.shape()
                ),
            }
        }
        // <= 1024 stays on the bitonic kernel: either right or an error (F64 has no kernel)
        let small = t.narrow(1, 0, 1024)?.contiguous()?;
        if let Ok(idx) = small.arg_sort_last_dim(true) {
            let got = small.gather(&idx, D::Minus1)?;
            let (want, _) = small.to_device(&Device::Cpu)?.sort_last_dim(true)?;
            assert_eq!(as_f64_rows(&got)?, as_f64_rows(&want)?, "{dtype:?} n=1024");
        }
    }
    eprintln!("unsupported-dtype cases exercised: {exercised}");
    assert!(
        exercised > 0,
        "no unsupported dtype could be placed on Metal"
    );
    Ok(())
}
