use crate::{DType, Result};

use candle_metal_kernels::{
    metal::{
        BlitCommandsGuard, Buffer, BufferMap, Commands, CommandsGuard, Device, MTLResourceOptions,
        ResidencySet,
    },
    Kernels,
};
use objc2_foundation::NSURL;
use objc2_metal::{MTLCaptureDescriptor, MTLCaptureDestination, MTLCaptureManager};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock};

use super::MetalError;

/// Unique identifier for metal devices.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DeviceId(usize);

impl DeviceId {
    pub(crate) fn new() -> Self {
        // https://users.rust-lang.org/t/idiomatic-rust-way-to-generate-unique-id/33805
        use std::sync::atomic;
        static COUNTER: atomic::AtomicUsize = atomic::AtomicUsize::new(1);
        Self(COUNTER.fetch_add(1, atomic::Ordering::Relaxed))
    }
}

#[derive(Clone)]
pub struct MetalDevice {
    /// Unique identifier, the registryID is not sufficient as it identifies the GPU rather than
    /// the device itself.
    pub(crate) id: DeviceId,

    /// Raw metal device: <https://developer.apple.com/documentation/metal/mtldevice?language=objc>
    pub(crate) device: Device,

    pub(crate) commands: Arc<Commands>,

    /// Simple allocator struct.
    /// The buffers are stored in size buckets since ML tends to use similar shapes over and over.
    /// We store the buffers in [`Arc`] because it's much faster than Obj-c internal ref counting
    /// (could be linked to FFI communication overhead).
    ///
    /// Whenever a buffer has a strong_count==1, we can reuse it, it means it was dropped in the
    /// graph calculation, and only we the allocator kept a reference to it, therefore it's free
    /// to be reused. However, in order for this to work, we need to guarantee the order of
    /// operation, so that this buffer is not being used by another kernel at the same time.
    /// Arc is the CPU reference count, it doesn't mean anything on the GPU side of things.
    ///
    /// Whenever we actually allocate a new buffer, we make a full sweep to clean up unused buffers
    /// (strong_count = 1).
    pub(crate) buffers: Arc<RwLock<BufferMap>>,

    /// Same as `buffers` but uses `PRIVATE_RESOURCE_OPTIONS` (StorageModePrivate on macOS).
    /// Intermediate compute buffers don't need CPU access so Private avoids coherency overhead.
    pub(crate) private_buffers: Arc<RwLock<BufferMap>>,

    /// Simple keeper struct to keep track of the already compiled kernels so we can reuse them.
    /// Heavily used by [`candle_metal_kernels`]
    pub(crate) kernels: Arc<Kernels>,
    /// Seed for random number generation.
    pub(crate) seed: Arc<Mutex<Buffer>>,
    /// Last seed value set on this device.
    pub(crate) seed_value: Arc<RwLock<u64>>,
    /// Residency set registered on the command queue.
    pub(crate) residency_set: Arc<ResidencySet>,
    /// Number of new `MTLBuffer`s the pools had to create (pool misses).
    pub(crate) fresh_allocations: Arc<AtomicU64>,
}

/// Default for [`pool_retain_bytes`]: unused pooled buffers kept across a readback.
#[cfg(target_os = "ios")]
const DEFAULT_POOL_RETAIN_BYTES: usize = 64 << 20;
#[cfg(not(target_os = "ios"))]
const DEFAULT_POOL_RETAIN_BYTES: usize = 256 << 20;

/// How many bytes of unused pooled buffers a CPU readback ([`MetalDevice::flush_and_wait_current`])
/// may leave in the pools. `CANDLE_METAL_POOL_RETAIN_BYTES` overrides it; `0` restores the
/// previous behaviour of dropping every unused buffer after each readback.
fn pool_retain_bytes() -> usize {
    static RETAIN: OnceLock<usize> = OnceLock::new();
    *RETAIN.get_or_init(|| {
        std::env::var("CANDLE_METAL_POOL_RETAIN_BYTES")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(DEFAULT_POOL_RETAIN_BYTES)
    })
}

/// Whether a readback should sweep the pools, given the bytes their unused buffers hold.
fn should_sweep_after_readback(unused_bytes: usize, retain_bytes: usize) -> bool {
    unused_bytes > retain_bytes
}

// Resource options used for creating buffers. Shared storage mode allows both CPU and GPU to access the buffer.
pub const RESOURCE_OPTIONS: MTLResourceOptions = objc2_metal::MTLResourceOptions(
    MTLResourceOptions::StorageModeShared.0 | MTLResourceOptions::HazardTrackingModeUntracked.0,
);
// Resource options used for `new_private_buffer`. This uses `private` where supported.
#[cfg(target_os = "ios")]
pub const PRIVATE_RESOURCE_OPTIONS: MTLResourceOptions = RESOURCE_OPTIONS;
#[cfg(not(target_os = "ios"))]
pub const PRIVATE_RESOURCE_OPTIONS: MTLResourceOptions = objc2_metal::MTLResourceOptions(
    MTLResourceOptions::StorageModePrivate.0 | MTLResourceOptions::HazardTrackingModeUntracked.0,
);

impl std::fmt::Debug for MetalDevice {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "MetalDevice({:?})", self.id)
    }
}

impl std::ops::Deref for MetalDevice {
    type Target = Device;

    fn deref(&self) -> &Self::Target {
        &self.device
    }
}

impl MetalDevice {
    pub fn id(&self) -> DeviceId {
        self.id
    }

    pub fn metal_device(&self) -> &Device {
        &self.device
    }

    /// Set the directory containing pre-compiled `.metallib` files.
    ///
    /// When set, kernel loading will try the pre-compiled binary first before
    /// falling back to runtime source compilation. This is critical on iOS
    /// where runtime shader compilation can fail with
    /// `XPC_ERROR_CONNECTION_INTERRUPTED` under memory pressure.
    pub fn set_metallib_dir(&self, path: impl Into<std::path::PathBuf>) {
        self.kernels.set_metallib_dir(path);
    }

    fn drop_unused_buffers(&self) -> Result<()> {
        let mut dropped: Vec<Arc<Buffer>> = vec![];
        {
            let mut buffers = self.buffers.write().map_err(MetalError::from)?;
            let mut private_buffers = self.private_buffers.write().map_err(MetalError::from)?;
            for subbuffers in buffers.values_mut().chain(private_buffers.values_mut()) {
                subbuffers.retain(|s| {
                    if Arc::strong_count(s) == 1 {
                        dropped.push(s.clone());
                        false
                    } else {
                        true
                    }
                });
            }
        }
        // One residency-set commit for the whole sweep instead of one per buffer. Nothing can
        // claim these buffers any more (they left the pools), and the set's own retain keeps
        // them alive until they are removed here.
        if !dropped.is_empty() {
            self.residency_set
                .remove_batch(dropped.iter().map(|b| b.as_ref()));
        }
        Ok(())
    }

    /// Bytes held by pooled buffers no tensor references (strong count 1).
    fn unused_pooled_bytes(&self) -> Result<usize> {
        let mut total = 0;
        for pool in [&self.buffers, &self.private_buffers] {
            let pool = pool.read().map_err(MetalError::from)?;
            for subbuffers in pool.values() {
                for b in subbuffers {
                    if Arc::strong_count(b) == 1 {
                        total += b.length();
                    }
                }
            }
        }
        Ok(total)
    }

    /// After a readback: keep unused pooled buffers while they hold at most
    /// [`pool_retain_bytes`], so a decode loop that reads back once per step reuses the same
    /// buffers every step instead of re-creating them (new `MTLBuffer` + residency commit).
    /// Above the budget (e.g. after a large prefill) sweep everything as before.
    fn trim_unused_buffers_after_readback(&self) -> Result<()> {
        let retain = pool_retain_bytes();
        if retain == 0 || should_sweep_after_readback(self.unused_pooled_bytes()?, retain) {
            self.drop_unused_buffers()?;
        }
        Ok(())
    }

    /// Number of new `MTLBuffer`s the pooled allocators had to create so far on this device
    /// (`new_buffer`, `allocate_buffer`/`allocate_zeros` misses and every non-reused
    /// `new_buffer_with_data`). Relaxed load; meant for tests and diagnostics.
    pub fn fresh_allocation_count(&self) -> u64 {
        self.fresh_allocations.load(Ordering::Relaxed)
    }

    /// Release all Metal buffers from the pool that are no longer referenced
    /// by any tensor. Call this after dropping model weights to reclaim GPU
    /// memory — without it, buffers stay pooled for reuse indefinitely.
    ///
    /// Waits for in-flight GPU work first (upstream only drops pooled buffers
    /// and residency-set entries after a wait), then sweeps the pools.
    pub fn release_unused_buffers(&self) -> Result<()> {
        self.wait_until_completed()
    }

    pub fn command_encoder<'a>(&'a self) -> Result<CommandsGuard<'a>> {
        let command_encoder = self.commands.command_encoder().map_err(MetalError::from)?;
        Ok(command_encoder)
    }

    pub fn blit_command_encoder(&self) -> Result<BlitCommandsGuard<'_>> {
        let command_encoder = self
            .commands
            .blit_command_encoder()
            .map_err(MetalError::from)?;
        Ok(command_encoder)
    }

    pub fn wait_until_completed(&self) -> Result<()> {
        self.commands
            .wait_until_completed()
            .map_err(MetalError::from)?;

        self.drop_unused_buffers()?;
        Ok(())
    }

    /// Commit and wait on the buffer holding the caller's work; safe for concurrent CPU readbacks.
    ///
    /// Unlike [`Self::wait_until_completed`] this does not sweep the buffer pools unless their
    /// unused buffers exceed `CANDLE_METAL_POOL_RETAIN_BYTES` (default 256 MiB, 64 MiB on iOS).
    pub fn flush_and_wait_current(&self) -> Result<()> {
        self.commands
            .flush_and_wait_current()
            .map_err(MetalError::from)?;

        self.trim_unused_buffers_after_readback()?;
        Ok(())
    }

    /// Number of times the host has blocked on this device's GPU work: every
    /// [`Self::wait_until_completed`] / `synchronize` and every [`Self::flush_and_wait_current`]
    /// (CPU readbacks such as `to_vec*`). Per device (command queue); a relaxed atomic load.
    pub fn host_wait_count(&self) -> u64 {
        self.commands.host_wait_count()
    }

    pub fn kernels(&self) -> &Kernels {
        &self.kernels
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    /// Returns the total number of bytes currently allocated by this Metal device.
    ///
    /// Useful for diagnosing memory leaks: if this value doesn't decrease after
    /// dropping model weights and calling `release_unused_buffers()`, something
    /// is still holding buffer references.
    pub fn current_allocated_size(&self) -> usize {
        self.device.current_allocated_size()
    }

    /// Registers buffers in the device's residency set, keeping them
    /// permanently GPU-resident instead of paying per-command-buffer residency
    /// bookkeeping. Useful for buffers candle did not allocate, e.g.
    /// `newBufferWithBytesNoCopy` views over an mmap'd weights file. No-op on
    /// systems without residency-set support.
    pub fn register_buffers<'a>(&self, bufs: impl IntoIterator<Item = &'a Buffer>) {
        self.residency_set.insert_batch(bufs);
    }

    /// Unregisters buffers previously passed to `register_buffers`, releasing
    /// the set's retain so they can be deallocated. Only unregister buffers
    /// you registered yourself, after GPU work referencing them has completed.
    pub fn unregister_buffers<'a>(&self, bufs: impl IntoIterator<Item = &'a Buffer>) {
        self.residency_set.remove_batch(bufs);
    }

    /// Returns a builder for buffer allocation. See `BufferBuilder`.
    pub fn new_buffer_builder(&self) -> BufferBuilder<'_> {
        BufferBuilder::new(self)
    }

    /// Creates a new buffer (not necessarily zeroed).
    ///
    /// Uses StorageModePrivate on macOS for faster GPU access (no CPU coherency overhead).
    /// Falls back to StorageModeShared on iOS where Private is not always available.
    pub fn new_buffer(
        &self,
        element_count: usize,
        dtype: DType,
        _name: &str,
    ) -> Result<Arc<Buffer>> {
        let size = element_count * dtype.size_in_bytes();
        let mut buffers = self.private_buffers.write().map_err(MetalError::from)?;
        if let Some(b) = find_available_buffer(size, &buffers) {
            return Ok(b.clone());
        }
        let size = buf_size(size);
        let subbuffers = buffers.entry(size).or_insert(vec![]);

        let new_buffer = self
            .device
            .new_buffer(size, PRIVATE_RESOURCE_OPTIONS)
            .map_err(MetalError::from)?;
        self.fresh_allocations.fetch_add(1, Ordering::Relaxed);
        let new_buffer = Arc::new(new_buffer);
        self.residency_set.insert(&new_buffer);
        subbuffers.push(new_buffer.clone());
        Ok(new_buffer)
    }

    /// Creates a new private buffer (not necessarily zeroed).
    ///
    /// This is intentionally not in the Metal buffer pool to allow the efficient implementation of persistent buffers.
    pub fn new_private_buffer(
        &self,
        element_count: usize,
        dtype: DType,
        _name: &str,
    ) -> Result<Arc<Buffer>> {
        let size = element_count * dtype.size_in_bytes();
        let buffer = self
            .device
            .new_buffer(size, PRIVATE_RESOURCE_OPTIONS)
            .map_err(MetalError::from)?;
        let buffer = Arc::new(buffer);
        self.residency_set.insert(&buffer);
        Ok(buffer)
    }

    /// Creates a new buffer from data, reusing a pooled buffer when that is provably safe.
    ///
    /// Reuse is only attempted while the device has **no pending GPU work**. The data is
    /// written by the CPU at once, so a pooled buffer whose last tensor was dropped while a
    /// queued, uncommitted or in-flight kernel still reads it must not be overwritten: `Arc`
    /// strong counts track CPU references only. While work is pending this always allocates
    /// fresh, which is upstream candle's behaviour.
    ///
    /// When idle (e.g. reloading a model after its old weights were dropped and the last
    /// readback waited), an unused pooled buffer of **exactly** `size` bytes is refilled
    /// instead of calling `MTLDevice.newBufferWithBytes`. This matters on iOS where Metal's
    /// allocator retains freed pages: reusing the same buffer avoids the 2x memory spike of
    /// old retained pages plus a fresh allocation, which can trigger jetsam kills.
    ///
    /// Only exact-size matches are used (not "at least size") because callers may
    /// depend on `buffer.length()` matching the data size.
    pub fn new_buffer_with_data<T>(&self, data: &[T]) -> Result<Arc<Buffer>> {
        let size = core::mem::size_of_val(data);

        // Claim a candidate first (strong_count -> 2 so no other allocation can take it, and
        // no new GPU work can reference it), then check that all previously encoded work has
        // finished. Checking idleness before claiming would race with another thread encoding
        // a read of the buffer and dropping its tensor in between.
        let claimed = {
            let buffers = self.buffers.write().map_err(MetalError::from)?;
            buffers
                .get(&size)
                .and_then(|subbuffers| subbuffers.iter().find(|b| Arc::strong_count(*b) == 1))
                .cloned()
        };
        if let Some(existing) = claimed {
            if self.commands.is_idle() {
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        data.as_ptr() as *const u8,
                        existing.contents(),
                        size,
                    );
                }
                return Ok(existing);
            }
            // GPU work may still read it; leave it to GPU-ordered reuse or the next wait.
            drop(existing);
        }

        // No reusable buffer — allocate a fresh one from Metal.
        let new_buffer = self
            .device
            .new_buffer_with_data(data.as_ptr().cast(), size, RESOURCE_OPTIONS)
            .map_err(MetalError::from)?;
        self.fresh_allocations.fetch_add(1, Ordering::Relaxed);
        let mut buffers = self.buffers.write().map_err(MetalError::from)?;

        let subbuffers = buffers.entry(size).or_insert(vec![]);

        let new_buffer = Arc::new(new_buffer);
        self.residency_set.insert(&new_buffer);
        subbuffers.push(new_buffer.clone());
        Ok(new_buffer)
    }

    pub fn allocate_zeros(&self, size_in_bytes: usize) -> Result<Arc<Buffer>> {
        let buffer = self.allocate_buffer(size_in_bytes)?;
        let mut blit = self.blit_command_encoder()?;
        blit.set_label("zeros");
        blit.fill_buffer(&buffer, (0, buffer.length()), 0);
        /*
        // Alternative impl
        if size_in_bytes > 0 {
            let encoder = self.command_encoder()?;
            call_const_fill(
                &self.device,
                &encoder,
                &self.kernels,
                "fill_u8",
                size_in_bytes,
                &buffer,
                0u8,
            )
            .map_err(crate::Error::wrap)?;
        }
        */
        Ok(buffer)
    }

    /// The critical allocator algorithm
    pub fn allocate_buffer(&self, size: usize) -> Result<Arc<Buffer>> {
        let mut buffers = self.buffers.write().map_err(MetalError::from)?;
        if let Some(b) = find_available_buffer(size, &buffers) {
            // Cloning also ensures we increment the strong count
            return Ok(b.clone());
        }
        let size = buf_size(size);
        let subbuffers = buffers.entry(size).or_insert(vec![]);

        let new_buffer = self
            .device
            .new_buffer(size, RESOURCE_OPTIONS)
            .map_err(MetalError::from)?;
        self.fresh_allocations.fetch_add(1, Ordering::Relaxed);
        let new_buffer = Arc::new(new_buffer);
        self.residency_set.insert(&new_buffer);
        subbuffers.push(new_buffer.clone());
        Ok(new_buffer)
    }

    /// Create a metal GPU capture trace on [`path`].
    pub fn capture<P: AsRef<Path>>(&self, path: P) -> Result<()> {
        let capture = unsafe { MTLCaptureManager::sharedCaptureManager() };
        let descriptor = MTLCaptureDescriptor::new();
        descriptor.setDestination(MTLCaptureDestination::GPUTraceDocument);
        descriptor.set_capture_device(self.device().as_ref());
        // The [set_output_url] call requires an absolute path so we convert it if needed.
        if path.as_ref().is_absolute() {
            let url = NSURL::from_file_path(path);
            descriptor.setOutputURL(url.as_deref());
        } else {
            let path = std::env::current_dir()?.join(path);
            let url = NSURL::from_file_path(path);
            descriptor.setOutputURL(url.as_deref());
        }

        capture
            .startCaptureWithDescriptor_error(&descriptor)
            .map_err(|e| MetalError::from(e.to_string()))?;
        Ok(())
    }
}

fn buf_size(size: usize) -> usize {
    size.next_power_of_two()
}

/// Applies the [`BufferBuilder`] label, clearing any stale label on a reused pooled buffer.
#[cfg(feature = "metal-debug-labels")]
#[inline]
fn buffer_label(buffer: &Buffer, label: Option<&str>) {
    buffer.set_label(label.unwrap_or("unlabeled"));
}
#[cfg(not(feature = "metal-debug-labels"))]
#[inline]
fn buffer_label(_buffer: &Buffer, _label: Option<&str>) {}

type DataUpload<'a> = Box<dyn FnOnce(&MetalDevice) -> Result<Arc<Buffer>> + 'a>;

enum BufferInit<'a> {
    Typed { elem_count: usize, dtype: DType },
    Size(usize),
    Zeros(usize),
    Data(DataUpload<'a>),
}

/// Builder for `MTLBuffer` allocations; pool reuse handled by [`MetalDevice`].
pub struct BufferBuilder<'a> {
    device: &'a MetalDevice,
    label: Option<&'a str>,
}

/// [`BufferBuilder`] with an init kind set; `build()` lives here.
pub struct ReadyBufferBuilder<'a> {
    device: &'a MetalDevice,
    init: BufferInit<'a>,
    label: Option<&'a str>,
}

impl<'a> BufferBuilder<'a> {
    fn new(device: &'a MetalDevice) -> Self {
        Self {
            device,
            label: None,
        }
    }

    /// Allocate elem_count * dtype size bytes, uninitialized, private storage.
    pub fn with_size_for(self, elem_count: usize, dtype: DType) -> ReadyBufferBuilder<'a> {
        self.ready(BufferInit::Typed { elem_count, dtype })
    }

    /// Allocate size bytes, uninitialized, shared storage.
    pub fn with_size(self, size: usize) -> ReadyBufferBuilder<'a> {
        self.ready(BufferInit::Size(size))
    }

    /// Allocate size bytes, zero-filled, shared storage. Pool rounding may make
    /// the allocation larger than size; the extra bytes are also zeroed.
    pub fn with_zeros(self, size: usize) -> ReadyBufferBuilder<'a> {
        self.ready(BufferInit::Zeros(size))
    }

    /// Allocate a shared buffer initialized from data. Reuses an exact-size pooled
    /// buffer only when the device has no pending GPU work; see
    /// [`MetalDevice::new_buffer_with_data`].
    pub fn with_data<T>(self, data: &'a [T]) -> ReadyBufferBuilder<'a> {
        self.ready(BufferInit::Data(Box::new(move |device| {
            device.new_buffer_with_data(data)
        })))
    }

    pub fn with_label(mut self, label: &'a str) -> Self {
        self.label = Some(label);
        self
    }

    #[inline]
    fn ready(self, init: BufferInit<'a>) -> ReadyBufferBuilder<'a> {
        ReadyBufferBuilder {
            device: self.device,
            init,
            label: self.label,
        }
    }
}

impl<'a> ReadyBufferBuilder<'a> {
    pub fn with_label(mut self, label: &'a str) -> Self {
        self.label = Some(label);
        self
    }

    pub fn build(self) -> Result<Arc<Buffer>> {
        let buffer = match self.init {
            BufferInit::Typed { elem_count, dtype } => {
                self.device.new_buffer(elem_count, dtype, "")?
            }
            BufferInit::Size(size) => self.device.allocate_buffer(size)?,
            BufferInit::Zeros(size) => self.device.allocate_zeros(size)?,
            BufferInit::Data(upload) => upload(self.device)?,
        };
        buffer_label(&buffer, self.label);
        Ok(buffer)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_buf_size_exact_powers_of_two() {
        assert_eq!(buf_size(1), 1);
        assert_eq!(buf_size(2), 2);
        assert_eq!(buf_size(4), 4);
        assert_eq!(buf_size(8), 8);
        assert_eq!(buf_size(16), 16);
        assert_eq!(buf_size(1024), 1024);
    }

    #[test]
    fn test_buf_size_rounds_up() {
        assert_eq!(buf_size(3), 4);
        assert_eq!(buf_size(5), 8);
        assert_eq!(buf_size(6), 8);
        assert_eq!(buf_size(7), 8);
        assert_eq!(buf_size(9), 16);
        assert_eq!(buf_size(1000), 1024);
        assert_eq!(buf_size(1025), 2048);
    }

    #[test]
    fn readback_sweep_only_above_retain_budget() {
        assert!(!should_sweep_after_readback(0, 256 << 20));
        assert!(!should_sweep_after_readback(256 << 20, 256 << 20));
        assert!(should_sweep_after_readback((256 << 20) + 1, 256 << 20));
        assert!(should_sweep_after_readback(1, 0));
    }

    #[test]
    fn test_buf_size_bf16_f16_scalar() {
        // BF16 and F16 are 2 bytes per element. A scalar tensor requests
        // a 2-byte buffer. This must not be rounded down to 1.
        assert_eq!(buf_size(2), 2);
    }
}

fn find_available_buffer(size: usize, buffers: &BufferMap) -> Option<Arc<Buffer>> {
    let mut best_buffer: Option<&Arc<Buffer>> = None;
    let mut best_buffer_size = usize::MAX;
    for (buffer_size, subbuffers) in buffers.iter() {
        if buffer_size >= &size && buffer_size < &best_buffer_size {
            for sub in subbuffers {
                if Arc::strong_count(sub) == 1 {
                    best_buffer = Some(sub);
                    best_buffer_size = *buffer_size;
                }
            }
        }
    }
    best_buffer.cloned()
}
