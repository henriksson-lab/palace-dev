//! Opt-in native raycaster measurements. Disabled unless a benchmark enables them.
//! CPU interval sums can overlap (request and use-table downloads run concurrently).
use crate::vulkan::{state::VulkanState, DeviceContext};
use ash::vk;
use std::{cell::Cell, time::Instant};

#[derive(Clone, Copy, Debug, Default)]
pub struct RaycastProfile {
    pub feedback_downloads: u64,
    pub feedback_download_ms: f64,
    pub requested_chunks: u64,
    pub source_batches: u64,
    pub source_wait_ms: f64,
    pub upload_commands: u64,
    pub upload_bytes: u64,
    pub dispatches: u64,
    pub gpu_samples: u64,
    pub gpu_ms: f64,
}
thread_local! {
    static ENABLED: Cell<bool> = const { Cell::new(false) };
    static PROFILE: Cell<RaycastProfile> = Cell::new(RaycastProfile::default());
}
/// Enable only on the thread driving Palace's resolve loop. Does not add GPU waits.
pub fn set_enabled(enabled: bool) {
    ENABLED.set(enabled);
}
pub fn enabled() -> bool {
    ENABLED.get()
}
pub fn take() -> RaycastProfile {
    PROFILE.replace(RaycastProfile::default())
}
pub(crate) fn start() -> Option<Instant> {
    enabled().then(Instant::now)
}
fn update(f: impl FnOnce(&mut RaycastProfile)) {
    PROFILE.with(|cell| {
        let mut p = cell.get();
        f(&mut p);
        cell.set(p);
    });
}
pub(crate) fn feedback(start: Option<Instant>) {
    if let Some(start) = start {
        update(|p| {
            p.feedback_downloads += 1;
            p.feedback_download_ms += start.elapsed().as_secs_f64() * 1000.;
        });
    }
}
pub(crate) fn source(start: Option<Instant>, chunks: usize) {
    if let Some(start) = start {
        update(|p| {
            p.source_batches += 1;
            p.requested_chunks += chunks as u64;
            p.source_wait_ms += start.elapsed().as_secs_f64() * 1000.;
        });
    }
}
/// Count actual copy commands, including sources decoded directly into staging memory.
pub fn record_upload(bytes: u64) {
    if enabled() {
        update(|p| {
            p.upload_commands += 1;
            p.upload_bytes += bytes;
        });
    }
}
pub(crate) struct Queries {
    pool: vk::QueryPool,
    pending: Cell<bool>,
    period: f64,
}
impl VulkanState for Queries {
    unsafe fn deinitialize(&mut self, device: &DeviceContext) {
        device.functions().destroy_query_pool(self.pool, None);
    }
}
pub(crate) fn create_queries(device: &DeviceContext, (): ()) -> Result<Queries, crate::Error> {
    let info = vk::QueryPoolCreateInfo::default()
        .query_type(vk::QueryType::TIMESTAMP)
        .query_count(2);
    Ok(Queries {
        pool: unsafe { device.functions().create_query_pool(&info, None) }?,
        pending: Cell::new(false),
        period: f64::from(device.physical_device_properties().limits.timestamp_period),
    })
}
impl Queries {
    /// Poll the preceding dispatch only after its normal feedback download; never WAIT.
    pub(crate) fn collect(&self, device: &DeviceContext) {
        if !self.pending.get() {
            return;
        }
        let mut values = [0u64; 2];
        if unsafe {
            device.functions().get_query_pool_results(
                self.pool,
                0,
                &mut values,
                vk::QueryResultFlags::TYPE_64,
            )
        }
        .is_ok()
        {
            self.pending.set(false);
            update(|p| {
                p.gpu_samples += 1;
                p.gpu_ms += values[1].saturating_sub(values[0]) as f64 * self.period / 1_000_000.;
            });
        }
    }
    pub(crate) unsafe fn begin(&self, device: &DeviceContext, cmd: vk::CommandBuffer) {
        device
            .functions()
            .cmd_reset_query_pool(cmd, self.pool, 0, 2);
        device.functions().cmd_write_timestamp2(
            cmd,
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            self.pool,
            0,
        );
        update(|p| p.dispatches += 1);
    }
    pub(crate) unsafe fn end(&self, device: &DeviceContext, cmd: vk::CommandBuffer) {
        device.functions().cmd_write_timestamp2(
            cmd,
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            self.pool,
            1,
        );
        self.pending.set(true);
    }
}
