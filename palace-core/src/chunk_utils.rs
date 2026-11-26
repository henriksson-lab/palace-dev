use std::{cmp::Reverse, collections::BTreeMap};

use ash::vk;
use itertools::Itertools;

use crate::{
    array::{ChunkIndex, TensorMetaData},
    data::{ChunkCoordinate, GlobalCoordinate, LocalCoordinate},
    dim::{Dimension, DynDimension},
    dtypes::{DType, ElementType},
    gpu::{Access, Stage},
    operator::OpaqueOperator,
    operators::tensor::TensorOperator,
    storage::gpu::{BufferAddress, PageTableHandle, StateCacheHandle, StateCacheResult},
    task::OpaqueTaskContext,
    vec::Vector,
    vulkan::{
        pipeline::{
            AsBufferDescriptor, AsDescriptors, ComputePipeline, ComputePipelineBuilder,
            DescriptorConfig, DynPushConstants,
        },
        shader::Shader,
        state::VulkanState,
        CommandBuffer, DeviceContext, DstBarrierInfo,
    },
};

pub type FeedbackTableElement = u64;

const CHUNK_INDEX_BITS: u64 = 48;

/// Tensor index of a feedback entry that requests no chunk but tells the CPU that the
/// dispatch stopped early (e.g. a per-dispatch sample bound) and must be dispatched again.
/// Matches `FEEDBACK_CONTINUE_LEVEL` in the shaders.
pub const FEEDBACK_CONTINUE_LEVEL: usize = 0xffff;

#[repr(transparent)]
#[derive(Debug, Copy, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct TensorQueryValue(u64);

impl From<u64> for TensorQueryValue {
    fn from(value: u64) -> Self {
        Self(value)
    }
}

#[cfg(test)]
mod feedback_priority_tests {
    use super::*;

    fn query(tensor: u64, chunk: u64) -> TensorQueryValue {
        TensorQueryValue((tensor << CHUNK_INDEX_BITS) | chunk)
    }

    #[test]
    fn feedback_batches_are_bounded_by_bytes_but_always_progress() {
        let sizes = [4usize, 4, 4, 4, 4];
        assert_eq!(batch_len_within_bytes(sizes.iter().copied(), 5, 12), 3);
        assert_eq!(batch_len_within_bytes(sizes.iter().copied(), 2, 12), 2);
        assert_eq!(batch_len_within_bytes(sizes.iter().copied(), 5, 100), 5);
        // An exhausted budget still admits one chunk so a round can never stall.
        assert_eq!(batch_len_within_bytes(sizes.iter().copied(), 5, 0), 1);
        assert_eq!(batch_len_within_bytes([64usize, 1].into_iter(), 5, 8), 1);
    }

    #[test]
    fn interactive_feedback_prioritizes_coarse_lods_across_channels() {
        let mut requests = vec![
            query(0, 9),
            query(1, 3),
            query(2, 2),
            query(3, 7),
            query(4, 1),
            query(5, 4),
            query(6, 8),
            query(7, 6),
        ];
        sort_requested_chunks(&mut requests, true, Some(4));
        assert_eq!(
            requests
                .iter()
                .map(|request| request.level() % 4)
                .collect::<Vec<_>>(),
            vec![3, 3, 2, 2, 1, 1, 0, 0]
        );
        assert_eq!(requests[0].chunk_index(), ChunkIndex(6));
        assert_eq!(requests[1].chunk_index(), ChunkIndex(7));
    }
}

impl TensorQueryValue {
    pub fn chunk_index(&self) -> ChunkIndex {
        ChunkIndex(self.0 & ((1 << CHUNK_INDEX_BITS) - 1))
    }

    pub fn level(&self) -> usize {
        (self.0 >> CHUNK_INDEX_BITS) as usize
    }
}

pub struct ChunkFeedbackTable<'a> {
    inner: StateCacheHandle<'a>,
    pub newly_initialized: bool,
    /// Wall time the last download waited, i.e. roughly how long the device took to finish
    /// the work queued before it (usually the preceding dispatch).
    last_download_wait: std::cell::Cell<std::time::Duration>,
}

impl<'a> ChunkFeedbackTable<'a> {
    // Note: a barrier is needed after initialization to make values visible
    pub fn new(device: &DeviceContext, inner: StateCacheResult<'a>) -> Self {
        let mut newly_initialized = false;
        let inner = inner.init(|v| {
            device.with_cmd_buffer(|cmd| unsafe {
                device.functions().cmd_fill_buffer(
                    cmd.raw(),
                    v.buffer,
                    0,
                    vk::WHOLE_SIZE,
                    0xffff_ffff,
                );
            });
            newly_initialized = true;
        });
        Self {
            inner,
            newly_initialized,
            last_download_wait: Default::default(),
        }
    }
    // Note: a barrier is needed after clearing to make values visible
    pub fn clear(&self, cmd: &mut CommandBuffer) {
        unsafe {
            cmd.functions().cmd_fill_buffer(
                cmd.raw(),
                self.inner.buffer,
                0,
                vk::WHOLE_SIZE,
                0xffff_ffff,
            )
        };
    }

    fn num_elements(&self) -> usize {
        crate::util::num_elms_in_array::<FeedbackTableElement>(self.inner.size as usize)
    }

    pub fn buffer(&self) -> vk::Buffer {
        self.inner.buffer
    }

    pub fn inner(&self) -> &StateCacheHandle<'a> {
        &self.inner
    }

    // Note: any changes to the buffer have to be made visible to the cpu side via a barrier first
    pub async fn download_inserted<'cref, 'inv, T: From<FeedbackTableElement>>(
        &self,
        ctx: OpaqueTaskContext<'cref, 'inv>,
        device: &'cref DeviceContext,
    ) -> Vec<T> {
        let num_elements = self.num_elements();
        let layout = std::alloc::Layout::array::<FeedbackTableElement>(num_elements).unwrap();
        let mut request_table_cpu = vec![0u64; num_elements];
        let request_table_cpu_bytes: &mut [u8] =
            bytemuck::cast_slice_mut(request_table_cpu.as_mut_slice());
        let profile_started = crate::raycast_profile::start();
        let wait_started = std::time::Instant::now();
        unsafe {
            crate::vulkan::memory::copy_to_cpu(
                ctx,
                device,
                self.inner.buffer,
                layout,
                request_table_cpu_bytes.as_mut_ptr().cast(),
            )
            .await
        };

        crate::raycast_profile::feedback(profile_started);
        self.last_download_wait.set(wait_started.elapsed());

        let to_request_linear = request_table_cpu
            .into_iter()
            .filter(|v| *v != FeedbackTableElement::max_value())
            .map(|v| v.into())
            .collect::<Vec<T>>();

        to_request_linear
    }
}

#[derive(Default, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
#[repr(u8)]
pub enum RequestTableResult {
    #[default]
    Done = 0,
    Continue = 1,
    Timeout = 2,
}

impl RequestTableResult {
    pub fn combine(&mut self, other: RequestTableResult) {
        *self = (*self).max(other);
    }
}

/// Loading policy is separate from coarse-first request ordering. Fine refinement yields at the
/// refinement deadline. The preview is the minimum publishable volume and therefore gets the
/// longer [`crate::runtime::Deadline::preview`] budget; it still yields then, so a preview whose
/// live set does not fit the cache returns a (speculatively completed) frame instead of
/// stalling the executor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChunkRequestBudget {
    Interactive,
    Refinement,
    CompletePreview,
}

impl ChunkRequestBudget {
    fn interactive(self) -> bool {
        self != Self::Refinement
    }
}

pub struct RequestTable<'a>(ChunkFeedbackTable<'a>);

impl<'a> RequestTable<'a> {
    pub fn new(device: &DeviceContext, inner: StateCacheResult<'a>) -> Self {
        Self(ChunkFeedbackTable::new(device, inner))
    }

    /// Download the table results, try to insert the requested chunks into page table, respect
    /// timeout
    pub async fn download_and_insert<'cref, 'inv, D: Dimension, E: ElementType>(
        &mut self,
        ctx: OpaqueTaskContext<'cref, 'inv>,
        device: &'cref DeviceContext,
        tensor_and_pt: Vec<(&'inv TensorOperator<D, E>, &PageTableHandle<'_>)>,
        batch_size: &mut usize,
        interactive: bool,
        force_reset: bool,
        interactive_level_period: Option<usize>,
    ) -> RequestTableResult {
        self.download_and_insert_with_budget(
            ctx,
            device,
            tensor_and_pt,
            batch_size,
            if interactive {
                ChunkRequestBudget::Interactive
            } else {
                ChunkRequestBudget::Refinement
            },
            force_reset,
            interactive_level_period,
        )
        .await
    }

    pub async fn download_and_insert_with_budget<'cref, 'inv, D: Dimension, E: ElementType>(
        &mut self,
        ctx: OpaqueTaskContext<'cref, 'inv>,
        device: &'cref DeviceContext,
        tensor_and_pt: Vec<(&'inv TensorOperator<D, E>, &PageTableHandle<'_>)>,
        batch_size: &mut usize,
        budget: ChunkRequestBudget,
        force_reset: bool,
        interactive_level_period: Option<usize>,
    ) -> RequestTableResult {
        let targets = tensor_and_pt
            .into_iter()
            .map(|(tensor, pt)| PageTableTarget::tensor(tensor, pt))
            .collect();
        self.download_and_insert_targets(
            ctx,
            device,
            targets,
            batch_size,
            budget,
            force_reset,
            interactive_level_period,
        )
        .await
        .0
    }

    /// As [`Self::download_and_insert_with_budget`] for page tables of differently typed
    /// tensors. The second result is true when this round was cut short by the device's
    /// feedback byte budget (the requested chunks did not fit what may be pinned at once); the
    /// remaining chunks are requested again by the next dispatch.
    pub async fn download_and_insert_targets<'cref, 'inv>(
        &mut self,
        ctx: OpaqueTaskContext<'cref, 'inv>,
        device: &'cref DeviceContext,
        targets: Vec<PageTableTarget<'inv, '_>>,
        batch_size: &mut usize,
        budget: ChunkRequestBudget,
        force_reset: bool,
        interactive_level_period: Option<usize>,
    ) -> (RequestTableResult, bool) {
        let mut limited = false;
        if !self.0.newly_initialized && !force_reset {
            let mut to_request_linear: Vec<TensorQueryValue> =
                self.0.download_inserted(ctx, device).await;
            let requested_continue = to_request_linear
                .iter()
                .any(|query| query.level() == FEEDBACK_CONTINUE_LEVEL);
            to_request_linear.retain(|query| query.level() != FEEDBACK_CONTINUE_LEVEL);

            if to_request_linear.is_empty() {
                if requested_continue {
                    device.with_cmd_buffer(|cmd| self.0.clear(cmd));
                    // Nothing to load, but the march is unfinished: dispatch again unless this
                    // budget's deadline has passed.
                    let result = if budget_lateness(&ctx, budget).is_some() {
                        RequestTableResult::Timeout
                    } else {
                        RequestTableResult::Continue
                    };
                    return (result, false);
                }
                return (RequestTableResult::Done, false);
            }

            let res = request_targets_to_page_table_with_timeout(
                &ctx,
                device,
                &mut to_request_linear,
                targets,
                batch_size,
                budget,
                interactive_level_period,
            )
            .await;

            // Clear request table for the next iteration
            device.with_cmd_buffer(|cmd| self.0.clear(cmd));

            match res {
                Err(crate::chunk_utils::Timeout) => return (RequestTableResult::Timeout, false),
                Ok(RoundOutcome::BudgetLimited) => limited = true,
                Ok(RoundOutcome::Complete) => {}
            }
        } else {
            self.0.newly_initialized = false;
        }
        (RequestTableResult::Continue, limited)
    }

    pub fn buffer_address(&self) -> BufferAddress {
        self.0.inner.buffer_address()
    }

    /// How long the most recent feedback download waited for the device (zero if none).
    pub fn last_download_wait(&self) -> std::time::Duration {
        self.0.last_download_wait.get()
    }
}

impl<'a> AsBufferDescriptor for RequestTable<'a> {
    fn gen_buffer_info(&self) -> vk::DescriptorBufferInfo {
        AsBufferDescriptor::gen_buffer_info(self.0.inner())
    }
}

pub struct UseTable<'a>(ChunkFeedbackTable<'a>);

impl<'a> UseTable<'a> {
    pub fn new(device: &DeviceContext, inner: StateCacheResult<'a>) -> Self {
        Self(ChunkFeedbackTable::new(device, inner))
    }

    pub fn buffer_address(&self) -> BufferAddress {
        self.0.inner.buffer_address()
    }

    /// Download the table results, note the buffers uses in the page table lru.
    pub async fn download_and_note_use<'cref, 'inv>(
        &mut self,
        ctx: OpaqueTaskContext<'cref, 'inv>,
        device: &'cref DeviceContext,
    ) {
        if !self.0.newly_initialized {
            let used_linear = self.0.download_inserted(ctx, device).await;
            let used_linear = used_linear
                .into_iter()
                .map(BufferAddress)
                .collect::<Vec<_>>();

            if !used_linear.is_empty() {
                device.storage.note_use(used_linear);

                device.with_cmd_buffer(|cmd| self.0.clear(cmd));
            }
        } else {
            self.0.newly_initialized = false;
        }
    }
}

pub struct Timeout;

fn budget_lateness(ctx: &OpaqueTaskContext<'_, '_>, budget: ChunkRequestBudget) -> Option<f32> {
    match budget {
        ChunkRequestBudget::Interactive => ctx.past_deadline(true),
        ChunkRequestBudget::Refinement => ctx.past_deadline(false),
        ChunkRequestBudget::CompletePreview => ctx.past_preview_deadline(),
    }
}

fn sort_requested_chunks(
    requests: &mut [TensorQueryValue],
    interactive: bool,
    interactive_level_period: Option<usize>,
) {
    if interactive && interactive_level_period.is_some_and(|period| period > 0) {
        let period = interactive_level_period.unwrap();
        requests
            .sort_unstable_by_key(|query| (Reverse(query.level() % period), query.chunk_index().0));
    } else {
        requests.sort_unstable();
    }
}

/// One page table that feedback requests may be inserted into, with the type-erased operator
/// that produces its chunks.
pub struct PageTableTarget<'inv, 'p> {
    pub op: &'inv dyn OpaqueOperator,
    pub num_chunks: usize,
    /// Size of one chunk in device memory; used to bound the bytes pinned per feedback round.
    pub chunk_bytes: usize,
    pub page_table: &'p PageTableHandle<'p>,
}

impl<'inv, 'p> PageTableTarget<'inv, 'p> {
    pub fn tensor<D: Dimension, E: ElementType>(
        tensor: &'inv TensorOperator<D, E>,
        page_table: &'p PageTableHandle<'p>,
    ) -> Self {
        let dtype: DType = tensor.dtype().into();
        Self {
            op: &tensor.chunks,
            num_chunks: tensor.metadata.dimension_in_chunks().hmul(),
            chunk_bytes: dtype
                .array_layout(tensor.metadata.num_chunk_elements())
                .size(),
            page_table,
        }
    }
}

/// How a feedback round ended when it did not time out.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RoundOutcome {
    /// Every requested chunk was inserted.
    Complete,
    /// The round stopped early because the device's feedback byte budget was exhausted.
    BudgetLimited,
}

pub async fn request_to_page_table_with_timeout<'cref, 'inv, D: Dimension, E: ElementType>(
    ctx: &OpaqueTaskContext<'cref, 'inv>,
    device: &DeviceContext,
    to_request_linear: &mut [TensorQueryValue],
    tensor_and_pt: Vec<(&'inv TensorOperator<D, E>, &PageTableHandle<'_>)>,
    batch_size: &mut usize,
    budget: ChunkRequestBudget,
    interactive_level_period: Option<usize>,
) -> Result<(), Timeout> {
    request_targets_to_page_table_with_timeout(
        ctx,
        device,
        to_request_linear,
        tensor_and_pt
            .into_iter()
            .map(|(tensor, pt)| PageTableTarget::tensor(tensor, pt))
            .collect(),
        batch_size,
        budget,
        interactive_level_period,
    )
    .await
    .map(|_| ())
}

/// Number of leading requests (at least one, so every round makes progress) whose chunk sizes
/// fit `available` bytes.
fn batch_len_within_bytes(
    chunk_bytes: impl Iterator<Item = usize>,
    max_len: usize,
    available: usize,
) -> usize {
    let mut bytes = 0usize;
    let mut len = 0usize;
    for chunk_bytes in chunk_bytes.take(max_len) {
        if len > 0 && bytes + chunk_bytes > available {
            break;
        }
        bytes += chunk_bytes;
        len += 1;
    }
    len
}

pub async fn request_targets_to_page_table_with_timeout<'cref, 'inv>(
    ctx: &OpaqueTaskContext<'cref, 'inv>,
    device: &DeviceContext,
    to_request_linear: &mut [TensorQueryValue],
    targets: Vec<PageTableTarget<'inv, '_>>,
    batch_size: &mut usize,
    budget: ChunkRequestBudget,
    interactive_level_period: Option<usize>,
) -> Result<RoundOutcome, Timeout> {
    // Full refinement keeps level/chunk locality. Interactive work instead admits the coarsest
    // requested level first: one coarse brick usually covers much more of the screen than one
    // level-zero brick, producing a useful bounded preview without increasing the I/O batch.
    sort_requested_chunks(
        to_request_linear,
        budget.interactive(),
        interactive_level_period,
    );

    let max_batch_size = to_request_linear.len().max(*batch_size);

    // Chunks of a requested group stay pinned until they are inserted into their page table.
    // Bound both what this round requests in total and what all rounds on this device pin at
    // once; requests beyond the bound are simply re-emitted by the next dispatch. Each batch is
    // inserted immediately so its chunks become evictable through the page-table LRU.
    let round_budget = device.storage.feedback_round_budget().max(1);
    let mut round_bytes = 0usize;

    let mut to_request_linear = &to_request_linear[..];

    let mut res = Ok(RoundOutcome::Complete);

    while !to_request_linear.is_empty() {
        if round_bytes >= round_budget {
            res = Ok(RoundOutcome::BudgetLimited);
            break;
        }
        let available = round_budget
            .saturating_sub(device.storage.feedback_inflight_bytes())
            .min(round_budget - round_bytes);
        let len = batch_len_within_bytes(
            to_request_linear
                .iter()
                .map(|request| targets[request.level()].chunk_bytes),
            (*batch_size).min(to_request_linear.len()),
            available,
        );
        let batch;
        (batch, to_request_linear) = to_request_linear.split_at(len);

        let batch_bytes = batch
            .iter()
            .map(|v| targets[v.level()].chunk_bytes)
            .sum::<usize>();
        let reservation = device.storage.reserve_feedback_bytes(batch_bytes);

        let to_request = batch.iter().map(|v| {
            let target = &targets[v.level()];
            let num_bricks = target.num_chunks;
            assert!(
                (num_bricks as u64) < crate::storage::gpu::page_table::MAX_NUM_CHUNKS,
                "Cannot create page table for tensor with {} chunks. Maximum number of chunks is {}.", num_bricks, crate::storage::gpu::page_table::MAX_NUM_CHUNKS,
            );

            assert!(v.chunk_index().0 < num_bricks as _);
            crate::operator::request_gpu_opaque(
                target.op,
                device.id,
                v.chunk_index(),
                DstBarrierInfo::from_semantics(Stage::COMPUTE_SHADER, Access::SHADER_READ),
            )
        });
        let profile_started = crate::raycast_profile::start();
        let requested_bricks = ctx.submit(ctx.group(to_request)).await;
        crate::raycast_profile::source(profile_started, batch.len());

        let mut pos_and_chunk = BTreeMap::<usize, Vec<_>>::new();
        for (chunk, tqv) in requested_bricks.into_iter().zip(batch.iter()) {
            pos_and_chunk
                .entry(tqv.level())
                .or_default()
                .push((tqv.chunk_index(), chunk));
        }
        // We do NOT insert concurrently: for a large map `join_all` uses FuturesUnordered, which
        // requires waker notifications that the task system does not provide.
        for (level, pac) in pos_and_chunk.into_iter() {
            targets[level].page_table.insert(*ctx, pac).await;
        }
        drop(reservation);
        round_bytes += batch_bytes;

        if let Some(lateness) = budget_lateness(ctx, budget) {
            if lateness > 2.0 {
                *batch_size = (*batch_size / 2).max(1);
            }
            res = Err(Timeout);
            break;
        }

        *batch_size = (*batch_size * 4).min(max_batch_size);
    }

    res
}

pub struct ChunkCopyPipeline<D: DynDimension> {
    pipeline: ComputePipeline,
    push_constants: DynPushConstants,
    source_size: Vector<D, LocalCoordinate>,
}

impl<D: DynDimension> VulkanState for ChunkCopyPipeline<D> {
    unsafe fn deinitialize(&mut self, context: &DeviceContext) {
        self.pipeline.deinitialize(context)
    }
}
impl<D: DynDimension> ChunkCopyPipeline<D> {
    pub fn new(
        device: &DeviceContext,
        dtype: DType,
        source_size: Vector<D, LocalCoordinate>,
    ) -> Result<Self, crate::Error> {
        const SHADER: &'static str = r#"
#include <util.glsl>
#include <vec.glsl>
#include <size_util.glsl>

layout(std430, binding = 0) readonly buffer InputBuffer{
    T values[BRICK_MEM_SIZE_IN];
} sourceData;

layout(std430, binding = 1) buffer OutputBuffer{
    T values[];
} outputData;

declare_push_consts(constants);

void main() {
    uint gID = global_position_linear;

    if(gID < constants.global_size) {
        uint[N] region_pos = from_linear(gID, constants.region_size);

        uint[N] in_pos = add(constants.begin_in, region_pos);
        uint[N] out_pos = add(constants.begin_out, region_pos);

        uint in_index = to_linear(in_pos, constants.mem_size_in);
        uint out_index = to_linear(out_pos, constants.mem_size_out);

        outputData.values[out_index] = sourceData.values[in_index];
    }
}
"#;
        let nd = source_size.len();
        let push_constants = DynPushConstants::new()
            .vec::<u32>(nd, "mem_size_in")
            .vec::<u32>(nd, "mem_size_out")
            .vec::<u32>(nd, "begin_in")
            .vec::<u32>(nd, "begin_out")
            .vec::<u32>(nd, "region_size")
            .scalar::<u32>("global_size");

        let pipeline = ComputePipelineBuilder::new(
            Shader::new(SHADER)
                .define("BRICK_MEM_SIZE_IN", source_size.hmul())
                .define("N", nd)
                .define("T", dtype.glsl_type())
                .push_const_block_dyn(&push_constants)
                .ext(dtype.glsl_ext())
                .ext(Some(crate::vulkan::shader::ext::SCALAR_BLOCK_LAYOUT)),
        )
        .use_push_descriptor(true)
        .build(device)?;

        Ok(Self {
            pipeline,
            push_constants,
            source_size,
        })
    }

    // Safety: gpu out and in buffers must be large enough to perform the copies as defined by
    // offsets and overlap_size
    pub unsafe fn run(
        &self,
        device: &DeviceContext,
        gpu_chunk_in: &dyn AsDescriptors,
        gpu_chunk_out: &dyn AsDescriptors,
        src_offset: &Vector<D, LocalCoordinate>,
        dst_offset: &Vector<D, LocalCoordinate>,
        dst_size: &Vector<D, LocalCoordinate>,
        overlap_size: &Vector<D, LocalCoordinate>,
    ) {
        let descriptor_config = DescriptorConfig::new([gpu_chunk_in, gpu_chunk_out]);
        device.with_cmd_buffer(|cmd| unsafe {
            let mut pipeline = self.pipeline.bind(cmd);

            let global_size = overlap_size.hmul();

            pipeline.push_constant_dyn(&self.push_constants, |consts| {
                consts.vec(&self.source_size.raw())?;
                consts.vec(&dst_size.raw())?;
                consts.vec(&src_offset.raw())?;
                consts.vec(&dst_offset.raw())?;
                consts.vec(&overlap_size.raw())?;
                consts.scalar(global_size as u32)?;
                Ok(())
            });

            pipeline.push_descriptor_set(0, descriptor_config);
            pipeline.dispatch(device, global_size);
        });
    }
}

pub struct ChunkNeighborhood<'a, D: DynDimension> {
    pub begin_chunk: Vector<D, ChunkCoordinate>,
    pub end_chunk: Vector<D, ChunkCoordinate>, //inclusive!
    md: &'a TensorMetaData<D>,
}

impl<'a, D: DynDimension> ChunkNeighborhood<'a, D> {
    pub fn around(
        md: &'a TensorMetaData<D>,
        pos: ChunkIndex,
        expand_minus: Vector<D, GlobalCoordinate>,
        expand_plus: Vector<D, GlobalCoordinate>,
    ) -> Self {
        let out_info = md.chunk_info(pos);
        let out_begin = out_info.begin();
        let out_last = out_info.end().map(|v| v - 1u32);

        let in_begin = out_begin
            .clone()
            .zip(&expand_minus, |l, r| l.raw.saturating_sub(r.raw).into());
        let in_end = out_last
            .clone()
            .zip(&expand_plus, |l, r| l.raw + r.raw)
            .zip(&md.dimensions, |l, r| {
                GlobalCoordinate::from(l.min(r.raw - 1))
            });

        let begin_chunk = md.chunk_pos(&in_begin);
        let end_chunk = md.chunk_pos(&in_end);

        Self {
            begin_chunk,
            end_chunk,
            md,
        }
    }

    pub fn dim_in_chunks(&self) -> Vector<D, ChunkCoordinate> {
        self.end_chunk.clone() - self.begin_chunk.clone()
            + Vector::fill_with_len(ChunkCoordinate::from(1), self.begin_chunk.len())
    }

    pub fn chunk_indices_linear<'b>(&'b self) -> impl Iterator<Item = ChunkIndex> + 'b {
        self.chunk_positions_linear()
            .map(|p| self.md.chunk_index(&p))
    }

    pub fn chunk_positions_linear<'b>(&self) -> impl Iterator<Item = Vector<D, ChunkCoordinate>> {
        let nd = self.md.dim().n();

        (0..nd)
            .into_iter()
            .map(|i| self.begin_chunk[i].raw..=self.end_chunk[i].raw)
            .multi_cartesian_product()
            .map(|coordinates| Vector::<D, ChunkCoordinate>::try_from(coordinates).unwrap())
    }
}
