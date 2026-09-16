//! Backend-owned synchronization vocabulary.
//!
//! Operators describe *why* a resource is used, not which graphics API will execute it. Vulkan
//! conversions deliberately live in `vulkan`; a future wgpu recorder can consume these same
//! values without importing `ash::vk` or emulating explicit barriers.

use std::ops::{BitOr, BitOrAssign};

/// Monotonically increasing submission identity owned by a GPU backend.
///
/// Palace's residency and temporary-resource reclamation need only this ordering relation: an
/// allocation tagged with an epoch may be reused once the backend has completed that epoch.
/// It is deliberately not named after Vulkan command buffers, so wgpu can map it to its own
/// submission indices without leaking an API-specific lifetime model into storage.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct SubmissionEpoch(u64);

impl SubmissionEpoch {
    /// The epoch before the first submitted command buffer.
    pub const INITIAL: Self = Self(0);

    pub const fn new(value: u64) -> Self {
        Self(value)
    }

    pub const fn value(self) -> u64 {
        self.0
    }
}

/// Backend-neutral progress needed by Palace storage and task scheduling.
///
/// Resource allocation, command recording, and queue submission remain backend-specific. The
/// shared contract only covers submission order and completion, which is what epoch-aware LRU
/// reuse requires on both Vulkan fences and a future wgpu `SubmissionIndex` implementation.
pub trait SubmissionTracker {
    fn current_submission_epoch(&self) -> SubmissionEpoch;
    fn oldest_completed_submission_epoch(&self) -> SubmissionEpoch;
    fn submission_completed(&self, epoch: SubmissionEpoch) -> bool;
}

/// Small backend-owned submission ledger suitable for a wgpu queue. `submit` is called directly
/// after `Queue::submit`; an `on_submitted_work_done` callback calls `mark_completed`. Storage
/// needs only monotonic ordering, so stale callbacks cannot move completion backwards.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct WgpuSubmissionTracker {
    current: SubmissionEpoch,
    completed: SubmissionEpoch,
}

impl WgpuSubmissionTracker {
    /// Allocate the next submission epoch. Exhaustion is explicit rather than reusing the last
    /// epoch, which would invalidate storage's completion ordering.
    pub fn submit(&mut self) -> Option<SubmissionEpoch> {
        let next = self.current.value().checked_add(1)?;
        self.current = SubmissionEpoch::new(next);
        Some(self.current)
    }

    /// Record completion of a submitted epoch. Returns `false` for epochs that have not yet
    /// been submitted; stale callbacks are accepted but deliberately leave completion unchanged.
    pub fn mark_completed(&mut self, epoch: SubmissionEpoch) -> bool {
        if epoch > self.current {
            return false;
        }
        self.completed = self.completed.max(epoch);
        true
    }
}

impl SubmissionTracker for WgpuSubmissionTracker {
    fn current_submission_epoch(&self) -> SubmissionEpoch {
        self.current
    }
    fn oldest_completed_submission_epoch(&self) -> SubmissionEpoch {
        self.completed
    }
    fn submission_completed(&self, epoch: SubmissionEpoch) -> bool {
        epoch <= self.completed
    }
}

/// A fixed portable storage-page pool. Leases are contiguous because the first WGPU shader
/// addresses a channel as a page range, and released pages remain unavailable until the backend
/// reports the submission that last used them as complete.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct WgpuPagePool {
    // `None` epoch means actively leased; `Some(epoch)` means released but retained until that
    // last-use epoch completes.
    pages: Vec<Option<(u64, Option<SubmissionEpoch>)>>,
}

impl WgpuPagePool {
    pub fn new(page_count: usize) -> Option<Self> {
        (page_count > 0).then(|| Self {
            pages: vec![None; page_count],
        })
    }

    /// Lease `page_count` contiguous pages for `owner`, reclaiming only entries whose last-use
    /// epoch is known complete. Returns `(first_page, count)` in the static binding pool.
    pub fn acquire(
        &mut self,
        owner: u64,
        page_count: usize,
        tracker: &impl SubmissionTracker,
    ) -> Option<(u32, u32)> {
        if owner == 0 || page_count == 0 || page_count > self.pages.len() {
            return None;
        }
        for page in &mut self.pages {
            if page.is_some_and(|(_, epoch)| {
                epoch.is_some_and(|epoch| tracker.submission_completed(epoch))
            }) {
                *page = None;
            }
        }
        if self
            .pages
            .iter()
            .any(|page| page.is_some_and(|(page_owner, _)| page_owner == owner))
        {
            return None;
        }
        let first = self
            .pages
            .windows(page_count)
            .position(|run| run.iter().all(Option::is_none))?;
        let count = u32::try_from(page_count).ok()?;
        for page in &mut self.pages[first..first + page_count] {
            *page = Some((owner, None));
        }
        Some((u32::try_from(first).ok()?, count))
    }

    /// Mark every lease owned by `owner` as last used at `epoch`. It cannot be reused until that
    /// epoch is complete; unknown owners are rejected instead of silently changing residency.
    pub fn release(&mut self, owner: u64, epoch: SubmissionEpoch) -> bool {
        let mut found = false;
        for page in &mut self.pages {
            if page.is_some_and(|(page_owner, last_use)| page_owner == owner && last_use.is_none())
            {
                *page = Some((owner, Some(epoch)));
                found = true;
            }
        }
        found
    }
}

/// One admitted WGPU storage-page range. The owner is a Palace-side chunk or work-item identity,
/// not a graphics API resource handle; the recorder maps the fixed range to static bindings.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct WgpuPageLease {
    owner: u64,
    first_page: u32,
    page_count: u32,
}

impl WgpuPageLease {
    pub const fn owner(self) -> u64 {
        self.owner
    }

    pub const fn first_page(self) -> u32 {
        self.first_page
    }

    pub const fn page_count(self) -> u32 {
        self.page_count
    }
}

/// Backend-owned residency admission for portable WGPU work.
///
/// This intentionally has no `wgpu` dependency: an operator scheduler can first obtain a bounded
/// lease for its input/output work items, while the recorder owns buffer creation and queue
/// submission. Releasing an admitted item records its final submission epoch, so later admission
/// cannot reuse its static pages prematurely.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct WgpuPageResidency {
    pool: WgpuPagePool,
    active: Vec<WgpuPageLease>,
}

/// The first bounded operator kernels that can be recorded without Vulkan-only features.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PortableOperatorKind {
    RechunkTwoRows,
    RechunkNd,
    ResampleNearest2x,
    ResampleNearest1d,
    ResampleNearestNd,
}

/// Backend-neutral work selected by Palace's tensor scheduler before a recorder is chosen.
///
/// Owners name the source and destination work items in the bounded page pool. They must differ:
/// allowing an in-place alias here would silently invalidate the producer lifetime that the
/// existing task graph tracks separately.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PortableOperatorRequest {
    kind: PortableOperatorKind,
    source_owner: u64,
    destination_owner: u64,
    input_words: usize,
    output_words: usize,
    resample_uniform_words: Option<[u32; 16]>,
    rechunk_uniform_words: Option<[u32; 13]>,
}

/// Object-safe portable recorder injected by a runtime without making Palace core depend on a
/// graphics API. Its input/output are deliberately bounded host words for the first two kernels;
/// general tensor storage will replace this transport as the scheduler migration expands.
pub trait PortableOperatorRecorder {
    fn record_portable_operator(
        &self,
        request: PortableOperatorRequest,
        input: &[u32],
    ) -> Result<Vec<u32>, String>;

    fn record_portable_page(
        &self,
        request: PortableOperatorRequest,
        input: PortableTensorPage,
    ) -> Result<PortableTensorPage, String> {
        if input.owner() != request.source_owner() {
            return Err("portable operator input page owner does not match the request".into());
        }
        let output = self.record_portable_operator(request, input.words())?;
        PortableTensorPage::new(request.destination_owner(), output)
            .ok_or_else(|| "portable recorder returned an oversized output page".into())
    }
}

/// Bounded host-visible staging representation for one portable tensor page.
///
/// This is deliberately a value rather than a Vulkan/WGPU handle: task scheduling can move it
/// between CPU decode, portable recording, and readback without exposing device addresses. The
/// owner must match a `PortableOperatorRequest` endpoint before a recorder accepts it.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PortableTensorPage {
    owner: u64,
    words: Vec<u32>,
}

/// Scalar types that can cross the CPU-chunk/portable-page boundary losslessly.
pub trait PortablePageScalar: Copy {
    fn into_portable_word(self) -> u32;
    fn try_from_portable_word(word: u32) -> Option<Self>;
}

impl PortablePageScalar for u16 {
    fn into_portable_word(self) -> u32 {
        u32::from(self)
    }
    fn try_from_portable_word(word: u32) -> Option<Self> {
        u16::try_from(word).ok()
    }
}

impl PortablePageScalar for u32 {
    fn into_portable_word(self) -> u32 {
        self
    }
    fn try_from_portable_word(word: u32) -> Option<Self> {
        Some(word)
    }
}

/// Bounded row-major nearest-neighbour resample layout for scalar portable pages.
///
/// Coordinates are interpreted in Palace's existing fastest-last row-major order. Each output
/// coordinate maps to `floor(output * input_extent / output_extent)`, keeping every sampled input
/// coordinate in bounds and making the CPU and future WGSL implementations comparable.
#[derive(Clone, Debug, Eq, PartialEq, id::Identify)]
pub struct PortableResampleLayout {
    input_dimensions: Vec<u32>,
    output_dimensions: Vec<u32>,
    output_begin: Vec<u32>,
    output_logical_dimensions: Vec<u32>,
    output_memory_dimensions: Vec<u32>,
}

impl PortableResampleLayout {
    pub fn with_output_chunk(
        input_dimensions: Vec<u32>,
        output_dimensions: Vec<u32>,
        output_begin: Vec<u32>,
        output_logical_dimensions: Vec<u32>,
        output_memory_dimensions: Vec<u32>,
    ) -> Option<Self> {
        let layout = Self::new(input_dimensions, output_dimensions.clone())?;
        if output_begin.len() != layout.input_dimensions.len()
            || output_logical_dimensions.len() != layout.input_dimensions.len()
            || output_memory_dimensions.len() != layout.input_dimensions.len()
            || output_logical_dimensions
                .iter()
                .zip(&output_memory_dimensions)
                .any(|(logical, memory)| logical > memory)
            || output_begin
                .iter()
                .zip(&output_logical_dimensions)
                .zip(&output_dimensions)
                .any(|((begin, logical), output)| begin.checked_add(*logical) > Some(*output))
            || element_count(&output_memory_dimensions)? > PortableTensorPage::MAX_WORDS
        {
            return None;
        }
        Some(Self {
            output_begin,
            output_logical_dimensions,
            output_memory_dimensions,
            ..layout
        })
    }
    pub fn new(input_dimensions: Vec<u32>, output_dimensions: Vec<u32>) -> Option<Self> {
        if input_dimensions.is_empty()
            || input_dimensions.len() > 3
            || input_dimensions.len() != output_dimensions.len()
            || input_dimensions
                .iter()
                .chain(&output_dimensions)
                .any(|&v| v == 0)
            || input_dimensions
                .iter()
                .zip(&output_dimensions)
                .any(|(input, output)| output > input)
            || element_count(&input_dimensions)? > PortableTensorPage::MAX_WORDS
            || element_count(&output_dimensions)? > PortableTensorPage::MAX_WORDS
        {
            None
        } else {
            Some(Self {
                input_dimensions,
                output_begin: vec![0; output_dimensions.len()],
                output_logical_dimensions: output_dimensions.clone(),
                output_memory_dimensions: output_dimensions.clone(),
                output_dimensions,
            })
        }
    }

    pub fn input_words(&self) -> usize {
        element_count(&self.input_dimensions).expect("validated layout")
    }

    /// Fixed little-endian-unambiguous uniform words: rank, input XYZ padded with one, then
    /// output XYZ padded with one. It avoids a dynamically indexed binding or push constants.
    pub fn uniform_words(&self) -> [u32; 16] {
        let mut words = [1_u32; 16];
        words[0] = self.input_dimensions.len() as u32;
        words[7..10].fill(0);
        for (axis, &extent) in self.input_dimensions.iter().enumerate() {
            words[1 + axis] = extent;
        }
        for (axis, &extent) in self.output_dimensions.iter().enumerate() {
            words[4 + axis] = extent;
        }
        for (axis, &coordinate) in self.output_begin.iter().enumerate() {
            words[7 + axis] = coordinate;
        }
        for (axis, &extent) in self.output_logical_dimensions.iter().enumerate() {
            words[10 + axis] = extent;
        }
        for (axis, &extent) in self.output_memory_dimensions.iter().enumerate() {
            words[13 + axis] = extent;
        }
        words
    }
    pub fn output_words(&self) -> usize {
        element_count(&self.output_memory_dimensions).expect("validated layout")
    }

    pub fn input_index_for_output(&self, output_index: usize) -> Option<usize> {
        if output_index >= self.output_words() {
            return None;
        }
        let mut remaining = output_index;
        let mut input_index = 0_usize;
        let mut input_stride = 1_usize;
        for axis in (0..self.output_dimensions.len()).rev() {
            let output_extent = self.output_memory_dimensions[axis] as usize;
            let output_coordinate = remaining % output_extent;
            remaining /= output_extent;
            if output_coordinate >= self.output_logical_dimensions[axis] as usize {
                return None;
            }
            let input_coordinate = (self.output_begin[axis] as usize + output_coordinate)
                * self.input_dimensions[axis] as usize
                / self.output_dimensions[axis] as usize;
            input_index += input_coordinate * input_stride;
            input_stride *= self.input_dimensions[axis] as usize;
        }
        Some(input_index)
    }

    /// Reference execution for a scalar page. This is used by CPU-page adapters and GPU
    /// regressions to compare the complete output against the same coordinate authority.
    pub fn resample_words(&self, input: &[u32]) -> Option<Vec<u32>> {
        if input.len() != self.input_words() {
            return None;
        }
        Some(
            (0..self.output_words())
                .map(|output| {
                    self.input_index_for_output(output)
                        .map(|input_index| input[input_index])
                        .unwrap_or(0)
                })
                .collect(),
        )
    }
}

/// Bounded row-major extraction of one output chunk from a complete portable input page.
///
/// Unlike resampling, this preserves every scalar exactly and records the output chunk origin.
/// It is the shared coordinate authority for the first portable rechunk adapter: input and
/// output dimensions use the same fastest-last ordering as `PortableResampleLayout`.
#[derive(Clone, Debug, Eq, PartialEq, id::Identify)]
pub struct PortableRechunkLayout {
    input_dimensions: Vec<u32>,
    output_begin: Vec<u32>,
    output_dimensions: Vec<u32>,
    memory_dimensions: Vec<u32>,
}

impl PortableRechunkLayout {
    pub fn new(
        input_dimensions: Vec<u32>,
        output_begin: Vec<u32>,
        output_dimensions: Vec<u32>,
    ) -> Option<Self> {
        Self::with_memory_dimensions(
            input_dimensions,
            output_begin,
            output_dimensions.clone(),
            output_dimensions,
        )
    }

    /// Construct a layout for a possibly partial edge chunk. `output_dimensions` is the logical
    /// in-volume region; `memory_dimensions` is the allocated chunk stride. Padded cells are
    /// explicitly emitted as zero portable words, never sampled from beyond the source volume.
    pub fn with_memory_dimensions(
        input_dimensions: Vec<u32>,
        output_begin: Vec<u32>,
        output_dimensions: Vec<u32>,
        memory_dimensions: Vec<u32>,
    ) -> Option<Self> {
        if input_dimensions.is_empty()
            || input_dimensions.len() > 3
            || input_dimensions.len() != output_begin.len()
            || input_dimensions.len() != output_dimensions.len()
            || input_dimensions.len() != memory_dimensions.len()
            || input_dimensions
                .iter()
                .chain(&output_dimensions)
                .chain(&memory_dimensions)
                .any(|&v| v == 0)
            || output_dimensions
                .iter()
                .zip(&memory_dimensions)
                .any(|(&logical, &memory)| logical > memory)
            || input_dimensions
                .iter()
                .zip(&output_begin)
                .zip(&output_dimensions)
                .any(|((&input, &begin), &output)| {
                    begin.checked_add(output).is_none_or(|end| end > input)
                })
            || element_count(&input_dimensions)? > PortableTensorPage::MAX_WORDS
            || element_count(&memory_dimensions)? > PortableTensorPage::MAX_WORDS
        {
            None
        } else {
            Some(Self {
                input_dimensions,
                output_begin,
                output_dimensions,
                memory_dimensions,
            })
        }
    }

    pub fn input_words(&self) -> usize {
        element_count(&self.input_dimensions).expect("validated layout")
    }

    pub fn output_words(&self) -> usize {
        element_count(&self.memory_dimensions).expect("validated layout")
    }

    /// Fixed words for WGPU: rank, input XYZ, output origin XYZ, logical XYZ, memory XYZ.
    pub fn uniform_words(&self) -> [u32; 13] {
        let mut words = [1_u32; 13];
        words[0] = self.input_dimensions.len() as u32;
        for (axis, &extent) in self.input_dimensions.iter().enumerate() {
            words[1 + axis] = extent;
        }
        for (axis, &begin) in self.output_begin.iter().enumerate() {
            words[4 + axis] = begin;
        }
        for (axis, &extent) in self.output_dimensions.iter().enumerate() {
            words[7 + axis] = extent;
        }
        for (axis, &extent) in self.memory_dimensions.iter().enumerate() {
            words[10 + axis] = extent;
        }
        words
    }

    pub fn input_index_for_output(&self, output_index: usize) -> Option<usize> {
        if output_index >= self.output_words() {
            return None;
        }
        let mut remaining = output_index;
        let mut input_index = 0_usize;
        let mut input_stride = 1_usize;
        for axis in (0..self.memory_dimensions.len()).rev() {
            let output_extent = self.memory_dimensions[axis] as usize;
            let output_coordinate = remaining % output_extent;
            remaining /= output_extent;
            if output_coordinate >= self.output_dimensions[axis] as usize {
                return None;
            }
            input_index += (self.output_begin[axis] as usize + output_coordinate) * input_stride;
            input_stride *= self.input_dimensions[axis] as usize;
        }
        Some(input_index)
    }

    pub fn rechunk_words(&self, input: &[u32]) -> Option<Vec<u32>> {
        if input.len() != self.input_words() {
            return None;
        }
        Some(
            (0..self.output_words())
                .map(|output| {
                    self.input_index_for_output(output)
                        .map(|input_index| input[input_index])
                        .unwrap_or(0)
                })
                .collect(),
        )
    }
}

fn element_count(dimensions: &[u32]) -> Option<usize> {
    dimensions
        .iter()
        .try_fold(1_usize, |count, &extent| count.checked_mul(extent as usize))
}

impl PortableTensorPage {
    pub const MAX_WORDS: usize = 4 * 1024 * 1024 / std::mem::size_of::<u32>();

    pub fn new(owner: u64, words: Vec<u32>) -> Option<Self> {
        (owner != 0 && words.len() <= Self::MAX_WORDS).then_some(Self { owner, words })
    }

    pub const fn owner(&self) -> u64 {
        self.owner
    }
    pub fn words(&self) -> &[u32] {
        &self.words
    }
    pub fn into_words(self) -> Vec<u32> {
        self.words
    }

    /// Convert the viewer's common `u16` scalar tensor page to portable `u32` storage without
    /// depending on host byte layout or alignment.
    pub fn from_u16(owner: u64, values: &[u16]) -> Option<Self> {
        Self::from_scalars(owner, values)
    }

    /// Convert a portable scalar page back to `u16`, rejecting rather than truncating values
    /// that cannot be represented by the destination tensor type.
    pub fn to_u16(&self) -> Option<Vec<u16>> {
        self.to_scalars()
    }

    pub fn from_scalars<T: PortablePageScalar>(owner: u64, values: &[T]) -> Option<Self> {
        Self::new(
            owner,
            values.iter().copied().map(T::into_portable_word).collect(),
        )
    }

    pub fn to_scalars<T: PortablePageScalar>(&self) -> Option<Vec<T>> {
        self.words
            .iter()
            .copied()
            .map(T::try_from_portable_word)
            .collect()
    }

    /// CPU portable-page fallback using the same ND layout that the WGPU recorder will bind.
    /// The destination owner is explicit, preserving the scheduler's non-aliasing invariant.
    pub fn resample_with(
        &self,
        destination_owner: u64,
        layout: &PortableResampleLayout,
    ) -> Option<Self> {
        Self::new(destination_owner, layout.resample_words(self.words())?)
    }

    /// Convert a typed CPU chunk to a portable page, execute the authoritative CPU fallback,
    /// and convert it back without exposing a byte-layout cast to an operator closure.
    pub fn resample_scalars<T: PortablePageScalar>(
        source_owner: u64,
        destination_owner: u64,
        layout: &PortableResampleLayout,
        input: &[T],
    ) -> Option<Vec<T>> {
        Self::from_scalars(source_owner, input)?
            .resample_with(destination_owner, layout)?
            .to_scalars()
    }

    pub fn rechunk_with(
        &self,
        destination_owner: u64,
        layout: &PortableRechunkLayout,
    ) -> Option<Self> {
        Self::new(destination_owner, layout.rechunk_words(self.words())?)
    }

    pub fn rechunk_scalars<T: PortablePageScalar>(
        source_owner: u64,
        destination_owner: u64,
        layout: &PortableRechunkLayout,
        input: &[T],
    ) -> Option<Vec<T>> {
        Self::from_scalars(source_owner, input)?
            .rechunk_with(destination_owner, layout)?
            .to_scalars()
    }
}

impl PortableOperatorRequest {
    pub const fn new(
        kind: PortableOperatorKind,
        source_owner: u64,
        destination_owner: u64,
    ) -> Option<Self> {
        if source_owner == 0 || destination_owner == 0 || source_owner == destination_owner {
            None
        } else {
            Some(Self {
                kind,
                source_owner,
                destination_owner,
                input_words: 4,
                output_words: match kind {
                    PortableOperatorKind::RechunkTwoRows => 4,
                    PortableOperatorKind::ResampleNearest2x => 2,
                    PortableOperatorKind::ResampleNearest1d
                    | PortableOperatorKind::ResampleNearestNd
                    | PortableOperatorKind::RechunkNd => return None,
                },
                resample_uniform_words: None,
                rechunk_uniform_words: None,
            })
        }
    }

    /// Bounded nearest-neighbour resample of a flattened scalar page. This is the first request
    /// form whose word count matches a real decoded tensor page rather than a fixed probe.
    pub const fn resample_nearest_1d(
        source_owner: u64,
        destination_owner: u64,
        input_words: usize,
        output_words: usize,
    ) -> Option<Self> {
        if source_owner == 0
            || destination_owner == 0
            || source_owner == destination_owner
            || input_words == 0
            || output_words == 0
            || output_words > input_words
            || input_words > PortableTensorPage::MAX_WORDS
        {
            None
        } else {
            Some(Self {
                kind: PortableOperatorKind::ResampleNearest1d,
                source_owner,
                destination_owner,
                input_words,
                output_words,
                resample_uniform_words: Some([
                    1,
                    input_words as u32,
                    1,
                    1,
                    output_words as u32,
                    1,
                    1,
                    0,
                    0,
                    0,
                    output_words as u32,
                    1,
                    1,
                    output_words as u32,
                    1,
                    1,
                ]),
                rechunk_uniform_words: None,
            })
        }
    }

    /// Bounded ND nearest-neighbour resample with the shared fixed-layout WGPU uniform.
    pub fn resample_nearest_nd(
        source_owner: u64,
        destination_owner: u64,
        layout: &PortableResampleLayout,
    ) -> Option<Self> {
        if source_owner == 0 || destination_owner == 0 || source_owner == destination_owner {
            None
        } else {
            Some(Self {
                kind: PortableOperatorKind::ResampleNearestNd,
                source_owner,
                destination_owner,
                input_words: layout.input_words(),
                output_words: layout.output_words(),
                resample_uniform_words: Some(layout.uniform_words()),
                rechunk_uniform_words: None,
            })
        }
    }

    pub fn rechunk_nd(
        source_owner: u64,
        destination_owner: u64,
        layout: &PortableRechunkLayout,
    ) -> Option<Self> {
        if source_owner == 0 || destination_owner == 0 || source_owner == destination_owner {
            None
        } else {
            Some(Self {
                kind: PortableOperatorKind::RechunkNd,
                source_owner,
                destination_owner,
                input_words: layout.input_words(),
                output_words: layout.output_words(),
                resample_uniform_words: None,
                rechunk_uniform_words: Some(layout.uniform_words()),
            })
        }
    }

    pub const fn kind(self) -> PortableOperatorKind {
        self.kind
    }
    pub const fn source_owner(self) -> u64 {
        self.source_owner
    }
    pub const fn destination_owner(self) -> u64 {
        self.destination_owner
    }
    pub const fn input_words(self) -> usize {
        self.input_words
    }
    pub const fn output_words(self) -> usize {
        self.output_words
    }
    pub const fn resample_uniform_words(self) -> Option<[u32; 16]> {
        self.resample_uniform_words
    }
    pub const fn rechunk_uniform_words(self) -> Option<[u32; 13]> {
        self.rechunk_uniform_words
    }
}

impl WgpuPageResidency {
    pub fn new(page_count: usize) -> Option<Self> {
        Some(Self {
            pool: WgpuPagePool::new(page_count)?,
            active: Vec::new(),
        })
    }

    /// Admit an operator work item into a contiguous static page range.
    pub fn admit(
        &mut self,
        owner: u64,
        page_count: usize,
        tracker: &impl SubmissionTracker,
    ) -> Option<WgpuPageLease> {
        if self.active.iter().any(|lease| lease.owner == owner) {
            return None;
        }
        let (first_page, page_count) = self.pool.acquire(owner, page_count, tracker)?;
        let lease = WgpuPageLease {
            owner,
            first_page,
            page_count,
        };
        self.active.push(lease);
        Some(lease)
    }

    pub fn active_lease(&self, owner: u64) -> Option<WgpuPageLease> {
        self.active
            .iter()
            .copied()
            .find(|lease| lease.owner == owner)
    }

    /// Retire an admitted item after the submission that last references its pages.
    pub fn retire(&mut self, owner: u64, epoch: SubmissionEpoch) -> bool {
        let Some(index) = self.active.iter().position(|lease| lease.owner == owner) else {
            return false;
        };
        if !self.pool.release(owner, epoch) {
            return false;
        }
        self.active.swap_remove(index);
        true
    }
}

/// The primitive topology accepted by the first bounded portable annotation pass.
///
/// A general polygon is triangulated by the scene/renderer before it reaches this boundary. This
/// keeps the GPU record fixed-size and lets a portable backend retain static bindings.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u32)]
pub enum ProjectedPrimitiveKind {
    Point = 1,
    Segment = 2,
    Triangle = 3,
}

/// One depth-testable screen-space annotation primitive for a portable render pass.
///
/// The record preserves a stable application ID without silently truncating it: only IDs that
/// fit the first backend's `u32` ID attachment are admitted. `ray_distance` must be derived from
/// the same camera/physical transform used by the volume pass and is compared directly with its
/// first-opacity distance attachment.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ProjectedAnnotationPrimitive {
    kind: ProjectedPrimitiveKind,
    annotation_id: u32,
    color_srgb: [u8; 3],
    radius: f32,
    vertices: [[f32; 3]; 3],
}

impl ProjectedAnnotationPrimitive {
    /// Kind, stable ID, packed sRGB colour, radius, then three `(x, y, ray_distance)` vertices.
    pub const WORDS: usize = 13;

    pub fn point(
        annotation_id: u64,
        color_srgb: [u8; 3],
        radius: f32,
        center: [f32; 3],
    ) -> Option<Self> {
        Self::new(
            ProjectedPrimitiveKind::Point,
            annotation_id,
            color_srgb,
            radius,
            [center; 3],
        )
    }

    pub fn segment(
        annotation_id: u64,
        color_srgb: [u8; 3],
        radius: f32,
        start: [f32; 3],
        end: [f32; 3],
    ) -> Option<Self> {
        Self::new(
            ProjectedPrimitiveKind::Segment,
            annotation_id,
            color_srgb,
            radius,
            [start, end, end],
        )
    }

    pub fn triangle(
        annotation_id: u64,
        color_srgb: [u8; 3],
        vertices: [[f32; 3]; 3],
    ) -> Option<Self> {
        Self::new(
            ProjectedPrimitiveKind::Triangle,
            annotation_id,
            color_srgb,
            0.0,
            vertices,
        )
    }

    fn new(
        kind: ProjectedPrimitiveKind,
        annotation_id: u64,
        color_srgb: [u8; 3],
        radius: f32,
        vertices: [[f32; 3]; 3],
    ) -> Option<Self> {
        let annotation_id = u32::try_from(annotation_id).ok()?;
        (annotation_id != 0
            && radius.is_finite()
            && radius >= 0.0
            && vertices.iter().flatten().all(|value| value.is_finite())
            && vertices.iter().all(|vertex| vertex[2] >= 0.0))
        .then_some(Self {
            kind,
            annotation_id,
            color_srgb,
            radius,
            vertices,
        })
    }

    pub const fn annotation_id(self) -> u32 {
        self.annotation_id
    }

    pub const fn kind(self) -> ProjectedPrimitiveKind {
        self.kind
    }

    pub const fn color_srgb(self) -> [u8; 3] {
        self.color_srgb
    }

    pub const fn radius(self) -> f32 {
        self.radius
    }

    pub const fn vertices(self) -> [[f32; 3]; 3] {
        self.vertices
    }

    /// Fixed WGSL storage layout. Floating values are stored as IEEE-754 bit patterns, keeping
    /// per-vertex physical ray distance available for interpolation in the portable pass.
    pub const fn words(self) -> [u32; Self::WORDS] {
        [
            self.kind as u32,
            self.annotation_id,
            u32::from_be_bytes([
                0,
                self.color_srgb[0],
                self.color_srgb[1],
                self.color_srgb[2],
            ]),
            self.radius.to_bits(),
            self.vertices[0][0].to_bits(),
            self.vertices[0][1].to_bits(),
            self.vertices[0][2].to_bits(),
            self.vertices[1][0].to_bits(),
            self.vertices[1][1].to_bits(),
            self.vertices[1][2].to_bits(),
            self.vertices[2][0].to_bits(),
            self.vertices[2][1].to_bits(),
            self.vertices[2][2].to_bits(),
        ]
    }
}

/// Pipeline stages relevant to Palace's current storage and render operators.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct Stage(u32);

impl Stage {
    pub const NONE: Self = Self(0);
    pub const COMPUTE_SHADER: Self = Self(1 << 0);
    pub const TRANSFER: Self = Self(1 << 1);
    pub const FRAGMENT_SHADER: Self = Self(1 << 2);
    pub const COLOR_ATTACHMENT_OUTPUT: Self = Self(1 << 3);
    pub const ALL_COMMANDS: Self = Self(1 << 4);

    pub const fn bits(self) -> u32 {
        self.0
    }

    pub const fn contains(self, other: Self) -> bool {
        self.0 & other.0 == other.0
    }
}

impl BitOr for Stage {
    type Output = Self;

    fn bitor(self, rhs: Self) -> Self::Output {
        Self(self.0 | rhs.0)
    }
}

impl BitOrAssign for Stage {
    fn bitor_assign(&mut self, rhs: Self) {
        *self = *self | rhs;
    }
}

/// Resource accesses relevant to Palace's current explicit Vulkan synchronization model.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct Access(u32);

impl Access {
    pub const NONE: Self = Self(0);
    pub const SHADER_READ: Self = Self(1 << 0);
    pub const SHADER_WRITE: Self = Self(1 << 1);
    pub const TRANSFER_READ: Self = Self(1 << 2);
    pub const TRANSFER_WRITE: Self = Self(1 << 3);
    pub const MEMORY_READ: Self = Self(1 << 4);
    pub const MEMORY_WRITE: Self = Self(1 << 5);

    pub const fn bits(self) -> u32 {
        self.0
    }

    pub const fn contains(self, other: Self) -> bool {
        self.0 & other.0 == other.0
    }
}

impl BitOr for Access {
    type Output = Self;

    fn bitor(self, rhs: Self) -> Self::Output {
        Self(self.0 | rhs.0)
    }
}

impl BitOrAssign for Access {
    fn bitor_assign(&mut self, rhs: Self) {
        *self = *self | rhs;
    }
}

/// A portable request/use-table key for backends without 64-bit shader atomics.
///
/// The Vulkan feedback tables retain their existing 48-bit chunk index plus 16-bit level value.
/// The first WebGPU backend instead uses this explicitly bounded 24-bit chunk index and 7-bit
/// level representation. Bit 31 remains clear, reserving `u32::MAX` as the table's empty value.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct PortableFeedbackKey(u32);

impl PortableFeedbackKey {
    pub const CHUNK_INDEX_BITS: u32 = 24;
    pub const LEVEL_BITS: u32 = 7;
    pub const MAX_CHUNK_INDEX: u32 = (1 << Self::CHUNK_INDEX_BITS) - 1;
    pub const MAX_LEVEL: u32 = (1 << Self::LEVEL_BITS) - 1;

    pub const fn new(chunk_index: u32, level: u32) -> Option<Self> {
        if chunk_index > Self::MAX_CHUNK_INDEX || level > Self::MAX_LEVEL {
            None
        } else {
            Some(Self((level << Self::CHUNK_INDEX_BITS) | chunk_index))
        }
    }

    pub const fn packed(self) -> u32 {
        self.0
    }

    pub const fn chunk_index(self) -> u32 {
        self.0 & Self::MAX_CHUNK_INDEX
    }

    pub const fn level(self) -> u32 {
        self.0 >> Self::CHUNK_INDEX_BITS
    }
}

/// The outcome of an insertion into a bounded-probe portable feedback table.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PortableFeedbackInsert {
    Inserted,
    AlreadyPresent,
    Dropped,
}

/// A CPU model of the fixed-size `u32` request/use table used by the first portable backend.
///
/// Shaders can perform the same fixed linear probe sequence with `atomicCompareExchangeWeak`.
/// A full collision window is intentionally lossy: feedback is advisory and a later frame will
/// request a missing brick again. The model makes that behavior explicit and testable before the
/// recorder and WGSL implementations are connected.
#[derive(Clone, Debug)]
pub struct PortableFeedbackTable {
    entries: Vec<u32>,
    max_probes: usize,
}

impl PortableFeedbackTable {
    pub const EMPTY: u32 = u32::MAX;

    pub fn new(capacity: usize, max_probes: usize) -> Option<Self> {
        (capacity != 0 && max_probes != 0).then(|| Self {
            entries: vec![Self::EMPTY; capacity],
            max_probes,
        })
    }

    pub fn capacity(&self) -> usize {
        self.entries.len()
    }

    pub fn clear(&mut self) {
        self.entries.fill(Self::EMPTY);
    }

    pub fn insert(&mut self, key: PortableFeedbackKey) -> PortableFeedbackInsert {
        let capacity = self.entries.len();
        let first = feedback_hash(key.packed()) as usize % capacity;
        for probe in 0..self.max_probes.min(capacity) {
            let entry = &mut self.entries[(first + probe) % capacity];
            if *entry == key.packed() {
                return PortableFeedbackInsert::AlreadyPresent;
            }
            if *entry == Self::EMPTY {
                *entry = key.packed();
                return PortableFeedbackInsert::Inserted;
            }
        }
        PortableFeedbackInsert::Dropped
    }

    pub fn keys(&self) -> impl Iterator<Item = PortableFeedbackKey> + '_ {
        self.entries
            .iter()
            .copied()
            .filter(|&entry| entry != Self::EMPTY)
            .map(PortableFeedbackKey)
    }
}

const fn feedback_hash(mut value: u32) -> u32 {
    value ^= value >> 16;
    value = value.wrapping_mul(0x7feb_352d);
    value ^= value >> 15;
    value = value.wrapping_mul(0x846c_a68b);
    value ^ (value >> 16)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn backend_neutral_flags_preserve_combined_usage() {
        let stages = Stage::COMPUTE_SHADER | Stage::TRANSFER;
        let access = Access::SHADER_READ | Access::SHADER_WRITE;
        assert!(stages.contains(Stage::COMPUTE_SHADER));
        assert!(stages.contains(Stage::TRANSFER));
        assert!(!stages.contains(Stage::FRAGMENT_SHADER));
        assert!(access.contains(Access::SHADER_READ));
        assert!(access.contains(Access::SHADER_WRITE));
        assert_eq!(Stage::NONE.bits(), 0);
        assert_eq!(Access::NONE.bits(), 0);
    }

    #[test]
    fn portable_feedback_key_round_trips_without_using_the_empty_sentinel() {
        let key = PortableFeedbackKey::new(0x12_3456, 42).unwrap();
        assert_eq!(key.chunk_index(), 0x12_3456);
        assert_eq!(key.level(), 42);
        assert_ne!(key.packed(), PortableFeedbackTable::EMPTY);
        assert!(PortableFeedbackKey::new(PortableFeedbackKey::MAX_CHUNK_INDEX + 1, 0).is_none());
        assert!(PortableFeedbackKey::new(0, PortableFeedbackKey::MAX_LEVEL + 1).is_none());
    }

    #[test]
    fn portable_feedback_table_is_deduplicating_and_explicitly_lossy() {
        let first = PortableFeedbackKey::new(1, 0).unwrap();
        let second = PortableFeedbackKey::new(2, 0).unwrap();
        let mut table = PortableFeedbackTable::new(1, 1).unwrap();
        assert_eq!(table.insert(first), PortableFeedbackInsert::Inserted);
        assert_eq!(table.insert(first), PortableFeedbackInsert::AlreadyPresent);
        assert_eq!(table.insert(second), PortableFeedbackInsert::Dropped);
        assert_eq!(table.keys().collect::<Vec<_>>(), vec![first]);
        table.clear();
        assert_eq!(table.keys().count(), 0);
        assert!(PortableFeedbackTable::new(0, 1).is_none());
        assert!(PortableFeedbackTable::new(1, 0).is_none());
    }

    #[test]
    fn submission_epochs_have_a_portable_initial_value_and_total_order() {
        assert_eq!(SubmissionEpoch::INITIAL.value(), 0);
        assert!(SubmissionEpoch::new(4) > SubmissionEpoch::new(3));
    }

    #[test]
    fn wgpu_submission_tracker_keeps_completion_monotonic() {
        let mut tracker = WgpuSubmissionTracker::default();
        let first = tracker.submit().unwrap();
        let second = tracker.submit().unwrap();
        assert_eq!(first, SubmissionEpoch::new(1));
        assert!(!tracker.submission_completed(first));
        assert!(!tracker.mark_completed(SubmissionEpoch::new(3)));
        assert!(tracker.mark_completed(second));
        assert!(tracker.submission_completed(first));
        assert!(tracker.mark_completed(first));
        assert_eq!(tracker.oldest_completed_submission_epoch(), second);
        tracker.current = SubmissionEpoch::new(u64::MAX);
        assert_eq!(tracker.submit(), None);
    }

    #[test]
    fn wgpu_page_pool_requires_completion_before_contiguous_reuse() {
        let mut tracker = WgpuSubmissionTracker::default();
        let epoch = tracker.submit().unwrap();
        let mut pool = WgpuPagePool::new(4).unwrap();
        assert_eq!(pool.acquire(1, 2, &tracker), Some((0, 2)));
        assert_eq!(pool.acquire(1, 1, &tracker), None);
        assert_eq!(pool.acquire(2, 3, &tracker), None);
        assert!(pool.release(1, epoch));
        assert!(!pool.release(1, epoch));
        assert_eq!(pool.acquire(2, 3, &tracker), None);
        assert!(tracker.mark_completed(epoch));
        assert_eq!(pool.acquire(2, 3, &tracker), Some((0, 3)));
        assert!(!pool.release(0, epoch));
    }

    #[test]
    fn wgpu_page_residency_tracks_operator_work_items_until_completion() {
        let mut tracker = WgpuSubmissionTracker::default();
        let epoch = tracker.submit().unwrap();
        let mut residency = WgpuPageResidency::new(4).unwrap();
        let input = residency.admit(11, 2, &tracker).unwrap();
        assert_eq!(input.first_page(), 0);
        assert_eq!(input.page_count(), 2);
        assert_eq!(residency.active_lease(11), Some(input));
        assert!(residency.admit(11, 1, &tracker).is_none());
        assert!(residency.retire(11, epoch));
        assert!(!residency.retire(11, epoch));
        assert!(residency.admit(12, 3, &tracker).is_none());
        assert!(tracker.mark_completed(epoch));
        assert_eq!(residency.admit(12, 3, &tracker).unwrap().first_page(), 0);
    }

    #[test]
    fn portable_operator_request_has_bounded_non_aliasing_work_items() {
        let rechunk =
            PortableOperatorRequest::new(PortableOperatorKind::RechunkTwoRows, 11, 12).unwrap();
        assert_eq!(rechunk.input_words(), 4);
        assert_eq!(rechunk.output_words(), 4);
        let resample =
            PortableOperatorRequest::new(PortableOperatorKind::ResampleNearest2x, 21, 22).unwrap();
        assert_eq!(resample.output_words(), 2);
        let layout = PortableResampleLayout::new(vec![2, 4], vec![2, 2]).unwrap();
        let nd = PortableOperatorRequest::resample_nearest_nd(31, 32, &layout).unwrap();
        assert_eq!(nd.kind(), PortableOperatorKind::ResampleNearestNd);
        assert_eq!(nd.input_words(), 8);
        assert_eq!(nd.output_words(), 4);
        assert_eq!(
            nd.resample_uniform_words(),
            Some([2, 2, 4, 1, 2, 2, 1, 0, 0, 0, 2, 2, 1, 2, 2, 1])
        );
        let rechunk_layout =
            PortableRechunkLayout::new(vec![2, 4], vec![1, 1], vec![1, 2]).unwrap();
        let rechunk_nd = PortableOperatorRequest::rechunk_nd(41, 42, &rechunk_layout).unwrap();
        assert_eq!(rechunk_nd.kind(), PortableOperatorKind::RechunkNd);
        assert_eq!(rechunk_nd.input_words(), 8);
        assert_eq!(rechunk_nd.output_words(), 2);
        assert_eq!(
            rechunk_nd.rechunk_uniform_words(),
            Some([2, 2, 4, 1, 1, 1, 1, 1, 2, 1, 1, 2, 1])
        );
        assert!(PortableOperatorRequest::new(PortableOperatorKind::RechunkTwoRows, 0, 1).is_none());
        assert!(PortableOperatorRequest::new(PortableOperatorKind::RechunkTwoRows, 1, 1).is_none());
    }

    #[test]
    fn portable_tensor_page_is_owner_tagged_and_bounded() {
        let page = PortableTensorPage::new(11, vec![1, 2, 3]).unwrap();
        assert_eq!(page.owner(), 11);
        assert_eq!(page.words(), [1, 2, 3]);
        assert!(PortableTensorPage::new(0, vec![]).is_none());
        assert!(PortableTensorPage::new(1, vec![0; PortableTensorPage::MAX_WORDS + 1]).is_none());
        let converted = PortableTensorPage::from_u16(12, &[0, 1, u16::MAX]).unwrap();
        assert_eq!(converted.words(), [0, 1, u16::MAX as u32]);
        assert_eq!(converted.to_u16(), Some(vec![0, 1, u16::MAX]));
        assert_eq!(
            PortableTensorPage::from_scalars(13, &[1_u32, u32::MAX])
                .unwrap()
                .to_scalars::<u32>(),
            Some(vec![1, u32::MAX])
        );
        assert!(PortableTensorPage::new(12, vec![u32::from(u16::MAX) + 1])
            .unwrap()
            .to_u16()
            .is_none());
    }

    #[test]
    fn portable_resample_layout_maps_bounded_nd_coordinates_row_major() {
        let layout = PortableResampleLayout::new(vec![2, 4, 8], vec![2, 2, 3]).unwrap();
        assert_eq!(layout.input_words(), 64);
        assert_eq!(layout.output_words(), 12);
        assert_eq!(layout.input_index_for_output(0), Some(0));
        // Output [1, 1, 2] maps to input [1, 2, 5]: 1*32 + 2*8 + 5.
        assert_eq!(layout.input_index_for_output(11), Some(53));
        assert_eq!(layout.input_index_for_output(12), None);
        assert_eq!(
            layout.uniform_words(),
            [3, 2, 4, 8, 2, 2, 3, 0, 0, 0, 2, 2, 3, 2, 2, 3]
        );
        let input: Vec<u32> = (0..64).collect();
        assert_eq!(layout.resample_words(&input).unwrap()[11], 53);
        assert!(layout.resample_words(&input[..63]).is_none());
        let source = PortableTensorPage::new(41, input).unwrap();
        let output = source.resample_with(42, &layout).unwrap();
        assert_eq!(output.owner(), 42);
        assert_eq!(output.words()[11], 53);
        assert!(source.resample_with(0, &layout).is_none());
        let input_u16: Vec<u16> = (0..64).map(|value| value as u16).collect();
        assert_eq!(
            PortableTensorPage::resample_scalars(51, 52, &layout, &input_u16).unwrap()[11],
            53
        );
        assert!(PortableResampleLayout::new(vec![2, 4], vec![3, 2]).is_none());
    }

    #[test]
    fn portable_resample_chunk_layout_uses_global_coordinates_and_zero_padding() {
        let layout =
            PortableResampleLayout::with_output_chunk(vec![4], vec![4], vec![2], vec![1], vec![2])
                .unwrap();
        assert_eq!(layout.output_words(), 2);
        assert_eq!(layout.input_index_for_output(0), Some(2));
        assert_eq!(layout.input_index_for_output(1), None);
        assert_eq!(layout.resample_words(&[10, 11, 12, 13]), Some(vec![12, 0]));
        assert_eq!(
            layout.uniform_words(),
            [1, 4, 1, 1, 4, 1, 1, 2, 0, 0, 1, 1, 1, 2, 1, 1]
        );
    }

    #[test]
    fn portable_rechunk_layout_extracts_an_in_bounds_nd_chunk() {
        let layout =
            PortableRechunkLayout::new(vec![2, 3, 4], vec![1, 1, 1], vec![1, 2, 2]).unwrap();
        let input: Vec<u32> = (0..24).collect();
        assert_eq!(layout.input_words(), 24);
        assert_eq!(layout.output_words(), 4);
        assert_eq!(layout.input_index_for_output(0), Some(17));
        assert_eq!(layout.input_index_for_output(3), Some(22));
        assert_eq!(layout.rechunk_words(&input), Some(vec![17, 18, 21, 22]));
        assert_eq!(
            PortableTensorPage::rechunk_scalars(61, 62, &layout, &input),
            Some(vec![17, 18, 21, 22])
        );
        assert!(PortableRechunkLayout::new(vec![2, 3], vec![1, 2], vec![2, 2]).is_none());
    }

    #[test]
    fn portable_rechunk_layout_zero_fills_partial_edge_memory() {
        let layout = PortableRechunkLayout::with_memory_dimensions(
            vec![2, 4],
            vec![1, 2],
            vec![1, 2],
            vec![2, 3],
        )
        .unwrap();
        assert_eq!(layout.output_words(), 6);
        assert_eq!(layout.input_index_for_output(0), Some(6));
        assert_eq!(layout.input_index_for_output(1), Some(7));
        assert_eq!(layout.input_index_for_output(2), None);
        assert_eq!(
            layout.rechunk_words(&(0..8).collect::<Vec<_>>()),
            Some(vec![6, 7, 0, 0, 0, 0])
        );
        assert_eq!(
            layout.uniform_words(),
            [2, 2, 4, 1, 1, 2, 1, 1, 2, 1, 2, 3, 1]
        );
    }

    #[test]
    fn projected_annotation_records_are_fixed_width_and_never_truncate_ids() {
        let point =
            ProjectedAnnotationPrimitive::point(7, [1, 2, 3], 1.5, [10.0, 11.0, 3.0]).unwrap();
        assert_eq!(point.annotation_id(), 7);
        assert_eq!(point.kind(), ProjectedPrimitiveKind::Point);
        assert_eq!(point.color_srgb(), [1, 2, 3]);
        assert_eq!(point.radius(), 1.5);
        assert_eq!(point.vertices(), [[10.0, 11.0, 3.0]; 3]);
        assert_eq!(point.words()[..4], [1, 7, 0x0001_0203, 1.5_f32.to_bits()]);
        assert_eq!(
            point.words()[4..7],
            [10.0_f32.to_bits(), 11.0_f32.to_bits(), 3.0_f32.to_bits()]
        );
        assert_eq!(
            ProjectedAnnotationPrimitive::segment(
                8,
                [4, 5, 6],
                0.25,
                [1.0, 2.0, 4.0],
                [3.0, 4.0, 5.0],
            )
            .unwrap()
            .annotation_id(),
            8
        );
        assert!(ProjectedAnnotationPrimitive::point(0, [0; 3], 1.0, [0.0; 3]).is_none());
        assert!(ProjectedAnnotationPrimitive::point(
            u64::from(u32::MAX) + 1,
            [0; 3],
            1.0,
            [0.0; 3]
        )
        .is_none());
        assert!(ProjectedAnnotationPrimitive::point(1, [0; 3], -1.0, [0.0; 3]).is_none());
        assert!(ProjectedAnnotationPrimitive::point(1, [0; 3], 1.0, [0.0, 0.0, -1.0]).is_none());
    }
}
