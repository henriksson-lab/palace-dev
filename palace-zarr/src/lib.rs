mod zip_reader;
mod zip_writer;

use futures::StreamExt;
use id::{Id, Identify};
use itertools::Itertools;
use serde::Deserialize;
use std::{
    mem::MaybeUninit,
    path::{Path, PathBuf},
    rc::Rc,
    sync::Arc,
};
use zip_writer::{FlushWriteStore, ZipWriterStore};

use palace_core::{
    array::{TensorEmbeddingData, TensorMetaData},
    data::{Coordinate, CoordinateType},
    dim::{DDyn, DynDimension},
    dtypes::{DType, ElementType, ScalarType, StaticElementType},
    operator::{DataDescriptor, DataParam, OperatorDescriptor},
    operators::{
        resample::{smooth_downsample, DownsampleStep},
        tensor::{EmbeddedTensorOperator, LODTensorOperator, TensorOperator},
    },
    runtime::RunTime,
    storage::DataLocation,
    task::{OpaqueTaskContext, RequestStream},
    vec::Vector,
    vulkan::vk,
    Error,
};
use zarrs::{
    array::{
        codec::{
            array_to_bytes::sharding::ShardingIndexLocation, CodecOptions,
            ShardingCodecConfiguration, ZstdCodec,
        },
        Array, ArrayBuilder, ArrayBytes, ArrayError, ArrayShardedExt, ArrayShardedReadableExt,
        ArrayShardedReadableExtCache, DataType, FillValue,
    },
    filesystem::FilesystemStore,
    group::Group,
    node::{Node, NodePath},
    storage::{
        byte_range::ByteRange, ListableStorageTraits, ReadableStorageTraits, StoreKey, StorePrefix,
        WritableStorageTraits,
    },
};

const SPACING_KEY: &str = "spacing_us";

/// Minimal NGFF pyramid discovery model. NGFF 0.3/0.4 put `multiscales` directly in the root
/// attributes, while NGFF 0.5 nests it below `ome`. Palace deliberately keeps this narrower than
/// a full OME-NGFF scene model: it only needs the declared pyramid paths and physical per-level
/// scale to select source arrays without guessing from hierarchy names.
#[derive(Deserialize)]
struct NgffAttributes {
    #[serde(default)]
    multiscales: Vec<NgffMultiscale>,
    #[serde(default)]
    ome: Option<NgffOmeAttributes>,
}

#[derive(Deserialize)]
struct NgffOmeAttributes {
    #[serde(default)]
    multiscales: Vec<NgffMultiscale>,
}

#[derive(Deserialize)]
struct NgffMultiscale {
    #[serde(default)]
    datasets: Vec<NgffDataset>,
}

#[derive(Deserialize)]
struct NgffDataset {
    path: String,
    #[serde(default, rename = "coordinateTransformations")]
    coordinate_transformations: Vec<NgffCoordinateTransformation>,
}

#[derive(Deserialize)]
#[serde(tag = "type")]
enum NgffCoordinateTransformation {
    #[serde(rename = "scale")]
    Scale { scale: Vec<f32> },
    #[serde(other)]
    Other,
}

fn dtype_zarr_to_palace(d: &DataType) -> Result<DType, Error> {
    Ok(DType::scalar(match d {
        DataType::Int8 => ScalarType::I8,
        DataType::Int16 => ScalarType::I16,
        DataType::Int32 => ScalarType::I32,
        DataType::Int64 => ScalarType::I64,
        DataType::UInt8 => ScalarType::U8,
        DataType::UInt16 => ScalarType::U16,
        DataType::UInt32 => ScalarType::U32,
        DataType::UInt64 => ScalarType::U64,
        DataType::Float32 => ScalarType::F32,
        _ => Err(format!("No palace correspondence for {:?}", d))?,
    }))
}

fn dtype_palace_to_zarr(d: DType) -> Result<DataType, Error> {
    if d.size != 1 {
        Err(format!("No zarr correspondence for {:?}", d))?;
    }

    Ok(match d.scalar {
        ScalarType::U8 => DataType::UInt8,
        ScalarType::I8 => DataType::Int8,
        ScalarType::U16 => DataType::UInt16,
        ScalarType::I16 => DataType::Int16,
        ScalarType::F32 => DataType::Float32,
        ScalarType::U32 => DataType::UInt32,
        ScalarType::I32 => DataType::Int32,
        ScalarType::U64 => DataType::UInt64,
        ScalarType::I64 => DataType::Int64,
    })
}

fn to_zarr_pos<D: DynDimension, C: CoordinateType>(v: &Vector<D, Coordinate<C>>) -> Vector<D, u64> {
    v.map(|n| n.raw as u64)
}

fn from_zarr_pos(v: &[u64]) -> Vector<DDyn, u32> {
    Vector::try_from_slice(v).unwrap().map(|i| i as u32)
}

#[derive(Clone)]
pub struct ZarrSourceState {
    inner: Rc<ZarrSourceStateInner>,
}

impl Identify for ZarrSourceState {
    fn id(&self) -> id::Id {
        Id::combine(&[self.inner.path.id(), self.inner.array.path().as_str().id()])
    }
}

trait ZarrReadStorage: ReadableStorageTraits + ListableStorageTraits {}
impl<T: ReadableStorageTraits + ListableStorageTraits> ZarrReadStorage for T {}

pub struct ZarrSourceStateInner {
    metadata: TensorMetaData<DDyn>,
    embedding_data: TensorEmbeddingData<DDyn>,
    array: Array<dyn ZarrReadStorage>,
    store: Arc<dyn ZarrReadStorage>,
    path: PathBuf,
    dtype: DType,
    /// Present for `sharding_indexed` arrays, whose Palace chunks are the inner chunks.
    shards: Option<ShardReader>,
}

/// Number of independently locked shard-index caches of one sharded array. Zarrs reads a shard's
/// index while holding its cache lock, so a single cache would serialise all cold index reads.
const SHARD_INDEX_CACHE_STRIPES: usize = 64;
/// Cached shard indexes per stripe before the stripe is cleared (bounds memory: one entry holds
/// the decoded index, 16 bytes per inner chunk, plus a small decoder).
const SHARD_INDEX_CACHE_STRIPE_CAPACITY: usize = 1024;

/// Reads the inner chunks of a sharded array, which are the Palace chunks: each shard's index is
/// read once and cached, and a chunk read fetches and decodes only that inner chunk's bytes.
/// Inner chunks marked empty in the index and chunks of absent shards read as the fill value
/// without further I/O.
struct ShardReader {
    stripes: Vec<ArrayShardedReadableExtCache>,
    /// Inner chunks per shard along each dimension.
    inner_per_shard: Vec<u64>,
}

impl ShardReader {
    fn new(array: &Array<dyn ZarrReadStorage>) -> Result<Option<Self>, Error> {
        if !array.is_sharded() {
            return Ok(None);
        }
        let inner = array
            .effective_inner_chunk_shape()
            .ok_or("sharded array without an inner chunk shape")?;
        let nd = array.dimensionality();
        let shard = zarrs::array::chunk_shape_to_array_shape(
            &array
                .chunk_shape(vec![0; nd].as_slice())
                .map_err(|e| format!("shard shape: {e}"))?,
        );
        let inner_per_shard = shard
            .iter()
            .zip(inner.as_slice())
            .map(|(shard, inner)| {
                let inner = inner.get();
                (shard % inner == 0)
                    .then_some(shard / inner)
                    .ok_or_else(|| format!("shard shape {shard:?} is not a multiple of inner chunk shape {inner}"))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let stripes = (0..SHARD_INDEX_CACHE_STRIPES)
            .map(|_| ArrayShardedReadableExtCache::new(array))
            .collect();
        Ok(Some(Self {
            stripes,
            inner_per_shard,
        }))
    }

    fn shard_of(&self, inner_chunk: &[u64]) -> Vec<u64> {
        inner_chunk
            .iter()
            .zip(&self.inner_per_shard)
            .map(|(i, n)| i / n)
            .collect()
    }

    fn stripe(&self, inner_chunk: &[u64]) -> &ArrayShardedReadableExtCache {
        let hash = self
            .shard_of(inner_chunk)
            .iter()
            .fold(0xcbf2_9ce4_8422_2325u64, |h, i| {
                (h ^ i).wrapping_mul(0x0100_0000_01b3)
            });
        let stripe = &self.stripes[(hash % self.stripes.len() as u64) as usize];
        if stripe.len() >= SHARD_INDEX_CACHE_STRIPE_CAPACITY {
            stripe.clear();
        }
        stripe
    }

    fn retrieve<'a>(
        &self,
        array: &'a Array<dyn ZarrReadStorage>,
        inner_chunk: &[u64],
    ) -> Result<ArrayBytes<'a>, ArrayError> {
        array.retrieve_inner_chunk_opt(
            self.stripe(inner_chunk),
            inner_chunk,
            &CodecOptions::default(),
        )
    }
}

impl ZarrSourceStateInner {
    /// The decoded bytes of one Palace chunk (a whole chunk, or an inner chunk if sharded).
    fn retrieve_chunk_bytes(&self, chunk_pos: &[u64]) -> Result<ArrayBytes<'_>, ArrayError> {
        match &self.shards {
            Some(shards) => shards.retrieve(&self.array, chunk_pos),
            None => self.array.retrieve_chunk(chunk_pos),
        }
    }
}

/// Per-chunk constant table of one Zarr array: see [`open_lod_with_absent_chunk_tables`].
pub type AbsentChunkTable = TensorOperator<DDyn, StaticElementType<f32>>;

/// Largest chunk grid for which an absent-chunk table is built (it is one Palace chunk).
const MAX_ABSENT_CHUNK_TABLE_ELEMENTS: usize = 1 << 22;

fn open_storage_for_read(path: &Path) -> Result<Arc<dyn ZarrReadStorage>, Error> {
    if path.extension().and_then(|s| s.to_str()) == Some("zip") {
        //let store = Arc::new(FilesystemStore::new(&path.parent().unwrap())?);
        //Ok(Arc::new(ZipStorageAdapter::new(
        //    store,
        //    StoreKey::new(path.file_name().unwrap().to_str().unwrap())?,
        //)?))

        let store = Arc::new(zip_reader::Reader::open(path.to_owned())?);
        Ok(store)
    } else {
        Ok(Arc::new(FilesystemStore::new(&path)?))
    }
}

pub fn open(
    path: PathBuf,
    tensor_location: String,
) -> Result<EmbeddedTensorOperator<DDyn, DType>, Error> {
    let store = open_storage_for_read(&path)?;
    let array = Array::open(Arc::clone(&store), &tensor_location)?;
    let state = ZarrSourceState::from_array(path, array, store)?;
    Ok(state.operate())
}

fn collect_leafs(p: &Node, out: &mut Vec<NodePath>) {
    let children = p.children();
    if children.is_empty() {
        out.push(p.path().clone());
    } else {
        for c in children {
            collect_leafs(c, out);
        }
    }
}

pub fn open_lod(
    path: PathBuf,
    level_prefix: String,
) -> Result<LODTensorOperator<DDyn, DType>, Error> {
    Ok(open_lod_with_absent_chunk_tables(path, level_prefix)?.0)
}

/// [`open_lod`] that also returns, per level (in the same order), a table with one f32 per
/// chunk of that level: the array's fill value for chunks absent from the store (which read as
/// the fill value) and [`palace_core::operators::const_chunks::MARKER_NOT_CONST_BITS`] for
/// chunks that exist. It is computed lazily from one key listing of the array, without
/// reading chunk data, and can serve as a raycaster constant-brick table so that empty regions
/// of sparsely written canvases are neither loaded nor uploaded. A level gets `None` when its
/// fill value has no f32 representation, it uses storage transformers or its grid is too large.
pub fn open_lod_with_absent_chunk_tables(
    path: PathBuf,
    level_prefix: String,
) -> Result<(LODTensorOperator<DDyn, DType>, Vec<Option<AbsentChunkTable>>), Error> {
    let store = open_storage_for_read(&path)?;
    // NGFF stores often contain auxiliary non-Zarr directories alongside their declared arrays.
    // Opening a recursive `Node` first makes one such directory invalidate an otherwise valid
    // pyramid. Read the root group metadata alone and follow its explicit dataset paths; recurse
    // only for Palace's legacy prefix discovery when there is no NGFF declaration.
    let group = Group::open(Arc::clone(&store), "/")?;
    if let Some(datasets) = ngff_datasets_from_attributes(group.attributes()) {
        let mut levels = Vec::with_capacity(datasets.len());
        for dataset in datasets {
            let location = ngff_array_location(&dataset.path)?;
            let array = Array::open(Arc::clone(&store), &location)?;
            let spacing = dataset
                .coordinate_transformations
                .iter()
                .find_map(|transform| match transform {
                    NgffCoordinateTransformation::Scale { scale } => Some(scale.clone()),
                    NgffCoordinateTransformation::Other => None,
                });
            let state = ZarrSourceState::from_array_with_spacing(
                path.clone(),
                array,
                Arc::clone(&store),
                spacing,
            )?;
            levels.push(state);
        }
        return lod_with_tables(levels);
    }
    let mut leafs = Vec::new();
    // A valid Palace single-array store has metadata only at `/array`, not necessarily at the
    // root. Return that ordinary discovery failure so `palace_io::open_or_create_lod` can fall
    // back to its single-array path instead of aborting the process.
    let root = Node::open(&store, "/")?;
    collect_leafs(&root, &mut leafs);
    let level_array_keys = leafs
        .into_iter()
        .filter(|p| p.as_str().starts_with(&level_prefix))
        .collect::<Vec<_>>();
    if level_array_keys.is_empty() {
        return Err(format!("No tensors with prefix {} found", level_prefix).into());
    }

    let mut levels = Vec::new();
    for key in level_array_keys {
        let array = Array::open(Arc::clone(&store), &key.to_string())?;
        let state = ZarrSourceState::from_array(path.clone(), array, Arc::clone(&store))?;
        levels.push(state);
    }

    lod_with_tables(levels)
}

/// Keys of all entries below `array`'s path, or `None` if the store cannot list them.
fn present_chunk_keys(
    array: &Array<dyn ZarrReadStorage>,
    store: &Arc<dyn ZarrReadStorage>,
) -> Option<std::collections::HashSet<String>> {
    let array_path = array.path().as_str().trim_matches('/');
    let prefix = if array_path.is_empty() {
        String::new()
    } else {
        format!("{array_path}/")
    };
    let prefix = StorePrefix::new(prefix).ok()?;
    let keys = store.list_prefix(&prefix).ok()?;
    Some(keys.iter().map(|key| key.as_str().to_owned()).collect())
}

/// Table values in Palace chunk-index order: `fill` for chunks absent from the store,
/// `MARKER_NOT_CONST_BITS` for present chunks and chunks whose presence is unknown.
///
/// For a sharded array (whose Palace chunks are inner chunks) an inner chunk is absent when its
/// shard is absent or when the shard index marks it empty. Shard indexes are only read when the
/// array has at most [`MAX_SHARD_INDEXES_PER_TABLE`] present shards; otherwise inner chunks of
/// present shards are reported as not constant (they still read cheaply as fill when empty).
fn absent_chunk_values(
    metadata: &TensorMetaData<DDyn>,
    array: &Array<dyn ZarrReadStorage>,
    store: &Arc<dyn ZarrReadStorage>,
    shards: Option<&ShardReader>,
    fill: f32,
) -> Vec<f32> {
    let not_const = f32::from_bits(palace_core::operators::const_chunks::MARKER_NOT_CONST_BITS);
    let dim_in_chunks = metadata.dimension_in_chunks();
    let mut values = vec![not_const; dim_in_chunks.hmul()];
    let present = present_chunk_keys(array, store);
    let exists = |key: &StoreKey| match &present {
        Some(present) => Some(present.contains(key.as_str())),
        None => store.size_key(key).ok().map(|size| size.is_some()),
    };
    let Some(shards) = shards else {
        for coordinates in dim_in_chunks
            .iter()
            .map(|n| 0..n.raw)
            .multi_cartesian_product()
        {
            let zarr_pos = coordinates.iter().map(|c| *c as u64).collect::<Vec<_>>();
            if exists(&array.chunk_key(&zarr_pos)) == Some(false) {
                let chunk_pos = Vector::<DDyn, u32>::try_from(coordinates).unwrap().chunk();
                values[metadata.chunk_index(&chunk_pos).raw() as usize] = fill;
            }
        }
        return values;
    };

    // Shard presence, then (for few enough present shards) their indexes.
    let shard_grid = array.chunk_grid_shape().unwrap_or_default();
    let mut shard_state = std::collections::HashMap::<Vec<u64>, Option<Vec<bool>>>::new();
    let mut present_shards = Vec::new();
    for shard in shard_grid.iter().map(|n| 0..*n).multi_cartesian_product() {
        match exists(&array.chunk_key(&shard)) {
            Some(false) => {
                shard_state.insert(shard, Some(Vec::new()));
            }
            Some(true) => present_shards.push(shard),
            None => {}
        }
    }
    if let Some(layout) = ShardIndexLayout::new(array) {
        if present_shards.len() <= MAX_SHARD_INDEXES_PER_TABLE {
            for (shard, empty) in read_shard_empty_masks(array, store, &layout, present_shards) {
                shard_state.insert(shard, empty);
            }
        }
    }

    let inner_per_shard = &shards.inner_per_shard;
    for coordinates in dim_in_chunks
        .iter()
        .map(|n| 0..n.raw)
        .multi_cartesian_product()
    {
        let inner = coordinates.iter().map(|c| *c as u64).collect::<Vec<_>>();
        let empty = match shard_state.get(&shards.shard_of(&inner)) {
            // Absent shard.
            Some(Some(mask)) if mask.is_empty() => true,
            Some(Some(mask)) => {
                let within = inner
                    .iter()
                    .zip(inner_per_shard)
                    .map(|(i, n)| i % n)
                    .collect::<Vec<_>>();
                mask[ravel(&within, inner_per_shard)]
            }
            _ => false,
        };
        if empty {
            let chunk_pos = Vector::<DDyn, u32>::try_from(coordinates).unwrap().chunk();
            values[metadata.chunk_index(&chunk_pos).raw() as usize] = fill;
        }
    }
    values
}

/// Present shards whose indexes a constant table reads (in parallel, a few hundred bytes each).
const MAX_SHARD_INDEXES_PER_TABLE: usize = 16384;
const SHARD_INDEX_READ_THREADS: usize = 32;

fn ravel(indices: &[u64], shape: &[u64]) -> usize {
    indices
        .iter()
        .zip(shape)
        .fold(0u64, |acc, (i, n)| acc * n + i) as usize
}

/// Byte layout of a shard index that this crate can read without zarrs' private decoder: the
/// `bytes` codec optionally followed by `crc32c`, at the start or the end of the shard.
struct ShardIndexLayout {
    inner_chunks: usize,
    little_endian: bool,
    checksum: bool,
    at_end: bool,
}

impl ShardIndexLayout {
    fn new(array: &Array<dyn ZarrReadStorage>) -> Option<Self> {
        if !array.is_exclusively_sharded() {
            return None;
        }
        let metadata = array.codecs().array_to_bytes_codec().create_metadata()?;
        let ShardingCodecConfiguration::V1(config) = metadata.to_configuration().ok()?;
        let nd = array.dimensionality();
        let shard = zarrs::array::chunk_shape_to_array_shape(&array.chunk_shape(&vec![0; nd]).ok()?);
        let inner_chunks = shard
            .iter()
            .zip(config.chunk_shape.as_slice())
            .map(|(s, i)| s / i.get())
            .product::<u64>() as usize;
        let mut little_endian = None;
        let mut checksum = false;
        for (position, codec) in config.index_codecs.iter().enumerate() {
            match (position, codec.name()) {
                (0, "bytes") => {
                    let endian = codec
                        .configuration()
                        .and_then(|c| c.get("endian"))
                        .and_then(|e| e.as_str());
                    little_endian = Some(endian != Some("big"));
                }
                (1, "crc32c") => checksum = true,
                _ => return None,
            }
        }
        Some(Self {
            inner_chunks,
            little_endian: little_endian?,
            checksum,
            at_end: config.index_location == ShardingIndexLocation::End,
        })
    }

    fn encoded_len(&self) -> u64 {
        self.inner_chunks as u64 * 16 + if self.checksum { 4 } else { 0 }
    }

    /// Per inner chunk (C order within the shard): whether the index marks it empty. `None` if
    /// the index is malformed.
    fn empty_mask(&self, encoded: &[u8]) -> Option<Vec<bool>> {
        if encoded.len() as u64 != self.encoded_len() {
            return None;
        }
        let (index, crc) = encoded.split_at(self.inner_chunks * 16);
        if self.checksum && crc32c::crc32c(index).to_le_bytes() != crc {
            return None;
        }
        let word = |bytes: &[u8]| {
            let bytes: [u8; 8] = bytes.try_into().unwrap();
            if self.little_endian {
                u64::from_le_bytes(bytes)
            } else {
                u64::from_be_bytes(bytes)
            }
        };
        Some(
            index
                .chunks_exact(16)
                .map(|entry| word(&entry[..8]) == u64::MAX && word(&entry[8..]) == u64::MAX)
                .collect(),
        )
    }
}

/// Empty-inner-chunk masks of the given shards; an absent shard (deleted since listing) gets an
/// empty mask, meaning entirely fill, and an unreadable index gets `None`.
fn read_shard_empty_masks(
    array: &Array<dyn ZarrReadStorage>,
    store: &Arc<dyn ZarrReadStorage>,
    layout: &ShardIndexLayout,
    shards: Vec<Vec<u64>>,
) -> Vec<(Vec<u64>, Option<Vec<bool>>)> {
    let range = if layout.at_end {
        ByteRange::Suffix(layout.encoded_len())
    } else {
        ByteRange::FromStart(0, Some(layout.encoded_len()))
    };
    let next = std::sync::atomic::AtomicUsize::new(0);
    let shards = &shards;
    let read = |shard: &Vec<u64>| {
        let mask = match store.get_partial_values_key(&array.chunk_key(shard), &[range]) {
            Ok(None) => Some(Vec::new()),
            Ok(Some(bytes)) => bytes.first().and_then(|b| layout.empty_mask(b)),
            Err(_) => None,
        };
        (shard.clone(), mask)
    };
    std::thread::scope(|scope| {
        let workers = (0..SHARD_INDEX_READ_THREADS.min(shards.len()))
            .map(|_| {
                scope.spawn(|| {
                    let mut out = Vec::new();
                    loop {
                        let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        let Some(shard) = shards.get(i) else { break };
                        out.push(read(shard));
                    }
                    out
                })
            })
            .collect::<Vec<_>>();
        workers
            .into_iter()
            .flat_map(|w| w.join().unwrap_or_default())
            .collect()
    })
}

fn lod_with_tables(
    mut states: Vec<ZarrSourceState>,
) -> Result<(LODTensorOperator<DDyn, DType>, Vec<Option<AbsentChunkTable>>), Error> {
    // Same (stable) order as `sort_lod_levels`, which only re-checks it below.
    states.sort_by(|l, r| {
        l.inner
            .embedding_data
            .spacing
            .length()
            .total_cmp(&r.inner.embedding_data.spacing.length())
    });
    let tables = states
        .iter()
        .map(ZarrSourceState::absent_chunk_table)
        .collect();
    let lod = sort_lod_levels(states.iter().map(ZarrSourceState::operate).collect())?;
    Ok((lod, tables))
}

fn sort_lod_levels(
    mut levels: Vec<EmbeddedTensorOperator<DDyn, DType>>,
) -> Result<LODTensorOperator<DDyn, DType>, Error> {
    levels.sort_by(|l, r| {
        l.embedding_data
            .spacing
            .length()
            .total_cmp(&r.embedding_data.spacing.length())
    });

    for pair in levels.windows(2) {
        assert!(pair[0].embedding_data.spacing[0] <= pair[1].embedding_data.spacing[0]);
    }

    Ok(LODTensorOperator { levels })
}

fn ngff_datasets_from_attributes(
    attributes: &serde_json::Map<String, serde_json::Value>,
) -> Option<Vec<NgffDataset>> {
    let attributes = serde_json::Value::Object(attributes.clone());
    let ngff: NgffAttributes = serde_json::from_value(attributes).ok()?;
    let multiscales = if ngff.multiscales.is_empty() {
        ngff.ome.map_or_else(Vec::new, |ome| ome.multiscales)
    } else {
        ngff.multiscales
    };
    multiscales
        .into_iter()
        .find_map(|multiscale| (!multiscale.datasets.is_empty()).then_some(multiscale.datasets))
}

fn ngff_array_location(path: &str) -> Result<String, Error> {
    let path = path.trim_matches('/');
    if path.is_empty()
        || path
            .split('/')
            .any(|part| part.is_empty() || part == "." || part == "..")
    {
        return Err(format!("invalid NGFF dataset path {path:?}").into());
    }
    Ok(format!("/{path}"))
}

impl ZarrSourceState {
    fn from_array(
        path: PathBuf,
        array: Array<dyn ZarrReadStorage>,
        store: Arc<dyn ZarrReadStorage>,
    ) -> Result<Self, Error> {
        Self::from_array_with_spacing(path, array, store, None)
    }

    fn from_array_with_spacing(
        path: PathBuf,
        array: Array<dyn ZarrReadStorage>,
        store: Arc<dyn ZarrReadStorage>,
        ngff_spacing: Option<Vec<f32>>,
    ) -> Result<Self, Error> {
        let dimensions = from_zarr_pos(array.shape()).global();
        let nd = dimensions.len();
        let shards = ShardReader::new(&array)?;

        // This is pretty ugly: Zarr seems to support irregular grids where each chunk can have a
        // different dimension. We don't, however. So we first assume that the grid is regular and
        // then perform a sanity check against the dimension_in_chunks. Since will not catch all
        // cases, however. We may crash when fetching chunks from such an array later, but I don't
        // know a better solution for now.
        //
        // A sharded array is chunked by its inner chunks: a shard usually spans several channels
        // and far more voxels than one brick should, while inner chunks can be read on their own.
        let (num_chunks, chunk_size) = if shards.is_some() {
            let inner = array
                .effective_inner_chunk_shape()
                .ok_or("sharded array without an inner chunk shape")?;
            (
                array
                    .inner_chunk_grid_shape()
                    .ok_or("sharded array without an inner chunk grid")?,
                zarrs::array::chunk_shape_to_array_shape(&inner),
            )
        } else {
            (
                array.chunk_grid_shape().unwrap(),
                zarrs::array::chunk_shape_to_array_shape(
                    &array.chunk_shape(vec![0; nd].as_slice()).unwrap(),
                ),
            )
        };
        let num_chunks = from_zarr_pos(&num_chunks).chunk();
        let chunk_size = from_zarr_pos(&chunk_size).local();

        let metadata = TensorMetaData {
            dimensions,
            chunk_size,
        };
        if metadata.dimension_in_chunks() != num_chunks {
            return Err("Array does not appear to have a regular grid".into());
        }

        let spacing = ngff_spacing
            .and_then(|spacing| Vector::try_from_slice(&spacing).ok())
            .or_else(|| {
                array
                    .attributes()
                    .get(SPACING_KEY)
                    .and_then(|s| s.as_array())
                    .and_then(|s| {
                        s.into_iter()
                            .map(|v| v.as_f64().map(|v| v as f32))
                            .collect::<Option<Vec<_>>>()
                    })
                    .and_then(|s| Vector::try_from_slice(s.as_slice()).ok())
            })
            .unwrap_or_else(|| {
                //eprintln!("Missing spacing information. Using default 1.0");
                Vector::fill_with_len(1.0, nd)
            });
        let embedding_data = TensorEmbeddingData { spacing };

        let dtype = dtype_zarr_to_palace(array.data_type())?;

        Ok(Self {
            inner: ZarrSourceStateInner {
                metadata,
                embedding_data,
                array,
                store,
                path,
                dtype,
                shards,
            }
            .into(),
        })
    }


    /// The array's fill value as the f32 the raycaster classifies, if representable.
    fn fill_value_f32(&self) -> Option<f32> {
        let bytes = self.inner.array.fill_value().as_ne_bytes();
        let dtype = self.inner.dtype;
        if dtype.size != 1 || bytes.len() != dtype.element_layout().size() {
            return None;
        }
        let value = match dtype.scalar {
            ScalarType::U8 => bytes[0] as f32,
            ScalarType::I8 => bytes[0] as i8 as f32,
            ScalarType::U16 => u16::from_ne_bytes(bytes.try_into().ok()?) as f32,
            ScalarType::I16 => i16::from_ne_bytes(bytes.try_into().ok()?) as f32,
            ScalarType::U32 => u32::from_ne_bytes(bytes.try_into().ok()?) as f32,
            ScalarType::I32 => i32::from_ne_bytes(bytes.try_into().ok()?) as f32,
            ScalarType::U64 => u64::from_ne_bytes(bytes.try_into().ok()?) as f32,
            ScalarType::I64 => i64::from_ne_bytes(bytes.try_into().ok()?) as f32,
            ScalarType::F32 => f32::from_ne_bytes(bytes.try_into().ok()?),
        };
        (value.to_bits() != palace_core::operators::const_chunks::MARKER_NOT_CONST_BITS)
            .then_some(value)
    }

    /// One f32 per chunk (a single Palace chunk): the fill value where the chunk is absent from
    /// the store, `MARKER_NOT_CONST_BITS` where it exists or its presence cannot be determined.
    fn absent_chunk_table(&self) -> Option<AbsentChunkTable> {
        if !self
            .inner
            .array
            .storage_transformers()
            .create_metadatas()
            .is_empty()
        {
            return None;
        }
        let fill = self.fill_value_f32()?;
        let dimensions = self
            .inner
            .metadata
            .dimension_in_chunks()
            .map(|n| palace_core::data::GlobalCoordinate::from(n.raw));
        let elements = dimensions.hmul();
        if elements == 0 || elements > MAX_ABSENT_CHUNK_TABLE_ELEMENTS {
            return None;
        }
        let metadata = TensorMetaData {
            chunk_size: dimensions.map(palace_core::data::LocalCoordinate::interpret_as),
            dimensions,
        };
        Some(TensorOperator::with_state(
            OperatorDescriptor::with_name("ZarrSourceState::absent_chunk_table"),
            StaticElementType::<f32>::default(),
            metadata,
            (DataParam(self.clone()), DataParam(fill.to_bits())),
            |ctx, positions, _loc, (this, fill)| {
                async move {
                    let fill = f32::from_bits(**fill);
                    let metadata = &this.inner.metadata;
                    let array = &this.inner.array;
                    let store = &this.inner.store;
                    let shards = this.inner.shards.as_ref();
                    let elements = metadata.dimension_in_chunks().hmul();
                    for position in positions {
                        let mut out = ctx
                            .submit(ctx.alloc_slot_num_elements(position, elements).unwrap_value())
                            .await;
                        let out_data = &mut *out;
                        ctx.submit(ctx.spawn_compute(move || {
                            let values = absent_chunk_values(metadata, array, store, shards, fill);
                            palace_core::data::write_slice_uninit(out_data, &values);
                        }))
                        .await;
                        // Safety: every element was written above.
                        unsafe { out.initialized(*ctx) };
                    }
                    Ok(())
                }
                .into()
            },
        ))
    }

    fn operate(&self) -> EmbeddedTensorOperator<DDyn, DType> {
        TensorOperator::with_state(
            OperatorDescriptor::with_name("ZarrSourceState::operate"),
            self.inner.dtype,
            self.inner.metadata.clone(),
            DataParam(self.clone()),
            |ctx, positions, loc, this| {
                async move {
                    let metadata = &this.inner.metadata;
                    let layout = this.inner.dtype.array_layout(metadata.num_chunk_elements());

                    match loc {
                        DataLocation::CPU(_) => {
                            let allocations = positions.into_iter().map(|chunk_id| {
                                let data_id =
                                    DataDescriptor::new(ctx.current_op_desc().unwrap(), chunk_id);
                                (ctx.alloc_raw(data_id, layout).unwrap_value(), chunk_id)
                            });
                            let stream = ctx.submit_unordered_with_data(allocations).then_req(
                                *ctx,
                                |(chunk_handle, chunk_id)| {
                                    let chunk_handle = chunk_handle.into_thread_handle();
                                    let source = &*this.inner;
                                    ctx.spawn_compute(move || {
                                        let chunk_data = chunk_handle.data();
                                        let chunk_pos = metadata.chunk_pos_from_index(chunk_id);
                                        let bytes = source
                                            .retrieve_chunk_bytes(
                                                to_zarr_pos(&chunk_pos).inner().as_slice(),
                                            )?
                                            .into_fixed()?;
                                        palace_core::data::write_slice_uninit(chunk_data, &bytes);
                                        Ok::<_, ArrayError>(chunk_handle)
                                    })
                                },
                            );

                            futures::pin_mut!(stream);
                            while let Some(handle) = stream.next().await {
                                let handle = handle?.into_main_handle(ctx.storage());
                                unsafe { handle.initialized(*ctx) };
                            }
                        }
                        DataLocation::GPU(device_id) => {
                            let device = ctx.device_ctx(device_id);
                            let allocations = positions.into_iter().map(|chunk_id| {
                                let data_id =
                                    DataDescriptor::new(ctx.current_op_desc().unwrap(), chunk_id);
                                (ctx.alloc_raw_gpu(device, data_id, layout), chunk_id)
                            });
                            let stream = ctx
                                .submit_unordered_with_data(allocations)
                                .then_req_with_data(*ctx, |(brick_handle, chunk_id)| {
                                    let staging_buf = device.staging_to_gpu.request(device, layout);

                                    (staging_buf, (brick_handle, chunk_id))
                                })
                                .then_req(*ctx, |(staging_buf, (chunk_handle, chunk_id))| {
                                    let chunk_handle = chunk_handle.into_thread_handle();
                                    let source = &*this.inner;
                                    ctx.spawn_compute(move || {
                                        let chunk_pos = metadata.chunk_pos_from_index(chunk_id);
                                        let bytes = source
                                            .retrieve_chunk_bytes(
                                                to_zarr_pos(&chunk_pos).inner().as_slice(),
                                            )?
                                            .into_fixed()?;

                                        let ptr = staging_buf
                                            .mapped_ptr()
                                            .unwrap()
                                            .cast::<MaybeUninit<u8>>()
                                            .as_ptr();
                                        let chunk_data = unsafe {
                                            std::slice::from_raw_parts_mut(
                                                ptr,
                                                staging_buf.size as usize,
                                            )
                                        };

                                        palace_core::data::write_slice_uninit(chunk_data, &bytes);
                                        Ok::<_, ArrayError>((staging_buf, chunk_handle))
                                    })
                                });

                            futures::pin_mut!(stream);
                            while let Some(res) = stream.next().await {
                                let (staging_buf, chunk_handle) = res?;
                                let handle = chunk_handle.into_main_handle(&device);

                                palace_core::raycast_profile::record_upload(handle.size);
                                device.with_cmd_buffer(|cmd| {
                                    let copy_info =
                                        vk::BufferCopy::default().size(handle.size as _);
                                    unsafe {
                                        device.functions().cmd_copy_buffer(
                                            cmd.raw(),
                                            staging_buf.buffer,
                                            handle.buffer,
                                            &[copy_info],
                                        );
                                    }
                                });

                                unsafe {
                                    handle.initialized(
                                        *ctx,
                                        palace_core::vulkan::SrcBarrierInfo {
                                            stage: vk::PipelineStageFlags2::TRANSFER,
                                            access: vk::AccessFlags2::TRANSFER_WRITE,
                                        },
                                    )
                                };

                                unsafe { device.staging_to_gpu.return_buf(device, staging_buf) };
                            }
                        }
                    }

                    Ok(())
                }
                .into()
            },
        )
        .embedded(self.inner.embedding_data.clone())
        .into()
    }
}

fn create_array_for_tensor<'cref, 'inv>(
    t: &'inv TensorOperator<DDyn, DType>,
    hints: &WriteHints,
) -> Result<ArrayBuilder, palace_core::Error> {
    let md = &t.metadata;
    let dtype = t.dtype();
    let fill_value = vec![0u8; dtype.element_layout().size()];

    let mut builder = ArrayBuilder::new(
        to_zarr_pos(&md.dimensions).inner(),
        dtype_palace_to_zarr(dtype)?,
        to_zarr_pos(&md.chunk_size).inner().try_into()?,
        FillValue::new(fill_value),
    );

    if hints.compression_level > 0 {
        builder.bytes_to_bytes_codecs(vec![Arc::new(ZstdCodec::new(
            hints.compression_level,
            false,
        ))]);
    }
    Ok(builder)
}

#[derive(Clone)]
pub struct WriteHints {
    pub compression_level: i32,
    pub lod_downsample_steps: Option<Vector<DDyn, DownsampleStep>>,
}

impl Default for WriteHints {
    fn default() -> Self {
        Self {
            compression_level: 1,
            lod_downsample_steps: None,
        }
    }
}

fn create_array_for_embedded_tensor<'cref, 'inv>(
    t: &'inv EmbeddedTensorOperator<DDyn, DType>,
    hints: &WriteHints,
) -> Result<ArrayBuilder, palace_core::Error> {
    let mut attributes = serde_json::Map::new();
    attributes.insert(
        SPACING_KEY.to_owned(),
        serde_json::Value::Array(
            t.embedding_data
                .spacing
                .clone()
                .inner()
                .into_iter()
                .map(|i| i.into())
                .collect(),
        ),
    );
    let mut b = create_array_for_tensor(t, hints)?;
    b.attributes(attributes);
    Ok(b)
}

async fn write_tensor<'cref, 'inv, S: WritableStorageTraits + 'static + ?Sized>(
    ctx: OpaqueTaskContext<'cref, 'inv>,
    array: &Array<S>,
    t: &'inv TensorOperator<DDyn, DType>,
) -> Result<(), palace_core::Error> {
    let md = &t.metadata;

    let num_total = md.dimension_in_chunks().hmul();
    println!("{} chunks to save", num_total);

    let request_chunk_size = 1024;
    let chunk_ids_in_parts = md.chunk_indices().chunks(request_chunk_size);
    let mut i = 0;
    let opts = zarrs::array::codec::CodecOptions::builder()
        .store_empty_chunks(true)
        .build();
    let opts = &opts;

    for chunk_ids in &chunk_ids_in_parts {
        let requests = chunk_ids.map(|chunk_id| (t.chunks.request_raw(chunk_id), chunk_id));
        let stream =
            ctx.submit_unordered_with_data(requests)
                .then_req(ctx, |(chunk_handle, chunk_id)| {
                    let chunk_pos = md.chunk_pos_from_index(chunk_id);

                    let chunk_handle = chunk_handle.into_thread_handle();
                    let array = &array;
                    ctx.spawn_compute(move || {
                        array.store_chunk_opt(
                            to_zarr_pos(&chunk_pos).inner().as_slice(),
                            chunk_handle.data(),
                            opts,
                        )?;
                        Ok::<_, ArrayError>(chunk_handle)
                    })
                });
        futures::pin_mut!(stream);
        while let Some(handle) = stream.next().await {
            let _handle = handle?.into_main_handle(ctx.storage());
        }
        i += request_chunk_size;
        println!(
            "{}/{}, {}%",
            i,
            num_total,
            i as f32 / num_total as f32 * 100.0
        );
    }

    Ok(())
}

fn create_store_for_path(
    path: &Path,
) -> Result<Arc<dyn FlushWriteStore + 'static>, palace_core::Error> {
    let extension = path.extension().and_then(|v| v.to_str());
    Ok(if let Some("zip") = extension {
        Arc::new(ZipWriterStore::new(&path)?)
    } else {
        Arc::new(FilesystemStore::new(&path)?)
    })
}

pub async fn save_tensor<'cref, 'inv>(
    ctx: OpaqueTaskContext<'cref, 'inv>,
    path: &Path,
    t: &'inv TensorOperator<DDyn, DType>,
    hints: WriteHints,
) -> Result<(), palace_core::Error> {
    let store = create_store_for_path(&path)?;
    let array = create_array_for_tensor(t, &hints)?.build(Arc::clone(&store), "/array")?;

    array.store_metadata()?;
    write_tensor(ctx, &array, t).await?;
    drop(array);
    // Finalization errors must be returned to the caller; relying on ZipWriter's Drop would
    // only print them to stderr after this API had already reported success.
    store.flush()?;
    Ok(())
}

pub async fn save_embedded_tensor<'cref, 'inv>(
    ctx: OpaqueTaskContext<'cref, 'inv>,
    path: &Path,
    t: &'inv EmbeddedTensorOperator<DDyn, DType>,
    hints: WriteHints,
) -> Result<(), palace_core::Error> {
    let store = create_store_for_path(&path)?;
    let array = create_array_for_embedded_tensor(t, &hints)?.build(Arc::clone(&store), "/array")?;

    array.store_metadata()?;

    write_tensor(ctx, &array, t).await?;
    drop(array);
    // See save_tensor: make a completed ZIP archive readable and report finalization failure.
    store.flush()?;
    Ok(())
}

fn level_path(level: usize) -> String {
    format!("/level{}", level)
}

pub fn save_lod_tensor(
    runtime: &mut RunTime,
    path: &Path,
    t: &LODTensorOperator<DDyn, DType>,
    hints: WriteHints,
    recreate_lod: bool,
) -> Result<(), palace_core::Error> {
    let store = create_store_for_path(&path)?;
    let store = &store;

    let group = zarrs::group::GroupBuilder::new().build(Arc::clone(store), "/")?;
    group.store_metadata()?;

    if recreate_lod {
        let mut current = t.levels[0].clone();
        let mut current_level = 0;

        let steps = hints.lod_downsample_steps.clone().unwrap_or_else(|| {
            Vector::fill_with_len(DownsampleStep::Synchronized(2.0), t.levels[0].dim().n())
        });

        loop {
            let hints = &hints;

            let current_location = level_path(current_level);
            let current_location_ref = &current_location;
            let current_ref = &current;
            runtime.resolve(None, false, |ctx, _| {
                async move {
                    let array = create_array_for_embedded_tensor(current_ref, hints)?
                        .build(Arc::clone(store), current_location_ref)?;

                    array.store_metadata()?;

                    write_tensor(ctx, &array, current_ref).await
                }
                .into()
            })?;

            if !palace_core::operators::resample::can_reduce_further(
                &current.metadata.dimension_in_chunks(),
                &steps,
            ) {
                break;
            }

            let new_md = palace_core::operators::resample::coarser_lod_md(&current, steps.clone());
            std::mem::drop(current);

            store.flush()?;

            current = open(path.into(), current_location)?;

            current = smooth_downsample(current, new_md.clone()).into();
            current_level += 1;
        }
    } else {
        runtime.resolve(None, false, |ctx, _| {
            async move {
                for (level, tensor) in t.levels.iter().enumerate() {
                    let array = create_array_for_embedded_tensor(tensor, &hints)?
                        .build(Arc::clone(store), &level_path(level))?;

                    array.store_metadata()?;

                    write_tensor(ctx, &array, tensor).await?;
                }
                Ok(())
            }
            .into()
        })?;
    }

    // `ZipWriter` writes its central directory only when flushed/finalized. Keep the store
    // appendable for intermediate pyramid levels, but make every completed save immediately
    // readable by Palace and other Zarr consumers.
    store.flush()?;

    Ok(())
}

#[cfg(test)]
mod tests {
    use std::{
        fs,
        time::{SystemTime, UNIX_EPOCH},
    };

    use super::*;

    #[test]
    fn ngff_declared_pyramid_paths_and_scales_open_without_fallback_arrays() {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root = std::env::temp_dir().join(format!("palace-zarr-ngff-{nonce}"));
        fs::create_dir_all(&root).unwrap();
        fs::write(
            root.join("zarr.json"),
            r#"{"zarr_format":3,"node_type":"group","attributes":{"multiscales":[{"datasets":[{"path":"0","coordinateTransformations":[{"type":"scale","scale":[0.29,0.26,0.26]}]},{"path":"1","coordinateTransformations":[{"type":"scale","scale":[0.29,0.52,0.52]}]},{"path":"2","coordinateTransformations":[{"type":"scale","scale":[0.58,1.04,1.04]}]}]}]}}"#,
        )
        .unwrap();
        for level in ["0", "1", "2"] {
            let directory = root.join(level);
            fs::create_dir(&directory).unwrap();
            fs::write(
                directory.join("zarr.json"),
                r#"{"zarr_format":3,"node_type":"array","shape":[8,8,8],"data_type":"uint16","chunk_grid":{"name":"regular","configuration":{"chunk_shape":[8,8,8]}},"chunk_key_encoding":{"name":"default","configuration":{"separator":"/"}},"fill_value":0,"codecs":[{"name":"bytes","configuration":{"endian":"little"}}],"attributes":{}}"#,
            )
            .unwrap();
        }
        let lod = open_lod(root.clone(), "/level".into()).unwrap();

        assert_eq!(lod.levels.len(), 3);
        assert_eq!(lod.levels[0].embedding_data.spacing[0], 0.29);
        assert_eq!(lod.levels[0].embedding_data.spacing[1], 0.26);
        assert_eq!(lod.levels[1].embedding_data.spacing[1], 0.52);
        assert_eq!(lod.levels[2].embedding_data.spacing[0], 0.58);
        assert_eq!(lod.levels[2].embedding_data.spacing[2], 1.04);
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn ngff_05_nested_ome_pyramid_paths_and_scales_are_discovered() {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root = std::env::temp_dir().join(format!("palace-zarr-ngff-05-{nonce}"));
        fs::create_dir_all(&root).unwrap();
        fs::write(
            root.join("zarr.json"),
            r#"{"zarr_format":3,"node_type":"group","attributes":{"ome":{"version":"0.5","multiscales":[{"axes":[{"name":"z","type":"space"},{"name":"y","type":"space"},{"name":"x","type":"space"}],"datasets":[{"path":"0","coordinateTransformations":[{"type":"scale","scale":[2.0,1.0,1.0]}]},{"path":"1","coordinateTransformations":[{"type":"scale","scale":[4.0,2.0,2.0]}]}]}]}}}"#,
        )
        .unwrap();
        for level in ["0", "1"] {
            let directory = root.join(level);
            fs::create_dir(&directory).unwrap();
            fs::write(
                directory.join("zarr.json"),
                r#"{"zarr_format":3,"node_type":"array","shape":[8,8,8],"data_type":"uint16","chunk_grid":{"name":"regular","configuration":{"chunk_shape":[8,8,8]}},"chunk_key_encoding":{"name":"default","configuration":{"separator":"/"}},"fill_value":0,"codecs":[{"name":"bytes","configuration":{"endian":"little"}}],"attributes":{}}"#,
            )
            .unwrap();
        }

        let lod = open_lod(root.clone(), "/level".into()).unwrap();
        assert_eq!(lod.levels.len(), 2);
        assert_eq!(lod.levels[0].embedding_data.spacing[0], 2.0);
        assert_eq!(lod.levels[0].embedding_data.spacing[1], 1.0);
        assert_eq!(lod.levels[1].embedding_data.spacing[0], 4.0);
        assert_eq!(lod.levels[1].embedding_data.spacing[2], 2.0);
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn absent_chunks_read_as_fill_value_in_the_constant_table() {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root = std::env::temp_dir().join(format!("palace-zarr-absent-{nonce}"));
        fs::create_dir_all(&root).unwrap();
        fs::write(
            root.join("zarr.json"),
            r#"{"zarr_format":3,"node_type":"group","attributes":{"multiscales":[{"datasets":[{"path":"0","coordinateTransformations":[{"type":"scale","scale":[1.0,1.0,1.0]}]}]}]}}"#,
        )
        .unwrap();
        let level = root.join("0");
        fs::create_dir(&level).unwrap();
        fs::write(
            level.join("zarr.json"),
            r#"{"zarr_format":3,"node_type":"array","shape":[8,12,8],"data_type":"uint16","chunk_grid":{"name":"regular","configuration":{"chunk_shape":[4,4,4]}},"chunk_key_encoding":{"name":"default","configuration":{"separator":"/"}},"fill_value":7,"codecs":[{"name":"bytes","configuration":{"endian":"little"}}],"attributes":{}}"#,
        )
        .unwrap();
        // Presence alone matters; the table never reads chunk bytes.
        let present = [[1u32, 2, 0], [0, 0, 1]];
        for [z, y, x] in present {
            let directory = level.join("c").join(z.to_string()).join(y.to_string());
            fs::create_dir_all(&directory).unwrap();
            fs::write(directory.join(x.to_string()), vec![0u8; 4 * 4 * 4 * 2]).unwrap();
        }

        let (lod, tables) = open_lod_with_absent_chunk_tables(root.clone(), "/level".into()).unwrap();
        assert_eq!(lod.levels.len(), 1);
        assert_eq!(tables.len(), 1);
        let table = tables[0].as_ref().expect("uint16 fill value has a table");
        assert_eq!(table.metadata.dimensions.raw().iter().copied().collect::<Vec<_>>(), vec![2, 3, 2]);
        assert_eq!(table.metadata.chunk_size.raw(), table.metadata.dimensions.raw());

        let store = open_storage_for_read(&root).unwrap();
        let array = Array::open(Arc::clone(&store), "/0").unwrap();
        let state = ZarrSourceState::from_array(root.clone(), array, Arc::clone(&store)).unwrap();
        assert_eq!(state.fill_value_f32(), Some(7.0));
        let values = absent_chunk_values(&state.inner.metadata, &state.inner.array, &state.inner.store, None, 7.0);
        assert_eq!(values.len(), 12);
        let metadata = &state.inner.metadata;
        let mut not_const = 0;
        for z in 0..2u32 {
            for y in 0..3u32 {
                for x in 0..2u32 {
                    let position = Vector::<DDyn, u32>::try_from(vec![z, y, x]).unwrap().chunk();
                    let value = values[metadata.chunk_index(&position).raw() as usize];
                    if present.contains(&[z, y, x]) {
                        assert_eq!(
                            value.to_bits(),
                            palace_core::operators::const_chunks::MARKER_NOT_CONST_BITS
                        );
                        not_const += 1;
                    } else {
                        assert_eq!(value, 7.0);
                    }
                }
            }
        }
        assert_eq!(not_const, 2);
        fs::remove_dir_all(root).unwrap();
    }

    /// A TCZYX array with shards spanning all channels: Palace chunks are the inner chunks, an
    /// inner chunk reads only its own (channel's) voxels, edge chunks keep the full chunk size,
    /// and the constant table marks absent shards and index-empty inner chunks as fill.
    #[test]
    fn sharded_arrays_are_chunked_by_inner_chunks() {
        use zarrs::array::codec::array_to_bytes::sharding::ShardingCodecBuilder;
        use zarrs::array_subset::ArraySubset;

        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root = std::env::temp_dir().join(format!("palace-zarr-sharded-{nonce}"));
        fs::create_dir_all(&root).unwrap();
        fs::write(
            root.join("zarr.json"),
            r#"{"zarr_format":3,"node_type":"group","attributes":{"ome":{"version":"0.5","multiscales":[{"datasets":[{"path":"0","coordinateTransformations":[{"type":"scale","scale":[1.0,1.0,2.0,1.0,1.0]}]}]}]}}}"#,
        )
        .unwrap();

        // Shape [1, 3, 10, 12, 12]; shards [1, 3, 8, 8, 8] of inner chunks [1, 1, 4, 4, 4].
        let shape = [1u64, 3, 10, 12, 12];
        let value = |c: u64, z: u64, y: u64, x: u64| -> u16 {
            // Data only in shard (0,0,0,0,0), channels 0 and 2, x in 4..8.
            if c != 1 && z < 8 && y < 8 && (4..8).contains(&x) {
                (1 + c * 2000 + z * 144 + y * 12 + x) as u16
            } else {
                0
            }
        };
        {
            let store = Arc::new(FilesystemStore::new(&root).unwrap());
            let mut sharding =
                ShardingCodecBuilder::new(vec![1u64, 1, 4, 4, 4].try_into().unwrap());
            sharding.bytes_to_bytes_codecs(vec![Arc::new(ZstdCodec::new(3, false))]);
            let array = ArrayBuilder::new(
                shape.to_vec(),
                DataType::UInt16,
                vec![1u64, 3, 8, 8, 8].try_into().unwrap(),
                FillValue::from(0u16),
            )
            .array_to_bytes_codec(Arc::new(sharding.build()))
            .build(store, "/0")
            .unwrap();
            array.store_metadata().unwrap();
            let mut data = Vec::new();
            for c in 0..shape[1] {
                for z in 0..shape[2] {
                    for y in 0..shape[3] {
                        for x in 0..shape[4] {
                            data.push(value(c, z, y, x));
                        }
                    }
                }
            }
            array
                .store_array_subset_elements(&ArraySubset::new_with_shape(shape.to_vec()), &data)
                .unwrap();
        }
        // Only the one shard holding data is written.
        assert!(root.join("0/c/0/0/0/0/0").exists());
        assert!(!root.join("0/c/0/0/1/0/0").exists());

        let (lod, tables) =
            open_lod_with_absent_chunk_tables(root.clone(), "/level".into()).unwrap();
        assert_eq!(lod.levels.len(), 1);
        let level = &lod.levels[0];
        assert_eq!(level.metadata.chunk_size.raw().iter().copied().collect::<Vec<_>>(), vec![1, 1, 4, 4, 4]);
        assert_eq!(level.metadata.dimension_in_chunks().raw().iter().copied().collect::<Vec<_>>(), vec![1, 3, 3, 3, 3]);
        let table = tables[0].as_ref().expect("uint16 fill value has a table");
        assert_eq!(table.metadata.dimensions.raw().iter().copied().collect::<Vec<_>>(), vec![1, 3, 3, 3, 3]);

        let store = open_storage_for_read(&root).unwrap();
        let array = Array::open(Arc::clone(&store), "/0").unwrap();
        let state = ZarrSourceState::from_array(root.clone(), array, Arc::clone(&store)).unwrap();
        let inner = &state.inner;
        assert!(inner.shards.is_some());

        // Every inner chunk reads as exactly its own voxels, including partial edge chunks.
        for c in 0..3u64 {
            for iz in 0..3u64 {
                for iy in 0..3u64 {
                    for ix in 0..3u64 {
                        let bytes = inner.retrieve_chunk_bytes(&[0, c, iz, iy, ix]).unwrap();
                        let bytes = bytes.into_fixed().unwrap();
                        assert_eq!(bytes.len(), 4 * 4 * 4 * 2);
                        let mut i = 0;
                        for z in iz * 4..iz * 4 + 4 {
                            for y in iy * 4..iy * 4 + 4 {
                                for x in ix * 4..ix * 4 + 4 {
                                    let expected = if z < shape[2] && y < shape[3] && x < shape[4] {
                                        value(c, z, y, x)
                                    } else {
                                        0
                                    };
                                    let got = u16::from_ne_bytes([bytes[i], bytes[i + 1]]);
                                    assert_eq!(got, expected, "c{c} z{z} y{y} x{x}");
                                    i += 2;
                                }
                            }
                        }
                    }
                }
            }
        }
        // The shard holding data had its index read once and cached.
        let cached: usize = inner.shards.as_ref().unwrap().stripes.iter().map(|s| s.len()).sum();
        assert!(cached >= 1 && cached <= 8, "{cached} cached shard indexes");

        let values = absent_chunk_values(
            &inner.metadata,
            &inner.array,
            &inner.store,
            inner.shards.as_ref(),
            0.0,
        );
        let mut not_const = 0;
        for c in 0..3u32 {
            for iz in 0..3u32 {
                for iy in 0..3u32 {
                    for ix in 0..3u32 {
                        let position = Vector::<DDyn, u32>::try_from(vec![0, c, iz, iy, ix])
                            .unwrap()
                            .chunk();
                        let value = values[inner.metadata.chunk_index(&position).raw() as usize];
                        if c != 1 && iz < 2 && iy < 2 && ix == 1 {
                            assert_eq!(
                                value.to_bits(),
                                palace_core::operators::const_chunks::MARKER_NOT_CONST_BITS
                            );
                            not_const += 1;
                        } else {
                            assert_eq!(value, 0.0, "c{c} z{iz} y{iy} x{ix}");
                        }
                    }
                }
            }
        }
        assert_eq!(not_const, 8);
        fs::remove_dir_all(root).unwrap();
    }
}
