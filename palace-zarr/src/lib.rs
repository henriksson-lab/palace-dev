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
    dtypes::{DType, ElementType, ScalarType},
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
    array::{codec::ZstdCodec, Array, ArrayBuilder, ArrayError, DataType, FillValue},
    filesystem::FilesystemStore,
    group::Group,
    node::{Node, NodePath},
    storage::{ListableStorageTraits, ReadableStorageTraits, WritableStorageTraits},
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
    path: PathBuf,
    dtype: DType,
}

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
    let array = Array::open(store, &tensor_location)?;
    let state = ZarrSourceState::from_array(path, array)?;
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
            let state = ZarrSourceState::from_array_with_spacing(path.clone(), array, spacing)?;
            levels.push(state.operate());
        }
        return sort_lod_levels(levels);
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
        let state = ZarrSourceState::from_array(path.clone(), array)?;
        levels.push(state.operate());
    }

    sort_lod_levels(levels)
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
    fn from_array(path: PathBuf, array: Array<dyn ZarrReadStorage>) -> Result<Self, Error> {
        Self::from_array_with_spacing(path, array, None)
    }

    fn from_array_with_spacing(
        path: PathBuf,
        array: Array<dyn ZarrReadStorage>,
        ngff_spacing: Option<Vec<f32>>,
    ) -> Result<Self, Error> {
        let dimensions = from_zarr_pos(array.shape()).global();
        let nd = dimensions.len();
        let num_chunks = from_zarr_pos(&array.chunk_grid_shape().unwrap()).chunk();

        // This is pretty ugly: Zarr seems to support irregular grids where each chunk can have a
        // different dimension. We don't, however. So we first assume that the grid is regular and
        // then perform a sanity check against the dimension_in_chunks. Since will not catch all
        // cases, however. We may crash when fetching chunks from such an array later, but I don't
        // know a better solution for now.
        let chunk_size: Vec<u64> = zarrs::array::chunk_shape_to_array_shape(
            &array.chunk_shape(vec![0; nd].as_slice()).unwrap(),
        );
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
                path,
                dtype,
            }
            .into(),
        })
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
                                    let array = &this.inner.array;
                                    ctx.spawn_compute(move || {
                                        let chunk_data = chunk_handle.data();
                                        let chunk_pos = metadata.chunk_pos_from_index(chunk_id);
                                        let bytes = array
                                            .retrieve_chunk(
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
                                    let array = &this.inner.array;

                                    ctx.spawn_compute(move || {
                                        let chunk_pos = metadata.chunk_pos_from_index(chunk_id);
                                        let bytes = array
                                            .retrieve_chunk(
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
}
