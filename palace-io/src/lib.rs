use std::{path::PathBuf, sync::Arc};

use palace_core::{
    dim::{DDyn, DynDimension},
    dtypes::DType,
    operators::{
        rechunk::{rechunk, ChunkSize},
        resample::DownsampleStep,
        tensor::{EmbeddedTensorOperator, LODTensorOperator},
    },
    vec::Vector,
};

#[derive(Clone, Default)]
pub struct Hints {
    pub chunk_size: Option<Vector<DDyn, ChunkSize>>,
    pub location: Option<String>,
    pub rechunk: bool,
    pub lod_downsample_steps: Option<Vector<DDyn, DownsampleStep>>,
}

impl Hints {
    pub fn new() -> Self {
        Default::default()
    }

    pub fn chunk_size(mut self, brick_size: Vector<DDyn, ChunkSize>) -> Self {
        self.chunk_size = Some(brick_size);
        self
    }

    pub fn location(mut self, location: String) -> Self {
        self.location = Some(location);
        self
    }

    pub fn rechunk(mut self, rechunk: bool) -> Self {
        self.rechunk = rechunk;
        self
    }
}

/// A runtime-registered TensorOperator source.
///
/// Palace sources remain operators, rather than a second chunk-source abstraction: a provider
/// receives the opaque specification and returns the same single-level or LOD TensorOperator as
/// the built-in filesystem dispatch. Applications retain responsibility for authorizing remote
/// specifications and credentials before invoking a registered provider.
pub trait TensorSource: Send + Sync {
    /// Whether this source owns `spec`. Registries select the first matching source in
    /// registration order, allowing an application to put a more-specific source first.
    fn accepts(&self, spec: &str) -> bool;

    fn open_single(
        &self,
        spec: &str,
        hints: Hints,
    ) -> Result<EmbeddedTensorOperator<DDyn, DType>, Box<dyn std::error::Error>>;

    fn open_lod(
        &self,
        spec: &str,
        hints: Hints,
    ) -> Result<LODTensorOperator<DDyn, DType>, Box<dyn std::error::Error>>;
}

/// Runtime source dispatch for URL/spec-based application providers.
///
/// [`SourceRegistry::with_local_paths`] retains the historical filename-extension dispatch for
/// local paths. A bare registry is intentionally empty: accepting an arbitrary URL is an
/// application policy decision, not an implicit capability granted by Palace.
#[derive(Default)]
pub struct SourceRegistry {
    sources: Vec<Arc<dyn TensorSource>>,
}

impl SourceRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_local_paths() -> Self {
        let mut registry = Self::new();
        registry.register(Arc::new(LocalPathSource));
        registry
    }

    pub fn register(&mut self, source: Arc<dyn TensorSource>) {
        self.sources.push(source);
    }

    pub fn open_single(
        &self,
        spec: &str,
        hints: Hints,
    ) -> Result<EmbeddedTensorOperator<DDyn, DType>, Box<dyn std::error::Error>> {
        self.source_for(spec)?.open_single(spec, hints)
    }

    pub fn open(
        &self,
        spec: &str,
        hints: Hints,
    ) -> Result<EmbeddedTensorOperator<DDyn, DType>, Box<dyn std::error::Error>> {
        let source = self.source_for(spec)?;
        match source.open_single(spec, hints.clone()) {
            Ok(operator) => Ok(operator),
            Err(single_error) => source
                .open_lod(spec, hints)
                .map_err(|_| single_error)
                .map(|lod| lod.levels[0].clone()),
        }
    }

    pub fn open_lod(
        &self,
        spec: &str,
        hints: Hints,
    ) -> Result<LODTensorOperator<DDyn, DType>, Box<dyn std::error::Error>> {
        self.source_for(spec)?.open_lod(spec, hints)
    }

    pub fn open_or_create_lod(
        &self,
        spec: &str,
        hints: Hints,
    ) -> Result<(LODTensorOperator<DDyn, DType>, LodOrigin), Box<dyn std::error::Error>> {
        let source = self.source_for(spec)?;
        if let Ok(mut volume) = source.open_lod(spec, hints.clone()) {
            if hints.rechunk {
                if let Some(chunk_size) = hints.chunk_size {
                    volume = volume.map(|level| {
                        level.map_inner(|tensor| rechunk(tensor, chunk_size.clone()).into_dyn())
                    });
                } else {
                    return Err("rechunk hint is set, but no chunk_size specified".into());
                }
            }
            return Ok((volume, LodOrigin::Existing));
        }

        let mut volume = self.open(spec, hints.clone())?.into_dyn();
        if hints.rechunk {
            if let Some(chunk_size) = hints.chunk_size {
                volume = volume.map_inner(|tensor| rechunk(tensor, chunk_size).into_dyn());
            } else {
                return Err("rechunk hint is set, but no chunk_size specified".into());
            }
        }
        let steps = hints.lod_downsample_steps.unwrap_or_else(|| {
            Vector::fill_with_len(DownsampleStep::Synchronized(2.0), volume.dim().n())
        });
        Ok((
            palace_core::operators::resample::create_lod(volume, steps).into(),
            LodOrigin::Dynamic,
        ))
    }

    fn source_for(&self, spec: &str) -> Result<&Arc<dyn TensorSource>, Box<dyn std::error::Error>> {
        self.sources
            .iter()
            .find(|source| source.accepts(spec))
            .ok_or_else(|| format!("No registered tensor source accepts {spec:?}").into())
    }
}

struct LocalPathSource;

impl TensorSource for LocalPathSource {
    fn accepts(&self, spec: &str) -> bool {
        !spec.contains("://")
    }

    fn open_single(
        &self,
        spec: &str,
        hints: Hints,
    ) -> Result<EmbeddedTensorOperator<DDyn, DType>, Box<dyn std::error::Error>> {
        open_single_level(PathBuf::from(spec), hints)
    }

    fn open_lod(
        &self,
        spec: &str,
        hints: Hints,
    ) -> Result<LODTensorOperator<DDyn, DType>, Box<dyn std::error::Error>> {
        open_lod(PathBuf::from(spec), hints)
    }
}

pub fn open_single_level(
    path: PathBuf,
    hints: Hints,
) -> Result<EmbeddedTensorOperator<DDyn, DType>, Box<dyn std::error::Error>> {
    let Some(file) = path.file_name() else {
        return Err("No file name in path".into());
    };
    let file = file.to_string_lossy();
    let segments = file.split('.').collect::<Vec<_>>();

    Ok(match segments[..] {
        #[cfg(feature = "vvd")]
        [.., "vvd"] => palace_vvd::open(
            &path,
            hints
                .chunk_size
                .unwrap_or(Vector::fill_with_len(ChunkSize::Fixed(64.into()), 3))
                .try_into_static()
                .ok_or_else(|| "Chunk size hint must be 3-dimensional for vvd".to_owned())?,
        )?
        .into_dyn(),
        #[cfg(feature = "nifti")]
        [.., "nii"] | [.., "nii", "gz"] => palace_nifti::open_single(path)?.into_dyn(),
        #[cfg(feature = "nifti")]
        [.., "hdr"] => {
            let data = path.with_extension("img");
            palace_nifti::open_separate(path, data)?.into_dyn()
        }
        #[cfg(feature = "hdf5")]
        [.., "h5" | "hdf5"] => palace_hdf5::open(path, hints.location)?,
        #[cfg(feature = "zarr")]
        [.., "zarr"] | [.., "zarr", "zip"] => {
            palace_zarr::open(path, hints.location.unwrap_or("/array".to_owned()))?
        }
        #[cfg(feature = "png")]
        [.., "png"] => palace_png::read(path)?
            .embedded(Default::default())
            .into_dyn()
            .try_into()
            .unwrap(),
        #[cfg(feature = "video")]
        [.., "mp4" | "mkv"] => palace_video::open(path.to_string_lossy().as_ref())?
            .embedded(Default::default())
            .into_dyn()
            .try_into()
            .unwrap(),
        _ => {
            return Err(format!("Unknown tensor format for file {}", path.to_string_lossy()).into())
        }
    })
}

pub fn open(
    path: PathBuf,
    hints: Hints,
) -> Result<EmbeddedTensorOperator<DDyn, DType>, Box<dyn std::error::Error>> {
    match open_single_level(path.clone(), hints.clone()) {
        Ok(o) => Ok(o),
        Err(e) => open_lod(path, hints)
            .map_err(|_| e)
            .map(|lod| lod.levels[0].clone()),
    }
}

pub fn open_lod(
    path: PathBuf,
    hints: Hints,
) -> Result<LODTensorOperator<DDyn, DType>, Box<dyn std::error::Error>> {
    let Some(file) = path.file_name() else {
        return Err("No file name in path".into());
    };
    let file = file.to_string_lossy();
    let segments = file.split('.').collect::<Vec<_>>();

    let location_hint = hints.location.unwrap_or("/level".to_owned());

    match segments[..] {
        #[cfg(feature = "zarr")]
        [.., "zarr"] | [.., "zarr", "zip"] => palace_zarr::open_lod(path, location_hint),
        #[cfg(feature = "hdf5")]
        [.., "h5"] | [.., "hdf5"] => palace_hdf5::open_lod(path, location_hint),
        _ => Err(format!(
            "Unknown lod tensor format for file {}",
            path.to_string_lossy()
        )
        .into()),
    }
}

pub enum LodOrigin {
    Existing,
    Dynamic,
}

pub fn open_or_create_lod(
    path: PathBuf,
    hints: Hints,
) -> Result<(LODTensorOperator<DDyn, DType>, LodOrigin), Box<dyn std::error::Error>> {
    let lod_error = match open_lod(path.clone(), hints.clone()) {
        Ok(mut vol) => {
            if hints.rechunk {
                if let Some(chunk_size) = hints.chunk_size {
                    vol = vol.map(|v| v.map_inner(|v| rechunk(v, chunk_size.clone()).into_dyn()));
                } else {
                    return Err("rechunk hint is set, but no chunk_size specified".into());
                }
            }

            return Ok((vol, LodOrigin::Existing));
        }
        Err(error) => error,
    };
    let mut vol = match open(path.clone(), hints.clone()) {
        Ok(volume) => volume.into_dyn(),
        Err(single_error) => {
            return Err(format!(
                "could not open {} as an existing LOD ({lod_error}) or a single tensor ({single_error})",
                path.display()
            )
            .into())
        }
    };

    if hints.rechunk {
        if let Some(chunk_size) = hints.chunk_size {
            vol = vol.map_inner(|v| rechunk(v, chunk_size).into_dyn());
        } else {
            return Err("rechunk hint is set, but no chunk_size specified".into());
        }
    }

    let steps = hints
        .lod_downsample_steps
        .clone()
        .unwrap_or_else(|| Vector::fill_with_len(DownsampleStep::Synchronized(2.0), vol.dim().n()));

    let vol: LODTensorOperator<DDyn, DType> =
        palace_core::operators::resample::create_lod(vol, steps);
    Ok((vol.into(), LodOrigin::Dynamic))
}

/// Per-level constant-chunk tables of an opened LOD (see
/// `palace_zarr::open_lod_with_absent_chunk_tables`); one entry per level, each an f32 tensor
/// with one element per chunk of that level, or `None` when unknown.
pub type ConstChunkTables = Vec<
    Option<
        palace_core::operators::tensor::TensorOperator<
            DDyn,
            palace_core::dtypes::StaticElementType<f32>,
        >,
    >,
>;

/// [`open_or_create_lod`] that also returns constant-chunk tables for formats that can tell
/// cheaply which chunks are uniform (currently: Zarr chunks absent from the store read as the
/// fill value). Every other source, a rechunked source and a dynamically created pyramid get
/// `None` for every level; the volume itself is opened exactly as [`open_or_create_lod`] would.
pub fn open_or_create_lod_with_const_chunk_tables(
    path: PathBuf,
    hints: Hints,
) -> Result<(LODTensorOperator<DDyn, DType>, LodOrigin, ConstChunkTables), Box<dyn std::error::Error>>
{
    #[cfg(feature = "zarr")]
    if !hints.rechunk {
        if let Some(file) = path.file_name() {
            let file = file.to_string_lossy();
            let segments = file.split('.').collect::<Vec<_>>();
            if matches!(segments[..], [.., "zarr"] | [.., "zarr", "zip"]) {
                let location_hint = hints.location.clone().unwrap_or("/level".to_owned());
                if let Ok((volume, tables)) =
                    palace_zarr::open_lod_with_absent_chunk_tables(path.clone(), location_hint)
                {
                    return Ok((volume, LodOrigin::Existing, tables));
                }
            }
        }
    }
    let (volume, origin) = open_or_create_lod(path, hints)?;
    let tables = vec![None; volume.levels.len()];
    Ok((volume, origin, tables))
}

#[cfg(test)]
mod tests {
    use super::*;

    struct PrefixSource(&'static str);

    impl TensorSource for PrefixSource {
        fn accepts(&self, spec: &str) -> bool {
            spec.starts_with(self.0)
        }

        fn open_single(
            &self,
            _: &str,
            _: Hints,
        ) -> Result<EmbeddedTensorOperator<DDyn, DType>, Box<dyn std::error::Error>> {
            panic!("selection test never opens a source")
        }

        fn open_lod(
            &self,
            _: &str,
            _: Hints,
        ) -> Result<LODTensorOperator<DDyn, DType>, Box<dyn std::error::Error>> {
            panic!("selection test never opens a source")
        }
    }

    #[test]
    fn registry_selects_registered_specs_without_granting_unknown_urls() {
        let mut registry = SourceRegistry::new();
        registry.register(Arc::new(PrefixSource("https://allowed.example/")));
        registry.register(Arc::new(PrefixSource("https://")));

        let selected = registry
            .source_for("https://allowed.example/study.zarr")
            .unwrap();
        assert!(selected.accepts("https://allowed.example/study.zarr"));
        assert!(registry.source_for("s3://bucket/study.zarr").is_err());
        assert!(SourceRegistry::with_local_paths()
            .source_for("/data/study.zarr")
            .is_ok());
    }
}
