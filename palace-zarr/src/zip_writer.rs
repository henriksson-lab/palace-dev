use std::{
    collections::HashSet,
    fs::File,
    io::Write,
    path::{Path, PathBuf},
    sync::Mutex,
};

use palace_core::Error;
use zarrs::storage::WritableStorageTraits;
use zip::write::{FileOptions, SimpleFileOptions, ZipWriter};

pub struct ZipWriterStore {
    path: PathBuf,
    inner: Mutex<Option<ZipWriter<File>>>,
    written_keys: Mutex<HashSet<String>>,
    write_options: SimpleFileOptions,
}

impl ZipWriterStore {
    pub fn new(path: &Path) -> Result<Self, Error> {
        let file = File::create(path)?;
        //let file = BufWriter::new(file);
        let writer = ZipWriter::new(file);
        let write_options =
            FileOptions::default().compression_method(zip::CompressionMethod::Stored);
        Ok(Self {
            path: path.to_owned(),
            inner: Mutex::new(Some(writer)),
            written_keys: Mutex::new(HashSet::new()),
            write_options,
        })
    }
}

pub trait FlushWriteStore: WritableStorageTraits {
    fn flush(&self) -> Result<(), Error>;
}

impl FlushWriteStore for zarrs::filesystem::FilesystemStore {
    fn flush(&self) -> Result<(), Error> {
        Ok(())
    }
}

impl FlushWriteStore for ZipWriterStore {
    fn flush(&self) -> Result<(), Error> {
        let mut writer = self.inner.lock().unwrap();
        let zip_writer = writer
            .take()
            .ok_or_else(|| Error::from("ZIP writer is unavailable after a failed flush"))?;
        let reader = zip_writer.finish_into_readable()?;
        let archive_offset = reader.offset();
        std::mem::drop(reader);

        let new_file = File::options().read(true).write(true).open(&self.path)?;
        let new_writer = ZipWriter::new_append_with_config(
            zip::read::Config {
                archive_offset: zip::read::ArchiveOffset::Known(archive_offset),
            },
            new_file,
        )?;

        *writer = Some(new_writer);
        Ok(())
    }
}

impl WritableStorageTraits for ZipWriterStore {
    fn set(
        &self,
        key: &zarrs::storage::StoreKey,
        value: zarrs::storage::Bytes,
    ) -> Result<(), zarrs::storage::StorageError> {
        let mut writer = self.inner.lock().unwrap();
        let mut written_keys = self.written_keys.lock().unwrap();
        if written_keys.contains(key.as_str()) {
            return Err(zarrs::storage::StorageError::Unsupported(format!(
                "overwriting key {} is not supported by the append-only ZIP Zarr store",
                key.as_str()
            )));
        }
        let writer = writer.as_mut().ok_or_else(|| {
            zarrs::storage::StorageError::Other(
                "ZIP writer is unavailable after a failed flush".to_owned(),
            )
        })?;

        let path = PathBuf::from(key.as_str());
        if let Some(parent) = path.parent() {
            writer
                .add_directory_from_path(parent, self.write_options)
                .map_err(|error| zarrs::storage::StorageError::Other(error.to_string()))?;
        }

        writer
            .start_file_from_path(path, self.write_options)
            .map_err(|error| zarrs::storage::StorageError::Other(error.to_string()))?;

        writer.write_all(value.iter().as_slice())?;
        written_keys.insert(key.as_str().to_owned());

        Ok(())
    }

    fn set_partial_values(
        &self,
        _key_offset_values: &[zarrs::storage::StoreKeyOffsetValue],
    ) -> Result<(), zarrs::storage::StorageError> {
        // ZIP archives are append-only. Pretending to support a byte-range overwrite by adding
        // another member would leave readers with ambiguous duplicate keys.
        Err(zarrs::storage::StorageError::Unsupported(
            "partial writes are not supported by the append-only ZIP Zarr store".to_owned(),
        ))
    }

    fn erase(&self, _key: &zarrs::storage::StoreKey) -> Result<(), zarrs::storage::StorageError> {
        Err(zarrs::storage::StorageError::Unsupported(
            "erasing keys is not supported by the append-only ZIP Zarr store".to_owned(),
        ))
    }

    fn erase_prefix(
        &self,
        _prefix: &zarrs::storage::StorePrefix,
    ) -> Result<(), zarrs::storage::StorageError> {
        Err(zarrs::storage::StorageError::Unsupported(
            "erasing prefixes is not supported by the append-only ZIP Zarr store".to_owned(),
        ))
    }
}

#[cfg(test)]
mod tests {
    use std::{
        fs::File,
        io::Read,
        time::{SystemTime, UNIX_EPOCH},
    };

    use super::*;
    use zarrs::storage::{StoreKey, StorePrefix, WritableStorageTraits};

    fn temporary_zip_path() -> PathBuf {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        std::env::temp_dir().join(format!("palace-zarr-writer-{nonce}.zip"))
    }

    #[test]
    fn flushes_a_readable_archive_and_keeps_it_appendable() {
        let path = temporary_zip_path();
        let store = ZipWriterStore::new(&path).unwrap();
        store
            .set(
                &StoreKey::new("array/zarr.json").unwrap(),
                b"metadata".to_vec().into(),
            )
            .unwrap();
        store.flush().unwrap();

        let mut archive = zip::ZipArchive::new(File::open(&path).unwrap()).unwrap();
        let mut entry = archive.by_name("array/zarr.json").unwrap();
        let mut contents = String::new();
        entry.read_to_string(&mut contents).unwrap();
        assert_eq!(contents, "metadata");
        drop(entry);
        drop(archive);

        store
            .set(
                &StoreKey::new("array/c/0").unwrap(),
                b"chunk".to_vec().into(),
            )
            .unwrap();
        store.flush().unwrap();
        let mut archive = zip::ZipArchive::new(File::open(&path).unwrap()).unwrap();
        assert!(archive.by_name("array/c/0").is_ok());
        drop(archive);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn reports_append_only_operations_instead_of_panicking() {
        let path = temporary_zip_path();
        let store = ZipWriterStore::new(&path).unwrap();
        assert!(store
            .set_partial_values(&[])
            .unwrap_err()
            .to_string()
            .contains("partial writes"));
        assert!(store
            .erase(&StoreKey::new("array/c/0").unwrap())
            .unwrap_err()
            .to_string()
            .contains("erasing keys"));
        assert!(store
            .erase_prefix(&StorePrefix::new("array/").unwrap())
            .unwrap_err()
            .to_string()
            .contains("erasing prefixes"));
        drop(store);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn rejects_duplicate_keys_before_creating_an_ambiguous_archive() {
        let path = temporary_zip_path();
        let store = ZipWriterStore::new(&path).unwrap();
        let key = StoreKey::new("array/zarr.json").unwrap();
        store.set(&key, b"first".to_vec().into()).unwrap();
        store.flush().unwrap();
        assert!(store
            .set(&key, b"second".to_vec().into())
            .unwrap_err()
            .to_string()
            .contains("overwriting key"));
        drop(store);
        std::fs::remove_file(path).unwrap();
    }
}
