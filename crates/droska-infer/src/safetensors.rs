use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs::{self, File};
use std::path::{Component, Path};
use std::sync::Arc;

use memmap2::{Advice, Mmap, MmapOptions};
use serde::Deserialize;

use crate::error::InferError;

#[derive(Deserialize)]
struct SafetensorsIndex {
    weight_map: BTreeMap<String, String>,
}

#[derive(Deserialize)]
struct RawTensorMeta {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [usize; 2],
}

struct TensorEntry {
    mmap: Arc<Mmap>,
    byte_start: usize,
    byte_len: usize,
    dtype: String,
    shape: Vec<usize>,
}

/// Zero-copy read-only view over a BF16 tensor stored inside a memory-mapped safetensors shard.
#[derive(Clone)]
pub struct Bf16Tensor {
    mmap: Arc<Mmap>,
    byte_start: usize,
    byte_len: usize,
    pub shape: Vec<usize>,
}

impl Bf16Tensor {
    /// Raw little-endian BF16 bytes for the entire tensor.
    #[inline]
    pub fn bytes(&self) -> &[u8] {
        &self.mmap[self.byte_start..self.byte_start + self.byte_len]
    }

    /// Raw little-endian BF16 bytes for row `row` of width `cols` elements.
    #[inline]
    pub fn row_bytes(&self, row: usize, cols: usize) -> &[u8] {
        let start = row * cols * 2;
        let end = start + cols * 2;
        assert!(
            end <= self.byte_len,
            "row slice out of bounds: end={end} byte_len={}",
            self.byte_len
        );
        &self.bytes()[start..end]
    }

    /// Raw little-endian BF16 bytes for `elem_count` contiguous elements starting at `elem_offset`.
    #[inline]
    pub fn slice_bytes(&self, elem_offset: usize, elem_count: usize) -> &[u8] {
        let start = elem_offset * 2;
        let end = start + elem_count * 2;
        assert!(
            end <= self.byte_len,
            "tensor slice out of bounds: end={end} byte_len={}",
            self.byte_len
        );
        &self.bytes()[start..end]
    }

    /// Decode the tensor to `f32` elements (intended for small 1D/vector parameters).
    pub fn to_f32_vec(&self) -> Vec<f32> {
        let (chunks, _) = self.bytes().as_chunks::<2>();
        chunks
            .iter()
            .map(|c| f32::from_bits((u16::from_le_bytes(*c) as u32) << 16))
            .collect()
    }
}

/// Zero-copy read-only view over a raw `U8` tensor stored inside a memory-mapped safetensors shard.
#[derive(Clone)]
pub struct RawBytesTensor {
    mmap: Arc<Mmap>,
    byte_start: usize,
    byte_len: usize,
    pub shape: Vec<usize>,
}

impl RawBytesTensor {
    /// Raw bytes for the entire tensor.
    #[inline]
    pub fn bytes(&self) -> &[u8] {
        &self.mmap[self.byte_start..self.byte_start + self.byte_len]
    }

    /// Raw bytes for row `row` of width `row_bytes` bytes.
    #[inline]
    pub fn row_bytes(&self, row: usize, row_bytes: usize) -> &[u8] {
        let start = row * row_bytes;
        let end = start + row_bytes;
        assert!(
            end <= self.byte_len,
            "row slice out of bounds: end={end} byte_len={}",
            self.byte_len
        );
        &self.bytes()[start..end]
    }

    /// Raw bytes for `len` contiguous bytes starting at `byte_offset`.
    #[inline]
    pub fn slice_bytes(&self, byte_offset: usize, len: usize) -> &[u8] {
        let end = byte_offset + len;
        assert!(
            end <= self.byte_len,
            "tensor slice out of bounds: end={end} byte_len={}",
            self.byte_len
        );
        &self.bytes()[byte_offset..end]
    }

    /// Hint to the OS that pages backing this tensor are no longer needed in the page cache.
    #[cfg(target_os = "linux")]
    #[inline]
    pub fn advise_dont_need(&self) {
        // SAFETY: `self.mmap` is a read-only file-backed mapping of immutable model weights;
        // `MADV_DONTNEED` only evicts clean page-cache pages and future reads re-fault identically.
        unsafe {
            let _ = self.mmap.unchecked_advise_range(
                memmap2::UncheckedAdvice::DontNeed,
                self.byte_start,
                self.byte_len,
            );
        }
    }

    #[cfg(not(target_os = "linux"))]
    #[inline]
    pub fn advise_dont_need(&self) {}

    #[cfg(test)]
    pub(crate) fn from_bytes_for_test(bytes: Vec<u8>, shape: Vec<usize>) -> Self {
        let mut anon = MmapOptions::new().len(bytes.len()).map_anon().unwrap();
        anon.copy_from_slice(&bytes);
        let mmap = anon.make_read_only().unwrap();
        let byte_len = bytes.len();
        Self {
            mmap: Arc::new(mmap),
            byte_start: 0,
            byte_len,
            shape,
        }
    }
}

/// Memory-mapped collection of sharded safetensors tensors filtered to what inference needs.
pub struct SafetensorsStore {
    tensors: HashMap<String, TensorEntry>,
}

impl SafetensorsStore {
    /// Memory-map only shards containing tensors for which `filter(tensor_name)` returns true.
    pub fn open(snapshot_dir: &Path, filter: impl Fn(&str) -> bool) -> Result<Self, InferError> {
        let index_path = snapshot_dir.join("model.safetensors.index.json");
        let (shard_files, expected_keys): (Vec<String>, Vec<String>) = if index_path.is_file() {
            let index: SafetensorsIndex =
                serde_json::from_str(&fs::read_to_string(&index_path)?)?;
            let mut shards = BTreeSet::new();
            let mut keys = Vec::new();
            for (name, shard) in index.weight_map {
                if filter(&name) {
                    shards.insert(shard);
                    keys.push(name);
                }
            }
            (shards.into_iter().collect(), keys)
        } else {
            let single_path = snapshot_dir.join("model.safetensors");
            if !single_path.is_file() {
                return Err(InferError::InvalidWeights(format!(
                    "neither model.safetensors.index.json nor model.safetensors found in {}",
                    snapshot_dir.display()
                )));
            }
            (vec!["model.safetensors".to_string()], Vec::new())
        };

        let canon_snapshot = fs::canonicalize(snapshot_dir).map_err(|err| {
            InferError::InvalidWeights(format!(
                "failed to canonicalize snapshot dir {}: {err}",
                snapshot_dir.display()
            ))
        })?;
        let hf_repo_dir = canon_snapshot
            .parent()
            .filter(|p| p.file_name().is_some_and(|n| n == "snapshots"))
            .and_then(Path::parent);
        let hf_blobs_dir = hf_repo_dir
            .and_then(|repo_dir| fs::canonicalize(repo_dir.join("blobs")).ok());
        let hf_hub_blobs_dir = hf_repo_dir
            .and_then(Path::parent)
            .filter(|p| p.file_name().is_some_and(|n| n == "hub"))
            .and_then(|hub_dir| fs::canonicalize(hub_dir.join("blobs")).ok());
        let mut tensors = HashMap::with_capacity(expected_keys.len());

        for shard_name in shard_files {
            let shard_rel = Path::new(&shard_name);
            if shard_name.is_empty()
                || !shard_rel
                    .components()
                    .all(|c| matches!(c, Component::Normal(_)))
            {
                return Err(InferError::InvalidWeights(format!(
                    "invalid safetensors shard path: {shard_name:?}"
                )));
            }
            let shard_path = snapshot_dir.join(shard_rel);
            let canon_shard = fs::canonicalize(&shard_path).map_err(|err| {
                InferError::InvalidWeights(format!(
                    "failed to resolve safetensors shard {}: {err}",
                    shard_path.display()
                ))
            })?;
            let allowed = canon_shard.starts_with(&canon_snapshot)
                || hf_blobs_dir
                    .as_ref()
                    .is_some_and(|blobs| canon_shard.starts_with(blobs))
                || hf_hub_blobs_dir
                    .as_ref()
                    .is_some_and(|blobs| canon_shard.starts_with(blobs));
            if !allowed {
                return Err(InferError::InvalidWeights(format!(
                    "safetensors shard path escapes snapshot dir: {shard_name:?}"
                )));
            }
            let file = File::open(&canon_shard)?;
            // SAFETY: The file is opened read-only and weight shards are immutable model artifacts.
            let mmap = Arc::new(unsafe { MmapOptions::new().map(&file)? });
            if mmap.len() < 8 {
                return Err(InferError::InvalidWeights(format!(
                    "safetensors shard too small: {}",
                    shard_path.display()
                )));
            }
            let hlen = u64::from_le_bytes(mmap[0..8].try_into().unwrap()) as usize;
            let data_base = 8usize.checked_add(hlen).ok_or_else(|| {
                InferError::InvalidWeights(format!("header overflow in {shard_name}"))
            })?;
            if data_base > mmap.len() {
                return Err(InferError::InvalidWeights(format!(
                    "truncated header in {shard_name}: {data_base} > {}",
                    mmap.len()
                )));
            }

            let header: serde_json::Map<String, serde_json::Value> =
                serde_json::from_slice(&mmap[8..data_base])?;

            for (name, val) in header {
                if name == "__metadata__" || !filter(&name) {
                    continue;
                }
                let is_ngram = name.contains("ngram_embedding");
                let meta: RawTensorMeta = serde_json::from_value(val)?;
                let [off0, off1] = meta.data_offsets;
                let byte_start = data_base.checked_add(off0).ok_or_else(|| {
                    InferError::InvalidWeights(format!(
                        "data_offsets start overflow [{off0}, {off1}] for {name} in {shard_name}"
                    ))
                })?;
                let byte_end = data_base.checked_add(off1).ok_or_else(|| {
                    InferError::InvalidWeights(format!(
                        "data_offsets end overflow [{off0}, {off1}] for {name} in {shard_name}"
                    ))
                })?;
                if byte_end < byte_start || byte_end > mmap.len() {
                    return Err(InferError::InvalidWeights(format!(
                        "invalid data_offsets [{off0}, {off1}] for {name} in {shard_name}"
                    )));
                }
                if is_ngram {
                    let _ = mmap.advise_range(Advice::Random, byte_start, byte_end - byte_start);
                }
                tensors.insert(
                    name,
                    TensorEntry {
                        mmap: Arc::clone(&mmap),
                        byte_start,
                        byte_len: byte_end - byte_start,
                        dtype: meta.dtype,
                        shape: meta.shape,
                    },
                );
            }
        }

        for key in expected_keys {
            if !tensors.contains_key(&key) {
                return Err(InferError::InvalidWeights(format!(
                    "tensor {key} listed in weight_map missing from shard header"
                )));
            }
        }

        Ok(Self { tensors })
    }

    /// Return whether `name` is present in this store.
    pub fn contains(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    /// Fetch a raw `U8` tensor and validate its exact shape and byte size.
    pub fn u8_tensor(
        &self,
        name: &str,
        expected_shape: &[usize],
    ) -> Result<RawBytesTensor, InferError> {
        let entry = self.entry(name)?;
        if entry.dtype != "U8" {
            return Err(InferError::InvalidWeights(format!(
                "tensor {name}: expected dtype U8, got {}",
                entry.dtype
            )));
        }
        let expected_bytes = checked_numel(name, expected_shape)?;
        if entry.shape != expected_shape || entry.byte_len != expected_bytes {
            return Err(InferError::ShapeMismatch(format!(
                "tensor {name}: expected shape {expected_shape:?} (bytes {expected_bytes}), got {:?} (bytes {})",
                entry.shape,
                entry.byte_len
            )));
        }
        Ok(RawBytesTensor {
            mmap: Arc::clone(&entry.mmap),
            byte_start: entry.byte_start,
            byte_len: entry.byte_len,
            shape: entry.shape.clone(),
        })
    }

    /// Decode an `I8` tensor and validate its exact shape and byte size.
    pub fn i8_vec(&self, name: &str, expected_shape: &[usize]) -> Result<Vec<i8>, InferError> {
        let entry = self.entry(name)?;
        if entry.dtype != "I8" {
            return Err(InferError::InvalidWeights(format!(
                "tensor {name}: expected dtype I8, got {}",
                entry.dtype
            )));
        }
        let expected_bytes = checked_numel(name, expected_shape)?;
        if entry.shape != expected_shape || entry.byte_len != expected_bytes {
            return Err(InferError::ShapeMismatch(format!(
                "tensor {name}: expected shape {expected_shape:?} (bytes {expected_bytes}), got {:?} (bytes {})",
                entry.shape,
                entry.byte_len
            )));
        }
        let raw = &entry.mmap[entry.byte_start..entry.byte_start + entry.byte_len];
        Ok(raw.iter().map(|&b| b as i8).collect())
    }

    /// Fetch a BF16 tensor and validate its exact shape and byte size.
    pub fn bf16_tensor(
        &self,
        name: &str,
        expected_shape: &[usize],
    ) -> Result<Bf16Tensor, InferError> {
        let entry = self.entry(name)?;
        if entry.shape != expected_shape {
            return Err(InferError::ShapeMismatch(format!(
                "tensor {name}: expected shape {expected_shape:?}, got {:?}",
                entry.shape
            )));
        }
        self.to_bf16(name, entry)
    }

    /// Fetch a 2D BF16 tensor with known column count and return `(tensor, rows)`.
    pub fn bf16_matrix_cols(
        &self,
        name: &str,
        expected_cols: usize,
    ) -> Result<(Bf16Tensor, usize), InferError> {
        let entry = self.entry(name)?;
        if entry.shape.len() != 2 || entry.shape[1] != expected_cols || entry.shape[0] == 0 {
            return Err(InferError::ShapeMismatch(format!(
                "tensor {name}: expected shape [N>0, {expected_cols}], got {:?}",
                entry.shape
            )));
        }
        let rows = entry.shape[0];
        let tensor = self.to_bf16(name, entry)?;
        Ok((tensor, rows))
    }

    /// Decode an I64 1D tensor and validate its exact length.
    pub fn i64_vec(&self, name: &str, expected_len: usize) -> Result<Vec<i64>, InferError> {
        let entry = self.entry(name)?;
        if entry.dtype != "I64" {
            return Err(InferError::InvalidWeights(format!(
                "tensor {name}: expected dtype I64, got {}",
                entry.dtype
            )));
        }
        let expected_bytes = expected_len
            .checked_mul(8)
            .ok_or_else(|| InferError::ShapeMismatch(format!("shape overflow for {name}")))?;
        if entry.shape != [expected_len] || entry.byte_len != expected_bytes {
            return Err(InferError::ShapeMismatch(format!(
                "tensor {name}: expected shape [{expected_len}] (bytes {expected_bytes}), got {:?} (bytes {})",
                entry.shape,
                entry.byte_len
            )));
        }
        let raw = &entry.mmap[entry.byte_start..entry.byte_start + entry.byte_len];
        let (chunks, _) = raw.as_chunks::<8>();
        Ok(chunks
            .iter()
            .map(|c| i64::from_le_bytes(*c))
            .collect())
    }

    fn entry(&self, name: &str) -> Result<&TensorEntry, InferError> {
        self.tensors.get(name).ok_or_else(|| {
            InferError::InvalidWeights(format!("missing required tensor: {name}"))
        })
    }

    fn to_bf16(&self, name: &str, entry: &TensorEntry) -> Result<Bf16Tensor, InferError> {
        if entry.dtype != "BF16" {
            return Err(InferError::InvalidWeights(format!(
                "tensor {name}: expected dtype BF16, got {}",
                entry.dtype
            )));
        }
        let numel = checked_numel(name, &entry.shape)?;
        let expected_bytes = numel
            .checked_mul(2)
            .ok_or_else(|| InferError::ShapeMismatch(format!("shape overflow for {name}")))?;
        if entry.byte_len != expected_bytes {
            return Err(InferError::ShapeMismatch(format!(
                "tensor {name}: expected {expected_bytes} bytes for {:?}, got {}",
                entry.shape,
                entry.byte_len
            )));
        }
        Ok(Bf16Tensor {
            mmap: Arc::clone(&entry.mmap),
            byte_start: entry.byte_start,
            byte_len: entry.byte_len,
            shape: entry.shape.clone(),
        })
    }
}

fn checked_numel(name: &str, shape: &[usize]) -> Result<usize, InferError> {
    shape
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .ok_or_else(|| InferError::ShapeMismatch(format!("shape overflow for {name}")))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write_safetensors(path: &Path, header: serde_json::Value, blobs: &[u8]) {
        let mut hdr_bytes = serde_json::to_vec(&header).unwrap();
        while !hdr_bytes.len().is_multiple_of(8) {
            hdr_bytes.push(b' ');
        }
        let mut file_bytes = Vec::with_capacity(8 + hdr_bytes.len() + blobs.len());
        file_bytes.extend_from_slice(&(hdr_bytes.len() as u64).to_le_bytes());
        file_bytes.extend_from_slice(&hdr_bytes);
        file_bytes.extend_from_slice(blobs);
        fs::write(path, file_bytes).unwrap();
    }

    fn temp_dir(label: &str) -> std::path::PathBuf {
        let mut rnd = [0u8; 4];
        getrandom::fill(&mut rnd).unwrap();
        let dir = std::env::temp_dir().join(format!(
            "droska_st_{label}_{}",
            u32::from_le_bytes(rnd)
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn rejects_shard_path_traversal_and_absolute_paths() {
        for bad_shard in ["../outside.safetensors", "/etc/passwd"] {
            let dir = temp_dir("traversal");
            fs::write(
                dir.join("model.safetensors.index.json"),
                serde_json::json!({
                    "weight_map": { "w": bad_shard }
                })
                .to_string(),
            )
            .unwrap();
            let err = SafetensorsStore::open(&dir, |_| true)
                .err()
                .expect("expected traversal error");
            assert!(
                matches!(err, InferError::InvalidWeights(_)),
                "bad shard {bad_shard:?} got {err:?}"
            );
            let _ = fs::remove_dir_all(&dir);
        }
    }

    #[test]
    fn rejects_overflowing_offsets_reversed_offsets_and_mismatched_bf16_size() {
        let dir = temp_dir("offsets");
        write_safetensors(
            &dir.join("model.safetensors"),
            serde_json::json!({
                "w": {
                    "dtype": "BF16",
                    "shape": [2],
                    "data_offsets": [usize::MAX, usize::MAX]
                }
            }),
            &[],
        );
        assert!(matches!(
            SafetensorsStore::open(&dir, |_| true),
            Err(InferError::InvalidWeights(_))
        ));

        write_safetensors(
            &dir.join("model.safetensors"),
            serde_json::json!({
                "w": {
                    "dtype": "BF16",
                    "shape": [2],
                    "data_offsets": [4, 2]
                }
            }),
            &[0u8; 8],
        );
        assert!(matches!(
            SafetensorsStore::open(&dir, |_| true),
            Err(InferError::InvalidWeights(_))
        ));

        write_safetensors(
            &dir.join("model.safetensors"),
            serde_json::json!({
                "w": {
                    "dtype": "BF16",
                    "shape": [2],
                    "data_offsets": [0, 2]
                }
            }),
            &[0u8; 4],
        );
        let store = SafetensorsStore::open(&dir, |_| true).unwrap();
        assert!(matches!(
            store.bf16_tensor("w", &[2]),
            Err(InferError::ShapeMismatch(_))
        ));

        let _ = fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn allows_hf_blobs_symlink_and_rejects_external_symlink() {
        use std::os::unix::fs::symlink;

        let hub_root = temp_dir("hf_symlink");
        let hub = hub_root.join("hub");
        let root = hub.join("models--org--model");
        let blobs = root.join("blobs");
        let hub_blobs = hub.join("blobs").join("8c");
        let snapshot = root.join("snapshots").join("rev1");
        let outside = temp_dir("hf_outside");
        fs::create_dir_all(&blobs).unwrap();
        fs::create_dir_all(&hub_blobs).unwrap();
        fs::create_dir_all(&snapshot).unwrap();

        let blob_path = blobs.join("deadbeef");
        write_safetensors(
            &blob_path,
            serde_json::json!({
                "w": {
                    "dtype": "U8",
                    "shape": [4],
                    "data_offsets": [0, 4]
                }
            }),
            &[1u8, 2, 3, 4],
        );
        symlink("../../blobs/deadbeef", snapshot.join("model-00001.safetensors")).unwrap();
        fs::write(
            snapshot.join("model.safetensors.index.json"),
            serde_json::json!({
                "weight_map": { "w": "model-00001.safetensors" }
            })
            .to_string(),
        )
        .unwrap();

        let store = SafetensorsStore::open(&snapshot, |_| true).unwrap();
        assert!(store.contains("w"));
        assert_eq!(store.u8_tensor("w", &[4]).unwrap().bytes(), &[1, 2, 3, 4]);

        // Also allow HF Hub shared blobs layout (`hub/models--*/blobs/* -> ../../blobs/*`).
        let shared_blob = hub_blobs.join("cafebabe");
        write_safetensors(
            &shared_blob,
            serde_json::json!({
                "w": {
                    "dtype": "U8",
                    "shape": [4],
                    "data_offsets": [0, 4]
                }
            }),
            &[9u8, 8, 7, 6],
        );
        fs::remove_file(&blob_path).unwrap();
        symlink("../../blobs/8c/cafebabe", &blob_path).unwrap();
        let store_hub = SafetensorsStore::open(&snapshot, |_| true).unwrap();
        assert_eq!(store_hub.u8_tensor("w", &[4]).unwrap().bytes(), &[9, 8, 7, 6]);

        let ext_file = outside.join("ext.safetensors");
        write_safetensors(
            &ext_file,
            serde_json::json!({
                "w": {
                    "dtype": "U8",
                    "shape": [4],
                    "data_offsets": [0, 4]
                }
            }),
            &[5u8, 6, 7, 8],
        );
        fs::remove_file(snapshot.join("model-00001.safetensors")).unwrap();
        symlink(&ext_file, snapshot.join("model-00001.safetensors")).unwrap();
        assert!(matches!(
            SafetensorsStore::open(&snapshot, |_| true),
            Err(InferError::InvalidWeights(_))
        ));

        let _ = fs::remove_dir_all(&hub_root);
        let _ = fs::remove_dir_all(&outside);
    }
}
