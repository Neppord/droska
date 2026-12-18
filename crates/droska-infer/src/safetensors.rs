use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs::{self, File};
use std::path::Path;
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

    /// Advise the OS to asynchronously read ahead `elem_count` elements starting at `elem_offset`.
    #[inline]
    pub fn advise_willneed(&self, elem_offset: usize, elem_count: usize) {
        let start = self.byte_start + elem_offset * 2;
        let len = elem_count * 2;
        let _ = self.mmap.advise_range(Advice::WillNeed, start, len);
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

        let mut tensors = HashMap::with_capacity(expected_keys.len());

        for shard_name in shard_files {
            let shard_path = snapshot_dir.join(&shard_name);
            let file = File::open(&shard_path)?;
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
                let byte_start = data_base + off0;
                let byte_end = data_base + off1;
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
        if entry.shape != [expected_len] || entry.byte_len != expected_len * 8 {
            return Err(InferError::ShapeMismatch(format!(
                "tensor {name}: expected shape [{expected_len}] (bytes {}), got {:?} (bytes {})",
                expected_len * 8,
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
        let numel = entry
            .shape
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d))
            .ok_or_else(|| InferError::ShapeMismatch(format!("shape overflow for {name}")))?;
        if entry.byte_len != numel * 2 {
            return Err(InferError::ShapeMismatch(format!(
                "tensor {name}: expected {} bytes for {:?}, got {}",
                numel * 2,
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
