//! Versioned, fingerprinted, 64-byte-aligned read-only `.w8_r16` sidecar format.
//!
//! Persists the exact `W8R16Buf` layout (`32x64` VNNI unsigned-byte blocks + BF16 scales)
//! alongside the source safetensors shard fingerprints so warm W8 loads memory-map clean
//! reclaimable file-backed page cache directly with zero repack and zero anonymous heap copy.

use std::collections::{HashMap, HashSet};
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

#[cfg(target_os = "linux")]
use memmap2::Advice;
use memmap2::{Mmap, MmapOptions};

use crate::error::InferError;
use crate::quant::{
    FWHT_W8_RC_ALIGNMENT, FWHT_W8_RC_K_STEP, FwhtW8RcVnniBuf, W8_BLOCK_BYTES, W8_GROUP,
    W8R16_ALIGNMENT, W8R16_BLOCK_BYTES, W8R16Buf, fwht_w8_rc_vnni_byte_len,
    pack_fwht_w8_rc_groups_into, pack_w8r16_groups_into, w8r16_byte_len,
};
#[cfg(test)]
use crate::safetensors::SourceShardFingerprint;
use crate::safetensors::{SafetensorsStore, W8SourceManifest};

/// Sidecar filename stored inside a W8 checkpoint directory.
pub const W8R16_SIDECAR_FILENAME: &str = "model.w8_r16";
/// Sidecar filename stored inside a `fwht_w8_rc` checkpoint directory.
pub const FWHT_W8_RC_SIDECAR_FILENAME: &str = "model.w8_rc";

const SIDECAR_MAGIC: [u8; 8] = *b"DRSKW8R1";
const SIDECAR_FOOTER_MAGIC: [u8; 8] = *b"W8R1END\0";
const RC_SIDECAR_MAGIC: [u8; 8] = *b"DRSKW8RC";
const RC_SIDECAR_FOOTER_MAGIC: [u8; 8] = *b"W8RCEND\0";
const SIDECAR_FORMAT_VERSION: u32 = 1;
const W8R16_LAYOUT_VERSION: u32 = 1;
const W8RC_LAYOUT_VERSION: u32 = 1;
const W8R16_ROW_GROUP: u32 = 32;
const HEADER_LEN: usize = 64;
const FOOTER_LEN: usize = 24;
const DATA_START_ALIGNMENT: u64 = 4096;
const MAX_METADATA_BYTES: u64 = 64 * 1024 * 1024;
const MAX_SCRATCH_BYTES: usize = 32 * 1024 * 1024;

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

const CRC64_XZ_POLY: u64 = 0xC96C_5795_D787_0F42;

const fn build_crc64_table() -> [u64; 256] {
    let mut table = [0u64; 256];
    let mut i = 0usize;
    while i < 256 {
        let mut crc = i as u64;
        let mut bit = 0usize;
        while bit < 8 {
            if (crc & 1) != 0 {
                crc = (crc >> 1) ^ CRC64_XZ_POLY;
            } else {
                crc >>= 1;
            }
            bit += 1;
        }
        table[i] = crc;
        i += 1;
    }
    table
}

const CRC64_TABLE: [u64; 256] = build_crc64_table();

fn crc64_xz(parts: &[&[u8]]) -> u64 {
    let mut crc = !0u64;
    for part in parts {
        for &b in *part {
            let idx = ((crc as u8) ^ b) as usize;
            crc = CRC64_TABLE[idx] ^ (crc >> 8);
        }
    }
    !crc
}

#[inline]
fn align_up_u64(val: u64, align: u64) -> Option<u64> {
    debug_assert!(align.is_power_of_two());
    let mask = align - 1;
    val.checked_add(mask).map(|v| v & !mask)
}

#[derive(Clone, Copy)]
struct SidecarTensorEntry {
    num_experts: usize,
    rows: usize,
    cols: usize,
    offset: usize,
    packed_len: usize,
}

/// Verified, memory-mapped read-only `.w8_r16` sidecar file providing zero-copy `W8R16Buf` views.
pub struct W8R16Sidecar {
    mmap: Arc<Mmap>,
    entries: HashMap<String, SidecarTensorEntry>,
}

struct TempFileGuard {
    path: Option<PathBuf>,
}

impl TempFileGuard {
    fn new(path: PathBuf) -> Self {
        Self { path: Some(path) }
    }

    fn disarm(&mut self) {
        self.path = None;
    }
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        if let Some(path) = self.path.take() {
            let _ = fs::remove_file(path);
        }
    }
}

struct BuildTensorPlan {
    name: String,
    shard_idx: usize,
    byte_start: u64,
    expected_shape: Vec<usize>,
    num_experts: usize,
    rows: usize,
    cols: usize,
    group_bytes: usize,
    total_groups: usize,
    packed_len: usize,
    offset: u64,
    next_pad: usize,
}

struct MetaCursor<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> MetaCursor<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    fn read_exact<const N: usize>(&mut self) -> Option<[u8; N]> {
        let end = self.pos.checked_add(N)?;
        if end > self.bytes.len() {
            return None;
        }
        let mut out = [0u8; N];
        out.copy_from_slice(&self.bytes[self.pos..end]);
        self.pos = end;
        Some(out)
    }

    fn read_u32(&mut self) -> Option<u32> {
        Some(u32::from_le_bytes(self.read_exact::<4>()?))
    }

    fn read_u64(&mut self) -> Option<u64> {
        Some(u64::from_le_bytes(self.read_exact::<8>()?))
    }

    fn read_i64(&mut self) -> Option<i64> {
        Some(i64::from_le_bytes(self.read_exact::<8>()?))
    }

    fn read_string(&mut self) -> Option<String> {
        let len = usize::try_from(self.read_u32()?).ok()?;
        let end = self.pos.checked_add(len)?;
        if end > self.bytes.len() {
            return None;
        }
        let s = std::str::from_utf8(&self.bytes[self.pos..end]).ok()?;
        self.pos = end;
        Some(s.to_owned())
    }

    fn is_eof(&self) -> bool {
        self.pos == self.bytes.len()
    }
}

fn push_string(buf: &mut Vec<u8>, s: &str) -> Result<(), InferError> {
    let len = u32::try_from(s.len())
        .map_err(|_| InferError::InvalidWeights(format!("sidecar string too long: {}", s.len())))?;
    buf.extend_from_slice(&len.to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
    Ok(())
}

fn create_temp_sidecar_file(
    snapshot_dir: &Path,
    filename: &str,
) -> Result<Option<(File, PathBuf)>, InferError> {
    let pid = std::process::id();
    for attempt in 0..16u32 {
        let name = if attempt == 0 {
            format!("{filename}.tmp.{pid}")
        } else {
            let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
            let mut rnd = [0u8; 4];
            let _ = getrandom::fill(&mut rnd);
            format!(
                "{filename}.tmp.{pid}.{seq}.{:08x}",
                u32::from_le_bytes(rnd)
            )
        };
        let tmp_path = snapshot_dir.join(name);
        match OpenOptions::new().write(true).create_new(true).open(&tmp_path) {
            Ok(file) => return Ok(Some((file, tmp_path))),
            Err(err)
                if matches!(
                    err.kind(),
                    io::ErrorKind::PermissionDenied | io::ErrorKind::ReadOnlyFilesystem
                ) =>
            {
                return Ok(None);
            }
            Err(err) if err.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(err) => return Err(InferError::Io(err)),
        }
    }
    Ok(None)
}

impl W8R16Sidecar {
    /// Return whether `name` is stored in this sidecar.
    #[inline]
    pub fn contains(&self, name: &str) -> bool {
        self.entries.contains_key(name)
    }

    /// Return a zero-copy `W8R16Buf` view for `name`, validating its exact dimensions.
    pub fn w8r16_buf(
        &self,
        name: &str,
        num_experts: usize,
        rows: usize,
        cols: usize,
    ) -> Result<W8R16Buf, InferError> {
        let entry = self.entries.get(name).ok_or_else(|| {
            InferError::InvalidWeights(format!("missing tensor {name} in {W8R16_SIDECAR_FILENAME}"))
        })?;
        if entry.num_experts != num_experts || entry.rows != rows || entry.cols != cols {
            return Err(InferError::ShapeMismatch(format!(
                "sidecar tensor {name}: expected [{num_experts}, {rows}, {cols}], got [{}, {}, {}]",
                entry.num_experts, entry.rows, entry.cols
            )));
        }
        let buf = W8R16Buf::from_mmap(
            Arc::clone(&self.mmap),
            entry.offset,
            num_experts,
            rows,
            cols,
        );
        debug_assert_eq!(buf.byte_len(), entry.packed_len);
        Ok(buf)
    }

    /// Open and strictly validate `<snapshot_dir>/model.w8_r16` against `manifest`.
    ///
    /// Returns `Ok(None)` when the sidecar is absent, unreadable, corrupted, truncated,
    /// version-mismatched, or stale relative to `manifest`.
    pub fn open_verified(
        snapshot_dir: &Path,
        manifest: &W8SourceManifest,
    ) -> Result<Option<Self>, InferError> {
        let sidecar_path = snapshot_dir.join(W8R16_SIDECAR_FILENAME);
        let Ok(mut file) = File::open(&sidecar_path) else {
            return Ok(None);
        };
        let Ok(meta) = file.metadata() else {
            return Ok(None);
        };
        if !meta.is_file() {
            return Ok(None);
        }
        let actual_file_len = meta.len();
        if actual_file_len < (HEADER_LEN + FOOTER_LEN) as u64 {
            return Ok(None);
        }

        let mut hdr = [0u8; HEADER_LEN];
        if file.read_exact(&mut hdr).is_err() {
            return Ok(None);
        }
        if hdr[0..8] != SIDECAR_MAGIC {
            return Ok(None);
        }
        let format_version = u32::from_le_bytes(hdr[8..12].try_into().unwrap());
        let layout_version = u32::from_le_bytes(hdr[12..16].try_into().unwrap());
        let w8_group = u32::from_le_bytes(hdr[16..20].try_into().unwrap());
        let row_group = u32::from_le_bytes(hdr[20..24].try_into().unwrap());
        let block_bytes = u32::from_le_bytes(hdr[24..28].try_into().unwrap());
        let alignment = u32::from_le_bytes(hdr[28..32].try_into().unwrap());
        let data_offset = u64::from_le_bytes(hdr[32..40].try_into().unwrap());
        let total_file_len = u64::from_le_bytes(hdr[40..48].try_into().unwrap());
        let metadata_len = u64::from_le_bytes(hdr[48..56].try_into().unwrap());
        let header_crc64 = u64::from_le_bytes(hdr[56..64].try_into().unwrap());

        if format_version != SIDECAR_FORMAT_VERSION
            || layout_version != W8R16_LAYOUT_VERSION
            || w8_group != W8_GROUP as u32
            || row_group != W8R16_ROW_GROUP
            || block_bytes != W8R16_BLOCK_BYTES as u32
            || alignment != W8R16_ALIGNMENT as u32
        {
            return Ok(None);
        }
        if total_file_len != actual_file_len || metadata_len > MAX_METADATA_BYTES {
            return Ok(None);
        }
        let Some(meta_end) = (HEADER_LEN as u64).checked_add(metadata_len) else {
            return Ok(None);
        };
        let footer_offset = total_file_len - FOOTER_LEN as u64;
        if !data_offset.is_multiple_of(DATA_START_ALIGNMENT)
            || data_offset < meta_end
            || data_offset > footer_offset
        {
            return Ok(None);
        }
        let Ok(meta_len_usize) = usize::try_from(metadata_len) else {
            return Ok(None);
        };

        let mut metadata = vec![0u8; meta_len_usize];
        if file.read_exact(&mut metadata).is_err() {
            return Ok(None);
        }
        let computed_crc = crc64_xz(&[&hdr[0..56], &metadata]);
        if computed_crc != header_crc64 {
            return Ok(None);
        }

        if file.seek(SeekFrom::Start(footer_offset)).is_err() {
            return Ok(None);
        }
        let mut footer = [0u8; FOOTER_LEN];
        if file.read_exact(&mut footer).is_err() {
            return Ok(None);
        }
        if footer[0..8] != SIDECAR_FOOTER_MAGIC {
            return Ok(None);
        }
        let footer_crc = u64::from_le_bytes(footer[8..16].try_into().unwrap());
        let footer_total_len = u64::from_le_bytes(footer[16..24].try_into().unwrap());
        if footer_crc != header_crc64 || footer_total_len != total_file_len {
            return Ok(None);
        }

        let mut cur = MetaCursor::new(&metadata);
        let Some(num_shards) = cur.read_u32() else {
            return Ok(None);
        };
        if num_shards as usize != manifest.source_shards.len() {
            return Ok(None);
        }
        for expected in &manifest.source_shards {
            let Some(filename) = cur.read_string() else {
                return Ok(None);
            };
            let Some(len) = cur.read_u64() else {
                return Ok(None);
            };
            let Some(mtime_sec) = cur.read_i64() else {
                return Ok(None);
            };
            let Some(mtime_nsec) = cur.read_u32() else {
                return Ok(None);
            };
            if filename != expected.filename
                || len != expected.len
                || mtime_sec != expected.mtime_sec
                || mtime_nsec != expected.mtime_nsec
            {
                return Ok(None);
            }
        }

        let Some(num_tensors) = cur.read_u32() else {
            return Ok(None);
        };
        if num_tensors as usize != manifest.w8_tensor_names.len() {
            return Ok(None);
        }

        let expected_names: HashSet<&str> = manifest
            .w8_tensor_names
            .iter()
            .map(String::as_str)
            .collect();
        let mut entries = HashMap::with_capacity(num_tensors as usize);
        let mut min_next_offset = data_offset;
        for _ in 0..num_tensors {
            let Some(name) = cur.read_string() else {
                return Ok(None);
            };
            let Some(num_experts_u64) = cur.read_u64() else {
                return Ok(None);
            };
            let Some(rows_u64) = cur.read_u64() else {
                return Ok(None);
            };
            let Some(cols_u64) = cur.read_u64() else {
                return Ok(None);
            };
            let Some(packed_len_u64) = cur.read_u64() else {
                return Ok(None);
            };
            let Some(offset_u64) = cur.read_u64() else {
                return Ok(None);
            };
            let Some(entry_align) = cur.read_u32() else {
                return Ok(None);
            };
            if entry_align != W8R16_ALIGNMENT as u32 {
                return Ok(None);
            }
            if !expected_names.contains(name.as_str()) {
                return Ok(None);
            }
            let Ok(num_experts) = usize::try_from(num_experts_u64) else {
                return Ok(None);
            };
            let Ok(rows) = usize::try_from(rows_u64) else {
                return Ok(None);
            };
            let Ok(cols) = usize::try_from(cols_u64) else {
                return Ok(None);
            };
            let Ok(packed_len) = usize::try_from(packed_len_u64) else {
                return Ok(None);
            };
            let Ok(offset) = usize::try_from(offset_u64) else {
                return Ok(None);
            };
            if num_experts == 0 || rows == 0 || cols == 0 || !cols.is_multiple_of(W8_GROUP) {
                return Ok(None);
            }
            if w8r16_byte_len(num_experts, rows, cols) != Some(packed_len) {
                return Ok(None);
            }
            if !offset_u64.is_multiple_of(W8R16_ALIGNMENT as u64) || offset_u64 < min_next_offset {
                return Ok(None);
            }
            let Some(blob_end) = offset_u64.checked_add(packed_len_u64) else {
                return Ok(None);
            };
            if blob_end > footer_offset {
                return Ok(None);
            }
            min_next_offset = blob_end;
            let inserted = entries.insert(
                name,
                SidecarTensorEntry {
                    num_experts,
                    rows,
                    cols,
                    offset,
                    packed_len,
                },
            );
            if inserted.is_some() {
                return Ok(None);
            }
        }
        if !cur.is_eof() || entries.len() != manifest.w8_tensor_names.len() {
            return Ok(None);
        }

        // SAFETY: The sidecar is opened read-only and is published exclusively via atomic rename
        // of a newly created immutable file (never mutated in place).
        let mmap = unsafe { MmapOptions::new().map(&file)? };
        if mmap.len() as u64 != total_file_len {
            return Ok(None);
        }
        #[cfg(target_os = "linux")]
        let _ = mmap.advise(Advice::HugePage);

        Ok(Some(Self {
            mmap: Arc::new(mmap),
            entries,
        }))
    }

    /// Stream-repack all `.w8_g64` tensors in `manifest` from `store` into an atomic sidecar
    /// file (`model.w8_r16.tmp.<pid>` -> `sync_all` -> `rename`), evict finished source W8
    /// shards from the Linux page cache, and mmap the published file read-only.
    ///
    /// Returns `Ok(None)` without mutating `store` when `snapshot_dir` is not writable or when
    /// any `.w8_g64` entry has unexpected dtype/shape (letting the caller fall back to the
    /// standard in-memory path and surface normal validation errors).
    pub fn try_build_from_store(
        snapshot_dir: &Path,
        manifest: &W8SourceManifest,
        store: &mut SafetensorsStore,
    ) -> Result<Option<Self>, InferError> {
        Self::try_build_from_store_with_scratch_cap(snapshot_dir, manifest, store, MAX_SCRATCH_BYTES)
    }

    fn try_build_from_store_with_scratch_cap(
        snapshot_dir: &Path,
        manifest: &W8SourceManifest,
        store: &mut SafetensorsStore,
        max_scratch_bytes: usize,
    ) -> Result<Option<Self>, InferError> {
        if manifest.w8_tensor_names.is_empty() {
            return Ok(None);
        }

        let mut plan = Vec::with_capacity(manifest.w8_tensor_names.len());
        for name in &manifest.w8_tensor_names {
            let Some(info) = store.mmap_tensor_info(name) else {
                return Ok(None);
            };
            if info.dtype != "U8" {
                return Ok(None);
            }
            let (num_experts, rows, rb) = match info.shape {
                [r, rb] => (1usize, *r, *rb),
                [ne, r, rb] => (*ne, *r, *rb),
                _ => return Ok(None),
            };
            if num_experts == 0 || rows == 0 || rb == 0 || !rb.is_multiple_of(W8_BLOCK_BYTES) {
                return Ok(None);
            }
            let Some(expected_raw_bytes) = num_experts
                .checked_mul(rows)
                .and_then(|v| v.checked_mul(rb))
            else {
                return Ok(None);
            };
            if info.byte_len != expected_raw_bytes {
                return Ok(None);
            }
            let ng = rb / W8_BLOCK_BYTES;
            let Some(cols) = ng.checked_mul(W8_GROUP) else {
                return Ok(None);
            };
            let n_rg = rows.div_ceil(32);
            let Some(total_groups) = num_experts.checked_mul(n_rg) else {
                return Ok(None);
            };
            let Some(group_bytes) = ng.checked_mul(W8R16_BLOCK_BYTES) else {
                return Ok(None);
            };
            let Some(packed_len) = w8r16_byte_len(num_experts, rows, cols) else {
                return Ok(None);
            };
            plan.push(BuildTensorPlan {
                name: name.clone(),
                shard_idx: info.shard_idx,
                byte_start: info.byte_start,
                expected_shape: info.shape.to_vec(),
                num_experts,
                rows,
                cols,
                group_bytes,
                total_groups,
                packed_len,
                offset: 0,
                next_pad: 0,
            });
        }

        // Read every source shard strictly sequentially from start to finish.
        plan.sort_by(|a, b| {
            a.shard_idx
                .cmp(&b.shard_idx)
                .then_with(|| a.byte_start.cmp(&b.byte_start))
                .then_with(|| a.name.cmp(&b.name))
        });

        let Some((mut file, tmp_path)) =
            create_temp_sidecar_file(snapshot_dir, W8R16_SIDECAR_FILENAME)?
        else {
            return Ok(None);
        };
        let mut guard = TempFileGuard::new(tmp_path.clone());

        let shard_table_bytes: usize = 4usize
            + manifest
                .source_shards
                .iter()
                .map(|s| 4 + s.filename.len() + 8 + 8 + 4)
                .sum::<usize>();
        let tensor_dir_bytes: usize = 4usize
            + plan
                .iter()
                .map(|t| 4 + t.name.len() + 8 * 5 + 4)
                .sum::<usize>();
        let metadata_len = shard_table_bytes + tensor_dir_bytes;
        let data_offset = align_up_u64((HEADER_LEN + metadata_len) as u64, DATA_START_ALIGNMENT)
            .ok_or_else(|| InferError::InvalidWeights("w8_r16 sidecar header overflow".into()))?;

        let mut cursor = data_offset;
        for spec in &mut plan {
            spec.offset = cursor;
            let blob_end = cursor
                .checked_add(spec.packed_len as u64)
                .ok_or_else(|| InferError::InvalidWeights("w8_r16 sidecar size overflow".into()))?;
            let aligned_end = align_up_u64(blob_end, W8R16_ALIGNMENT as u64)
                .ok_or_else(|| InferError::InvalidWeights("w8_r16 sidecar align overflow".into()))?;
            spec.next_pad = (aligned_end - blob_end) as usize;
            cursor = aligned_end;
        }
        let footer_offset = cursor;
        let total_file_len = footer_offset
            .checked_add(FOOTER_LEN as u64)
            .ok_or_else(|| InferError::InvalidWeights("w8_r16 sidecar footer overflow".into()))?;

        let mut metadata = Vec::with_capacity(metadata_len);
        let num_shards_u32 = u32::try_from(manifest.source_shards.len())
            .map_err(|_| InferError::InvalidWeights("too many source shards for sidecar".into()))?;
        metadata.extend_from_slice(&num_shards_u32.to_le_bytes());
        for shard in &manifest.source_shards {
            push_string(&mut metadata, &shard.filename)?;
            metadata.extend_from_slice(&shard.len.to_le_bytes());
            metadata.extend_from_slice(&shard.mtime_sec.to_le_bytes());
            metadata.extend_from_slice(&shard.mtime_nsec.to_le_bytes());
        }
        let num_tensors_u32 = u32::try_from(plan.len())
            .map_err(|_| InferError::InvalidWeights("too many W8 tensors for sidecar".into()))?;
        metadata.extend_from_slice(&num_tensors_u32.to_le_bytes());
        for spec in &plan {
            push_string(&mut metadata, &spec.name)?;
            metadata.extend_from_slice(&(spec.num_experts as u64).to_le_bytes());
            metadata.extend_from_slice(&(spec.rows as u64).to_le_bytes());
            metadata.extend_from_slice(&(spec.cols as u64).to_le_bytes());
            metadata.extend_from_slice(&(spec.packed_len as u64).to_le_bytes());
            metadata.extend_from_slice(&spec.offset.to_le_bytes());
            metadata.extend_from_slice(&(W8R16_ALIGNMENT as u32).to_le_bytes());
        }
        assert_eq!(metadata.len(), metadata_len);

        let mut hdr = [0u8; HEADER_LEN];
        hdr[0..8].copy_from_slice(&SIDECAR_MAGIC);
        hdr[8..12].copy_from_slice(&SIDECAR_FORMAT_VERSION.to_le_bytes());
        hdr[12..16].copy_from_slice(&W8R16_LAYOUT_VERSION.to_le_bytes());
        hdr[16..20].copy_from_slice(&(W8_GROUP as u32).to_le_bytes());
        hdr[20..24].copy_from_slice(&W8R16_ROW_GROUP.to_le_bytes());
        hdr[24..28].copy_from_slice(&(W8R16_BLOCK_BYTES as u32).to_le_bytes());
        hdr[28..32].copy_from_slice(&(W8R16_ALIGNMENT as u32).to_le_bytes());
        hdr[32..40].copy_from_slice(&data_offset.to_le_bytes());
        hdr[40..48].copy_from_slice(&total_file_len.to_le_bytes());
        hdr[48..56].copy_from_slice(&(metadata_len as u64).to_le_bytes());
        let header_crc64 = crc64_xz(&[&hdr[0..56], &metadata]);
        hdr[56..64].copy_from_slice(&header_crc64.to_le_bytes());

        let pad_len = (data_offset as usize) - (HEADER_LEN + metadata_len);
        let mut head_block = Vec::with_capacity(data_offset as usize);
        head_block.extend_from_slice(&hdr);
        head_block.extend_from_slice(&metadata);
        head_block.resize(HEADER_LEN + metadata_len + pad_len, 0u8);
        file.write_all(&head_block)?;
        drop(head_block);
        drop(metadata);

        // Single reusable 64B-aligned anonymous scratch buffer (`<= 32 MiB`) avoids a 34 GiB
        // anonymous RAM spike during cold sidecar generation.
        let max_tensor_bytes = plan.iter().map(|t| t.packed_len).max().unwrap_or(1);
        let max_group_bytes = plan.iter().map(|t| t.group_bytes).max().unwrap_or(1);
        let scratch_len = max_tensor_bytes.min(max_scratch_bytes).max(max_group_bytes);
        let mut scratch = MmapOptions::new().len(scratch_len).map_anon()?;
        let zero_pad = [0u8; W8R16_ALIGNMENT];

        for spec in &plan {
            let raw = store.take_u8_tensor(&spec.name, &spec.expected_shape)?;
            raw.advise_sequential();
            raw.advise_will_need();
            let raw_bytes = raw.bytes();
            let groups_per_chunk = (scratch.len() / spec.group_bytes).max(1);
            let mut gi_start = 0usize;
            while gi_start < spec.total_groups {
                let gi_count = (spec.total_groups - gi_start).min(groups_per_chunk);
                let chunk_bytes = gi_count * spec.group_bytes;
                pack_w8r16_groups_into(
                    raw_bytes,
                    spec.num_experts,
                    spec.rows,
                    spec.cols,
                    gi_start,
                    gi_count,
                    &mut scratch[..chunk_bytes],
                );
                file.write_all(&scratch[..chunk_bytes])?;
                gi_start += gi_count;
            }
            if spec.next_pad > 0 {
                file.write_all(&zero_pad[..spec.next_pad])?;
            }
            raw.advise_dont_need();
            drop(raw);
        }
        store.evict_finished_w8_shards();
        drop(scratch);

        let mut footer = [0u8; FOOTER_LEN];
        footer[0..8].copy_from_slice(&SIDECAR_FOOTER_MAGIC);
        footer[8..16].copy_from_slice(&header_crc64.to_le_bytes());
        footer[16..24].copy_from_slice(&total_file_len.to_le_bytes());
        file.write_all(&footer)?;
        file.sync_all()?;
        drop(file);

        let final_path = snapshot_dir.join(W8R16_SIDECAR_FILENAME);
        fs::rename(&tmp_path, &final_path)?;
        guard.disarm();

        let sidecar = Self::open_verified(snapshot_dir, manifest)?.ok_or_else(|| {
            InferError::InvalidWeights(format!(
                "source shards changed while building {W8R16_SIDECAR_FILENAME}"
            ))
        })?;
        Ok(Some(sidecar))
    }

    #[cfg(test)]
    pub(crate) fn shard_fingerprints_match(
        snapshot_dir: &Path,
        expected: &[SourceShardFingerprint],
    ) -> bool {
        let Ok(mut file) = File::open(snapshot_dir.join(W8R16_SIDECAR_FILENAME)) else {
            return false;
        };
        let mut hdr = [0u8; HEADER_LEN];
        if file.read_exact(&mut hdr).is_err() {
            return false;
        }
        let meta_len = u64::from_le_bytes(hdr[48..56].try_into().unwrap()) as usize;
        let mut metadata = vec![0u8; meta_len];
        if file.read_exact(&mut metadata).is_err() {
            return false;
        }
        let mut cur = MetaCursor::new(&metadata);
        let Some(n) = cur.read_u32() else {
            return false;
        };
        if n as usize != expected.len() {
            return false;
        }
        for s in expected {
            let (Some(name), Some(len), Some(sec), Some(nsec)) =
                (cur.read_string(), cur.read_u64(), cur.read_i64(), cur.read_u32())
            else {
                return false;
            };
            if name != s.filename || len != s.len || sec != s.mtime_sec || nsec != s.mtime_nsec {
                return false;
            }
        }
        true
    }
}

/// Verified, memory-mapped read-only `.w8_rc` sidecar file providing zero-copy
/// `FwhtW8RcVnniBuf` views (`32 x K` unsigned-byte VNNI strips, zero interleaved scales).
pub struct FwhtW8RcSidecar {
    mmap: Arc<Mmap>,
    entries: HashMap<String, SidecarTensorEntry>,
}

impl FwhtW8RcSidecar {
    #[inline]
    pub fn contains(&self, name: &str) -> bool {
        self.entries.contains_key(name)
    }

    /// Return a zero-copy `FwhtW8RcVnniBuf` view for `name`, validating its exact dimensions.
    pub fn vnni_buf(
        &self,
        name: &str,
        num_experts: usize,
        rows: usize,
        cols: usize,
    ) -> Result<FwhtW8RcVnniBuf, InferError> {
        let entry = self.entries.get(name).ok_or_else(|| {
            InferError::InvalidWeights(format!(
                "missing tensor {name} in {FWHT_W8_RC_SIDECAR_FILENAME}"
            ))
        })?;
        if entry.num_experts != num_experts || entry.rows != rows || entry.cols != cols {
            return Err(InferError::ShapeMismatch(format!(
                "sidecar tensor {name}: expected [{num_experts}, {rows}, {cols}], got [{}, {}, {}]",
                entry.num_experts, entry.rows, entry.cols
            )));
        }
        let buf = FwhtW8RcVnniBuf::from_mmap(
            Arc::clone(&self.mmap),
            entry.offset,
            num_experts,
            rows,
            cols,
        );
        debug_assert_eq!(buf.byte_len(), entry.packed_len);
        Ok(buf)
    }

    /// Open and strictly validate `<snapshot_dir>/model.w8_rc` against `manifest`.
    pub fn open_verified(
        snapshot_dir: &Path,
        manifest: &W8SourceManifest,
    ) -> Result<Option<Self>, InferError> {
        let sidecar_path = snapshot_dir.join(FWHT_W8_RC_SIDECAR_FILENAME);
        let Ok(mut file) = File::open(&sidecar_path) else {
            return Ok(None);
        };
        let Ok(meta) = file.metadata() else {
            return Ok(None);
        };
        if !meta.is_file() {
            return Ok(None);
        }
        let actual_file_len = meta.len();
        if actual_file_len < (HEADER_LEN + FOOTER_LEN) as u64 {
            return Ok(None);
        }

        let mut hdr = [0u8; HEADER_LEN];
        if file.read_exact(&mut hdr).is_err() {
            return Ok(None);
        }
        if hdr[0..8] != RC_SIDECAR_MAGIC {
            return Ok(None);
        }
        let format_version = u32::from_le_bytes(hdr[8..12].try_into().unwrap());
        let layout_version = u32::from_le_bytes(hdr[12..16].try_into().unwrap());
        let k_step = u32::from_le_bytes(hdr[16..20].try_into().unwrap());
        let row_group = u32::from_le_bytes(hdr[20..24].try_into().unwrap());
        let reserved = u32::from_le_bytes(hdr[24..28].try_into().unwrap());
        let alignment = u32::from_le_bytes(hdr[28..32].try_into().unwrap());
        let data_offset = u64::from_le_bytes(hdr[32..40].try_into().unwrap());
        let total_file_len = u64::from_le_bytes(hdr[40..48].try_into().unwrap());
        let metadata_len = u64::from_le_bytes(hdr[48..56].try_into().unwrap());
        let header_crc64 = u64::from_le_bytes(hdr[56..64].try_into().unwrap());

        if format_version != SIDECAR_FORMAT_VERSION
            || layout_version != W8RC_LAYOUT_VERSION
            || k_step != FWHT_W8_RC_K_STEP as u32
            || row_group != W8R16_ROW_GROUP
            || reserved != 0
            || alignment != FWHT_W8_RC_ALIGNMENT as u32
        {
            return Ok(None);
        }
        if total_file_len != actual_file_len || metadata_len > MAX_METADATA_BYTES {
            return Ok(None);
        }
        let Some(meta_end) = (HEADER_LEN as u64).checked_add(metadata_len) else {
            return Ok(None);
        };
        let footer_offset = total_file_len - FOOTER_LEN as u64;
        if !data_offset.is_multiple_of(DATA_START_ALIGNMENT)
            || data_offset < meta_end
            || data_offset > footer_offset
        {
            return Ok(None);
        }
        let Ok(meta_len_usize) = usize::try_from(metadata_len) else {
            return Ok(None);
        };
        let mut metadata = vec![0u8; meta_len_usize];
        if file.read_exact(&mut metadata).is_err() {
            return Ok(None);
        }
        if crc64_xz(&[&hdr[0..56], &metadata]) != header_crc64 {
            return Ok(None);
        }
        if file.seek(SeekFrom::Start(footer_offset)).is_err() {
            return Ok(None);
        }
        let mut footer = [0u8; FOOTER_LEN];
        if file.read_exact(&mut footer).is_err() {
            return Ok(None);
        }
        if footer[0..8] != RC_SIDECAR_FOOTER_MAGIC {
            return Ok(None);
        }
        let footer_crc = u64::from_le_bytes(footer[8..16].try_into().unwrap());
        let footer_total_len = u64::from_le_bytes(footer[16..24].try_into().unwrap());
        if footer_crc != header_crc64 || footer_total_len != total_file_len {
            return Ok(None);
        }

        let mut cur = MetaCursor::new(&metadata);
        let Some(num_shards) = cur.read_u32() else {
            return Ok(None);
        };
        if num_shards as usize != manifest.source_shards.len() {
            return Ok(None);
        }
        for expected in &manifest.source_shards {
            let Some(filename) = cur.read_string() else {
                return Ok(None);
            };
            let Some(len) = cur.read_u64() else {
                return Ok(None);
            };
            let Some(mtime_sec) = cur.read_i64() else {
                return Ok(None);
            };
            let Some(mtime_nsec) = cur.read_u32() else {
                return Ok(None);
            };
            if filename != expected.filename
                || len != expected.len
                || mtime_sec != expected.mtime_sec
                || mtime_nsec != expected.mtime_nsec
            {
                return Ok(None);
            }
        }

        let Some(num_tensors) = cur.read_u32() else {
            return Ok(None);
        };
        if num_tensors as usize != manifest.w8_tensor_names.len() {
            return Ok(None);
        }
        let expected_names: HashSet<&str> = manifest
            .w8_tensor_names
            .iter()
            .map(String::as_str)
            .collect();
        let mut entries = HashMap::with_capacity(num_tensors as usize);
        let mut min_next_offset = data_offset;
        for _ in 0..num_tensors {
            let Some(name) = cur.read_string() else {
                return Ok(None);
            };
            let Some(num_experts_u64) = cur.read_u64() else {
                return Ok(None);
            };
            let Some(rows_u64) = cur.read_u64() else {
                return Ok(None);
            };
            let Some(cols_u64) = cur.read_u64() else {
                return Ok(None);
            };
            let Some(packed_len_u64) = cur.read_u64() else {
                return Ok(None);
            };
            let Some(offset_u64) = cur.read_u64() else {
                return Ok(None);
            };
            let Some(entry_align) = cur.read_u32() else {
                return Ok(None);
            };
            if entry_align != FWHT_W8_RC_ALIGNMENT as u32 || !expected_names.contains(name.as_str()) {
                return Ok(None);
            }
            let Ok(num_experts) = usize::try_from(num_experts_u64) else {
                return Ok(None);
            };
            let Ok(rows) = usize::try_from(rows_u64) else {
                return Ok(None);
            };
            let Ok(cols) = usize::try_from(cols_u64) else {
                return Ok(None);
            };
            let Ok(packed_len) = usize::try_from(packed_len_u64) else {
                return Ok(None);
            };
            let Ok(offset) = usize::try_from(offset_u64) else {
                return Ok(None);
            };
            if num_experts == 0
                || rows == 0
                || cols == 0
                || !cols.is_power_of_two()
                || !cols.is_multiple_of(FWHT_W8_RC_K_STEP)
            {
                return Ok(None);
            }
            if fwht_w8_rc_vnni_byte_len(num_experts, rows, cols) != Some(packed_len) {
                return Ok(None);
            }
            if !offset_u64.is_multiple_of(FWHT_W8_RC_ALIGNMENT as u64)
                || offset_u64 < min_next_offset
            {
                return Ok(None);
            }
            let Some(blob_end) = offset_u64.checked_add(packed_len_u64) else {
                return Ok(None);
            };
            if blob_end > footer_offset {
                return Ok(None);
            }
            min_next_offset = blob_end;
            if entries
                .insert(
                    name,
                    SidecarTensorEntry {
                        num_experts,
                        rows,
                        cols,
                        offset,
                        packed_len,
                    },
                )
                .is_some()
            {
                return Ok(None);
            }
        }
        if !cur.is_eof() || entries.len() != manifest.w8_tensor_names.len() {
            return Ok(None);
        }

        // SAFETY: Sidecar is opened read-only and published exclusively via atomic rename.
        let mmap = unsafe { MmapOptions::new().map(&file)? };
        if mmap.len() as u64 != total_file_len {
            return Ok(None);
        }
        #[cfg(target_os = "linux")]
        let _ = mmap.advise(Advice::HugePage);

        Ok(Some(Self {
            mmap: Arc::new(mmap),
            entries,
        }))
    }

    /// Stream-repack all `.fwht_w8_rc` tensors in `manifest` from `store` into an atomic
    /// `model.w8_rc` sidecar file and mmap it read-only. Returns `Ok(None)` without mutating
    /// `store` when `snapshot_dir` is read-only or any entry has unexpected dtype/shape.
    pub fn try_build_from_store(
        snapshot_dir: &Path,
        manifest: &W8SourceManifest,
        store: &mut SafetensorsStore,
    ) -> Result<Option<Self>, InferError> {
        if manifest.w8_tensor_names.is_empty() {
            return Ok(None);
        }
        let mut plan = Vec::with_capacity(manifest.w8_tensor_names.len());
        for name in &manifest.w8_tensor_names {
            let Some(info) = store.mmap_tensor_info(name) else {
                return Ok(None);
            };
            if info.dtype != "I8" {
                return Ok(None);
            }
            let (num_experts, rows, cols) = match info.shape {
                [r, c] => (1usize, *r, *c),
                [ne, r, c] => (*ne, *r, *c),
                _ => return Ok(None),
            };
            if num_experts == 0
                || rows == 0
                || cols == 0
                || !cols.is_power_of_two()
                || !cols.is_multiple_of(FWHT_W8_RC_K_STEP)
            {
                return Ok(None);
            }
            let Some(expected_raw_bytes) = num_experts
                .checked_mul(rows)
                .and_then(|v| v.checked_mul(cols))
            else {
                return Ok(None);
            };
            if info.byte_len != expected_raw_bytes {
                return Ok(None);
            }
            let n_rg = rows.div_ceil(32);
            let Some(total_groups) = num_experts.checked_mul(n_rg) else {
                return Ok(None);
            };
            let Some(group_bytes) = cols.checked_mul(32) else {
                return Ok(None);
            };
            let Some(packed_len) = fwht_w8_rc_vnni_byte_len(num_experts, rows, cols) else {
                return Ok(None);
            };
            plan.push(BuildTensorPlan {
                name: name.clone(),
                shard_idx: info.shard_idx,
                byte_start: info.byte_start,
                expected_shape: info.shape.to_vec(),
                num_experts,
                rows,
                cols,
                group_bytes,
                total_groups,
                packed_len,
                offset: 0,
                next_pad: 0,
            });
        }

        plan.sort_by(|a, b| {
            a.shard_idx
                .cmp(&b.shard_idx)
                .then_with(|| a.byte_start.cmp(&b.byte_start))
                .then_with(|| a.name.cmp(&b.name))
        });

        let Some((mut file, tmp_path)) =
            create_temp_sidecar_file(snapshot_dir, FWHT_W8_RC_SIDECAR_FILENAME)?
        else {
            return Ok(None);
        };
        let mut guard = TempFileGuard::new(tmp_path.clone());

        let shard_table_bytes: usize = 4usize
            + manifest
                .source_shards
                .iter()
                .map(|s| 4 + s.filename.len() + 8 + 8 + 4)
                .sum::<usize>();
        let tensor_dir_bytes: usize = 4usize
            + plan
                .iter()
                .map(|t| 4 + t.name.len() + 8 * 5 + 4)
                .sum::<usize>();
        let metadata_len = shard_table_bytes + tensor_dir_bytes;
        let data_offset = align_up_u64((HEADER_LEN + metadata_len) as u64, DATA_START_ALIGNMENT)
            .ok_or_else(|| InferError::InvalidWeights("w8_rc sidecar header overflow".into()))?;

        let mut cursor = data_offset;
        for spec in &mut plan {
            spec.offset = cursor;
            let blob_end = cursor
                .checked_add(spec.packed_len as u64)
                .ok_or_else(|| InferError::InvalidWeights("w8_rc sidecar size overflow".into()))?;
            let aligned_end = align_up_u64(blob_end, FWHT_W8_RC_ALIGNMENT as u64)
                .ok_or_else(|| InferError::InvalidWeights("w8_rc sidecar align overflow".into()))?;
            spec.next_pad = (aligned_end - blob_end) as usize;
            cursor = aligned_end;
        }
        let footer_offset = cursor;
        let total_file_len = footer_offset
            .checked_add(FOOTER_LEN as u64)
            .ok_or_else(|| InferError::InvalidWeights("w8_rc sidecar footer overflow".into()))?;

        let mut metadata = Vec::with_capacity(metadata_len);
        let num_shards_u32 = u32::try_from(manifest.source_shards.len())
            .map_err(|_| InferError::InvalidWeights("too many source shards for sidecar".into()))?;
        metadata.extend_from_slice(&num_shards_u32.to_le_bytes());
        for shard in &manifest.source_shards {
            push_string(&mut metadata, &shard.filename)?;
            metadata.extend_from_slice(&shard.len.to_le_bytes());
            metadata.extend_from_slice(&shard.mtime_sec.to_le_bytes());
            metadata.extend_from_slice(&shard.mtime_nsec.to_le_bytes());
        }
        let num_tensors_u32 = u32::try_from(plan.len())
            .map_err(|_| InferError::InvalidWeights("too many w8_rc tensors for sidecar".into()))?;
        metadata.extend_from_slice(&num_tensors_u32.to_le_bytes());
        for spec in &plan {
            push_string(&mut metadata, &spec.name)?;
            metadata.extend_from_slice(&(spec.num_experts as u64).to_le_bytes());
            metadata.extend_from_slice(&(spec.rows as u64).to_le_bytes());
            metadata.extend_from_slice(&(spec.cols as u64).to_le_bytes());
            metadata.extend_from_slice(&(spec.packed_len as u64).to_le_bytes());
            metadata.extend_from_slice(&spec.offset.to_le_bytes());
            metadata.extend_from_slice(&(FWHT_W8_RC_ALIGNMENT as u32).to_le_bytes());
        }
        assert_eq!(metadata.len(), metadata_len);

        let mut hdr = [0u8; HEADER_LEN];
        hdr[0..8].copy_from_slice(&RC_SIDECAR_MAGIC);
        hdr[8..12].copy_from_slice(&SIDECAR_FORMAT_VERSION.to_le_bytes());
        hdr[12..16].copy_from_slice(&W8RC_LAYOUT_VERSION.to_le_bytes());
        hdr[16..20].copy_from_slice(&(FWHT_W8_RC_K_STEP as u32).to_le_bytes());
        hdr[20..24].copy_from_slice(&W8R16_ROW_GROUP.to_le_bytes());
        hdr[24..28].copy_from_slice(&0u32.to_le_bytes());
        hdr[28..32].copy_from_slice(&(FWHT_W8_RC_ALIGNMENT as u32).to_le_bytes());
        hdr[32..40].copy_from_slice(&data_offset.to_le_bytes());
        hdr[40..48].copy_from_slice(&total_file_len.to_le_bytes());
        hdr[48..56].copy_from_slice(&(metadata_len as u64).to_le_bytes());
        let header_crc64 = crc64_xz(&[&hdr[0..56], &metadata]);
        hdr[56..64].copy_from_slice(&header_crc64.to_le_bytes());

        let pad_len = (data_offset as usize) - (HEADER_LEN + metadata_len);
        let mut head_block = Vec::with_capacity(data_offset as usize);
        head_block.extend_from_slice(&hdr);
        head_block.extend_from_slice(&metadata);
        head_block.resize(HEADER_LEN + metadata_len + pad_len, 0u8);
        file.write_all(&head_block)?;
        drop(head_block);
        drop(metadata);

        let max_tensor_bytes = plan.iter().map(|t| t.packed_len).max().unwrap_or(1);
        let max_group_bytes = plan.iter().map(|t| t.group_bytes).max().unwrap_or(1);
        let scratch_len = max_tensor_bytes.min(MAX_SCRATCH_BYTES).max(max_group_bytes);
        let mut scratch = MmapOptions::new().len(scratch_len).map_anon()?;
        let zero_pad = [0u8; FWHT_W8_RC_ALIGNMENT];

        for spec in &plan {
            let raw = store.take_i8_tensor(&spec.name, &spec.expected_shape)?;
            raw.advise_sequential();
            raw.advise_will_need();
            let raw_bytes = raw.bytes();
            let groups_per_chunk = (scratch.len() / spec.group_bytes).max(1);
            let mut gi_start = 0usize;
            while gi_start < spec.total_groups {
                let gi_count = (spec.total_groups - gi_start).min(groups_per_chunk);
                let chunk_bytes = gi_count * spec.group_bytes;
                pack_fwht_w8_rc_groups_into(
                    raw_bytes,
                    spec.num_experts,
                    spec.rows,
                    spec.cols,
                    gi_start,
                    gi_count,
                    &mut scratch[..chunk_bytes],
                );
                file.write_all(&scratch[..chunk_bytes])?;
                gi_start += gi_count;
            }
            if spec.next_pad > 0 {
                file.write_all(&zero_pad[..spec.next_pad])?;
            }
            raw.advise_dont_need();
            drop(raw);
        }
        store.evict_finished_w8_shards();
        drop(scratch);

        let mut footer = [0u8; FOOTER_LEN];
        footer[0..8].copy_from_slice(&RC_SIDECAR_FOOTER_MAGIC);
        footer[8..16].copy_from_slice(&header_crc64.to_le_bytes());
        footer[16..24].copy_from_slice(&total_file_len.to_le_bytes());
        file.write_all(&footer)?;
        file.sync_all()?;
        drop(file);

        let final_path = snapshot_dir.join(FWHT_W8_RC_SIDECAR_FILENAME);
        fs::rename(&tmp_path, &final_path)?;
        guard.disarm();

        let sidecar = Self::open_verified(snapshot_dir, manifest)?.ok_or_else(|| {
            InferError::InvalidWeights(format!(
                "source shards changed while building {FWHT_W8_RC_SIDECAR_FILENAME}"
            ))
        })?;
        Ok(Some(sidecar))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{Duration, SystemTime};

    use crate::ops::f32_to_bf16;
    use crate::quant::w8_row_bytes;
    use crate::safetensors::inspect_w8_sources;

    fn temp_dir(label: &str) -> crate::test_tmp::TestTempDir {
        crate::test_tmp::TestTempDir::new(&format!("droska_w8_cache_{label}"))
    }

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

    fn make_w8_bytes(seed: &mut u64, num_experts: usize, rows: usize, cols: usize) -> Vec<u8> {
        let ng = cols / W8_GROUP;
        let rb = w8_row_bytes(cols);
        let mut out = vec![0u8; num_experts * rows * rb];
        for e in 0..num_experts {
            for r in 0..rows {
                for g in 0..ng {
                    *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    let sc = (((*seed >> 33) as f32) / (u32::MAX as f32)) * 0.1 + 0.002;
                    let sc_bits = f32_to_bf16(sc);
                    let off = (e * rows + r) * rb + g * W8_BLOCK_BYTES;
                    out[off..off + 2].copy_from_slice(&sc_bits.to_le_bytes());
                    for i in 0..W8_GROUP {
                        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                        let q = (((*seed >> 56) as i32) % 255) - 127;
                        out[off + 2 + i] = (q as i8) as u8;
                    }
                }
            }
        }
        out
    }

    fn build_sharded_w8_fixture(dir: &Path, seed_init: u64) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
        let mut seed = seed_init;
        let lin_rows = 37usize;
        let lin_cols = 128usize;
        let exp_n = 3usize;
        let exp_rows = 50usize;
        let exp_cols = 64usize;
        let lin_raw = make_w8_bytes(&mut seed, 1, lin_rows, lin_cols);
        let exp_raw = make_w8_bytes(&mut seed, exp_n, exp_rows, exp_cols);
        let bf16_raw: Vec<u8> = (0u8..64).collect();

        write_safetensors(
            &dir.join("model-00001-of-00002.safetensors"),
            serde_json::json!({
                "lm_head.weight.w8_g64": {
                    "dtype": "U8",
                    "shape": [lin_rows, w8_row_bytes(lin_cols)],
                    "data_offsets": [0, lin_raw.len()]
                },
                "model.language_model.embed_tokens.weight": {
                    "dtype": "BF16",
                    "shape": [4, 8],
                    "data_offsets": [lin_raw.len(), lin_raw.len() + bf16_raw.len()]
                }
            }),
            &[lin_raw.as_slice(), bf16_raw.as_slice()].concat(),
        );
        write_safetensors(
            &dir.join("model-00002-of-00002.safetensors"),
            serde_json::json!({
                "model.language_model.layers.0.mlp.experts.gate_up_proj.w8_g64": {
                    "dtype": "U8",
                    "shape": [exp_n, exp_rows, w8_row_bytes(exp_cols)],
                    "data_offsets": [0, exp_raw.len()]
                }
            }),
            &exp_raw,
        );
        fs::write(
            dir.join("model.safetensors.index.json"),
            serde_json::json!({
                "weight_map": {
                    "lm_head.weight.w8_g64": "model-00001-of-00002.safetensors",
                    "model.language_model.embed_tokens.weight": "model-00001-of-00002.safetensors",
                    "model.language_model.layers.0.mlp.experts.gate_up_proj.w8_g64": "model-00002-of-00002.safetensors"
                }
            })
            .to_string(),
        )
        .unwrap();
        (lin_raw, exp_raw, bf16_raw)
    }

    fn list_tmp_files(dir: &Path) -> Vec<String> {
        fs::read_dir(dir)
            .unwrap()
            .filter_map(|e| e.ok())
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .filter(|n| n.contains(".tmp."))
            .collect()
    }

    #[test]
    fn crc64_xz_matches_standard_check_vector() {
        assert_eq!(crc64_xz(&[b"123456789"]), 0x995D_C9BB_DF19_39FA);
        assert_eq!(crc64_xz(&[b"1234", b"56789"]), 0x995D_C9BB_DF19_39FA);
    }

    #[test]
    fn sidecar_roundtrip_is_byte_exact_and_leaves_no_tmp_files() {
        let dir = temp_dir("roundtrip");
        let (lin_raw, exp_raw, _) = build_sharded_w8_fixture(&dir, 0x1234_5678_9abc_def0);

        let manifest = inspect_w8_sources(&dir, |_| true)
            .unwrap()
            .expect("expected W8 manifest");
        assert_eq!(manifest.w8_tensor_names.len(), 2);
        assert!(W8R16Sidecar::open_verified(&dir, &manifest).unwrap().is_none());

        let mut store = SafetensorsStore::open_with_pread(&dir, |_| true, |_| false, true).unwrap();
        let built = W8R16Sidecar::try_build_from_store(&dir, &manifest, &mut store)
            .unwrap()
            .expect("sidecar build must succeed");
        drop(store);

        assert!(dir.join(W8R16_SIDECAR_FILENAME).is_file());
        assert!(list_tmp_files(&dir).is_empty(), "leftover tmp files found");
        assert!(W8R16Sidecar::shard_fingerprints_match(&dir, &manifest.source_shards));

        let ref_lin = W8R16Buf::from_w8_g64(&lin_raw, 1, 37, 128);
        let ref_exp = W8R16Buf::from_w8_g64(&exp_raw, 3, 50, 64);

        // Verify both freshly built handle and a second warm open_verified handle.
        let warm = W8R16Sidecar::open_verified(&dir, &manifest)
            .unwrap()
            .expect("warm sidecar verify must succeed");
        // On a warm hit, filtering out `.w8_g64` must avoid opening/mmapping W8-only shard 2.
        let warm_store = SafetensorsStore::open_with_pread(
            &dir,
            |name| !name.ends_with(".w8_g64"),
            |_| false,
            false,
        )
        .unwrap();
        assert_eq!(
            warm_store.shard_count(),
            1,
            "warm load must not open or mmap W8-only safetensors shards"
        );
        drop(warm_store);
        for sidecar in [&built, &warm] {
            let lin_buf = sidecar.w8r16_buf("lm_head.weight.w8_g64", 1, 37, 128).unwrap();
            let exp_buf = sidecar
                .w8r16_buf(
                    "model.language_model.layers.0.mlp.experts.gate_up_proj.w8_g64",
                    3,
                    50,
                    64,
                )
                .unwrap();
            assert!(lin_buf.shares_mmap(&exp_buf), "all sidecar views must share one Arc<Mmap>");
            assert!(lin_buf.byte_offset() >= DATA_START_ALIGNMENT as usize);
            assert!(lin_buf.byte_offset().is_multiple_of(W8R16_ALIGNMENT));
            assert!(exp_buf.byte_offset().is_multiple_of(W8R16_ALIGNMENT));
            assert_eq!(lin_buf.bytes(), ref_lin.bytes());
            assert_eq!(exp_buf.bytes(), ref_exp.bytes());
            // Wrong shape must return ShapeMismatch.
            assert!(matches!(
                sidecar.w8r16_buf("lm_head.weight.w8_g64", 1, 36, 128),
                Err(InferError::ShapeMismatch(_))
            ));
        }
    }

    #[test]
    fn sidecar_rejects_bad_magic_version_truncation_crc_and_stale_fingerprint_then_rebuilds() {
        let dir = temp_dir("invalidation");
        let (lin_raw, exp_raw, _) = build_sharded_w8_fixture(&dir, 0xfeed_face_cafe_babe);
        let manifest = inspect_w8_sources(&dir, |_| true).unwrap().unwrap();
        let mut store = SafetensorsStore::open_with_pread(&dir, |_| true, |_| false, true).unwrap();
        let _ = W8R16Sidecar::try_build_from_store(&dir, &manifest, &mut store)
            .unwrap()
            .unwrap();
        drop(store);

        let sidecar_path = dir.join(W8R16_SIDECAR_FILENAME);
        let orig_bytes = fs::read(&sidecar_path).unwrap();

        // 1. Bad magic.
        let mut bad_magic = orig_bytes.clone();
        bad_magic[0] ^= 0xff;
        fs::write(&sidecar_path, &bad_magic).unwrap();
        assert!(W8R16Sidecar::open_verified(&dir, &manifest).unwrap().is_none());

        // 2. Bad format version.
        let mut bad_ver = orig_bytes.clone();
        bad_ver[8..12].copy_from_slice(&99u32.to_le_bytes());
        fs::write(&sidecar_path, &bad_ver).unwrap();
        assert!(W8R16Sidecar::open_verified(&dir, &manifest).unwrap().is_none());

        // 3. Corrupted metadata byte (CRC mismatch).
        let mut bad_crc = orig_bytes.clone();
        bad_crc[HEADER_LEN + 8] ^= 0x01;
        fs::write(&sidecar_path, &bad_crc).unwrap();
        assert!(W8R16Sidecar::open_verified(&dir, &manifest).unwrap().is_none());

        // 4. Truncated file.
        fs::write(&sidecar_path, &orig_bytes[..orig_bytes.len() - 1]).unwrap();
        assert!(W8R16Sidecar::open_verified(&dir, &manifest).unwrap().is_none());

        // 5. Trailing garbage byte.
        let mut extra = orig_bytes.clone();
        extra.push(0x42);
        fs::write(&sidecar_path, &extra).unwrap();
        assert!(W8R16Sidecar::open_verified(&dir, &manifest).unwrap().is_none());

        // 6. Corrupted footer magic.
        let mut bad_footer = orig_bytes.clone();
        let flen = bad_footer.len();
        bad_footer[flen - FOOTER_LEN] ^= 0x55;
        fs::write(&sidecar_path, &bad_footer).unwrap();
        assert!(W8R16Sidecar::open_verified(&dir, &manifest).unwrap().is_none());

        // 7. Restore valid file, then bump shard mtime -> stale fingerprint rejected and rebuilt.
        fs::write(&sidecar_path, &orig_bytes).unwrap();
        assert!(W8R16Sidecar::open_verified(&dir, &manifest).unwrap().is_some());
        let shard2_path = dir.join("model-00002-of-00002.safetensors");
        let new_mtime = SystemTime::now() + Duration::from_secs(10);
        OpenOptions::new()
            .write(true)
            .open(&shard2_path)
            .unwrap()
            .set_modified(new_mtime)
            .unwrap();
        let manifest_after = inspect_w8_sources(&dir, |_| true).unwrap().unwrap();
        assert_ne!(manifest.source_shards, manifest_after.source_shards);
        assert!(W8R16Sidecar::open_verified(&dir, &manifest_after).unwrap().is_none());

        // Rebuild cleanly over stale sidecar and verify exact contents.
        let mut store2 = SafetensorsStore::open_with_pread(&dir, |_| true, |_| false, true).unwrap();
        let rebuilt = W8R16Sidecar::try_build_from_store(&dir, &manifest_after, &mut store2)
            .unwrap()
            .expect("rebuild over stale sidecar must succeed");
        drop(store2);
        assert!(list_tmp_files(&dir).is_empty());
        assert_eq!(
            rebuilt.w8r16_buf("lm_head.weight.w8_g64", 1, 37, 128).unwrap().bytes(),
            W8R16Buf::from_w8_g64(&lin_raw, 1, 37, 128).bytes()
        );
        assert_eq!(
            rebuilt
                .w8r16_buf(
                    "model.language_model.layers.0.mlp.experts.gate_up_proj.w8_g64",
                    3,
                    50,
                    64,
                )
                .unwrap()
                .bytes(),
            W8R16Buf::from_w8_g64(&exp_raw, 3, 50, 64).bytes()
        );
    }

    #[cfg(unix)]
    #[test]
    fn non_writable_dir_falls_back_cleanly_without_consuming_store() {
        use std::os::unix::fs::PermissionsExt;

        let dir = temp_dir("readonly");
        let (lin_raw, _, _) = build_sharded_w8_fixture(&dir, 0xabcd_0123_4567_89ef);
        let manifest = inspect_w8_sources(&dir, |_| true).unwrap().unwrap();
        fs::set_permissions(&dir, fs::Permissions::from_mode(0o555)).unwrap();

        let mut store = SafetensorsStore::open_with_pread(&dir, |_| true, |_| false, true).unwrap();
        let res = W8R16Sidecar::try_build_from_store(&dir, &manifest, &mut store).unwrap();
        assert!(res.is_none(), "read-only directory must return None for in-memory fallback");
        assert!(!dir.join(W8R16_SIDECAR_FILENAME).exists());
        assert!(list_tmp_files(&dir).is_empty());
        // Store must remain intact so caller can fall back to in-memory repack.
        assert!(store.contains("lm_head.weight.w8_g64"));
        let raw = store
            .take_u8_tensor("lm_head.weight.w8_g64", &[37, w8_row_bytes(128)])
            .unwrap();
        assert_eq!(raw.bytes(), lin_raw.as_slice());
    }

    #[test]
    fn bf16_checkpoint_produces_no_w8_manifest_and_no_sidecar() {
        let dir = temp_dir("bf16_only");
        write_safetensors(
            &dir.join("model.safetensors"),
            serde_json::json!({
                "lm_head.weight": { "dtype": "BF16", "shape": [4, 8], "data_offsets": [0, 64] }
            }),
            &[0u8; 64],
        );
        assert!(inspect_w8_sources(&dir, |_| true).unwrap().is_none());
        assert!(!dir.join(W8R16_SIDECAR_FILENAME).exists());
    }

    #[test]
    fn multi_chunk_streaming_build_matches_in_memory_bit_exact() {
        let dir = temp_dir("multi_chunk");
        let (lin_raw, exp_raw, _) = build_sharded_w8_fixture(&dir, 0x0102_0304_0506_0708);
        let manifest = inspect_w8_sources(&dir, |_| true).unwrap().unwrap();
        let mut store = SafetensorsStore::open_with_pread(&dir, |_| true, |_| false, true).unwrap();

        // Force scratch cap = 1 byte so every tensor streams across multiple row-group chunks.
        let built = W8R16Sidecar::try_build_from_store_with_scratch_cap(&dir, &manifest, &mut store, 1)
            .unwrap()
            .expect("multi-chunk sidecar build must succeed");
        drop(store);

        let lin_buf = built.w8r16_buf("lm_head.weight.w8_g64", 1, 37, 128).unwrap();
        let exp_buf = built
            .w8r16_buf(
                "model.language_model.layers.0.mlp.experts.gate_up_proj.w8_g64",
                3,
                50,
                64,
            )
            .unwrap();
        assert_eq!(lin_buf.bytes(), W8R16Buf::from_w8_g64(&lin_raw, 1, 37, 128).bytes());
        assert_eq!(exp_buf.bytes(), W8R16Buf::from_w8_g64(&exp_raw, 3, 50, 64).bytes());
        assert!(list_tmp_files(&dir).is_empty());
    }

    fn build_synth_w8_qwen4_dir(dir: &Path, seed_offset: u64, vocab: usize) {
        use std::collections::BTreeMap;

        let hidden = 64usize;
        let hc_count = 4usize;
        let hc_lowrank = 64usize;
        let hc_hidden = hc_count * hidden;
        let l_conv_k = 4usize;
        let l_nk = 2usize;
        let l_nv = 4usize;
        let l_dk = 16usize;
        let l_dv = 16usize;
        let conv_dim = l_nk * l_dk * 2 + l_nv * l_dv;
        let val_dim = l_nv * l_dv;
        let n_q = 4usize;
        let n_kv = 2usize;
        let hd = 16usize;
        let o_in = n_q * hd;
        let q_out = o_in * 2;
        let kv_out = n_kv * hd;
        let i_nq = 2usize;
        let i_kv = 1usize;
        let i_hd = 8usize;
        let i_qk_out = (i_nq + i_kv) * i_hd;
        let n_exp = 4usize;
        let k_exp = 2usize;
        let i_moe = 64usize;
        let i_sh = 64usize;

        let cfg = serde_json::json!({
            "architectures": ["Qwen4MoeForConditionalGeneration"],
            "text_config": {
                "vocab_size": vocab,
                "hidden_size": hidden,
                "num_hidden_layers": 2,
                "layer_types": ["linear_attention", "full_attention"],
                "rms_norm_eps": 1e-5,
                "hc_count": hc_count,
                "hc_lowrank": hc_lowrank,
                "ple_layer_ids": [],
                "ple_embed_dim": 8,
                "ple_conv_kernel_size": 4,
                "ngram_size": 3,
                "heads_per_ngram": 2,
                "split_ngram_parts": 2,
                "eos_token_id": vocab - 1,
                "linear_conv_kernel_dim": l_conv_k,
                "linear_key_head_dim": l_dk,
                "linear_value_head_dim": l_dv,
                "linear_num_key_heads": l_nk,
                "linear_num_value_heads": l_nv,
                "output_gate_type": "sigmoid",
                "num_attention_heads": n_q,
                "num_key_value_heads": n_kv,
                "head_dim": hd,
                "partial_rotary_factor": 0.5,
                "rope_parameters": { "rope_theta": 10000.0, "partial_rotary_factor": 0.5 },
                "indexer_n_heads": i_nq,
                "indexer_kv_heads": i_kv,
                "indexer_head_dim": i_hd,
                "indexer_budget": 4,
                "indexer_compress_ratio": 2,
                "num_experts": n_exp,
                "num_experts_per_tok": k_exp,
                "moe_intermediate_size": i_moe,
                "shared_expert_intermediate_size": i_sh,
            }
        });
        fs::write(dir.join("config.json"), cfg.to_string()).unwrap();

        struct ShardedFixture {
            seed: u64,
            s1_hdr: serde_json::Map<String, serde_json::Value>,
            s1_blob: Vec<u8>,
            s2_hdr: serde_json::Map<String, serde_json::Value>,
            s2_blob: Vec<u8>,
            weight_map: BTreeMap<String, String>,
        }
        impl ShardedFixture {
            fn add_bf16(&mut self, name: String, shape: Vec<usize>, scale: f32) {
                let numel: usize = shape.iter().product();
                let off0 = self.s1_blob.len();
                for _ in 0..numel {
                    self.seed = self
                        .seed
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    let v = (((self.seed >> 33) as f32) / (u32::MAX as f32) - 0.5) * 2.0 * scale;
                    self.s1_blob.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
                }
                let off1 = self.s1_blob.len();
                self.s1_hdr.insert(
                    name.clone(),
                    serde_json::json!({ "dtype": "BF16", "shape": shape, "data_offsets": [off0, off1] }),
                );
                self.weight_map
                    .insert(name, "model-00001-of-00002.safetensors".to_owned());
            }
            fn add_w8(&mut self, name: String, num_experts: Option<usize>, rows: usize, cols: usize) {
                let ne = num_experts.unwrap_or(1);
                let raw = make_w8_bytes(&mut self.seed, ne, rows, cols);
                let off0 = self.s2_blob.len();
                self.s2_blob.extend_from_slice(&raw);
                let off1 = self.s2_blob.len();
                let shape = match num_experts {
                    Some(e) => vec![e, rows, w8_row_bytes(cols)],
                    None => vec![rows, w8_row_bytes(cols)],
                };
                let key = format!("{name}.w8_g64");
                self.s2_hdr.insert(
                    key.clone(),
                    serde_json::json!({ "dtype": "U8", "shape": shape, "data_offsets": [off0, off1] }),
                );
                self.weight_map
                    .insert(key, "model-00002-of-00002.safetensors".to_owned());
            }
        }
        let mut f = ShardedFixture {
            seed: 0x55aa_0000_0000_0001u64.wrapping_add(seed_offset),
            s1_hdr: serde_json::Map::new(),
            s1_blob: Vec::new(),
            s2_hdr: serde_json::Map::new(),
            s2_blob: Vec::new(),
            weight_map: BTreeMap::new(),
        };

        f.add_bf16("model.language_model.embed_tokens.weight".into(), vec![vocab, hidden], 0.25);
        f.add_w8("lm_head.weight".into(), None, vocab, hidden);
        f.add_bf16("model.language_model.hyper_connection_mixer.hc_norm.weight".into(), vec![hc_hidden], 0.2);
        f.add_w8(
            "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight".into(),
            None,
            hc_lowrank,
            hc_hidden,
        );
        f.add_w8(
            "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight".into(),
            None,
            hc_hidden,
            hc_lowrank,
        );

        for l in 0..2usize {
            let lp = format!("model.language_model.layers.{l}");
            for hc in ["attn_hyper_connection", "mlp_hyper_connection"] {
                let hp = format!("{lp}.{hc}");
                f.add_bf16(format!("{hp}.hc_norm.weight"), vec![hc_hidden], 0.2);
                f.add_w8(format!("{hp}.input_mix_weight_down.weight"), None, hc_lowrank, hc_hidden);
                f.add_w8(format!("{hp}.input_mix_weight_up.weight"), None, hc_hidden, hc_lowrank);
                f.add_bf16(format!("{hp}.block_inject_weight.weight"), vec![hc_count, hc_hidden], 0.2);
            }
            if l == 0 {
                let ap = format!("{lp}.linear_attn");
                f.add_w8(format!("{ap}.in_proj_qkv.weight"), None, conv_dim, hidden);
                f.add_w8(format!("{ap}.in_proj_z.weight"), None, val_dim, hidden);
                f.add_bf16(format!("{ap}.in_proj_b.weight"), vec![l_nv, hidden], 0.2);
                f.add_bf16(format!("{ap}.in_proj_a.weight"), vec![l_nv, hidden], 0.2);
                f.add_bf16(format!("{ap}.conv1d.weight"), vec![conv_dim, 1, l_conv_k], 0.2);
                f.add_bf16(format!("{ap}.A_log"), vec![l_nv], 0.2);
                f.add_bf16(format!("{ap}.dt_bias"), vec![l_nv], 0.2);
                f.add_bf16(format!("{ap}.norm.weight"), vec![l_dv], 0.2);
                f.add_w8(format!("{ap}.out_proj.weight"), None, hidden, val_dim);
            } else {
                let ap = format!("{lp}.self_attn");
                f.add_w8(format!("{ap}.q_proj.weight"), None, q_out, hidden);
                f.add_w8(format!("{ap}.k_proj.weight"), None, kv_out, hidden);
                f.add_w8(format!("{ap}.v_proj.weight"), None, kv_out, hidden);
                f.add_w8(format!("{ap}.o_proj.weight"), None, hidden, o_in);
                f.add_bf16(format!("{ap}.q_norm.weight"), vec![hd], 0.2);
                f.add_bf16(format!("{ap}.k_norm.weight"), vec![hd], 0.2);
                f.add_bf16(format!("{ap}.indexer.index_qk_proj.weight"), vec![i_qk_out, hidden], 0.2);
                f.add_bf16(format!("{ap}.indexer.q_layernorm.weight"), vec![i_hd], 0.2);
                f.add_bf16(format!("{ap}.indexer.k_layernorm.weight"), vec![i_hd], 0.2);
            }
            let mp = format!("{lp}.mlp");
            f.add_bf16(format!("{mp}.gate.weight"), vec![n_exp, hidden], 0.2);
            f.add_w8(format!("{mp}.experts.gate_up_proj"), Some(n_exp), 2 * i_moe, hidden);
            f.add_w8(format!("{mp}.experts.down_proj"), Some(n_exp), hidden, i_moe);
            f.add_w8(format!("{mp}.shared_expert.gate_proj.weight"), None, i_sh, hidden);
            f.add_w8(format!("{mp}.shared_expert.up_proj.weight"), None, i_sh, hidden);
            f.add_w8(format!("{mp}.shared_expert.down_proj.weight"), None, hidden, i_sh);
            f.add_bf16(format!("{mp}.shared_expert_gate.weight"), vec![1, hidden], 0.2);
        }

        write_safetensors(
            &dir.join("model-00001-of-00002.safetensors"),
            serde_json::Value::Object(f.s1_hdr),
            &f.s1_blob,
        );
        write_safetensors(
            &dir.join("model-00002-of-00002.safetensors"),
            serde_json::Value::Object(f.s2_hdr),
            &f.s2_blob,
        );
        fs::write(
            dir.join("model.safetensors.index.json"),
            serde_json::json!({ "weight_map": f.weight_map }).to_string(),
        )
        .unwrap();
    }

    #[test]
    fn qwen4_model_load_cold_warm_corrupt_stale_readonly_and_multimodel_bit_exact() {
        use crate::model::Qwen4Model;

        let dir = temp_dir("qwen4_e2e");
        build_synth_w8_qwen4_dir(&dir, 0, 48);
        let sidecar_path = dir.join(W8R16_SIDECAR_FILENAME);

        // 1. `load_for_training` must NOT create a sidecar.
        let train_model = Qwen4Model::load_for_training(&dir).unwrap();
        assert!(!train_model.has_w8_r16());
        assert!(!sidecar_path.exists());
        drop(train_model);

        let run_logits = |m: &Qwen4Model| -> Vec<f32> {
            let mut cache = m.new_cache();
            let mut last = Vec::new();
            for &tok in &[1u32, 7, 13, 21] {
                last = m.forward_logits(&mut cache, tok);
            }
            last
        };

        // 2. Non-writable dir fallback produces reference in-memory W8R16 logits (no sidecar).
        let in_mem_logits = {
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                struct Restore(PathBuf);
                impl Drop for Restore {
                    fn drop(&mut self) {
                        let _ = fs::set_permissions(&self.0, fs::Permissions::from_mode(0o755));
                    }
                }
                let _r = Restore(dir.to_path_buf());
                fs::set_permissions(&dir, fs::Permissions::from_mode(0o555)).unwrap();
                let m = Qwen4Model::load(&dir).unwrap();
                assert!(!sidecar_path.exists());
                if crate::quant::has_avx512_vnni() {
                    assert!(m.has_w8_r16());
                }
                run_logits(&m)
            }
            #[cfg(not(unix))]
            {
                let m = Qwen4Model::load(&dir).unwrap();
                run_logits(&m)
            }
        };

        // 3. Cold `Qwen4Model::load` builds sidecar atomically with 0 leftover .tmp files.
        let cold_model = Qwen4Model::load(&dir).unwrap();
        let cold_logits = run_logits(&cold_model);
        assert_eq!(
            cold_logits.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            in_mem_logits.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "cold sidecar build logits must be bit-exact with in-memory repack"
        );
        assert!(list_tmp_files(&dir).is_empty());

        if crate::quant::has_avx512_vnni() {
            assert!(cold_model.has_w8_r16());
            assert!(sidecar_path.is_file());

            // 4. Warm `Qwen4Model::load` reuses exact existing sidecar file & supports simultaneous multi-model.
            #[cfg(unix)]
            let orig_ino = {
                use std::os::unix::fs::MetadataExt;
                fs::metadata(&sidecar_path).unwrap().ino()
            };
            let warm_model = Qwen4Model::load(&dir).unwrap();
            #[cfg(unix)]
            {
                use std::os::unix::fs::MetadataExt;
                assert_eq!(
                    fs::metadata(&sidecar_path).unwrap().ino(),
                    orig_ino,
                    "warm load must reuse existing sidecar without rebuilding"
                );
            }
            // Drop first model while second stays alive; second must keep serving bit-exact logits.
            drop(cold_model);
            let warm_logits = run_logits(&warm_model);
            assert_eq!(
                warm_logits.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                in_mem_logits.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "warm sidecar mmap logits must be bit-exact with in-memory repack"
            );
            drop(warm_model);

            // 5. Corrupted sidecar on writable dir is rejected and atomically rebuilt.
            fs::write(&sidecar_path, b"CORRUPTED_SIDECAR").unwrap();
            let repaired = Qwen4Model::load(&dir).unwrap();
            assert!(list_tmp_files(&dir).is_empty());
            assert_eq!(
                run_logits(&repaired).iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                in_mem_logits.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            );
            drop(repaired);

            // 6. Corrupted sidecar inside read-only dir falls back cleanly to in-memory repack.
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                fs::write(&sidecar_path, b"BAD_RO").unwrap();
                struct Restore(PathBuf);
                impl Drop for Restore {
                    fn drop(&mut self) {
                        let _ = fs::set_permissions(&self.0, fs::Permissions::from_mode(0o755));
                    }
                }
                let _r = Restore(dir.to_path_buf());
                fs::set_permissions(&dir, fs::Permissions::from_mode(0o555)).unwrap();
                let ro_model = Qwen4Model::load(&dir).unwrap();
                assert_eq!(
                    run_logits(&ro_model).iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    in_mem_logits.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
                );
            }

            // 7. Mutated W8 shard (new weights + bumped mtime) invalidates sidecar and rebuilds.
            build_synth_w8_qwen4_dir(&dir, 999, 48);
            let new_mtime = SystemTime::now() + Duration::from_secs(10);
            OpenOptions::new()
                .write(true)
                .open(dir.join("model-00002-of-00002.safetensors"))
                .unwrap()
                .set_modified(new_mtime)
                .unwrap();
            let updated_model = Qwen4Model::load(&dir).unwrap();
            let updated_logits = run_logits(&updated_model);
            assert_ne!(
                updated_logits.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                in_mem_logits.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "updated shard weights must trigger sidecar rebuild and change logits"
            );
            assert!(list_tmp_files(&dir).is_empty());
        } else {
            assert!(!sidecar_path.exists());
        }
    }

    #[test]
    fn single_shard_w8_sidecar_roundtrip_and_mtime_invalidation() {
        let dir = temp_dir("single_shard");
        let mut seed = 0x7777_8888_9999_aaaau64;
        let raw_a = make_w8_bytes(&mut seed, 1, 35, 128);
        let single_path = dir.join("model.safetensors");
        write_safetensors(
            &single_path,
            serde_json::json!({
                "lm_head.weight.w8_g64": {
                    "dtype": "U8",
                    "shape": [35, w8_row_bytes(128)],
                    "data_offsets": [0, raw_a.len()]
                }
            }),
            &raw_a,
        );
        let m1 = inspect_w8_sources(&dir, |_| true).unwrap().unwrap();
        assert_eq!(m1.source_shards.len(), 1);
        assert_eq!(m1.source_shards[0].filename, "model.safetensors");

        let mut store = SafetensorsStore::open_with_pread(&dir, |_| true, |_| false, true).unwrap();
        let sc1 = W8R16Sidecar::try_build_from_store(&dir, &m1, &mut store)
            .unwrap()
            .unwrap();
        drop(store);
        assert_eq!(
            sc1.w8r16_buf("lm_head.weight.w8_g64", 1, 35, 128).unwrap().bytes(),
            W8R16Buf::from_w8_g64(&raw_a, 1, 35, 128).bytes()
        );

        // Overwrite with different weights of the same length + bumped mtime -> must invalidate & rebuild.
        let raw_b = make_w8_bytes(&mut seed, 1, 35, 128);
        write_safetensors(
            &single_path,
            serde_json::json!({
                "lm_head.weight.w8_g64": {
                    "dtype": "U8",
                    "shape": [35, w8_row_bytes(128)],
                    "data_offsets": [0, raw_b.len()]
                }
            }),
            &raw_b,
        );
        OpenOptions::new()
            .write(true)
            .open(&single_path)
            .unwrap()
            .set_modified(SystemTime::now() + Duration::from_secs(10))
            .unwrap();
        let m2 = inspect_w8_sources(&dir, |_| true).unwrap().unwrap();
        assert!(W8R16Sidecar::open_verified(&dir, &m2).unwrap().is_none());

        let mut store2 = SafetensorsStore::open_with_pread(&dir, |_| true, |_| false, true).unwrap();
        let sc2 = W8R16Sidecar::try_build_from_store(&dir, &m2, &mut store2)
            .unwrap()
            .unwrap();
        drop(store2);
        assert_eq!(
            sc2.w8r16_buf("lm_head.weight.w8_g64", 1, 35, 128).unwrap().bytes(),
            W8R16Buf::from_w8_g64(&raw_b, 1, 35, 128).bytes()
        );
        assert!(list_tmp_files(&dir).is_empty());
    }

    #[test]
    fn w8_sidecar_model_supports_serve_reload_adapter_cleanly() {
        use std::io::{BufRead, BufReader};
        use std::net::TcpStream;

        use base64::Engine;
        use base64::engine::general_purpose::STANDARD as BASE64;
        use droska_infer_proto::serve::{ClientRequest, ServerEvent};

        use crate::autograd::{BackboneLoraConfig, Qwen4BackboneLora};
        use crate::model::Qwen4Model;
        use crate::serve::start_server_with_model;
        use crate::tokenizer::Qwen4Tokenizer;

        let dir = temp_dir("serve_reload");
        build_synth_w8_qwen4_dir(&dir, 42, 264);
        let mut lines = Vec::new();
        for b in 0u8..=255 {
            lines.push(format!("{} {b}", BASE64.encode([b])));
        }
        fs::write(dir.join("tiktoken.model"), lines.join("\n")).unwrap();
        fs::write(
            dir.join("tokenizer_config.json"),
            serde_json::json!({
                "added_tokens_decoder": {
                    "256": { "content": "<|im_start|>" },
                    "257": { "content": "<|im_end|>" },
                    "258": { "content": "<tool_call>" },
                    "259": { "content": "</tool_call>" },
                    "260": { "content": "<think>" },
                    "261": { "content": "</think>" },
                    "262": { "content": "<|endoftext|>" },
                    "263": { "content": "<|pad|>" }
                }
            })
            .to_string(),
        )
        .unwrap();

        // Cold build, drop, then warm sidecar load for serving.
        drop(Qwen4Model::load(&dir).unwrap());
        let model = Arc::new(Qwen4Model::load(&dir).unwrap());
        let tok = Arc::new(Qwen4Tokenizer::load(&dir).unwrap());

        let mut lora = Qwen4BackboneLora::new(
            &model,
            BackboneLoraConfig {
                rank: 2,
                alpha: 4.0,
                seed: 7,
                include_routed_experts: false,
            },
        );
        for (i, m) in lora.collect_mut().into_iter().enumerate() {
            for (j, b) in m.b.iter_mut().enumerate() {
                *b = (((i + j) % 7) as f32 - 3.0) * 0.05;
            }
        }
        let adapter_path = dir.join("test_v2.drsklr02");
        lora.save_to_file(&adapter_path).unwrap();

        let (addr, _accept, _sched) =
            start_server_with_model(Arc::clone(&model), Arc::clone(&tok), "127.0.0.1:0", 1)
                .unwrap();

        let send_turn = |addr: std::net::SocketAddr| -> Vec<u32> {
            let mut stream = TcpStream::connect(addr).unwrap();
            stream.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
            let mut reader = BufReader::new(stream.try_clone().unwrap());
            let req = ClientRequest::StartTurn {
                system: "sys".to_owned(),
                history: Vec::new(),
                user: "hi".to_owned(),
                tools: Vec::new(),
                effort: "off".to_owned(),
                max_tokens: 4,
                temperature: Some(0.0),
                return_token_trace: true,
                include_logprobs: false,
                active_experts: None,
                expert_mass_threshold: None,
                min_active_experts: None,
            };
            let line_req = serde_json::to_string(&req).unwrap() + "\n";
            stream.write_all(line_req.as_bytes()).unwrap();
            stream.flush().unwrap();
            let mut line = String::new();
            loop {
                line.clear();
                let n = reader.read_line(&mut line).unwrap();
                assert!(n > 0);
                match serde_json::from_str::<ServerEvent>(line.trim()).unwrap() {
                    ServerEvent::Done { token_trace, .. }
                    | ServerEvent::TurnError { token_trace, .. } => {
                        return token_trace.unwrap().generated_ids;
                    }
                    ServerEvent::Error { message } => panic!("serve error: {message}"),
                    _ => {}
                }
            }
        };

        let reload = |addr: std::net::SocketAddr, path: Option<String>| {
            let mut stream = TcpStream::connect(addr).unwrap();
            stream.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
            let mut reader = BufReader::new(stream.try_clone().unwrap());
            let req = ClientRequest::ReloadAdapter { path };
            let line_req = serde_json::to_string(&req).unwrap() + "\n";
            stream.write_all(line_req.as_bytes()).unwrap();
            stream.flush().unwrap();
            let mut line = String::new();
            let n = reader.read_line(&mut line).unwrap();
            assert!(n > 0);
            match serde_json::from_str::<ServerEvent>(line.trim()).unwrap() {
                ServerEvent::AdapterReloaded { .. } => {}
                other => panic!("unexpected reload response: {other:?}"),
            }
        };

        let base_ids = send_turn(addr);
        reload(addr, Some(adapter_path.to_string_lossy().into_owned()));
        let _adapted_ids = send_turn(addr);
        reload(addr, None);
        let restored_ids = send_turn(addr);
        assert_eq!(restored_ids, base_ids);
    }

    #[test]
    fn fwht_w8_rc_sidecar_cold_warm_corrupt_stale_and_readonly_fallback() {
        use crate::quant::FwhtW8RcVnniBuf;

        let dir = crate::test_tmp::TestTempDir::new("w8_rc_sidecar");
        let n_exp = 2usize;
        let rows = 37usize;
        let cols = 128usize;
        let mut seed = 0x55_cafe_1234_u64;
        let mut raw_lin = vec![0u8; rows * cols];
        let mut raw_exp = vec![0u8; n_exp * rows * cols];
        for b in raw_lin.iter_mut().chain(raw_exp.iter_mut()) {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let v = (((seed >> 48) as i32) % 255) - 127;
            *b = (v as i8) as u8;
        }
        let mut header = serde_json::Map::new();
        header.insert(
            "lin.fwht_w8_rc".to_owned(),
            serde_json::json!({ "dtype": "I8", "shape": [rows, cols], "data_offsets": [0, raw_lin.len()] }),
        );
        header.insert(
            "exp.fwht_w8_rc".to_owned(),
            serde_json::json!({ "dtype": "I8", "shape": [n_exp, rows, cols], "data_offsets": [raw_lin.len(), raw_lin.len() + raw_exp.len()] }),
        );
        let mut hdr = serde_json::to_vec(&header).unwrap();
        while !hdr.len().is_multiple_of(8) {
            hdr.push(b' ');
        }
        let mut st_bytes = Vec::with_capacity(8 + hdr.len() + raw_lin.len() + raw_exp.len());
        st_bytes.extend_from_slice(&(hdr.len() as u64).to_le_bytes());
        st_bytes.extend_from_slice(&hdr);
        st_bytes.extend_from_slice(&raw_lin);
        st_bytes.extend_from_slice(&raw_exp);
        fs::write(dir.join("model.safetensors"), st_bytes).unwrap();

        let manifest = crate::safetensors::inspect_fwht_w8_rc_sources(&dir, |_| true)
            .unwrap()
            .expect("manifest present");
        assert_eq!(manifest.w8_tensor_names.len(), 2);
        assert!(FwhtW8RcSidecar::open_verified(&dir, &manifest).unwrap().is_none());

        // Cold build creates model.w8_rc atomically and matches in-memory `from_i8` bit-exact.
        let mut store = SafetensorsStore::open(&dir, |_| true).unwrap();
        let built = FwhtW8RcSidecar::try_build_from_store(&dir, &manifest, &mut store)
            .unwrap()
            .expect("sidecar built");
        assert!(dir.join(FWHT_W8_RC_SIDECAR_FILENAME).is_file());
        let exp_lin = FwhtW8RcVnniBuf::from_i8(&raw_lin, 1, rows, cols);
        let exp_exp = FwhtW8RcVnniBuf::from_i8(&raw_exp, n_exp, rows, cols);
        assert_eq!(built.vnni_buf("lin.fwht_w8_rc", 1, rows, cols).unwrap().bytes(), exp_lin.bytes());
        assert_eq!(built.vnni_buf("exp.fwht_w8_rc", n_exp, rows, cols).unwrap().bytes(), exp_exp.bytes());

        // Warm open succeeds zero-copy and shares the same mmap across tensors.
        let warm = FwhtW8RcSidecar::open_verified(&dir, &manifest)
            .unwrap()
            .expect("warm open");
        let w_lin = warm.vnni_buf("lin.fwht_w8_rc", 1, rows, cols).unwrap();
        let w_exp = warm.vnni_buf("exp.fwht_w8_rc", n_exp, rows, cols).unwrap();
        assert!(w_lin.shares_mmap(&w_exp));
        assert_eq!(w_lin.bytes(), exp_lin.bytes());
        assert_eq!(w_exp.bytes(), exp_exp.bytes());

        // Corrupt header byte -> rejected cleanly (Ok(None)).
        let sc_path = dir.join(FWHT_W8_RC_SIDECAR_FILENAME);
        let mut sc_bytes = fs::read(&sc_path).unwrap();
        let orig = sc_bytes[HEADER_LEN + 2];
        sc_bytes[HEADER_LEN + 2] ^= 0x55;
        fs::write(&sc_path, &sc_bytes).unwrap();
        assert!(FwhtW8RcSidecar::open_verified(&dir, &manifest).unwrap().is_none());
        sc_bytes[HEADER_LEN + 2] = orig;
        fs::write(&sc_path, &sc_bytes).unwrap();
        assert!(FwhtW8RcSidecar::open_verified(&dir, &manifest).unwrap().is_some());

        // Stale shard fingerprint -> rejected cleanly.
        let mut stale = manifest.clone();
        stale.source_shards[0].len += 1;
        assert!(FwhtW8RcSidecar::open_verified(&dir, &stale).unwrap().is_none());

        // Read-only directory returns Ok(None) without erroring.
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let ro_dir = crate::test_tmp::TestTempDir::new("w8_rc_sidecar_ro");
            fs::copy(dir.join("model.safetensors"), ro_dir.join("model.safetensors")).unwrap();
            let ro_manifest = crate::safetensors::inspect_fwht_w8_rc_sources(&ro_dir, |_| true)
                .unwrap()
                .unwrap();
            let mut ro_store = SafetensorsStore::open(&ro_dir, |_| true).unwrap();
            fs::set_permissions(&*ro_dir, PermissionsExt::from_mode(0o555)).unwrap();
            let res = FwhtW8RcSidecar::try_build_from_store(&ro_dir, &ro_manifest, &mut ro_store);
            fs::set_permissions(&*ro_dir, PermissionsExt::from_mode(0o700)).unwrap();
            assert!(res.unwrap().is_none());
            assert!(ro_store.contains("lin.fwht_w8_rc"));
        }
    }
}
