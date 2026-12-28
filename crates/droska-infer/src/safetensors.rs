use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs::{self, File, Metadata};
use std::io::Read;
use std::path::{Component, Path, PathBuf};
use std::sync::{Arc, Weak};

#[cfg(unix)]
use memmap2::Advice;
use memmap2::{Mmap, MmapOptions};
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
    data_offsets: [u64; 2],
}

#[cfg(target_os = "linux")]
#[inline]
fn fadvise_dont_need(file: &File, offset: u64, len: u64) {
    use std::os::unix::io::AsRawFd;
    #[cfg(not(target_arch = "s390x"))]
    const POSIX_FADV_DONTNEED: std::ffi::c_int = 4;
    #[cfg(target_arch = "s390x")]
    const POSIX_FADV_DONTNEED: std::ffi::c_int = 6;
    unsafe extern "C" {
        fn posix_fadvise64(
            fd: std::ffi::c_int,
            offset: i64,
            len: i64,
            advice: std::ffi::c_int,
        ) -> std::ffi::c_int;
    }
    // SAFETY: `file.as_raw_fd()` is a valid open read-only file descriptor;
    // `POSIX_FADV_DONTNEED` is an advisory page-cache eviction hint.
    unsafe {
        let _ = posix_fadvise64(
            file.as_raw_fd(),
            offset as i64,
            len as i64,
            POSIX_FADV_DONTNEED,
        );
    }
}

#[cfg(target_os = "linux")]
#[inline]
fn fadvise_willneed(file: &File, offset: u64, len: u64) {
    use std::os::unix::io::AsRawFd;
    const POSIX_FADV_WILLNEED: std::ffi::c_int = 3;
    unsafe extern "C" {
        fn posix_fadvise64(
            fd: std::ffi::c_int,
            offset: i64,
            len: i64,
            advice: std::ffi::c_int,
        ) -> std::ffi::c_int;
    }
    // SAFETY: `file.as_raw_fd()` is a valid open read-only file descriptor;
    // `POSIX_FADV_WILLNEED` is a non-blocking advisory readahead hint.
    unsafe {
        let _ = posix_fadvise64(
            file.as_raw_fd(),
            offset as i64,
            len as i64,
            POSIX_FADV_WILLNEED,
        );
    }
}

#[cfg(unix)]
type SharedFile = Arc<File>;
#[cfg(not(unix))]
type SharedFile = Arc<std::sync::Mutex<File>>;

enum TensorBacking {
    Mmap {
        mmap: Arc<Mmap>,
        shard_idx: usize,
    },
    File(SharedFile),
}

struct ShardMmap {
    #[cfg_attr(not(any(unix, test)), allow(dead_code))]
    mmap: Weak<Mmap>,
    #[cfg(target_os = "linux")]
    w8_file: Option<Arc<File>>,
    is_w8_dominated: bool,
    willneed_issued: bool,
}

struct TensorEntry {
    backing: TensorBacking,
    byte_start: u64,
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

    /// Decode the tensor to `f32` elements (intended for small 1D/vector or pre-decoded parameters).
    pub fn to_f32_vec(&self) -> Vec<f32> {
        let (chunks, _) = self.bytes().as_chunks::<2>();
        chunks
            .iter()
            .map(|c| f32::from_bits((u16::from_le_bytes(*c) as u32) << 16))
            .collect()
    }

    /// Hint to the OS that pages backing this tensor will be accessed randomly (disables readahead).
    #[cfg(unix)]
    #[inline]
    pub fn advise_random(&self) {
        let _ = self
            .mmap
            .advise_range(Advice::Random, self.byte_start, self.byte_len);
    }

    #[cfg(not(unix))]
    #[inline]
    pub fn advise_random(&self) {}

    #[cfg(test)]
    pub(crate) fn from_bytes_for_test(bytes: Vec<u8>, shape: Vec<usize>) -> Self {
        let mut anon = MmapOptions::new().len(bytes.len()).map_anon().unwrap();
        anon.copy_from_slice(&bytes);
        let mmap = anon.make_read_only().unwrap();
        Self {
            mmap: Arc::new(mmap),
            byte_start: 0,
            byte_len: bytes.len(),
            shape,
        }
    }
}

/// File-backed read-only view over a BF16 tensor read via positional `pread` I/O
/// instead of keeping a multi-gigabyte memory mapping resident in the process page table.
#[derive(Clone)]
pub struct FileBf16Tensor {
    file: SharedFile,
    byte_start: u64,
    byte_len: usize,
    pub shape: Vec<usize>,
}

impl FileBf16Tensor {
    /// Read little-endian BF16 bytes for row `row` of width `cols` elements into `dst`.
    #[inline]
    pub fn read_row_bytes(
        &self,
        row: usize,
        cols: usize,
        dst: &mut [u8],
    ) -> Result<(), InferError> {
        let row_bytes = cols * 2;
        assert_eq!(
            dst.len(),
            row_bytes,
            "destination buffer len {} != expected row bytes {row_bytes}",
            dst.len()
        );
        let rel_start = row * row_bytes;
        let rel_end = rel_start + row_bytes;
        assert!(
            rel_end <= self.byte_len,
            "row slice out of bounds: end={rel_end} byte_len={}",
            self.byte_len
        );
        self.read_exact_at(self.byte_start + (rel_start as u64), dst)
    }

    /// Read `dst.len()` raw bytes starting at `byte_offset` relative to this tensor.
    #[inline]
    pub fn read_bytes_at(&self, byte_offset: usize, dst: &mut [u8]) -> Result<(), InferError> {
        let end = byte_offset + dst.len();
        assert!(
            end <= self.byte_len,
            "tensor slice out of bounds: end={end} byte_len={}",
            self.byte_len
        );
        self.read_exact_at(self.byte_start + (byte_offset as u64), dst)
    }

    /// Issue a non-blocking OS page-cache prefetch hint for row `row` of width `cols` elements.
    #[inline]
    pub fn advise_row_willneed(&self, row: usize, cols: usize) {
        let row_bytes = cols * 2;
        let rel_start = row * row_bytes;
        let rel_end = rel_start + row_bytes;
        debug_assert!(rel_end <= self.byte_len);
        #[cfg(target_os = "linux")]
        fadvise_willneed(
            &self.file,
            self.byte_start + (rel_start as u64),
            row_bytes as u64,
        );
        #[cfg(not(target_os = "linux"))]
        let _ = (rel_start, rel_end);
    }

    #[cfg(test)]
    pub(crate) fn from_temp_file_for_test(file: File, byte_start: u64, byte_len: usize, shape: Vec<usize>) -> Self {
        #[cfg(unix)]
        let shared = Arc::new(file);
        #[cfg(not(unix))]
        let shared = Arc::new(std::sync::Mutex::new(file));
        Self {
            file: shared,
            byte_start,
            byte_len,
            shape,
        }
    }

    #[cfg(unix)]
    #[inline]
    fn read_exact_at(&self, offset: u64, dst: &mut [u8]) -> Result<(), InferError> {
        use std::os::unix::fs::FileExt;
        self.file.read_exact_at(dst, offset)?;
        Ok(())
    }

    #[cfg(not(unix))]
    #[inline]
    fn read_exact_at(&self, offset: u64, dst: &mut [u8]) -> Result<(), InferError> {
        use std::io::{Seek, SeekFrom};
        let mut f = self.file.lock().unwrap();
        f.seek(SeekFrom::Start(offset))?;
        f.read_exact(dst)?;
        Ok(())
    }
}

/// Zero-copy read-only view over a raw `U8` tensor stored inside a memory-mapped safetensors shard.
#[derive(Clone)]
pub struct RawBytesTensor {
    mmap: Arc<Mmap>,
    #[cfg(target_os = "linux")]
    file: Option<Arc<File>>,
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

    /// Hint to the OS that pages backing this tensor will be scanned sequentially.
    #[cfg(unix)]
    #[inline]
    pub fn advise_sequential(&self) {
        let _ = self
            .mmap
            .advise_range(Advice::Sequential, self.byte_start, self.byte_len);
    }

    #[cfg(not(unix))]
    #[inline]
    pub fn advise_sequential(&self) {}

    /// Hint to the OS to asynchronously read ahead pages backing this tensor.
    #[cfg(unix)]
    #[inline]
    pub fn advise_will_need(&self) {
        let _ = self
            .mmap
            .advise_range(Advice::WillNeed, self.byte_start, self.byte_len);
    }

    #[cfg(not(unix))]
    #[inline]
    pub fn advise_will_need(&self) {}

    /// Hint to the OS that pages backing this tensor are no longer needed in the page cache.
    #[cfg(unix)]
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
        #[cfg(target_os = "linux")]
        if let Some(ref file) = self.file
            && self.byte_len > 0
        {
            fadvise_dont_need(file, self.byte_start as u64, self.byte_len as u64);
        }
    }

    #[cfg(not(unix))]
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
            #[cfg(target_os = "linux")]
            file: None,
            byte_start: 0,
            byte_len,
            shape,
        }
    }
}

/// Source file fingerprint recorded in the `.w8_r16` sidecar header for staleness detection.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SourceShardFingerprint {
    pub filename: String,
    pub len: u64,
    pub mtime_sec: i64,
    pub mtime_nsec: u32,
}

/// Summary of filtered `.w8_g64` tensors and their source files discovered without mapping shards.
#[derive(Debug, Clone)]
pub struct W8SourceManifest {
    pub source_shards: Vec<SourceShardFingerprint>,
    pub w8_tensor_names: Vec<String>,
}

pub(crate) struct StoreTensorInfo<'a> {
    pub shard_idx: usize,
    pub byte_start: u64,
    pub byte_len: usize,
    pub dtype: &'a str,
    pub shape: &'a [usize],
}

fn file_mtime(meta: &Metadata) -> (i64, u32) {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        (meta.mtime(), meta.mtime_nsec() as u32)
    }
    #[cfg(not(unix))]
    {
        use std::time::UNIX_EPOCH;
        match meta.modified() {
            Ok(t) => match t.duration_since(UNIX_EPOCH) {
                Ok(d) => (d.as_secs() as i64, d.subsec_nanos()),
                Err(err) => {
                    let d = err.duration();
                    if d.subsec_nanos() == 0 {
                        (-(d.as_secs() as i64), 0)
                    } else {
                        (-(d.as_secs() as i64) - 1, 1_000_000_000 - d.subsec_nanos())
                    }
                }
            },
            Err(_) => (0, 0),
        }
    }
}

fn shard_fingerprint(filename: String, meta: &Metadata) -> SourceShardFingerprint {
    let (mtime_sec, mtime_nsec) = file_mtime(meta);
    SourceShardFingerprint {
        filename,
        len: meta.len(),
        mtime_sec,
        mtime_nsec,
    }
}

struct ShardResolver {
    canon_snapshot: PathBuf,
    hf_blobs_dir: Option<PathBuf>,
    hf_hub_blobs_dir: Option<PathBuf>,
}

impl ShardResolver {
    fn new(snapshot_dir: &Path) -> Result<Self, InferError> {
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
        Ok(Self {
            canon_snapshot,
            hf_blobs_dir,
            hf_hub_blobs_dir,
        })
    }

    fn resolve(&self, snapshot_dir: &Path, shard_name: &str) -> Result<PathBuf, InferError> {
        let shard_rel = Path::new(shard_name);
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
        let allowed = canon_shard.starts_with(&self.canon_snapshot)
            || self
                .hf_blobs_dir
                .as_ref()
                .is_some_and(|blobs| canon_shard.starts_with(blobs))
            || self
                .hf_hub_blobs_dir
                .as_ref()
                .is_some_and(|blobs| canon_shard.starts_with(blobs));
        if !allowed {
            return Err(InferError::InvalidWeights(format!(
                "safetensors shard path escapes snapshot dir: {shard_name:?}"
            )));
        }
        Ok(canon_shard)
    }
}

fn read_safetensors_header(
    file: &mut File,
    shard_name: &str,
    shard_path: &Path,
    file_len: u64,
) -> Result<(u64, serde_json::Map<String, serde_json::Value>), InferError> {
    if file_len < 8 {
        return Err(InferError::InvalidWeights(format!(
            "safetensors shard too small: {}",
            shard_path.display()
        )));
    }
    let mut hlen_buf = [0u8; 8];
    file.read_exact(&mut hlen_buf)?;
    let hlen_u64 = u64::from_le_bytes(hlen_buf);
    let data_base = 8u64.checked_add(hlen_u64).ok_or_else(|| {
        InferError::InvalidWeights(format!("header overflow in {shard_name}"))
    })?;
    if data_base > file_len {
        return Err(InferError::InvalidWeights(format!(
            "truncated header in {shard_name}: {data_base} > {file_len}"
        )));
    }
    let hlen = usize::try_from(hlen_u64).map_err(|_| {
        InferError::InvalidWeights(format!("header too large in {shard_name}"))
    })?;
    let mut hdr_bytes = vec![0u8; hlen];
    file.read_exact(&mut hdr_bytes)?;
    let header: serde_json::Map<String, serde_json::Value> =
        serde_json::from_slice(&hdr_bytes)?;
    Ok((data_base, header))
}

/// Inspect a checkpoint directory for filtered `.w8_g64` tensors and collect source file
/// fingerprints without opening or memory-mapping any weight payload data.
///
/// Returns `Ok(None)` when the checkpoint contains no matching `.w8_g64` tensors (e.g. BF16
/// or FWHT-only checkpoints).
pub fn inspect_w8_sources(
    snapshot_dir: &Path,
    filter: impl Fn(&str) -> bool,
) -> Result<Option<W8SourceManifest>, InferError> {
    inspect_sources_by_suffix(snapshot_dir, filter, ".w8_g64")
}

/// Inspect a checkpoint directory for filtered `.fwht_w8_rc` tensors and collect source file
/// fingerprints without opening or memory-mapping any weight payload data.
pub fn inspect_fwht_w8_rc_sources(
    snapshot_dir: &Path,
    filter: impl Fn(&str) -> bool,
) -> Result<Option<W8SourceManifest>, InferError> {
    inspect_sources_by_suffix(snapshot_dir, filter, ".fwht_w8_rc")
}

fn inspect_sources_by_suffix(
    snapshot_dir: &Path,
    filter: impl Fn(&str) -> bool,
    suffix: &str,
) -> Result<Option<W8SourceManifest>, InferError> {
    let index_path = snapshot_dir.join("model.safetensors.index.json");
    if index_path.is_file() {
        let index_meta = fs::metadata(&index_path)?;
        let index: SafetensorsIndex =
            serde_json::from_str(&fs::read_to_string(&index_path)?)?;
        let mut w8_shards = BTreeSet::new();
        let mut w8_tensor_names = Vec::new();
        for (name, shard) in index.weight_map {
            if filter(&name) && name.ends_with(suffix) {
                w8_shards.insert(shard);
                w8_tensor_names.push(name);
            }
        }
        if w8_tensor_names.is_empty() {
            return Ok(None);
        }
        w8_tensor_names.sort();
        let resolver = ShardResolver::new(snapshot_dir)?;
        let mut source_shards = Vec::with_capacity(w8_shards.len() + 1);
        source_shards.push(shard_fingerprint(
            "model.safetensors.index.json".to_owned(),
            &index_meta,
        ));
        for shard_name in w8_shards {
            let canon_shard = resolver.resolve(snapshot_dir, &shard_name)?;
            let meta = fs::metadata(&canon_shard)?;
            source_shards.push(shard_fingerprint(shard_name, &meta));
        }
        source_shards.sort_by(|a, b| a.filename.cmp(&b.filename));
        return Ok(Some(W8SourceManifest {
            source_shards,
            w8_tensor_names,
        }));
    }

    let single_path = snapshot_dir.join("model.safetensors");
    if !single_path.is_file() {
        return Err(InferError::InvalidWeights(format!(
            "neither model.safetensors.index.json nor model.safetensors found in {}",
            snapshot_dir.display()
        )));
    }
    let resolver = ShardResolver::new(snapshot_dir)?;
    let canon_shard = resolver.resolve(snapshot_dir, "model.safetensors")?;
    let mut file = File::open(&canon_shard)?;
    let meta = file.metadata()?;
    let (_, header) = read_safetensors_header(&mut file, "model.safetensors", &single_path, meta.len())?;
    let mut w8_tensor_names: Vec<String> = header
        .into_iter()
        .map(|(name, _)| name)
        .filter(|name| name != "__metadata__" && filter(name) && name.ends_with(suffix))
        .collect();
    if w8_tensor_names.is_empty() {
        return Ok(None);
    }
    w8_tensor_names.sort();
    Ok(Some(W8SourceManifest {
        source_shards: vec![shard_fingerprint("model.safetensors".to_owned(), &meta)],
        w8_tensor_names,
    }))
}

/// Memory-mapped and/or `pread`-backed collection of sharded safetensors tensors filtered to what inference needs.
pub struct SafetensorsStore {
    tensors: HashMap<String, TensorEntry>,
    shards: Vec<ShardMmap>,
}

impl SafetensorsStore {
    /// Memory-map only shards containing tensors for which `filter(tensor_name)` returns true.
    pub fn open(snapshot_dir: &Path, filter: impl Fn(&str) -> bool) -> Result<Self, InferError> {
        Self::open_with_pread(snapshot_dir, filter, |_| false, false)
    }

    /// Open shards matching `filter`, reading tensors where `is_pread(name)` returns true via
    /// positional `pread` file handles (without creating an `mmap` for `pread`-only shards).
    /// When `repack_w8` is true (and AVX-512 VNNI is available), W8 source shards receive
    /// sequential/lookahead hints and Linux page-cache eviction once repacked.
    pub fn open_with_pread(
        snapshot_dir: &Path,
        filter: impl Fn(&str) -> bool,
        is_pread: impl Fn(&str) -> bool,
        repack_w8: bool,
    ) -> Result<Self, InferError> {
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

        let resolver = ShardResolver::new(snapshot_dir)?;
        let mut tensors = HashMap::with_capacity(expected_keys.len());
        let mut shards = Vec::new();
        let will_repack_w8 = repack_w8 && crate::quant::has_avx512_vnni();

        struct ParsedTensor {
            name: String,
            byte_start: u64,
            byte_len: usize,
            dtype: String,
            shape: Vec<usize>,
            use_pread: bool,
        }

        for shard_name in shard_files {
            let shard_path = snapshot_dir.join(&shard_name);
            let canon_shard = resolver.resolve(snapshot_dir, &shard_name)?;
            let mut file = File::open(&canon_shard)?;
            let file_len = file.metadata()?.len();
            let (data_base, header) =
                read_safetensors_header(&mut file, &shard_name, &shard_path, file_len)?;

            let mut parsed = Vec::new();
            let mut needs_mmap = false;
            let mut needs_file = false;
            let mut has_w8 = false;
            let mut w8_bytes = 0usize;
            let mut bf16_weight_bytes = 0usize;

            for (name, val) in header {
                if name == "__metadata__" || !filter(&name) {
                    continue;
                }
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
                if byte_end < byte_start || byte_end > file_len {
                    return Err(InferError::InvalidWeights(format!(
                        "invalid data_offsets [{off0}, {off1}] for {name} in {shard_name}"
                    )));
                }
                let byte_len = usize::try_from(byte_end - byte_start).map_err(|_| {
                    InferError::InvalidWeights(format!(
                        "tensor {name} size exceeds usize in {shard_name}"
                    ))
                })?;
                let use_pread = is_pread(&name);
                if use_pread {
                    needs_file = true;
                } else {
                    needs_mmap = true;
                    if name.ends_with(".w8_g64") || name.ends_with(".fwht_w8_rc") {
                        has_w8 = true;
                        w8_bytes = w8_bytes.saturating_add(byte_len);
                    } else if meta.dtype == "BF16"
                        && meta.shape.len() >= 2
                        && name != "model.language_model.embed_tokens.weight"
                        && !name.contains("ngram_embedding")
                    {
                        bf16_weight_bytes = bf16_weight_bytes.saturating_add(byte_len);
                    }
                }
                parsed.push(ParsedTensor {
                    name,
                    byte_start,
                    byte_len,
                    dtype: meta.dtype,
                    shape: meta.shape,
                    use_pread,
                });
            }

            #[cfg(target_os = "linux")]
            let keep_w8_file = needs_mmap && has_w8 && will_repack_w8;
            #[cfg(not(target_os = "linux"))]
            let keep_w8_file = false;

            let mmap_with_idx = if needs_mmap {
                // SAFETY: The file is opened read-only and weight shards are immutable model artifacts.
                let mmap = Arc::new(unsafe { MmapOptions::new().map(&file)? });
                let shard_sequential = has_w8 && w8_bytes > bf16_weight_bytes && will_repack_w8;
                if shard_sequential {
                    #[cfg(unix)]
                    let _ = mmap.advise(Advice::Sequential);
                } else if bf16_weight_bytes > 0 {
                    #[cfg(target_os = "linux")]
                    let _ = mmap.advise(Advice::HugePage);
                }
                let shard_idx = shards.len();
                shards.push(ShardMmap {
                    mmap: Arc::downgrade(&mmap),
                    #[cfg(target_os = "linux")]
                    w8_file: None,
                    is_w8_dominated: has_w8 && w8_bytes > bf16_weight_bytes,
                    willneed_issued: false,
                });
                Some((mmap, shard_idx, shard_sequential))
            } else {
                None
            };

            let shared_file = if needs_file || keep_w8_file {
                #[cfg(unix)]
                let sf = Arc::new(file);
                #[cfg(not(unix))]
                let sf = Arc::new(std::sync::Mutex::new(file));
                Some(sf)
            } else {
                None
            };

            #[cfg(target_os = "linux")]
            if keep_w8_file
                && let Some((_, shard_idx, _)) = mmap_with_idx
            {
                shards[shard_idx].w8_file = shared_file.as_ref().map(Arc::clone);
            }

            for t in parsed {
                let backing = if t.use_pread {
                    TensorBacking::File(Arc::clone(shared_file.as_ref().unwrap()))
                } else {
                    let (ref mmap, shard_idx, shard_sequential) = *mmap_with_idx.as_ref().unwrap();
                    let start = usize::try_from(t.byte_start).map_err(|_| {
                        InferError::InvalidWeights(format!(
                            "tensor {} offset exceeds usize in {shard_name}",
                            t.name
                        ))
                    })?;
                    #[cfg(unix)]
                    if t.name.contains("ngram_embedding") {
                        let _ = mmap.advise_range(Advice::Random, start, t.byte_len);
                    } else if !shard_sequential
                        && will_repack_w8
                        && (t.name.ends_with(".w8_g64") || t.name.ends_with(".fwht_w8_rc"))
                    {
                        let _ = mmap.advise_range(Advice::Sequential, start, t.byte_len);
                    }
                    let _ = (start, shard_sequential);
                    TensorBacking::Mmap {
                        mmap: Arc::clone(mmap),
                        shard_idx,
                    }
                };
                tensors.insert(
                    t.name,
                    TensorEntry {
                        backing,
                        byte_start: t.byte_start,
                        byte_len: t.byte_len,
                        dtype: t.dtype,
                        shape: t.shape,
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

        Ok(Self { tensors, shards })
    }

    /// Return whether `name` is present in this store.
    pub fn contains(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    #[cfg(test)]
    pub(crate) fn shard_count(&self) -> usize {
        self.shards.len()
    }

    pub(crate) fn mmap_tensor_info(&self, name: &str) -> Option<StoreTensorInfo<'_>> {
        let entry = self.tensors.get(name)?;
        let shard_idx = match entry.backing {
            TensorBacking::Mmap { shard_idx, .. } => shard_idx,
            TensorBacking::File(_) => return None,
        };
        Some(StoreTensorInfo {
            shard_idx,
            byte_start: entry.byte_start,
            byte_len: entry.byte_len,
            dtype: &entry.dtype,
            shape: &entry.shape,
        })
    }

    /// Fetch a raw `U8` tensor and validate its exact shape and byte size.
    pub fn u8_tensor(
        &self,
        name: &str,
        expected_shape: &[usize],
    ) -> Result<RawBytesTensor, InferError> {
        let entry = self.entry(name)?;
        validate_u8_entry(name, entry, expected_shape)?;
        let (mmap, byte_start) = entry_mmap(name, entry)?;
        Ok(RawBytesTensor {
            mmap: Arc::clone(mmap),
            #[cfg(target_os = "linux")]
            file: None,
            byte_start,
            byte_len: entry.byte_len,
            shape: entry.shape.clone(),
        })
    }

    /// Consume a raw `U8` tensor from the store, dropping its store-held shard reference so
    /// repacked W8-only shards can unmap immediately, evicting any completed W8-only shards from
    /// Linux page cache via `posix_fadvise(POSIX_FADV_DONTNEED)`, and issuing 1-shard-ahead
    /// `WillNeed` lookahead on the next W8 shard when repacking to `W8R16`.
    pub fn take_u8_tensor(
        &mut self,
        name: &str,
        expected_shape: &[usize],
    ) -> Result<RawBytesTensor, InferError> {
        {
            let entry = self.entry(name)?;
            validate_u8_entry(name, entry, expected_shape)?;
            let _ = entry_mmap(name, entry)?;
        }
        let entry = self.tensors.remove(name).unwrap();
        let (mmap, shard_idx) = match entry.backing {
            TensorBacking::Mmap { mmap, shard_idx } => (mmap, shard_idx),
            TensorBacking::File(_) => unreachable!("validated mmap backing above"),
        };
        let is_w8_repack = name.ends_with(".w8_g64") && crate::quant::has_avx512_vnni();
        if is_w8_repack {
            self.evict_finished_w8_shards();
            self.prefetch_w8_shards(shard_idx);
        }
        #[cfg(target_os = "linux")]
        let file = if is_w8_repack {
            self.shards[shard_idx].w8_file.as_ref().map(Arc::clone)
        } else {
            None
        };
        Ok(RawBytesTensor {
            mmap,
            #[cfg(target_os = "linux")]
            file,
            byte_start: entry.byte_start as usize,
            byte_len: entry.byte_len,
            shape: entry.shape,
        })
    }

    /// Fetch a raw `I8` tensor and validate its exact shape and byte size.
    pub fn i8_tensor(
        &self,
        name: &str,
        expected_shape: &[usize],
    ) -> Result<RawBytesTensor, InferError> {
        let entry = self.entry(name)?;
        validate_i8_entry(name, entry, expected_shape)?;
        let (mmap, byte_start) = entry_mmap(name, entry)?;
        Ok(RawBytesTensor {
            mmap: Arc::clone(mmap),
            #[cfg(target_os = "linux")]
            file: None,
            byte_start,
            byte_len: entry.byte_len,
            shape: entry.shape.clone(),
        })
    }

    /// Consume a raw `I8` tensor from the store, applying the same shard eviction and lookahead
    /// hints as [`Self::take_u8_tensor`] when repacking `.fwht_w8_rc` tensors on AVX-512 VNNI.
    pub fn take_i8_tensor(
        &mut self,
        name: &str,
        expected_shape: &[usize],
    ) -> Result<RawBytesTensor, InferError> {
        {
            let entry = self.entry(name)?;
            validate_i8_entry(name, entry, expected_shape)?;
            let _ = entry_mmap(name, entry)?;
        }
        let entry = self.tensors.remove(name).unwrap();
        let (mmap, shard_idx) = match entry.backing {
            TensorBacking::Mmap { mmap, shard_idx } => (mmap, shard_idx),
            TensorBacking::File(_) => unreachable!("validated mmap backing above"),
        };
        let is_rc_repack = name.ends_with(".fwht_w8_rc") && crate::quant::has_avx512_vnni();
        if is_rc_repack {
            self.evict_finished_w8_shards();
            self.prefetch_w8_shards(shard_idx);
        }
        #[cfg(target_os = "linux")]
        let file = if is_rc_repack {
            self.shards[shard_idx].w8_file.as_ref().map(Arc::clone)
        } else {
            None
        };
        Ok(RawBytesTensor {
            mmap,
            #[cfg(target_os = "linux")]
            file,
            byte_start: entry.byte_start as usize,
            byte_len: entry.byte_len,
            shape: entry.shape,
        })
    }

    pub(crate) fn evict_finished_w8_shards(&mut self) {
        #[cfg(target_os = "linux")]
        for shard in &mut self.shards {
            if shard.mmap.strong_count() == 0
                && let Some(file) = shard.w8_file.take()
            {
                fadvise_dont_need(&file, 0, 0);
            }
        }
    }

    fn prefetch_w8_shards(&mut self, cur_shard: usize) {
        let cur = &mut self.shards[cur_shard];
        if cur.is_w8_dominated && !cur.willneed_issued {
            cur.willneed_issued = true;
            #[cfg(unix)]
            if let Some(cur_mmap) = cur.mmap.upgrade() {
                let _ = cur_mmap.advise(Advice::WillNeed);
            }
        }
        if let Some(next_shard) = self.shards[cur_shard + 1..]
            .iter_mut()
            .find(|s| s.is_w8_dominated)
            && !next_shard.willneed_issued
        {
            next_shard.willneed_issued = true;
            #[cfg(unix)]
            if let Some(next_mmap) = next_shard.mmap.upgrade() {
                let _ = next_mmap.advise(Advice::WillNeed);
            }
        }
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
        let (mmap, byte_start) = entry_mmap(name, entry)?;
        let raw = &mmap[byte_start..byte_start + entry.byte_len];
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

    /// Fetch a 2D `pread`-backed BF16 tensor with known column count and return `(tensor, rows)`.
    pub fn file_bf16_matrix_cols(
        &self,
        name: &str,
        expected_cols: usize,
    ) -> Result<(FileBf16Tensor, usize), InferError> {
        let entry = self.entry(name)?;
        if entry.shape.len() != 2 || entry.shape[1] != expected_cols || entry.shape[0] == 0 {
            return Err(InferError::ShapeMismatch(format!(
                "tensor {name}: expected shape [N>0, {expected_cols}], got {:?}",
                entry.shape
            )));
        }
        validate_bf16_entry(name, entry)?;
        let file = match &entry.backing {
            TensorBacking::File(file) => Arc::clone(file),
            TensorBacking::Mmap { .. } => {
                return Err(InferError::InvalidWeights(format!(
                    "tensor {name}: expected file-backed pread tensor, got mmap"
                )));
            }
        };
        let rows = entry.shape[0];
        Ok((
            FileBf16Tensor {
                file,
                byte_start: entry.byte_start,
                byte_len: entry.byte_len,
                shape: entry.shape.clone(),
            },
            rows,
        ))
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
        let (mmap, byte_start) = entry_mmap(name, entry)?;
        let raw = &mmap[byte_start..byte_start + entry.byte_len];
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
        validate_bf16_entry(name, entry)?;
        let (mmap, byte_start) = entry_mmap(name, entry)?;
        Ok(Bf16Tensor {
            mmap: Arc::clone(mmap),
            byte_start,
            byte_len: entry.byte_len,
            shape: entry.shape.clone(),
        })
    }
}

impl Drop for SafetensorsStore {
    fn drop(&mut self) {
        // Drop store-held `Arc<Mmap>` refs first so any W8-only shards (including shards whose
        // only non-W8 tensors were copied into `Vec<f32>`) reach strong_count == 0 and get
        // whole-file `POSIX_FADV_DONTNEED` eviction before closing their FDs.
        self.tensors.clear();
        self.evict_finished_w8_shards();
    }
}

fn validate_u8_entry(
    name: &str,
    entry: &TensorEntry,
    expected_shape: &[usize],
) -> Result<(), InferError> {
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
    Ok(())
}

fn validate_i8_entry(
    name: &str,
    entry: &TensorEntry,
    expected_shape: &[usize],
) -> Result<(), InferError> {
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
    Ok(())
}

fn validate_bf16_entry(name: &str, entry: &TensorEntry) -> Result<(), InferError> {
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
    Ok(())
}

fn entry_mmap<'a>(name: &str, entry: &'a TensorEntry) -> Result<(&'a Arc<Mmap>, usize), InferError> {
    match &entry.backing {
        TensorBacking::Mmap { mmap, .. } => Ok((mmap, entry.byte_start as usize)),
        TensorBacking::File(_) => Err(InferError::InvalidWeights(format!(
            "tensor {name}: expected mmap-backed tensor, got file-backed pread tensor"
        ))),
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

    fn temp_dir(label: &str) -> crate::test_tmp::TestTempDir {
        crate::test_tmp::TestTempDir::new(&format!("droska_st_{label}"))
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
    }

    #[test]
    fn ple_pread_matches_mmap_byte_for_byte_without_mmapping_ple_shards() {
        let dir = temp_dir("ple_pread");
        let rows = 19usize;
        let cols = 16usize;
        let mut s0_bytes = Vec::with_capacity(rows * cols * 2);
        let mut s1_bytes = Vec::with_capacity(rows * cols * 2);
        for i in 0..(rows * cols) {
            let v0 = ((i * 131 + 17) as u16) ^ 0x3C00;
            let v1 = ((i * 257 + 53) as u16) ^ 0xBF00;
            s0_bytes.extend_from_slice(&v0.to_le_bytes());
            s1_bytes.extend_from_slice(&v1.to_le_bytes());
        }
        let s0_name = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight";
        let s1_name = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_1.weight";
        let emb_name = "model.language_model.embed_tokens.weight";
        let emb_bytes: Vec<u8> = (0u8..64).collect();

        write_safetensors(
            &dir.join("model-00001-of-00003.safetensors"),
            serde_json::json!({
                emb_name: { "dtype": "BF16", "shape": [4, 8], "data_offsets": [0, 64] }
            }),
            &emb_bytes,
        );
        write_safetensors(
            &dir.join("model-00002-of-00003.safetensors"),
            serde_json::json!({
                s0_name: { "dtype": "BF16", "shape": [rows, cols], "data_offsets": [0, s0_bytes.len()] }
            }),
            &s0_bytes,
        );
        write_safetensors(
            &dir.join("model-00003-of-00003.safetensors"),
            serde_json::json!({
                s1_name: { "dtype": "BF16", "shape": [rows, cols], "data_offsets": [0, s1_bytes.len()] }
            }),
            &s1_bytes,
        );
        fs::write(
            dir.join("model.safetensors.index.json"),
            serde_json::json!({
                "weight_map": {
                    emb_name: "model-00001-of-00003.safetensors",
                    s0_name: "model-00002-of-00003.safetensors",
                    s1_name: "model-00003-of-00003.safetensors"
                }
            })
            .to_string(),
        )
        .unwrap();

        let mmap_store = SafetensorsStore::open(&dir, |_| true).unwrap();
        let pread_store = SafetensorsStore::open_with_pread(
            &dir,
            |_| true,
            |name| name.contains(".ple.ple_embedding.ngram_embedding."),
            false,
        )
        .unwrap();
        // Only shard 1 (embed_tokens) should be mmap'd; the two PLE-only shards must not be mmap'd.
        assert_eq!(mmap_store.shards.len(), 3);
        assert_eq!(pread_store.shards.len(), 1);

        let emb = pread_store.bf16_tensor(emb_name, &[4, 8]).unwrap();
        emb.advise_random();
        assert_eq!(emb.bytes(), emb_bytes.as_slice());

        for name in [s0_name, s1_name] {
            let (mm, mm_rows) = mmap_store.bf16_matrix_cols(name, cols).unwrap();
            let (pr, pr_rows) = pread_store.file_bf16_matrix_cols(name, cols).unwrap();
            assert_eq!(mm_rows, rows);
            assert_eq!(pr_rows, rows);

            let mut row_buf = vec![0u8; cols * 2];
            for r in 0..rows {
                pr.read_row_bytes(r, cols, &mut row_buf).unwrap();
                assert_eq!(
                    row_buf.as_slice(),
                    mm.row_bytes(r, cols),
                    "{name} row {r} mismatch between pread and mmap"
                );
            }

            let mut slice_buf = vec![0u8; 37];
            pr.read_bytes_at(13, &mut slice_buf).unwrap();
            assert_eq!(slice_buf.as_slice(), &mm.bytes()[13..50]);
        }

        // Opening a PLE-only store creates zero mmaps.
        let ple_only = SafetensorsStore::open_with_pread(
            &dir,
            |name| name.contains(".ple.ple_embedding.ngram_embedding."),
            |_| true,
            false,
        )
        .unwrap();
        assert!(ple_only.shards.is_empty());
    }

    #[test]
    fn w8_repack_drops_unused_source_shard_vma_while_preserving_live_bf16_shard() {
        use crate::quant::{ExpertWeight, LinearWeight, w8_row_bytes};

        let dir = temp_dir("drop_vma");
        let rows = 32usize;
        let cols = 64usize;
        let num_experts = 2usize;
        let rb = w8_row_bytes(cols);
        let w8_lin_bytes: Vec<u8> = (0usize..(rows * rb))
            .map(|i| (i.wrapping_mul(37) & 0xff) as u8)
            .collect();
        let w8_exp_bytes: Vec<u8> = (0usize..(num_experts * rows * rb))
            .map(|i| (i.wrapping_mul(53) & 0xff) as u8)
            .collect();
        let bf16_bytes: Vec<u8> = (0usize..(16 * 16 * 2))
            .map(|i| (i.wrapping_mul(13) & 0xff) as u8)
            .collect();

        write_safetensors(
            &dir.join("model-00001-of-00003.safetensors"),
            serde_json::json!({
                "w.weight.w8_g64": { "dtype": "U8", "shape": [rows, rb], "data_offsets": [0, w8_lin_bytes.len()] }
            }),
            &w8_lin_bytes,
        );
        write_safetensors(
            &dir.join("model-00002-of-00003.safetensors"),
            serde_json::json!({
                "exp.weight.w8_g64": { "dtype": "U8", "shape": [num_experts, rows, rb], "data_offsets": [0, w8_exp_bytes.len()] }
            }),
            &w8_exp_bytes,
        );
        write_safetensors(
            &dir.join("model-00003-of-00003.safetensors"),
            serde_json::json!({
                "gate.weight": { "dtype": "BF16", "shape": [16, 16], "data_offsets": [0, bf16_bytes.len()] }
            }),
            &bf16_bytes,
        );
        fs::write(
            dir.join("model.safetensors.index.json"),
            serde_json::json!({
                "weight_map": {
                    "w.weight.w8_g64": "model-00001-of-00003.safetensors",
                    "exp.weight.w8_g64": "model-00002-of-00003.safetensors",
                    "gate.weight": "model-00003-of-00003.safetensors"
                }
            })
            .to_string(),
        )
        .unwrap();

        let mut store = SafetensorsStore::open_with_pread(&dir, |_| true, |_| false, true).unwrap();
        assert_eq!(store.shards.len(), 3);
        let weak_w8_shard0 = Weak::clone(&store.shards[0].mmap);
        let weak_w8_shard1 = Weak::clone(&store.shards[1].mmap);
        let weak_bf16_shard = Weak::clone(&store.shards[2].mmap);
        assert!(weak_w8_shard0.strong_count() >= 1);
        assert!(weak_w8_shard1.strong_count() >= 1);
        assert!(weak_bf16_shard.strong_count() >= 1);

        let w8_raw = store.take_u8_tensor("w.weight.w8_g64", &[rows, rb]).unwrap();
        let w_lin = LinearWeight::from_w8_g64(w8_raw, rows, cols);
        if crate::quant::has_avx512_vnni() {
            assert!(store.shards[0].willneed_issued);
            assert!(store.shards[1].willneed_issued);
            assert!(!store.shards[2].willneed_issued);
            assert_eq!(
                weak_w8_shard0.strong_count(),
                0,
                "W8-only linear source shard mmap must drop immediately once repacked into W8R16"
            );
        }

        let exp_raw = store
            .take_u8_tensor("exp.weight.w8_g64", &[num_experts, rows, rb])
            .unwrap();
        #[cfg(target_os = "linux")]
        if crate::quant::has_avx512_vnni() {
            assert!(
                store.shards[0].w8_file.is_none(),
                "completed W8-only shard 0 FD must be fadvise-evicted and released"
            );
        }
        let w_exp = ExpertWeight::from_w8_g64(exp_raw, num_experts, rows, cols);
        if matches!(w_exp, ExpertWeight::W8R16 { .. }) {
            assert_eq!(
                weak_w8_shard1.strong_count(),
                0,
                "W8-only expert source shard mmap must drop immediately once repacked into W8R16"
            );
        }

        let gate = store.bf16_tensor("gate.weight", &[16, 16]).unwrap();
        drop(store);
        assert_eq!(
            weak_bf16_shard.strong_count(),
            1,
            "shard backing live Bf16Tensor must remain mapped"
        );
        assert_eq!(gate.bytes(), bf16_bytes.as_slice());

        drop(gate);
        assert_eq!(weak_bf16_shard.strong_count(), 0);
        drop(w_lin);
        drop(w_exp);
    }
}
