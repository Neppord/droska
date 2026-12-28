//! Device-local VRAM slab allocator (`BDA`), staging transfers, and W4 GPU split layout helper.

use std::sync::{Arc, Mutex};

use ash::vk;

use crate::error::InferError;
use crate::quant::{FWHT_W4_BLOCK_BYTES, FWHT_W4_GROUP, W8_BLOCK_BYTES, W8_GROUP};

use super::cmd::CmdRecorder;
use super::device::{VulkanContext, vk_err};

pub const DEFAULT_SLAB_BYTES: u64 = 256 * 1024 * 1024;
pub const TEST_SLAB_BYTES: u64 = 16 * 1024 * 1024;
pub const MAX_STAGING_CHUNK_BYTES: u64 = 32 * 1024 * 1024;
const SUBALLOC_ALIGN: u64 = 64;

#[inline]
fn align_up(val: u64, align: u64) -> u64 {
    debug_assert!(align.is_power_of_two());
    let mask = align - 1;
    (val + mask) & !mask
}

/// 64-byte-aligned sub-allocation inside a `DEVICE_LOCAL` Vulkan slab.
#[derive(Debug, Clone, Copy)]
pub struct GpuBuffer {
    pub buffer: vk::Buffer,
    pub offset: u64,
    pub size: u64,
    pub device_address: u64,
    pub slab_idx: usize,
}

struct VramSlab {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    capacity: u64,
    cursor: u64,
    base_address: u64,
}

/// Device-local slab allocator keeping `vkAllocateMemory` count small and exposing 64B-aligned BDA addresses.
pub struct VramAllocator {
    ctx: Arc<VulkanContext>,
    slab_bytes: u64,
    slabs: Vec<VramSlab>,
}

impl VramAllocator {
    pub fn new(ctx: Arc<VulkanContext>, slab_bytes: u64) -> Self {
        assert!(slab_bytes >= SUBALLOC_ALIGN);
        Self {
            ctx,
            slab_bytes,
            slabs: Vec::new(),
        }
    }

    pub fn alloc(&mut self, byte_len: u64) -> Result<GpuBuffer, InferError> {
        let size = align_up(byte_len.max(SUBALLOC_ALIGN), SUBALLOC_ALIGN);
        for (idx, slab) in self.slabs.iter_mut().enumerate() {
            let off = align_up(slab.cursor, SUBALLOC_ALIGN);
            if off.saturating_add(size) <= slab.capacity {
                slab.cursor = off + size;
                return Ok(GpuBuffer {
                    buffer: slab.buffer,
                    offset: off,
                    size,
                    device_address: slab.base_address + off,
                    slab_idx: idx,
                });
            }
        }
        let cap = self.slab_bytes.max(size);
        let dev = self.ctx.device();
        let buf_info = vk::BufferCreateInfo::default()
            .size(cap)
            .usage(
                vk::BufferUsageFlags::STORAGE_BUFFER
                    | vk::BufferUsageFlags::TRANSFER_SRC
                    | vk::BufferUsageFlags::TRANSFER_DST
                    | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
            )
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let buffer = unsafe { dev.create_buffer(&buf_info, None) }
            .map_err(|e| vk_err("create_buffer (vram)", e))?;
        let req = unsafe { dev.get_buffer_memory_requirements(buffer) };
        let mem_type = match self
            .ctx
            .find_memory_type(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL)
        {
            Ok(mt) => mt,
            Err(err) => {
                unsafe { dev.destroy_buffer(buffer, None) };
                return Err(err);
            }
        };
        let mut alloc_flags = vk::MemoryAllocateFlagsInfo::default()
            .flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let alloc_info = vk::MemoryAllocateInfo::default()
            .push_next(&mut alloc_flags)
            .allocation_size(req.size)
            .memory_type_index(mem_type);
        let memory = match unsafe { dev.allocate_memory(&alloc_info, None) } {
            Ok(m) => m,
            Err(e) => {
                unsafe { dev.destroy_buffer(buffer, None) };
                return Err(vk_err("allocate_memory (vram)", e));
            }
        };
        if let Err(e) = unsafe { dev.bind_buffer_memory(buffer, memory, 0) } {
            unsafe {
                dev.destroy_buffer(buffer, None);
                dev.free_memory(memory, None);
            }
            return Err(vk_err("bind_buffer_memory (vram)", e));
        }
        let addr_info = vk::BufferDeviceAddressInfo::default().buffer(buffer);
        let base_address = unsafe { dev.get_buffer_device_address(&addr_info) };
        assert_eq!(base_address % SUBALLOC_ALIGN, 0, "VRAM slab address not 64B aligned");

        let slab_idx = self.slabs.len();
        self.slabs.push(VramSlab {
            buffer,
            memory,
            capacity: cap,
            cursor: size,
            base_address,
        });
        Ok(GpuBuffer {
            buffer,
            offset: 0,
            size,
            device_address: base_address,
            slab_idx,
        })
    }

    pub fn upload_bytes(
        &self,
        staging: &mut StagingBuffer,
        cmd: &mut CmdRecorder,
        dst: &GpuBuffer,
        data: &[u8],
    ) -> Result<(), InferError> {
        upload_raw_buffer(staging, cmd, dst.buffer, dst.offset, dst.size, data)
    }

    pub fn download_bytes(
        &self,
        staging: &mut StagingBuffer,
        cmd: &mut CmdRecorder,
        src: &GpuBuffer,
        out: &mut [u8],
    ) -> Result<(), InferError> {
        download_raw_buffer(staging, cmd, src.buffer, src.offset, src.size, out)
    }

    pub fn allocated_bytes(&self) -> u64 {
        self.slabs.iter().map(|s| s.capacity).sum()
    }
}

pub fn upload_raw_buffer(
    staging: &mut StagingBuffer,
    cmd: &mut CmdRecorder,
    dst_buffer: vk::Buffer,
    dst_offset: u64,
    dst_size: u64,
    data: &[u8],
) -> Result<(), InferError> {
    if data.is_empty() {
        return Ok(());
    }
    let total = data.len() as u64;
    assert!(total <= dst_size, "upload {total} B exceeds buffer size {dst_size}");
    let chunk_cap = total.min(MAX_STAGING_CHUNK_BYTES);
    staging.ensure(chunk_cap)?;
    let mut off = 0usize;
    while off < data.len() {
        let end = (off + MAX_STAGING_CHUNK_BYTES as usize).min(data.len());
        let len = (end - off) as u64;
        staging.write_slice(0, &data[off..end]);
        cmd.begin()?;
        cmd.copy_buffer(staging.buffer(), 0, dst_buffer, dst_offset + off as u64, len);
        cmd.submit_and_wait()?;
        off = end;
    }
    Ok(())
}

pub fn download_raw_buffer(
    staging: &mut StagingBuffer,
    cmd: &mut CmdRecorder,
    src_buffer: vk::Buffer,
    src_offset: u64,
    src_size: u64,
    out: &mut [u8],
) -> Result<(), InferError> {
    if out.is_empty() {
        return Ok(());
    }
    let total = out.len() as u64;
    assert!(total <= src_size, "download {total} B exceeds buffer size {src_size}");
    let chunk_cap = total.min(MAX_STAGING_CHUNK_BYTES);
    staging.ensure(chunk_cap)?;
    let mut off = 0usize;
    while off < out.len() {
        let end = (off + MAX_STAGING_CHUNK_BYTES as usize).min(out.len());
        let len = (end - off) as u64;
        cmd.begin()?;
        cmd.copy_buffer(src_buffer, src_offset + off as u64, staging.buffer(), 0, len);
        cmd.submit_and_wait()?;
        staging.read_slice(0, &mut out[off..end]);
        off = end;
    }
    Ok(())
}

/// Standalone `DEVICE_LOCAL` buffer (including `INDIRECT_BUFFER` and `SHADER_DEVICE_ADDRESS`)
/// freed immediately on `Drop`. Used for per-slot states, scratch, and resizable `compressed_k`.
pub struct OwnedGpuBuffer {
    ctx: Arc<VulkanContext>,
    pub buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    pub size: u64,
    pub device_address: u64,
}

impl OwnedGpuBuffer {
    pub fn new(ctx: Arc<VulkanContext>, byte_len: u64) -> Result<Self, InferError> {
        let size = align_up(byte_len.max(SUBALLOC_ALIGN), SUBALLOC_ALIGN);
        let dev = ctx.device();
        let buf_info = vk::BufferCreateInfo::default()
            .size(size)
            .usage(
                vk::BufferUsageFlags::STORAGE_BUFFER
                    | vk::BufferUsageFlags::TRANSFER_SRC
                    | vk::BufferUsageFlags::TRANSFER_DST
                    | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS
                    | vk::BufferUsageFlags::INDIRECT_BUFFER,
            )
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let buffer = unsafe { dev.create_buffer(&buf_info, None) }
            .map_err(|e| vk_err("create_buffer (owned)", e))?;
        let req = unsafe { dev.get_buffer_memory_requirements(buffer) };
        let mem_type = match ctx
            .find_memory_type(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL)
        {
            Ok(mt) => mt,
            Err(err) => {
                unsafe { dev.destroy_buffer(buffer, None) };
                return Err(err);
            }
        };
        let mut alloc_flags = vk::MemoryAllocateFlagsInfo::default()
            .flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let alloc_info = vk::MemoryAllocateInfo::default()
            .push_next(&mut alloc_flags)
            .allocation_size(req.size)
            .memory_type_index(mem_type);
        let memory = match unsafe { dev.allocate_memory(&alloc_info, None) } {
            Ok(m) => m,
            Err(e) => {
                unsafe { dev.destroy_buffer(buffer, None) };
                return Err(vk_err("allocate_memory (owned)", e));
            }
        };
        if let Err(e) = unsafe { dev.bind_buffer_memory(buffer, memory, 0) } {
            unsafe {
                dev.destroy_buffer(buffer, None);
                dev.free_memory(memory, None);
            }
            return Err(vk_err("bind_buffer_memory (owned)", e));
        }
        let addr_info = vk::BufferDeviceAddressInfo::default().buffer(buffer);
        let device_address = unsafe { dev.get_buffer_device_address(&addr_info) };
        assert_eq!(device_address % SUBALLOC_ALIGN, 0, "owned GPU buffer not 64B aligned");
        Ok(Self {
            ctx,
            buffer,
            memory,
            size,
            device_address,
        })
    }

    pub fn upload(
        &self,
        staging: &mut StagingBuffer,
        cmd: &mut CmdRecorder,
        offset: u64,
        data: &[u8],
    ) -> Result<(), InferError> {
        upload_raw_buffer(staging, cmd, self.buffer, offset, self.size - offset, data)
    }

    pub fn download(
        &self,
        staging: &mut StagingBuffer,
        cmd: &mut CmdRecorder,
        offset: u64,
        out: &mut [u8],
    ) -> Result<(), InferError> {
        download_raw_buffer(staging, cmd, self.buffer, offset, self.size - offset, out)
    }
}

impl Drop for OwnedGpuBuffer {
    fn drop(&mut self) {
        let dev = self.ctx.device();
        unsafe {
            dev.destroy_buffer(self.buffer, None);
            dev.free_memory(self.memory, None);
        }
    }
}

struct GpuKvPagePoolInner {
    allocator: Mutex<VramAllocator>,
    free_list: Mutex<Vec<GpuBuffer>>,
    page_bytes: u64,
}

/// Fixed-size 64-token FP16 KV cache page (`[n_kv, 64, head_dim] * 2 B`) returned to its pool on drop.
pub struct GpuKvPage {
    pub buf: GpuBuffer,
    pool: Arc<GpuKvPagePoolInner>,
}

impl Drop for GpuKvPage {
    fn drop(&mut self) {
        let mut free = self.pool.free_list.lock().unwrap_or_else(|e| e.into_inner());
        free.push(self.buf);
    }
}

/// CoW-friendly pool of 64-token FP16 KV cache pages suballocated from `VramAllocator` slabs.
pub struct GpuKvPagePool {
    inner: Arc<GpuKvPagePoolInner>,
}

impl GpuKvPagePool {
    pub fn new(ctx: Arc<VulkanContext>, page_bytes: u64, slab_bytes: u64) -> Self {
        let aligned_page = align_up(page_bytes.max(SUBALLOC_ALIGN), SUBALLOC_ALIGN);
        let slab = slab_bytes.max(aligned_page);
        Self {
            inner: Arc::new(GpuKvPagePoolInner {
                allocator: Mutex::new(VramAllocator::new(ctx, slab)),
                free_list: Mutex::new(Vec::new()),
                page_bytes: aligned_page,
            }),
        }
    }

    pub fn page_bytes(&self) -> u64 {
        self.inner.page_bytes
    }

    pub fn alloc_page(&self) -> Result<Arc<GpuKvPage>, InferError> {
        if let Some(buf) = self
            .inner
            .free_list
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .pop()
        {
            return Ok(Arc::new(GpuKvPage {
                buf,
                pool: self.inner.clone(),
            }));
        }
        let buf = self
            .inner
            .allocator
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .alloc(self.inner.page_bytes)?;
        Ok(Arc::new(GpuKvPage {
            buf,
            pool: self.inner.clone(),
        }))
    }

    pub fn allocated_bytes(&self) -> u64 {
        self.inner
            .allocator
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .allocated_bytes()
    }
}

impl Drop for VramAllocator {
    fn drop(&mut self) {
        let dev = self.ctx.device();
        unsafe {
            let _ = dev.device_wait_idle();
            for slab in self.slabs.drain(..) {
                dev.destroy_buffer(slab.buffer, None);
                dev.free_memory(slab.memory, None);
            }
        }
    }
}

/// Reusable persistently mapped `HOST_VISIBLE | HOST_COHERENT` transfer staging buffer.
pub struct StagingBuffer {
    ctx: Arc<VulkanContext>,
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    capacity: u64,
    mapped: *mut u8,
}

impl StagingBuffer {
    pub fn new(ctx: Arc<VulkanContext>, initial_bytes: u64) -> Result<Self, InferError> {
        let mut s = Self {
            ctx,
            buffer: vk::Buffer::null(),
            memory: vk::DeviceMemory::null(),
            capacity: 0,
            mapped: std::ptr::null_mut(),
        };
        s.ensure(initial_bytes.max(4096))?;
        Ok(s)
    }

    pub fn ensure(&mut self, needed: u64) -> Result<(), InferError> {
        if needed <= self.capacity && self.buffer != vk::Buffer::null() {
            return Ok(());
        }
        self.destroy_inner();
        let cap = align_up(needed.max(4096), 4096);
        let dev = self.ctx.device();
        let buf_info = vk::BufferCreateInfo::default()
            .size(cap)
            .usage(vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let buffer = unsafe { dev.create_buffer(&buf_info, None) }
            .map_err(|e| vk_err("create_buffer (staging)", e))?;
        let req = unsafe { dev.get_buffer_memory_requirements(buffer) };
        let mem_type = match self.ctx.find_memory_type(
            req.memory_type_bits,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        ) {
            Ok(mt) => mt,
            Err(err) => {
                unsafe { dev.destroy_buffer(buffer, None) };
                return Err(err);
            }
        };
        let alloc_info = vk::MemoryAllocateInfo::default()
            .allocation_size(req.size)
            .memory_type_index(mem_type);
        let memory = match unsafe { dev.allocate_memory(&alloc_info, None) } {
            Ok(m) => m,
            Err(e) => {
                unsafe { dev.destroy_buffer(buffer, None) };
                return Err(vk_err("allocate_memory (staging)", e));
            }
        };
        if let Err(e) = unsafe { dev.bind_buffer_memory(buffer, memory, 0) } {
            unsafe {
                dev.destroy_buffer(buffer, None);
                dev.free_memory(memory, None);
            }
            return Err(vk_err("bind_buffer_memory (staging)", e));
        }
        let mapped = match unsafe { dev.map_memory(memory, 0, cap, vk::MemoryMapFlags::empty()) } {
            Ok(p) => p as *mut u8,
            Err(e) => {
                unsafe {
                    dev.destroy_buffer(buffer, None);
                    dev.free_memory(memory, None);
                }
                return Err(vk_err("map_memory (staging)", e));
            }
        };
        self.buffer = buffer;
        self.memory = memory;
        self.capacity = cap;
        self.mapped = mapped;
        Ok(())
    }

    #[inline]
    pub fn buffer(&self) -> vk::Buffer {
        self.buffer
    }

    #[inline]
    pub fn write_slice(&mut self, offset: u64, data: &[u8]) {
        assert!(offset.saturating_add(data.len() as u64) <= self.capacity);
        unsafe {
            std::ptr::copy_nonoverlapping(data.as_ptr(), self.mapped.add(offset as usize), data.len());
        }
    }

    #[inline]
    pub fn read_slice(&self, offset: u64, out: &mut [u8]) {
        assert!(offset.saturating_add(out.len() as u64) <= self.capacity);
        unsafe {
            std::ptr::copy_nonoverlapping(self.mapped.add(offset as usize), out.as_mut_ptr(), out.len());
        }
    }

    fn destroy_inner(&mut self) {
        if self.buffer != vk::Buffer::null() {
            let dev = self.ctx.device();
            unsafe {
                dev.unmap_memory(self.memory);
                dev.destroy_buffer(self.buffer, None);
                dev.free_memory(self.memory, None);
            }
            self.buffer = vk::Buffer::null();
            self.memory = vk::DeviceMemory::null();
            self.capacity = 0;
            self.mapped = std::ptr::null_mut();
        }
    }
}

// SAFETY: `StagingBuffer` uniquely owns its persistently mapped allocation and requires `&mut self` for writes.
unsafe impl Send for StagingBuffer {}

impl Drop for StagingBuffer {
    fn drop(&mut self) {
        self.destroy_inner();
    }
}

/// Split interleaved `fwht_w4_g64` (`[2B BF16 scale + 32B split-32 nibbles]` per 64 weights)
/// into naturally aligned `(scales_bf16, nibbles)` buffers for GPU kernels.
pub fn split_fwht_w4_g64_for_gpu(
    src: &[u8],
    num_experts: usize,
    rows: usize,
    cols: usize,
) -> (Vec<u16>, Vec<u8>) {
    assert!(cols > 0 && cols.is_multiple_of(FWHT_W4_GROUP));
    let n_groups = cols / FWHT_W4_GROUP;
    let total_groups = num_experts * rows * n_groups;
    assert_eq!(src.len(), total_groups * FWHT_W4_BLOCK_BYTES);

    let mut scales = Vec::with_capacity(total_groups);
    let mut nibbles = Vec::with_capacity(total_groups * 32);
    for g in 0..total_groups {
        let blk = &src[g * FWHT_W4_BLOCK_BYTES..(g + 1) * FWHT_W4_BLOCK_BYTES];
        scales.push(u16::from_le_bytes([blk[0], blk[1]]));
        nibbles.extend_from_slice(&blk[2..34]);
    }
    (scales, nibbles)
}

/// Split interleaved `w8_g64` (`[2B BF16 scale + 64B signed i8]` per 64 weights)
/// into naturally aligned `(scales_bf16, weights_i8)` buffers for GPU kernels.
pub fn split_w8_g64_for_gpu(
    src: &[u8],
    num_experts: usize,
    rows: usize,
    cols: usize,
) -> (Vec<u16>, Vec<u8>) {
    assert!(cols > 0 && cols.is_multiple_of(W8_GROUP));
    let n_groups = cols / W8_GROUP;
    let total_groups = num_experts * rows * n_groups;
    assert_eq!(src.len(), total_groups * W8_BLOCK_BYTES);

    let mut scales = Vec::with_capacity(total_groups);
    let mut weights = Vec::with_capacity(total_groups * W8_GROUP);
    for g in 0..total_groups {
        let blk = &src[g * W8_BLOCK_BYTES..(g + 1) * W8_BLOCK_BYTES];
        scales.push(u16::from_le_bytes([blk[0], blk[1]]));
        weights.extend_from_slice(&blk[2..66]);
    }
    (scales, weights)
}
