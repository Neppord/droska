//! GPU-resident Vulkan 1.3 BDA compute backend (`--features vulkan`).

pub mod cmd;
pub mod device;
pub mod engine;
pub mod memory;
pub mod pipelines;
pub mod state;
pub mod weights;

#[cfg(test)]
mod tests;

pub use cmd::CmdRecorder;
pub use device::{
    CoopMatrixInt8Config, VulkanCapabilities, VulkanContext, VulkanDeviceInfo,
    VulkanDeviceSelector, list_devices, resolve_device_selectors,
    resolve_device_selectors_from_infos,
};
pub use engine::VulkanEngine;
pub use memory::{
    DEFAULT_SLAB_BYTES, GpuBuffer, GpuKvPage, GpuKvPagePool, MAX_STAGING_CHUNK_BYTES,
    OwnedGpuBuffer, StagingBuffer, TEST_SLAB_BYTES, VramAllocator, split_fwht_w4_g64_for_gpu,
    split_w8_g64_for_gpu,
};
pub use pipelines::VulkanPipelines;
pub use state::{GpuCheckpoint, GpuDecodeState, GpuPrefixSnapshot, GpuScratch, SlotFixedLayout};
pub use weights::{GpuExpertWeight, GpuLinearWeight, GpuModelWeights};
