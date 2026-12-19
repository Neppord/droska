//! Optional Vulkan compute backend (`--features vulkan`) for BF16 matvec acceleration.

use std::ffi::{CStr, CString};
use std::sync::Mutex;

use ash::vk;

use crate::error::InferError;

const MATVEC_BF16_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/matvec_bf16.spv"));

#[derive(Debug, Clone)]
pub struct VulkanDeviceInfo {
    pub index: usize,
    pub name: String,
    pub is_discrete: bool,
    pub max_storage_buffer_range: u32,
}

fn vk_err(context: &str, err: impl std::fmt::Display) -> InferError {
    InferError::InvalidConfig(format!("vulkan {context}: {err}"))
}

struct OwnedInstance(ash::Instance);

impl Drop for OwnedInstance {
    fn drop(&mut self) {
        unsafe { self.0.destroy_instance(None) };
    }
}

struct HostBufferGuard<'a> {
    device: &'a ash::Device,
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
}

impl Drop for HostBufferGuard<'_> {
    fn drop(&mut self) {
        unsafe {
            self.device.destroy_buffer(self.buffer, None);
            self.device.free_memory(self.memory, None);
        }
    }
}

struct DescriptorPoolGuard<'a> {
    device: &'a ash::Device,
    pool: vk::DescriptorPool,
}

impl Drop for DescriptorPoolGuard<'_> {
    fn drop(&mut self) {
        unsafe { self.device.destroy_descriptor_pool(self.pool, None) };
    }
}

struct CommandBufferGuard<'a> {
    device: &'a ash::Device,
    pool: vk::CommandPool,
    cmd: vk::CommandBuffer,
}

impl Drop for CommandBufferGuard<'_> {
    fn drop(&mut self) {
        unsafe { self.device.free_command_buffers(self.pool, &[self.cmd]) };
    }
}

struct FenceGuard<'a> {
    device: &'a ash::Device,
    fence: vk::Fence,
}

impl Drop for FenceGuard<'_> {
    fn drop(&mut self) {
        unsafe { self.device.destroy_fence(self.fence, None) };
    }
}

struct VulkanExecution {
    queue: vk::Queue,
    command_pool: vk::CommandPool,
}

fn has_compute_queue(instance: &ash::Instance, pd: vk::PhysicalDevice) -> bool {
    let families = unsafe { instance.get_physical_device_queue_family_properties(pd) };
    families
        .iter()
        .any(|qf| qf.queue_flags.contains(vk::QueueFlags::COMPUTE))
}

/// Enumerate available Vulkan compute-capable physical devices.
pub fn list_devices() -> Result<Vec<VulkanDeviceInfo>, InferError> {
    let entry = unsafe { ash::Entry::load() }.map_err(|e| vk_err("entry load", e))?;
    let app_name = CString::new("droska-infer").unwrap();
    let app_info = vk::ApplicationInfo::default()
        .application_name(&app_name)
        .api_version(vk::make_api_version(0, 1, 2, 0));
    let create_info = vk::InstanceCreateInfo::default().application_info(&app_info);
    let instance = OwnedInstance(
        unsafe { entry.create_instance(&create_info, None) }
            .map_err(|e| vk_err("create_instance", e))?,
    );

    let phys = unsafe { instance.0.enumerate_physical_devices() }
        .map_err(|e| vk_err("enumerate_physical_devices", e))?;

    let mut out = Vec::with_capacity(phys.len());
    for (index, pd) in phys.into_iter().enumerate() {
        if !has_compute_queue(&instance.0, pd) {
            continue;
        }
        let props = unsafe { instance.0.get_physical_device_properties(pd) };
        let name = unsafe { CStr::from_ptr(props.device_name.as_ptr()) }
            .to_string_lossy()
            .into_owned();
        out.push(VulkanDeviceInfo {
            index,
            name,
            is_discrete: props.device_type == vk::PhysicalDeviceType::DISCRETE_GPU,
            max_storage_buffer_range: props.limits.max_storage_buffer_range,
        });
    }

    Ok(out)
}

/// Vulkan compute context with a compiled BF16 `matvec` pipeline.
pub struct VulkanContext {
    _entry: ash::Entry,
    instance: OwnedInstance,
    physical_device: vk::PhysicalDevice,
    device: ash::Device,
    exec: Mutex<VulkanExecution>,
    descriptor_set_layout: vk::DescriptorSetLayout,
    pipeline_layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    shader_module: vk::ShaderModule,
    max_storage_buffer_range: u64,
    max_workgroup_count_x: u32,
    pub device_name: String,
}

impl VulkanContext {
    /// Initialize Vulkan on `device_index` (or automatically select the first compute-capable discrete GPU).
    pub fn new(device_index: Option<usize>) -> Result<Self, InferError> {
        let entry = unsafe { ash::Entry::load() }.map_err(|e| vk_err("entry load", e))?;
        let app_name = CString::new("droska-infer").unwrap();
        let app_info = vk::ApplicationInfo::default()
            .application_name(&app_name)
            .api_version(vk::make_api_version(0, 1, 2, 0));
        let create_info = vk::InstanceCreateInfo::default().application_info(&app_info);
        let instance = OwnedInstance(
            unsafe { entry.create_instance(&create_info, None) }
                .map_err(|e| vk_err("create_instance", e))?,
        );

        let phys_devices = unsafe { instance.0.enumerate_physical_devices() }
            .map_err(|e| vk_err("enumerate_physical_devices", e))?;
        if phys_devices.is_empty() {
            return Err(InferError::InvalidConfig("no Vulkan devices found".into()));
        }

        let physical_device = match device_index {
            Some(idx) => *phys_devices.get(idx).ok_or_else(|| {
                InferError::InvalidConfig(format!("Vulkan device index {idx} out of range"))
            })?,
            None => phys_devices
                .iter()
                .copied()
                .find(|&pd| {
                    let p = unsafe { instance.0.get_physical_device_properties(pd) };
                    p.device_type == vk::PhysicalDeviceType::DISCRETE_GPU
                        && has_compute_queue(&instance.0, pd)
                })
                .or_else(|| {
                    phys_devices
                        .iter()
                        .copied()
                        .find(|&pd| has_compute_queue(&instance.0, pd))
                })
                .ok_or_else(|| {
                    InferError::InvalidConfig("no Vulkan compute-capable devices found".into())
                })?,
        };

        let props = unsafe { instance.0.get_physical_device_properties(physical_device) };
        let device_name = unsafe { CStr::from_ptr(props.device_name.as_ptr()) }
            .to_string_lossy()
            .into_owned();
        let max_storage_buffer_range = u64::from(props.limits.max_storage_buffer_range);
        let max_workgroup_count_x = props.limits.max_compute_work_group_count[0];

        let queue_families =
            unsafe { instance.0.get_physical_device_queue_family_properties(physical_device) };
        let queue_family_index = queue_families
            .iter()
            .position(|qf| qf.queue_flags.contains(vk::QueueFlags::COMPUTE))
            .ok_or_else(|| InferError::InvalidConfig("no Vulkan compute queue family".into()))?
            as u32;

        let priorities = [1.0_f32];
        let queue_info = vk::DeviceQueueCreateInfo::default()
            .queue_family_index(queue_family_index)
            .queue_priorities(&priorities);
        let device_info =
            vk::DeviceCreateInfo::default().queue_create_infos(std::slice::from_ref(&queue_info));
        let device = unsafe { instance.0.create_device(physical_device, &device_info, None) }
            .map_err(|e| vk_err("create_device", e))?;

        struct InitGuard {
            device: Option<ash::Device>,
            command_pool: vk::CommandPool,
            descriptor_set_layout: vk::DescriptorSetLayout,
            pipeline_layout: vk::PipelineLayout,
            shader_module: vk::ShaderModule,
            pipeline: vk::Pipeline,
        }

        impl Drop for InitGuard {
            fn drop(&mut self) {
                if let Some(device) = self.device.take() {
                    unsafe {
                        if self.pipeline != vk::Pipeline::null() {
                            device.destroy_pipeline(self.pipeline, None);
                        }
                        if self.shader_module != vk::ShaderModule::null() {
                            device.destroy_shader_module(self.shader_module, None);
                        }
                        if self.pipeline_layout != vk::PipelineLayout::null() {
                            device.destroy_pipeline_layout(self.pipeline_layout, None);
                        }
                        if self.descriptor_set_layout != vk::DescriptorSetLayout::null() {
                            device.destroy_descriptor_set_layout(self.descriptor_set_layout, None);
                        }
                        if self.command_pool != vk::CommandPool::null() {
                            device.destroy_command_pool(self.command_pool, None);
                        }
                        device.destroy_device(None);
                    }
                }
            }
        }

        let mut init = InitGuard {
            device: Some(device),
            command_pool: vk::CommandPool::null(),
            descriptor_set_layout: vk::DescriptorSetLayout::null(),
            pipeline_layout: vk::PipelineLayout::null(),
            shader_module: vk::ShaderModule::null(),
            pipeline: vk::Pipeline::null(),
        };
        let dev = init.device.as_ref().unwrap();
        let queue = unsafe { dev.get_device_queue(queue_family_index, 0) };

        let pool_info = vk::CommandPoolCreateInfo::default()
            .queue_family_index(queue_family_index)
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
        init.command_pool = unsafe { dev.create_command_pool(&pool_info, None) }
            .map_err(|e| vk_err("create_command_pool", e))?;

        let bindings = [
            vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
            vk::DescriptorSetLayoutBinding::default()
                .binding(1)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
            vk::DescriptorSetLayoutBinding::default()
                .binding(2)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
        ];
        let dsl_info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
        init.descriptor_set_layout = unsafe { dev.create_descriptor_set_layout(&dsl_info, None) }
            .map_err(|e| vk_err("create_descriptor_set_layout", e))?;

        let push_range = vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .offset(0)
            .size(8);
        let pl_info = vk::PipelineLayoutCreateInfo::default()
            .set_layouts(std::slice::from_ref(&init.descriptor_set_layout))
            .push_constant_ranges(std::slice::from_ref(&push_range));
        init.pipeline_layout = unsafe { dev.create_pipeline_layout(&pl_info, None) }
            .map_err(|e| vk_err("create_pipeline_layout", e))?;

        let spv_words: Vec<u32> = MATVEC_BF16_SPV
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        let sm_info = vk::ShaderModuleCreateInfo::default().code(&spv_words);
        init.shader_module = unsafe { dev.create_shader_module(&sm_info, None) }
            .map_err(|e| vk_err("create_shader_module", e))?;

        let entry_name = CString::new("main").unwrap();
        let stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(init.shader_module)
            .name(&entry_name);
        let cp_info = vk::ComputePipelineCreateInfo::default()
            .stage(stage)
            .layout(init.pipeline_layout);
        let pipelines =
            unsafe { dev.create_compute_pipelines(vk::PipelineCache::null(), &[cp_info], None) }
                .map_err(|(_, e)| vk_err("create_compute_pipelines", e))?;
        init.pipeline = pipelines[0];

        let command_pool = init.command_pool;
        let descriptor_set_layout = init.descriptor_set_layout;
        let pipeline_layout = init.pipeline_layout;
        let shader_module = init.shader_module;
        let pipeline = init.pipeline;
        let device = init.device.take().unwrap();

        Ok(Self {
            _entry: entry,
            instance,
            physical_device,
            device,
            exec: Mutex::new(VulkanExecution {
                queue,
                command_pool,
            }),
            descriptor_set_layout,
            pipeline_layout,
            pipeline,
            shader_module,
            max_storage_buffer_range,
            max_workgroup_count_x,
            device_name,
        })
    }

    fn find_memory_type(
        &self,
        type_filter: u32,
        properties: vk::MemoryPropertyFlags,
    ) -> Result<u32, InferError> {
        let mem_props = unsafe {
            self.instance
                .0
                .get_physical_device_memory_properties(self.physical_device)
        };
        for i in 0..mem_props.memory_type_count {
            if (type_filter & (1 << i)) != 0
                && mem_props.memory_types[i as usize]
                    .property_flags
                    .contains(properties)
            {
                return Ok(i);
            }
        }
        Err(InferError::InvalidConfig(
            "no suitable Vulkan memory type found".into(),
        ))
    }

    fn create_host_buffer(&self, byte_len: usize) -> Result<HostBufferGuard<'_>, InferError> {
        let buf_info = vk::BufferCreateInfo::default()
            .size(byte_len.max(4) as u64)
            .usage(vk::BufferUsageFlags::STORAGE_BUFFER)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let buffer = unsafe { self.device.create_buffer(&buf_info, None) }
            .map_err(|e| vk_err("create_buffer", e))?;
        let req = unsafe { self.device.get_buffer_memory_requirements(buffer) };
        let mem_type = match self.find_memory_type(
            req.memory_type_bits,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        ) {
            Ok(mt) => mt,
            Err(err) => {
                unsafe { self.device.destroy_buffer(buffer, None) };
                return Err(err);
            }
        };
        let alloc_info = vk::MemoryAllocateInfo::default()
            .allocation_size(req.size)
            .memory_type_index(mem_type);
        let memory = match unsafe { self.device.allocate_memory(&alloc_info, None) } {
            Ok(mem) => mem,
            Err(e) => {
                unsafe { self.device.destroy_buffer(buffer, None) };
                return Err(vk_err("allocate_memory", e));
            }
        };
        if let Err(e) = unsafe { self.device.bind_buffer_memory(buffer, memory, 0) } {
            unsafe {
                self.device.destroy_buffer(buffer, None);
                self.device.free_memory(memory, None);
            }
            return Err(vk_err("bind_buffer_memory", e));
        }
        Ok(HostBufferGuard {
            device: &self.device,
            buffer,
            memory,
        })
    }

    /// Execute `out = W @ x` for row-major little-endian BF16 `W[rows, cols]` (`cols` even) on Vulkan.
    pub fn matvec_bf16(
        &self,
        w_bytes: &[u8],
        rows: usize,
        cols: usize,
        x: &[f32],
        out: &mut [f32],
    ) -> Result<(), InferError> {
        let expected_w_bytes = rows
            .checked_mul(cols)
            .and_then(|n| n.checked_mul(2))
            .ok_or_else(|| InferError::InvalidConfig("Vulkan matvec weight size overflow".into()))?;
        assert_eq!(w_bytes.len(), expected_w_bytes);
        assert_eq!(x.len(), cols);
        assert_eq!(out.len(), rows);
        assert!(cols.is_multiple_of(2), "Vulkan BF16 matvec requires even cols");

        if rows == 0 || cols == 0 {
            out.fill(0.0);
            return Ok(());
        }

        let rows_u32 = u32::try_from(rows).map_err(|_| {
            InferError::InvalidConfig(format!("Vulkan matvec rows {rows} exceeds u32::MAX"))
        })?;
        let cols_u32 = u32::try_from(cols).map_err(|_| {
            InferError::InvalidConfig(format!("Vulkan matvec cols {cols} exceeds u32::MAX"))
        })?;
        let groups = rows_u32.div_ceil(64);
        if groups > self.max_workgroup_count_x {
            return Err(InferError::InvalidConfig(format!(
                "Vulkan matvec dispatch groups {groups} exceeds maxComputeWorkGroupCount[0] {}",
                self.max_workgroup_count_x
            )));
        }

        let w_len = w_bytes.len() as u64;
        let x_len = std::mem::size_of_val(x) as u64;
        let o_len = std::mem::size_of_val(out) as u64;
        for (name, len) in [("W", w_len), ("x", x_len), ("out", o_len)] {
            if len > self.max_storage_buffer_range {
                return Err(InferError::InvalidConfig(format!(
                    "Vulkan buffer {name} ({len} bytes) exceeds maxStorageBufferRange {}",
                    self.max_storage_buffer_range
                )));
            }
        }

        let w_buf = self.create_host_buffer(w_bytes.len())?;
        let x_buf = self.create_host_buffer(std::mem::size_of_val(x))?;
        let o_buf = self.create_host_buffer(std::mem::size_of_val(out))?;

        unsafe {
            let ptr = self
                .device
                .map_memory(w_buf.memory, 0, w_len, vk::MemoryMapFlags::empty())
                .map_err(|e| vk_err("map w", e))? as *mut u8;
            std::ptr::copy_nonoverlapping(w_bytes.as_ptr(), ptr, w_bytes.len());
            self.device.unmap_memory(w_buf.memory);

            let ptr = self
                .device
                .map_memory(x_buf.memory, 0, x_len, vk::MemoryMapFlags::empty())
                .map_err(|e| vk_err("map x", e))? as *mut u8;
            std::ptr::copy_nonoverlapping(x.as_ptr() as *const u8, ptr, x_len as usize);
            self.device.unmap_memory(x_buf.memory);
        }

        let pool_sizes = [vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(3)];
        let dp_info = vk::DescriptorPoolCreateInfo::default()
            .max_sets(1)
            .pool_sizes(&pool_sizes);
        let desc_pool = DescriptorPoolGuard {
            device: &self.device,
            pool: unsafe { self.device.create_descriptor_pool(&dp_info, None) }
                .map_err(|e| vk_err("create_descriptor_pool", e))?,
        };
        let ds_alloc = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(desc_pool.pool)
            .set_layouts(std::slice::from_ref(&self.descriptor_set_layout));
        let desc_set = unsafe { self.device.allocate_descriptor_sets(&ds_alloc) }
            .map_err(|e| vk_err("allocate_descriptor_sets", e))?[0];

        let w_info = [vk::DescriptorBufferInfo::default()
            .buffer(w_buf.buffer)
            .offset(0)
            .range(vk::WHOLE_SIZE)];
        let x_info = [vk::DescriptorBufferInfo::default()
            .buffer(x_buf.buffer)
            .offset(0)
            .range(vk::WHOLE_SIZE)];
        let o_info = [vk::DescriptorBufferInfo::default()
            .buffer(o_buf.buffer)
            .offset(0)
            .range(vk::WHOLE_SIZE)];
        let writes = [
            vk::WriteDescriptorSet::default()
                .dst_set(desc_set)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&w_info),
            vk::WriteDescriptorSet::default()
                .dst_set(desc_set)
                .dst_binding(1)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&x_info),
            vk::WriteDescriptorSet::default()
                .dst_set(desc_set)
                .dst_binding(2)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&o_info),
        ];
        unsafe { self.device.update_descriptor_sets(&writes, &[]) };

        let exec = self.exec.lock().unwrap_or_else(|e| e.into_inner());
        let cb_alloc = vk::CommandBufferAllocateInfo::default()
            .command_pool(exec.command_pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        let cmd = CommandBufferGuard {
            device: &self.device,
            pool: exec.command_pool,
            cmd: unsafe { self.device.allocate_command_buffers(&cb_alloc) }
                .map_err(|e| vk_err("allocate_command_buffers", e))?[0],
        };

        let begin = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        let push = [rows_u32, cols_u32];
        let push_bytes: &[u8] =
            unsafe { std::slice::from_raw_parts(push.as_ptr() as *const u8, 8) };

        unsafe {
            self.device
                .begin_command_buffer(cmd.cmd, &begin)
                .map_err(|e| vk_err("begin_command_buffer", e))?;
            self.device
                .cmd_bind_pipeline(cmd.cmd, vk::PipelineBindPoint::COMPUTE, self.pipeline);
            self.device.cmd_bind_descriptor_sets(
                cmd.cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.pipeline_layout,
                0,
                &[desc_set],
                &[],
            );
            self.device.cmd_push_constants(
                cmd.cmd,
                self.pipeline_layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                push_bytes,
            );
            self.device.cmd_dispatch(cmd.cmd, groups, 1, 1);
            self.device
                .end_command_buffer(cmd.cmd)
                .map_err(|e| vk_err("end_command_buffer", e))?;

            let fence = FenceGuard {
                device: &self.device,
                fence: self
                    .device
                    .create_fence(&vk::FenceCreateInfo::default(), None)
                    .map_err(|e| vk_err("create_fence", e))?,
            };
            let submit = vk::SubmitInfo::default().command_buffers(std::slice::from_ref(&cmd.cmd));
            self.device
                .queue_submit(exec.queue, &[submit], fence.fence)
                .map_err(|e| vk_err("queue_submit", e))?;
            self.device
                .wait_for_fences(&[fence.fence], true, u64::MAX)
                .map_err(|e| vk_err("wait_for_fences", e))?;
        }
        drop(cmd);
        drop(exec);

        unsafe {
            let ptr = self
                .device
                .map_memory(o_buf.memory, 0, o_len, vk::MemoryMapFlags::empty())
                .map_err(|e| vk_err("map out", e))? as *const u8;
            std::ptr::copy_nonoverlapping(ptr, out.as_mut_ptr() as *mut u8, o_len as usize);
            self.device.unmap_memory(o_buf.memory);
        }

        Ok(())
    }
}

impl Drop for VulkanContext {
    fn drop(&mut self) {
        let exec = self.exec.get_mut().unwrap_or_else(|e| e.into_inner());
        unsafe {
            let _ = self.device.device_wait_idle();
            self.device.destroy_pipeline(self.pipeline, None);
            self.device.destroy_shader_module(self.shader_module, None);
            self.device
                .destroy_pipeline_layout(self.pipeline_layout, None);
            self.device
                .destroy_descriptor_set_layout(self.descriptor_set_layout, None);
            self.device.destroy_command_pool(exec.command_pool, None);
            self.device.destroy_device(None);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::{f32_to_bf16, matvec_bf16_bytes};

    #[test]
    fn vulkan_bf16_matvec_matches_cpu_on_gpu() {
        let devices = list_devices().unwrap();
        assert!(!devices.is_empty(), "expected at least one Vulkan device");
        let ctx = VulkanContext::new(None).unwrap();
        eprintln!("[vulkan test] running on {}", ctx.device_name);

        let rows = 128;
        let cols = 256;
        let x: Vec<f32> = (0..cols).map(|i| ((i % 11) as f32 - 5.0) * 0.1).collect();
        let mut w_bytes = Vec::with_capacity(rows * cols * 2);
        for r in 0..rows {
            for c in 0..cols {
                let w = (((r * 7 + c * 3) % 19) as f32 - 9.0) * 0.05;
                w_bytes.extend_from_slice(&f32_to_bf16(w).to_le_bytes());
            }
        }

        let mut cpu_out = vec![0.0_f32; rows];
        let mut gpu_out = vec![0.0_f32; rows];
        matvec_bf16_bytes(&w_bytes, rows, cols, &x, &mut cpu_out);
        ctx.matvec_bf16(&w_bytes, rows, cols, &x, &mut gpu_out)
            .unwrap();

        for (r, (&c, &g)) in cpu_out.iter().zip(gpu_out.iter()).enumerate() {
            assert!(
                (c - g).abs() < 1e-3,
                "row {r}: cpu={c} gpu={g} diff={}",
                (c - g).abs()
            );
        }
    }
}
