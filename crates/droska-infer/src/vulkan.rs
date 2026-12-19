//! Optional Vulkan compute backend (`--features vulkan`) for BF16 matvec acceleration.

use std::ffi::{CStr, CString};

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

/// Enumerate available Vulkan compute-capable physical devices.
pub fn list_devices() -> Result<Vec<VulkanDeviceInfo>, InferError> {
    let entry = unsafe { ash::Entry::load() }.map_err(|e| vk_err("entry load", e))?;
    let app_name = CString::new("droska-infer").unwrap();
    let app_info = vk::ApplicationInfo::default()
        .application_name(&app_name)
        .api_version(vk::make_api_version(0, 1, 2, 0));
    let create_info = vk::InstanceCreateInfo::default().application_info(&app_info);
    let instance = unsafe { entry.create_instance(&create_info, None) }
        .map_err(|e| vk_err("create_instance", e))?;

    let phys = unsafe { instance.enumerate_physical_devices() }
        .map_err(|e| vk_err("enumerate_physical_devices", e))?;

    let mut out = Vec::with_capacity(phys.len());
    for (index, pd) in phys.into_iter().enumerate() {
        let props = unsafe { instance.get_physical_device_properties(pd) };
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

    unsafe { instance.destroy_instance(None) };
    Ok(out)
}

/// Vulkan compute context with a compiled BF16 `matvec` pipeline.
pub struct VulkanContext {
    _entry: ash::Entry,
    instance: ash::Instance,
    physical_device: vk::PhysicalDevice,
    device: ash::Device,
    queue: vk::Queue,
    command_pool: vk::CommandPool,
    descriptor_set_layout: vk::DescriptorSetLayout,
    pipeline_layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    shader_module: vk::ShaderModule,
    pub device_name: String,
}

impl VulkanContext {
    /// Initialize Vulkan on `device_index` (or automatically select the first discrete GPU).
    pub fn new(device_index: Option<usize>) -> Result<Self, InferError> {
        let entry = unsafe { ash::Entry::load() }.map_err(|e| vk_err("entry load", e))?;
        let app_name = CString::new("droska-infer").unwrap();
        let app_info = vk::ApplicationInfo::default()
            .application_name(&app_name)
            .api_version(vk::make_api_version(0, 1, 2, 0));
        let create_info = vk::InstanceCreateInfo::default().application_info(&app_info);
        let instance = unsafe { entry.create_instance(&create_info, None) }
            .map_err(|e| vk_err("create_instance", e))?;

        let phys_devices = unsafe { instance.enumerate_physical_devices() }
            .map_err(|e| vk_err("enumerate_physical_devices", e))?;
        if phys_devices.is_empty() {
            unsafe { instance.destroy_instance(None) };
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
                    let p = unsafe { instance.get_physical_device_properties(pd) };
                    p.device_type == vk::PhysicalDeviceType::DISCRETE_GPU
                })
                .unwrap_or(phys_devices[0]),
        };

        let props = unsafe { instance.get_physical_device_properties(physical_device) };
        let device_name = unsafe { CStr::from_ptr(props.device_name.as_ptr()) }
            .to_string_lossy()
            .into_owned();

        let queue_families =
            unsafe { instance.get_physical_device_queue_family_properties(physical_device) };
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
        let device = unsafe { instance.create_device(physical_device, &device_info, None) }
            .map_err(|e| vk_err("create_device", e))?;
        let queue = unsafe { device.get_device_queue(queue_family_index, 0) };

        let pool_info = vk::CommandPoolCreateInfo::default()
            .queue_family_index(queue_family_index)
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
        let command_pool = unsafe { device.create_command_pool(&pool_info, None) }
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
        let descriptor_set_layout = unsafe { device.create_descriptor_set_layout(&dsl_info, None) }
            .map_err(|e| vk_err("create_descriptor_set_layout", e))?;

        let push_range = vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .offset(0)
            .size(8);
        let pl_info = vk::PipelineLayoutCreateInfo::default()
            .set_layouts(std::slice::from_ref(&descriptor_set_layout))
            .push_constant_ranges(std::slice::from_ref(&push_range));
        let pipeline_layout = unsafe { device.create_pipeline_layout(&pl_info, None) }
            .map_err(|e| vk_err("create_pipeline_layout", e))?;

        let spv_words: Vec<u32> = MATVEC_BF16_SPV
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        let sm_info = vk::ShaderModuleCreateInfo::default().code(&spv_words);
        let shader_module = unsafe { device.create_shader_module(&sm_info, None) }
            .map_err(|e| vk_err("create_shader_module", e))?;

        let entry_name = CString::new("main").unwrap();
        let stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(shader_module)
            .name(&entry_name);
        let cp_info = vk::ComputePipelineCreateInfo::default()
            .stage(stage)
            .layout(pipeline_layout);
        let pipelines =
            unsafe { device.create_compute_pipelines(vk::PipelineCache::null(), &[cp_info], None) }
                .map_err(|(_, e)| vk_err("create_compute_pipelines", e))?;

        Ok(Self {
            _entry: entry,
            instance,
            physical_device,
            device,
            queue,
            command_pool,
            descriptor_set_layout,
            pipeline_layout,
            pipeline: pipelines[0],
            shader_module,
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

    fn create_host_buffer(&self, byte_len: usize) -> Result<(vk::Buffer, vk::DeviceMemory), InferError> {
        let buf_info = vk::BufferCreateInfo::default()
            .size(byte_len.max(4) as u64)
            .usage(vk::BufferUsageFlags::STORAGE_BUFFER)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let buffer = unsafe { self.device.create_buffer(&buf_info, None) }
            .map_err(|e| vk_err("create_buffer", e))?;
        let req = unsafe { self.device.get_buffer_memory_requirements(buffer) };
        let mem_type = self.find_memory_type(
            req.memory_type_bits,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        )?;
        let alloc_info = vk::MemoryAllocateInfo::default()
            .allocation_size(req.size)
            .memory_type_index(mem_type);
        let memory = unsafe { self.device.allocate_memory(&alloc_info, None) }
            .map_err(|e| vk_err("allocate_memory", e))?;
        unsafe { self.device.bind_buffer_memory(buffer, memory, 0) }
            .map_err(|e| vk_err("bind_buffer_memory", e))?;
        Ok((buffer, memory))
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
        assert_eq!(w_bytes.len(), rows * cols * 2);
        assert_eq!(x.len(), cols);
        assert_eq!(out.len(), rows);
        assert!(cols.is_multiple_of(2), "Vulkan BF16 matvec requires even cols");

        let (w_buf, w_mem) = self.create_host_buffer(w_bytes.len())?;
        let (x_buf, x_mem) = self.create_host_buffer(std::mem::size_of_val(x))?;
        let (o_buf, o_mem) = self.create_host_buffer(std::mem::size_of_val(out))?;

        unsafe {
            let ptr = self
                .device
                .map_memory(w_mem, 0, w_bytes.len() as u64, vk::MemoryMapFlags::empty())
                .map_err(|e| vk_err("map w", e))? as *mut u8;
            std::ptr::copy_nonoverlapping(w_bytes.as_ptr(), ptr, w_bytes.len());
            self.device.unmap_memory(w_mem);

            let x_bytes = std::mem::size_of_val(x);
            let ptr = self
                .device
                .map_memory(x_mem, 0, x_bytes as u64, vk::MemoryMapFlags::empty())
                .map_err(|e| vk_err("map x", e))? as *mut u8;
            std::ptr::copy_nonoverlapping(x.as_ptr() as *const u8, ptr, x_bytes);
            self.device.unmap_memory(x_mem);
        }

        let pool_sizes = [vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(3)];
        let dp_info = vk::DescriptorPoolCreateInfo::default()
            .max_sets(1)
            .pool_sizes(&pool_sizes);
        let desc_pool = unsafe { self.device.create_descriptor_pool(&dp_info, None) }
            .map_err(|e| vk_err("create_descriptor_pool", e))?;
        let ds_alloc = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(desc_pool)
            .set_layouts(std::slice::from_ref(&self.descriptor_set_layout));
        let desc_set = unsafe { self.device.allocate_descriptor_sets(&ds_alloc) }
            .map_err(|e| vk_err("allocate_descriptor_sets", e))?[0];

        let w_info = [vk::DescriptorBufferInfo::default()
            .buffer(w_buf)
            .offset(0)
            .range(vk::WHOLE_SIZE)];
        let x_info = [vk::DescriptorBufferInfo::default()
            .buffer(x_buf)
            .offset(0)
            .range(vk::WHOLE_SIZE)];
        let o_info = [vk::DescriptorBufferInfo::default()
            .buffer(o_buf)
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

        let cb_alloc = vk::CommandBufferAllocateInfo::default()
            .command_pool(self.command_pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        let cmd = unsafe { self.device.allocate_command_buffers(&cb_alloc) }
            .map_err(|e| vk_err("allocate_command_buffers", e))?[0];

        let begin = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        let push = [rows as u32, cols as u32];
        let push_bytes: &[u8] =
            unsafe { std::slice::from_raw_parts(push.as_ptr() as *const u8, 8) };
        let groups = (rows as u32).div_ceil(64);

        unsafe {
            self.device
                .begin_command_buffer(cmd, &begin)
                .map_err(|e| vk_err("begin_command_buffer", e))?;
            self.device
                .cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.pipeline);
            self.device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.pipeline_layout,
                0,
                &[desc_set],
                &[],
            );
            self.device.cmd_push_constants(
                cmd,
                self.pipeline_layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                push_bytes,
            );
            self.device.cmd_dispatch(cmd, groups, 1, 1);
            self.device
                .end_command_buffer(cmd)
                .map_err(|e| vk_err("end_command_buffer", e))?;

            let fence = self
                .device
                .create_fence(&vk::FenceCreateInfo::default(), None)
                .map_err(|e| vk_err("create_fence", e))?;
            let submit = vk::SubmitInfo::default().command_buffers(std::slice::from_ref(&cmd));
            self.device
                .queue_submit(self.queue, &[submit], fence)
                .map_err(|e| vk_err("queue_submit", e))?;
            self.device
                .wait_for_fences(&[fence], true, u64::MAX)
                .map_err(|e| vk_err("wait_for_fences", e))?;
            self.device.destroy_fence(fence, None);

            let o_bytes = std::mem::size_of_val(out);
            let ptr = self
                .device
                .map_memory(o_mem, 0, o_bytes as u64, vk::MemoryMapFlags::empty())
                .map_err(|e| vk_err("map out", e))? as *const u8;
            std::ptr::copy_nonoverlapping(ptr, out.as_mut_ptr() as *mut u8, o_bytes);
            self.device.unmap_memory(o_mem);

            self.device.free_command_buffers(self.command_pool, &[cmd]);
            self.device.destroy_descriptor_pool(desc_pool, None);
            self.device.destroy_buffer(w_buf, None);
            self.device.free_memory(w_mem, None);
            self.device.destroy_buffer(x_buf, None);
            self.device.free_memory(x_mem, None);
            self.device.destroy_buffer(o_buf, None);
            self.device.free_memory(o_mem, None);
        }

        Ok(())
    }
}

impl Drop for VulkanContext {
    fn drop(&mut self) {
        unsafe {
            let _ = self.device.device_wait_idle();
            self.device.destroy_pipeline(self.pipeline, None);
            self.device.destroy_shader_module(self.shader_module, None);
            self.device
                .destroy_pipeline_layout(self.pipeline_layout, None);
            self.device
                .destroy_descriptor_set_layout(self.descriptor_set_layout, None);
            self.device.destroy_command_pool(self.command_pool, None);
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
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
