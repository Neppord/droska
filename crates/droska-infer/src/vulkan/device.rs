//! Vulkan 1.3 physical device enumeration, strict pinning, capability detection, and validation.

use std::ffi::{CStr, CString, c_void};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use ash::vk;

use crate::error::InferError;

const VALIDATION_LAYER_NAME: &CStr = c"VK_LAYER_KHRONOS_validation";
const COOP_MATRIX_EXT: &CStr = c"VK_KHR_cooperative_matrix";
const SHADER_BF16_EXT: &CStr = c"VK_KHR_shader_bfloat16";

pub(crate) fn vk_err(context: &str, err: impl std::fmt::Display) -> InferError {
    InferError::InvalidConfig(format!("vulkan {context}: {err}"))
}

/// Strict selector for choosing a Vulkan physical device without silent fallback.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VulkanDeviceSelector {
    Auto,
    Index(usize),
    Name(String),
}

impl VulkanDeviceSelector {
    /// Parse `"auto"`, a non-negative integer index, or a non-empty case-insensitive name substring.
    pub fn parse(raw: &str) -> Result<Self, InferError> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Err(InferError::InvalidConfig(
                "--vulkan-device must not be empty".into(),
            ));
        }
        if trimmed.eq_ignore_ascii_case("auto") {
            return Ok(Self::Auto);
        }
        if let Ok(idx) = trimmed.parse::<usize>() {
            return Ok(Self::Index(idx));
        }
        Ok(Self::Name(trimmed.to_owned()))
    }
}

/// Resolve device specs against enumerated device metadata (`"all"` selects all discrete GPUs,
/// falling back to all compute-capable GPUs when no discrete GPU is present).
pub fn resolve_device_selectors_from_infos(
    specs: &[String],
    infos: &[VulkanDeviceInfo],
) -> Result<Vec<VulkanDeviceSelector>, InferError> {
    if specs.is_empty() {
        return Err(InferError::InvalidConfig(
            "--vulkan-device must not be empty".into(),
        ));
    }
    if specs.len() == 1 && specs[0].eq_ignore_ascii_case("all") {
        let discrete: Vec<VulkanDeviceSelector> = infos
            .iter()
            .filter(|d| d.is_discrete)
            .map(|d| VulkanDeviceSelector::Index(d.index))
            .collect();
        if !discrete.is_empty() {
            return Ok(discrete);
        }
        if !infos.is_empty() {
            return Ok(infos
                .iter()
                .map(|d| VulkanDeviceSelector::Index(d.index))
                .collect());
        }
        return Err(InferError::InvalidConfig(
            "no compute-capable Vulkan devices found".into(),
        ));
    }
    if specs.iter().any(|s| s.eq_ignore_ascii_case("all")) {
        return Err(InferError::InvalidConfig(
            "--vulkan-device 'all' cannot be combined with other devices".into(),
        ));
    }
    specs.iter().map(|s| VulkanDeviceSelector::parse(s)).collect()
}

/// Resolve `--vulkan-device` specs, performing read-only `list_devices()` only for `["all"]`.
pub fn resolve_device_selectors(specs: &[String]) -> Result<Vec<VulkanDeviceSelector>, InferError> {
    if specs.len() == 1 && specs[0].eq_ignore_ascii_case("all") {
        let infos = list_devices()?;
        return resolve_device_selectors_from_infos(specs, &infos);
    }
    resolve_device_selectors_from_infos(specs, &[])
}

/// Read-only metadata describing a Vulkan physical device (zero `vkCreateDevice` / VRAM allocation).
#[derive(Debug, Clone)]
pub struct VulkanDeviceInfo {
    pub index: usize,
    pub name: String,
    pub is_discrete: bool,
    pub vendor_id: u32,
    pub device_local_bytes: u64,
    pub max_storage_buffer_range: u64,
    pub has_cooperative_matrix: bool,
    pub has_shader_bfloat16: bool,
}

/// Supported subgroup-scope `SINT8 x SINT8 + SINT32 -> SINT32` cooperative matrix tile shape.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CoopMatrixInt8Config {
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub subgroup_size: u32,
}

/// Runtime capabilities detected on the active Vulkan 1.3 logical device.
#[derive(Debug, Clone)]
pub struct VulkanCapabilities {
    pub index: usize,
    pub name: String,
    pub is_discrete: bool,
    pub vendor_id: u32,
    pub subgroup_size: u32,
    pub min_subgroup_size: u32,
    pub max_subgroup_size: u32,
    pub max_compute_shared_memory_size: u32,
    pub max_compute_work_group_count: [u32; 3],
    pub max_buffer_size: u64,
    pub device_local_bytes: u64,
    pub has_cooperative_matrix: bool,
    pub has_shader_bfloat16: bool,
    pub coop_int8: Option<CoopMatrixInt8Config>,
}

struct OwnedInstance {
    instance: ash::Instance,
    debug: Option<DebugMessengerState>,
}

impl Drop for OwnedInstance {
    fn drop(&mut self) {
        unsafe {
            if let Some(debug) = self.debug.take() {
                debug
                    .loader
                    .destroy_debug_utils_messenger(debug.messenger, None);
            }
            self.instance.destroy_instance(None);
        }
    }
}

struct DebugMessengerState {
    loader: ash::ext::debug_utils::Instance,
    messenger: vk::DebugUtilsMessengerEXT,
    error_count: Box<AtomicUsize>,
}

unsafe extern "system" fn validation_callback(
    severity: vk::DebugUtilsMessageSeverityFlagsEXT,
    _ty: vk::DebugUtilsMessageTypeFlagsEXT,
    data: *const vk::DebugUtilsMessengerCallbackDataEXT<'_>,
    user_data: *mut c_void,
) -> vk::Bool32 {
    if severity.contains(vk::DebugUtilsMessageSeverityFlagsEXT::ERROR) {
        let counter = unsafe { &*(user_data as *const AtomicUsize) };
        counter.fetch_add(1, Ordering::Relaxed);
    }
    let msg = unsafe {
        if !data.is_null() && !(*data).p_message.is_null() {
            CStr::from_ptr((*data).p_message).to_string_lossy()
        } else {
            "<null>".into()
        }
    };
    eprintln!("[vulkan validation {severity:?}] {msg}");
    vk::FALSE
}

fn has_compute_queue(instance: &ash::Instance, pd: vk::PhysicalDevice) -> Option<u32> {
    let families = unsafe { instance.get_physical_device_queue_family_properties(pd) };
    families
        .iter()
        .position(|qf| qf.queue_flags.contains(vk::QueueFlags::COMPUTE))
        .map(|idx| idx as u32)
}

fn device_local_heap_bytes(instance: &ash::Instance, pd: vk::PhysicalDevice) -> u64 {
    let mem_props = unsafe { instance.get_physical_device_memory_properties(pd) };
    let mut total = 0u64;
    for heap in mem_props
        .memory_heaps
        .iter()
        .take(mem_props.memory_heap_count as usize)
    {
        if heap.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL) {
            total = total.saturating_add(heap.size);
        }
    }
    total
}

fn device_extension_flags(instance: &ash::Instance, pd: vk::PhysicalDevice) -> (bool, bool) {
    let exts = unsafe { instance.enumerate_device_extension_properties(pd) }.unwrap_or_default();
    let mut coop_matrix = false;
    let mut shader_bf16 = false;
    for ext in &exts {
        let name = unsafe { CStr::from_ptr(ext.extension_name.as_ptr()) };
        if name == COOP_MATRIX_EXT {
            coop_matrix = true;
        } else if name == SHADER_BF16_EXT {
            shader_bf16 = true;
        }
    }
    (coop_matrix, shader_bf16)
}

fn create_instance(
    entry: &ash::Entry,
    enable_validation: bool,
) -> Result<OwnedInstance, InferError> {
    let app_name = CString::new("droska-infer").unwrap();
    let app_info = vk::ApplicationInfo::default()
        .application_name(&app_name)
        .api_version(vk::make_api_version(0, 1, 3, 0));

    let mut layers: Vec<*const i8> = Vec::new();
    let mut exts: Vec<*const i8> = Vec::new();
    if enable_validation {
        let avail_layers =
            unsafe { entry.enumerate_instance_layer_properties() }.map_err(|e| vk_err("layers", e))?;
        let found = avail_layers.iter().any(|l| {
            let name = unsafe { CStr::from_ptr(l.layer_name.as_ptr()) };
            name == VALIDATION_LAYER_NAME
        });
        if !found {
            return Err(InferError::InvalidConfig(
                "Vulkan validation requested but VK_LAYER_KHRONOS_validation is not installed"
                    .into(),
            ));
        }
        layers.push(VALIDATION_LAYER_NAME.as_ptr());
        exts.push(ash::ext::debug_utils::NAME.as_ptr());
    }

    let create_info = vk::InstanceCreateInfo::default()
        .application_info(&app_info)
        .enabled_layer_names(&layers)
        .enabled_extension_names(&exts);
    let mut owned = OwnedInstance {
        instance: unsafe { entry.create_instance(&create_info, None) }
            .map_err(|e| vk_err("create_instance", e))?,
        debug: None,
    };

    if enable_validation {
        let loader = ash::ext::debug_utils::Instance::new(entry, &owned.instance);
        let error_count = Box::new(AtomicUsize::new(0));
        let user_ptr = (&*error_count as *const AtomicUsize) as *mut c_void;
        let msg_info = vk::DebugUtilsMessengerCreateInfoEXT::default()
            .message_severity(
                vk::DebugUtilsMessageSeverityFlagsEXT::ERROR
                    | vk::DebugUtilsMessageSeverityFlagsEXT::WARNING,
            )
            .message_type(
                vk::DebugUtilsMessageTypeFlagsEXT::GENERAL
                    | vk::DebugUtilsMessageTypeFlagsEXT::VALIDATION
                    | vk::DebugUtilsMessageTypeFlagsEXT::PERFORMANCE,
            )
            .pfn_user_callback(Some(validation_callback))
            .user_data(user_ptr);
        let messenger = unsafe { loader.create_debug_utils_messenger(&msg_info, None) }
            .map_err(|e| vk_err("create_debug_utils_messenger", e))?;
        owned.debug = Some(DebugMessengerState {
            loader,
            messenger,
            error_count,
        });
    }
    Ok(owned)
}

/// Enumerate available Vulkan compute-capable physical devices read-only (no VRAM allocation).
pub fn list_devices() -> Result<Vec<VulkanDeviceInfo>, InferError> {
    let entry = unsafe { ash::Entry::load() }.map_err(|e| vk_err("entry load", e))?;
    let owned = create_instance(&entry, false)?;
    let phys = unsafe { owned.instance.enumerate_physical_devices() }
        .map_err(|e| vk_err("enumerate_physical_devices", e))?;
    let mut out = Vec::with_capacity(phys.len());
    for (index, pd) in phys.into_iter().enumerate() {
        if has_compute_queue(&owned.instance, pd).is_none() {
            continue;
        }
        let props = unsafe { owned.instance.get_physical_device_properties(pd) };
        let name = unsafe { CStr::from_ptr(props.device_name.as_ptr()) }
            .to_string_lossy()
            .into_owned();
        let (has_cooperative_matrix, has_shader_bfloat16) =
            device_extension_flags(&owned.instance, pd);
        out.push(VulkanDeviceInfo {
            index,
            name,
            is_discrete: props.device_type == vk::PhysicalDeviceType::DISCRETE_GPU,
            vendor_id: props.vendor_id,
            device_local_bytes: device_local_heap_bytes(&owned.instance, pd),
            max_storage_buffer_range: u64::from(props.limits.max_storage_buffer_range),
            has_cooperative_matrix,
            has_shader_bfloat16,
        });
    }
    Ok(out)
}

/// Vulkan 1.3 BDA-capable compute device context.
/// Field order matters for `Drop`: `VulkanContext::drop` destroys `command_pool` and `device`,
/// then `instance` destroys the debug messenger and `VkInstance`, and finally `_entry` unloads `libvulkan`.
pub struct VulkanContext {
    instance: OwnedInstance,
    physical_device: vk::PhysicalDevice,
    device: ash::Device,
    pub queue: vk::Queue,
    pub queue_family_index: u32,
    pub command_pool: vk::CommandPool,
    pub capabilities: VulkanCapabilities,
    _entry: ash::Entry,
}

impl VulkanContext {
    /// Initialize Vulkan 1.3 on the device selected by `selector`, enabling validation if requested
    /// explicitly or via `DROSKA_VULKAN_VALIDATION=1`.
    pub fn new(
        selector: &VulkanDeviceSelector,
        enable_validation: bool,
    ) -> Result<Arc<Self>, InferError> {
        let env_val = std::env::var("DROSKA_VULKAN_VALIDATION")
            .ok()
            .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
        let want_validation = enable_validation || env_val;

        let entry = unsafe { ash::Entry::load() }.map_err(|e| vk_err("entry load", e))?;
        let owned = create_instance(&entry, want_validation)?;
        let phys_devices = unsafe { owned.instance.enumerate_physical_devices() }
            .map_err(|e| vk_err("enumerate_physical_devices", e))?;
        if phys_devices.is_empty() {
            return Err(InferError::InvalidConfig("no Vulkan devices found".into()));
        }

        let (index, physical_device) = match selector {
            VulkanDeviceSelector::Index(idx) => {
                let &pd = phys_devices.get(*idx).ok_or_else(|| {
                    InferError::InvalidConfig(format!(
                        "Vulkan device index {idx} out of range (found {})",
                        phys_devices.len()
                    ))
                })?;
                if has_compute_queue(&owned.instance, pd).is_none() {
                    return Err(InferError::InvalidConfig(format!(
                        "Vulkan device index {idx} has no compute queue"
                    )));
                }
                (*idx, pd)
            }
            VulkanDeviceSelector::Name(needle) => {
                let needle_low = needle.to_ascii_lowercase();
                let mut found = None;
                for (i, &pd) in phys_devices.iter().enumerate() {
                    if has_compute_queue(&owned.instance, pd).is_none() {
                        continue;
                    }
                    let props = unsafe { owned.instance.get_physical_device_properties(pd) };
                    let name = unsafe { CStr::from_ptr(props.device_name.as_ptr()) }
                        .to_string_lossy()
                        .to_ascii_lowercase();
                    if name.contains(&needle_low) {
                        found = Some((i, pd));
                        break;
                    }
                }
                found.ok_or_else(|| {
                    InferError::InvalidConfig(format!(
                        "no compute-capable Vulkan device matching '{needle}'"
                    ))
                })?
            }
            VulkanDeviceSelector::Auto => phys_devices
                .iter()
                .enumerate()
                .find(|(_, pd)| {
                    let p = unsafe { owned.instance.get_physical_device_properties(**pd) };
                    p.device_type == vk::PhysicalDeviceType::DISCRETE_GPU
                        && has_compute_queue(&owned.instance, **pd).is_some()
                })
                .or_else(|| {
                    phys_devices
                        .iter()
                        .enumerate()
                        .find(|(_, pd)| has_compute_queue(&owned.instance, **pd).is_some())
                })
                .map(|(i, &pd)| (i, pd))
                .ok_or_else(|| {
                    InferError::InvalidConfig("no compute-capable Vulkan devices found".into())
                })?,
        };

        let mut subgroup_props = vk::PhysicalDeviceSubgroupSizeControlProperties::default();
        let mut subgroup_base = vk::PhysicalDeviceSubgroupProperties::default();
        let mut v13_props = vk::PhysicalDeviceVulkan13Properties::default();
        let mut props2 = vk::PhysicalDeviceProperties2::default()
            .push_next(&mut subgroup_props)
            .push_next(&mut subgroup_base)
            .push_next(&mut v13_props);
        unsafe {
            owned
                .instance
                .get_physical_device_properties2(physical_device, &mut props2);
        }
        let p10 = &props2.properties;
        let name = unsafe { CStr::from_ptr(p10.device_name.as_ptr()) }
            .to_string_lossy()
            .into_owned();
        if p10.api_version < vk::make_api_version(0, 1, 3, 0) {
            return Err(InferError::InvalidConfig(format!(
                "Vulkan device '{name}' reports API version {}.{} < required 1.3",
                vk::api_version_major(p10.api_version),
                vk::api_version_minor(p10.api_version)
            )));
        }

        let mut avail_v11 = vk::PhysicalDeviceVulkan11Features::default();
        let mut avail_v12 = vk::PhysicalDeviceVulkan12Features::default();
        let mut avail_v13 = vk::PhysicalDeviceVulkan13Features::default();
        let mut avail_f2 = vk::PhysicalDeviceFeatures2::default()
            .push_next(&mut avail_v11)
            .push_next(&mut avail_v12)
            .push_next(&mut avail_v13);
        unsafe {
            owned
                .instance
                .get_physical_device_features2(physical_device, &mut avail_f2);
        }
        for (ok, feat) in [
            (
                avail_f2.features.shader_int64 == vk::TRUE,
                "shaderInt64",
            ),
            (
                avail_f2.features.shader_int16 == vk::TRUE,
                "shaderInt16",
            ),
            (
                avail_v11.storage_buffer16_bit_access == vk::TRUE,
                "storageBuffer16BitAccess",
            ),
            (
                avail_v12.storage_buffer8_bit_access == vk::TRUE,
                "storageBuffer8BitAccess",
            ),
            (avail_v12.shader_float16 == vk::TRUE, "shaderFloat16"),
            (avail_v12.shader_int8 == vk::TRUE, "shaderInt8"),
            (
                avail_v12.buffer_device_address == vk::TRUE,
                "bufferDeviceAddress",
            ),
            (
                avail_v13.shader_integer_dot_product == vk::TRUE,
                "shaderIntegerDotProduct",
            ),
            (
                avail_v13.subgroup_size_control == vk::TRUE,
                "subgroupSizeControl",
            ),
            (avail_v13.synchronization2 == vk::TRUE, "synchronization2"),
        ] {
            if !ok {
                return Err(InferError::InvalidConfig(format!(
                    "Vulkan device '{name}' lacks required baseline feature '{feat}'"
                )));
            }
        }

        let (has_cooperative_matrix, has_shader_bfloat16) =
            device_extension_flags(&owned.instance, physical_device);
        let coop_int8 = if has_cooperative_matrix
            && avail_v12.vulkan_memory_model == vk::TRUE
            && avail_v12.vulkan_memory_model_device_scope == vk::TRUE
        {
            let mut avail_coop = vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default();
            let mut avail_coop_f2 =
                vk::PhysicalDeviceFeatures2::default().push_next(&mut avail_coop);
            unsafe {
                owned
                    .instance
                    .get_physical_device_features2(physical_device, &mut avail_coop_f2);
            }
            if avail_coop.cooperative_matrix == vk::TRUE {
                let cm_loader =
                    ash::khr::cooperative_matrix::Instance::new(&entry, &owned.instance);
                let cm_props = unsafe {
                    cm_loader.get_physical_device_cooperative_matrix_properties(physical_device)
                }
                .unwrap_or_default();
                let candidates: Vec<(u32, u32, u32)> = cm_props
                    .iter()
                    .filter(|p| {
                        p.scope == vk::ScopeKHR::SUBGROUP
                            && p.a_type == vk::ComponentTypeKHR::SINT8
                            && p.b_type == vk::ComponentTypeKHR::SINT8
                            && p.c_type == vk::ComponentTypeKHR::SINT32
                            && p.result_type == vk::ComponentTypeKHR::SINT32
                            && p.m_size > 0
                            && p.m_size <= 16
                            && p.n_size >= 8
                            && p.n_size <= 16
                            && p.k_size > 0
                            && p.k_size <= 64
                            && 64u32.is_multiple_of(p.k_size)
                    })
                    .map(|p| (p.m_size, p.n_size, p.k_size))
                    .collect();
                candidates
                    .iter()
                    .copied()
                    .find(|&t| t == (8, 16, 32))
                    .or_else(|| candidates.iter().copied().find(|&t| t == (16, 16, 32)))
                    .or_else(|| candidates.first().copied())
                    .map(|(m, n, k)| CoopMatrixInt8Config {
                        m,
                        n,
                        k,
                        subgroup_size: subgroup_base.subgroup_size,
                    })
            } else {
                None
            }
        } else {
            None
        };

        let mut enabled_exts: Vec<*const i8> = Vec::new();
        if coop_int8.is_some() {
            enabled_exts.push(COOP_MATRIX_EXT.as_ptr());
        }
        if has_shader_bfloat16 {
            enabled_exts.push(SHADER_BF16_EXT.as_ptr());
        }

        let queue_family_index = has_compute_queue(&owned.instance, physical_device).unwrap();
        let priorities = [1.0_f32];
        let queue_info = vk::DeviceQueueCreateInfo::default()
            .queue_family_index(queue_family_index)
            .queue_priorities(&priorities);

        let mut req_v11 = vk::PhysicalDeviceVulkan11Features::default()
            .storage_buffer16_bit_access(true);
        let mut req_v12 = vk::PhysicalDeviceVulkan12Features::default()
            .storage_buffer8_bit_access(true)
            .shader_float16(true)
            .shader_int8(true)
            .buffer_device_address(true);
        if coop_int8.is_some() {
            req_v12 = req_v12
                .vulkan_memory_model(true)
                .vulkan_memory_model_device_scope(true);
        }
        let mut req_v13 = vk::PhysicalDeviceVulkan13Features::default()
            .shader_integer_dot_product(true)
            .subgroup_size_control(true)
            .synchronization2(true);
        let mut req_coop =
            vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default().cooperative_matrix(true);
        let req_f10 = vk::PhysicalDeviceFeatures::default()
            .shader_int64(true)
            .shader_int16(true);
        let mut req_f2 = vk::PhysicalDeviceFeatures2::default()
            .features(req_f10)
            .push_next(&mut req_v11)
            .push_next(&mut req_v12)
            .push_next(&mut req_v13);
        if coop_int8.is_some() {
            req_f2 = req_f2.push_next(&mut req_coop);
        }

        let device_info = vk::DeviceCreateInfo::default()
            .push_next(&mut req_f2)
            .queue_create_infos(std::slice::from_ref(&queue_info))
            .enabled_extension_names(&enabled_exts);
        let device = unsafe { owned.instance.create_device(physical_device, &device_info, None) }
            .map_err(|e| vk_err("create_device", e))?;
        let queue = unsafe { device.get_device_queue(queue_family_index, 0) };

        let pool_info = vk::CommandPoolCreateInfo::default()
            .queue_family_index(queue_family_index)
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
        let command_pool = match unsafe { device.create_command_pool(&pool_info, None) } {
            Ok(pool) => pool,
            Err(e) => {
                unsafe { device.destroy_device(None) };
                return Err(vk_err("create_command_pool", e));
            }
        };

        let capabilities = VulkanCapabilities {
            index,
            name,
            is_discrete: p10.device_type == vk::PhysicalDeviceType::DISCRETE_GPU,
            vendor_id: p10.vendor_id,
            subgroup_size: subgroup_base.subgroup_size,
            min_subgroup_size: subgroup_props.min_subgroup_size,
            max_subgroup_size: subgroup_props.max_subgroup_size,
            max_compute_shared_memory_size: p10.limits.max_compute_shared_memory_size,
            max_compute_work_group_count: p10.limits.max_compute_work_group_count,
            max_buffer_size: v13_props.max_buffer_size,
            device_local_bytes: device_local_heap_bytes(&owned.instance, physical_device),
            has_cooperative_matrix,
            has_shader_bfloat16,
            coop_int8,
        };

        Ok(Arc::new(Self {
            _entry: entry,
            instance: owned,
            physical_device,
            device,
            queue,
            queue_family_index,
            command_pool,
            capabilities,
        }))
    }

    #[inline]
    pub fn device(&self) -> &ash::Device {
        &self.device
    }

    /// Number of Vulkan validation errors reported since context creation (`0` when disabled).
    #[inline]
    pub fn validation_error_count(&self) -> usize {
        self.instance
            .debug
            .as_ref()
            .map_or(0, |d| d.error_count.load(Ordering::Relaxed))
    }

    pub fn find_memory_type(
        &self,
        type_filter: u32,
        required: vk::MemoryPropertyFlags,
    ) -> Result<u32, InferError> {
        let mem_props = unsafe {
            self.instance
                .instance
                .get_physical_device_memory_properties(self.physical_device)
        };
        for i in 0..mem_props.memory_type_count {
            if (type_filter & (1 << i)) != 0
                && mem_props.memory_types[i as usize]
                    .property_flags
                    .contains(required)
            {
                return Ok(i);
            }
        }
        Err(InferError::InvalidConfig(format!(
            "no Vulkan memory type matching flags {required:?}"
        )))
    }
}

impl Drop for VulkanContext {
    fn drop(&mut self) {
        unsafe {
            let _ = self.device.device_wait_idle();
            self.device.destroy_command_pool(self.command_pool, None);
            self.device.destroy_device(None);
        }
    }
}
