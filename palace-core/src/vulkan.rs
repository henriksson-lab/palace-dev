use crate::storage::gpu::Allocator;
use crate::storage::gpu::MemoryLocation;
use crate::task::Request;
use crate::util::IdGenerator;
use crate::{
    gpu::{Access, Stage, SubmissionEpoch, SubmissionTracker},
    Error,
};
use ash::ext::debug_utils;
use ash::khr::push_descriptor;
use ash::khr::surface as surface_ext;
use ash::khr::swapchain;

#[cfg(target_family = "unix")]
use ash::khr::{wayland_surface, xcb_surface, xlib_surface};

#[cfg(target_family = "windows")]
use ash::khr::win32_surface;

pub use ash::vk;
use id::Identify;
use std::borrow::Cow;
use std::cell::Cell;
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::ffi::{c_char, CStr};
use std::sync::atomic::AtomicBool;
use std::sync::atomic::Ordering;
use std::time::Duration;

use self::state::ResourceId;
use self::state::VulkanState;

pub mod memory;
pub mod pipeline;
pub mod shader;
pub mod state;
pub mod window;

/// Vulkan is currently the only executor, so it performs the translation from the owned
/// operator vocabulary at the backend boundary. New backends do not need to inherit `ash` flag
/// types merely to describe resource intent.
impl Stage {
    pub(crate) fn to_vulkan(self) -> vk::PipelineStageFlags2 {
        let mut flags = vk::PipelineStageFlags2::empty();
        if self.contains(Stage::COMPUTE_SHADER) {
            flags |= vk::PipelineStageFlags2::COMPUTE_SHADER;
        }
        if self.contains(Stage::TRANSFER) {
            flags |= vk::PipelineStageFlags2::TRANSFER;
        }
        if self.contains(Stage::FRAGMENT_SHADER) {
            flags |= vk::PipelineStageFlags2::FRAGMENT_SHADER;
        }
        if self.contains(Stage::COLOR_ATTACHMENT_OUTPUT) {
            flags |= vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT;
        }
        if self.contains(Stage::ALL_COMMANDS) {
            flags |= vk::PipelineStageFlags2::ALL_COMMANDS;
        }
        flags
    }
}

impl Access {
    pub(crate) fn to_vulkan(self) -> vk::AccessFlags2 {
        let mut flags = vk::AccessFlags2::empty();
        if self.contains(Access::SHADER_READ) {
            flags |= vk::AccessFlags2::SHADER_READ;
        }
        if self.contains(Access::SHADER_WRITE) {
            flags |= vk::AccessFlags2::SHADER_WRITE;
        }
        if self.contains(Access::TRANSFER_READ) {
            flags |= vk::AccessFlags2::TRANSFER_READ;
        }
        if self.contains(Access::TRANSFER_WRITE) {
            flags |= vk::AccessFlags2::TRANSFER_WRITE;
        }
        if self.contains(Access::MEMORY_READ) {
            flags |= vk::AccessFlags2::MEMORY_READ;
        }
        if self.contains(Access::MEMORY_WRITE) {
            flags |= vk::AccessFlags2::MEMORY_WRITE;
        }
        flags
    }
}

const REQUIRED_EXTENSION_NAMES: &[*const std::ffi::c_char] = &[
    debug_utils::NAME.as_ptr(),
    surface_ext::NAME.as_ptr(),
    #[cfg(target_family = "unix")]
    xlib_surface::NAME.as_ptr(),
    #[cfg(target_family = "unix")]
    xcb_surface::NAME.as_ptr(),
    #[cfg(target_family = "unix")]
    wayland_surface::NAME.as_ptr(),
    #[cfg(target_family = "windows")]
    win32_surface::NAME.as_ptr(),
];
const REQUIRED_DEVICE_EXTENSION_NAMES: &[*const std::ffi::c_char] =
    &[push_descriptor::NAME.as_ptr(), swapchain::NAME.as_ptr()];

#[cfg(debug_assertions)]
const DEFAULT_LAYER_NAMES: &[&CStr] = &[cstr::cstr!("VK_LAYER_KHRONOS_validation")];

#[cfg(not(debug_assertions))]
const DEFAULT_LAYER_NAMES: &[&CStr] = &[];

static ANY_DEBUG_FAILURES: AtomicBool = AtomicBool::new(false);

unsafe extern "system" fn vulkan_debug_callback(
    message_severity: vk::DebugUtilsMessageSeverityFlagsEXT,
    message_type: vk::DebugUtilsMessageTypeFlagsEXT,
    p_callback_data: *const vk::DebugUtilsMessengerCallbackDataEXT,
    _user_data: *mut std::os::raw::c_void,
) -> vk::Bool32 {
    let callback_data = *p_callback_data;
    let message_id_number: i32 = callback_data.message_id_number as i32;

    let message_id_name = if callback_data.p_message_id_name.is_null() {
        Cow::from("")
    } else {
        CStr::from_ptr(callback_data.p_message_id_name).to_string_lossy()
    };

    let message = if callback_data.p_message.is_null() {
        Cow::from("")
    } else {
        CStr::from_ptr(callback_data.p_message).to_string_lossy()
    };

    println!(
        "[Vulkan Debug Callback --- {:?} / {:?} --- {} / {} ]\n\t{}\n",
        message_type,
        message_severity,
        message_id_name,
        &message_id_number.to_string(),
        message
    );

    if message_severity >= vk::DebugUtilsMessageSeverityFlagsEXT::WARNING {
        ANY_DEBUG_FAILURES.store(true, Ordering::Relaxed);
    }

    vk::FALSE
}

#[derive(Clone)]
pub struct GlobalFunctions {
    debug_utils_ext: debug_utils::Instance,
    surface_ext: surface_ext::Instance,
}

#[allow(dead_code)]
pub struct VulkanContext {
    pub entry: ash::Entry,

    pub instance: ash::Instance,
    debug_callback: vk::DebugUtilsMessengerEXT,
    pub functions: GlobalFunctions,

    device_contexts: BTreeMap<DeviceId, DeviceContext>,
}

impl VulkanContext {
    pub fn new(gpu_mem_capacity: u64, devices: Vec<usize>) -> Result<Self, Error> {
        unsafe {
            let entry = ash::Entry::load()?;

            // Create instance
            let application_name = cstr::cstr!("palace");
            let application_info = vk::ApplicationInfo::default()
                .application_name(application_name)
                .engine_name(application_name)
                .api_version(vk::API_VERSION_1_3);

            let available_layers = entry.enumerate_instance_layer_properties()?;
            let enabled_layers: Vec<_> = DEFAULT_LAYER_NAMES
                .iter()
                .filter(|required| {
                    available_layers.iter().any(|available| {
                        CStr::from_ptr(available.layer_name.as_ptr()) == **required
                    })
                })
                .collect();
            if enabled_layers.len() != DEFAULT_LAYER_NAMES.len() {
                eprintln!(
                    "Palace Vulkan validation layer is unavailable; continuing without validation"
                );
            }
            let layer_names_raw: Vec<*const c_char> = enabled_layers
                .iter()
                .map(|raw_name| raw_name.as_ptr())
                .collect();

            let create_info = vk::InstanceCreateInfo::default()
                .application_info(&application_info)
                .enabled_layer_names(&layer_names_raw)
                .enabled_extension_names(REQUIRED_EXTENSION_NAMES);
            let instance = entry
                .create_instance(&create_info, None)
                .expect("Instance creation failed.");

            // Register debug callback
            let create_info = vk::DebugUtilsMessengerCreateInfoEXT::default()
                .message_severity(
                    vk::DebugUtilsMessageSeverityFlagsEXT::ERROR
                        | vk::DebugUtilsMessageSeverityFlagsEXT::WARNING, // | vk::DebugUtilsMessageSeverityFlagsEXT::INFO
                )
                .message_type(
                    vk::DebugUtilsMessageTypeFlagsEXT::GENERAL
                        | vk::DebugUtilsMessageTypeFlagsEXT::VALIDATION
                        | vk::DebugUtilsMessageTypeFlagsEXT::PERFORMANCE,
                )
                .pfn_user_callback(Some(vulkan_debug_callback));
            let debug_utils_ext = debug_utils::Instance::new(&entry, &instance);
            let surface_ext = surface_ext::Instance::new(&entry, &instance);
            let functions = GlobalFunctions {
                surface_ext,
                debug_utils_ext,
            };
            let debug_callback = functions
                .debug_utils_ext
                .create_debug_utils_messenger(&create_info, None)
                .unwrap();

            // Create device contexts
            let physical_devices = instance
                .enumerate_physical_devices()
                .expect("Failed to enumerate physical devices.");
            let device_contexts: BTreeMap<DeviceId, DeviceContext> = physical_devices
                .iter()
                .enumerate()
                .filter_map(|(device_num, physical_device)| {
                    let device_id = DeviceId(device_num);
                    if devices.is_empty() || devices.contains(&device_num) {
                        instance
                            .get_physical_device_queue_family_properties(*physical_device)
                            .iter()
                            .enumerate()
                            .find_map(|(index, info)| {
                                if info
                                    .queue_flags
                                    .contains(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE)
                                {
                                    DeviceContext::new(
                                        device_id,
                                        &instance,
                                        *physical_device,
                                        index as u32,
                                        info.queue_count,
                                        gpu_mem_capacity,
                                    )
                                    .ok()
                                    .map(|d| (device_id, d))
                                } else {
                                    None
                                }
                            })
                    } else {
                        None
                    }
                })
                .collect();
            assert!(
                !device_contexts.is_empty(),
                "Unable to find suitable physical devices."
            );

            // Return VulkanManager
            println!(
                "Finished initializing Vulkan! ({} devices)",
                device_contexts.len()
            );

            Ok(VulkanContext {
                entry,

                instance,
                debug_callback,
                functions,

                device_contexts,
            })
        }
    }

    pub fn device_contexts(&self) -> &BTreeMap<DeviceId, DeviceContext> {
        &self.device_contexts
    }

    pub fn checked_device_id(&self, raw: usize) -> Option<DeviceId> {
        self.device_contexts.get(&DeviceId(raw)).map(|d| d.id)
    }
}

impl Drop for VulkanContext {
    fn drop(&mut self) {
        unsafe {
            for device_context in std::mem::take(&mut self.device_contexts).into_iter() {
                std::mem::drop(device_context);
            }

            self.functions
                .debug_utils_ext
                .destroy_debug_utils_messenger(self.debug_callback, None);
            self.instance.destroy_instance(None);
        }

        if ANY_DEBUG_FAILURES.load(Ordering::Relaxed) == true {
            panic!("There were vulkan validation failures!");
        }
    }
}

unsafe fn strcmp(v1: *const std::ffi::c_char, v2: *const std::ffi::c_char) -> bool {
    CStr::from_ptr(v1) == CStr::from_ptr(v2)
}

#[derive(Clone)]
pub struct DeviceFunctions {
    pub device: ash::Device,
    pub debug_utils_ext: debug_utils::Device,
    pub push_descriptor_ext: push_descriptor::Device,
    pub swap_chain_ext: swapchain::Device, //TODO: Make optional?
}

impl std::ops::Deref for DeviceFunctions {
    type Target = ash::Device;

    fn deref(&self) -> &Self::Target {
        &self.device
    }
}

pub struct RawCommandBuffer {
    buffer: vk::CommandBuffer,
    fence: vk::Fence,
}
pub struct CommandBuffer {
    buffer: vk::CommandBuffer,
    fence: vk::Fence,
    id: CmdBufferSubmissionId,
    functions: DeviceFunctions,
    oldest_finished_epoch: SubmissionEpoch,
    used_since: Cell<Option<std::time::Instant>>,
    wait_semaphores: RefCell<Vec<vk::SemaphoreSubmitInfo<'static>>>,
    signal_semaphores: RefCell<Vec<vk::SemaphoreSubmitInfo<'static>>>,
}

impl CommandBuffer {
    pub unsafe fn raw(&self) -> vk::CommandBuffer {
        self.buffer
    }

    pub fn id(&self) -> CmdBufferSubmissionId {
        self.id
    }

    pub fn functions(&self) -> &DeviceFunctions {
        &self.functions
    }

    pub fn wait_semaphore(&mut self, s: vk::SemaphoreSubmitInfo<'static>) {
        self.wait_semaphores.borrow_mut().push(s);
    }

    pub fn signal_semaphore(&mut self, s: vk::SemaphoreSubmitInfo<'static>) {
        self.signal_semaphores.borrow_mut().push(s);
    }

    pub fn age(&self) -> std::time::Duration {
        self.used_since
            .get()
            .map(|b| b.elapsed())
            .unwrap_or(std::time::Duration::from_secs(0))
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Identify)]
pub struct DeviceId(usize);
impl DeviceId {
    pub fn inner(&self) -> usize {
        self.0
    }
}

#[derive(Debug, Copy, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CmdBufferSubmissionId {
    pub device: DeviceId,
    pub epoch: SubmissionEpoch,
}

#[derive(Debug, Copy, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SrcBarrierInfo {
    pub stage: vk::PipelineStageFlags2,
    pub access: vk::AccessFlags2,
}

#[derive(Debug, Copy, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct DstBarrierInfo {
    pub stage: vk::PipelineStageFlags2,
    pub access: vk::AccessFlags2,
}

impl SrcBarrierInfo {
    /// Transitional constructor for operators migrated to the backend-owned vocabulary.
    pub fn from_semantics(stage: Stage, access: Access) -> Self {
        Self {
            stage: stage.to_vulkan(),
            access: access.to_vulkan(),
        }
    }
}

impl DstBarrierInfo {
    /// Transitional constructor for operators migrated to the backend-owned vocabulary.
    pub fn from_semantics(stage: Stage, access: Access) -> Self {
        Self {
            stage: stage.to_vulkan(),
            access: access.to_vulkan(),
        }
    }
}

#[derive(Debug, Copy, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct BarrierInfo {
    pub src: SrcBarrierInfo,
    pub dst: DstBarrierInfo,
    pub device: DeviceId,
}

pub enum CmdBufferCycleResult {
    Submitted(CmdBufferSubmissionId),
    TooYoung,
    EmptyFinished(CmdBufferSubmissionId),
}

#[allow(unused)]
pub struct DeviceContext {
    instance: ash::Instance,
    memory_budget_ext: bool,
    physical_device: vk::PhysicalDevice,
    physical_device_memory_properties: vk::PhysicalDeviceMemoryProperties,
    physical_device_properties: vk::PhysicalDeviceProperties,
    physical_device_properties_13: vk::PhysicalDeviceVulkan13Properties<'static>,
    subgroup_feedback: bool,
    queue_family_index: u32,
    queue_count: u32,

    functions: DeviceFunctions,
    queues: Vec<vk::Queue>,

    command_pool: vk::CommandPool,
    available_command_buffers: RefCell<Vec<RawCommandBuffer>>,
    waiting_command_buffers: RefCell<BTreeMap<SubmissionEpoch, RawCommandBuffer>>,
    current_command_buffer: RefCell<CommandBuffer>,
    oldest_finished: Cell<SubmissionEpoch>,

    pub id: DeviceId,
    submission_count: IdGenerator<u64>,

    vulkan_states: state::Cache,
    pub storage: crate::storage::gpu::Storage,
    pub staging_to_gpu: memory::BufferStash,
    pub staging_to_cpu: memory::BufferStash,
    pub tmp_states: memory::TempStates,
}

/// Device-local memory of one device, summed over its device-local heaps.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeviceMemoryReport {
    /// Total size of the device-local heaps.
    pub heap_bytes: u64,
    /// What this process may currently use (`VK_EXT_memory_budget`): the heap size less what
    /// other processes hold, as estimated by the driver. `None` without the extension.
    pub budget_bytes: Option<u64>,
    /// What this process currently uses on these heaps. `None` without the extension.
    pub usage_bytes: Option<u64>,
}

impl DeviceMemoryReport {
    /// Bytes this process could still allocate before reaching its budget (heap size without the
    /// extension, which knows nothing about other processes).
    pub fn available_bytes(&self) -> u64 {
        match (self.budget_bytes, self.usage_bytes) {
            (Some(budget), Some(usage)) => budget.saturating_sub(usage),
            _ => self.heap_bytes,
        }
    }
}

impl DeviceContext {
    /// Current device-local memory budget and usage of this device.
    pub fn memory_report(&self) -> DeviceMemoryReport {
        let heaps = &self.physical_device_memory_properties.memory_heaps
            [..self.physical_device_memory_properties.memory_heap_count as usize];
        let local = |index: usize| heaps[index].flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL);
        let heap_bytes = (0..heaps.len())
            .filter(|&i| local(i))
            .map(|i| heaps[i].size)
            .sum();
        if !self.memory_budget_ext {
            return DeviceMemoryReport {
                heap_bytes,
                budget_bytes: None,
                usage_bytes: None,
            };
        }
        let mut budget = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
        let mut props2 = vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut budget);
        // Safety: the physical device belongs to this instance, and the chained structure is
        // valid because the device reports VK_EXT_memory_budget.
        unsafe {
            self.instance
                .get_physical_device_memory_properties2(self.physical_device, &mut props2)
        };
        let budget_bytes = (0..heaps.len())
            .filter(|&i| local(i))
            .map(|i| budget.heap_budget[i])
            .sum();
        let usage_bytes = (0..heaps.len())
            .filter(|&i| local(i))
            .map(|i| budget.heap_usage[i])
            .sum();
        DeviceMemoryReport {
            heap_bytes,
            budget_bytes: Some(budget_bytes),
            usage_bytes: Some(usage_bytes),
        }
    }

    pub fn new(
        id: DeviceId,
        instance: &ash::Instance,
        physical_device: vk::PhysicalDevice,
        queue_family_index: u32,
        queue_count: u32,
        mem_capacity: u64,
    ) -> Result<Self, Error> {
        unsafe {
            let device_extension_props = instance
                .enumerate_device_extension_properties(physical_device)
                .unwrap();

            for ext in REQUIRED_DEVICE_EXTENSION_NAMES {
                if device_extension_props
                    .iter()
                    .find(|p| strcmp(*ext, p.extension_name.as_ptr()))
                    .is_none()
                {
                    return Err(format!(
                        "Device does not support extension {}",
                        CStr::from_ptr(*ext).to_string_lossy()
                    )
                    .into());
                }
            }

            // Create logical device
            let queue_priorities = vec![0 as f32; queue_count as usize];
            let queue_create_info = vk::DeviceQueueCreateInfo::default()
                .queue_family_index(queue_family_index)
                .queue_priorities(&queue_priorities);
            let mut enabled_features_13 = vk::PhysicalDeviceVulkan13Features::default()
                .synchronization2(true)
                .compute_full_subgroups(true);
            let mut enabled_features_12 = vk::PhysicalDeviceVulkan12Features::default()
                .shader_buffer_int64_atomics(true)
                .buffer_device_address(true)
                .scalar_block_layout(true)
                .runtime_descriptor_array(true)
                .descriptor_binding_partially_bound(true)
                .storage_buffer8_bit_access(true)
                .shader_storage_buffer_array_non_uniform_indexing(true)
                .shader_int8(true);
            let mut enabled_features_11 =
                vk::PhysicalDeviceVulkan11Features::default().storage_buffer16_bit_access(true);

            let enabled_features = vk::PhysicalDeviceFeatures::default()
                .shader_int64(true)
                .shader_int16(true)
                .shader_float64(false)
                .fragment_stores_and_atomics(true);
            let create_info = vk::DeviceCreateInfo::default()
                .queue_create_infos(std::slice::from_ref(&queue_create_info))
                .enabled_extension_names(REQUIRED_DEVICE_EXTENSION_NAMES)
                .enabled_features(&enabled_features)
                .push_next(&mut enabled_features_11)
                .push_next(&mut enabled_features_12)
                .push_next(&mut enabled_features_13);
            let device = instance
                .create_device(physical_device, &create_info, None)
                .map_err(|error| format!("Vulkan device creation failed: {error}"))?;

            let debug_utils_ext = debug_utils::Device::new(instance, &device);
            let push_descriptor_ext = push_descriptor::Device::new(instance, &device);
            let swap_chain_ext = swapchain::Device::new(instance, &device);

            // Get device queues
            let queues: Vec<vk::Queue> = (0..queue_count)
                .map(|index| device.get_device_queue(queue_family_index, index))
                .collect();

            // Create command pool
            let create_info = vk::CommandPoolCreateInfo::default()
                .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER)
                .queue_family_index(queue_family_index);
            let command_pool = device
                .create_command_pool(&create_info, None)
                .expect("Command pool creation failed.");
            let command_buffers = RefCell::new(Vec::new());

            let vulkan_states = state::Cache::default();

            let allocator = Allocator::new(
                instance.clone(),
                device.clone(),
                physical_device,
                mem_capacity,
            );

            let staging_to_cpu = memory::BufferStash::new(
                MemoryLocation::GpuToCpu,
                vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST,
            );
            let staging_to_gpu = memory::BufferStash::new(
                MemoryLocation::CpuToGpu,
                vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC,
            );

            let physical_device_memory_properties =
                instance.get_physical_device_memory_properties(physical_device);

            let physical_device_properties =
                instance.get_physical_device_properties(physical_device);

            let mut physical_device_properties_13 =
                ash::vk::PhysicalDeviceVulkan13Properties::default();
            let mut subgroup_properties = vk::PhysicalDeviceSubgroupProperties::default();
            let mut props2 = ash::vk::PhysicalDeviceProperties2::default()
                .push_next(&mut physical_device_properties_13)
                .push_next(&mut subgroup_properties);

            instance.get_physical_device_properties2(physical_device, &mut props2);

            // We start epochs at one so that oldest_finished (with value 0) means that none are
            // finished, yet.
            let oldest_finished = Cell::new(SubmissionEpoch::INITIAL);
            let submission_count = IdGenerator::default();
            submission_count.next(); //Throw away id 0;

            let functions = DeviceFunctions {
                device,
                debug_utils_ext,
                push_descriptor_ext,
                swap_chain_ext,
            };

            let current_command_buffer = Self::create_command_buffer(command_pool, &functions);
            let begin_info = vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            functions
                .begin_command_buffer(current_command_buffer.buffer, &begin_info)
                .expect("Failed to begin command buffer.");

            let current_command_buffer = RefCell::new(Self::pack_cmd_buffer(
                functions.clone(),
                current_command_buffer,
                id,
                &submission_count,
                oldest_finished.get(),
            ));

            let storage = crate::storage::gpu::Storage::new(id, allocator);

            let memory_budget_ext = device_extension_props
                .iter()
                .any(|p| strcmp(ash::ext::memory_budget::NAME.as_ptr(), p.extension_name.as_ptr()));

            Ok(DeviceContext {
                instance: instance.clone(),
                memory_budget_ext,
                physical_device,
                physical_device_memory_properties,
                physical_device_properties,
                physical_device_properties_13,
                subgroup_feedback: subgroup_properties
                    .supported_stages
                    .contains(vk::ShaderStageFlags::COMPUTE)
                    && subgroup_properties
                        .supported_operations
                        .contains(vk::SubgroupFeatureFlags::BASIC | vk::SubgroupFeatureFlags::VOTE)
                    && std::env::var_os("PALACE_SCALAR_FEEDBACK").is_none(),
                queue_family_index,
                queue_count,

                functions,
                queues,

                command_pool,
                available_command_buffers: command_buffers,
                waiting_command_buffers: RefCell::new(Default::default()),
                current_command_buffer,
                oldest_finished,

                id,
                submission_count,

                vulkan_states,
                storage,
                staging_to_cpu,
                staging_to_gpu,
                tmp_states: Default::default(),
            })
        }
    }

    pub fn functions(&self) -> &DeviceFunctions {
        &self.functions
    }

    #[track_caller]
    pub fn request_state<'a, T: VulkanState + 'static, D: Identify>(
        &'a self,
        data: D,
        init: fn(&DeviceContext, D) -> Result<T, crate::Error>,
    ) -> Result<&'a T, crate::Error> {
        let id = ResourceId::new();
        self.vulkan_states.get(id, self, data, init)
    }

    /// Identical feedback within an active compute subgroup can use one atomic insertion.
    /// PALACE_SCALAR_FEEDBACK provides a reference path for diagnostics and pixel comparisons.
    pub fn subgroup_feedback(&self) -> bool {
        self.subgroup_feedback
    }

    pub fn physical_device_properties(&self) -> &vk::PhysicalDeviceProperties {
        &self.physical_device_properties
    }

    pub fn physical_device_properties_13(&self) -> &vk::PhysicalDeviceVulkan13Properties<'_> {
        &self.physical_device_properties_13
    }

    pub fn find_memory_type_index(
        &self,
        memory_requirements: &vk::MemoryRequirements,
        memory_property_flags: vk::MemoryPropertyFlags,
    ) -> Option<u32> {
        self.physical_device_memory_properties.memory_types
            [..self.physical_device_memory_properties.memory_type_count as _]
            .iter()
            .enumerate()
            .find(|(index, memory_type)| {
                (0x1 << index) & memory_requirements.memory_type_bits != 0
                    && memory_type.property_flags & memory_property_flags == memory_property_flags
            })
            .map(|(index, _memory_type)| index as _)
    }

    pub fn cmd_buffer_completed(&self, epoch: SubmissionEpoch) -> bool {
        self.waiting_command_buffers
            .borrow()
            .first_key_value()
            .map(|(k, _)| k > &epoch)
            .unwrap_or_else(|| self.current_command_buffer.borrow().id.epoch > epoch)
    }

    pub fn current_epoch(&self) -> SubmissionEpoch {
        self.current_command_buffer.borrow().id.epoch
    }

    pub fn oldest_finished_epoch(&self) -> SubmissionEpoch {
        self.oldest_finished.get()
    }

    fn create_command_buffer(
        command_pool: vk::CommandPool,
        functions: &DeviceFunctions,
    ) -> RawCommandBuffer {
        // Create command buffer
        let create_info = vk::CommandBufferAllocateInfo::default()
            .command_pool(command_pool)
            .command_buffer_count(1);
        let command_buffer = unsafe {
            *functions
                .allocate_command_buffers(&create_info)
                .expect("Failed to allocate command buffer.")
                .first()
                .unwrap()
        };

        // Create fence
        let create_info = vk::FenceCreateInfo::default();
        let fence = unsafe {
            functions
                .create_fence(&create_info, None)
                .expect("Failed to create fence.")
        };

        RawCommandBuffer {
            buffer: command_buffer,
            fence,
        }
    }

    fn pack_cmd_buffer(
        functions: DeviceFunctions,
        RawCommandBuffer { buffer, fence }: RawCommandBuffer,
        id: DeviceId,
        submission_count: &IdGenerator<u64>,
        oldest_finished_epoch: SubmissionEpoch,
    ) -> CommandBuffer {
        let submission_id = submission_count.next();

        let id = CmdBufferSubmissionId {
            device: id,
            epoch: SubmissionEpoch::new(submission_id),
        };

        CommandBuffer {
            buffer,
            fence,
            id,
            functions,
            oldest_finished_epoch,
            used_since: Cell::new(None),
            wait_semaphores: Default::default(),
            signal_semaphores: Default::default(),
        }
    }

    pub(crate) fn try_submit_and_cycle_command_buffer(
        &self,
        min_age: Duration,
    ) -> CmdBufferCycleResult {
        let mut current = self.current_command_buffer.borrow_mut();
        if current.age() < min_age {
            if current.used_since.get().is_none() {
                let prev_epoch = CmdBufferSubmissionId {
                    device: self.id,
                    epoch: current.id.epoch,
                };
                current.id.epoch = SubmissionEpoch::new(self.submission_count.next());
                //println!(
                //    "{:?} Incrementing unused epoch from {} to {}",
                //    self.id, prev_epoch.epoch.0, current.id.epoch.0
                //);
                return CmdBufferCycleResult::EmptyFinished(prev_epoch);
                //return CmdBufferCycleResult::TooYoung;
            } else {
                return CmdBufferCycleResult::TooYoung;
            }
        }

        // Create new
        let next_cmd_buffer = self
            .available_command_buffers
            .borrow_mut()
            .pop()
            .unwrap_or_else(|| Self::create_command_buffer(self.command_pool, &self.functions));

        let next_cmd_buffer = Self::pack_cmd_buffer(
            self.functions.clone(),
            next_cmd_buffer,
            self.id,
            &self.submission_count,
            self.oldest_finished_epoch(),
        );

        assert_eq!(
            unsafe { self.functions.get_fence_status(next_cmd_buffer.fence) },
            Ok(false)
        );

        let begin_info = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        unsafe {
            self.functions
                .begin_command_buffer(next_cmd_buffer.buffer, &begin_info)
                .expect("Failed to begin command buffer.")
        };

        // Swap current
        let prev_cmd_buffer = std::mem::replace(&mut *current, next_cmd_buffer);

        // Submit current
        unsafe {
            self.functions
                .end_command_buffer(prev_cmd_buffer.buffer)
                .unwrap()
        };
        let wait_semaphores = prev_cmd_buffer.wait_semaphores.borrow();
        let signal_semaphores = prev_cmd_buffer.signal_semaphores.borrow();

        let cmd_infos =
            [vk::CommandBufferSubmitInfo::default().command_buffer(prev_cmd_buffer.buffer)];
        let submit = vk::SubmitInfo2::default()
            .command_buffer_infos(&cmd_infos)
            .wait_semaphore_infos(&wait_semaphores)
            .signal_semaphore_infos(&signal_semaphores);
        let submits = [submit];
        unsafe {
            self.functions
                .queue_submit2(
                    *self.queues.first().unwrap(),
                    &submits,
                    prev_cmd_buffer.fence,
                )
                .expect("Failed to submit command buffers to queue.")
        };

        // Stow away prev one as waiting
        let CommandBuffer {
            buffer, fence, id, ..
        } = prev_cmd_buffer;
        let CmdBufferSubmissionId { epoch, .. } = id;
        self.waiting_command_buffers
            .borrow_mut()
            .insert(epoch, RawCommandBuffer { buffer, fence });

        CmdBufferCycleResult::Submitted(id)
    }

    #[must_use]
    pub fn wait_for_current_cmd_buffer_submission<'req, 'irrelevant>(
        &'req self,
    ) -> Request<'req, 'irrelevant, ()> {
        let current = self.current_command_buffer.borrow();
        let id = current.id;
        Request {
            type_: crate::task::RequestType::CmdBufferSubmission(id),
            gen_poll: Box::new(move |ctx| {
                Box::new(move || {
                    if ctx.device_contexts[&id.device].current_epoch() > id.epoch {
                        Some(())
                    } else {
                        None
                    }
                })
            }),
            _marker: Default::default(),
        }
    }

    #[must_use]
    pub fn wait_for_cmd_buffer_completion<'req, 'irrelevant>(
        &'req self,
        epoch: SubmissionEpoch,
    ) -> Request<'req, 'irrelevant, ()> {
        let id = CmdBufferSubmissionId {
            device: self.id,
            epoch,
        };
        Request {
            type_: crate::task::RequestType::CmdBufferCompletion(id),
            gen_poll: Box::new(move |ctx| {
                Box::new(move || {
                    if ctx.device_contexts[&id.device].cmd_buffer_completed(id.epoch) {
                        Some(())
                    } else {
                        None
                    }
                })
            }),
            _marker: Default::default(),
        }
    }

    #[must_use]
    pub fn wait_for_current_cmd_buffer_completion<'req, 'irrelevant>(
        &'req self,
    ) -> Request<'req, 'irrelevant, ()> {
        let current = self.current_command_buffer.borrow();
        let id = current.id;
        Request {
            type_: crate::task::RequestType::CmdBufferCompletion(id),
            gen_poll: Box::new(move |ctx| {
                Box::new(move || {
                    if ctx.device_contexts[&id.device].cmd_buffer_completed(id.epoch) {
                        Some(())
                    } else {
                        None
                    }
                })
            }),
            _marker: Default::default(),
        }
    }

    #[must_use]
    pub fn barrier<'req, 'irrelevant>(
        &'req self,
        src: SrcBarrierInfo,
        dst: DstBarrierInfo,
    ) -> Request<'req, 'irrelevant, ()> {
        let barrier_info = BarrierInfo {
            src,
            dst,
            device: self.id,
        };
        let initial_epoch = self.storage.barrier_manager.current_epoch();
        Request {
            type_: crate::task::RequestType::Barrier(barrier_info, initial_epoch),
            gen_poll: Box::new(move |_ctx| {
                Box::new(move || {
                    if self
                        .storage
                        .barrier_manager
                        .is_visible(src, dst, initial_epoch)
                    {
                        Some(())
                    } else {
                        None
                    }
                })
            }),
            _marker: Default::default(),
        }
    }

    pub(crate) fn wait_for_cmd_buffers(&self, timeout: Duration) -> Vec<CmdBufferSubmissionId> {
        let mut result = Vec::new();

        let mut waiting_ref = self.waiting_command_buffers.borrow_mut();
        if waiting_ref.is_empty() {
            return result;
        }
        let oldest_waiting_epoch = *waiting_ref.first_key_value().unwrap().0;
        let waiting_fences = waiting_ref.iter().map(|v| v.1.fence).collect::<Vec<_>>();

        let wait_nanos = timeout.as_nanos().min(u64::max_value() as _) as u64;
        match unsafe {
            self.functions
                .wait_for_fences(&waiting_fences[..], true, wait_nanos)
        } {
            Ok(()) => {}
            Err(vk::Result::TIMEOUT) => return result,
            Err(o) => panic!("Wait for fences failed {}", o),
        }

        let waiting = std::mem::take(&mut *waiting_ref);
        // TODO: replace with Map::drain_filter once stable
        let new_waiting = waiting
            .into_iter()
            .filter_map(|(epoch, command_buffer)| {
                if unsafe {
                    self.functions
                        .get_fence_status(command_buffer.fence)
                        .unwrap()
                } {
                    unsafe {
                        self.functions
                            .reset_fences(&[command_buffer.fence])
                            .expect("Failed to reset fence.");
                        self.functions
                            .reset_command_buffer(
                                command_buffer.buffer,
                                vk::CommandBufferResetFlags::empty(),
                            )
                            .expect("Failed to reset command buffer.");
                    }

                    // TODO: This is not perfect (since self.oldest_finished is only set to the
                    // oldest waiting even though newer ones may be done as well), but still
                    // ensures that the oldest_waiting_epoch is updated eventually.
                    if epoch == oldest_waiting_epoch {
                        self.oldest_finished.set(epoch);
                    }

                    self.available_command_buffers
                        .borrow_mut()
                        .push(command_buffer);
                    result.push(CmdBufferSubmissionId {
                        device: self.id,
                        epoch,
                    });
                    None
                } else {
                    Some((epoch, command_buffer))
                }
            })
            .collect();

        *waiting_ref = new_waiting;

        // Now that we have marked some cmd buffers as finished, try to collect garbage tmp
        // buffers.
        self.tmp_states.collect_returns(self);

        result
    }

    pub fn cmd_buffer_age(&self) -> std::time::Duration {
        self.current_command_buffer.borrow().age()
    }
    pub fn with_cmd_buffer<R, F: FnOnce(&mut CommandBuffer) -> R>(&self, f: F) -> R {
        let mut cmd_buf = self.current_command_buffer.borrow_mut();
        cmd_buf.used_since.set(
            cmd_buf
                .used_since
                .get()
                .or_else(|| Some(std::time::Instant::now())),
        );

        f(&mut cmd_buf)
    }
}

impl SubmissionTracker for DeviceContext {
    fn current_submission_epoch(&self) -> SubmissionEpoch {
        self.current_epoch()
    }

    fn oldest_completed_submission_epoch(&self) -> SubmissionEpoch {
        self.oldest_finished_epoch()
    }

    fn submission_completed(&self, epoch: SubmissionEpoch) -> bool {
        self.cmd_buffer_completed(epoch)
    }
}

impl DeviceContext {
    /// Whether submitted command buffers are still executing (or awaiting completion polling).
    pub(crate) fn has_waiting_command_buffers(&self) -> bool {
        !self.waiting_command_buffers.borrow().is_empty()
    }
}

impl Drop for DeviceContext {
    fn drop(&mut self) {
        // Try hard to release tmp_states
        self.try_submit_and_cycle_command_buffer(Duration::from_millis(0));
        // A runtime may be discarded (e.g. after a resolve error) while the device still
        // executes long work. Destroying resources or the device under running commands
        // crashes the driver, and the bounded fence polling below can run out first. Let
        // everything that was submitted finish.
        unsafe {
            let _ = self.functions.device_wait_idle();
        }
        let mut tries_left = 1000;
        while !self.waiting_command_buffers.borrow().is_empty() {
            self.wait_for_cmd_buffers(Duration::from_millis(10));
            tries_left -= 1;
            if tries_left == 0 {
                panic!("Unable to wait for all cmdbuffers");
                //break;
            }
        }
        // Safety: We have just waited for all cmdbuffers to finish
        unsafe { self.tmp_states.deinitialize(self) };

        for mut vulkan_state in self.vulkan_states.drain() {
            unsafe { vulkan_state.deinitialize(self) };
        }

        // Safety: Using the exact same allocator (the only one of this device)
        unsafe {
            self.staging_to_gpu.deinitialize(&self);
            self.staging_to_cpu.deinitialize(&self);
        }

        self.storage.deinitialize();

        assert!(self.waiting_command_buffers.get_mut().is_empty());

        unsafe {
            for cb in self.available_command_buffers.get_mut().drain(..) {
                self.functions.destroy_fence(cb.fence, None);
            }
            self.functions
                .destroy_fence(self.current_command_buffer.borrow().fence, None);

            self.functions.destroy_command_pool(self.command_pool, None);
            self.functions.destroy_device(None);
        }
    }
}

#[cfg(test)]
mod sync_mapping_tests {
    use super::*;

    #[test]
    fn owned_sync_vocabulary_maps_exactly_to_vulkan_flags() {
        assert_eq!(
            (Stage::COMPUTE_SHADER | Stage::TRANSFER).to_vulkan(),
            vk::PipelineStageFlags2::COMPUTE_SHADER | vk::PipelineStageFlags2::TRANSFER
        );
        assert_eq!(
            (Access::SHADER_READ | Access::TRANSFER_WRITE).to_vulkan(),
            vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::TRANSFER_WRITE
        );
    }

    #[test]
    fn every_portable_sync_bit_has_a_vulkan_mapping() {
        let stages = Stage::COMPUTE_SHADER
            | Stage::TRANSFER
            | Stage::FRAGMENT_SHADER
            | Stage::COLOR_ATTACHMENT_OUTPUT
            | Stage::ALL_COMMANDS;
        assert_eq!(
            stages.to_vulkan(),
            vk::PipelineStageFlags2::COMPUTE_SHADER
                | vk::PipelineStageFlags2::TRANSFER
                | vk::PipelineStageFlags2::FRAGMENT_SHADER
                | vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT
                | vk::PipelineStageFlags2::ALL_COMMANDS,
        );

        let access = Access::SHADER_READ
            | Access::SHADER_WRITE
            | Access::TRANSFER_READ
            | Access::TRANSFER_WRITE
            | Access::MEMORY_READ
            | Access::MEMORY_WRITE;
        assert_eq!(
            access.to_vulkan(),
            vk::AccessFlags2::SHADER_READ
                | vk::AccessFlags2::SHADER_WRITE
                | vk::AccessFlags2::TRANSFER_READ
                | vk::AccessFlags2::TRANSFER_WRITE
                | vk::AccessFlags2::MEMORY_READ
                | vk::AccessFlags2::MEMORY_WRITE,
        );
    }

    #[test]
    fn vulkan_executor_implements_the_portable_submission_contract() {
        fn assert_submission_tracker<T: SubmissionTracker>() {}
        assert_submission_tracker::<DeviceContext>();
    }
}
