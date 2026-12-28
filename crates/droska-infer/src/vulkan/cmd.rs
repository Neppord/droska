//! Reusable Vulkan 1.3 primary command buffer recorder with `synchronization2` barriers.

use std::sync::Arc;

use ash::vk;

use crate::error::InferError;

use super::device::{VulkanContext, vk_err};

pub struct CmdRecorder {
    ctx: Arc<VulkanContext>,
    cmd: vk::CommandBuffer,
    fence: vk::Fence,
}

impl CmdRecorder {
    pub fn new(ctx: Arc<VulkanContext>) -> Result<Self, InferError> {
        let dev = ctx.device();
        let alloc = vk::CommandBufferAllocateInfo::default()
            .command_pool(ctx.command_pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        let cmd = unsafe { dev.allocate_command_buffers(&alloc) }
            .map_err(|e| vk_err("allocate_command_buffers", e))?[0];
        let fence = unsafe { dev.create_fence(&vk::FenceCreateInfo::default(), None) }
            .map_err(|e| vk_err("create_fence", e))?;
        Ok(Self { ctx, cmd, fence })
    }

    pub fn begin(&mut self) -> Result<(), InferError> {
        let dev = self.ctx.device();
        unsafe {
            dev.reset_command_buffer(self.cmd, vk::CommandBufferResetFlags::empty())
                .map_err(|e| vk_err("reset_command_buffer", e))?;
            let info = vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            dev.begin_command_buffer(self.cmd, &info)
                .map_err(|e| vk_err("begin_command_buffer", e))?;
        }
        Ok(())
    }

    pub fn copy_buffer(
        &mut self,
        src: vk::Buffer,
        src_offset: u64,
        dst: vk::Buffer,
        dst_offset: u64,
        size: u64,
    ) {
        let region = vk::BufferCopy::default()
            .src_offset(src_offset)
            .dst_offset(dst_offset)
            .size(size);
        unsafe {
            self.ctx
                .device()
                .cmd_copy_buffer(self.cmd, src, dst, std::slice::from_ref(&region));
        }
    }

    pub fn barrier_compute(&mut self) {
        self.memory_barrier(
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_WRITE,
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE,
        );
    }

    pub fn barrier_compute_and_indirect(&mut self) {
        self.memory_barrier(
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_WRITE,
            vk::PipelineStageFlags2::COMPUTE_SHADER | vk::PipelineStageFlags2::DRAW_INDIRECT,
            vk::AccessFlags2::SHADER_READ
                | vk::AccessFlags2::SHADER_WRITE
                | vk::AccessFlags2::INDIRECT_COMMAND_READ,
        );
    }

    pub fn fill_buffer(&mut self, dst: vk::Buffer, offset: u64, size: u64, value: u32) {
        unsafe {
            self.ctx
                .device()
                .cmd_fill_buffer(self.cmd, dst, offset, size, value);
        }
    }

    pub fn dispatch_indirect(
        &mut self,
        layout: vk::PipelineLayout,
        pipeline: vk::Pipeline,
        push_bytes: &[u8],
        indirect_buf: vk::Buffer,
        indirect_offset: u64,
    ) {
        let dev = self.ctx.device();
        unsafe {
            dev.cmd_bind_pipeline(self.cmd, vk::PipelineBindPoint::COMPUTE, pipeline);
            dev.cmd_push_constants(
                self.cmd,
                layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                push_bytes,
            );
            dev.cmd_dispatch_indirect(self.cmd, indirect_buf, indirect_offset);
        }
    }

    pub fn barrier_transfer_to_compute(&mut self) {
        self.memory_barrier(
            vk::PipelineStageFlags2::TRANSFER,
            vk::AccessFlags2::TRANSFER_READ | vk::AccessFlags2::TRANSFER_WRITE,
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE,
        );
    }

    pub fn barrier_compute_to_transfer(&mut self) {
        self.memory_barrier(
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_WRITE,
            vk::PipelineStageFlags2::TRANSFER,
            vk::AccessFlags2::TRANSFER_READ,
        );
    }

    fn memory_barrier(
        &mut self,
        src_stage: vk::PipelineStageFlags2,
        src_access: vk::AccessFlags2,
        dst_stage: vk::PipelineStageFlags2,
        dst_access: vk::AccessFlags2,
    ) {
        let barrier = vk::MemoryBarrier2::default()
            .src_stage_mask(src_stage)
            .src_access_mask(src_access)
            .dst_stage_mask(dst_stage)
            .dst_access_mask(dst_access);
        let dep = vk::DependencyInfo::default().memory_barriers(std::slice::from_ref(&barrier));
        unsafe { self.ctx.device().cmd_pipeline_barrier2(self.cmd, &dep) };
    }

    pub fn dispatch(
        &mut self,
        layout: vk::PipelineLayout,
        pipeline: vk::Pipeline,
        push_bytes: &[u8],
        gx: u32,
        gy: u32,
        gz: u32,
    ) {
        let dev = self.ctx.device();
        unsafe {
            dev.cmd_bind_pipeline(self.cmd, vk::PipelineBindPoint::COMPUTE, pipeline);
            dev.cmd_push_constants(
                self.cmd,
                layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                push_bytes,
            );
            dev.cmd_dispatch(self.cmd, gx, gy, gz);
        }
    }

    /// End recording, submit once, and block on the single reusable fence.
    pub fn submit_and_wait(&mut self) -> Result<(), InferError> {
        let dev = self.ctx.device();
        unsafe {
            dev.end_command_buffer(self.cmd)
                .map_err(|e| vk_err("end_command_buffer", e))?;
            dev.reset_fences(std::slice::from_ref(&self.fence))
                .map_err(|e| vk_err("reset_fences", e))?;
            let submit =
                vk::SubmitInfo::default().command_buffers(std::slice::from_ref(&self.cmd));
            dev.queue_submit(self.ctx.queue, std::slice::from_ref(&submit), self.fence)
                .map_err(|e| vk_err("queue_submit", e))?;
            dev.wait_for_fences(std::slice::from_ref(&self.fence), true, u64::MAX)
                .map_err(|e| vk_err("wait_for_fences", e))?;
        }
        Ok(())
    }
}

impl Drop for CmdRecorder {
    fn drop(&mut self) {
        let dev = self.ctx.device();
        unsafe {
            dev.destroy_fence(self.fence, None);
            dev.free_command_buffers(self.ctx.command_pool, std::slice::from_ref(&self.cmd));
        }
    }
}
