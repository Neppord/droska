//! Phase 1 Vulkan 1.3 BDA compute tests (strictly pinned to `GPU0` AMD RADV while B70s train).

use std::sync::Arc;

use crate::model::{MoeRoutingConfig, route_topk_token_alpha, select_top_qsa_groups};
use crate::ops::f32_to_bf16;
use crate::quant::{
    FWHT_W4_BLOCK_BYTES, FWHT_W4_GROUP, FwhtW8RcVnniBuf, LinearWeight, W8_BLOCK_BYTES, W8_GROUP,
    decode_fwht_w8_rc_col_scales, fwht_f32_batch, fwht_w4_row_bytes, pad_fwht_w8_rc_row_scales,
    w8_row_bytes,
};
use crate::safetensors::{Bf16Tensor, RawBytesTensor};

use super::*;

fn lcg_next(state: &mut u64) -> f32 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    ((*state >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
}

fn f32_slice_bytes(s: &[f32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, std::mem::size_of_val(s)) }
}

fn f32_slice_bytes_mut(s: &mut [f32]) -> &mut [u8] {
    unsafe { std::slice::from_raw_parts_mut(s.as_mut_ptr() as *mut u8, std::mem::size_of_val(s)) }
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0_f32, f32::max)
}

/// Strictly lock tests to `GPU0` (RADV) by default; never auto-pick a busy discrete Intel B70.
fn test_vulkan_context() -> Arc<VulkanContext> {
    let raw = std::env::var("DROSKA_VULKAN_TEST_DEVICE").unwrap_or_else(|_| "0".to_owned());
    let is_default = std::env::var_os("DROSKA_VULKAN_TEST_DEVICE").is_none();
    let selector = VulkanDeviceSelector::parse(&raw).expect("valid DROSKA_VULKAN_TEST_DEVICE");
    let ctx = VulkanContext::new(&selector, true).expect("init VulkanContext on test GPU");
    if is_default {
        assert_eq!(ctx.capabilities.index, 0, "default Vulkan test must pin to GPU0");
        assert!(
            ctx.capabilities.vendor_id != 0x8086 || !ctx.capabilities.is_discrete,
            "refusing to run default Vulkan test on discrete Intel B70 ({})",
            ctx.capabilities.name
        );
    }
    ctx
}

#[test]
fn vulkan_device_listing_and_strict_selector() {
    let devices = list_devices().expect("list_devices");
    assert!(!devices.is_empty(), "expected at least one compute Vulkan device");
    for d in &devices {
        eprintln!(
            "[vulkan dev {}] name='{}' discrete={} vendor=0x{:04x} vram={:.1}GiB coop_matrix={} bf16={}",
            d.index,
            d.name,
            d.is_discrete,
            d.vendor_id,
            (d.device_local_bytes as f64) / (1024.0 * 1024.0 * 1024.0),
            d.has_cooperative_matrix,
            d.has_shader_bfloat16
        );
    }
    assert_eq!(VulkanDeviceSelector::parse("auto").unwrap(), VulkanDeviceSelector::Auto);
    assert_eq!(VulkanDeviceSelector::parse("0").unwrap(), VulkanDeviceSelector::Index(0));
    assert_eq!(
        VulkanDeviceSelector::parse("RADV").unwrap(),
        VulkanDeviceSelector::Name("RADV".into())
    );
    assert!(VulkanDeviceSelector::parse("").is_err());

    // Strict selector failures never fall back.
    assert!(VulkanContext::new(&VulkanDeviceSelector::Index(99), false).is_err());
    assert!(VulkanContext::new(&VulkanDeviceSelector::Name("NO_SUCH_GPU_XYZ".into()), false).is_err());

    let ctx = test_vulkan_context();
    let c = &ctx.capabilities;
    eprintln!(
        "[vulkan caps] idx={} name='{}' subgroup={} [{}..{}] shared_mem={} max_buf={:.1}GiB coop={} bf16={}",
        c.index,
        c.name,
        c.subgroup_size,
        c.min_subgroup_size,
        c.max_subgroup_size,
        c.max_compute_shared_memory_size,
        (c.max_buffer_size as f64) / (1024.0 * 1024.0 * 1024.0),
        c.has_cooperative_matrix,
        c.has_shader_bfloat16
    );
    assert_eq!(ctx.validation_error_count(), 0);
}

#[test]
fn vulkan_batched_command_buffer_fwht_parity() {
    let ctx = test_vulkan_context();
    let pipes = VulkanPipelines::new(ctx.clone()).unwrap();
    let mut alloc = VramAllocator::new(ctx.clone(), TEST_SLAB_BYTES);
    let mut staging = StagingBuffer::new(ctx.clone(), 4 * 1024 * 1024).unwrap();
    let mut cmd = CmdRecorder::new(ctx.clone()).unwrap();
    let mut seed = 0x1122_3344_5566_7788_u64;

    for &cols in &[64usize, 512, 2048, 4096] {
        for &batch in &[1usize, 8, 32] {
            let x: Vec<f32> = (0..batch * cols).map(|_| lcg_next(&mut seed) * 3.0).collect();
            let mut cpu_out = vec![0.0_f32; batch * cols];
            fwht_f32_batch(&x, cols, batch, &mut cpu_out);

            let x_buf = alloc.alloc((batch * cols * 4) as u64).unwrap();
            let out_buf = alloc.alloc((batch * cols * 4) as u64).unwrap();
            alloc
                .upload_bytes(&mut staging, &mut cmd, &x_buf, f32_slice_bytes(&x))
                .unwrap();

            // Chain out-of-place FWHT + in-place double-FWHT (back to x) in ONE command buffer.
            cmd.begin().unwrap();
            pipes.record_fwht(
                &mut cmd,
                x_buf.device_address,
                out_buf.device_address,
                cols as u32,
                batch as u32,
            );
            cmd.barrier_compute();
            pipes.record_fwht(
                &mut cmd,
                x_buf.device_address,
                x_buf.device_address,
                cols as u32,
                batch as u32,
            );
            cmd.barrier_compute();
            pipes.record_fwht(
                &mut cmd,
                x_buf.device_address,
                x_buf.device_address,
                cols as u32,
                batch as u32,
            );
            cmd.submit_and_wait().unwrap();

            let mut gpu_out = vec![0.0_f32; batch * cols];
            let mut gpu_roundtrip = vec![0.0_f32; batch * cols];
            alloc
                .download_bytes(&mut staging, &mut cmd, &out_buf, f32_slice_bytes_mut(&mut gpu_out))
                .unwrap();
            alloc
                .download_bytes(&mut staging, &mut cmd, &x_buf, f32_slice_bytes_mut(&mut gpu_roundtrip))
                .unwrap();

            let diff = max_abs_diff(&cpu_out, &gpu_out);
            let rt_diff = max_abs_diff(&x, &gpu_roundtrip);
            assert!(diff < 1e-5, "fwht K={cols} B={batch} diff={diff}");
            assert!(rt_diff < 1e-5, "fwht roundtrip K={cols} B={batch} diff={rt_diff}");
        }
    }
    assert_eq!(ctx.validation_error_count(), 0);
}

#[test]
fn vulkan_fwht_w8_rc_dp4a_parity() {
    let ctx = test_vulkan_context();
    let pipes = VulkanPipelines::new(ctx.clone()).unwrap();
    let mut alloc = VramAllocator::new(ctx.clone(), TEST_SLAB_BYTES);
    let mut staging = StagingBuffer::new(ctx.clone(), 8 * 1024 * 1024).unwrap();
    let mut cmd = CmdRecorder::new(ctx.clone()).unwrap();
    let mut seed = 0xDEAD_BEEF_1234_5678_u64;

    for &cols in &[64usize, 512, 2048, 4096] {
        for &rows in &[17usize, 32, 64, 129] {
            let mut raw_i8 = Vec::with_capacity(rows * cols);
            for _ in 0..rows * cols {
                raw_i8.push((((lcg_next(&mut seed) * 127.0).round() as i32).clamp(-127, 127) as i8) as u8);
            }
            let mut rs_b = Vec::with_capacity(rows * 2);
            for _ in 0..rows {
                rs_b.extend_from_slice(&f32_to_bf16(0.002 + lcg_next(&mut seed).abs() * 0.02).to_le_bytes());
            }
            let mut cs_b = Vec::with_capacity(cols * 2);
            for _ in 0..cols {
                cs_b.extend_from_slice(&f32_to_bf16(0.75 + lcg_next(&mut seed).abs() * 0.5).to_le_bytes());
            }
            let rs_f32 = pad_fwht_w8_rc_row_scales(&rs_b, 1, rows);
            let cs_f32 = decode_fwht_w8_rc_col_scales(&cs_b, 1, cols);
            let cpu_w = LinearWeight::from_fwht_w8_rc_vnni(
                FwhtW8RcVnniBuf::from_i8(&raw_i8, 1, rows, cols),
                rs_f32.clone(),
                cs_f32.clone(),
                rows,
                cols,
            );

            let w_buf = alloc.alloc(raw_i8.len() as u64).unwrap();
            let rs_buf = alloc.alloc((rows * 4) as u64).unwrap();
            let cs_buf = alloc.alloc((cols * 4) as u64).unwrap();
            alloc.upload_bytes(&mut staging, &mut cmd, &w_buf, &raw_i8).unwrap();
            alloc
                .upload_bytes(&mut staging, &mut cmd, &rs_buf, f32_slice_bytes(&rs_f32[..rows]))
                .unwrap();
            alloc
                .upload_bytes(&mut staging, &mut cmd, &cs_buf, f32_slice_bytes(&cs_f32))
                .unwrap();

            for &batch in &[1usize, 2, 8, 32, 48] {
                let x: Vec<f32> = (0..batch * cols).map(|_| lcg_next(&mut seed) * 2.0).collect();
                let mut x_rot = vec![0.0_f32; batch * cols];
                fwht_f32_batch(&x, cols, batch, &mut x_rot);
                let mut cpu_out = vec![0.0_f32; batch * rows];
                cpu_w.matmat(&x_rot, batch, &mut cpu_out);

                let x_buf = alloc.alloc((batch * cols * 4) as u64).unwrap();
                let xr_buf = alloc.alloc((batch * cols * 4) as u64).unwrap();
                let qx_buf = alloc.alloc((batch * cols) as u64).unwrap();
                let sx_buf = alloc.alloc((batch * 4) as u64).unwrap();
                let out_buf = alloc.alloc((batch * rows * 4) as u64).unwrap();
                alloc
                    .upload_bytes(&mut staging, &mut cmd, &x_buf, f32_slice_bytes(&x))
                    .unwrap();

                // Full chain (FWHT -> quant_act -> matvec/matmat) in ONE command buffer, ONE fence.
                cmd.begin().unwrap();
                pipes.record_fwht(
                    &mut cmd,
                    x_buf.device_address,
                    xr_buf.device_address,
                    cols as u32,
                    batch as u32,
                );
                cmd.barrier_compute();
                pipes.record_rc_quant_act(
                    &mut cmd,
                    xr_buf.device_address,
                    cs_buf.device_address,
                    qx_buf.device_address,
                    sx_buf.device_address,
                    cols as u32,
                    batch as u32,
                    0,
                );
                cmd.barrier_compute();
                if batch == 1 {
                    pipes.record_rc_matvec(
                        &mut cmd,
                        w_buf.device_address,
                        rs_buf.device_address,
                        qx_buf.device_address,
                        sx_buf.device_address,
                        out_buf.device_address,
                        rows as u32,
                        cols as u32,
                    );
                } else {
                    pipes.record_rc_matmat(
                        &mut cmd,
                        w_buf.device_address,
                        rs_buf.device_address,
                        qx_buf.device_address,
                        sx_buf.device_address,
                        out_buf.device_address,
                        rows as u32,
                        cols as u32,
                        batch as u32,
                    );
                }
                cmd.submit_and_wait().unwrap();

                let mut gpu_out = vec![0.0_f32; batch * rows];
                alloc
                    .download_bytes(&mut staging, &mut cmd, &out_buf, f32_slice_bytes_mut(&mut gpu_out))
                    .unwrap();
                let diff = max_abs_diff(&cpu_out, &gpu_out);
                assert!(
                    diff < 1e-4,
                    "fwht_w8_rc DP4A mismatch K={cols} M={rows} B={batch} diff={diff}"
                );
            }
        }
    }
    assert_eq!(ctx.validation_error_count(), 0);
}

#[test]
fn vulkan_bf16_and_fwht_w4_g64_parity() {
    let ctx = test_vulkan_context();
    let pipes = VulkanPipelines::new(ctx.clone()).unwrap();
    let mut alloc = VramAllocator::new(ctx.clone(), TEST_SLAB_BYTES);
    let mut staging = StagingBuffer::new(ctx.clone(), 8 * 1024 * 1024).unwrap();
    let mut cmd = CmdRecorder::new(ctx.clone()).unwrap();
    let mut seed = 0xCAFE_BABE_9876_5432_u64;

    for &cols in &[64usize, 512, 2048] {
        for &rows in &[17usize, 64, 129] {
            let mut bf16_bytes = Vec::with_capacity(rows * cols * 2);
            for _ in 0..rows * cols {
                bf16_bytes.extend_from_slice(&f32_to_bf16(lcg_next(&mut seed) * 0.25).to_le_bytes());
            }
            let cpu_bf16 =
                LinearWeight::Bf16(Bf16Tensor::from_bytes_for_test(bf16_bytes.clone(), vec![rows, cols]));
            let wb_buf = alloc.alloc(bf16_bytes.len() as u64).unwrap();
            alloc
                .upload_bytes(&mut staging, &mut cmd, &wb_buf, &bf16_bytes)
                .unwrap();

            let rb_w4 = fwht_w4_row_bytes(cols);
            let mut w4_bytes = vec![0u8; rows * rb_w4];
            for r in 0..rows {
                for g in 0..(cols / FWHT_W4_GROUP) {
                    let off = r * rb_w4 + g * FWHT_W4_BLOCK_BYTES;
                    w4_bytes[off..off + 2]
                        .copy_from_slice(&f32_to_bf16(0.01 + lcg_next(&mut seed).abs() * 0.03).to_le_bytes());
                    for j in 0..32 {
                        let lo = (((lcg_next(&mut seed) * 7.0).round() as i32).clamp(-7, 7) + 8) as u8;
                        let hi = (((lcg_next(&mut seed) * 7.0).round() as i32).clamp(-7, 7) + 8) as u8;
                        w4_bytes[off + 2 + j] = lo | (hi << 4);
                    }
                }
            }
            let cpu_w4 = LinearWeight::FwhtW4G64 {
                data: RawBytesTensor::from_bytes_for_test(w4_bytes.clone(), vec![rows, rb_w4]),
                rows,
                cols,
            };
            let (w4_scales, w4_nibbles) = split_fwht_w4_g64_for_gpu(&w4_bytes, 1, rows, cols);
            let w4_sc_bytes = unsafe {
                std::slice::from_raw_parts(w4_scales.as_ptr() as *const u8, w4_scales.len() * 2)
            };
            let w4s_buf = alloc.alloc(w4_sc_bytes.len() as u64).unwrap();
            let w4n_buf = alloc.alloc(w4_nibbles.len() as u64).unwrap();
            alloc
                .upload_bytes(&mut staging, &mut cmd, &w4s_buf, w4_sc_bytes)
                .unwrap();
            alloc
                .upload_bytes(&mut staging, &mut cmd, &w4n_buf, &w4_nibbles)
                .unwrap();

            for &batch in &[1usize, 2, 8, 32] {
                let x: Vec<f32> = (0..batch * cols).map(|_| lcg_next(&mut seed) * 1.5).collect();
                let mut cpu_b = vec![0.0_f32; batch * rows];
                let mut cpu_4 = vec![0.0_f32; batch * rows];
                cpu_bf16.matmat(&x, batch, &mut cpu_b);
                cpu_w4.matmat(&x, batch, &mut cpu_4);

                let x_buf = alloc.alloc((batch * cols * 4) as u64).unwrap();
                let ob_buf = alloc.alloc((batch * rows * 4) as u64).unwrap();
                let o4_buf = alloc.alloc((batch * rows * 4) as u64).unwrap();
                alloc
                    .upload_bytes(&mut staging, &mut cmd, &x_buf, f32_slice_bytes(&x))
                    .unwrap();

                cmd.begin().unwrap();
                if batch == 1 {
                    pipes.record_bf16_matvec(
                        &mut cmd,
                        wb_buf.device_address,
                        x_buf.device_address,
                        ob_buf.device_address,
                        rows as u32,
                        cols as u32,
                    );
                    pipes.record_w4_matvec(
                        &mut cmd,
                        w4s_buf.device_address,
                        w4n_buf.device_address,
                        x_buf.device_address,
                        o4_buf.device_address,
                        rows as u32,
                        cols as u32,
                    );
                } else {
                    pipes.record_bf16_matmat(
                        &mut cmd,
                        wb_buf.device_address,
                        x_buf.device_address,
                        ob_buf.device_address,
                        rows as u32,
                        cols as u32,
                        batch as u32,
                    );
                    pipes.record_w4_matmat(
                        &mut cmd,
                        w4s_buf.device_address,
                        w4n_buf.device_address,
                        x_buf.device_address,
                        o4_buf.device_address,
                        rows as u32,
                        cols as u32,
                        batch as u32,
                    );
                }
                cmd.submit_and_wait().unwrap();

                let mut gpu_b = vec![0.0_f32; batch * rows];
                let mut gpu_4 = vec![0.0_f32; batch * rows];
                alloc
                    .download_bytes(&mut staging, &mut cmd, &ob_buf, f32_slice_bytes_mut(&mut gpu_b))
                    .unwrap();
                alloc
                    .download_bytes(&mut staging, &mut cmd, &o4_buf, f32_slice_bytes_mut(&mut gpu_4))
                    .unwrap();
                let diff_b = max_abs_diff(&cpu_b, &gpu_b);
                let diff_4 = max_abs_diff(&cpu_4, &gpu_4);
                assert!(diff_b < 1e-3, "bf16 mismatch K={cols} M={rows} B={batch} diff={diff_b}");
                assert!(diff_4 < 1e-3, "w4 mismatch K={cols} M={rows} B={batch} diff={diff_4}");
            }
        }
    }
    assert_eq!(ctx.validation_error_count(), 0);
}

#[test]
fn vulkan_w8_g64_dense_parity() {
    let ctx = test_vulkan_context();
    let pipes = VulkanPipelines::new(ctx.clone()).unwrap();
    let mut alloc = VramAllocator::new(ctx.clone(), TEST_SLAB_BYTES);
    let mut staging = StagingBuffer::new(ctx.clone(), 8 * 1024 * 1024).unwrap();
    let mut cmd = CmdRecorder::new(ctx.clone()).unwrap();
    let mut seed = 0x51A7_8B64_2233_4455_u64;

    for &cols in &[64usize, 512, 2048] {
        for &rows in &[17usize, 64, 129] {
            let rb = w8_row_bytes(cols);
            let mut w8_bytes = vec![0u8; rows * rb];
            for r in 0..rows {
                for g in 0..(cols / W8_GROUP) {
                    let off = r * rb + g * W8_BLOCK_BYTES;
                    w8_bytes[off..off + 2]
                        .copy_from_slice(&f32_to_bf16(0.005 + lcg_next(&mut seed).abs() * 0.02).to_le_bytes());
                    for j in 0..W8_GROUP {
                        let q = ((lcg_next(&mut seed) * 127.0).round() as i32).clamp(-127, 127) as i8;
                        w8_bytes[off + 2 + j] = q as u8;
                    }
                }
            }
            let cpu_w8 = LinearWeight::W8G64 {
                data: RawBytesTensor::from_bytes_for_test(w8_bytes.clone(), vec![rows, rb]),
                rows,
                cols,
            };
            let (scales, weights) = split_w8_g64_for_gpu(&w8_bytes, 1, rows, cols);
            let sc_bytes = unsafe {
                std::slice::from_raw_parts(scales.as_ptr() as *const u8, scales.len() * 2)
            };
            let s_buf = alloc.alloc(sc_bytes.len() as u64).unwrap();
            let w_buf = alloc.alloc(weights.len() as u64).unwrap();
            alloc.upload_bytes(&mut staging, &mut cmd, &s_buf, sc_bytes).unwrap();
            alloc.upload_bytes(&mut staging, &mut cmd, &w_buf, &weights).unwrap();

            for &batch in &[1usize, 2, 8, 32] {
                let x: Vec<f32> = (0..batch * cols).map(|_| lcg_next(&mut seed) * 1.5).collect();
                let mut cpu_out = vec![0.0_f32; batch * rows];
                cpu_w8.matmat(&x, batch, &mut cpu_out);

                let x_buf = alloc.alloc((batch * cols * 4) as u64).unwrap();
                let out_buf = alloc.alloc((batch * rows * 4) as u64).unwrap();
                alloc
                    .upload_bytes(&mut staging, &mut cmd, &x_buf, f32_slice_bytes(&x))
                    .unwrap();

                cmd.begin().unwrap();
                if batch == 1 {
                    pipes.record_w8_matvec(
                        &mut cmd,
                        s_buf.device_address,
                        w_buf.device_address,
                        x_buf.device_address,
                        out_buf.device_address,
                        rows as u32,
                        cols as u32,
                    );
                } else {
                    pipes.record_w8_matmat(
                        &mut cmd,
                        s_buf.device_address,
                        w_buf.device_address,
                        x_buf.device_address,
                        out_buf.device_address,
                        rows as u32,
                        cols as u32,
                        batch as u32,
                    );
                }
                cmd.submit_and_wait().unwrap();

                let mut gpu_out = vec![0.0_f32; batch * rows];
                alloc
                    .download_bytes(&mut staging, &mut cmd, &out_buf, f32_slice_bytes_mut(&mut gpu_out))
                    .unwrap();
                let diff = max_abs_diff(&cpu_out, &gpu_out);
                assert!(diff < 1e-3, "w8_g64 mismatch K={cols} M={rows} B={batch} diff={diff}");
            }
        }
    }
    assert_eq!(ctx.validation_error_count(), 0);
}

#[test]
fn vulkan_moe_router_topk_and_group_tokens_parity() {
    let ctx = test_vulkan_context();
    let pipes = VulkanPipelines::new(ctx.clone()).unwrap();
    let mut alloc = VramAllocator::new(ctx.clone(), TEST_SLAB_BYTES);
    let mut staging = StagingBuffer::new(ctx.clone(), 4 * 1024 * 1024).unwrap();
    let mut cmd = CmdRecorder::new(ctx.clone()).unwrap();
    let mut seed = 0x706B_1234_ABCD_EF01_u64;

    let num_experts = 16usize;
    let k_exp = 6usize;
    let cfgs = [
        MoeRoutingConfig::default(),
        MoeRoutingConfig {
            active_experts: Some(3),
            expert_mass_threshold: None,
            min_active_experts: None,
        },
        MoeRoutingConfig {
            active_experts: Some(1),
            expert_mass_threshold: None,
            min_active_experts: None,
        },
        MoeRoutingConfig {
            active_experts: None,
            expert_mass_threshold: Some(0.65),
            min_active_experts: Some(2),
        },
        MoeRoutingConfig {
            active_experts: Some(4),
            expert_mass_threshold: Some(0.80),
            min_active_experts: Some(1),
        },
        MoeRoutingConfig {
            active_experts: Some(5),
            expert_mass_threshold: Some(0.99),
            min_active_experts: Some(3),
        },
        MoeRoutingConfig {
            active_experts: None,
            expert_mass_threshold: Some(0.50),
            min_active_experts: Some(4),
        },
        MoeRoutingConfig::default(),
    ];
    let batch = cfgs.len();
    let total_pairs = batch * k_exp;

    let mut router_logits = vec![0.0_f32; batch * num_experts];
    for t in 0..batch {
        for e in 0..num_experts {
            router_logits[t * num_experts + e] = lcg_next(&mut seed) * 2.5;
        }
    }
    // Force an exact tie on the last token to check lower-index tie breaking.
    router_logits[7 * num_experts..8 * num_experts].fill(0.5);
    router_logits[7 * num_experts + 2] = 2.0;
    router_logits[7 * num_experts + 5] = 2.0;
    router_logits[7 * num_experts + 9] = 1.5;
    router_logits[7 * num_experts + 1] = 1.5;

    let mut routing_u32 = Vec::with_capacity(batch * 3);
    for c in &cfgs {
        routing_u32.push(c.active_experts.unwrap_or(0) as u32);
        routing_u32.push(c.min_active_experts.unwrap_or(0) as u32);
        routing_u32.push(c.expert_mass_threshold.unwrap_or(0.0).to_bits());
    }

    for &norm_topk_prob in &[true, false] {
        let mut cpu_ids = vec![u32::MAX; total_pairs];
        let mut cpu_w = vec![0.0_f32; total_pairs];
        let mut probs = vec![0.0_f32; num_experts];
        let mut picked = Vec::new();
        for (t, &rcfg) in cfgs.iter().enumerate() {
            let row = &router_logits[t * num_experts..(t + 1) * num_experts];
            let rmax = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0.0_f32;
            for (e, &v) in row.iter().enumerate() {
                let ex = (v - rmax).exp();
                probs[e] = ex;
                sum += ex;
            }
            for p in &mut probs {
                *p /= sum;
            }
            route_topk_token_alpha(&probs, k_exp, norm_topk_prob, rcfg, &mut picked);
            for (r, &(eid, w)) in picked.iter().enumerate() {
                cpu_ids[t * k_exp + r] = eid as u32;
                cpu_w[t * k_exp + r] = w;
            }
        }

        let r_buf = alloc.alloc((router_logits.len() * 4) as u64).unwrap();
        let cfg_buf = alloc.alloc((routing_u32.len() * 4) as u64).unwrap();
        let id_buf = alloc.alloc((total_pairs * 4) as u64).unwrap();
        let w_buf = alloc.alloc((total_pairs * 4) as u64).unwrap();
        let sorted_tok_buf = alloc.alloc((total_pairs * 4) as u64).unwrap();
        let sorted_exp_buf = alloc.alloc((total_pairs * 4) as u64).unwrap();
        let p2s_buf = alloc.alloc((total_pairs * 4) as u64).unwrap();
        let max_tiles = num_experts + total_pairs.div_ceil(8);
        let tw_buf = alloc.alloc((max_tiles * 12) as u64).unwrap();
        let active_buf = alloc.alloc(64).unwrap();
        let ind_gu = OwnedGpuBuffer::new(ctx.clone(), 64).unwrap();
        let ind_dn = OwnedGpuBuffer::new(ctx.clone(), 64).unwrap();

        let cfg_bytes = unsafe {
            std::slice::from_raw_parts(routing_u32.as_ptr() as *const u8, routing_u32.len() * 4)
        };
        alloc
            .upload_bytes(&mut staging, &mut cmd, &r_buf, f32_slice_bytes(&router_logits))
            .unwrap();
        alloc
            .upload_bytes(&mut staging, &mut cmd, &cfg_buf, cfg_bytes)
            .unwrap();

        let gu_gx = 7u32;
        let dn_gx = 3u32;
        cmd.begin().unwrap();
        pipes.record_moe_router_topk(
            &mut cmd,
            r_buf.device_address,
            cfg_buf.device_address,
            id_buf.device_address,
            w_buf.device_address,
            num_experts as u32,
            k_exp as u32,
            norm_topk_prob,
            batch as u32,
        );
        cmd.barrier_compute();
        pipes.record_moe_group_tokens(
            &mut cmd,
            id_buf.device_address,
            sorted_tok_buf.device_address,
            sorted_exp_buf.device_address,
            p2s_buf.device_address,
            tw_buf.device_address,
            active_buf.device_address,
            ind_gu.device_address,
            ind_dn.device_address,
            num_experts as u32,
            total_pairs as u32,
            k_exp as u32,
            gu_gx,
            dn_gx,
        );
        cmd.submit_and_wait().unwrap();

        let mut gpu_ids = vec![0u32; total_pairs];
        let mut gpu_w = vec![0.0_f32; total_pairs];
        let mut gpu_st = vec![0u32; total_pairs];
        let mut gpu_se = vec![0u32; total_pairs];
        let mut gpu_p2s = vec![0u32; total_pairs];
        let mut gpu_tw = vec![0u32; max_tiles * 3];
        let mut gpu_active = [0u32; 1];
        let mut gpu_igu = [0u32; 3];
        let mut gpu_idn = [0u32; 3];

        let u32_bytes_mut = |s: &mut [u32]| unsafe {
            std::slice::from_raw_parts_mut(s.as_mut_ptr() as *mut u8, s.len() * 4)
        };
        alloc.download_bytes(&mut staging, &mut cmd, &id_buf, u32_bytes_mut(&mut gpu_ids)).unwrap();
        alloc.download_bytes(&mut staging, &mut cmd, &w_buf, f32_slice_bytes_mut(&mut gpu_w)).unwrap();
        alloc.download_bytes(&mut staging, &mut cmd, &sorted_tok_buf, u32_bytes_mut(&mut gpu_st)).unwrap();
        alloc.download_bytes(&mut staging, &mut cmd, &sorted_exp_buf, u32_bytes_mut(&mut gpu_se)).unwrap();
        alloc.download_bytes(&mut staging, &mut cmd, &p2s_buf, u32_bytes_mut(&mut gpu_p2s)).unwrap();
        alloc.download_bytes(&mut staging, &mut cmd, &tw_buf, u32_bytes_mut(&mut gpu_tw)).unwrap();
        alloc.download_bytes(&mut staging, &mut cmd, &active_buf, u32_bytes_mut(&mut gpu_active)).unwrap();
        ind_gu.download(&mut staging, &mut cmd, 0, u32_bytes_mut(&mut gpu_igu)).unwrap();
        ind_dn.download(&mut staging, &mut cmd, 0, u32_bytes_mut(&mut gpu_idn)).unwrap();

        assert_eq!(gpu_ids, cpu_ids, "moe_router_topk ids mismatch norm={norm_topk_prob}");
        let w_diff = max_abs_diff(&cpu_w, &gpu_w);
        assert!(w_diff < 1e-6, "moe_router_topk weights mismatch norm={norm_topk_prob} diff={w_diff}");

        // Validate moe_group_tokens invariants against cpu_ids.
        let mut exp_counts = vec![0usize; num_experts];
        let mut expected_active = 0usize;
        for &eid in &cpu_ids {
            if eid != u32::MAX {
                exp_counts[eid as usize] += 1;
                expected_active += 1;
            }
        }
        let expected_tiles: u32 = exp_counts.iter().map(|&c| c.div_ceil(8) as u32).sum();
        assert_eq!(gpu_active[0] as usize, expected_active);
        assert_eq!(gpu_igu, [gu_gx, expected_tiles, 1]);
        assert_eq!(gpu_idn, [dn_gx, expected_tiles, 1]);

        let mut seen = vec![false; expected_active];
        for p in 0..total_pairs {
            let dst = gpu_p2s[p];
            if cpu_ids[p] == u32::MAX {
                assert_eq!(dst, u32::MAX);
            } else {
                let d = dst as usize;
                assert!(d < expected_active && !seen[d]);
                seen[d] = true;
                assert_eq!(gpu_st[d] as usize, p / k_exp);
                assert_eq!(gpu_se[d], cpu_ids[p]);
            }
        }
        assert!(seen.into_iter().all(|b| b));

        let mut tw_counts = vec![0usize; num_experts];
        let mut covered = 0usize;
        for ti in 0..(expected_tiles as usize) {
            let eid = gpu_tw[ti * 3] as usize;
            let start = gpu_tw[ti * 3 + 1] as usize;
            let len = gpu_tw[ti * 3 + 2] as usize;
            assert!((1..=8).contains(&len));
            assert_eq!(start, covered);
            for &se in &gpu_se[start..start + len] {
                assert_eq!(se as usize, eid);
            }
            tw_counts[eid] += len;
            covered += len;
        }
        assert_eq!(covered, expected_active);
        assert_eq!(tw_counts, exp_counts);
    }
    assert_eq!(ctx.validation_error_count(), 0);
}

#[test]
fn vulkan_qsa_indexer_topk_radix_select_parity() {
    let ctx = test_vulkan_context();
    let pipes = VulkanPipelines::new(ctx.clone()).unwrap();
    let mut alloc = VramAllocator::new(ctx.clone(), TEST_SLAB_BYTES);
    let mut staging = StagingBuffer::new(ctx.clone(), 4 * 1024 * 1024).unwrap();
    let mut cmd = CmdRecorder::new(ctx.clone()).unwrap();
    let mut seed = 0x95A0_70C0_1122_3344_u64;

    let compress_ratio = 4usize;
    let group_budget = 19usize;
    let counts = [80usize, 300, 513, 610];
    let max_groups = *counts.iter().max().unwrap();
    let batch = counts.len();

    let mut scores = vec![0.0_f32; batch * max_groups];
    let mut token_pos = Vec::with_capacity(batch);
    for (t, &n_grp) in counts.iter().enumerate() {
        token_pos.push((n_grp * compress_ratio + 2 - 1) as u32);
        let row = &mut scores[t * max_groups..t * max_groups + max_groups];
        match t {
            0 => {
                for v in &mut row[..n_grp] {
                    *v = lcg_next(&mut seed).abs() * 10.0;
                }
            }
            1 => {
                // Heavy ties straddling the threshold across multiple 256-thread blocks.
                for (g, v) in row[..n_grp].iter_mut().enumerate() {
                    *v = if g % 17 == 0 {
                        5.0
                    } else if g % 5 == 0 {
                        2.5
                    } else if g % 3 == 0 {
                        0.0
                    } else {
                        (lcg_next(&mut seed).abs() * 2.0).min(1.99)
                    };
                }
            }
            2 => {
                // All exact zeros (tests full tie-break preferring lowest group IDs 0..budget).
                row[..n_grp].fill(0.0);
            }
            _ => {
                // Subnormal/negative/mixed ties crossing thread-block boundaries.
                for (g, v) in row[..n_grp].iter_mut().enumerate() {
                    *v = if g == 10 || g == 260 || g == 520 {
                        100.0
                    } else if g % 13 == 0 {
                        1.25
                    } else if g % 11 == 0 {
                        -0.5
                    } else {
                        lcg_next(&mut seed).abs() * 1.24
                    };
                }
            }
        }
    }

    let s_buf = alloc.alloc((scores.len() * 4) as u64).unwrap();
    let pos_buf = alloc.alloc((batch * 4) as u64).unwrap();
    let out_buf = alloc.alloc((batch * group_budget * 4) as u64).unwrap();
    let pos_bytes = unsafe {
        std::slice::from_raw_parts(token_pos.as_ptr() as *const u8, token_pos.len() * 4)
    };
    alloc
        .upload_bytes(&mut staging, &mut cmd, &s_buf, f32_slice_bytes(&scores))
        .unwrap();
    alloc.upload_bytes(&mut staging, &mut cmd, &pos_buf, pos_bytes).unwrap();

    cmd.begin().unwrap();
    pipes.record_qsa_indexer_topk(
        &mut cmd,
        s_buf.device_address,
        pos_buf.device_address,
        out_buf.device_address,
        compress_ratio as u32,
        group_budget as u32,
        max_groups as u32,
        batch as u32,
    );
    cmd.submit_and_wait().unwrap();

    let mut gpu_sel = vec![0u32; batch * group_budget];
    let out_bytes_mut = unsafe {
        std::slice::from_raw_parts_mut(gpu_sel.as_mut_ptr() as *mut u8, gpu_sel.len() * 4)
    };
    alloc
        .download_bytes(&mut staging, &mut cmd, &out_buf, out_bytes_mut)
        .unwrap();

    let mut cpu_scores_buf = Vec::new();
    let mut cpu_sel = Vec::new();
    for (t, &n_grp) in counts.iter().enumerate() {
        let kv_len = token_pos[t] as usize + 1;
        cpu_scores_buf.clear();
        for g in 0..n_grp {
            let v = scores[t * max_groups + g];
            cpu_scores_buf.push((if v <= 0.0 { 0.0 } else { v }, g));
        }
        select_top_qsa_groups(
            &mut cpu_scores_buf,
            group_budget,
            n_grp,
            compress_ratio,
            kv_len,
            &mut cpu_sel,
        );
        let expected_groups: Vec<u32> = cpu_sel[..group_budget * compress_ratio]
            .chunks_exact(compress_ratio)
            .map(|c| (c[0] / compress_ratio) as u32)
            .collect();
        let got = &gpu_sel[t * group_budget..(t + 1) * group_budget];
        assert_eq!(got, expected_groups.as_slice(), "qsa_indexer_topk mismatch t={t} n={n_grp}");
        assert!(got.windows(2).all(|w| w[0] < w[1]), "output not strictly ascending t={t}");
    }
    assert_eq!(ctx.validation_error_count(), 0);
}

#[test]
fn vulkan_multi_device_selector_resolution() {
    use crate::model::parse_vulkan_device_specs;

    let mk = |index: usize, name: &str, is_discrete: bool| VulkanDeviceInfo {
        index,
        name: name.to_owned(),
        is_discrete,
        vendor_id: if is_discrete { 0x8086 } else { 0x1002 },
        device_local_bytes: 32 * 1024 * 1024 * 1024,
        max_storage_buffer_range: 4 * 1024 * 1024 * 1024,
        has_cooperative_matrix: is_discrete,
        has_shader_bfloat16: is_discrete,
    };
    let infos_mixed = [
        mk(0, "RADV RAPHAEL_MENDOCINO", false),
        mk(1, "Intel(R) Graphics (BMG G31)", true),
        mk(2, "Intel(R) Graphics (BMG G31)", true),
    ];
    let infos_igpu_only = [mk(0, "RADV RAPHAEL_MENDOCINO", false)];

    assert_eq!(
        parse_vulkan_device_specs("1,2").unwrap(),
        vec!["1".to_owned(), "2".to_owned()]
    );
    assert_eq!(
        parse_vulkan_device_specs(" 0 , 0 ").unwrap(),
        vec!["0".to_owned(), "0".to_owned()]
    );
    assert!(parse_vulkan_device_specs("").is_err());
    assert!(parse_vulkan_device_specs("1,").is_err());
    assert!(parse_vulkan_device_specs("1,,2").is_err());
    assert!(parse_vulkan_device_specs("all,1").is_err());

    assert_eq!(
        resolve_device_selectors_from_infos(&["all".to_owned()], &infos_mixed).unwrap(),
        vec![VulkanDeviceSelector::Index(1), VulkanDeviceSelector::Index(2)]
    );
    assert_eq!(
        resolve_device_selectors_from_infos(&["all".to_owned()], &infos_igpu_only).unwrap(),
        vec![VulkanDeviceSelector::Index(0)]
    );
    assert!(resolve_device_selectors_from_infos(&["all".to_owned()], &[]).is_err());
    assert_eq!(
        resolve_device_selectors_from_infos(&["1".to_owned(), "2".to_owned()], &infos_mixed)
            .unwrap(),
        vec![VulkanDeviceSelector::Index(1), VulkanDeviceSelector::Index(2)]
    );
    assert_eq!(
        resolve_device_selectors_from_infos(&["0".to_owned(), "0".to_owned()], &infos_mixed)
            .unwrap(),
        vec![VulkanDeviceSelector::Index(0), VulkanDeviceSelector::Index(0)]
    );
    assert!(
        resolve_device_selectors_from_infos(&["all".to_owned(), "1".to_owned()], &infos_mixed)
            .is_err()
    );
}
