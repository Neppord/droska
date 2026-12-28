//! Single-command-buffer GPU-resident Qwen4/Mint-v2 Vulkan inference engine.

use std::sync::Arc;

use ash::vk;

use crate::config::{GateActivation, LayerType, Qwen4Config};
use crate::error::InferError;
use crate::model::{Qwen4Model, SpecSlotForwardItem, ple_compute_token_rows};
use crate::ops::QSA_KV_PAGE_TOKENS;

use super::cmd::CmdRecorder;
use super::device::{VulkanContext, VulkanDeviceSelector};
use super::memory::{
    DEFAULT_SLAB_BYTES, GpuKvPage, GpuKvPagePool, MAX_STAGING_CHUNK_BYTES, OwnedGpuBuffer,
    StagingBuffer, VramAllocator, download_raw_buffer,
};
use super::pipelines::VulkanPipelines;
use super::state::{GpuScratch, SlotFixedLayout, align_up};
use super::weights::{
    GpuExpertWeight, GpuHcWeights, GpuLayerAttn, GpuLinearWeight, GpuModelWeights, f32_as_bytes,
    f32_as_bytes_mut, u32_as_bytes, u64_as_bytes,
};

const INITIAL_MAX_T: usize = 256;
const INITIAL_MAX_GROUPS_CAP: usize = 128;

pub struct VulkanEngine {
    pub ctx: Arc<VulkanContext>,
    pub pipes: VulkanPipelines,
    pub weights: GpuModelWeights,
    pub kv_pool: GpuKvPagePool,
    pub slot_layout: SlotFixedLayout,
    pub config: Qwen4Config,
    pub scratch: GpuScratch,
    pub meta_buf: OwnedGpuBuffer,
    pub staging: StagingBuffer,
    pub cmd: CmdRecorder,
    ple_emb_host: Vec<f32>,
    meta_host: Vec<u8>,
}

struct MetaWriter<'a> {
    buf: &'a mut Vec<u8>,
    base_addr: u64,
}

impl<'a> MetaWriter<'a> {
    fn new(buf: &'a mut Vec<u8>, base_addr: u64) -> Self {
        buf.clear();
        Self { buf, base_addr }
    }

    fn write_bytes(&mut self, bytes: &[u8]) -> u64 {
        let off = align_up(self.buf.len() as u64, 8) as usize;
        if off > self.buf.len() {
            self.buf.resize(off, 0);
        }
        self.buf.extend_from_slice(bytes);
        self.base_addr + off as u64
    }

    fn write_u32(&mut self, data: &[u32]) -> u64 {
        self.write_bytes(u32_as_bytes(data))
    }

    fn write_u64(&mut self, data: &[u64]) -> u64 {
        self.write_bytes(u64_as_bytes(data))
    }

    fn write_f32(&mut self, data: &[f32]) -> u64 {
        self.write_bytes(f32_as_bytes(data))
    }
}

struct QsaLayerUpload {
    meta_addr: u64,
    slot_meta_addr: u64,
    slot_tail_addrs_addr: u64,
    slot_comp_addrs_addr: u64,
    slot_k_pt_addrs_addr: u64,
    slot_v_pt_addrs_addr: u64,
    any_sparse: bool,
}

struct PleLayerUpload {
    emb_addr: u64,
    ring_addrs_addr: u64,
    ring_heads_addr: u64,
}

struct GdnLayerUpload {
    conv_addrs_addr: u64,
    rec_addrs_addr: u64,
}

impl VulkanEngine {
    pub fn new(
        selector: &VulkanDeviceSelector,
        enable_validation: bool,
        model: &Qwen4Model,
    ) -> Result<Self, InferError> {
        let ctx = VulkanContext::new(selector, enable_validation)?;
        let pipes = VulkanPipelines::new(ctx.clone())?;
        let mut staging = StagingBuffer::new(ctx.clone(), 8 * 1024 * 1024)?;
        let mut cmd = CmdRecorder::new(ctx.clone())?;
        let slab_bytes = if ctx.capabilities.is_discrete {
            DEFAULT_SLAB_BYTES
        } else {
            // Keep unified-memory RADV slab overhead small for synthetic tests while supporting full models.
            let approx = model.config.vocab_size * model.config.hidden_size * 2;
            if approx < 16 * 1024 * 1024 {
                16 * 1024 * 1024
            } else {
                DEFAULT_SLAB_BYTES
            }
        };
        let alloc = VramAllocator::new(ctx.clone(), slab_bytes);
        let weights = GpuModelWeights::upload_from_model(alloc, &mut staging, &mut cmd, model)?;

        let kv_page_bytes =
            (model.config.num_key_value_heads * QSA_KV_PAGE_TOKENS * model.config.head_dim * 2)
                as u64;
        let kv_slab = if slab_bytes >= DEFAULT_SLAB_BYTES {
            64 * 1024 * 1024
        } else {
            4 * 1024 * 1024
        };
        let kv_pool = GpuKvPagePool::new(ctx.clone(), kv_page_bytes, kv_slab);
        let slot_layout = SlotFixedLayout::from_config(&model.config);
        let scratch = GpuScratch::new(
            ctx.clone(),
            &model.config,
            INITIAL_MAX_T.max(1),
            INITIAL_MAX_GROUPS_CAP,
        )?;
        let meta_buf = OwnedGpuBuffer::new(ctx.clone(), 256 * 1024)?;

        Ok(Self {
            ctx,
            pipes,
            weights,
            kv_pool,
            slot_layout,
            config: model.config.clone(),
            scratch,
            meta_buf,
            staging,
            cmd,
            ple_emb_host: Vec::new(),
            meta_host: Vec::new(),
        })
    }

    pub fn weights_vram_bytes(&self) -> u64 {
        self.weights.allocated_bytes()
    }

    pub fn kv_pool_vram_bytes(&self) -> u64 {
        self.kv_pool.allocated_bytes()
    }

    fn ensure_scratch(&mut self, need_t: usize, need_groups: usize) -> Result<(), InferError> {
        if need_t <= self.scratch.max_t && need_groups <= self.scratch.max_groups_cap {
            return Ok(());
        }
        let new_t = need_t.max(self.scratch.max_t).next_power_of_two();
        let new_g = need_groups
            .max(self.scratch.max_groups_cap)
            .next_power_of_two();
        self.scratch = GpuScratch::new(self.ctx.clone(), &self.config, new_t, new_g)?;
        Ok(())
    }

    fn ensure_meta_buf(&mut self, needed: u64) -> Result<(), InferError> {
        if needed <= self.meta_buf.size {
            return Ok(());
        }
        let new_cap = needed.next_power_of_two().max(self.meta_buf.size * 2);
        self.meta_buf = OwnedGpuBuffer::new(self.ctx.clone(), new_cap)?;
        Ok(())
    }

    /// Standalone batched `lm_head` projection (`hidden[n_rows, hidden_size]` -> `out_logits[n_rows, vocab]`).
    pub fn logits_batch_into(
        &mut self,
        hidden: &[f32],
        n_rows: usize,
        out_logits: &mut [f32],
    ) -> Result<(), InferError> {
        let h = self.config.hidden_size;
        let vocab = self.config.lm_head_vocab_size;
        assert_eq!(hidden.len(), n_rows * h);
        assert_eq!(out_logits.len(), n_rows * vocab);
        if n_rows == 0 {
            return Ok(());
        }
        self.ensure_scratch(n_rows, 0)?;
        let in_bytes = (n_rows * h * 4) as u64;
        let out_bytes = (n_rows * vocab * 4) as u64;
        let inline_download = out_bytes <= MAX_STAGING_CHUNK_BYTES;
        let stage_need = if inline_download {
            in_bytes.max(out_bytes)
        } else {
            in_bytes
        };
        let mut stage_offset_out = 0u64;
        if inline_download && in_bytes + out_bytes <= MAX_STAGING_CHUNK_BYTES {
            stage_offset_out = align_up(in_bytes, 64);
            self.staging.ensure(stage_offset_out + out_bytes)?;
        } else {
            self.staging.ensure(stage_need)?;
        }
        self.staging.write_slice(0, f32_as_bytes(hidden));

        let x_addr = self.scratch.addr(self.scratch.mixed);
        let x_rot_addr = self.scratch.addr(self.scratch.mixed_rot);
        let out_addr = self.scratch.addr(self.scratch.out_logits);

        self.cmd.begin()?;
        self.cmd
            .copy_buffer(self.staging.buffer(), 0, self.scratch.buf.buffer, self.scratch.mixed, in_bytes);
        self.cmd.barrier_transfer_to_compute();
        let lm_in_addr = if self.weights.lm_head.is_fwht() {
            self.pipes.record_fwht(&mut self.cmd, x_addr, x_rot_addr, h as u32, n_rows as u32);
            self.cmd.barrier_compute();
            x_rot_addr
        } else {
            x_addr
        };
        record_linear(
            &self.pipes,
            &mut self.cmd,
            &self.scratch,
            &self.weights.lm_head,
            lm_in_addr,
            out_addr,
            n_rows as u32,
        );
        if inline_download && stage_offset_out > 0 {
            self.cmd.barrier_compute_to_transfer();
            self.cmd.copy_buffer(
                self.scratch.buf.buffer,
                self.scratch.out_logits,
                self.staging.buffer(),
                stage_offset_out,
                out_bytes,
            );
            self.cmd.submit_and_wait()?;
            self.staging.read_slice(stage_offset_out, f32_as_bytes_mut(out_logits));
        } else {
            self.cmd.submit_and_wait()?;
            download_raw_buffer(
                &mut self.staging,
                &mut self.cmd,
                self.scratch.buf.buffer,
                self.scratch.out_logits,
                self.scratch.buf.size - self.scratch.out_logits,
                f32_as_bytes_mut(out_logits),
            )?;
        }
        Ok(())
    }

    /// Execute one full GPU-resident multi-slot forward pass in ONE command buffer + ONE fence.
    pub fn forward_multi_slot_core(
        &mut self,
        model: &Qwen4Model,
        slots: &mut [SpecSlotForwardItem<'_>],
        out_hidden: Option<&mut [f32]>,
        out_logits: Option<&mut [f32]>,
    ) -> Result<(), InferError> {
        if slots.is_empty() {
            if let Some(oh) = out_hidden {
                assert!(oh.is_empty());
            }
            if let Some(ol) = out_logits {
                assert!(ol.is_empty());
            }
            return Ok(());
        }

        let hidden = self.config.hidden_size;
        let hc_count = self.config.hc_count;
        let hc_hidden = hc_count * hidden;
        let vocab = self.config.lm_head_vocab_size;
        let vocab_size = self.config.vocab_size;
        let compress_ratio = self.config.indexer_compress_ratio;
        let group_budget = self.config.indexer_budget / compress_ratio;
        let i_hd = self.config.indexer_head_dim;
        let rope_half = model.rope_inv_freq.len();
        let last_stateful = model.last_stateful_layer();
        let limit = last_stateful.map_or(model.layers.len(), |idx| idx + 1);

        let mut token_ids: Vec<u32> = Vec::new();
        let mut token_pos: Vec<u32> = Vec::new();
        let mut token_slot: Vec<u32> = Vec::new();
        let mut token_routing_u32: Vec<u32> = Vec::new();
        let mut tail_routing_u32: Vec<u32> = Vec::new();
        let mut compact_indices: Vec<u32> = Vec::new();
        let mut slot_ranges: Vec<u32> = Vec::with_capacity(slots.len() * 2);
        let mut ranges: Vec<(usize, usize)> = Vec::with_capacity(slots.len());

        let mut t_total = 0usize;
        let mut n_out = 0usize;
        let mut max_groups_needed = 1usize;

        for (si, slot) in slots.iter_mut().enumerate() {
            assert!(!slot.tokens.is_empty(), "Vulkan slot must contain at least 1 token");
            assert!(
                slot.logits_start <= slot.tokens.len(),
                "slot logits_start {} exceeds len {}",
                slot.logits_start,
                slot.tokens.len()
            );
            let start = t_total;
            let len = slot.tokens.len();
            let base_pos = slot.cache.pos;
            let r = slot.cache.moe_routing;
            let r_active = r.active_experts.unwrap_or(0) as u32;
            let r_min = r.min_active_experts.unwrap_or(0) as u32;
            let r_mass_bits = r.expert_mass_threshold.unwrap_or(0.0).to_bits();

            for (lt, &tok) in slot.tokens.iter().enumerate() {
                assert!((tok as usize) < vocab_size, "token_id {tok} out of vocab");
                token_ids.push(tok);
                token_pos.push((base_pos + lt) as u32);
                token_slot.push(si as u32);
                token_routing_u32.push(r_active);
                token_routing_u32.push(r_min);
                token_routing_u32.push(r_mass_bits);
                if lt >= slot.logits_start {
                    compact_indices.push((start + lt) as u32);
                    tail_routing_u32.push(r_active);
                    tail_routing_u32.push(r_min);
                    tail_routing_u32.push(r_mass_bits);
                }
            }
            let end_groups = (base_pos + len) / compress_ratio;
            if end_groups > group_budget {
                max_groups_needed = max_groups_needed.max(end_groups);
            }
            slot_ranges.push(start as u32);
            slot_ranges.push(len as u32);
            ranges.push((start, start + len));
            t_total += len;
            n_out += len - slot.logits_start;
        }

        if let Some(oh) = out_hidden.as_deref() {
            assert_eq!(oh.len(), n_out * hidden);
        }
        if let Some(ol) = out_logits.as_deref() {
            assert_eq!(ol.len(), n_out * vocab);
        }

        self.ensure_scratch(t_total, max_groups_needed)?;

        // Record pre-step D2D copies (spec checkpoints + dynamic KV/comp_k growth) BEFORE compute.
        let mut retired_bufs: Vec<OwnedGpuBuffer> = Vec::new();
        let mut retired_pages: Vec<Arc<GpuKvPage>> = Vec::new();
        let mut pt_updates: Vec<(vk::Buffer, u64, Vec<u64>)> = Vec::new();
        self.cmd.begin()?;

        for slot in slots.iter_mut() {
            if let Some(stash) = slot.spec_stash.as_deref_mut() {
                stash.base_pos = slot.cache.pos;
                stash.tokens.clear();
                stash.tokens.extend_from_slice(slot.tokens);
                stash.ple_meta = Some(
                    slot.cache
                        .ple_states
                        .iter()
                        .map(|o| o.as_ref().map(|p| (p.hist.clone(), p.hist_len, p.conv_ring_head)))
                        .collect(),
                );
                let ckpt = stash.gpu_ckpt.get_or_insert_with(Default::default);
                let gpu = slot.cache.gpu_state.as_ref().expect("Vulkan cache missing gpu_state");
                gpu.record_save_checkpoint(&self.ctx, &mut self.cmd, ckpt)?;
            }
        }

        // Precompute PLE embeddings + QSA page tables / metadata on CPU.
        let mut ple_uploads: Vec<Option<PleLayerUpload>> = Vec::with_capacity(limit);
        let mut gdn_uploads: Vec<Option<GdnLayerUpload>> = Vec::with_capacity(limit);
        let mut qsa_uploads: Vec<Option<QsaLayerUpload>> = Vec::with_capacity(limit);

        // First collect all per-layer metadata into `meta_host`.
        // We compute `ple_emb` host bytes directly into `meta_host` right after estimating or using a temp vec.
        let mut meta_bytes = std::mem::take(&mut self.meta_host);
        let meta_base = self.meta_buf.device_address;
        // Build metadata sequentially; if `meta_bytes.len()` exceeds `self.meta_buf.size`, we re-allocate
        // and patch nothing by reserving first — even simpler: build using relative offsets and add `base_addr`!
        meta_bytes.clear();

        // To keep metadata pointer patching zero-bug, just track relative offsets? No, we can compute
        // exact upper bound of metadata bytes up front!
        let n_ple = model.layers[..limit].iter().filter(|l| l.ple.is_some()).count();
        let n_qsa = model.layers[..limit]
            .iter()
            .filter(|l| matches!(l.attn, crate::model::LayerAttn::Full(_)))
            .count();
        let est_meta = (t_total * (16 + n_ple * self.config.ple_embed_dim * 4)
            + slots.len() * (64 + limit * 40 + n_qsa * 48)
            + n_qsa * 64
            + 4096) as u64;
        self.ensure_meta_buf(est_meta)?;
        let cfg = &self.config;
        let meta_base_final = self.meta_buf.device_address;
        let mut mw = MetaWriter::new(&mut meta_bytes, meta_base_final);

        let token_ids_addr = mw.write_u32(&token_ids);
        let token_pos_addr = mw.write_u32(&token_pos);
        let token_slot_addr = mw.write_u32(&token_slot);
        let token_routing_addr = mw.write_u32(&token_routing_u32);
        let tail_routing_addr = mw.write_u32(&tail_routing_u32);
        let slot_ranges_addr = mw.write_u32(&slot_ranges);
        let compact_indices_addr = if n_out > 0 && n_out < t_total {
            mw.write_u32(&compact_indices)
        } else {
            0
        };

        let mut ple_row_tmp = Vec::new();
        for (l_idx, layer) in model.layers[..limit].iter().enumerate() {
            // PLE prep
            if let Some(ple) = &layer.ple {
                let ngram_heads = (cfg.ngram_size - 1) * cfg.heads_per_ngram;
                let ple_dim = cfg.ple_embed_dim;
                let head_dim = ple.head_dim;
                let ple_state_len = (cfg.ple_conv_kernel_size - 1) * cfg.ngram_size;
                self.ple_emb_host.resize(t_total * ple_dim, 0.0);
                ple_row_tmp.resize(ngram_heads, 0);
                let mut ring_addrs = Vec::with_capacity(slots.len());
                let mut ring_heads = Vec::with_capacity(slots.len());
                let conv_off = self.slot_layout.ple_conv_off[l_idx].unwrap_or(0);

                for (slot, &(start, _)) in slots.iter_mut().zip(ranges.iter()) {
                    let gpu = slot.cache.gpu_state.as_ref().unwrap();
                    ring_addrs.push(gpu.fixed_buf.device_address + conv_off);
                    let ple_state = slot.cache.ple_states[l_idx].as_mut().unwrap();
                    ring_heads.push(ple_state.conv_ring_head as u32);
                    for (lt, &tok) in slot.tokens.iter().enumerate() {
                        ple_compute_token_rows(
                            cfg,
                            ple,
                            &mut ple_state.hist,
                            &mut ple_state.hist_len,
                            tok,
                            &mut ple_row_tmp,
                        );
                        let t = start + lt;
                        let dst_t = &mut self.ple_emb_host[t * ple_dim..(t + 1) * ple_dim];
                        for (h_idx, &row) in ple_row_tmp.iter().enumerate() {
                            let shard_idx = row / ple.rows_per_shard;
                            let local_row = row % ple.rows_per_shard;
                            ple.row_cache.get_or_load(
                                row,
                                &ple.ngram_shards[shard_idx],
                                local_row,
                                &mut dst_t[h_idx * head_dim..(h_idx + 1) * head_dim],
                            );
                        }
                        if ple_state_len > 0 {
                            ple_state.conv_ring_head =
                                (ple_state.conv_ring_head + 1) % ple_state_len;
                        }
                    }
                }
                let emb_addr = mw.write_f32(&self.ple_emb_host);
                let ring_addrs_addr = mw.write_u64(&ring_addrs);
                let ring_heads_addr = mw.write_u32(&ring_heads);
                ple_uploads.push(Some(PleLayerUpload {
                    emb_addr,
                    ring_addrs_addr,
                    ring_heads_addr,
                }));
            } else {
                ple_uploads.push(None);
            }

            // Attention prep
            match cfg.layer_types[l_idx] {
                LayerType::LinearAttention => {
                    let c_off = self.slot_layout.gdn_conv_off[l_idx].unwrap();
                    let r_off = self.slot_layout.gdn_rec_off[l_idx].unwrap();
                    let mut conv_addrs = Vec::with_capacity(slots.len());
                    let mut rec_addrs = Vec::with_capacity(slots.len());
                    for slot in slots.iter() {
                        let base = slot.cache.gpu_state.as_ref().unwrap().fixed_buf.device_address;
                        conv_addrs.push(base + c_off);
                        rec_addrs.push(base + r_off);
                    }
                    gdn_uploads.push(Some(GdnLayerUpload {
                        conv_addrs_addr: mw.write_u64(&conv_addrs),
                        rec_addrs_addr: mw.write_u64(&rec_addrs),
                    }));
                    qsa_uploads.push(None);
                }
                LayerType::FullAttention => {
                    let tail_off = self.slot_layout.qsa_tail_off[l_idx].unwrap();
                    let mut slot_meta = Vec::with_capacity(slots.len() * 4);
                    let mut tail_addrs = Vec::with_capacity(slots.len());
                    let mut comp_addrs = Vec::with_capacity(slots.len());
                    let mut k_pt_addrs = Vec::with_capacity(slots.len());
                    let mut v_pt_addrs = Vec::with_capacity(slots.len());
                    let mut any_sparse = false;

                    for slot in slots.iter_mut() {
                        let base_pos = slot.cache.pos;
                        let len = slot.tokens.len();
                        let gpu = slot.cache.gpu_state.as_mut().unwrap();
                        let fixed_base = gpu.fixed_buf.device_address;
                        let qsa_st = gpu.qsa_layers[l_idx].as_mut().unwrap();
                        let new_kv_len = base_pos + len;
                        let new_groups = new_kv_len / compress_ratio;
                        if new_groups > group_budget {
                            any_sparse = true;
                        }
                        let need_pt_sync = qsa_st.ensure_pages(
                            &self.ctx,
                            &self.kv_pool,
                            base_pos,
                            new_kv_len,
                            &mut self.cmd,
                            &mut retired_bufs,
                            &mut retired_pages,
                        )?;
                        if need_pt_sync {
                            let needed_pages = new_kv_len.div_ceil(QSA_KV_PAGE_TOKENS);
                            let from = qsa_st.pt_synced_pages;
                            let k_vals: Vec<u64> = qsa_st.k_pages[from..needed_pages]
                                .iter()
                                .map(|p| p.buf.device_address)
                                .collect();
                            let v_vals: Vec<u64> = qsa_st.v_pages[from..needed_pages]
                                .iter()
                                .map(|p| p.buf.device_address)
                                .collect();
                            pt_updates.push((qsa_st.k_pt_buf.buffer, (from * 8) as u64, k_vals));
                            pt_updates.push((qsa_st.v_pt_buf.buffer, (from * 8) as u64, v_vals));
                            qsa_st.pt_synced_pages = needed_pages;
                        }
                        qsa_st.ensure_comp_k_cap(
                            &self.ctx,
                            i_hd,
                            new_groups,
                            &mut self.cmd,
                            &mut retired_bufs,
                        )?;

                        slot_meta.push(base_pos as u32);
                        slot_meta.push(qsa_st.tail_len as u32);
                        slot_meta.push(qsa_st.tail_start_pos as u32);
                        slot_meta.push(qsa_st.comp_k_len_groups as u32);
                        tail_addrs.push(fixed_base + tail_off);
                        comp_addrs.push(qsa_st.comp_k_buf.device_address);
                        k_pt_addrs.push(qsa_st.k_pt_buf.device_address);
                        v_pt_addrs.push(qsa_st.v_pt_buf.device_address);

                        // Advance CPU-side deterministic QSA counters.
                        for lt in 0..len {
                            if qsa_st.tail_len == 0 {
                                qsa_st.tail_start_pos = base_pos + lt;
                            }
                            qsa_st.tail_len += 1;
                            if qsa_st.tail_len == compress_ratio {
                                qsa_st.comp_k_len_groups += 1;
                                qsa_st.tail_len = 0;
                            }
                        }
                        qsa_st.kv_len = new_kv_len;
                    }

                    let qsa_meta: [u32; 8] = [
                        cfg.head_dim as u32,
                        cfg.num_attention_heads as u32,
                        cfg.num_key_value_heads as u32,
                        cfg.indexer_n_heads as u32,
                        cfg.indexer_head_dim as u32,
                        rope_half as u32,
                        t_total as u32,
                        cfg.rms_norm_eps.to_bits(),
                    ];
                    qsa_uploads.push(Some(QsaLayerUpload {
                        meta_addr: mw.write_u32(&qsa_meta),
                        slot_meta_addr: mw.write_u32(&slot_meta),
                        slot_tail_addrs_addr: mw.write_u64(&tail_addrs),
                        slot_comp_addrs_addr: mw.write_u64(&comp_addrs),
                        slot_k_pt_addrs_addr: mw.write_u64(&k_pt_addrs),
                        slot_v_pt_addrs_addr: mw.write_u64(&v_pt_addrs),
                        any_sparse,
                    }));
                    gdn_uploads.push(None);
                }
                LayerType::MlpOnly => {
                    gdn_uploads.push(None);
                    qsa_uploads.push(None);
                }
            }
        }
        let _ = meta_base;
        assert!(
            (meta_bytes.len() as u64) <= self.meta_buf.size,
            "metadata {} B exceeded meta_buf {} B",
            meta_bytes.len(),
            self.meta_buf.size
        );

        // Compute staging layout: [meta_bytes | pt_updates... | (optional inline output)].
        let mut pt_total_bytes = 0u64;
        for (_, _, vals) in &pt_updates {
            pt_total_bytes += align_up((vals.len() * 8) as u64, 8);
        }
        let upload_bytes = align_up(meta_bytes.len() as u64, 8) + pt_total_bytes;
        let oh_bytes = out_hidden.as_deref().map_or(0u64, |s| std::mem::size_of_val(s) as u64);
        let ol_bytes = out_logits.as_deref().map_or(0u64, |s| std::mem::size_of_val(s) as u64);
        let out_stage_oh_off = align_up(upload_bytes, 64);
        let out_stage_ol_off = align_up(out_stage_oh_off + oh_bytes, 64);
        let inline_download = n_out > 0 && out_stage_ol_off + ol_bytes <= MAX_STAGING_CHUNK_BYTES;

        let stage_need = if inline_download {
            out_stage_ol_off + ol_bytes
        } else {
            upload_bytes.max(1)
        };
        self.staging.ensure(stage_need)?;

        // Write pre-step upload bytes into staging.
        self.staging.write_slice(0, &meta_bytes);
        self.cmd
            .copy_buffer(self.staging.buffer(), 0, self.meta_buf.buffer, 0, meta_bytes.len() as u64);
        let mut pt_cursor = align_up(meta_bytes.len() as u64, 8);
        for (dst_buf, dst_off, vals) in &pt_updates {
            let b = u64_as_bytes(vals);
            self.staging.write_slice(pt_cursor, b);
            self.cmd
                .copy_buffer(self.staging.buffer(), pt_cursor, *dst_buf, *dst_off, b.len() as u64);
            pt_cursor += align_up(b.len() as u64, 8);
        }
        self.meta_host = meta_bytes;
        self.cmd.barrier_transfer_to_compute();

        // 1. Embedding lookup -> h_buf[0..t_total]
        let h_addr = self.scratch.addr(self.scratch.h_buf);
        self.pipes.record_embed_lookup(
            &mut self.cmd,
            self.weights.embed_tokens.device_address,
            token_ids_addr,
            h_addr,
            hidden as u32,
            hc_count as u32,
            t_total as u32,
        );
        self.cmd.barrier_compute();

        let num_slots = slots.len() as u32;
        let mut norm_ready = false;

        // 2. Decoder layers 0..limit
        for l_idx in 0..limit {
            let layer = &self.weights.layers[l_idx];
            if let (Some(ple), Some(ple_up)) = (&layer.ple, &ple_uploads[l_idx]) {
                record_ple(
                    &self.pipes,
                    &mut self.cmd,
                    &self.scratch,
                    &self.config,
                    ple,
                    ple_up,
                    slot_ranges_addr,
                    t_total as u32,
                    num_slots,
                );
                norm_ready = false;
            }
            let run_mlp = last_stateful.is_none_or(|idx| l_idx < idx);
            if let Some(attn_hc) = &layer.attn_hc {
                record_hc_mix(
                    &self.pipes,
                    &mut self.cmd,
                    &self.scratch,
                    &self.config,
                    attn_hc,
                    t_total as u32,
                    true,
                    norm_ready,
                );
                match &layer.attn {
                    GpuLayerAttn::Linear(gdn) => {
                        let gup = gdn_uploads[l_idx].as_ref().unwrap();
                        record_gdn(
                            &self.pipes,
                            &mut self.cmd,
                            &self.scratch,
                            &self.config,
                            gdn,
                            gup,
                            slot_ranges_addr,
                            t_total as u32,
                            num_slots,
                        );
                    }
                    GpuLayerAttn::Full(qsa) => {
                        let qup = qsa_uploads[l_idx].as_ref().unwrap();
                        record_qsa(
                            &self.pipes,
                            &mut self.cmd,
                            &self.scratch,
                            &self.config,
                            self.weights.rope_inv_freq.device_address,
                            qsa,
                            qup,
                            slot_ranges_addr,
                            token_pos_addr,
                            token_slot_addr,
                            t_total as u32,
                            num_slots,
                        );
                    }
                    GpuLayerAttn::None => unreachable!("attn_hc present with LayerAttn::None"),
                }
                let next_nw = if run_mlp {
                    layer.mlp_hc.hc_norm.device_address
                } else {
                    0
                };
                self.pipes.record_hc_inject_residual(
                    &mut self.cmd,
                    h_addr,
                    self.scratch.addr(self.scratch.sub_out),
                    self.scratch.addr(self.scratch.hc_inject),
                    next_nw,
                    self.scratch.addr(self.scratch.hc_norm),
                    hidden as u32,
                    hc_count as u32,
                    t_total as u32,
                    cfg.rms_norm_eps,
                );
                self.cmd.barrier_compute();
                norm_ready = run_mlp;
            }

            if run_mlp {
                record_hc_mix(
                    &self.pipes,
                    &mut self.cmd,
                    &self.scratch,
                    &self.config,
                    &layer.mlp_hc,
                    t_total as u32,
                    true,
                    norm_ready,
                );
                record_moe(
                    &self.pipes,
                    &mut self.cmd,
                    &self.scratch,
                    &self.config,
                    &layer.mlp,
                    token_routing_addr,
                    t_total as u32,
                );
                let next_nw = if l_idx + 1 < limit && self.weights.layers[l_idx + 1].ple.is_none() {
                    let nxt = &self.weights.layers[l_idx + 1];
                    nxt.attn_hc
                        .as_ref()
                        .map_or(nxt.mlp_hc.hc_norm.device_address, |hc| {
                            hc.hc_norm.device_address
                        })
                } else {
                    0
                };
                self.pipes.record_hc_inject_residual(
                    &mut self.cmd,
                    h_addr,
                    self.scratch.addr(self.scratch.sub_out),
                    self.scratch.addr(self.scratch.hc_inject),
                    next_nw,
                    self.scratch.addr(self.scratch.hc_norm),
                    hidden as u32,
                    hc_count as u32,
                    t_total as u32,
                    cfg.rms_norm_eps,
                );
                self.cmd.barrier_compute();
                norm_ready = next_nw != 0;
            }
        }

        // 3. Tail compaction + trailing MlpOnly layers + final_hc + lm_head
        if n_out > 0 {
            if n_out < t_total {
                self.pipes.record_compact_rows(
                    &mut self.cmd,
                    h_addr,
                    self.scratch.addr(self.scratch.h_compact),
                    compact_indices_addr,
                    hc_hidden as u32,
                    n_out as u32,
                );
                self.cmd.barrier_compute();
                self.cmd.copy_buffer(
                    self.scratch.buf.buffer,
                    self.scratch.h_compact,
                    self.scratch.buf.buffer,
                    self.scratch.h_buf,
                    (n_out * hc_hidden * 4) as u64,
                );
                self.cmd.barrier_transfer_to_compute();
            }

            let mut tail_norm_ready = false;
            if let Some(ls) = last_stateful {
                for l_idx in ls..self.weights.layers.len() {
                    let layer = &self.weights.layers[l_idx];
                    record_hc_mix(
                        &self.pipes,
                        &mut self.cmd,
                        &self.scratch,
                        &self.config,
                        &layer.mlp_hc,
                        n_out as u32,
                        true,
                        tail_norm_ready,
                    );
                    record_moe(
                        &self.pipes,
                        &mut self.cmd,
                        &self.scratch,
                        &self.config,
                        &layer.mlp,
                        tail_routing_addr,
                        n_out as u32,
                    );
                    let next_nw = if l_idx + 1 < self.weights.layers.len() {
                        self.weights.layers[l_idx + 1].mlp_hc.hc_norm.device_address
                    } else {
                        self.weights.final_hc.hc_norm.device_address
                    };
                    self.pipes.record_hc_inject_residual(
                        &mut self.cmd,
                        h_addr,
                        self.scratch.addr(self.scratch.sub_out),
                        self.scratch.addr(self.scratch.hc_inject),
                        next_nw,
                        self.scratch.addr(self.scratch.hc_norm),
                        hidden as u32,
                        hc_count as u32,
                        n_out as u32,
                        cfg.rms_norm_eps,
                    );
                    self.cmd.barrier_compute();
                    tail_norm_ready = true;
                }
            }

            record_hc_mix(
                &self.pipes,
                &mut self.cmd,
                &self.scratch,
                &self.config,
                &self.weights.final_hc,
                n_out as u32,
                false,
                tail_norm_ready,
            );
            let final_h_addr = self.scratch.addr(self.scratch.mixed);
            if out_logits.is_some() {
                let lm_in_addr = if self.weights.lm_head.is_fwht() {
                    let rot = self.scratch.addr(self.scratch.mixed_rot);
                    self.pipes.record_fwht(&mut self.cmd, final_h_addr, rot, hidden as u32, n_out as u32);
                    self.cmd.barrier_compute();
                    rot
                } else {
                    final_h_addr
                };
                record_linear(
                    &self.pipes,
                    &mut self.cmd,
                    &self.scratch,
                    &self.weights.lm_head,
                    lm_in_addr,
                    self.scratch.addr(self.scratch.out_logits),
                    n_out as u32,
                );
            }
            if inline_download {
                self.cmd.barrier_compute_to_transfer();
                if out_hidden.is_some() {
                    self.cmd.copy_buffer(
                        self.scratch.buf.buffer,
                        self.scratch.mixed,
                        self.staging.buffer(),
                        out_stage_oh_off,
                        oh_bytes,
                    );
                }
                if out_logits.is_some() {
                    self.cmd.copy_buffer(
                        self.scratch.buf.buffer,
                        self.scratch.out_logits,
                        self.staging.buffer(),
                        out_stage_ol_off,
                        ol_bytes,
                    );
                }
            }
        }

        // Single command buffer submit & single fence wait for the entire multi-slot step!
        self.cmd.submit_and_wait()?;
        drop(retired_bufs);
        drop(retired_pages);

        if n_out > 0 {
            if inline_download {
                if let Some(oh) = out_hidden {
                    self.staging
                        .read_slice(out_stage_oh_off, f32_as_bytes_mut(oh));
                }
                if let Some(ol) = out_logits {
                    self.staging
                        .read_slice(out_stage_ol_off, f32_as_bytes_mut(ol));
                }
            } else {
                if let Some(oh) = out_hidden {
                    download_raw_buffer(
                        &mut self.staging,
                        &mut self.cmd,
                        self.scratch.buf.buffer,
                        self.scratch.mixed,
                        self.scratch.buf.size - self.scratch.mixed,
                        f32_as_bytes_mut(oh),
                    )?;
                }
                if let Some(ol) = out_logits {
                    download_raw_buffer(
                        &mut self.staging,
                        &mut self.cmd,
                        self.scratch.buf.buffer,
                        self.scratch.out_logits,
                        self.scratch.buf.size - self.scratch.out_logits,
                        f32_as_bytes_mut(ol),
                    )?;
                }
            }
        }

        // Advance CPU-side position/history for non-deferred slots (matches CPU `forward_multi_slot_core`).
        for slot in slots.iter_mut() {
            if slot.spec_stash.is_none() {
                slot.cache.pos += slot.tokens.len();
                slot.cache.fed_tokens.extend_from_slice(slot.tokens);
            }
        }
        Ok(())
    }

}

fn record_linear(
    pipes: &VulkanPipelines,
    cmd: &mut CmdRecorder,
    scratch: &GpuScratch,
    w: &GpuLinearWeight,
    x_addr: u64,
    out_addr: u64,
    batch: u32,
) {
    match w {
        GpuLinearWeight::Bf16 { w, rows, cols } => {
            if batch == 1 {
                pipes.record_bf16_matvec(cmd, w.device_address, x_addr, out_addr, *rows as u32, *cols as u32);
            } else {
                pipes.record_bf16_matmat(cmd, w.device_address, x_addr, out_addr, *rows as u32, *cols as u32, batch);
            }
        }
        GpuLinearWeight::FwhtW8Rc {
            w,
            row_scales,
            col_scales,
            rows,
            cols,
        } => {
            let qx = scratch.addr(scratch.rc_qx);
            let sx = scratch.addr(scratch.rc_sx);
            pipes.record_rc_quant_act(cmd, x_addr, col_scales.device_address, qx, sx, *cols as u32, batch, 0);
            cmd.barrier_compute();
            if batch == 1 {
                pipes.record_rc_matvec(cmd, w.device_address, row_scales.device_address, qx, sx, out_addr, *rows as u32, *cols as u32);
            } else {
                pipes.record_rc_matmat(cmd, w.device_address, row_scales.device_address, qx, sx, out_addr, *rows as u32, *cols as u32, batch);
            }
        }
        GpuLinearWeight::FwhtW4G64 { scales, nibbles, rows, cols } => {
            if batch == 1 {
                pipes.record_w4_matvec(cmd, scales.device_address, nibbles.device_address, x_addr, out_addr, *rows as u32, *cols as u32);
            } else {
                pipes.record_w4_matmat(cmd, scales.device_address, nibbles.device_address, x_addr, out_addr, *rows as u32, *cols as u32, batch);
            }
        }
        GpuLinearWeight::W8G64 { scales, weights, rows, cols } => {
            if batch == 1 {
                pipes.record_w8_matvec(cmd, scales.device_address, weights.device_address, x_addr, out_addr, *rows as u32, *cols as u32);
            } else {
                pipes.record_w8_matmat(cmd, scales.device_address, weights.device_address, x_addr, out_addr, *rows as u32, *cols as u32, batch);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn record_expert(
    pipes: &VulkanPipelines,
    cmd: &mut CmdRecorder,
    scratch: &GpuScratch,
    w: &GpuExpertWeight,
    x_addr: u64,
    out_addr: u64,
    batch: u32,
    k_exp: u32,
    gather_input: bool,
    indirect_off: u64,
) {
    let topk_ids = scratch.addr(scratch.moe_topk_ids);
    let tile_work = scratch.addr(scratch.tile_work);
    let sorted_tok = scratch.addr(scratch.sorted_tok);
    let sorted_exp = scratch.addr(scratch.sorted_exp);
    let total_active = scratch.addr(scratch.total_active);
    let num_pairs = batch * k_exp;
    let tok_idx_addr = if gather_input { sorted_tok } else { 0 };

    match w {
        GpuExpertWeight::Bf16 { w, rows, cols, .. } => {
            if batch == 1 {
                pipes.record_bf16_expert_matvec(cmd, w.device_address, topk_ids, x_addr, out_addr, *rows as u32, *cols as u32, k_exp, gather_input);
            } else {
                pipes.record_bf16_expert_matmat_indirect(cmd, w.device_address, tile_work, tok_idx_addr, x_addr, out_addr, *rows as u32, *cols as u32, scratch.buf.buffer, indirect_off);
            }
        }
        GpuExpertWeight::FwhtW8Rc { w, row_scales, col_scales, rows, cols, .. } => {
            let qx = scratch.addr(scratch.rc_qx);
            let sx = scratch.addr(scratch.rc_sx);
            let mode = u32::from(batch > 1);
            let exp_ids = if batch == 1 { topk_ids } else { sorted_exp };
            let qa_tok = if batch == 1 { u64::from(gather_input) } else { tok_idx_addr };
            pipes.record_rc_quant_act_experts(cmd, x_addr, col_scales.device_address, exp_ids, qa_tok, total_active, qx, sx, *cols as u32, num_pairs, k_exp, mode);
            cmd.barrier_compute();
            if batch == 1 {
                pipes.record_rc_expert_matvec(cmd, w.device_address, row_scales.device_address, topk_ids, qx, sx, out_addr, *rows as u32, *cols as u32, k_exp);
            } else {
                pipes.record_rc_expert_matmat_indirect(cmd, w.device_address, row_scales.device_address, tile_work, qx, sx, out_addr, *rows as u32, *cols as u32, scratch.buf.buffer, indirect_off);
            }
        }
        GpuExpertWeight::FwhtW4G64 { scales, nibbles, rows, cols, .. } => {
            if batch == 1 {
                pipes.record_w4_expert_matvec(cmd, scales.device_address, nibbles.device_address, topk_ids, x_addr, out_addr, *rows as u32, *cols as u32, k_exp, gather_input);
            } else {
                pipes.record_w4_expert_matmat_indirect(cmd, scales.device_address, nibbles.device_address, tile_work, tok_idx_addr, x_addr, out_addr, *rows as u32, *cols as u32, scratch.buf.buffer, indirect_off);
            }
        }
        GpuExpertWeight::W8G64 { scales, weights, rows, cols, .. } => {
            if batch == 1 {
                pipes.record_w8_expert_matvec(cmd, scales.device_address, weights.device_address, topk_ids, x_addr, out_addr, *rows as u32, *cols as u32, k_exp, gather_input);
            } else {
                pipes.record_w8_expert_matmat_indirect(cmd, scales.device_address, weights.device_address, tile_work, tok_idx_addr, x_addr, out_addr, *rows as u32, *cols as u32, scratch.buf.buffer, indirect_off);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn record_hc_mix(
    pipes: &VulkanPipelines,
    cmd: &mut CmdRecorder,
    scratch: &GpuScratch,
    cfg: &Qwen4Config,
    hc: &GpuHcWeights,
    batch: u32,
    compute_inject: bool,
    norm_ready: bool,
) {
    let hidden = cfg.hidden_size as u32;
    let hc_count = cfg.hc_count as u32;
    let hc_hidden = hc_count * hidden;
    let lowrank = cfg.hc_lowrank as u32;
    let inv_hc = 1.0 / (hc_count as f32);

    let h_addr = scratch.addr(scratch.h_buf);
    let norm_addr = scratch.addr(scratch.hc_norm);
    let norm_rot_addr = scratch.addr(scratch.hc_norm_rot);
    let down_addr = scratch.addr(scratch.hc_down);
    let down_rot_addr = scratch.addr(scratch.hc_down_rot);
    let up_addr = scratch.addr(scratch.hc_up);
    let inject_addr = scratch.addr(scratch.hc_inject);
    let mixed_addr = scratch.addr(scratch.mixed);

    if !norm_ready {
        pipes.record_rmsnorm_one_centered(cmd, h_addr, hc.hc_norm.device_address, norm_addr, hidden, batch * hc_count, hc_count, cfg.rms_norm_eps);
        cmd.barrier_compute();
    }

    let down_in = if hc.down.is_fwht() {
        pipes.record_fwht(cmd, norm_addr, norm_rot_addr, hc_hidden, batch);
        cmd.barrier_compute();
        norm_rot_addr
    } else {
        norm_addr
    };
    record_linear(pipes, cmd, scratch, &hc.down, down_in, down_addr, batch);
    cmd.barrier_compute();
    pipes.record_scale_silu(cmd, down_addr, batch * lowrank, inv_hc);
    if compute_inject && let Some(inj_w) = &hc.inject {
        pipes.record_hc_inject_weights(cmd, inj_w.device_address, norm_addr, inject_addr, hc_count, hc_hidden, batch, inv_hc);
    }
    cmd.barrier_compute();

    let up_in = if hc.up.is_fwht() {
        pipes.record_fwht(cmd, down_addr, down_rot_addr, lowrank, batch);
        cmd.barrier_compute();
        down_rot_addr
    } else {
        down_addr
    };
    record_linear(pipes, cmd, scratch, &hc.up, up_in, up_addr, batch);
    cmd.barrier_compute();
    pipes.record_hc_up_mix(cmd, up_addr, norm_addr, mixed_addr, hidden, hc_count, batch, inv_hc);
    cmd.barrier_compute();
}

#[allow(clippy::too_many_arguments)]
fn record_ple(
    pipes: &VulkanPipelines,
    cmd: &mut CmdRecorder,
    scratch: &GpuScratch,
    cfg: &Qwen4Config,
    ple: &super::weights::GpuPleWeights,
    up: &PleLayerUpload,
    slot_ranges_addr: u64,
    batch: u32,
    num_slots: u32,
) {
    let hidden = cfg.hidden_size as u32;
    let hc_count = cfg.hc_count as u32;
    let hc_hidden = hc_count * hidden;
    let state_len = ((cfg.ple_conv_kernel_size - 1) * cfg.ngram_size) as u32;

    let key_raw = scratch.addr(scratch.ple_key_raw);
    let val = scratch.addr(scratch.ple_val);
    let gated = scratch.addr(scratch.ple_gated);
    let conv_in = scratch.addr(scratch.ple_conv_in);
    let h_addr = scratch.addr(scratch.h_buf);

    record_linear(pipes, cmd, scratch, &ple.key_proj, up.emb_addr, key_raw, batch);
    if ple.key_proj.is_fwht_w8_rc() {
        cmd.barrier_compute();
    }
    record_linear(pipes, cmd, scratch, &ple.value_proj, up.emb_addr, val, batch);
    cmd.barrier_compute();

    pipes.record_ple_gate_and_norm(
        cmd,
        key_raw,
        h_addr,
        val,
        ple.norm_key.device_address,
        ple.norm_query.device_address,
        ple.norm_conv.device_address,
        gated,
        conv_in,
        hidden,
        hc_count,
        batch,
        cfg.rms_norm_eps,
    );
    cmd.barrier_compute();

    pipes.record_ple_conv1d_update(
        cmd,
        conv_in,
        gated,
        ple.conv1d_t.device_address,
        h_addr,
        slot_ranges_addr,
        up.ring_addrs_addr,
        up.ring_heads_addr,
        hc_hidden,
        cfg.ple_conv_kernel_size as u32,
        cfg.ngram_size as u32,
        state_len,
        num_slots,
    );
    cmd.barrier_compute();
}

#[allow(clippy::too_many_arguments)]
fn record_gdn(
    pipes: &VulkanPipelines,
    cmd: &mut CmdRecorder,
    scratch: &GpuScratch,
    cfg: &Qwen4Config,
    gdn: &super::weights::GpuGdnWeights,
    up: &GdnLayerUpload,
    slot_ranges_addr: u64,
    batch: u32,
    num_slots: u32,
) {
    let h = cfg.hidden_size as u32;
    let n_kh = cfg.linear_num_key_heads as u32;
    let nv = cfg.linear_num_value_heads as u32;
    let kd = cfg.linear_key_head_dim as u32;
    let vd = cfg.linear_value_head_dim as u32;
    let conv_dim = n_kh * kd * 2 + nv * vd;
    let gate_act = match cfg.output_gate_act {
        GateActivation::Sigmoid => 0,
        GateActivation::Silu => 1,
    };

    let x = scratch.addr(scratch.mixed);
    let x_rot = scratch.addr(scratch.mixed_rot);
    let qkv = scratch.addr(scratch.gdn_qkv);
    let z = scratch.addr(scratch.gdn_z);
    let b_buf = scratch.addr(scratch.gdn_b);
    let a_buf = scratch.addr(scratch.gdn_a);
    let heads_out = scratch.addr(scratch.gdn_heads_out);
    let out_rot = scratch.addr(scratch.gdn_out_rot);
    let sub_out = scratch.addr(scratch.sub_out);

    if gdn.in_proj_qkv.is_fwht() || gdn.in_proj_z.is_fwht() {
        pipes.record_fwht(cmd, x, x_rot, h, batch);
        cmd.barrier_compute();
    }
    record_linear(pipes, cmd, scratch, &gdn.in_proj_b, x, b_buf, batch);
    if gdn.in_proj_b.is_fwht_w8_rc() {
        cmd.barrier_compute();
    }
    record_linear(pipes, cmd, scratch, &gdn.in_proj_a, x, a_buf, batch);
    if gdn.in_proj_a.is_fwht_w8_rc() {
        cmd.barrier_compute();
    }
    record_linear(pipes, cmd, scratch, &gdn.in_proj_qkv, if gdn.in_proj_qkv.is_fwht() { x_rot } else { x }, qkv, batch);
    if gdn.in_proj_qkv.is_fwht_w8_rc() {
        cmd.barrier_compute();
    }
    record_linear(pipes, cmd, scratch, &gdn.in_proj_z, if gdn.in_proj_z.is_fwht() { x_rot } else { x }, z, batch);
    cmd.barrier_compute();

    pipes.record_gdn_conv1d_silu(cmd, qkv, gdn.conv1d_soa.device_address, slot_ranges_addr, up.conv_addrs_addr, conv_dim, cfg.linear_conv_kernel_dim as u32, num_slots);
    cmd.barrier_compute();

    pipes.record_gdn_l2norm_qk(cmd, qkv, conv_dim, n_kh, kd, batch);
    cmd.barrier_compute();

    pipes.record_gdn_recurrence_and_norm(
        cmd,
        qkv,
        z,
        b_buf,
        a_buf,
        gdn.neg_exp_a.device_address,
        gdn.dt_bias.device_address,
        gdn.norm.device_address,
        heads_out,
        slot_ranges_addr,
        up.rec_addrs_addr,
        n_kh,
        nv,
        kd,
        vd,
        conv_dim,
        num_slots,
        gate_act,
        cfg.rms_norm_eps,
    );
    cmd.barrier_compute();

    let out_in = if gdn.out_proj.is_fwht() {
        pipes.record_fwht(cmd, heads_out, out_rot, nv * vd, batch);
        cmd.barrier_compute();
        out_rot
    } else {
        heads_out
    };
    record_linear(pipes, cmd, scratch, &gdn.out_proj, out_in, sub_out, batch);
    cmd.barrier_compute();
}

#[allow(clippy::too_many_arguments)]
fn record_qsa(
    pipes: &VulkanPipelines,
    cmd: &mut CmdRecorder,
    scratch: &GpuScratch,
    cfg: &Qwen4Config,
    rope_inv_freq_addr: u64,
    qsa: &super::weights::GpuQsaWeights,
    up: &QsaLayerUpload,
    slot_ranges_addr: u64,
    token_pos_addr: u64,
    token_slot_addr: u64,
    batch: u32,
    num_slots: u32,
) {
    let h = cfg.hidden_size as u32;
    let n_q = cfg.num_attention_heads as u32;
    let n_kv = cfg.num_key_value_heads as u32;
    let hd = cfg.head_dim as u32;
    let i_nq = cfg.indexer_n_heads as u32;
    let i_hd = cfg.indexer_head_dim as u32;
    let compress_ratio = cfg.indexer_compress_ratio as u32;
    let group_budget = (cfg.indexer_budget / cfg.indexer_compress_ratio) as u32;
    let rope_half = cfg.rotary_dim() / 2;

    let x = scratch.addr(scratch.mixed);
    let x_rot = scratch.addr(scratch.mixed_rot);
    let qg = scratch.addr(scratch.qsa_qg);
    let k = scratch.addr(scratch.qsa_k);
    let v = scratch.addr(scratch.qsa_v);
    let iqk = scratch.addr(scratch.qsa_iqk);
    let q_out = scratch.addr(scratch.qsa_q);
    let gate_out = scratch.addr(scratch.qsa_gate);
    let iq_out = scratch.addr(scratch.qsa_iq);
    let attn_out = scratch.addr(scratch.qsa_attn_out);
    let out_rot = scratch.addr(scratch.qsa_out_rot);
    let sub_out = scratch.addr(scratch.sub_out);

    if qsa.q_proj.is_fwht() || qsa.k_proj.is_fwht() || qsa.v_proj.is_fwht() {
        pipes.record_fwht(cmd, x, x_rot, h, batch);
        cmd.barrier_compute();
    }
    record_linear(pipes, cmd, scratch, &qsa.index_qk_proj, x, iqk, batch);
    if qsa.index_qk_proj.is_fwht_w8_rc() {
        cmd.barrier_compute();
    }
    let q_in = if qsa.q_proj.is_fwht() { x_rot } else { x };
    let k_in = if qsa.k_proj.is_fwht() { x_rot } else { x };
    let v_in = if qsa.v_proj.is_fwht() { x_rot } else { x };
    record_linear(pipes, cmd, scratch, &qsa.q_proj, q_in, qg, batch);
    if qsa.q_proj.is_fwht_w8_rc() {
        cmd.barrier_compute();
    }
    record_linear(pipes, cmd, scratch, &qsa.k_proj, k_in, k, batch);
    if qsa.k_proj.is_fwht_w8_rc() {
        cmd.barrier_compute();
    }
    record_linear(pipes, cmd, scratch, &qsa.v_proj, v_in, v, batch);
    cmd.barrier_compute();

    pipes.record_qsa_prep_qkv(
        cmd,
        qg,
        k,
        v,
        iqk,
        qsa.q_norm.device_address,
        qsa.k_norm.device_address,
        qsa.index_q_norm.device_address,
        rope_inv_freq_addr,
        token_pos_addr,
        token_slot_addr,
        up.slot_k_pt_addrs_addr,
        up.slot_v_pt_addrs_addr,
        q_out,
        gate_out,
        iq_out,
        up.meta_addr,
        n_q + 2 * n_kv + i_nq,
        batch,
    );
    pipes.record_qsa_indexer_update(
        cmd,
        iqk,
        qsa.index_k_norm.device_address,
        rope_inv_freq_addr,
        slot_ranges_addr,
        up.slot_meta_addr,
        up.slot_tail_addrs_addr,
        up.slot_comp_addrs_addr,
        i_nq,
        i_hd,
        compress_ratio,
        rope_half as u32,
        num_slots,
        cfg.rms_norm_eps,
    );
    cmd.barrier_compute();

    let sel_groups = scratch.addr(scratch.qsa_sel_groups);
    if up.any_sparse {
        let scores = scratch.addr(scratch.qsa_scores);
        let max_g = scratch.max_groups_cap as u32;
        pipes.record_qsa_indexer_score(
            cmd,
            iq_out,
            token_slot_addr,
            token_pos_addr,
            up.slot_comp_addrs_addr,
            scores,
            i_nq,
            i_hd,
            compress_ratio,
            group_budget,
            max_g,
            batch,
        );
        cmd.barrier_compute();
        pipes.record_qsa_indexer_topk(
            cmd,
            scores,
            token_pos_addr,
            sel_groups,
            compress_ratio,
            group_budget,
            max_g,
            batch,
        );
        cmd.barrier_compute();
    }

    pipes.record_qsa_attn(
        cmd,
        q_out,
        gate_out,
        sel_groups,
        token_pos_addr,
        token_slot_addr,
        up.slot_k_pt_addrs_addr,
        up.slot_v_pt_addrs_addr,
        attn_out,
        n_q,
        n_kv,
        hd,
        compress_ratio,
        group_budget,
        batch,
    );
    cmd.barrier_compute();

    let o_in = if qsa.o_proj.is_fwht() {
        pipes.record_fwht(cmd, attn_out, out_rot, n_q * hd, batch);
        cmd.barrier_compute();
        out_rot
    } else {
        attn_out
    };
    record_linear(pipes, cmd, scratch, &qsa.o_proj, o_in, sub_out, batch);
    cmd.barrier_compute();
}

#[allow(clippy::too_many_arguments)]
fn record_moe(
    pipes: &VulkanPipelines,
    cmd: &mut CmdRecorder,
    scratch: &GpuScratch,
    cfg: &Qwen4Config,
    moe: &super::weights::GpuMoeWeights,
    routing_cfg_addr: u64,
    batch: u32,
) {
    let h = cfg.hidden_size as u32;
    let i_sh = cfg.shared_expert_intermediate_size as u32;
    let i_moe = cfg.moe_intermediate_size as u32;
    let n_exp = moe.num_experts as u32;
    let k_exp = cfg.num_experts_per_tok as u32;
    let pairs = batch * k_exp;

    let x = scratch.addr(scratch.mixed);
    let x_rot = scratch.addr(scratch.mixed_rot);
    let router = scratch.addr(scratch.moe_router);
    let topk_ids = scratch.addr(scratch.moe_topk_ids);
    let topk_w = scratch.addr(scratch.moe_topk_w);
    let sh_gate = scratch.addr(scratch.moe_sh_gate);
    let sh_up = scratch.addr(scratch.moe_sh_up);
    let sh_mid = scratch.addr(scratch.moe_sh_mid);
    let sh_out = scratch.addr(scratch.moe_sh_out);
    let sh_scale = scratch.addr(scratch.moe_sh_scale);
    let exp_gu = scratch.addr(scratch.moe_exp_gu);
    let exp_dn_in = scratch.addr(scratch.moe_exp_dn_in);
    let exp_out = scratch.addr(scratch.moe_exp_out);
    let sub_out = scratch.addr(scratch.sub_out);

    let need_rot = moe.shared_gate.is_fwht()
        || moe.shared_up.is_fwht()
        || moe.experts_gate_up.is_fwht();
    if need_rot {
        pipes.record_fwht(cmd, x, x_rot, h, batch);
        cmd.barrier_compute();
    }
    record_linear(pipes, cmd, scratch, &moe.gate, x, router, batch);
    if moe.gate.is_fwht_w8_rc() {
        cmd.barrier_compute();
    }
    pipes.record_shared_expert_gate(cmd, moe.shared_expert_gate.device_address, x, sh_scale, h, batch);
    record_linear(pipes, cmd, scratch, &moe.shared_gate, if moe.shared_gate.is_fwht() { x_rot } else { x }, sh_gate, batch);
    if moe.shared_gate.is_fwht_w8_rc() {
        cmd.barrier_compute();
    }
    record_linear(pipes, cmd, scratch, &moe.shared_up, if moe.shared_up.is_fwht() { x_rot } else { x }, sh_up, batch);
    cmd.barrier_compute();

    pipes.record_moe_router_topk(cmd, router, routing_cfg_addr, topk_ids, topk_w, n_exp, k_exp, cfg.norm_topk_prob, batch);
    cmd.barrier_compute();

    let (p2s_addr, count_addr) = if batch > 1 {
        let gu_gx = pipes.expert_tile_gx(2 * i_moe, moe.experts_gate_up.is_fwht_w8_rc());
        let dn_gx = pipes.expert_tile_gx(h, moe.experts_down.is_fwht_w8_rc());
        pipes.record_moe_group_tokens(
            cmd,
            topk_ids,
            scratch.addr(scratch.sorted_tok),
            scratch.addr(scratch.sorted_exp),
            scratch.addr(scratch.pair_to_sorted),
            scratch.addr(scratch.tile_work),
            scratch.addr(scratch.total_active),
            scratch.addr(scratch.indirect_gu_off),
            scratch.addr(scratch.indirect_dn_off),
            n_exp,
            pairs,
            k_exp,
            gu_gx,
            dn_gx,
        );
        cmd.barrier_compute_and_indirect();
        (scratch.addr(scratch.pair_to_sorted), scratch.addr(scratch.total_active))
    } else {
        (0, 0)
    };

    let exp_x = if moe.experts_gate_up.is_fwht() { x_rot } else { x };
    record_expert(pipes, cmd, scratch, &moe.experts_gate_up, exp_x, exp_gu, batch, k_exp, true, scratch.indirect_gu_off);
    pipes.record_swiglu(cmd, sh_gate, sh_up, 0, sh_mid, i_sh, batch);
    cmd.barrier_compute();

    let sh_dn_in = if moe.shared_down.is_fwht() {
        pipes.record_fwht(cmd, sh_mid, sh_gate, i_sh, batch);
        sh_gate
    } else {
        sh_mid
    };
    pipes.record_swiglu(cmd, exp_gu, 0, count_addr, exp_dn_in, i_moe, pairs);
    cmd.barrier_compute();

    let dn_in = if moe.experts_down.is_fwht() {
        pipes.record_fwht(cmd, exp_dn_in, exp_gu, i_moe, pairs);
        cmd.barrier_compute();
        exp_gu
    } else {
        exp_dn_in
    };

    record_expert(pipes, cmd, scratch, &moe.experts_down, dn_in, exp_out, batch, k_exp, false, scratch.indirect_dn_off);
    if moe.experts_down.is_fwht_w8_rc() {
        cmd.barrier_compute();
    }
    record_linear(pipes, cmd, scratch, &moe.shared_down, sh_dn_in, sh_out, batch);
    cmd.barrier_compute();

    pipes.record_moe_combine(cmd, sh_out, sh_scale, exp_out, topk_w, p2s_addr, sub_out, h, k_exp, batch);
    cmd.barrier_compute();
}
