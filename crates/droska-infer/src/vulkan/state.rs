//! GPU-resident per-slot decode state, CoW paged KV caches, checkpoints, snapshots, and scratch.

use std::sync::{Arc, Mutex};

use crate::config::{LayerType, Qwen4Config};
use crate::error::InferError;
use crate::ops::QSA_KV_PAGE_TOKENS;

use super::cmd::CmdRecorder;
use super::device::VulkanContext;
use super::engine::VulkanEngine;
use super::memory::{GpuKvPage, GpuKvPagePool, OwnedGpuBuffer};

const INITIAL_PAGE_TABLE_CAP: usize = 128;
const INITIAL_COMP_K_CAP: usize = 128;
const SUBALLOC_ALIGN: u64 = 64;

#[inline]
pub(crate) fn align_up(val: u64, align: u64) -> u64 {
    let mask = align - 1;
    (val + mask) & !mask
}

/// Byte offsets of every fixed-size per-layer state buffer packed inside one slot's `OwnedGpuBuffer`.
#[derive(Clone)]
pub struct SlotFixedLayout {
    pub total_bytes: u64,
    pub ple_conv_off: Vec<Option<u64>>,
    pub gdn_conv_off: Vec<Option<u64>>,
    pub gdn_rec_off: Vec<Option<u64>>,
    pub qsa_tail_off: Vec<Option<u64>>,
}

impl SlotFixedLayout {
    pub fn from_config(cfg: &Qwen4Config) -> Self {
        let mut cursor = 0u64;
        let hc_hidden = cfg.hc_count * cfg.hidden_size;
        let ple_conv_state_len = (cfg.ple_conv_kernel_size - 1) * cfg.ngram_size;
        let key_dim = cfg.linear_num_key_heads * cfg.linear_key_head_dim;
        let val_dim = cfg.linear_num_value_heads * cfg.linear_value_head_dim;
        let conv_dim = key_dim * 2 + val_dim;
        let gdn_state_len = cfg.linear_conv_kernel_dim - 1;
        let gdn_rec_elems = cfg.linear_num_value_heads * cfg.linear_key_head_dim * cfg.linear_value_head_dim;
        let qsa_tail_elems = cfg.indexer_compress_ratio * cfg.indexer_head_dim;

        let mut ple_conv_off = Vec::with_capacity(cfg.num_hidden_layers);
        let mut gdn_conv_off = Vec::with_capacity(cfg.num_hidden_layers);
        let mut gdn_rec_off = Vec::with_capacity(cfg.num_hidden_layers);
        let mut qsa_tail_off = Vec::with_capacity(cfg.num_hidden_layers);

        for l in 0..cfg.num_hidden_layers {
            if cfg.has_ple(l) && ple_conv_state_len > 0 {
                ple_conv_off.push(Some(cursor));
                cursor = align_up(cursor + (ple_conv_state_len * hc_hidden * 4) as u64, SUBALLOC_ALIGN);
            } else {
                ple_conv_off.push(None);
            }
            match cfg.layer_types[l] {
                LayerType::LinearAttention => {
                    gdn_conv_off.push(Some(cursor));
                    cursor = align_up(cursor + (gdn_state_len * conv_dim * 4) as u64, SUBALLOC_ALIGN);
                    gdn_rec_off.push(Some(cursor));
                    cursor = align_up(cursor + (gdn_rec_elems * 4) as u64, SUBALLOC_ALIGN);
                    qsa_tail_off.push(None);
                }
                LayerType::FullAttention => {
                    gdn_conv_off.push(None);
                    gdn_rec_off.push(None);
                    qsa_tail_off.push(Some(cursor));
                    cursor = align_up(cursor + (qsa_tail_elems * 4) as u64, SUBALLOC_ALIGN);
                }
                LayerType::MlpOnly => {
                    gdn_conv_off.push(None);
                    gdn_rec_off.push(None);
                    qsa_tail_off.push(None);
                }
            }
        }
        Self {
            total_bytes: align_up(cursor.max(SUBALLOC_ALIGN), SUBALLOC_ALIGN),
            ple_conv_off,
            gdn_conv_off,
            gdn_rec_off,
            qsa_tail_off,
        }
    }
}

pub(crate) struct GpuQsaLayerState {
    pub(crate) k_pages: Vec<Arc<GpuKvPage>>,
    pub(crate) v_pages: Vec<Arc<GpuKvPage>>,
    pub(crate) k_pt_buf: OwnedGpuBuffer,
    pub(crate) v_pt_buf: OwnedGpuBuffer,
    pub(crate) pt_cap_pages: usize,
    pub(crate) pt_synced_pages: usize,
    pub(crate) comp_k_buf: OwnedGpuBuffer,
    pub(crate) comp_k_cap_groups: usize,
    pub(crate) comp_k_len_groups: usize,
    pub(crate) kv_len: usize,
    pub(crate) tail_len: usize,
    pub(crate) tail_start_pos: usize,
}

impl GpuQsaLayerState {
    fn new(ctx: &Arc<VulkanContext>, i_hd: usize) -> Result<Self, InferError> {
        let pt_bytes = (INITIAL_PAGE_TABLE_CAP * 8) as u64;
        let comp_bytes = (INITIAL_COMP_K_CAP * i_hd * 4) as u64;
        Ok(Self {
            k_pages: Vec::new(),
            v_pages: Vec::new(),
            k_pt_buf: OwnedGpuBuffer::new(ctx.clone(), pt_bytes)?,
            v_pt_buf: OwnedGpuBuffer::new(ctx.clone(), pt_bytes)?,
            pt_cap_pages: INITIAL_PAGE_TABLE_CAP,
            pt_synced_pages: 0,
            comp_k_buf: OwnedGpuBuffer::new(ctx.clone(), comp_bytes)?,
            comp_k_cap_groups: INITIAL_COMP_K_CAP,
            comp_k_len_groups: 0,
            kv_len: 0,
            tail_len: 0,
            tail_start_pos: 0,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn ensure_pages(
        &mut self,
        ctx: &Arc<VulkanContext>,
        kv_pool: &GpuKvPagePool,
        base_pos: usize,
        new_kv_len: usize,
        cmd: &mut CmdRecorder,
        retired: &mut Vec<OwnedGpuBuffer>,
        retired_pages: &mut Vec<Arc<GpuKvPage>>,
    ) -> Result<bool, InferError> {
        let needed_pages = new_kv_len.div_ceil(QSA_KV_PAGE_TOKENS);
        if new_kv_len > base_pos {
            let first_write_page = base_pos / QSA_KV_PAGE_TOKENS;
            let last_write_page = (new_kv_len - 1) / QSA_KV_PAGE_TOKENS;
            let page_bytes = kv_pool.page_bytes();
            let check_end = self.k_pages.len().min(last_write_page + 1);
            for p in first_write_page..check_end {
                if Arc::strong_count(&self.k_pages[p]) > 1 {
                    let new_k = kv_pool.alloc_page()?;
                    cmd.copy_buffer(
                        self.k_pages[p].buf.buffer,
                        self.k_pages[p].buf.offset,
                        new_k.buf.buffer,
                        new_k.buf.offset,
                        page_bytes,
                    );
                    let old_k = std::mem::replace(&mut self.k_pages[p], new_k);
                    retired_pages.push(old_k);
                    self.pt_synced_pages = self.pt_synced_pages.min(p);
                }
                if Arc::strong_count(&self.v_pages[p]) > 1 {
                    let new_v = kv_pool.alloc_page()?;
                    cmd.copy_buffer(
                        self.v_pages[p].buf.buffer,
                        self.v_pages[p].buf.offset,
                        new_v.buf.buffer,
                        new_v.buf.offset,
                        page_bytes,
                    );
                    let old_v = std::mem::replace(&mut self.v_pages[p], new_v);
                    retired_pages.push(old_v);
                    self.pt_synced_pages = self.pt_synced_pages.min(p);
                }
            }
        }
        if needed_pages > self.pt_cap_pages {
            let new_cap = needed_pages.next_power_of_two().max(self.pt_cap_pages * 2);
            let new_bytes = (new_cap * 8) as u64;
            let new_k_pt = OwnedGpuBuffer::new(ctx.clone(), new_bytes)?;
            let new_v_pt = OwnedGpuBuffer::new(ctx.clone(), new_bytes)?;
            if self.pt_synced_pages > 0 {
                let copy_bytes = (self.pt_synced_pages * 8) as u64;
                cmd.copy_buffer(self.k_pt_buf.buffer, 0, new_k_pt.buffer, 0, copy_bytes);
                cmd.copy_buffer(self.v_pt_buf.buffer, 0, new_v_pt.buffer, 0, copy_bytes);
            }
            let old_k = std::mem::replace(&mut self.k_pt_buf, new_k_pt);
            let old_v = std::mem::replace(&mut self.v_pt_buf, new_v_pt);
            retired.push(old_k);
            retired.push(old_v);
            self.pt_cap_pages = new_cap;
        }
        while self.k_pages.len() < needed_pages {
            self.k_pages.push(kv_pool.alloc_page()?);
            self.v_pages.push(kv_pool.alloc_page()?);
        }
        Ok(self.pt_synced_pages < needed_pages)
    }

    pub(crate) fn ensure_comp_k_cap(
        &mut self,
        ctx: &Arc<VulkanContext>,
        i_hd: usize,
        needed_groups: usize,
        cmd: &mut CmdRecorder,
        retired: &mut Vec<OwnedGpuBuffer>,
    ) -> Result<(), InferError> {
        if needed_groups <= self.comp_k_cap_groups {
            return Ok(());
        }
        let new_cap = needed_groups.next_power_of_two().max(self.comp_k_cap_groups * 2);
        let new_buf = OwnedGpuBuffer::new(ctx.clone(), (new_cap * i_hd * 4) as u64)?;
        if self.comp_k_len_groups > 0 {
            let copy_bytes = (self.comp_k_len_groups * i_hd * 4) as u64;
            cmd.copy_buffer(self.comp_k_buf.buffer, 0, new_buf.buffer, 0, copy_bytes);
        }
        let old = std::mem::replace(&mut self.comp_k_buf, new_buf);
        retired.push(old);
        self.comp_k_cap_groups = new_cap;
        Ok(())
    }
}

pub(crate) struct QsaCheckpointMeta {
    kv_len: usize,
    comp_k_len_groups: usize,
    tail_len: usize,
    tail_start_pos: usize,
}

/// Reusable GPU-resident checkpoint for fast lossless speculative rollback.
#[derive(Default)]
pub struct GpuCheckpoint {
    pub(crate) fixed_copy: Option<OwnedGpuBuffer>,
    pub(crate) qsa_meta: Vec<Option<QsaCheckpointMeta>>,
}

struct QsaSnapshotState {
    k_pages: Vec<Arc<GpuKvPage>>,
    v_pages: Vec<Arc<GpuKvPage>>,
    comp_k_copy: Option<OwnedGpuBuffer>,
    kv_len: usize,
    comp_k_len_groups: usize,
    tail_len: usize,
    tail_start_pos: usize,
}

/// Full GPU-resident cross-slot prefix snapshot (VRAM D2D copy + O(pages) CoW `Arc<GpuKvPage>`).
#[derive(Default)]
pub struct GpuPrefixSnapshot {
    fixed_copy: Option<OwnedGpuBuffer>,
    qsa: Vec<Option<QsaSnapshotState>>,
}

/// GPU-resident state attached to a `DecodeCache` when running on the Vulkan backend.
pub struct GpuDecodeState {
    pub(crate) engine: Arc<Mutex<VulkanEngine>>,
    pub(crate) fixed_buf: OwnedGpuBuffer,
    pub(crate) qsa_layers: Vec<Option<GpuQsaLayerState>>,
}

impl GpuDecodeState {
    pub fn new(engine_arc: Arc<Mutex<VulkanEngine>>) -> Result<Self, InferError> {
        let (ctx, layout, i_hd, n_layers, layer_types) = {
            let eng = engine_arc.lock().unwrap_or_else(|e| e.into_inner());
            (
                eng.ctx.clone(),
                eng.slot_layout.clone(),
                eng.config.indexer_head_dim,
                eng.config.num_hidden_layers,
                eng.config.layer_types.clone(),
            )
        };
        let fixed_buf = OwnedGpuBuffer::new(ctx.clone(), layout.total_bytes)?;
        let mut qsa_layers = Vec::with_capacity(n_layers);
        for &lt in &layer_types {
            if lt == LayerType::FullAttention {
                qsa_layers.push(Some(GpuQsaLayerState::new(&ctx, i_hd)?));
            } else {
                qsa_layers.push(None);
            }
        }
        {
            let mut eng = engine_arc.lock().unwrap_or_else(|e| e.into_inner());
            eng.cmd.begin()?;
            eng.cmd.fill_buffer(fixed_buf.buffer, 0, fixed_buf.size, 0);
            eng.cmd.submit_and_wait()?;
        }
        Ok(Self {
            engine: engine_arc,
            fixed_buf,
            qsa_layers,
        })
    }

    pub fn reset(&mut self) {
        let mut eng = self.engine.lock().unwrap_or_else(|e| e.into_inner());
        eng.cmd.begin().expect("cmd.begin for GPU state reset");
        eng.cmd
            .fill_buffer(self.fixed_buf.buffer, 0, self.fixed_buf.size, 0);
        eng.cmd
            .submit_and_wait()
            .expect("cmd.submit_and_wait for GPU state reset");
        for qsa in self.qsa_layers.iter_mut().flatten() {
            qsa.k_pages.clear();
            qsa.v_pages.clear();
            qsa.pt_synced_pages = 0;
            qsa.comp_k_len_groups = 0;
            qsa.kv_len = 0;
            qsa.tail_len = 0;
            qsa.tail_start_pos = 0;
        }
    }

    pub(crate) fn record_save_checkpoint(
        &self,
        ctx: &Arc<VulkanContext>,
        cmd: &mut CmdRecorder,
        out: &mut GpuCheckpoint,
    ) -> Result<(), InferError> {
        let need_new = out
            .fixed_copy
            .as_ref()
            .is_none_or(|b| b.size < self.fixed_buf.size);
        if need_new {
            out.fixed_copy = Some(OwnedGpuBuffer::new(ctx.clone(), self.fixed_buf.size)?);
        }
        let dst = out.fixed_copy.as_ref().unwrap();
        cmd.copy_buffer(self.fixed_buf.buffer, 0, dst.buffer, 0, self.fixed_buf.size);
        out.qsa_meta.clear();
        for qsa_opt in &self.qsa_layers {
            out.qsa_meta.push(qsa_opt.as_ref().map(|q| QsaCheckpointMeta {
                kv_len: q.kv_len,
                comp_k_len_groups: q.comp_k_len_groups,
                tail_len: q.tail_len,
                tail_start_pos: q.tail_start_pos,
            }));
        }
        Ok(())
    }

    pub fn save_checkpoint(&self, out: &mut GpuCheckpoint) {
        let mut eng = self.engine.lock().unwrap_or_else(|e| e.into_inner());
        let ctx = eng.ctx.clone();
        eng.cmd.begin().expect("cmd.begin save_checkpoint");
        self.record_save_checkpoint(&ctx, &mut eng.cmd, out)
            .expect("record_save_checkpoint");
        eng.cmd.submit_and_wait().expect("submit save_checkpoint");
    }

    pub(crate) fn record_restore_checkpoint(
        &mut self,
        cmd: &mut CmdRecorder,
        ckpt: &GpuCheckpoint,
    ) {
        let src = ckpt
            .fixed_copy
            .as_ref()
            .expect("GpuCheckpoint initialized before restore");
        cmd.copy_buffer(src.buffer, 0, self.fixed_buf.buffer, 0, self.fixed_buf.size);
        for (qsa_opt, meta_opt) in self.qsa_layers.iter_mut().zip(ckpt.qsa_meta.iter()) {
            if let (Some(qsa), Some(m)) = (qsa_opt.as_mut(), meta_opt.as_ref()) {
                qsa.kv_len = m.kv_len;
                qsa.comp_k_len_groups = m.comp_k_len_groups;
                qsa.tail_len = m.tail_len;
                qsa.tail_start_pos = m.tail_start_pos;
            }
        }
    }

    pub fn restore_checkpoint(&mut self, ckpt: &GpuCheckpoint) {
        let engine = self.engine.clone();
        let mut eng = engine.lock().unwrap_or_else(|e| e.into_inner());
        eng.cmd.begin().expect("cmd.begin restore_checkpoint");
        self.record_restore_checkpoint(&mut eng.cmd, ckpt);
        eng.cmd
            .submit_and_wait()
            .expect("submit restore_checkpoint");
    }

    pub fn save_full_snapshot(&self, out: &mut GpuPrefixSnapshot) {
        let mut eng = self.engine.lock().unwrap_or_else(|e| e.into_inner());
        let ctx = eng.ctx.clone();
        let i_hd = eng.config.indexer_head_dim;

        let need_new = out
            .fixed_copy
            .as_ref()
            .is_none_or(|b| b.size < self.fixed_buf.size);
        if need_new {
            out.fixed_copy =
                Some(OwnedGpuBuffer::new(ctx.clone(), self.fixed_buf.size).expect("alloc snap fixed"));
        }

        eng.cmd.begin().expect("cmd.begin save_full_snapshot");
        let dst = out.fixed_copy.as_ref().unwrap();
        eng.cmd
            .copy_buffer(self.fixed_buf.buffer, 0, dst.buffer, 0, self.fixed_buf.size);

        out.qsa.resize_with(self.qsa_layers.len(), || None);
        for (dst_opt, src_opt) in out.qsa.iter_mut().zip(self.qsa_layers.iter()) {
            let Some(qsa) = src_opt.as_ref() else {
                *dst_opt = None;
                continue;
            };
            let active_pages = qsa.kv_len.div_ceil(QSA_KV_PAGE_TOKENS);
            let comp_bytes = (qsa.comp_k_len_groups * i_hd * 4) as u64;
            let entry = dst_opt.get_or_insert_with(|| QsaSnapshotState {
                k_pages: Vec::new(),
                v_pages: Vec::new(),
                comp_k_copy: None,
                kv_len: 0,
                comp_k_len_groups: 0,
                tail_len: 0,
                tail_start_pos: 0,
            });
            entry.k_pages.clear();
            entry.k_pages.extend(qsa.k_pages[..active_pages].iter().cloned());
            entry.v_pages.clear();
            entry.v_pages.extend(qsa.v_pages[..active_pages].iter().cloned());
            if comp_bytes > 0 {
                let need_comp = entry
                    .comp_k_copy
                    .as_ref()
                    .is_none_or(|b| b.size < comp_bytes);
                if need_comp {
                    entry.comp_k_copy =
                        Some(OwnedGpuBuffer::new(ctx.clone(), comp_bytes).expect("alloc snap comp_k"));
                }
                let c_dst = entry.comp_k_copy.as_ref().unwrap();
                eng.cmd
                    .copy_buffer(qsa.comp_k_buf.buffer, 0, c_dst.buffer, 0, comp_bytes);
            }
            entry.kv_len = qsa.kv_len;
            entry.comp_k_len_groups = qsa.comp_k_len_groups;
            entry.tail_len = qsa.tail_len;
            entry.tail_start_pos = qsa.tail_start_pos;
        }
        eng.cmd
            .submit_and_wait()
            .expect("submit save_full_snapshot");
    }

    pub fn restore_full_snapshot(&mut self, snap: &GpuPrefixSnapshot) {
        let mut eng = self.engine.lock().unwrap_or_else(|e| e.into_inner());
        let ctx = eng.ctx.clone();
        let i_hd = eng.config.indexer_head_dim;
        let src_fixed = snap
            .fixed_copy
            .as_ref()
            .expect("GpuPrefixSnapshot initialized before restore");

        eng.cmd.begin().expect("cmd.begin restore_full_snapshot");
        eng.cmd
            .copy_buffer(src_fixed.buffer, 0, self.fixed_buf.buffer, 0, self.fixed_buf.size);

        let mut retired = Vec::new();
        for (dst_opt, src_opt) in self.qsa_layers.iter_mut().zip(snap.qsa.iter()) {
            let (Some(qsa), Some(s)) = (dst_opt.as_mut(), src_opt.as_ref()) else {
                continue;
            };
            let active_pages = s.kv_len.div_ceil(QSA_KV_PAGE_TOKENS);
            if active_pages > qsa.pt_cap_pages {
                let new_cap = active_pages.next_power_of_two().max(qsa.pt_cap_pages * 2);
                let new_bytes = (new_cap * 8) as u64;
                let old_k = std::mem::replace(
                    &mut qsa.k_pt_buf,
                    OwnedGpuBuffer::new(ctx.clone(), new_bytes).expect("grow k_pt"),
                );
                let old_v = std::mem::replace(
                    &mut qsa.v_pt_buf,
                    OwnedGpuBuffer::new(ctx.clone(), new_bytes).expect("grow v_pt"),
                );
                retired.push(old_k);
                retired.push(old_v);
                qsa.pt_cap_pages = new_cap;
            }
            qsa.k_pages.clear();
            qsa.k_pages.extend(s.k_pages[..active_pages].iter().cloned());
            qsa.v_pages.clear();
            qsa.v_pages.extend(s.v_pages[..active_pages].iter().cloned());
            qsa.pt_synced_pages = 0;

            if s.comp_k_len_groups > 0 {
                qsa.comp_k_len_groups = 0;
                qsa.ensure_comp_k_cap(&ctx, i_hd, s.comp_k_len_groups, &mut eng.cmd, &mut retired)
                    .expect("grow comp_k on restore");
                let c_src = s.comp_k_copy.as_ref().unwrap();
                let comp_bytes = (s.comp_k_len_groups * i_hd * 4) as u64;
                eng.cmd
                    .copy_buffer(c_src.buffer, 0, qsa.comp_k_buf.buffer, 0, comp_bytes);
            }
            qsa.kv_len = s.kv_len;
            qsa.comp_k_len_groups = s.comp_k_len_groups;
            qsa.tail_len = s.tail_len;
            qsa.tail_start_pos = s.tail_start_pos;
        }
        eng.cmd
            .submit_and_wait()
            .expect("submit restore_full_snapshot");
        drop(retired);
    }
}

/// Single reusable device-local scratch buffer partitioned at 64B alignment for up to `max_t` tokens.
pub struct GpuScratch {
    pub buf: OwnedGpuBuffer,
    pub max_t: usize,
    pub max_groups_cap: usize,

    pub h_buf: u64,
    pub h_compact: u64,
    pub hc_norm: u64,
    pub hc_norm_rot: u64,
    pub hc_down: u64,
    pub hc_down_rot: u64,
    pub hc_up: u64,
    pub hc_inject: u64,
    pub mixed: u64,
    pub mixed_rot: u64,
    pub sub_out: u64,
    pub rc_qx: u64,
    pub rc_sx: u64,
    pub ple_emb: u64,
    pub ple_key_raw: u64,
    pub ple_val: u64,
    pub ple_gated: u64,
    pub ple_conv_in: u64,
    pub gdn_qkv: u64,
    pub gdn_z: u64,
    pub gdn_b: u64,
    pub gdn_a: u64,
    pub gdn_heads_out: u64,
    pub gdn_out_rot: u64,
    pub qsa_qg: u64,
    pub qsa_q: u64,
    pub qsa_gate: u64,
    pub qsa_k: u64,
    pub qsa_v: u64,
    pub qsa_iqk: u64,
    pub qsa_iq: u64,
    pub qsa_scores: u64,
    pub qsa_sel_groups: u64,
    pub qsa_attn_out: u64,
    pub qsa_out_rot: u64,
    pub moe_router: u64,
    pub moe_topk_ids: u64,
    pub moe_topk_w: u64,
    pub moe_sh_gate: u64,
    pub moe_sh_up: u64,
    pub moe_sh_mid: u64,
    pub moe_sh_out: u64,
    pub moe_sh_scale: u64,
    pub moe_exp_gu: u64,
    pub moe_exp_dn_in: u64,
    pub moe_exp_out: u64,
    pub sorted_tok: u64,
    pub sorted_exp: u64,
    pub pair_to_sorted: u64,
    pub tile_work: u64,
    pub total_active: u64,
    pub indirect_gu_off: u64,
    pub indirect_dn_off: u64,
    pub out_hidden: u64,
    pub out_logits: u64,
}

impl GpuScratch {
    pub fn new(
        ctx: Arc<VulkanContext>,
        cfg: &Qwen4Config,
        max_t: usize,
        max_groups_cap: usize,
    ) -> Result<Self, InferError> {
        let h = cfg.hidden_size;
        let hc_c = cfg.hc_count;
        let hc_h = hc_c * h;
        let lr = cfg.hc_lowrank;
        let key_dim = cfg.linear_num_key_heads * cfg.linear_key_head_dim;
        let val_dim = cfg.linear_num_value_heads * cfg.linear_value_head_dim;
        let conv_dim = key_dim * 2 + val_dim;
        let nv = cfg.linear_num_value_heads;
        let o_in = cfg.num_attention_heads * cfg.head_dim;
        let kv_out = cfg.num_key_value_heads * cfg.head_dim;
        let i_nq = cfg.indexer_n_heads;
        let i_hd = cfg.indexer_head_dim;
        let i_qk_out = (i_nq + cfg.indexer_kv_heads) * i_hd;
        let group_budget = cfg.indexer_budget / cfg.indexer_compress_ratio;
        let max_exp = cfg.max_experts();
        let k_exp = cfg.num_experts_per_tok;
        let i_moe = cfg.moe_intermediate_size;
        let i_sh = cfg.shared_expert_intermediate_size;
        let pairs = max_t * k_exp;
        let rc_max_k = hc_h.max(h).max(val_dim).max(o_in).max(i_sh).max(i_moe);
        let rc_max_rows = pairs.max(max_t);

        let mut cursor = 0u64;
        let mut take = |bytes: usize| -> u64 {
            let off = cursor;
            cursor = align_up(cursor + (bytes as u64).max(SUBALLOC_ALIGN), SUBALLOC_ALIGN);
            off
        };

        let h_buf = take(max_t * hc_h * 4);
        let h_compact = take(max_t * hc_h * 4);
        let hc_norm = take(max_t * hc_h * 4);
        let hc_norm_rot = take(max_t * hc_h * 4);
        let hc_down = take(max_t * lr * 4);
        let hc_down_rot = take(max_t * lr * 4);
        let hc_up = take(max_t * hc_h * 4);
        let hc_inject = take(max_t * hc_c * 4);
        let mixed = take(max_t * h * 4);
        let mixed_rot = take(max_t * h * 4);
        let sub_out = take(max_t * h * 4);
        let rc_qx = take(rc_max_rows * rc_max_k);
        let rc_sx = take(rc_max_rows * 4);
        let ple_emb = take(max_t * cfg.ple_embed_dim * 4);
        let ple_key_raw = take(max_t * hc_h * 4);
        let ple_val = take(max_t * h * 4);
        let ple_gated = take(max_t * hc_h * 4);
        let ple_conv_in = take(max_t * hc_h * 4);
        let gdn_qkv = take(max_t * conv_dim * 4);
        let gdn_z = take(max_t * val_dim * 4);
        let gdn_b = take(max_t * nv * 4);
        let gdn_a = take(max_t * nv * 4);
        let gdn_heads_out = take(max_t * val_dim * 4);
        let gdn_out_rot = take(max_t * val_dim * 4);
        let qsa_qg = take(max_t * o_in * 2 * 4);
        let qsa_q = take(max_t * o_in * 4);
        let qsa_gate = take(max_t * o_in * 4);
        let qsa_k = take(max_t * kv_out * 4);
        let qsa_v = take(max_t * kv_out * 4);
        let qsa_iqk = take(max_t * i_qk_out * 4);
        let qsa_iq = take(max_t * i_nq * i_hd * 4);
        let qsa_scores = take(max_t * max_groups_cap.max(1) * 4);
        let qsa_sel_groups = take(max_t * group_budget.max(1) * 4);
        let qsa_attn_out = take(max_t * o_in * 4);
        let qsa_out_rot = take(max_t * o_in * 4);
        let moe_router = take(max_t * max_exp * 4);
        let moe_topk_ids = take(pairs * 4);
        let moe_topk_w = take(pairs * 4);
        let moe_sh_gate = take(max_t * i_sh * 4);
        let moe_sh_up = take(max_t * i_sh * 4);
        let moe_sh_mid = take(max_t * i_sh * 4);
        let moe_sh_out = take(max_t * h * 4);
        let moe_sh_scale = take(max_t * 4);
        let moe_exp_gu = take(pairs * 2 * i_moe * 4);
        let moe_exp_dn_in = take(pairs * i_moe * 4);
        let moe_exp_out = take(pairs * h * 4);
        let sorted_tok = take(pairs * 4);
        let sorted_exp = take(pairs * 4);
        let pair_to_sorted = take(pairs * 4);
        let max_tiles = pairs + max_exp;
        let tile_work = take(max_tiles * 12);
        let total_active = take(16);
        let indirect_gu_off = take(16);
        let indirect_dn_off = take(16);
        let out_hidden = take(max_t * h * 4);
        let out_logits = take(max_t * cfg.lm_head_vocab_size * 4);

        let buf = OwnedGpuBuffer::new(ctx, cursor)?;
        Ok(Self {
            buf,
            max_t,
            max_groups_cap,
            h_buf,
            h_compact,
            hc_norm,
            hc_norm_rot,
            hc_down,
            hc_down_rot,
            hc_up,
            hc_inject,
            mixed,
            mixed_rot,
            sub_out,
            rc_qx,
            rc_sx,
            ple_emb,
            ple_key_raw,
            ple_val,
            ple_gated,
            ple_conv_in,
            gdn_qkv,
            gdn_z,
            gdn_b,
            gdn_a,
            gdn_heads_out,
            gdn_out_rot,
            qsa_qg,
            qsa_q,
            qsa_gate,
            qsa_k,
            qsa_v,
            qsa_iqk,
            qsa_iq,
            qsa_scores,
            qsa_sel_groups,
            qsa_attn_out,
            qsa_out_rot,
            moe_router,
            moe_topk_ids,
            moe_topk_w,
            moe_sh_gate,
            moe_sh_up,
            moe_sh_mid,
            moe_sh_out,
            moe_sh_scale,
            moe_exp_gu,
            moe_exp_dn_in,
            moe_exp_out,
            sorted_tok,
            sorted_exp,
            pair_to_sorted,
            tile_work,
            total_active,
            indirect_gu_off,
            indirect_dn_off,
            out_hidden,
            out_logits,
        })
    }

    #[inline]
    pub fn addr(&self, off: u64) -> u64 {
        self.buf.device_address + off
    }
}
