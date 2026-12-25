//! Single-sequence, fp32 text decoder for the MLX Mistral Large 5 Nano layout.
//! Packed projections and residuals: https://github.com/jundot/omlx/pull/6567
//! Recurrence and routing: https://github.com/huggingface/transformers/pull/52217
//! Only the causal text trunk is evaluated, not the MTP draft or vision heads.

use crate::checkpoint::Checkpoint;
use crate::experts::MAX_RESIDENT_EXPERTS;
use crate::linear::{NativeProjection, Packed, prefill::PrefillMoeTile};
use crate::metal_error;
use safetensors::Dtype;
use serde_json::Value;
use std::borrow::Cow;
use std::ffi::{c_char, c_void};
use std::ptr;
use std::rc::Rc;

const MODEL: &str = "language_model.model";
const M5_BATCH_TOKENS: usize = 16;
const M5_PREFILL_OUTER_MAX: usize = 4608;
const M5_PREFILL_MAX_SLOTS: usize = 8192;
const M5_DEFAULT_PREFILL_MIN: usize = 32;

fn m5_prefill_min_tokens() -> usize {
    static MIN_TOK: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *MIN_TOK.get_or_init(|| {
        std::env::var("EMLX_M5_PREFILL_MIN")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(M5_DEFAULT_PREFILL_MIN)
    })
}

#[derive(Clone)]
struct Config {
    hidden: usize,
    streams: usize,
    max_forget: f32,
    eps: f32,
    index_topk: usize,
    heads: usize,
    dim: usize,
    linear_heads: usize,
    dk: usize,
    dv: usize,
    steps: usize,
    kernel: usize,
    clamp: f32,
    experts: usize,
    top_k: usize,
    latent: usize,
    scale: f32,
    dense_inter: Option<usize>,
    moe_inter: Option<usize>,
    idx_heads: Option<usize>,
    idx_dim: Option<usize>,
    idx_eps: f32,
}

impl Config {
    fn parse(t: &Value) -> Result<Self, String> {
        // Bound dimensions before using products as offsets or allocation sizes.
        let size = |name: &str| {
            t[name]
                .as_u64()
                .filter(|v| (1..=1_048_576).contains(v))
                .map(|v| v as usize)
                .ok_or_else(|| format!("invalid {name}: {}", t[name]))
        };
        let positive = |name: &str| {
            t[name]
                .as_f64()
                .map(|v| v as f32)
                .filter(|v| v.is_finite() && *v > 0.)
                .ok_or_else(|| format!("invalid {name}: {}", t[name]))
        };
        if t["model_type"] != "mistral_large5"
            || t["tie_word_embeddings"] != false
            || t["num_key_value_heads"] != 1
            || t["head_dim"] != t["v_head_dim"]
            || t["linear_num_key_heads"] != t["linear_num_value_heads"]
            || !t["linear_decay_lower_bound"].is_null()
        {
            return Err("unsupported Mistral Large 5 embedding or attention configuration".into());
        }
        if t["scoring_func"] != "sigmoid"
            || t["router_bias_space"] != "score"
            || t["norm_topk_prob"] != true
            || t["use_load_balancing_bias"] != true
            || t["n_shared_experts"] != 1
        {
            return Err("unsupported Mistral Large 5 MoE configuration".into());
        }
        let cfg = Self {
            hidden: size("hidden_size")?,
            streams: size("num_residual_streams")?,
            max_forget: positive("wide_residual_max_forget")?,
            eps: positive("rms_norm_eps")?,
            index_topk: size("index_topk")?,
            heads: size("num_attention_heads")?,
            dim: size("head_dim")?,
            linear_heads: size("linear_num_key_heads")?,
            dk: size("linear_key_head_dim")?,
            dv: size("linear_value_head_dim")?,
            steps: size("linear_num_householder")?,
            kernel: size("linear_conv_kernel_dim")?,
            clamp: positive("activation_tanh_clamp_scale")?,
            experts: size("n_routed_experts")?,
            top_k: size("num_experts_per_tok")?,
            latent: size("moe_latent_size")?,
            scale: positive("routed_scaling_factor")?,
            dense_inter: t["intermediate_size"].as_u64().filter(|v| (1..=1_048_576).contains(v)).map(|v| v as usize),
            moe_inter: t["moe_intermediate_size"].as_u64().filter(|v| (1..=1_048_576).contains(v)).map(|v| v as usize),
            idx_heads: t["index_n_heads"].as_u64().filter(|v| (1..=64).contains(v)).map(|v| v as usize),
            idx_dim: t["index_head_dim"].as_u64().filter(|v| (1..=1024).contains(v)).map(|v| v as usize),
            idx_eps: t["indexer_norm_eps"].as_f64().map(|v| v as f32).filter(|v| v.is_finite() && *v > 0.0).unwrap_or(1e-6),
        };
        if cfg.top_k > cfg.experts
            || cfg.max_forget > 1.
            || cfg.streams != 3
            || cfg.linear_heads * cfg.dk * cfg.dv > 4_194_304
            || cfg.channels() > 4_194_304
            || cfg.kernel > 64
        {
            return Err("unsupported Mistral Large 5 dimensions".into());
        }
        Ok(cfg)
    }

    fn channels(&self) -> usize {
        self.linear_heads * (self.dk + self.steps * (self.dk + self.dv))
    }
}

enum Attention {
    Full(Kv),
    Linear(Gdp),
}

enum Ffn {
    None,
    Dense,
    Moe,
}

struct Layer {
    attention: Attention,
    ffn: Ffn,
}

enum Engine {
    Gpu(Box<GpuMistral5>),
    Cpu(Vec<Layer>),
}

struct Mistral5MtpSnap {
    committed_pos: usize,
    last_target_h: Option<Vec<f32>>,
    pending_tokens: Vec<u32>,
    pending_hiddens: Vec<f32>,
}

pub(crate) struct Mistral5PromptSnap {
    pub(crate) pos: usize,
    gdp_bufs: Option<crate::linear::BufferSnapshot>,
    mtp: Option<Mistral5MtpSnap>,
}

pub(crate) struct Mistral5 {
    cfg: Config,
    engine: Engine,
}

fn check_position(position: usize, index_topk: usize) -> Result<(), String> {
    // At most index_topk valid keys: the indexer cannot mask any of them.
    if position >= index_topk {
        return Err(format!(
            "Mistral Large 5 sparse indexer unsupported beyond {index_topk} tokens"
        ));
    }
    Ok(())
}

impl Mistral5 {
    pub(crate) fn new(c: &Checkpoint) -> Result<Self, String> {
        let t = c.text();
        let cfg = Config::parse(t)?;
        let types = t["layer_types"].as_array().ok_or("missing layer_types")?;
        let ffn_types = t["ffn_layer_types"].as_array().ok_or("missing ffn_layer_types")?;
        if types.is_empty()
            || t["num_hidden_layers"] != types.len()
            || ffn_types.len() != types.len()
        {
            return Err("inconsistent Mistral Large 5 layer counts".into());
        }
        if let Some(gpu) = GpuMistral5::try_new(c, &cfg, types, ffn_types)? {
            return Ok(Self { cfg, engine: Engine::Gpu(Box::new(gpu)) });
        }
        let mut layers = Vec::new();
        for (i, kind) in types.iter().enumerate() {
            let attention = match kind.as_str() {
                Some("linear_attention") => {
                    let name = format!("{MODEL}.layers.{i}.self_attn");
                    Attention::Linear(Gdp::new(c, &cfg, &name)?)
                }
                Some("full_attention") => Attention::Full(Kv::default()),
                _ => return Err(format!("unsupported attention {kind} in layer {i}")),
            };
            let ffn = match ffn_types[i].as_str() {
                Some("none") => Ffn::None,
                Some("dense") => Ffn::Dense,
                Some("moe") => Ffn::Moe,
                _ => return Err(format!("unsupported FFN in layer {i}")),
            };
            layers.push(Layer { attention, ffn });
        }
        Ok(Self { cfg, engine: Engine::Cpu(layers) })
    }

    pub(crate) fn can_verify(&self) -> bool {
        match &self.engine {
            Engine::Gpu(gpu) => gpu.lm_head_id.is_some(),
            Engine::Cpu(_) => false,
        }
    }

    pub(crate) fn snapshot_prompt(&self, c: &Checkpoint, pos: usize) -> Option<Mistral5PromptSnap> {
        let Engine::Gpu(gpu) = &self.engine else { return None };
        if gpu.pending_gdp_restore.is_some() {
            return None;
        }
        let bufs: Vec<*mut c_void> = gpu
            .layers
            .iter()
            .filter(|l| l.attn_kind == 0)
            .map(|l| l.state_buf)
            .collect();
        let gdp_bufs = if bufs.is_empty() {
            None
        } else {
            let gpu_lin = c.gpu().ok()?;
            Some(gpu_lin.clone_buffers(&bufs)?)
        };
        let mtp = gpu.mtp.as_ref().map(|m| Mistral5MtpSnap {
            committed_pos: m.committed_pos,
            last_target_h: m.last_target_h.clone(),
            pending_tokens: m.pending_tokens.clone(),
            pending_hiddens: m.pending_hiddens.clone(),
        });
        Some(Mistral5PromptSnap { pos, gdp_bufs, mtp })
    }

    pub(crate) fn restore_prompt_snapshot(&mut self, c: &Checkpoint, snap: &Mistral5PromptSnap) -> bool {
        let Engine::Gpu(gpu) = &mut self.engine else { return false };
        if let Some(gdp_snap) = &snap.gdp_bufs {
            let bufs: Vec<*mut c_void> = gpu
                .layers
                .iter()
                .filter(|l| l.attn_kind == 0)
                .map(|l| l.state_buf)
                .collect();
            let Ok(gpu_lin) = c.gpu() else { return false };
            if !gpu_lin.restore_buffers(gdp_snap, &bufs) {
                return false;
            }
        }
        gpu.pending_gdp_restore = None;
        if let (Some(m), Some(ms)) = (&mut gpu.mtp, &snap.mtp) {
            m.committed_pos = ms.committed_pos;
            m.last_target_h = ms.last_target_h.clone();
            m.pending_tokens = ms.pending_tokens.clone();
            m.pending_hiddens = ms.pending_hiddens.clone();
        }
        true
    }

    pub(crate) fn has_mtp(&self) -> bool {
        match &self.engine {
            Engine::Gpu(gpu) => gpu.mtp.is_some(),
            Engine::Cpu(_) => false,
        }
    }

    pub(crate) fn enable_mtp(&mut self) {
        if let Engine::Gpu(gpu) = &mut self.engine {
            if let Some(mtp) = &mut gpu.mtp {
                mtp.active = true;
            }
        }
    }

    pub(crate) fn propose_mtp(
        &mut self,
        c: &Checkpoint,
        anchor_token: u32,
        max_drafts: usize,
    ) -> Result<Vec<u32>, String> {
        match &mut self.engine {
            Engine::Gpu(gpu) => gpu.propose_mtp(c, &self.cfg, anchor_token, max_drafts),
            Engine::Cpu(_) => Ok(Vec::new()),
        }
    }

    pub(crate) fn propose_mtp_batch(
        c: &Checkpoint,
        rows: &mut [(&mut Self, u32, usize)],
    ) -> Vec<Result<Vec<u32>, String>> {
        if rows.len() <= 1 || std::env::var_os("EMLX_M5_NO_MTP_CHAIN").is_some() {
            return rows.iter_mut().map(|(m, anchor, cap)| m.propose_mtp(c, *anchor, *cap)).collect();
        }
        let cfg = rows[0].0.cfg.clone();
        let mmap_embed = match c.q8_affine_mmap_ptrs("language_model.model.embed_tokens") {
            Ok(Some((ptrs, vocab, cols))) if cols == cfg.hidden => Some((ptrs, vocab)),
            Ok(_) => None,
            Err(e) => return (0..rows.len()).map(|_| Err(e.clone())).collect(),
        };
        let Some((embed_ptrs, embed_vocab)) = mmap_embed else {
            return rows.iter_mut().map(|(m, anchor, cap)| m.propose_mtp(c, *anchor, *cap)).collect();
        };
        let mut results = Vec::with_capacity(rows.len());
        let mut rem = rows;
        while !rem.is_empty() {
            // Prepare each candidate sequence's pending tokens and pack up to 8 sequences
            // whose combined step-0 tokens fit within M5_BATCH_TOKENS (16).
            let mut take = 0usize;
            let mut tok_sum = 0usize;
            for (m, _, cap) in rem.iter() {
                if *cap == 0 || *cap > 8 {
                    break;
                }
                let Engine::Gpu(gpu) = &m.engine else { break };
                let Some(mtp) = gpu.mtp.as_ref() else { break };
                if !mtp.active || mtp.last_target_h.is_none() {
                    break;
                }
                let est = if mtp.pending_tokens.len() >= 2 { 1 } else { mtp.pending_tokens.len() + 1 };
                if take > 0 && (take >= 8 || tok_sum + est > M5_BATCH_TOKENS) {
                    break;
                }
                take += 1;
                tok_sum += est;
            }
            if take <= 1 {
                let (first, rest) = rem.split_first_mut().unwrap();
                results.push(first.0.propose_mtp(c, first.1, first.2));
                rem = rest;
                continue;
            }
            let (chunk, rest) = rem.split_at_mut(take);
            let mut gpus: Vec<(&mut GpuMistral5, u32, usize)> = chunk
                .iter_mut()
                .map(|(m, anchor, cap)| {
                    let Engine::Gpu(gpu) = &mut m.engine else { unreachable!() };
                    (gpu.as_mut(), *anchor, *cap)
                })
                .collect();
            match GpuMistral5::propose_mtp_batch(c, &cfg, &mut gpus, embed_ptrs, embed_vocab) {
                Ok(batch_drafts) => {
                    for d in batch_drafts {
                        results.push(Ok(d));
                    }
                }
                Err(err) => {
                    for _ in 0..take {
                        results.push(Err(err.clone()));
                    }
                }
            }
            rem = rest;
        }
        results
    }

    pub(crate) fn verify_greedy_mtp(
        &mut self,
        c: &Checkpoint,
        tokens: &[u32],
        start_pos: usize,
    ) -> Result<(Vec<u32>, usize), String> {
        match &mut self.engine {
            Engine::Gpu(gpu) => gpu.verify_greedy_mtp(c, &self.cfg, tokens, start_pos),
            Engine::Cpu(_) => Err("Mistral 5 verification requires GPU-resident execution".into()),
        }
    }

    pub(crate) fn verify_greedy_mtp_batch(
        c: &Checkpoint,
        rows: &mut [(&mut Self, &[u32], usize)],
    ) -> Vec<Result<(Vec<u32>, usize), String>> {
        let mut results = Vec::with_capacity(rows.len());
        let mut rem = rows;
        while !rem.is_empty() {
            // Pack up to 8 GPU sequences with total tokens <= M5_BATCH_TOKENS (16).
            let mut take = 0usize;
            let mut tok_sum = 0usize;
            for (m, toks, _) in rem.iter() {
                let Engine::Gpu(gpu) = &m.engine else { break };
                if toks.len() < 2 || toks.len() > gpu.max_tile {
                    break;
                }
                if take > 0 && (take >= 8 || tok_sum + toks.len() > M5_BATCH_TOKENS) {
                    break;
                }
                tok_sum += toks.len();
                take += 1;
            }
            if take <= 1 {
                let (head, tail) = rem.split_at_mut(1);
                let (m, toks, start_pos) = &mut head[0];
                results.push(m.verify_greedy_mtp(c, toks, *start_pos));
                rem = tail;
                continue;
            }
            let (batch, tail) = rem.split_at_mut(take);
            rem = tail;
            let cfg = batch[0].0.cfg.clone();
            let hidden = cfg.hidden;
            let mut gpu_rows: Vec<(&mut GpuMistral5, &[u32], usize)> =
                Vec::with_capacity(batch.len());
            for (m, toks, start_pos) in batch.iter_mut() {
                let Engine::Gpu(gpu) = &mut m.engine else { unreachable!() };
                gpu_rows.push((gpu, *toks, *start_pos));
            }
            match GpuMistral5::forward_batch_ext(c, &cfg, &mut gpu_rows, true, true, true) {
                Ok((final_buf, greedy_ids, true)) => {
                    let mut tok_off = 0usize;
                    for (gpu, toks, _) in gpu_rows {
                        let count = toks.len();
                        let seq_greedy = &greedy_ids[tok_off..tok_off + count];
                        let accepted = seq_greedy
                            .iter()
                            .zip(&toks[1..])
                            .take_while(|(a, b)| a == b)
                            .count();
                        let keep = accepted + 1;
                        let ids = seq_greedy[..keep].to_vec();
                        if keep < count {
                            gpu.pending_gdp_restore = Some(keep);
                        }
                        if let Some(mtp) = &mut gpu.mtp {
                            if mtp.active {
                                if let Some(prev_h) = mtp.last_target_h.take() {
                                    mtp.pending_tokens.push(toks[0]);
                                    mtp.pending_hiddens.extend_from_slice(&prev_h);
                                }
                                for i in 1..keep {
                                    let h_off = (tok_off + i - 1) * hidden;
                                    mtp.pending_tokens.push(toks[i]);
                                    mtp.pending_hiddens.extend_from_slice(&final_buf[h_off..h_off + hidden]);
                                }
                                let last_off = (tok_off + keep - 1) * hidden;
                                mtp.last_target_h = Some(final_buf[last_off..last_off + hidden].to_vec());
                            }
                        }
                        tok_off += count;
                        results.push(Ok((ids, 0)));
                    }
                }
                _ => {
                    // Bad speculative suffix in one or more sequences: restore each sequence's
                    // pre-window GDP snapshot 0 and retry individually so healthy peers are unaffected.
                    for (gpu, toks, start_pos) in gpu_rows {
                        let all_snapped = gpu.layers.iter()
                            .filter(|l| l.attn_kind == 0)
                            .all(|l| !l.snap_buf.is_null() && !l.state_buf.is_null());
                        if all_snapped {
                            gpu.pending_gdp_restore = Some(0);
                            results.push(gpu.verify_greedy_mtp(c, &cfg, toks, start_pos));
                        } else {
                            results.push(Err("Mistral 5 batched verification failed before GDP snapshot".into()));
                        }
                    }
                }
            }
        }
        results
    }

    pub(crate) fn forward_chunks_batch(
        c: &Checkpoint,
        rows: &mut [(&mut Self, &[u32], usize, bool)],
    ) -> Vec<Result<(Vec<f32>, Option<u32>), String>> {
        let mut results = Vec::with_capacity(rows.len());
        let prefill_min = m5_prefill_min_tokens();
        let mut rem = rows;
        while !rem.is_empty() {
            // Pack short GPU chunks (decode tokens or short prompt tiles) up to 8 seqs / 16 tokens;
            // long prompts run solo so they hit Metal 4.1 NAX `try_prefill`.
            let mut take = 0usize;
            let mut tok_sum = 0usize;
            for (m, toks, _, _) in rem.iter() {
                let Engine::Gpu(gpu) = &m.engine else { break };
                if toks.is_empty()
                    || toks.len() > gpu.max_tile
                    || (prefill_min > 0 && toks.len() >= prefill_min)
                {
                    break;
                }
                if take > 0 && (take >= 8 || tok_sum + toks.len() > M5_BATCH_TOKENS) {
                    break;
                }
                tok_sum += toks.len();
                take += 1;
            }
            if take <= 1 {
                let (head, tail) = rem.split_at_mut(1);
                let (m, toks, start_pos, emit_greedy) = &mut head[0];
                results.push(m.forward_chunk(c, toks, *start_pos, *emit_greedy));
                rem = tail;
                continue;
            }
            let (batch, tail) = rem.split_at_mut(take);
            rem = tail;
            let cfg = batch[0].0.cfg.clone();
            let hidden = cfg.hidden;
            let any_greedy = batch.iter().any(|(_, _, _, emit)| *emit);
            let mut gpu_rows: Vec<(&mut GpuMistral5, &[u32], usize)> =
                Vec::with_capacity(batch.len());
            let mut emit_flags: Vec<bool> = Vec::with_capacity(batch.len());
            for (m, toks, start_pos, emit) in batch.iter_mut() {
                let Engine::Gpu(gpu) = &mut m.engine else { unreachable!() };
                gpu_rows.push((gpu, *toks, *start_pos));
                emit_flags.push(*emit);
            }
            match GpuMistral5::forward_batch_ext(c, &cfg, &mut gpu_rows, true, any_greedy, false) {
                Ok((final_buf, greedy_ids, greedy_ok)) => {
                    let mut tok_off = 0usize;
                    for ((gpu, toks, _), emit) in gpu_rows.into_iter().zip(emit_flags) {
                        let count = toks.len();
                        let mtp_active = gpu.mtp.as_ref().is_some_and(|m| m.active);
                        if mtp_active {
                            if let Some(mtp) = &mut gpu.mtp {
                                if let Some(prev_h) = mtp.last_target_h.take() {
                                    mtp.pending_tokens.push(toks[0]);
                                    mtp.pending_hiddens.extend_from_slice(&prev_h);
                                }
                                for i in 0..count - 1 {
                                    let h_off = (tok_off + i) * hidden;
                                    mtp.pending_tokens.push(toks[i + 1]);
                                    mtp.pending_hiddens.extend_from_slice(&final_buf[h_off..h_off + hidden]);
                                }
                                let last_off = (tok_off + count - 1) * hidden;
                                mtp.last_target_h = Some(final_buf[last_off..last_off + hidden].to_vec());
                            }
                            if let Err(e) = gpu.flush_mtp_pending(c, &cfg, M5_BATCH_TOKENS - 1) {
                                results.push(Err(e));
                                tok_off += count;
                                continue;
                            }
                        }
                        let last_off = (tok_off + count - 1) * hidden;
                        let final_hidden = final_buf[last_off..last_off + hidden].to_vec();
                        let tok = (emit && greedy_ok).then(|| greedy_ids[tok_off + count - 1]);
                        tok_off += count;
                        results.push(Ok((final_hidden, tok)));
                    }
                }
                Err(e) => {
                    for _ in 0..gpu_rows.len() {
                        results.push(Err(e.clone()));
                    }
                }
            }
        }
        results
    }

    pub(crate) fn context_limit(&self) -> usize {
        match &self.engine {
            Engine::Gpu(gpu) if gpu.has_indexer => 131_072,
            _ => self.cfg.index_topk,
        }
    }

    pub(crate) fn check_position(&self, pos: usize) -> Result<(), String> {
        match &self.engine {
            Engine::Gpu(gpu) if gpu.has_indexer => {
                if pos >= 131_072 {
                    return Err("Mistral Large 5 context limit of 131072 reached".into());
                }
                Ok(())
            }
            _ => check_position(pos, self.cfg.index_topk),
        }
    }

    pub(crate) fn forward_chunk(
        &mut self,
        c: &Checkpoint,
        tokens: &[u32],
        start_pos: usize,
        emit_greedy: bool,
    ) -> Result<(Vec<f32>, Option<u32>), String> {
        if tokens.is_empty() {
            return Err("empty Mistral5 chunk".into());
        }
        match &mut self.engine {
            Engine::Gpu(gpu) => gpu.forward_chunk(c, &self.cfg, tokens, start_pos, emit_greedy),
            Engine::Cpu(layers) => {
                let cfg = &self.cfg;
                let mut hidden = Vec::new();
                for (offset, &token) in tokens.iter().enumerate() {
                    let embedding = c.row("language_model.model.embed_tokens", token as usize)?;
                    check_len("embed_tokens", &embedding, cfg.hidden)?;
                    let mut streams = vec![embedding; cfg.streams];
                    for (i, layer) in layers.iter_mut().enumerate() {
                        layer.forward(c, cfg, &format!("{MODEL}.layers.{i}"), &mut streams)
                            .map_err(|e| format!("position {}: {e}", start_pos + offset))?;
                    }
                    hidden = read_normed(
                        c,
                        cfg,
                        &streams,
                        "language_model.model.wide_residual_readout",
                        "language_model.model.norm",
                    )?;
                }
                Ok((hidden, None))
            }
        }
    }
}

// ---------------------------------------------------------------------------
// GPU-Resident Single-Command-Buffer Mistral 5 Execution
// ---------------------------------------------------------------------------

#[repr(C)]
#[derive(Clone, Copy)]
struct M5LayerDesc {
    attn_kind: u32,
    ffn_kind: u32,
    has_indexer: u32,
    pad0: u32,
    aux_buf: *mut c_void,
    state_buf: *mut *mut c_void,
    idx_k_buf: *mut *mut c_void,
    snap_buf: *mut *mut c_void,
    attn_read_off: u32,
    attn_write_off: u32,
    attn_ret_off: u32,
    input_norm_off: u32,
    conv_off: u32,
    a_log_off: u32,
    dt_bias_off: u32,
    o_norm_off: u32,
    idx_qnorm_w_off: u32,
    idx_qnorm_b_off: u32,
    idx_knorm_w_off: u32,
    idx_knorm_b_off: u32,
    shortcut_read_off: u32,
    shortcut_norm_off: u32,
    router_bias_off: u32,
    routed_norm_off: u32,
    ffn_read_off: u32,
    ffn_write_off: u32,
    ffn_ret_off: u32,
    post_norm_off: u32,
    attn_in_proj: NativeProjection,
    attn_beta_proj: NativeProjection,
    attn_o_proj: NativeProjection,
    idx_wq_b: NativeProjection,
    idx_wk: NativeProjection,
    idx_wproj: NativeProjection,
    ffn_w1: NativeProjection,
    ffn_w2: NativeProjection,
    moe_gate: NativeProjection,
    moe_down: NativeProjection,
    moe_up: NativeProjection,
    expert_table_buf: *mut c_void,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct M5RunConfig {
    hidden: u32,
    expert_bits: u32,
    eps: f32,
    max_forget: f32,
    clamp_scale: f32,
    routed_scale: f32,
    heads: u32,
    dim: u32,
    idx_heads: u32,
    idx_dim: u32,
    idx_topk: u32,
    idx_eps: f32,
    linear_heads: u32,
    dk: u32,
    dv: u32,
    steps: u32,
    kernel_size: u32,
    channels: u32,
    experts: u32,
    top_k: u32,
    latent: u32,
    moe_inter: u32,
    dense_inter: u32,
    base_pos: u32,
    kv_fp16: u32,
    readout_aux_buf: *mut c_void,
    readout_logit_off: u32,
    readout_norm_off: u32,
    lm_head: NativeProjection,
    do_readout: u32,
    do_greedy: u32,
    greedy_last_only: u32,
    record_gdp_snaps: u32,
    restore_gdp_snap_idx: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct M5MtpDesc {
    hidden: u32,
    heads: u32,
    dim: u32,
    idx_heads: u32,
    idx_dim: u32,
    idx_topk: u32,
    has_indexer: u32,
    eps: f32,
    idx_eps: f32,
    clamp_scale: f32,
    routed_scale: f32,
    experts: u32,
    top_k: u32,
    latent: u32,
    moe_inter: u32,
    base_pos: u32,
    kv_fp16: u32,
    do_greedy: u32,
    aux_buf: *mut c_void,
    kv_buf: *mut *mut c_void,
    idx_k_buf: *mut *mut c_void,
    norm_e_off: u32,
    norm_h_off: u32,
    input_norm_off: u32,
    shortcut_norm_off: u32,
    post_norm_off: u32,
    routed_norm_off: u32,
    out_norm_off: u32,
    router_bias_off: u32,
    idx_qnorm_w_off: u32,
    idx_qnorm_b_off: u32,
    idx_knorm_w_off: u32,
    idx_knorm_b_off: u32,
    eagle_linear: NativeProjection,
    qkv_proj: NativeProjection,
    o_proj: NativeProjection,
    idx_wq_b: NativeProjection,
    idx_wk: NativeProjection,
    idx_wproj: NativeProjection,
    moe_gate: NativeProjection,
    moe_down: NativeProjection,
    moe_up: NativeProjection,
    shared_w1: NativeProjection,
    shared_w2: NativeProjection,
    lm_head: NativeProjection,
    expert_table_buf: *mut c_void,
    embed_w_buf: *mut c_void,
    embed_w_off: usize,
    embed_s_buf: *mut c_void,
    embed_s_off: usize,
    embed_b_buf: *mut c_void,
    embed_b_off: usize,
    embed_vocab: u32,
    embed_pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct M5SeqSpan {
    tok_off: u32,
    tok_len: u32,
    base_pos: u32,
    record_gdp_snaps: u32,
    restore_gdp_snap_idx: u32,
    pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct M5MtpSeqSpan {
    tok_off: u32,
    tok_len: u32,
    base_pos: u32,
    num_steps: u32,
}

unsafe extern "C" {
    fn emlx_pool_retain(handle: *mut c_void) -> *mut c_void;
    fn emlx_pool_recycle(pool_handle: *mut c_void, memory: *mut c_void);
    fn emlx_pool_release(pool_handle: *mut c_void);
    fn emlx_mistral5_forward(
        handle: *mut c_void,
        cfg: *const M5RunConfig,
        layers: *const M5LayerDesc,
        start_layer: usize,
        layer_count: usize,
        streams_io: *mut f32,
        count: usize,
        slabs: *const *mut c_void,
        slab_count: usize,
        layer_status_out: *mut u32,
        layer_ids_out: *mut u32,
        final_hidden_out: *mut f32,
        greedy_tokens_out: *mut u32,
        error: *mut c_char,
        capacity: usize,
    ) -> bool;
    fn emlx_mistral5_forward_batch(
        handle: *mut c_void,
        cfg: *const M5RunConfig,
        layers: *const M5LayerDesc,
        start_layer: usize,
        layer_count: usize,
        seqs: *const M5SeqSpan,
        seq_count: usize,
        seq_state_bufs: *mut *mut c_void,
        seq_idx_k_bufs: *mut *mut c_void,
        seq_snap_bufs: *mut *mut c_void,
        streams_io: *mut f32,
        count: usize,
        slabs: *const *mut c_void,
        slab_count: usize,
        layer_status_out: *mut u32,
        layer_ids_out: *mut u32,
        final_hidden_out: *mut f32,
        greedy_tokens_out: *mut u32,
        error: *mut c_char,
        capacity: usize,
    ) -> bool;
    fn emlx_mistral5_mtp_step(
        handle: *mut c_void,
        m: *const M5MtpDesc,
        emb_in: *const f32,
        h_in: *const f32,
        count: usize,
        slabs: *const *mut c_void,
        slab_count: usize,
        status_out: *mut u32,
        ids_out: *mut u32,
        h_last_out: *mut f32,
        greedy_token_out: *mut u32,
        error: *mut c_char,
        capacity: usize,
    ) -> bool;
    fn emlx_mistral5_mtp_chain(
        handle: *mut c_void,
        m: *const M5MtpDesc,
        emb_in: *const f32,
        h_in: *const f32,
        step0_count: usize,
        num_steps: usize,
        slabs: *const *mut c_void,
        slab_count: usize,
        step_status_out: *mut u32,
        step_ids_out: *mut u32,
        draft_tokens_out: *mut u32,
        resume_h_out: *mut f32,
        error: *mut c_char,
        capacity: usize,
    ) -> bool;
    fn emlx_mistral5_mtp_chain_batch(
        handle: *mut c_void,
        m: *const M5MtpDesc,
        seqs: *const M5MtpSeqSpan,
        seq_count: usize,
        seq_kv_bufs: *mut *mut c_void,
        seq_idx_k_bufs: *mut *mut c_void,
        emb_in: *const f32,
        h_in: *const f32,
        step0_count: usize,
        max_steps: usize,
        slabs: *const *mut c_void,
        slab_count: usize,
        step_status_out: *mut u32,
        step_ids_out: *mut u32,
        draft_tokens_out: *mut u32,
        resume_h_out: *mut f32,
        error: *mut c_char,
        capacity: usize,
    ) -> bool;
    fn emlx_m5_prefill_supported(handle: *mut c_void) -> bool;
    fn emlx_m5_prefill_begin(
        handle: *mut c_void,
        cfg: *const M5RunConfig,
        streams_host: *const f32,
        p: usize,
        error: *mut c_char,
        capacity: usize,
    ) -> bool;
    fn emlx_m5_prefill_layer_pre(
        handle: *mut c_void,
        cfg: *const M5RunConfig,
        layer: *const M5LayerDesc,
        phase: u32,
        out_top_ids: *mut u32,
        out_top_wts: *mut f32,
        error: *mut c_char,
        capacity: usize,
    ) -> bool;
    fn emlx_m5_prefill_layer_moe(
        handle: *mut c_void,
        cfg: *const M5RunConfig,
        layer: *const M5LayerDesc,
        desc: *const M5PrefillMoeDesc,
        error: *mut c_char,
        capacity: usize,
    ) -> bool;
    fn emlx_m5_prefill_finish(
        handle: *mut c_void,
        cfg: *const M5RunConfig,
        copy_all_hiddens: bool,
        out_hiddens: *mut f32,
        do_greedy: bool,
        out_greedy: *mut u32,
        error: *mut c_char,
        capacity: usize,
    ) -> bool;
    fn emlx_m5_prefill_mtp_kv(
        handle: *mut c_void,
        m: *const M5MtpDesc,
        emb_in: *const f32,
        h_in: *const f32,
        count: usize,
        error: *mut c_char,
        capacity: usize,
    ) -> bool;
}

#[repr(C)]
struct M5PrefillMoeWave {
    tiles: *const PrefillMoeTile,
    num_tiles: u32,
    total_slots: u32,
    max_len: u32,
    pad: u32,
    sorted_tok: *const u32,
    sorted_wt: *const f32,
}

#[repr(C)]
struct M5PrefillMoeDesc {
    flags: u32,
    pad: u32,
    tok_slots: *const u32,
    expert_addrs: *const u64,
    slabs: *const *mut c_void,
    slab_count: usize,
    waves: *const M5PrefillMoeWave,
    num_waves: usize,
}

struct M5ExpertTable {
    switch_names: [String; 2],
    plane_bytes: u32,
    cached_cid: u64,
    cached_gen: [u64; 2],
    table_buf: Packed,
}

struct GpuLayer {
    attn_kind: u32,
    ffn_kind: u32,
    has_indexer: bool,
    aux_buf: Rc<Packed>,
    state_buf: *mut c_void,
    idx_k_buf: *mut c_void,
    snap_buf: *mut c_void,
    attn_read_off: u32,
    attn_write_off: u32,
    attn_ret_off: u32,
    input_norm_off: u32,
    conv_off: u32,
    a_log_off: u32,
    dt_bias_off: u32,
    o_norm_off: u32,
    idx_qnorm_w_off: u32,
    idx_qnorm_b_off: u32,
    idx_knorm_w_off: u32,
    idx_knorm_b_off: u32,
    shortcut_read_off: u32,
    shortcut_norm_off: u32,
    router_bias_off: u32,
    routed_norm_off: u32,
    ffn_read_off: u32,
    ffn_write_off: u32,
    ffn_ret_off: u32,
    post_norm_off: u32,
    attn_in_id: (usize, String),
    attn_beta_id: Option<(usize, String)>,
    attn_o_id: (usize, String),
    idx_wq_b_id: Option<(usize, String)>,
    idx_wk_id: Option<(usize, String)>,
    idx_wproj_id: Option<(usize, String)>,
    ffn_w1_id: Option<(usize, String)>,
    ffn_w2_id: Option<(usize, String)>,
    moe_gate_id: Option<(usize, String)>,
    moe_down_id: Option<(usize, String)>,
    moe_up_id: Option<(usize, String)>,
    experts: Option<M5ExpertTable>,
}

struct GpuMtp {
    aux_buf: Rc<Packed>,
    kv_buf: *mut c_void,
    idx_k_buf: *mut c_void,
    has_indexer: bool,
    norm_e_off: u32,
    norm_h_off: u32,
    input_norm_off: u32,
    shortcut_norm_off: u32,
    post_norm_off: u32,
    routed_norm_off: u32,
    out_norm_off: u32,
    router_bias_off: u32,
    idx_qnorm_w_off: u32,
    idx_qnorm_b_off: u32,
    idx_knorm_w_off: u32,
    idx_knorm_b_off: u32,
    eagle_linear_id: (usize, String),
    qkv_id: (usize, String),
    o_id: (usize, String),
    idx_wq_b_id: Option<(usize, String)>,
    idx_wk_id: Option<(usize, String)>,
    idx_wproj_id: Option<(usize, String)>,
    moe_gate_id: (usize, String),
    moe_down_id: (usize, String),
    moe_up_id: (usize, String),
    shared_w1_id: (usize, String),
    shared_w2_id: (usize, String),
    experts: M5ExpertTable,
    active: bool,
    committed_pos: usize,
    last_target_h: Option<Vec<f32>>,
    pending_tokens: Vec<u32>,
    pending_hiddens: Vec<f32>,
    emb_scratch: Vec<f32>,
    ids_scratch: Vec<u32>,
    hout_scratch: Vec<f32>,
}

struct GpuMistral5 {
    pool: *mut c_void,
    layers: Vec<GpuLayer>,
    has_indexer: bool,
    idx_heads: usize,
    idx_dim: usize,
    readout_aux: Rc<Packed>,
    readout_logit_off: u32,
    readout_norm_off: u32,
    embed_id: usize,
    lm_head_id: Option<usize>,
    dense_inter: usize,
    moe_inter: usize,
    expert_bits: u32,
    max_tile: usize,
    mtp: Option<GpuMtp>,
    pending_gdp_restore: Option<usize>,
    // Reusable scratch buffers to keep hot decode allocation-free:
    streams_buf: Vec<f32>,
    status_buf: Vec<u32>,
    ids_buf: Vec<u32>,
    final_buf: Vec<f32>,
}

impl Drop for GpuMistral5 {
    fn drop(&mut self) {
        for layer in &mut self.layers {
            if !layer.state_buf.is_null() {
                unsafe { emlx_pool_recycle(self.pool, layer.state_buf) };
                layer.state_buf = ptr::null_mut();
            }
            if !layer.idx_k_buf.is_null() {
                unsafe { emlx_pool_recycle(self.pool, layer.idx_k_buf) };
                layer.idx_k_buf = ptr::null_mut();
            }
            if !layer.snap_buf.is_null() {
                unsafe { emlx_pool_recycle(self.pool, layer.snap_buf) };
                layer.snap_buf = ptr::null_mut();
            }
        }
        if let Some(mtp) = &mut self.mtp {
            if !mtp.kv_buf.is_null() {
                unsafe { emlx_pool_recycle(self.pool, mtp.kv_buf) };
                mtp.kv_buf = ptr::null_mut();
            }
            if !mtp.idx_k_buf.is_null() {
                unsafe { emlx_pool_recycle(self.pool, mtp.idx_k_buf) };
                mtp.idx_k_buf = ptr::null_mut();
            }
        }
        if !self.pool.is_null() {
            unsafe { emlx_pool_release(self.pool) };
            self.pool = ptr::null_mut();
        }
    }
}

impl GpuMtp {
    fn try_new(
        c: &Checkpoint,
        cfg: &Config,
        idx_cfg_ok: bool,
        idx_dim: usize,
        lm_head_id: Option<usize>,
    ) -> Result<Option<Self>, String> {
        if !c.has_mistral5_mtp() || lm_head_id.is_none() {
            return Ok(None);
        }
        let mtp = "language_model.mtp";
        let l0 = "language_model.mtp.layers.0";
        let attn = format!("{l0}.self_attn");
        let mlp = format!("{l0}.mlp");
        let Some(eagle_linear_id) = check_bf16_packed(c, &format!("{mtp}.eagle_linear"))? else { return Ok(None) };
        let Some(qkv_id) = check_q8_packed(c, &format!("{attn}.qkv_proj"))? else { return Ok(None) };
        let Some(o_id) = check_q8_packed(c, &format!("{attn}.o_proj"))? else { return Ok(None) };
        let Some(moe_gate_id) = check_bf16_packed(c, &format!("{mlp}.gate"))? else { return Ok(None) };
        let Some(moe_down_id) = check_q8_packed(c, &format!("{mlp}.routed_expert_down_proj"))? else { return Ok(None) };
        let Some(moe_up_id) = check_q8_packed(c, &format!("{mlp}.routed_expert_up_proj"))? else { return Ok(None) };
        let Some(shared_w1_id) = check_q8_packed(c, &format!("{mlp}.shared_experts.w1"))? else { return Ok(None) };
        let Some(shared_w2_id) = check_q8_packed(c, &format!("{mlp}.shared_experts.w2"))? else { return Ok(None) };

        let w1_name = format!("{mlp}.switch_mlp.w1");
        let w2_name = format!("{mlp}.switch_mlp.w2");
        let (Some(pb1), Some(pb2)) = (c.mxfp4_plane_bytes(&w1_name)?, c.mxfp4_plane_bytes(&w2_name)?) else {
            return Ok(None);
        };
        if pb1 != pb2 || pb1 == 0 {
            return Ok(None);
        }

        let mut aux = Vec::new();
        let norm_e_off = push_aux(&mut aux, c, &format!("{mtp}.norm_e.weight"), cfg.hidden)?;
        let norm_h_off = push_aux(&mut aux, c, &format!("{mtp}.norm_h.weight"), cfg.hidden)?;
        let input_norm_off = push_aux(&mut aux, c, &format!("{l0}.input_layernorm.weight"), cfg.hidden)?;
        let shortcut_norm_off = push_aux(&mut aux, c, &format!("{mlp}.shortcut_norm.weight"), cfg.hidden)?;
        let post_norm_off = push_aux(&mut aux, c, &format!("{l0}.post_attention_layernorm.weight"), cfg.hidden)?;
        let routed_norm_off = push_aux(&mut aux, c, &format!("{mlp}.routed_expert_norm.weight"), cfg.latent)?;
        let out_norm_off = push_aux(&mut aux, c, &format!("{mtp}.norm.weight"), cfg.hidden)?;
        let router_bias_off = push_aux(&mut aux, c, &format!("{mlp}.router_biases"), cfg.experts)?;

        let mut has_indexer = false;
        let (mut idx_qnorm_w_off, mut idx_qnorm_b_off, mut idx_knorm_w_off, mut idx_knorm_b_off) = (0, 0, 0, 0);
        let (mut idx_wq_b_id, mut idx_wk_id, mut idx_wproj_id) = (None, None, None);
        if idx_cfg_ok {
            let ibase = format!("{attn}.indexer");
            let wq = check_q8_packed(c, &format!("{ibase}.wq_b"))?;
            let wk = check_bf16_packed(c, &format!("{ibase}.wk"))?;
            let wp = check_bf16_packed(c, &format!("{ibase}.weights_proj"))?;
            if let (Some(wq), Some(wk), Some(wp)) = (wq, wk, wp) {
                idx_qnorm_w_off = push_aux(&mut aux, c, &format!("{ibase}.q_input_norm.weight"), cfg.hidden)?;
                idx_qnorm_b_off = push_aux(&mut aux, c, &format!("{ibase}.q_input_norm.bias"), cfg.hidden)?;
                idx_knorm_w_off = push_aux(&mut aux, c, &format!("{ibase}.k_norm.weight"), idx_dim)?;
                idx_knorm_b_off = push_aux(&mut aux, c, &format!("{ibase}.k_norm.bias"), idx_dim)?;
                idx_wq_b_id = Some(wq);
                idx_wk_id = Some(wk);
                idx_wproj_id = Some(wp);
                has_indexer = true;
            }
        }

        let Some(aux_buf) = c.cached_aux_f32_buffer("m5.aux.mtp", &aux)? else {
            return Ok(None);
        };
        let gpu = c.gpu()?;
        let empty_table_bytes = MAX_RESIDENT_EXPERTS * 2 * std::mem::size_of::<u64>();
        let zeros = vec![0u8; empty_table_bytes];
        let Some(table_buf) = gpu.pack(empty_table_bytes / 4, &zeros, None, empty_table_bytes + 256) else {
            return Ok(None);
        };
        Ok(Some(Self {
            aux_buf,
            kv_buf: ptr::null_mut(),
            idx_k_buf: ptr::null_mut(),
            has_indexer,
            norm_e_off,
            norm_h_off,
            input_norm_off,
            shortcut_norm_off,
            post_norm_off,
            routed_norm_off,
            out_norm_off,
            router_bias_off,
            idx_qnorm_w_off,
            idx_qnorm_b_off,
            idx_knorm_w_off,
            idx_knorm_b_off,
            eagle_linear_id,
            qkv_id,
            o_id,
            idx_wq_b_id,
            idx_wk_id,
            idx_wproj_id,
            moe_gate_id,
            moe_down_id,
            moe_up_id,
            shared_w1_id,
            shared_w2_id,
            experts: M5ExpertTable {
                switch_names: [w1_name, w2_name],
                plane_bytes: pb1,
                cached_cid: 0,
                cached_gen: [u64::MAX, u64::MAX],
                table_buf,
            },
            active: false,
            committed_pos: 0,
            last_target_h: None,
            pending_tokens: Vec::new(),
            pending_hiddens: Vec::new(),
            emb_scratch: Vec::new(),
            ids_scratch: Vec::new(),
            hout_scratch: Vec::new(),
        }))
    }
}

fn check_q8_packed(c: &Checkpoint, base: &str) -> Result<Option<(usize, String)>, String> {
    let Some(id) = c.entry_id(&format!("{base}.weight")) else { return Ok(None) };
    let m = c.projection_matrix_by_id(id, base)?;
    let ok = m.packed.is_some()
        && m.rows % 2 == 0
        && m.width % 256 == 0
        && (m.quant.is_some()
            || m.affine.is_some_and(|a| a.bits == 8 && a.group == 64 && a.dtype == Dtype::BF16));
    Ok(ok.then(|| (id, base.to_owned())))
}

fn check_bf16_packed(c: &Checkpoint, base: &str) -> Result<Option<(usize, String)>, String> {
    let Some(id) = c.entry_id(&format!("{base}.weight")) else { return Ok(None) };
    let m = c.projection_matrix_by_id(id, base)?;
    let ok = m.packed.is_some()
        && (m.quant.is_some() || (m.affine.is_none() && m.dtype == Dtype::BF16))
        && m.width >= 512
        && m.width % 512 == 0;
    Ok(ok.then(|| (id, base.to_owned())))
}

fn push_aux(aux: &mut Vec<f32>, c: &Checkpoint, name: &str, expected: usize) -> Result<u32, String> {
    let vals = vector_cached(c, name, expected)?;
    let off = aux.len() as u32;
    aux.extend_from_slice(&vals);
    Ok(off)
}

impl GpuMistral5 {
    fn try_new(
        c: &Checkpoint,
        cfg: &Config,
        types: &[Value],
        ffn_types: &[Value],
    ) -> Result<Option<Self>, String> {
        if !c.supports_resident_projections() {
            return Ok(None);
        }
        if cfg.hidden % 4 != 0
            || cfg.hidden > 3072
            || cfg.dk != 128
            || cfg.dv != 64
            || cfg.dim != 256
            || cfg.experts > MAX_RESIDENT_EXPERTS
            || cfg.top_k == 0
            || cfg.top_k > 16
            || cfg.latent % 256 != 0
        {
            return Ok(None);
        }
        let (Some(dense_inter), Some(moe_inter)) = (cfg.dense_inter, cfg.moe_inter) else {
            return Ok(None);
        };
        if moe_inter % 256 != 0 {
            return Ok(None);
        }
        let has_moe = ffn_types.iter().any(|v| v.as_str() == Some("moe"));
        let expert_budget = c.prefill_expert_budget().unwrap_or(0);
        if has_moe && expert_budget < (64 << 20) {
            return Ok(None);
        }
        let Some(embed_id) = c.entry_id("language_model.model.embed_tokens.weight") else {
            return Ok(None);
        };
        let gpu = c.gpu()?;
        let empty_table_bytes = MAX_RESIDENT_EXPERTS * 2 * std::mem::size_of::<u64>();
        let zeros = vec![0u8; empty_table_bytes];
        let mut layers = Vec::with_capacity(types.len());
        let mut plane_bytes_seen = 0usize;
        let mut expert_bits_seen: Option<u32> = None;
        let idx_cfg_ok = cfg.idx_heads.is_some_and(|h| (1..=8).contains(&h)) && cfg.idx_dim == Some(128);
        let idx_heads = cfg.idx_heads.unwrap_or(4);
        let idx_dim = cfg.idx_dim.unwrap_or(128);
        let mut all_full_have_indexer = idx_cfg_ok;
        let mut saw_full = false;

        for (i, (kind, ffn_v)) in types.iter().zip(ffn_types).enumerate() {
            let attn_kind = match kind.as_str() {
                Some("linear_attention") => 0u32,
                Some("full_attention") => 1u32,
                _ => return Err(format!("unsupported attention {kind} in layer {i}")),
            };
            let ffn_kind = match ffn_v.as_str() {
                Some("none") => 0u32,
                Some("dense") => 1u32,
                Some("moe") => 2u32,
                _ => return Err(format!("unsupported FFN in layer {i}")),
            };
            let base = format!("{MODEL}.layers.{i}");
            let attn = format!("{base}.self_attn");
            let attn_res = format!("{base}.attention_wide_residual");
            let mlp = format!("{base}.mlp");

            let mut aux = Vec::new();
            let attn_read_off = push_aux(&mut aux, c, &format!("{attn_res}.read_logit"), cfg.streams)?;
            let attn_write_off = push_aux(&mut aux, c, &format!("{attn_res}.write_logit"), cfg.streams)?;
            let attn_ret_off = push_aux(&mut aux, c, &format!("{attn_res}.retention_logit"), cfg.streams)?;
            let input_norm_off = push_aux(&mut aux, c, &format!("{base}.input_layernorm.weight"), cfg.hidden)?;

            let mut has_indexer = false;
            let (mut idx_qnorm_w_off, mut idx_qnorm_b_off, mut idx_knorm_w_off, mut idx_knorm_b_off) = (0, 0, 0, 0);
            let (mut idx_wq_b_id, mut idx_wk_id, mut idx_wproj_id) = (None, None, None);

            let (conv_off, a_log_off, dt_bias_off, o_norm_off, attn_in_id, attn_beta_id) = if attn_kind == 0 {
                let cname = format!("{attn}.conv1d.weight");
                if c.shape(&cname)? != [cfg.channels(), cfg.kernel, 1] {
                    return Err(format!("{cname}: unexpected conv1d shape"));
                }
                let conv_vals = c.cached_values(&cname)?;
                let conv_off = aux.len() as u32;
                aux.extend_from_slice(&conv_vals);
                let a_log_off = push_aux(&mut aux, c, &format!("{attn}.A_log"), cfg.linear_heads)?;
                let dt_bias_off = push_aux(&mut aux, c, &format!("{attn}.dt_bias"), cfg.linear_heads)?;
                let o_norm_off = push_aux(&mut aux, c, &format!("{attn}.o_norm.weight"), cfg.linear_heads * cfg.dv)?;
                let Some(in_p) = check_q8_packed(c, &format!("{attn}.wqkv_gate"))? else { return Ok(None) };
                let Some(beta_p) = check_bf16_packed(c, &format!("{attn}.w_decay_beta"))? else { return Ok(None) };
                (conv_off, a_log_off, dt_bias_off, o_norm_off, in_p, Some(beta_p))
            } else {
                saw_full = true;
                let Some(in_p) = check_q8_packed(c, &format!("{attn}.qkv_proj"))? else { return Ok(None) };
                if idx_cfg_ok {
                    let ibase = format!("{attn}.indexer");
                    let wq = check_q8_packed(c, &format!("{ibase}.wq_b"))?;
                    let wk = check_bf16_packed(c, &format!("{ibase}.wk"))?;
                    let wp = check_bf16_packed(c, &format!("{ibase}.weights_proj"))?;
                    if let (Some(wq), Some(wk), Some(wp)) = (wq, wk, wp) {
                        idx_qnorm_w_off = push_aux(&mut aux, c, &format!("{ibase}.q_input_norm.weight"), cfg.hidden)?;
                        idx_qnorm_b_off = push_aux(&mut aux, c, &format!("{ibase}.q_input_norm.bias"), cfg.hidden)?;
                        idx_knorm_w_off = push_aux(&mut aux, c, &format!("{ibase}.k_norm.weight"), idx_dim)?;
                        idx_knorm_b_off = push_aux(&mut aux, c, &format!("{ibase}.k_norm.bias"), idx_dim)?;
                        idx_wq_b_id = Some(wq);
                        idx_wk_id = Some(wk);
                        idx_wproj_id = Some(wp);
                        has_indexer = true;
                    } else {
                        all_full_have_indexer = false;
                    }
                }
                (0, 0, 0, 0, in_p, None)
            };
            let Some(attn_o_id) = check_q8_packed(c, &format!("{attn}.o_proj"))? else { return Ok(None) };

            let (shortcut_read_off, shortcut_norm_off, router_bias_off, routed_norm_off,
                 moe_gate_id, moe_down_id, moe_up_id, experts) = if ffn_kind == 2 {
                let sr = push_aux(&mut aux, c, &format!("{mlp}.shortcut_wide_residual.read_logit"), cfg.streams)?;
                let sn = push_aux(&mut aux, c, &format!("{mlp}.shortcut_norm.weight"), cfg.hidden)?;
                let rb = push_aux(&mut aux, c, &format!("{mlp}.router_biases"), cfg.experts)?;
                let rn = push_aux(&mut aux, c, &format!("{mlp}.routed_expert_norm.weight"), cfg.latent)?;
                let Some(gp) = check_bf16_packed(c, &format!("{mlp}.gate"))? else { return Ok(None) };
                let Some(dp) = check_q8_packed(c, &format!("{mlp}.routed_expert_down_proj"))? else { return Ok(None) };
                let Some(up) = check_q8_packed(c, &format!("{mlp}.routed_expert_up_proj"))? else { return Ok(None) };
                let w1_name = format!("{mlp}.switch_mlp.w1");
                let w2_name = format!("{mlp}.switch_mlp.w2");
                let (Some((b1, g1, d1)), Some((b2, g2, d2))) =
                    (c.expert_affine_spec(&w1_name)?, c.expert_affine_spec(&w2_name)?)
                else {
                    return Ok(None);
                };
                if g1 != 64 || g2 != 64 || d1 != Dtype::BF16 || d2 != Dtype::BF16
                    || b1 != b2 || (b1 != 2 && b1 != 3)
                {
                    return Ok(None);
                }
                let bits = b1 as u32;
                if let Some(prev) = expert_bits_seen {
                    if prev != bits {
                        return Ok(None);
                    }
                } else {
                    expert_bits_seen = Some(bits);
                }
                let pb1 = c.expert_plane_bytes(&w1_name)?;
                let pb2 = c.expert_plane_bytes(&w2_name)?;
                if pb1 != pb2 || pb1 == 0 {
                    return Ok(None);
                }
                plane_bytes_seen = plane_bytes_seen.max(pb1 as usize);
                let Some(table_buf) = gpu.pack(empty_table_bytes / 4, &zeros, None, empty_table_bytes + 256) else {
                    return Ok(None);
                };
                (sr, sn, rb, rn, Some(gp), Some(dp), Some(up), Some(M5ExpertTable {
                    switch_names: [w1_name, w2_name],
                    plane_bytes: pb1,
                    cached_cid: 0,
                    cached_gen: [u64::MAX, u64::MAX],
                    table_buf,
                }))
            } else {
                (0, 0, 0, 0, None, None, None, None)
            };

            let (ffn_read_off, ffn_write_off, ffn_ret_off, post_norm_off, ffn_w1_id, ffn_w2_id) = if ffn_kind != 0 {
                let fres = format!("{base}.ffn_wide_residual");
                let fr = push_aux(&mut aux, c, &format!("{fres}.read_logit"), cfg.streams)?;
                let fw = push_aux(&mut aux, c, &format!("{fres}.write_logit"), cfg.streams)?;
                let ft = push_aux(&mut aux, c, &format!("{fres}.retention_logit"), cfg.streams)?;
                let pn = push_aux(&mut aux, c, &format!("{base}.post_attention_layernorm.weight"), cfg.hidden)?;
                let dense_base = if ffn_kind == 2 { format!("{mlp}.shared_experts") } else { mlp };
                let Some(w1p) = check_q8_packed(c, &format!("{dense_base}.w1"))? else { return Ok(None) };
                let Some(w2p) = check_q8_packed(c, &format!("{dense_base}.w2"))? else { return Ok(None) };
                (fr, fw, ft, pn, Some(w1p), Some(w2p))
            } else {
                (0, 0, 0, 0, None, None)
            };

            let Some(aux_buf) = c.cached_aux_f32_buffer(&format!("m5.aux.layer.{i}"), &aux)? else {
                return Ok(None);
            };
            layers.push(GpuLayer {
                attn_kind, ffn_kind, has_indexer, aux_buf, state_buf: ptr::null_mut(),
                idx_k_buf: ptr::null_mut(), snap_buf: ptr::null_mut(),
                attn_read_off, attn_write_off, attn_ret_off, input_norm_off,
                conv_off, a_log_off, dt_bias_off, o_norm_off,
                idx_qnorm_w_off, idx_qnorm_b_off, idx_knorm_w_off, idx_knorm_b_off,
                shortcut_read_off, shortcut_norm_off, router_bias_off, routed_norm_off,
                ffn_read_off, ffn_write_off, ffn_ret_off, post_norm_off,
                attn_in_id, attn_beta_id, attn_o_id,
                idx_wq_b_id, idx_wk_id, idx_wproj_id,
                ffn_w1_id, ffn_w2_id,
                moe_gate_id, moe_down_id, moe_up_id,
                experts,
            });
        }

        let mut ro_aux = Vec::new();
        let readout_logit_off = push_aux(&mut ro_aux, c, "language_model.model.wide_residual_readout.read_logit", cfg.streams)?;
        let readout_norm_off = push_aux(&mut ro_aux, c, "language_model.model.norm.weight", cfg.hidden)?;
        let Some(readout_aux) = c.cached_aux_f32_buffer("m5.aux.readout", &ro_aux)? else {
            return Ok(None);
        };
        let lm_head_id = check_q8_packed(c, "language_model.lm_head")?.map(|(id, _)| id);
        let mtp = GpuMtp::try_new(c, cfg, idx_cfg_ok, idx_dim, lm_head_id)?;

        let max_tile = if has_moe && plane_bytes_seen > 0 {
            let per_tok = cfg.top_k.saturating_mul(2).saturating_mul(plane_bytes_seen);
            if per_tok == 0 { M5_BATCH_TOKENS } else { (expert_budget / per_tok / 4).clamp(1, M5_BATCH_TOKENS) }
        } else {
            M5_BATCH_TOKENS
        };
        let pool = unsafe { emlx_pool_retain(gpu.handle_ptr()) };
        let n_layers = layers.len();
        Ok(Some(Self {
            pool,
            layers,
            has_indexer: !saw_full || all_full_have_indexer,
            idx_heads,
            idx_dim,
            readout_aux,
            readout_logit_off,
            readout_norm_off,
            embed_id,
            lm_head_id,
            dense_inter,
            moe_inter,
            expert_bits: expert_bits_seen.unwrap_or(3),
            max_tile,
            mtp,
            pending_gdp_restore: None,
            streams_buf: Vec::new(),
            status_buf: vec![0u32; n_layers],
            ids_buf: Vec::new(),
            final_buf: Vec::new(),
        }))
    }

    fn sync_expert_tables(&mut self, c: &Checkpoint, start_layer: usize) -> Result<Vec<*mut c_void>, String> {
        let Some(cache) = c.slab_expert_cache() else {
            return Err("Mistral 5 GPU execution requires an active slabbed expert cache (>= 64 MiB; lower --expert-cache-mib or free GPU memory if slab allocation failed)".into());
        };
        let cid = cache.id();
        let slabs = cache.slab_handles().to_vec();
        let gpu = c.gpu()?;
        let empty_bytes = MAX_RESIDENT_EXPERTS * 2 * std::mem::size_of::<u64>();
        for layer in &mut self.layers[start_layer..] {
            let Some(et) = &mut layer.experts else { continue };
            let cur_gen = [
                cache.key_generation(&et.switch_names[0]),
                cache.key_generation(&et.switch_names[1]),
            ];
            if et.cached_cid == cid && et.cached_gen == cur_gen {
                continue;
            }
            let mut addrs = [[0u64; 2]; MAX_RESIDENT_EXPERTS];
            if let (Some(t0), Some(t1)) = (
                cache.ready_addrs(&et.switch_names[0]),
                cache.ready_addrs(&et.switch_names[1]),
            ) {
                for id in 0..MAX_RESIDENT_EXPERTS {
                    let (a0, l0) = t0[id];
                    let (a1, l1) = t1[id];
                    if a0 != 0 && a1 != 0 && l0 == et.plane_bytes && l1 == et.plane_bytes {
                        addrs[id] = [a0, a1];
                    }
                }
            }
            // SAFETY: addrs is a contiguous array of [u64; 2].
            let raw = unsafe {
                std::slice::from_raw_parts(addrs.as_ptr().cast::<u8>(), empty_bytes)
            };
            let buf = gpu
                .pack(empty_bytes / 4, raw, None, empty_bytes + 256)
                .ok_or("failed to allocate Mistral 5 expert table buffer")?;
            et.table_buf = buf;
            et.cached_cid = cid;
            et.cached_gen = cur_gen;
        }
        Ok(slabs)
    }

    fn forward_chunk(
        &mut self,
        c: &Checkpoint,
        cfg: &Config,
        tokens: &[u32],
        start_pos: usize,
        emit_greedy: bool,
    ) -> Result<(Vec<f32>, Option<u32>), String> {
        if self.pending_gdp_restore.is_some()
            && m5_prefill_min_tokens() > 0
            && tokens.len() > m5_prefill_min_tokens()
        {
            // Flush deferred MTP GDP rollback with 1 token so the remaining suffix
            // runs through fast Metal 4.1 NAX prefill instead of decode tiles.
            let _ = self.forward_tile(c, cfg, &tokens[..1], start_pos, false, false)?;
            if let Some(res) = self.try_prefill(c, cfg, &tokens[1..], start_pos + 1, emit_greedy)? {
                return Ok(res);
            }
            return self.forward_chunk_tiled(c, cfg, &tokens[1..], start_pos + 1, emit_greedy);
        }
        if let Some(res) = self.try_prefill(c, cfg, tokens, start_pos, emit_greedy)? {
            return Ok(res);
        }
        self.forward_chunk_tiled(c, cfg, tokens, start_pos, emit_greedy)
    }

    fn forward_chunk_tiled(
        &mut self,
        c: &Checkpoint,
        cfg: &Config,
        tokens: &[u32],
        start_pos: usize,
        emit_greedy: bool,
    ) -> Result<(Vec<f32>, Option<u32>), String> {
        let mut last_hidden = Vec::new();
        let mut last_greedy = None;
        let mut pos = start_pos;
        let mut offset = 0usize;
        while offset < tokens.len() {
            let take = (tokens.len() - offset).min(self.max_tile);
            let is_last_tile = offset + take == tokens.len();
            let (h, g) = self.forward_tile(
                c,
                cfg,
                &tokens[offset..offset + take],
                pos,
                is_last_tile,
                is_last_tile && emit_greedy,
            )?;
            if is_last_tile {
                last_hidden = h;
                last_greedy = g;
            }
            pos += take;
            offset += take;
        }
        Ok((last_hidden, last_greedy))
    }

    fn build_layer_desc(&mut self, c: &Checkpoint, l: usize) -> Result<M5LayerDesc, String> {
        let layer = &mut self.layers[l];
        let attn_in = NativeProjection::matrix(&c.projection_matrix_by_id(layer.attn_in_id.0, &layer.attn_in_id.1)?)?;
        let attn_beta = match &layer.attn_beta_id {
            Some((id, name)) => NativeProjection::matrix(&c.projection_matrix_by_id(*id, name)?)?,
            None => NativeProjection::zeroed(),
        };
        let attn_o = NativeProjection::matrix(&c.projection_matrix_by_id(layer.attn_o_id.0, &layer.attn_o_id.1)?)?;
        let idx_wq_b = match &layer.idx_wq_b_id {
            Some((id, name)) => NativeProjection::matrix(&c.projection_matrix_by_id(*id, name)?)?,
            None => NativeProjection::zeroed(),
        };
        let idx_wk = match &layer.idx_wk_id {
            Some((id, name)) => NativeProjection::matrix(&c.projection_matrix_by_id(*id, name)?)?,
            None => NativeProjection::zeroed(),
        };
        let idx_wproj = match &layer.idx_wproj_id {
            Some((id, name)) => NativeProjection::matrix(&c.projection_matrix_by_id(*id, name)?)?,
            None => NativeProjection::zeroed(),
        };
        let ffn_w1 = match &layer.ffn_w1_id {
            Some((id, name)) => NativeProjection::matrix(&c.projection_matrix_by_id(*id, name)?)?,
            None => NativeProjection::zeroed(),
        };
        let ffn_w2 = match &layer.ffn_w2_id {
            Some((id, name)) => NativeProjection::matrix(&c.projection_matrix_by_id(*id, name)?)?,
            None => NativeProjection::zeroed(),
        };
        let moe_gate = match &layer.moe_gate_id {
            Some((id, name)) => NativeProjection::matrix(&c.projection_matrix_by_id(*id, name)?)?,
            None => NativeProjection::zeroed(),
        };
        let moe_down = match &layer.moe_down_id {
            Some((id, name)) => NativeProjection::matrix(&c.projection_matrix_by_id(*id, name)?)?,
            None => NativeProjection::zeroed(),
        };
        let moe_up = match &layer.moe_up_id {
            Some((id, name)) => NativeProjection::matrix(&c.projection_matrix_by_id(*id, name)?)?,
            None => NativeProjection::zeroed(),
        };
        let tbl_ptr = layer.experts.as_ref().map_or(ptr::null_mut(), |e| e.table_buf.handle.as_ptr());
        Ok(M5LayerDesc {
            attn_kind: layer.attn_kind,
            ffn_kind: layer.ffn_kind,
            has_indexer: u32::from(layer.has_indexer),
            pad0: 0,
            aux_buf: layer.aux_buf.handle.as_ptr(),
            state_buf: &mut layer.state_buf as *mut *mut c_void,
            idx_k_buf: &mut layer.idx_k_buf as *mut *mut c_void,
            snap_buf: &mut layer.snap_buf as *mut *mut c_void,
            attn_read_off: layer.attn_read_off,
            attn_write_off: layer.attn_write_off,
            attn_ret_off: layer.attn_ret_off,
            input_norm_off: layer.input_norm_off,
            conv_off: layer.conv_off,
            a_log_off: layer.a_log_off,
            dt_bias_off: layer.dt_bias_off,
            o_norm_off: layer.o_norm_off,
            idx_qnorm_w_off: layer.idx_qnorm_w_off,
            idx_qnorm_b_off: layer.idx_qnorm_b_off,
            idx_knorm_w_off: layer.idx_knorm_w_off,
            idx_knorm_b_off: layer.idx_knorm_b_off,
            shortcut_read_off: layer.shortcut_read_off,
            shortcut_norm_off: layer.shortcut_norm_off,
            router_bias_off: layer.router_bias_off,
            routed_norm_off: layer.routed_norm_off,
            ffn_read_off: layer.ffn_read_off,
            ffn_write_off: layer.ffn_write_off,
            ffn_ret_off: layer.ffn_ret_off,
            post_norm_off: layer.post_norm_off,
            attn_in_proj: attn_in,
            attn_beta_proj: attn_beta,
            attn_o_proj: attn_o,
            idx_wq_b,
            idx_wk,
            idx_wproj,
            ffn_w1,
            ffn_w2,
            moe_gate,
            moe_down,
            moe_up,
            expert_table_buf: tbl_ptr,
        })
    }

    fn flush_mtp_pending_kv_nax(&mut self, c: &Checkpoint, cfg: &Config) -> Result<(), String> {
        let hidden = cfg.hidden;
        let embed_id = self.embed_id;
        let idx_heads = self.idx_heads;
        let idx_dim = self.idx_dim;
        let moe_inter = self.moe_inter;
        let gpu = c.gpu()?;
        let Some(mtp) = self.mtp.as_mut() else { return Ok(()) };
        if !mtp.active || mtp.pending_tokens.is_empty() {
            return Ok(());
        }
        let count = mtp.pending_tokens.len();
        let toks = std::mem::take(&mut mtp.pending_tokens);
        let h_in = std::mem::take(&mut mtp.pending_hiddens);
        let base_pos = mtp.committed_pos;

        mtp.emb_scratch.clear();
        mtp.emb_scratch.reserve(count * hidden);
        let mut row = Vec::with_capacity(hidden);
        for &tok in &toks {
            row.clear();
            let n = c.row_into_by_id(embed_id, "language_model.model.embed_tokens", tok as usize, &mut row)?;
            if n != hidden {
                return Err(format!("embed_tokens: expected {hidden}, got {n}"));
            }
            mtp.emb_scratch.extend_from_slice(&row);
        }

        let eagle_linear = NativeProjection::matrix(&c.projection_matrix_by_id(mtp.eagle_linear_id.0, &mtp.eagle_linear_id.1)?)?;
        let qkv_proj = NativeProjection::matrix(&c.projection_matrix_by_id(mtp.qkv_id.0, &mtp.qkv_id.1)?)?;
        let idx_wk = match &mtp.idx_wk_id {
            Some((id, name)) => NativeProjection::matrix(&c.projection_matrix_by_id(*id, name)?)?,
            None => NativeProjection::zeroed(),
        };
        let desc = M5MtpDesc {
            hidden: hidden as u32,
            heads: cfg.heads as u32,
            dim: cfg.dim as u32,
            idx_heads: idx_heads as u32,
            idx_dim: idx_dim as u32,
            idx_topk: cfg.index_topk as u32,
            has_indexer: u32::from(mtp.has_indexer),
            eps: cfg.eps,
            idx_eps: cfg.idx_eps,
            clamp_scale: cfg.clamp,
            routed_scale: cfg.scale,
            experts: cfg.experts as u32,
            top_k: cfg.top_k as u32,
            latent: cfg.latent as u32,
            moe_inter: moe_inter as u32,
            base_pos: base_pos as u32,
            kv_fp16: u32::from(c.kv_fp16()),
            do_greedy: 0,
            aux_buf: mtp.aux_buf.handle.as_ptr(),
            kv_buf: &mut mtp.kv_buf as *mut *mut c_void,
            idx_k_buf: &mut mtp.idx_k_buf as *mut *mut c_void,
            norm_e_off: mtp.norm_e_off,
            norm_h_off: mtp.norm_h_off,
            input_norm_off: mtp.input_norm_off,
            shortcut_norm_off: mtp.shortcut_norm_off,
            post_norm_off: mtp.post_norm_off,
            routed_norm_off: mtp.routed_norm_off,
            out_norm_off: mtp.out_norm_off,
            router_bias_off: mtp.router_bias_off,
            idx_qnorm_w_off: mtp.idx_qnorm_w_off,
            idx_qnorm_b_off: mtp.idx_qnorm_b_off,
            idx_knorm_w_off: mtp.idx_knorm_w_off,
            idx_knorm_b_off: mtp.idx_knorm_b_off,
            eagle_linear,
            qkv_proj,
            o_proj: NativeProjection::zeroed(),
            idx_wq_b: NativeProjection::zeroed(),
            idx_wk,
            idx_wproj: NativeProjection::zeroed(),
            moe_gate: NativeProjection::zeroed(),
            moe_down: NativeProjection::zeroed(),
            moe_up: NativeProjection::zeroed(),
            shared_w1: NativeProjection::zeroed(),
            shared_w2: NativeProjection::zeroed(),
            lm_head: NativeProjection::zeroed(),
            expert_table_buf: ptr::null_mut(),
            embed_w_buf: ptr::null_mut(),
            embed_w_off: 0,
            embed_s_buf: ptr::null_mut(),
            embed_s_off: 0,
            embed_b_buf: ptr::null_mut(),
            embed_b_off: 0,
            embed_vocab: 0,
            embed_pad: 0,
        };
        let mut error = [0u8; 4096];
        let ok = unsafe {
            emlx_m5_prefill_mtp_kv(
                gpu.handle_ptr(),
                &desc,
                mtp.emb_scratch.as_ptr(),
                h_in.as_ptr(),
                count,
                error.as_mut_ptr().cast(),
                error.len(),
            )
        };
        if !ok {
            return Err(metal_error(&error));
        }
        mtp.committed_pos += count;
        Ok(())
    }

    /// Layer-major Metal 4.1 NAX batched prefill for Mistral Large 5.
    /// Processes prompts in outer slabs of up to 2,048 tokens across all layers so
    /// shared Q8/BF16 weights and 3-bit MoE experts execute on NAX tensor cores with
    /// cache-bounded wave residency (cutting 2K+ TTFT by 6-10x).
    fn try_prefill(
        &mut self,
        c: &Checkpoint,
        cfg: &Config,
        tokens: &[u32],
        start_pos: usize,
        emit_greedy: bool,
    ) -> Result<Option<(Vec<f32>, Option<u32>)>, String> {
        let min_tok = m5_prefill_min_tokens();
        if min_tok == 0
            || tokens.len() < min_tok
            || self.pending_gdp_restore.is_some()
            || cfg.hidden % 64 != 0
            || cfg.latent % 64 != 0
            || self.moe_inter % 64 != 0
            || self.dense_inter % 64 != 0
            || cfg.experts > MAX_RESIDENT_EXPERTS
            || cfg.top_k > 16
        {
            return Ok(None);
        }
        let gpu = match c.gpu() {
            Ok(g) if unsafe { emlx_m5_prefill_supported(g.handle_ptr()) } => g,
            _ => return Ok(None),
        };
        let Some(cache_budget) = c.prefill_expert_budget() else {
            return Ok(None);
        };

        let lm_head_proj = if emit_greedy {
            if let Some(hid) = self.lm_head_id {
                let m = c.projection_matrix_by_id(hid, "language_model.lm_head")?;
                if m.packed.is_some() { Some(NativeProjection::matrix(&m)?) } else { None }
            } else {
                None
            }
        } else {
            None
        };

        let prof = std::env::var_os("EMLX_PREFILL_PROF").is_some();
        let (mut t_emb, mut t_pre_gdp, mut t_pre_mqa, mut t_exp, mut t_moe, mut t_fin, mut t_mtp) =
            (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);

        let hidden = cfg.hidden;
        let n_layers = self.layers.len();
        let mtp_active = self.mtp.as_ref().is_some_and(|m| m.active);
        let mut streams_host = Vec::new();
        let mut emb_row = Vec::with_capacity(hidden);
        let mut top_ids = Vec::new();
        let mut top_wts = Vec::new();
        let mut buckets: Vec<Vec<(u32, u32, f32)>> = vec![Vec::new(); cfg.experts];
        let mut final_h_buf = Vec::new();
        let mut last_hidden = Vec::new();
        let mut last_greedy = None;

        let mut slab_off = 0usize;
        while slab_off < tokens.len() {
            let p = (tokens.len() - slab_off).min(M5_PREFILL_OUTER_MAX);
            let slab_tokens = &tokens[slab_off..slab_off + p];
            let slab_pos = start_pos + slab_off;
            let is_last_slab = slab_off + p == tokens.len();

            let t0 = prof.then(std::time::Instant::now);
            streams_host.clear();
            streams_host.reserve(p * 3 * hidden);
            for &tok in slab_tokens {
                emb_row.clear();
                let n = c.row_into_by_id(self.embed_id, "language_model.model.embed_tokens", tok as usize, &mut emb_row)?;
                if n != hidden {
                    return Err(format!("embed_tokens: expected {hidden}, got {n}"));
                }
                for _ in 0..3 {
                    streams_host.extend_from_slice(&emb_row);
                }
            }
            let run_cfg = M5RunConfig {
                hidden: hidden as u32,
                expert_bits: self.expert_bits,
                eps: cfg.eps,
                max_forget: cfg.max_forget,
                clamp_scale: cfg.clamp,
                routed_scale: cfg.scale,
                heads: cfg.heads as u32,
                dim: cfg.dim as u32,
                idx_heads: self.idx_heads as u32,
                idx_dim: self.idx_dim as u32,
                idx_topk: cfg.index_topk as u32,
                idx_eps: cfg.idx_eps,
                linear_heads: cfg.linear_heads as u32,
                dk: cfg.dk as u32,
                dv: cfg.dv as u32,
                steps: cfg.steps as u32,
                kernel_size: cfg.kernel as u32,
                channels: cfg.channels() as u32,
                experts: cfg.experts as u32,
                top_k: cfg.top_k as u32,
                latent: cfg.latent as u32,
                moe_inter: self.moe_inter as u32,
                dense_inter: self.dense_inter as u32,
                base_pos: slab_pos as u32,
                kv_fp16: u32::from(c.kv_fp16()),
                readout_aux_buf: self.readout_aux.handle.as_ptr(),
                readout_logit_off: self.readout_logit_off,
                readout_norm_off: self.readout_norm_off,
                lm_head: lm_head_proj.unwrap_or_else(NativeProjection::zeroed),
                do_readout: 1,
                do_greedy: u32::from(is_last_slab && lm_head_proj.is_some()),
                greedy_last_only: 1,
                record_gdp_snaps: 0,
                restore_gdp_snap_idx: 0,
            };

            let mut error = [0u8; 4096];
            let ok = unsafe {
                emlx_m5_prefill_begin(
                    gpu.handle_ptr(),
                    &run_cfg,
                    streams_host.as_ptr(),
                    p,
                    error.as_mut_ptr().cast(),
                    error.len(),
                )
            };
            if !ok {
                return Err(metal_error(&error));
            }
            if let Some(t) = t0 { t_emb += t.elapsed().as_secs_f64() * 1000.0; }

            for l in 0..n_layers {
                let attn_kind = self.layers[l].attn_kind;
                let ffn_kind = self.layers[l].ffn_kind;
                let desc = self.build_layer_desc(c, l)?;
                if ffn_kind != 2 {
                    let tp0 = prof.then(std::time::Instant::now);
                    let ok = unsafe {
                        emlx_m5_prefill_layer_pre(
                            gpu.handle_ptr(),
                            &run_cfg,
                            &desc,
                            0,
                            ptr::null_mut(),
                            ptr::null_mut(),
                            error.as_mut_ptr().cast(),
                            error.len(),
                        )
                    };
                    if !ok {
                        return Err(metal_error(&error));
                    }
                    if let Some(t) = tp0 {
                        let ms = t.elapsed().as_secs_f64() * 1000.0;
                        if attn_kind == 0 { t_pre_gdp += ms; } else { t_pre_mqa += ms; }
                    }
                    continue;
                }

                // MoE layer: run fast ~0.8 ms route-only phase first so we know the EXACT
                // selected experts, launch non-blocking 10-thread selected-only expert reads,
                // and OVERLAP them with ~18-20 ms of GPU Attention + Shared FFN!
                top_ids.resize(p * cfg.top_k, 0);
                top_wts.resize(p * cfg.top_k, 0.0);
                let overlap_io = p >= 64;
                let tp0 = prof.then(std::time::Instant::now);
                let ok = unsafe {
                    emlx_m5_prefill_layer_pre(
                        gpu.handle_ptr(),
                        &run_cfg,
                        &desc,
                        if overlap_io { 1 } else { 0 },
                        top_ids.as_mut_ptr(),
                        top_wts.as_mut_ptr(),
                        error.as_mut_ptr().cast(),
                        error.len(),
                    )
                };
                if !ok {
                    return Err(metal_error(&error));
                }
                if let Some(t) = tp0 {
                    let ms = t.elapsed().as_secs_f64() * 1000.0;
                    if attn_kind == 0 { t_pre_gdp += ms; } else { t_pre_mqa += ms; }
                }

                // Bucket P * top_k routed slots by expert ID (0..511).
                for b in &mut buckets {
                    b.clear();
                }
                for tok in 0..p {
                    for rank in 0..cfg.top_k {
                        let eid = top_ids[tok * cfg.top_k + rank] as usize;
                        if eid >= cfg.experts {
                            return Err(format!("invalid Mistral 5 prefill expert id {eid} at layer {l}"));
                        }
                        buckets[eid].push((tok as u32, rank as u32, top_wts[tok * cfg.top_k + rank]));
                    }
                }
                let unique_experts: Vec<u32> = (0..cfg.experts)
                    .filter(|&e| !buckets[e].is_empty())
                    .map(|e| e as u32)
                    .collect();

                let (switch_names, plane_bytes) = {
                    let et = self.layers[l].experts.as_ref().ok_or("missing Mistral 5 MoE table")?;
                    (et.switch_names.clone(), et.plane_bytes)
                };
                let bytes_per_expert = 2usize * plane_bytes as usize;
                // Keep each cache group within the 25% SLRU probationary segment so a group
                // never self-evicts its earlier experts before the GPU wave executes!
                let max_exp_per_group = ((cache_budget / 4) / bytes_per_expert).clamp(1, cfg.experts);
                let num_groups = unique_experts.len().div_ceil(max_exp_per_group).max(1);

                if overlap_io {
                    // Kick off ONLY the exact selected missing experts of group 0 on background
                    // reader threads, then run Attention + Shared FFN on GPU in parallel!
                    if let Some(group0) = unique_experts.chunks(max_exp_per_group).next() {
                        let te_pre = prof.then(std::time::Instant::now);
                        c.prefetch_experts_2(&switch_names, group0, plane_bytes)?;
                        if let Some(t) = te_pre { t_exp += t.elapsed().as_secs_f64() * 1000.0; }
                    }
                    let tp2 = prof.then(std::time::Instant::now);
                    let ok = unsafe {
                        emlx_m5_prefill_layer_pre(
                            gpu.handle_ptr(),
                            &run_cfg,
                            &desc,
                            2,
                            ptr::null_mut(),
                            ptr::null_mut(),
                            error.as_mut_ptr().cast(),
                            error.len(),
                        )
                    };
                    if !ok {
                        return Err(metal_error(&error));
                    }
                    if let Some(t) = tp2 {
                        let ms = t.elapsed().as_secs_f64() * 1000.0;
                        if attn_kind == 0 { t_pre_gdp += ms; } else { t_pre_mqa += ms; }
                    }
                }

                let layer_bytes = bytes_per_expert.saturating_mul(cfg.experts);
                let use_scan = p >= 128 && cache_budget >= layer_bytes.saturating_mul(4);
                for (g_idx, group_exps) in unique_experts.chunks(max_exp_per_group).enumerate() {
                    let te0 = prof.then(std::time::Instant::now);
                    let loaded = if use_scan {
                        c.ensure_experts_resident_2_scan(&switch_names, group_exps, plane_bytes)?
                    } else {
                        c.ensure_experts_resident_2(&switch_names, group_exps, plane_bytes)?
                    };
                    if !loaded {
                        return Err(format!(
                            "Mistral 5 expert cache too small for prefill group ({} experts) at layer {l}",
                            group_exps.len()
                        ));
                    }
                    let (addrs, slabs) = {
                        let cache = c.expert_cache().ok_or("missing expert cache")?;
                        let slabs = cache.slab_handles().to_vec();
                        let mut addrs = [[0u64; 2]; MAX_RESIDENT_EXPERTS];
                        let t0 = cache.ready_addrs(&switch_names[0]).ok_or("missing w1 expert table")?;
                        let t1 = cache.ready_addrs(&switch_names[1]).ok_or("missing w2 expert table")?;
                        for &eid_u32 in group_exps {
                            let id = eid_u32 as usize;
                            let (a0, l0) = t0[id];
                            let (a1, l1) = t1[id];
                            if a0 == 0 || a1 == 0 || l0 != plane_bytes || l1 != plane_bytes {
                                return Err(format!("Mistral 5 prefill expert {id} missing after load at layer {l}"));
                            }
                            addrs[id] = [a0, a1];
                        }
                        (addrs, slabs)
                    };
                    if let Some(t) = te0 { t_exp += t.elapsed().as_secs_f64() * 1000.0; }

                    struct WaveBuf {
                        tiles: Vec<PrefillMoeTile>,
                        sorted_tok: Vec<u32>,
                        sorted_wt: Vec<f32>,
                        max_len: u32,
                    }
                    // Bucket chunks into BM=16 (<=16), BM=32 (17..32), and BM=64 (33..64) sub-waves
                    // so sparse/medium experts never pay 4x padded NAX FLOPs!
                    let mut group_tok_slots = vec![u32::MAX; p * cfg.top_k];
                    let mut wave_bufs: Vec<WaveBuf> = Vec::new();
                    let mut global_slot_base = 0u32;
                    let mut class_chunks: [Vec<(u32, usize, usize)>; 3] = [Vec::new(), Vec::new(), Vec::new()];
                    for &eid_u32 in group_exps {
                        let items = &buckets[eid_u32 as usize];
                        let mut start = 0usize;
                        while start < items.len() {
                            let len = (items.len() - start).min(64);
                            let cls = if len <= 16 { 0 } else if len <= 32 { 1 } else { 2 };
                            class_chunks[cls].push((eid_u32, start, len));
                            start += len;
                        }
                    }
                    for chunks in &class_chunks {
                        if chunks.is_empty() { continue; }
                        let mut cur = WaveBuf {
                            tiles: Vec::new(),
                            sorted_tok: Vec::new(),
                            sorted_wt: Vec::new(),
                            max_len: 0,
                        };
                        for &(eid_u32, start, len) in chunks {
                            let chunk = &buckets[eid_u32 as usize][start..start + len];
                            if cur.sorted_tok.len() + len > M5_PREFILL_MAX_SLOTS {
                                global_slot_base += cur.sorted_tok.len() as u32;
                                wave_bufs.push(cur);
                                cur = WaveBuf {
                                    tiles: Vec::new(),
                                    sorted_tok: Vec::new(),
                                    sorted_wt: Vec::new(),
                                    max_len: 0,
                                };
                            }
                            let slot_start = cur.sorted_tok.len() as u32;
                            for &(tok, rank, wt) in chunk {
                                let sl = cur.sorted_tok.len() as u32;
                                cur.sorted_tok.push(tok);
                                cur.sorted_wt.push(wt);
                                group_tok_slots[tok as usize * cfg.top_k + rank as usize] =
                                    global_slot_base + sl;
                            }
                            cur.max_len = cur.max_len.max(len as u32);
                            cur.tiles.push(PrefillMoeTile {
                                expert_id: eid_u32,
                                slot_start,
                                len: len as u32,
                                pad: 0,
                            });
                        }
                        if !cur.tiles.is_empty() {
                            global_slot_base += cur.sorted_tok.len() as u32;
                            wave_bufs.push(cur);
                        }
                    }

                    let waves: Vec<M5PrefillMoeWave> = wave_bufs
                        .iter()
                        .map(|wb| M5PrefillMoeWave {
                            tiles: wb.tiles.as_ptr(),
                            num_tiles: wb.tiles.len() as u32,
                            total_slots: wb.sorted_tok.len() as u32,
                            max_len: wb.max_len,
                            pad: 0,
                            sorted_tok: wb.sorted_tok.as_ptr(),
                            sorted_wt: wb.sorted_wt.as_ptr(),
                        })
                        .collect();

                    let flags = (if g_idx == 0 { 1u32 } else { 0u32 })
                        | (if g_idx + 1 == num_groups { 2u32 } else { 0u32 });
                    let flat_addrs: &[u64] = unsafe {
                        std::slice::from_raw_parts(addrs.as_ptr().cast::<u64>(), MAX_RESIDENT_EXPERTS * 2)
                    };
                    let moe_desc = M5PrefillMoeDesc {
                        flags,
                        pad: 0,
                        tok_slots: group_tok_slots.as_ptr(),
                        expert_addrs: flat_addrs.as_ptr(),
                        slabs: slabs.as_ptr(),
                        slab_count: slabs.len(),
                        waves: waves.as_ptr(),
                        num_waves: waves.len(),
                    };
                    let tm0 = prof.then(std::time::Instant::now);
                    let ok = unsafe {
                        emlx_m5_prefill_layer_moe(
                            gpu.handle_ptr(),
                            &run_cfg,
                            &desc,
                            &moe_desc,
                            error.as_mut_ptr().cast(),
                            error.len(),
                        )
                    };
                    if !ok {
                        return Err(metal_error(&error));
                    }
                    if let Some(t) = tm0 { t_moe += t.elapsed().as_secs_f64() * 1000.0; }
                }
            }

            // Final readout (+ optional greedy lm_head on the last outer slab)
            let need_finish = mtp_active || is_last_slab;
            if need_finish {
                let copy_all = mtp_active;
                let out_rows = if copy_all { p } else { 1 };
                final_h_buf.resize(out_rows * hidden, 0.0);
                let do_greedy = is_last_slab && lm_head_proj.is_some();
                let mut greedy_tok = 0u32;
                let tf0 = prof.then(std::time::Instant::now);
                let ok = unsafe {
                    emlx_m5_prefill_finish(
                        gpu.handle_ptr(),
                        &run_cfg,
                        copy_all,
                        final_h_buf.as_mut_ptr(),
                        do_greedy,
                        if do_greedy { &mut greedy_tok } else { ptr::null_mut() },
                        error.as_mut_ptr().cast(),
                        error.len(),
                    )
                };
                if !ok {
                    return Err(metal_error(&error));
                }
                if let Some(t) = tf0 { t_fin += t.elapsed().as_secs_f64() * 1000.0; }

                if mtp_active {
                    let tmtp0 = prof.then(std::time::Instant::now);
                    if let Some(mtp) = &mut self.mtp {
                        if let Some(prev_h) = mtp.last_target_h.take() {
                            mtp.pending_tokens.push(slab_tokens[0]);
                            mtp.pending_hiddens.extend_from_slice(&prev_h);
                        }
                        for i in 0..p - 1 {
                            mtp.pending_tokens.push(slab_tokens[i + 1]);
                            mtp.pending_hiddens.extend_from_slice(&final_h_buf[i * hidden..(i + 1) * hidden]);
                        }
                        mtp.last_target_h = Some(final_h_buf[(p - 1) * hidden..p * hidden].to_vec());
                    }
                    self.flush_mtp_pending_kv_nax(c, cfg)?;
                    if let Some(t) = tmtp0 { t_mtp += t.elapsed().as_secs_f64() * 1000.0; }
                }

                if is_last_slab {
                    let last_off = (out_rows - 1) * hidden;
                    last_hidden = final_h_buf[last_off..last_off + hidden].to_vec();
                    if do_greedy {
                        last_greedy = Some(greedy_tok);
                    }
                }
            }

            slab_off += p;
        }

        if prof {
            let tot = t_emb + t_pre_gdp + t_pre_mqa + t_exp + t_moe + t_fin + t_mtp;
            eprintln!(
                "M5_PREFILL_PROF n={} start={} total={:.1}ms (emb={:.1} gdp32={:.1} mqa8={:.1} exp_io={:.1} moe_nax={:.1} finish={:.1} mtp_kv={:.1})",
                tokens.len(), start_pos, tot, t_emb, t_pre_gdp, t_pre_mqa, t_exp, t_moe, t_fin, t_mtp
            );
        }

        c.clear_prefill_eviction_backoff();
        Ok(Some((last_hidden, last_greedy)))
    }

    fn forward_tile(
        &mut self,
        c: &Checkpoint,
        cfg: &Config,
        tokens: &[u32],
        base_pos: usize,
        do_readout: bool,
        do_greedy: bool,
    ) -> Result<(Vec<f32>, Option<u32>), String> {
        let mtp_active = self.mtp.as_ref().is_some_and(|m| m.active);
        let need_readout = do_readout || mtp_active;
        let (greedy_ids, greedy_ok) = self.forward_tile_ext(
            c, cfg, tokens, base_pos, need_readout, do_readout && do_greedy, true, false,
        )?;
        let count = tokens.len();
        let hidden = cfg.hidden;
        if mtp_active {
            if let Some(mtp) = &mut self.mtp {
                if let Some(prev_h) = mtp.last_target_h.take() {
                    mtp.pending_tokens.push(tokens[0]);
                    mtp.pending_hiddens.extend_from_slice(&prev_h);
                }
                for i in 0..count - 1 {
                    mtp.pending_tokens.push(tokens[i + 1]);
                    mtp.pending_hiddens.extend_from_slice(&self.final_buf[i * hidden..(i + 1) * hidden]);
                }
                mtp.last_target_h = Some(self.final_buf[(count - 1) * hidden..count * hidden].to_vec());
            }
            // Keep pending_tokens bounded during long prefills (leave < M5_BATCH_TOKENS
            // so propose_mtp combines the final remainder + anchor into 1 GPU pass).
            self.flush_mtp_pending(c, cfg, M5_BATCH_TOKENS - 1)?;
        }
        let final_hidden = if do_readout {
            self.final_buf[(count - 1) * hidden..count * hidden].to_vec()
        } else {
            Vec::new()
        };
        let tok = greedy_ok.then(|| greedy_ids[0]);
        Ok((final_hidden, tok))
    }

    fn forward_tile_ext(
        &mut self,
        c: &Checkpoint,
        cfg: &Config,
        tokens: &[u32],
        base_pos: usize,
        do_readout: bool,
        do_greedy: bool,
        greedy_last_only: bool,
        record_gdp_snaps: bool,
    ) -> Result<([u32; M5_BATCH_TOKENS], bool), String> {
        let count = tokens.len();
        let hidden = cfg.hidden;
        let n_layers = self.layers.len();
        let slots = count * cfg.top_k;

        // Populate 3 identical wide-residual streams per token from embed_tokens.
        self.streams_buf.clear();
        self.streams_buf.reserve(count * 3 * hidden);
        let mut emb = Vec::with_capacity(hidden);
        for &tok in tokens {
            emb.clear();
            let n = c.row_into_by_id(self.embed_id, "language_model.model.embed_tokens", tok as usize, &mut emb)?;
            if n != hidden {
                return Err(format!("embed_tokens: expected {hidden}, got {n}"));
            }
            for _ in 0..3 {
                self.streams_buf.extend_from_slice(&emb);
            }
        }
        self.status_buf.resize(n_layers, 0);
        self.ids_buf.resize(n_layers * slots, 0);
        if do_readout {
            self.final_buf.resize(count * hidden, 0.0);
        }

        let lm_head_proj = if do_readout && do_greedy {
            if let Some(hid) = self.lm_head_id {
                let m = c.projection_matrix_by_id(hid, "language_model.lm_head")?;
                if m.packed.is_some() { Some(NativeProjection::matrix(&m)?) } else { None }
            } else {
                None
            }
        } else {
            None
        };
        let gpu = c.gpu()?;
        let mut greedy_out = [0u32; M5_BATCH_TOKENS];
        let mut start_layer = 0usize;
        let mut restore_slot = self.pending_gdp_restore.take();

        while start_layer < n_layers {
            let slabs = self.sync_expert_tables(c, start_layer)?;
            let mut descs = Vec::with_capacity(n_layers);
            for l in 0..n_layers {
                let layer = &mut self.layers[l];
                let attn_in = NativeProjection::matrix(&c.projection_matrix_by_id(layer.attn_in_id.0, &layer.attn_in_id.1)?)?;
                let attn_beta = match &layer.attn_beta_id {
                    Some((id, name)) => NativeProjection::matrix(&c.projection_matrix_by_id(*id, name)?)?,
                    None => NativeProjection::zeroed(),
                };
                let attn_o = NativeProjection::matrix(&c.projection_matrix_by_id(layer.attn_o_id.0, &layer.attn_o_id.1)?)?;
                let idx_wq_b = match &layer.idx_wq_b_id {
                    Some((id, name)) => NativeProjection::matrix(&c.projection_matrix_by_id(*id, name)?)?,
                    None => NativeProjection::zeroed(),
                };
                let idx_wk = match &layer.idx_wk_id {
                    Some((id, name)) => NativeProjection::matrix(&c.projection_matrix_by_id(*id, name)?)?,
                    None => NativeProjection::zeroed(),
                };
                let idx_wproj = match &layer.idx_wproj_id {
                    Some((id, name)) => NativeProjection::matrix(&c.projection_matrix_by_id(*id, name)?)?,
                    None => NativeProjection::zeroed(),
                };
                let ffn_w1 = match &layer.ffn_w1_id {
                    Some((id, name)) => NativeProjection::matrix(&c.projection_matrix_by_id(*id, name)?)?,
                    None => NativeProjection::zeroed(),
                };
                let ffn_w2 = match &layer.ffn_w2_id {
                    Some((id, name)) => NativeProjection::matrix(&c.projection_matrix_by_id(*id, name)?)?,
                    None => NativeProjection::zeroed(),
                };
                let moe_gate = match &layer.moe_gate_id {
                    Some((id, name)) => NativeProjection::matrix(&c.projection_matrix_by_id(*id, name)?)?,
                    None => NativeProjection::zeroed(),
                };
                let moe_down = match &layer.moe_down_id {
                    Some((id, name)) => NativeProjection::matrix(&c.projection_matrix_by_id(*id, name)?)?,
                    None => NativeProjection::zeroed(),
                };
                let moe_up = match &layer.moe_up_id {
                    Some((id, name)) => NativeProjection::matrix(&c.projection_matrix_by_id(*id, name)?)?,
                    None => NativeProjection::zeroed(),
                };
                let tbl_ptr = layer.experts.as_ref().map_or(ptr::null_mut(), |e| e.table_buf.handle.as_ptr());
                descs.push(M5LayerDesc {
                    attn_kind: layer.attn_kind,
                    ffn_kind: layer.ffn_kind,
                    has_indexer: u32::from(layer.has_indexer),
                    pad0: 0,
                    aux_buf: layer.aux_buf.handle.as_ptr(),
                    state_buf: &mut layer.state_buf as *mut *mut c_void,
                    idx_k_buf: &mut layer.idx_k_buf as *mut *mut c_void,
                    snap_buf: &mut layer.snap_buf as *mut *mut c_void,
                    attn_read_off: layer.attn_read_off,
                    attn_write_off: layer.attn_write_off,
                    attn_ret_off: layer.attn_ret_off,
                    input_norm_off: layer.input_norm_off,
                    conv_off: layer.conv_off,
                    a_log_off: layer.a_log_off,
                    dt_bias_off: layer.dt_bias_off,
                    o_norm_off: layer.o_norm_off,
                    idx_qnorm_w_off: layer.idx_qnorm_w_off,
                    idx_qnorm_b_off: layer.idx_qnorm_b_off,
                    idx_knorm_w_off: layer.idx_knorm_w_off,
                    idx_knorm_b_off: layer.idx_knorm_b_off,
                    shortcut_read_off: layer.shortcut_read_off,
                    shortcut_norm_off: layer.shortcut_norm_off,
                    router_bias_off: layer.router_bias_off,
                    routed_norm_off: layer.routed_norm_off,
                    ffn_read_off: layer.ffn_read_off,
                    ffn_write_off: layer.ffn_write_off,
                    ffn_ret_off: layer.ffn_ret_off,
                    post_norm_off: layer.post_norm_off,
                    attn_in_proj: attn_in,
                    attn_beta_proj: attn_beta,
                    attn_o_proj: attn_o,
                    idx_wq_b,
                    idx_wk,
                    idx_wproj,
                    ffn_w1,
                    ffn_w2,
                    moe_gate,
                    moe_down,
                    moe_up,
                    expert_table_buf: tbl_ptr,
                });
            }

            let run_cfg = M5RunConfig {
                hidden: hidden as u32,
                expert_bits: self.expert_bits,
                eps: cfg.eps,
                max_forget: cfg.max_forget,
                clamp_scale: cfg.clamp,
                routed_scale: cfg.scale,
                heads: cfg.heads as u32,
                dim: cfg.dim as u32,
                idx_heads: self.idx_heads as u32,
                idx_dim: self.idx_dim as u32,
                idx_topk: cfg.index_topk as u32,
                idx_eps: cfg.idx_eps,
                linear_heads: cfg.linear_heads as u32,
                dk: cfg.dk as u32,
                dv: cfg.dv as u32,
                steps: cfg.steps as u32,
                kernel_size: cfg.kernel as u32,
                channels: cfg.channels() as u32,
                experts: cfg.experts as u32,
                top_k: cfg.top_k as u32,
                latent: cfg.latent as u32,
                moe_inter: self.moe_inter as u32,
                dense_inter: self.dense_inter as u32,
                base_pos: base_pos as u32,
                kv_fp16: u32::from(c.kv_fp16()),
                readout_aux_buf: self.readout_aux.handle.as_ptr(),
                readout_logit_off: self.readout_logit_off,
                readout_norm_off: self.readout_norm_off,
                lm_head: lm_head_proj.unwrap_or_else(NativeProjection::zeroed),
                do_readout: u32::from(do_readout),
                do_greedy: u32::from(lm_head_proj.is_some()),
                greedy_last_only: u32::from(greedy_last_only),
                record_gdp_snaps: u32::from(record_gdp_snaps),
                restore_gdp_snap_idx: if start_layer == 0 {
                    restore_slot.take().map_or(0, |idx| (idx + 1) as u32)
                } else {
                    0
                },
            };

            let mut error = [0u8; 4096];
            let ok = unsafe {
                emlx_mistral5_forward(
                    gpu.handle_ptr(),
                    &run_cfg,
                    descs.as_ptr(),
                    start_layer,
                    n_layers,
                    self.streams_buf.as_mut_ptr(),
                    count,
                    slabs.as_ptr(),
                    slabs.len(),
                    self.status_buf.as_mut_ptr(),
                    self.ids_buf.as_mut_ptr(),
                    if do_readout { self.final_buf.as_mut_ptr() } else { ptr::null_mut() },
                    greedy_out.as_mut_ptr(),
                    error.as_mut_ptr().cast(),
                    error.len(),
                )
            };
            if !ok {
                return Err(metal_error(&error));
            }

            // Inspect layer statuses: touch LRU for completed MoE layers, and on first
            // cold miss at layer `miss_layer`, bulk-load its missing experts and resume.
            let mut miss_layer: Option<usize> = None;
            for l in start_layer..n_layers {
                let st = self.status_buf[l];
                if (st & 4) != 0 {
                    return Err(format!("non-finite MoE router logits at Mistral 5 layer {l}"));
                }
                if (st & 1) != 0 {
                    miss_layer = Some(l);
                    break;
                }
                if (st & 2) != 0 {
                    break;
                }
                if let Some(et) = &self.layers[l].experts {
                    let ids = &self.ids_buf[l * slots..(l + 1) * slots];
                    c.touch_experts_2(&et.switch_names, ids)?;
                }
            }

            if let Some(ml) = miss_layer {
                let et = self.layers[ml].experts.as_ref().ok_or("miss on non-MoE layer")?;
                let raw_ids = &self.ids_buf[ml * slots..(ml + 1) * slots];
                let mut seen = [0u64; 8];
                let mut unique = Vec::with_capacity(slots);
                for &id in raw_ids {
                    let idx = id as usize;
                    if idx >= cfg.experts {
                        return Err(format!("invalid Mistral 5 expert id {id} at layer {ml}"));
                    }
                    let word = &mut seen[idx >> 6];
                    let bit = 1u64 << (idx & 63);
                    if (*word & bit) == 0 {
                        *word |= bit;
                        unique.push(id);
                    }
                }
                let loaded = c.ensure_experts_resident_2(&et.switch_names, &unique, et.plane_bytes)?;
                if !loaded {
                    return Err(format!(
                        "Mistral 5 expert cache too small to hold {} active experts at layer {ml}",
                        unique.len()
                    ));
                }
                start_layer = ml;
                continue;
            }
            break;
        }

        Ok((greedy_out, lm_head_proj.is_some()))
    }

    fn forward_batch_ext(
        c: &Checkpoint,
        cfg: &Config,
        rows: &mut [(&mut GpuMistral5, &[u32], usize)],
        do_readout: bool,
        do_greedy: bool,
        record_gdp_snaps: bool,
    ) -> Result<(Vec<f32>, [u32; M5_BATCH_TOKENS], bool), String> {
        let seq_count = rows.len();
        if seq_count == 0 || seq_count > 8 {
            return Err("invalid Mistral 5 batch sequence count".into());
        }
        let count: usize = rows.iter().map(|(_, toks, _)| toks.len()).sum();
        if count == 0 || count > M5_BATCH_TOKENS {
            return Err("invalid Mistral 5 batch token count".into());
        }
        let hidden = cfg.hidden;
        let n_layers = rows[0].0.layers.len();
        let embed_id = rows[0].0.embed_id;
        let lm_head_id = rows[0].0.lm_head_id;
        let expert_bits = rows[0].0.expert_bits;
        let idx_heads = rows[0].0.idx_heads;
        let idx_dim = rows[0].0.idx_dim;
        let moe_inter = rows[0].0.moe_inter;
        let dense_inter = rows[0].0.dense_inter;
        let readout_aux_ptr = rows[0].0.readout_aux.handle.as_ptr();
        let readout_logit_off = rows[0].0.readout_logit_off;
        let readout_norm_off = rows[0].0.readout_norm_off;
        let slots = count * cfg.top_k;

        let mut streams_buf = Vec::with_capacity(count * 3 * hidden);
        let mut emb = Vec::with_capacity(hidden);
        let mut restore_slots = Vec::with_capacity(seq_count);
        let mut spans = Vec::with_capacity(seq_count);
        let mut tok_off = 0usize;
        for (gpu, toks, base_pos) in rows.iter_mut() {
            restore_slots.push(gpu.pending_gdp_restore.take());
            spans.push(M5SeqSpan {
                tok_off: tok_off as u32,
                tok_len: toks.len() as u32,
                base_pos: *base_pos as u32,
                record_gdp_snaps: u32::from(record_gdp_snaps),
                restore_gdp_snap_idx: 0,
                pad: 0,
            });
            for &tok in *toks {
                emb.clear();
                let n = c.row_into_by_id(embed_id, "language_model.model.embed_tokens", tok as usize, &mut emb)?;
                if n != hidden {
                    return Err(format!("embed_tokens: expected {hidden}, got {n}"));
                }
                for _ in 0..3 {
                    streams_buf.extend_from_slice(&emb);
                }
            }
            tok_off += toks.len();
        }

        let mut seq_state_bufs = vec![ptr::null_mut(); seq_count * n_layers];
        let mut seq_idx_k_bufs = vec![ptr::null_mut(); seq_count * n_layers];
        let mut seq_snap_bufs = vec![ptr::null_mut(); seq_count * n_layers];
        for (s, (gpu, _, _)) in rows.iter().enumerate() {
            for l in 0..n_layers {
                let sl = s * n_layers + l;
                seq_state_bufs[sl] = gpu.layers[l].state_buf;
                seq_idx_k_bufs[sl] = gpu.layers[l].idx_k_buf;
                seq_snap_bufs[sl] = gpu.layers[l].snap_buf;
            }
        }

        let mut status_buf = vec![0u32; n_layers];
        let mut ids_buf = vec![0u32; n_layers * slots];
        let mut final_buf = if do_readout { vec![0.0f32; count * hidden] } else { Vec::new() };
        let lm_head_proj = if do_readout && do_greedy {
            if let Some(hid) = lm_head_id {
                let m = c.projection_matrix_by_id(hid, "language_model.lm_head")?;
                if m.packed.is_some() { Some(NativeProjection::matrix(&m)?) } else { None }
            } else {
                None
            }
        } else {
            None
        };
        let gpu_lin = c.gpu()?;
        let mut greedy_out = [0u32; M5_BATCH_TOKENS];
        let mut start_layer = 0usize;

        while start_layer < n_layers {
            let slabs = rows[0].0.sync_expert_tables(c, start_layer)?;
            let mut descs = Vec::with_capacity(n_layers);
            for l in 0..n_layers {
                descs.push(rows[0].0.build_layer_desc(c, l)?);
            }
            for s in 0..seq_count {
                spans[s].restore_gdp_snap_idx = if start_layer == 0 {
                    restore_slots[s].take().map_or(0, |idx| (idx + 1) as u32)
                } else {
                    0
                };
            }
            let run_cfg = M5RunConfig {
                hidden: hidden as u32,
                expert_bits,
                eps: cfg.eps,
                max_forget: cfg.max_forget,
                clamp_scale: cfg.clamp,
                routed_scale: cfg.scale,
                heads: cfg.heads as u32,
                dim: cfg.dim as u32,
                idx_heads: idx_heads as u32,
                idx_dim: idx_dim as u32,
                idx_topk: cfg.index_topk as u32,
                idx_eps: cfg.idx_eps,
                linear_heads: cfg.linear_heads as u32,
                dk: cfg.dk as u32,
                dv: cfg.dv as u32,
                steps: cfg.steps as u32,
                kernel_size: cfg.kernel as u32,
                channels: cfg.channels() as u32,
                experts: cfg.experts as u32,
                top_k: cfg.top_k as u32,
                latent: cfg.latent as u32,
                moe_inter: moe_inter as u32,
                dense_inter: dense_inter as u32,
                base_pos: spans[0].base_pos,
                kv_fp16: u32::from(c.kv_fp16()),
                readout_aux_buf: readout_aux_ptr,
                readout_logit_off,
                readout_norm_off,
                lm_head: lm_head_proj.unwrap_or_else(NativeProjection::zeroed),
                do_readout: u32::from(do_readout),
                do_greedy: u32::from(lm_head_proj.is_some()),
                greedy_last_only: 0,
                record_gdp_snaps: u32::from(record_gdp_snaps),
                restore_gdp_snap_idx: 0,
            };

            let mut error = [0u8; 4096];
            let ok = unsafe {
                emlx_mistral5_forward_batch(
                    gpu_lin.handle_ptr(),
                    &run_cfg,
                    descs.as_ptr(),
                    start_layer,
                    n_layers,
                    spans.as_ptr(),
                    seq_count,
                    seq_state_bufs.as_mut_ptr(),
                    seq_idx_k_bufs.as_mut_ptr(),
                    seq_snap_bufs.as_mut_ptr(),
                    streams_buf.as_mut_ptr(),
                    count,
                    slabs.as_ptr(),
                    slabs.len(),
                    status_buf.as_mut_ptr(),
                    ids_buf.as_mut_ptr(),
                    if do_readout { final_buf.as_mut_ptr() } else { ptr::null_mut() },
                    greedy_out.as_mut_ptr(),
                    error.as_mut_ptr().cast(),
                    error.len(),
                )
            };
            // Always publish any newly allocated/grown per-sequence state/snap pointers back to Rust
            // before returning so buffers are never leaked and rollback snapshots remain valid on error.
            for (s, (gpu, _, _)) in rows.iter_mut().enumerate() {
                for l in 0..n_layers {
                    let sl = s * n_layers + l;
                    gpu.layers[l].state_buf = seq_state_bufs[sl];
                    gpu.layers[l].idx_k_buf = seq_idx_k_bufs[sl];
                    gpu.layers[l].snap_buf = seq_snap_bufs[sl];
                }
            }
            if !ok {
                return Err(metal_error(&error));
            }

            let mut miss_layer: Option<usize> = None;
            for l in start_layer..n_layers {
                let st = status_buf[l];
                if (st & 4) != 0 {
                    return Err(format!("non-finite MoE router logits at Mistral 5 layer {l}"));
                }
                if (st & 1) != 0 {
                    miss_layer = Some(l);
                    break;
                }
                if (st & 2) != 0 {
                    break;
                }
                if let Some(et) = &rows[0].0.layers[l].experts {
                    let ids = &ids_buf[l * slots..(l + 1) * slots];
                    c.touch_experts_2(&et.switch_names, ids)?;
                }
            }

            if let Some(ml) = miss_layer {
                let et = rows[0].0.layers[ml].experts.as_ref().ok_or("miss on non-MoE layer")?;
                let raw_ids = &ids_buf[ml * slots..(ml + 1) * slots];
                let mut seen = [0u64; 8];
                let mut unique = Vec::with_capacity(slots);
                for &id in raw_ids {
                    let idx = id as usize;
                    if idx >= cfg.experts {
                        return Err(format!("invalid Mistral 5 expert id {id} at layer {ml}"));
                    }
                    let word = &mut seen[idx >> 6];
                    let bit = 1u64 << (idx & 63);
                    if (*word & bit) == 0 {
                        *word |= bit;
                        unique.push(id);
                    }
                }
                let loaded = c.ensure_experts_resident_2(&et.switch_names, &unique, et.plane_bytes)?;
                if !loaded {
                    return Err(format!(
                        "Mistral 5 expert cache too small to hold {} active experts at layer {ml}",
                        unique.len()
                    ));
                }
                start_layer = ml;
                continue;
            }
            break;
        }

        Ok((final_buf, greedy_out, lm_head_proj.is_some()))
    }

    fn run_mtp_batch(
        &mut self,
        c: &Checkpoint,
        cfg: &Config,
        tokens: &[u32],
        h_in: &[f32],
        base_pos: usize,
        do_greedy: bool,
        want_h_last: bool,
    ) -> Result<(Option<u32>, Vec<f32>), String> {
        let count = tokens.len();
        let hidden = cfg.hidden;
        if count == 0 || count > M5_BATCH_TOKENS || h_in.len() != count * hidden {
            return Err("invalid Mistral 5 MTP batch shape".into());
        }
        let lm_head_id = self.lm_head_id.ok_or("Mistral 5 MTP requires packed lm_head")?;
        let lm_head_proj = if do_greedy {
            NativeProjection::matrix(&c.projection_matrix_by_id(lm_head_id, "language_model.lm_head")?)?
        } else {
            NativeProjection::zeroed()
        };
        let embed_id = self.embed_id;
        let idx_heads = self.idx_heads;
        let idx_dim = self.idx_dim;
        let moe_inter = self.moe_inter;
        let mtp = self.mtp.as_mut().ok_or("Mistral 5 MTP unavailable")?;

        mtp.emb_scratch.clear();
        mtp.emb_scratch.reserve(count * hidden);
        let mut row = Vec::with_capacity(hidden);
        for &tok in tokens {
            row.clear();
            let n = c.row_into_by_id(embed_id, "language_model.model.embed_tokens", tok as usize, &mut row)?;
            if n != hidden {
                return Err(format!("embed_tokens: expected {hidden}, got {n}"));
            }
            mtp.emb_scratch.extend_from_slice(&row);
        }
        let slots = count * cfg.top_k;
        mtp.ids_scratch.resize(slots, 0);
        if want_h_last {
            mtp.hout_scratch.resize(hidden, 0.0);
        }

        let gpu = c.gpu()?;
        let empty_bytes = MAX_RESIDENT_EXPERTS * 2 * std::mem::size_of::<u64>();
        let mut greedy_tok = 0u32;

        loop {
            let slabs = {
                let Some(cache) = c.slab_expert_cache() else {
                    return Err("Mistral 5 MTP requires an active slabbed expert cache (>= 64 MiB)".into());
                };
                let cid = cache.id();
                let slabs = cache.slab_handles().to_vec();
                let cur_gen = [
                    cache.key_generation(&mtp.experts.switch_names[0]),
                    cache.key_generation(&mtp.experts.switch_names[1]),
                ];
                if mtp.experts.cached_cid != cid || mtp.experts.cached_gen != cur_gen {
                    let mut addrs = [[0u64; 2]; MAX_RESIDENT_EXPERTS];
                    if let (Some(t0), Some(t1)) = (
                        cache.ready_addrs(&mtp.experts.switch_names[0]),
                        cache.ready_addrs(&mtp.experts.switch_names[1]),
                    ) {
                        for id in 0..MAX_RESIDENT_EXPERTS {
                            let (a0, l0) = t0[id];
                            let (a1, l1) = t1[id];
                            if a0 != 0 && a1 != 0 && l0 == mtp.experts.plane_bytes && l1 == mtp.experts.plane_bytes {
                                addrs[id] = [a0, a1];
                            }
                        }
                    }
                    let raw = unsafe {
                        std::slice::from_raw_parts(addrs.as_ptr().cast::<u8>(), empty_bytes)
                    };
                    mtp.experts.table_buf = gpu
                        .pack(empty_bytes / 4, raw, None, empty_bytes + 256)
                        .ok_or("failed to allocate Mistral 5 MTP expert table buffer")?;
                    mtp.experts.cached_cid = cid;
                    mtp.experts.cached_gen = cur_gen;
                }
                slabs
            };

            let eagle_linear = NativeProjection::matrix(&c.projection_matrix_by_id(mtp.eagle_linear_id.0, &mtp.eagle_linear_id.1)?)?;
            let qkv_proj = NativeProjection::matrix(&c.projection_matrix_by_id(mtp.qkv_id.0, &mtp.qkv_id.1)?)?;
            let o_proj = NativeProjection::matrix(&c.projection_matrix_by_id(mtp.o_id.0, &mtp.o_id.1)?)?;
            let idx_wq_b = match &mtp.idx_wq_b_id {
                Some((id, name)) => NativeProjection::matrix(&c.projection_matrix_by_id(*id, name)?)?,
                None => NativeProjection::zeroed(),
            };
            let idx_wk = match &mtp.idx_wk_id {
                Some((id, name)) => NativeProjection::matrix(&c.projection_matrix_by_id(*id, name)?)?,
                None => NativeProjection::zeroed(),
            };
            let idx_wproj = match &mtp.idx_wproj_id {
                Some((id, name)) => NativeProjection::matrix(&c.projection_matrix_by_id(*id, name)?)?,
                None => NativeProjection::zeroed(),
            };
            let moe_gate = NativeProjection::matrix(&c.projection_matrix_by_id(mtp.moe_gate_id.0, &mtp.moe_gate_id.1)?)?;
            let moe_down = NativeProjection::matrix(&c.projection_matrix_by_id(mtp.moe_down_id.0, &mtp.moe_down_id.1)?)?;
            let moe_up = NativeProjection::matrix(&c.projection_matrix_by_id(mtp.moe_up_id.0, &mtp.moe_up_id.1)?)?;
            let shared_w1 = NativeProjection::matrix(&c.projection_matrix_by_id(mtp.shared_w1_id.0, &mtp.shared_w1_id.1)?)?;
            let shared_w2 = NativeProjection::matrix(&c.projection_matrix_by_id(mtp.shared_w2_id.0, &mtp.shared_w2_id.1)?)?;

            let desc = M5MtpDesc {
                hidden: hidden as u32,
                heads: cfg.heads as u32,
                dim: cfg.dim as u32,
                idx_heads: idx_heads as u32,
                idx_dim: idx_dim as u32,
                idx_topk: cfg.index_topk as u32,
                has_indexer: u32::from(mtp.has_indexer),
                eps: cfg.eps,
                idx_eps: cfg.idx_eps,
                clamp_scale: cfg.clamp,
                routed_scale: cfg.scale,
                experts: cfg.experts as u32,
                top_k: cfg.top_k as u32,
                latent: cfg.latent as u32,
                moe_inter: moe_inter as u32,
                base_pos: base_pos as u32,
                kv_fp16: u32::from(c.kv_fp16()),
                do_greedy: u32::from(do_greedy),
                aux_buf: mtp.aux_buf.handle.as_ptr(),
                kv_buf: &mut mtp.kv_buf as *mut *mut c_void,
                idx_k_buf: &mut mtp.idx_k_buf as *mut *mut c_void,
                norm_e_off: mtp.norm_e_off,
                norm_h_off: mtp.norm_h_off,
                input_norm_off: mtp.input_norm_off,
                shortcut_norm_off: mtp.shortcut_norm_off,
                post_norm_off: mtp.post_norm_off,
                routed_norm_off: mtp.routed_norm_off,
                out_norm_off: mtp.out_norm_off,
                router_bias_off: mtp.router_bias_off,
                idx_qnorm_w_off: mtp.idx_qnorm_w_off,
                idx_qnorm_b_off: mtp.idx_qnorm_b_off,
                idx_knorm_w_off: mtp.idx_knorm_w_off,
                idx_knorm_b_off: mtp.idx_knorm_b_off,
                eagle_linear,
                qkv_proj,
                o_proj,
                idx_wq_b,
                idx_wk,
                idx_wproj,
                moe_gate,
                moe_down,
                moe_up,
                shared_w1,
                shared_w2,
                lm_head: lm_head_proj,
                expert_table_buf: mtp.experts.table_buf.handle.as_ptr(),
                embed_w_buf: ptr::null_mut(),
                embed_w_off: 0,
                embed_s_buf: ptr::null_mut(),
                embed_s_off: 0,
                embed_b_buf: ptr::null_mut(),
                embed_b_off: 0,
                embed_vocab: 0,
                embed_pad: 0,
            };

            let mut status = 0u32;
            let mut error = [0u8; 4096];
            let ok = unsafe {
                emlx_mistral5_mtp_step(
                    gpu.handle_ptr(),
                    &desc,
                    mtp.emb_scratch.as_ptr(),
                    h_in.as_ptr(),
                    count,
                    slabs.as_ptr(),
                    slabs.len(),
                    &mut status,
                    mtp.ids_scratch.as_mut_ptr(),
                    if want_h_last { mtp.hout_scratch.as_mut_ptr() } else { ptr::null_mut() },
                    if do_greedy { &mut greedy_tok } else { ptr::null_mut() },
                    error.as_mut_ptr().cast(),
                    error.len(),
                )
            };
            if !ok {
                return Err(metal_error(&error));
            }
            if (status & 4) != 0 {
                return Err("non-finite Mistral 5 MTP router logits".into());
            }
            if (status & 1) != 0 {
                let mut seen = [0u64; 8];
                let mut unique = Vec::with_capacity(slots);
                for &id in &mtp.ids_scratch[..slots] {
                    let idx = id as usize;
                    if idx >= cfg.experts {
                        return Err(format!("invalid Mistral 5 MTP expert id {id}"));
                    }
                    let word = &mut seen[idx >> 6];
                    let bit = 1u64 << (idx & 63);
                    if (*word & bit) == 0 {
                        *word |= bit;
                        unique.push(id);
                    }
                }
                let loaded = c.ensure_mxfp4_experts_resident_2(
                    &mtp.experts.switch_names,
                    &unique,
                    mtp.experts.plane_bytes,
                )?;
                if !loaded {
                    return Err(format!(
                        "Mistral 5 expert cache too small to hold {} MTP MXFP4 experts",
                        unique.len()
                    ));
                }
                continue;
            }
            c.touch_experts_2(&mtp.experts.switch_names, &mtp.ids_scratch[..slots])?;
            break;
        }
        let h_out = if want_h_last { mtp.hout_scratch.clone() } else { Vec::new() };
        Ok((do_greedy.then_some(greedy_tok), h_out))
    }

    fn flush_mtp_pending(&mut self, c: &Checkpoint, cfg: &Config, keep_at_most: usize) -> Result<(), String> {
        let hidden = cfg.hidden;
        // Fast zero-expert NAX KV sync when flushing prefix pairs before anchor_token!
        let n_pending = match &self.mtp {
            Some(m) if m.active => m.pending_tokens.len(),
            _ => return Ok(()),
        };
        if n_pending > keep_at_most && keep_at_most == 0 {
            if let Ok(gpu) = c.gpu() {
                if unsafe { emlx_m5_prefill_supported(gpu.handle_ptr()) } {
                    return self.flush_mtp_pending_kv_nax(c, cfg);
                }
            }
        }
        let step_cap = self.max_tile.min(M5_BATCH_TOKENS).max(1);
        loop {
            let len = match &self.mtp {
                Some(m) if m.active => m.pending_tokens.len(),
                _ => return Ok(()),
            };
            if len <= keep_at_most {
                return Ok(());
            }
            let take = (len - keep_at_most).min(step_cap);
            let (toks, h_in, base_pos) = {
                let m = self.mtp.as_mut().unwrap();
                let toks: Vec<u32> = m.pending_tokens.drain(..take).collect();
                let h_in: Vec<f32> = m.pending_hiddens.drain(..take * hidden).collect();
                let base = m.committed_pos;
                (toks, h_in, base)
            };
            let _ = self.run_mtp_batch(c, cfg, &toks, &h_in, base_pos, false, false)?;
            self.mtp.as_mut().unwrap().committed_pos += take;
        }
    }

    fn run_mtp_chain(
        &mut self,
        c: &Checkpoint,
        cfg: &Config,
        toks0: &[u32],
        h_in0: &[f32],
        base_pos0: usize,
        max_drafts: usize,
        embed_ptrs: [(*mut c_void, usize); 3],
        embed_vocab: usize,
    ) -> Result<Vec<u32>, String> {
        let hidden = cfg.hidden;
        let top_k = cfg.top_k;
        let lm_head_id = self.lm_head_id.ok_or("Mistral 5 MTP requires packed lm_head")?;
        let lm_head_proj = NativeProjection::matrix(&c.projection_matrix_by_id(lm_head_id, "language_model.lm_head")?)?;
        let embed_id = self.embed_id;
        let idx_heads = self.idx_heads;
        let idx_dim = self.idx_dim;
        let moe_inter = self.moe_inter;
        let gpu = c.gpu()?;
        let empty_bytes = MAX_RESIDENT_EXPERTS * 2 * std::mem::size_of::<u64>();

        let mut drafts = Vec::with_capacity(max_drafts);
        let mut cur_toks: Vec<u32> = toks0.to_vec();
        let mut cur_h: Vec<f32> = h_in0.to_vec();
        let mut cur_base = base_pos0;
        let mut committed_step0 = false;
        let mut next_tent_pos = base_pos0;
        let mut step_status = [0u32; 8];
        let mut draft_out = [0u32; 8];
        let mut resume_h = vec![0.0f32; hidden];

        while drafts.len() < max_drafts {
            let num_steps = (max_drafts - drafts.len()).min(8);
            let step0_count = cur_toks.len();
            let total_slots = (step0_count + num_steps - 1) * top_k;
            let mtp = self.mtp.as_mut().ok_or("Mistral 5 MTP unavailable")?;

            mtp.emb_scratch.clear();
            mtp.emb_scratch.reserve(step0_count * hidden);
            let mut row = Vec::with_capacity(hidden);
            for &tok in &cur_toks {
                row.clear();
                let n = c.row_into_by_id(embed_id, "language_model.model.embed_tokens", tok as usize, &mut row)?;
                if n != hidden {
                    return Err(format!("embed_tokens: expected {hidden}, got {n}"));
                }
                mtp.emb_scratch.extend_from_slice(&row);
            }
            mtp.ids_scratch.resize(total_slots, 0);

            let slabs = {
                let Some(cache) = c.slab_expert_cache() else {
                    return Err("Mistral 5 MTP requires an active slabbed expert cache (>= 64 MiB)".into());
                };
                let cid = cache.id();
                let slabs = cache.slab_handles().to_vec();
                let cur_gen = [
                    cache.key_generation(&mtp.experts.switch_names[0]),
                    cache.key_generation(&mtp.experts.switch_names[1]),
                ];
                if mtp.experts.cached_cid != cid || mtp.experts.cached_gen != cur_gen {
                    let mut addrs = [[0u64; 2]; MAX_RESIDENT_EXPERTS];
                    if let (Some(t0), Some(t1)) = (
                        cache.ready_addrs(&mtp.experts.switch_names[0]),
                        cache.ready_addrs(&mtp.experts.switch_names[1]),
                    ) {
                        for id in 0..MAX_RESIDENT_EXPERTS {
                            let (a0, l0) = t0[id];
                            let (a1, l1) = t1[id];
                            if a0 != 0 && a1 != 0 && l0 == mtp.experts.plane_bytes && l1 == mtp.experts.plane_bytes {
                                addrs[id] = [a0, a1];
                            }
                        }
                    }
                    let raw = unsafe {
                        std::slice::from_raw_parts(addrs.as_ptr().cast::<u8>(), empty_bytes)
                    };
                    mtp.experts.table_buf = gpu
                        .pack(empty_bytes / 4, raw, None, empty_bytes + 256)
                        .ok_or("failed to allocate Mistral 5 MTP expert table buffer")?;
                    mtp.experts.cached_cid = cid;
                    mtp.experts.cached_gen = cur_gen;
                }
                slabs
            };

            let eagle_linear = NativeProjection::matrix(&c.projection_matrix_by_id(mtp.eagle_linear_id.0, &mtp.eagle_linear_id.1)?)?;
            let qkv_proj = NativeProjection::matrix(&c.projection_matrix_by_id(mtp.qkv_id.0, &mtp.qkv_id.1)?)?;
            let o_proj = NativeProjection::matrix(&c.projection_matrix_by_id(mtp.o_id.0, &mtp.o_id.1)?)?;
            let idx_wq_b = match &mtp.idx_wq_b_id {
                Some((id, name)) => NativeProjection::matrix(&c.projection_matrix_by_id(*id, name)?)?,
                None => NativeProjection::zeroed(),
            };
            let idx_wk = match &mtp.idx_wk_id {
                Some((id, name)) => NativeProjection::matrix(&c.projection_matrix_by_id(*id, name)?)?,
                None => NativeProjection::zeroed(),
            };
            let idx_wproj = match &mtp.idx_wproj_id {
                Some((id, name)) => NativeProjection::matrix(&c.projection_matrix_by_id(*id, name)?)?,
                None => NativeProjection::zeroed(),
            };
            let moe_gate = NativeProjection::matrix(&c.projection_matrix_by_id(mtp.moe_gate_id.0, &mtp.moe_gate_id.1)?)?;
            let moe_down = NativeProjection::matrix(&c.projection_matrix_by_id(mtp.moe_down_id.0, &mtp.moe_down_id.1)?)?;
            let moe_up = NativeProjection::matrix(&c.projection_matrix_by_id(mtp.moe_up_id.0, &mtp.moe_up_id.1)?)?;
            let shared_w1 = NativeProjection::matrix(&c.projection_matrix_by_id(mtp.shared_w1_id.0, &mtp.shared_w1_id.1)?)?;
            let shared_w2 = NativeProjection::matrix(&c.projection_matrix_by_id(mtp.shared_w2_id.0, &mtp.shared_w2_id.1)?)?;

            let desc = M5MtpDesc {
                hidden: hidden as u32,
                heads: cfg.heads as u32,
                dim: cfg.dim as u32,
                idx_heads: idx_heads as u32,
                idx_dim: idx_dim as u32,
                idx_topk: cfg.index_topk as u32,
                has_indexer: u32::from(mtp.has_indexer),
                eps: cfg.eps,
                idx_eps: cfg.idx_eps,
                clamp_scale: cfg.clamp,
                routed_scale: cfg.scale,
                experts: cfg.experts as u32,
                top_k: top_k as u32,
                latent: cfg.latent as u32,
                moe_inter: moe_inter as u32,
                base_pos: cur_base as u32,
                kv_fp16: u32::from(c.kv_fp16()),
                do_greedy: 1,
                aux_buf: mtp.aux_buf.handle.as_ptr(),
                kv_buf: &mut mtp.kv_buf as *mut *mut c_void,
                idx_k_buf: &mut mtp.idx_k_buf as *mut *mut c_void,
                norm_e_off: mtp.norm_e_off,
                norm_h_off: mtp.norm_h_off,
                input_norm_off: mtp.input_norm_off,
                shortcut_norm_off: mtp.shortcut_norm_off,
                post_norm_off: mtp.post_norm_off,
                routed_norm_off: mtp.routed_norm_off,
                out_norm_off: mtp.out_norm_off,
                router_bias_off: mtp.router_bias_off,
                idx_qnorm_w_off: mtp.idx_qnorm_w_off,
                idx_qnorm_b_off: mtp.idx_qnorm_b_off,
                idx_knorm_w_off: mtp.idx_knorm_w_off,
                idx_knorm_b_off: mtp.idx_knorm_b_off,
                eagle_linear,
                qkv_proj,
                o_proj,
                idx_wq_b,
                idx_wk,
                idx_wproj,
                moe_gate,
                moe_down,
                moe_up,
                shared_w1,
                shared_w2,
                lm_head: lm_head_proj,
                expert_table_buf: mtp.experts.table_buf.handle.as_ptr(),
                embed_w_buf: embed_ptrs[0].0,
                embed_w_off: embed_ptrs[0].1,
                embed_s_buf: embed_ptrs[1].0,
                embed_s_off: embed_ptrs[1].1,
                embed_b_buf: embed_ptrs[2].0,
                embed_b_off: embed_ptrs[2].1,
                embed_vocab: embed_vocab as u32,
                embed_pad: 0,
            };

            let mut error = [0u8; 4096];
            let ok = unsafe {
                emlx_mistral5_mtp_chain(
                    gpu.handle_ptr(),
                    &desc,
                    mtp.emb_scratch.as_ptr(),
                    cur_h.as_ptr(),
                    step0_count,
                    num_steps,
                    slabs.as_ptr(),
                    slabs.len(),
                    step_status.as_mut_ptr(),
                    mtp.ids_scratch.as_mut_ptr(),
                    draft_out.as_mut_ptr(),
                    resume_h.as_mut_ptr(),
                    error.as_mut_ptr().cast(),
                    error.len(),
                )
            };
            if !ok {
                return Err(metal_error(&error));
            }

            let mut missed_step: Option<(usize, usize, usize)> = None;
            for s in 0..num_steps {
                let st = step_status[s];
                let s_off = if s == 0 { 0 } else { (step0_count + s - 1) * top_k };
                let s_len = if s == 0 { step0_count * top_k } else { top_k };
                if (st & 4) != 0 {
                    return Err("non-finite Mistral 5 MTP router logits".into());
                }
                if (st & 1) != 0 {
                    missed_step = Some((s, s_off, s_len));
                    break;
                }
                if (st & 2) != 0 {
                    break;
                }
                c.touch_experts_2(&mtp.experts.switch_names, &mtp.ids_scratch[s_off..s_off + s_len])?;
                if !committed_step0 {
                    mtp.committed_pos += step0_count;
                    committed_step0 = true;
                    next_tent_pos = mtp.committed_pos;
                } else {
                    next_tent_pos += 1;
                }
                drafts.push(draft_out[s]);
            }

            if let Some((ms, s_off, s_len)) = missed_step {
                let mut seen = [0u64; 8];
                let mut unique = Vec::with_capacity(s_len);
                for &id in &mtp.ids_scratch[s_off..s_off + s_len] {
                    let idx = id as usize;
                    if idx >= cfg.experts {
                        return Err(format!("invalid Mistral 5 MTP expert id {id}"));
                    }
                    let word = &mut seen[idx >> 6];
                    let bit = 1u64 << (idx & 63);
                    if (*word & bit) == 0 {
                        *word |= bit;
                        unique.push(id);
                    }
                }
                let loaded = c.ensure_mxfp4_experts_resident_2(
                    &mtp.experts.switch_names,
                    &unique,
                    mtp.experts.plane_bytes,
                )?;
                if !loaded {
                    return Err(format!(
                        "Mistral 5 expert cache too small to hold {} MTP MXFP4 experts",
                        unique.len()
                    ));
                }
                if ms > 0 {
                    cur_toks.clear();
                    cur_toks.push(*drafts.last().ok_or("missing prior MTP draft token")?);
                    cur_h.clear();
                    cur_h.extend_from_slice(&resume_h);
                    cur_base = next_tent_pos;
                }
                continue;
            }
            break;
        }
        Ok(drafts)
    }

    fn propose_mtp_batch(
        c: &Checkpoint,
        cfg: &Config,
        rows: &mut [(&mut Self, u32, usize)],
        embed_ptrs: [(*mut c_void, usize); 3],
        embed_vocab: usize,
    ) -> Result<Vec<Vec<u32>>, String> {
        let seq_count = rows.len();
        if seq_count == 0 {
            return Ok(Vec::new());
        }
        let hidden = cfg.hidden;
        let top_k = cfg.top_k;
        let gpu = c.gpu()?;
        let empty_bytes = MAX_RESIDENT_EXPERTS * 2 * std::mem::size_of::<u64>();

        // 1. Flush each sequence's excess pending prefix and collect its step-0 tokens + hiddens.
        let mut cur_toks: Vec<Vec<u32>> = Vec::with_capacity(seq_count);
        let mut cur_h: Vec<Vec<f32>> = Vec::with_capacity(seq_count);
        let mut cur_base: Vec<usize> = Vec::with_capacity(seq_count);
        let mut target_drafts: Vec<usize> = Vec::with_capacity(seq_count);
        let mut drafts: Vec<Vec<u32>> = Vec::with_capacity(seq_count);
        let mut committed_step0 = vec![false; seq_count];

        for (seq_gpu, anchor, max_drafts) in rows.iter_mut() {
            if seq_gpu.mtp.as_ref().is_some_and(|m| m.pending_tokens.len() >= 2) {
                seq_gpu.flush_mtp_pending(c, cfg, 0)?;
            }
            if let Some(m) = &mut seq_gpu.mtp {
                if let Some(prev_h) = m.last_target_h.take() {
                    m.pending_tokens.push(*anchor);
                    m.pending_hiddens.extend_from_slice(&prev_h);
                }
            }
            let step_cap = seq_gpu.max_tile.min(M5_BATCH_TOKENS).max(1);
            seq_gpu.flush_mtp_pending(c, cfg, step_cap)?;
            let m = seq_gpu.mtp.as_mut().ok_or("Mistral 5 MTP unavailable")?;
            cur_toks.push(std::mem::take(&mut m.pending_tokens));
            cur_h.push(std::mem::take(&mut m.pending_hiddens));
            cur_base.push(m.committed_pos);
            target_drafts.push(*max_drafts);
            drafts.push(Vec::with_capacity(*max_drafts));
        }

        let embed_id = rows[0].0.embed_id;
        let idx_heads = rows[0].0.idx_heads;
        let idx_dim = rows[0].0.idx_dim;
        let moe_inter = rows[0].0.moe_inter;
        let lm_head_id = rows[0].0.lm_head_id.ok_or("Mistral 5 MTP requires packed lm_head")?;
        let lm_head_proj = NativeProjection::matrix(
            &c.projection_matrix_by_id(lm_head_id, "language_model.lm_head")?,
        )?;

        let mut emb_concat = Vec::new();
        let mut h_concat = Vec::new();
        let mut row_scratch = Vec::with_capacity(hidden);
        let mut ids_scratch = Vec::new();
        let mut next_tent_pos = cur_base.clone();

        loop {
            let max_steps = (0..seq_count)
                .map(|s| target_drafts[s].saturating_sub(drafts[s].len()))
                .max()
                .unwrap_or(0);
            if max_steps == 0 {
                break;
            }
            // Active sequences still needing drafts in this pass (preserve original indices).
            let active_idx: Vec<usize> = (0..seq_count)
                .filter(|&s| drafts[s].len() < target_drafts[s])
                .collect();
            let active_n = active_idx.len();

            // Build concatenated step-0 emb_in, h_in, and M5MtpSeqSpan table.
            emb_concat.clear();
            h_concat.clear();
            let mut spans = Vec::with_capacity(active_n);
            let mut step0_count = 0usize;
            for &s in &active_idx {
                let tlen = cur_toks[s].len();
                let rem_steps = target_drafts[s] - drafts[s].len();
                spans.push(M5MtpSeqSpan {
                    tok_off: step0_count as u32,
                    tok_len: tlen as u32,
                    base_pos: cur_base[s] as u32,
                    num_steps: rem_steps as u32,
                });
                for &tok in &cur_toks[s] {
                    row_scratch.clear();
                    let n = c.row_into_by_id(embed_id, "language_model.model.embed_tokens", tok as usize, &mut row_scratch)?;
                    if n != hidden {
                        return Err(format!("embed_tokens: expected {hidden}, got {n}"));
                    }
                    emb_concat.extend_from_slice(&row_scratch);
                }
                h_concat.extend_from_slice(&cur_h[s]);
                step0_count += tlen;
            }

            let total_slots = (step0_count + (max_steps - 1) * active_n) * top_k;
            ids_scratch.resize(total_slots, 0);
            let mut step_status = vec![0u32; max_steps];
            let mut draft_out = vec![0u32; active_n * max_steps];
            let mut resume_h = vec![0.0f32; active_n * hidden];

            // Sync shared MTP expert table on lead sequence (all sequences share the same switch names).
            let (slabs, desc) = {
                let lead = rows[active_idx[0]].0.mtp.as_mut().ok_or("Mistral 5 MTP unavailable")?;
                let slabs = {
                    let Some(cache) = c.slab_expert_cache() else {
                        return Err("Mistral 5 MTP requires an active slabbed expert cache (>= 64 MiB)".into());
                    };
                    let cid = cache.id();
                    let slabs = cache.slab_handles().to_vec();
                    let cur_gen = [
                        cache.key_generation(&lead.experts.switch_names[0]),
                        cache.key_generation(&lead.experts.switch_names[1]),
                    ];
                    if lead.experts.cached_cid != cid || lead.experts.cached_gen != cur_gen {
                        let mut addrs = [[0u64; 2]; MAX_RESIDENT_EXPERTS];
                        if let (Some(t0), Some(t1)) = (
                            cache.ready_addrs(&lead.experts.switch_names[0]),
                            cache.ready_addrs(&lead.experts.switch_names[1]),
                        ) {
                            for id in 0..MAX_RESIDENT_EXPERTS {
                                let (a0, l0) = t0[id];
                                let (a1, l1) = t1[id];
                                if a0 != 0 && a1 != 0 && l0 == lead.experts.plane_bytes && l1 == lead.experts.plane_bytes {
                                    addrs[id] = [a0, a1];
                                }
                            }
                        }
                        let raw = unsafe {
                            std::slice::from_raw_parts(addrs.as_ptr().cast::<u8>(), empty_bytes)
                        };
                        lead.experts.table_buf = gpu
                            .pack(empty_bytes / 4, raw, None, empty_bytes + 256)
                            .ok_or("failed to allocate Mistral 5 MTP expert table buffer")?;
                        lead.experts.cached_cid = cid;
                        lead.experts.cached_gen = cur_gen;
                    }
                    slabs
                };

                let eagle_linear = NativeProjection::matrix(&c.projection_matrix_by_id(lead.eagle_linear_id.0, &lead.eagle_linear_id.1)?)?;
                let qkv_proj = NativeProjection::matrix(&c.projection_matrix_by_id(lead.qkv_id.0, &lead.qkv_id.1)?)?;
                let o_proj = NativeProjection::matrix(&c.projection_matrix_by_id(lead.o_id.0, &lead.o_id.1)?)?;
                let idx_wq_b = match &lead.idx_wq_b_id {
                    Some((id, name)) => NativeProjection::matrix(&c.projection_matrix_by_id(*id, name)?)?,
                    None => NativeProjection::zeroed(),
                };
                let idx_wk = match &lead.idx_wk_id {
                    Some((id, name)) => NativeProjection::matrix(&c.projection_matrix_by_id(*id, name)?)?,
                    None => NativeProjection::zeroed(),
                };
                let idx_wproj = match &lead.idx_wproj_id {
                    Some((id, name)) => NativeProjection::matrix(&c.projection_matrix_by_id(*id, name)?)?,
                    None => NativeProjection::zeroed(),
                };
                let moe_gate = NativeProjection::matrix(&c.projection_matrix_by_id(lead.moe_gate_id.0, &lead.moe_gate_id.1)?)?;
                let moe_down = NativeProjection::matrix(&c.projection_matrix_by_id(lead.moe_down_id.0, &lead.moe_down_id.1)?)?;
                let moe_up = NativeProjection::matrix(&c.projection_matrix_by_id(lead.moe_up_id.0, &lead.moe_up_id.1)?)?;
                let shared_w1 = NativeProjection::matrix(&c.projection_matrix_by_id(lead.shared_w1_id.0, &lead.shared_w1_id.1)?)?;
                let shared_w2 = NativeProjection::matrix(&c.projection_matrix_by_id(lead.shared_w2_id.0, &lead.shared_w2_id.1)?)?;

                let desc = M5MtpDesc {
                    hidden: hidden as u32,
                    heads: cfg.heads as u32,
                    dim: cfg.dim as u32,
                    idx_heads: idx_heads as u32,
                    idx_dim: idx_dim as u32,
                    idx_topk: cfg.index_topk as u32,
                    has_indexer: u32::from(lead.has_indexer),
                    eps: cfg.eps,
                    idx_eps: cfg.idx_eps,
                    clamp_scale: cfg.clamp,
                    routed_scale: cfg.scale,
                    experts: cfg.experts as u32,
                    top_k: top_k as u32,
                    latent: cfg.latent as u32,
                    moe_inter: moe_inter as u32,
                    base_pos: 0,
                    kv_fp16: u32::from(c.kv_fp16()),
                    do_greedy: 1,
                    aux_buf: lead.aux_buf.handle.as_ptr(),
                    kv_buf: ptr::null_mut(),
                    idx_k_buf: ptr::null_mut(),
                    norm_e_off: lead.norm_e_off,
                    norm_h_off: lead.norm_h_off,
                    input_norm_off: lead.input_norm_off,
                    shortcut_norm_off: lead.shortcut_norm_off,
                    post_norm_off: lead.post_norm_off,
                    routed_norm_off: lead.routed_norm_off,
                    out_norm_off: lead.out_norm_off,
                    router_bias_off: lead.router_bias_off,
                    idx_qnorm_w_off: lead.idx_qnorm_w_off,
                    idx_qnorm_b_off: lead.idx_qnorm_b_off,
                    idx_knorm_w_off: lead.idx_knorm_w_off,
                    idx_knorm_b_off: lead.idx_knorm_b_off,
                    eagle_linear,
                    qkv_proj,
                    o_proj,
                    idx_wq_b,
                    idx_wk,
                    idx_wproj,
                    moe_gate,
                    moe_down,
                    moe_up,
                    shared_w1,
                    shared_w2,
                    lm_head: lm_head_proj,
                    expert_table_buf: lead.experts.table_buf.handle.as_ptr(),
                    embed_w_buf: embed_ptrs[0].0,
                    embed_w_off: embed_ptrs[0].1,
                    embed_s_buf: embed_ptrs[1].0,
                    embed_s_off: embed_ptrs[1].1,
                    embed_b_buf: embed_ptrs[2].0,
                    embed_b_off: embed_ptrs[2].1,
                    embed_vocab: embed_vocab as u32,
                    embed_pad: 0,
                };
                (slabs, desc)
            };

            let mut seq_kv_bufs: Vec<*mut c_void> = Vec::with_capacity(active_n);
            let mut seq_idx_k_bufs: Vec<*mut c_void> = Vec::with_capacity(active_n);
            for &s in &active_idx {
                let m = rows[s].0.mtp.as_ref().ok_or("Mistral 5 MTP unavailable")?;
                seq_kv_bufs.push(m.kv_buf);
                seq_idx_k_bufs.push(m.idx_k_buf);
            }

            let mut error = [0u8; 4096];
            let ok = unsafe {
                emlx_mistral5_mtp_chain_batch(
                    gpu.handle_ptr(),
                    &desc,
                    spans.as_ptr(),
                    active_n,
                    seq_kv_bufs.as_mut_ptr(),
                    seq_idx_k_bufs.as_mut_ptr(),
                    emb_concat.as_ptr(),
                    h_concat.as_ptr(),
                    step0_count,
                    max_steps,
                    slabs.as_ptr(),
                    slabs.len(),
                    step_status.as_mut_ptr(),
                    ids_scratch.as_mut_ptr(),
                    draft_out.as_mut_ptr(),
                    resume_h.as_mut_ptr(),
                    error.as_mut_ptr().cast(),
                    error.len(),
                )
            };
            for (ai, &s) in active_idx.iter().enumerate() {
                if let Some(m) = rows[s].0.mtp.as_mut() {
                    m.kv_buf = seq_kv_bufs[ai];
                    m.idx_k_buf = seq_idx_k_bufs[ai];
                }
            }
            if !ok {
                return Err(metal_error(&error));
            }

            let switch_names = rows[active_idx[0]].0.mtp.as_ref().unwrap().experts.switch_names.clone();
            let plane_bytes = rows[active_idx[0]].0.mtp.as_ref().unwrap().experts.plane_bytes;
            let mut missed_step: Option<(usize, usize, usize)> = None;
            for step in 0..max_steps {
                let st = step_status[step];
                let s_off = if step == 0 { 0 } else { (step0_count + (step - 1) * active_n) * top_k };
                let s_len = if step == 0 { step0_count * top_k } else { active_n * top_k };
                if (st & 4) != 0 {
                    return Err("non-finite Mistral 5 batched MTP router logits".into());
                }
                if (st & 1) != 0 {
                    missed_step = Some((step, s_off, s_len));
                    break;
                }
                if (st & 2) != 0 {
                    break;
                }
                c.touch_experts_2(&switch_names, &ids_scratch[s_off..s_off + s_len])?;
                for (ai, &s) in active_idx.iter().enumerate() {
                    if step < spans[ai].num_steps as usize {
                        if !committed_step0[s] {
                            let m = rows[s].0.mtp.as_mut().unwrap();
                            m.committed_pos += spans[ai].tok_len as usize;
                            committed_step0[s] = true;
                            next_tent_pos[s] = m.committed_pos;
                        } else {
                            next_tent_pos[s] += 1;
                        }
                        drafts[s].push(draft_out[ai * max_steps + step]);
                    }
                }
            }

            if let Some((ms, s_off, s_len)) = missed_step {
                let mut seen = [0u64; 8];
                let mut unique = Vec::with_capacity(s_len);
                for &id in &ids_scratch[s_off..s_off + s_len] {
                    let idx = id as usize;
                    if idx >= cfg.experts {
                        return Err(format!("invalid Mistral 5 batched MTP expert id {id}"));
                    }
                    let word = &mut seen[idx >> 6];
                    let bit = 1u64 << (idx & 63);
                    if (*word & bit) == 0 {
                        *word |= bit;
                        unique.push(id);
                    }
                }
                let loaded = c.ensure_mxfp4_experts_resident_2(&switch_names, &unique, plane_bytes)?;
                if !loaded {
                    return Err(format!(
                        "Mistral 5 expert cache too small to hold {} batched MTP MXFP4 experts",
                        unique.len()
                    ));
                }
                if ms > 0 {
                    for (ai, &s) in active_idx.iter().enumerate() {
                        if drafts[s].len() < target_drafts[s] {
                            cur_toks[s].clear();
                            cur_toks[s].push(*drafts[s].last().ok_or("missing prior batched MTP draft token")?);
                            cur_h[s].clear();
                            cur_h[s].extend_from_slice(&resume_h[ai * hidden..(ai + 1) * hidden]);
                            cur_base[s] = next_tent_pos[s];
                        }
                    }
                }
                continue;
            }
            break;
        }
        Ok(drafts)
    }

    fn propose_mtp(
        &mut self,
        c: &Checkpoint,
        cfg: &Config,
        anchor_token: u32,
        max_drafts: usize,
    ) -> Result<Vec<u32>, String> {
        if max_drafts == 0 {
            return Ok(Vec::new());
        }
        // Flush any prior prefix tokens FIRST via zero-expert NAX KV sync (or bounded
        // max_tile chunks) before appending anchor_token, so Pass 0 only needs at most
        // 1 token's MXFP4 experts (<= 10 experts = 31 MiB) even under tight cache caps!
        let has_prev = self.mtp.as_ref().is_some_and(|m| m.active && m.last_target_h.is_some());
        if !has_prev {
            return Ok(Vec::new());
        }
        if self.mtp.as_ref().is_some_and(|m| m.pending_tokens.len() >= 2) {
            self.flush_mtp_pending(c, cfg, 0)?;
        }
        if let Some(m) = &mut self.mtp {
            if let Some(prev_h) = m.last_target_h.take() {
                m.pending_tokens.push(anchor_token);
                m.pending_hiddens.extend_from_slice(&prev_h);
            }
        }
        let step_cap = self.max_tile.min(M5_BATCH_TOKENS).max(1);
        self.flush_mtp_pending(c, cfg, step_cap)?;
        let (toks, h_in, base_pos) = {
            let m = self.mtp.as_mut().unwrap();
            let toks = std::mem::take(&mut m.pending_tokens);
            let h_in = std::mem::take(&mut m.pending_hiddens);
            (toks, h_in, m.committed_pos)
        };
        // Fast fused single-CB multi-step chain using zero-copy mmap embed_tokens!
        if max_drafts <= 8 && std::env::var_os("EMLX_M5_NO_MTP_CHAIN").is_none() {
            if let Some((ptrs, vocab, cols)) = c.q8_affine_mmap_ptrs("language_model.model.embed_tokens")? {
                if cols == cfg.hidden {
                    return self.run_mtp_chain(c, cfg, &toks, &h_in, base_pos, max_drafts, ptrs, vocab);
                }
            }
        }
        let n_commit = toks.len();
        let (d1_opt, mut cur_h) = self.run_mtp_batch(
            c, cfg, &toks, &h_in, base_pos, true, max_drafts > 1,
        )?;
        self.mtp.as_mut().unwrap().committed_pos += n_commit;
        let d1 = d1_opt.ok_or("missing Mistral 5 MTP draft token")?;
        let mut drafts = Vec::with_capacity(max_drafts);
        drafts.push(d1);
        let mut cur_tok = d1;
        let mut tent_pos = self.mtp.as_ref().unwrap().committed_pos;
        for step in 1..max_drafts {
            let want_h = step + 1 < max_drafts;
            let (dn_opt, next_h) = self.run_mtp_batch(
                c, cfg, &[cur_tok], &cur_h, tent_pos, true, want_h,
            )?;
            let dn = dn_opt.ok_or("missing Mistral 5 MTP recursive draft token")?;
            drafts.push(dn);
            cur_tok = dn;
            cur_h = next_h;
            tent_pos += 1;
        }
        Ok(drafts)
    }

    fn verify_greedy_mtp(
        &mut self,
        c: &Checkpoint,
        cfg: &Config,
        tokens: &[u32],
        start_pos: usize,
    ) -> Result<(Vec<u32>, usize), String> {
        let count = tokens.len();
        if count < 2 || count > self.max_tile {
            return Err("invalid Mistral 5 verification window".into());
        }
        let hidden = cfg.hidden;
        let res = self.forward_tile_ext(
            c, cfg, tokens, start_pos, true, true, false, true,
        );
        let (greedy_ids, greedy_ok) = match res {
            Ok((ids, true)) => (ids, true),
            _ => {
                // Bad speculative suffix (e.g. non-finite activation from a wild draft):
                // defer pre-window GDP snapshot 0 restore into the retry of tokens[..1].
                let all_snapped = self.layers.iter()
                    .filter(|l| l.attn_kind == 0)
                    .all(|l| !l.snap_buf.is_null() && !l.state_buf.is_null());
                if all_snapped {
                    self.pending_gdp_restore = Some(0);
                    let (_, tok) = self.forward_tile(c, cfg, &tokens[..1], start_pos, true, true)?;
                    let id = tok.ok_or("missing fallback greedy token")?;
                    return Ok((vec![id], 1));
                }
                return Err("Mistral 5 verification failed before GDP snapshot".into());
            }
        };
        let _ = greedy_ok;
        let accepted = greedy_ids[..count]
            .iter()
            .zip(&tokens[1..])
            .take_while(|(a, b)| a == b)
            .count();
        let keep = accepted + 1;
        let ids = greedy_ids[..keep].to_vec();
        if keep < count {
            // Defer GDP snapshot restore to the start of the next forward CB (zero extra GPU wait!).
            self.pending_gdp_restore = Some(keep);
        }
        if let Some(mtp) = &mut self.mtp {
            if mtp.active {
                if let Some(prev_h) = mtp.last_target_h.take() {
                    mtp.pending_tokens.push(tokens[0]);
                    mtp.pending_hiddens.extend_from_slice(&prev_h);
                }
                for i in 1..keep {
                    mtp.pending_tokens.push(tokens[i]);
                    mtp.pending_hiddens.extend_from_slice(&self.final_buf[(i - 1) * hidden..i * hidden]);
                }
                mtp.last_target_h = Some(self.final_buf[(keep - 1) * hidden..keep * hidden].to_vec());
            }
        }
        Ok((ids, 0))
    }
}

fn vector_cached<'a>(c: &'a Checkpoint, name: &str, len: usize) -> Result<Cow<'a, [f32]>, String> {
    let shape = c.shape(name)?;
    if shape != [len] {
        return Err(format!("{name}: expected [{len}], got {shape:?}"));
    }
    c.cached_values(name)
}

fn check_len(name: &str, x: &[f32], expected: usize) -> Result<(), String> {
    if x.len() != expected {
        return Err(format!("{name}: expected {expected} elements, got {}", x.len()));
    }
    Ok(())
}

fn vector<'a>(c: &'a Checkpoint, name: &str, len: usize) -> Result<Cow<'a, [f32]>, String> {
    vector_cached(c, name, len)
}

fn rms_norm(x: &mut [f32], weights: &[f32], eps: f32) {
    let inv = (dot(x, x) / x.len() as f32 + eps).sqrt().recip();
    for (v, w) in x.iter_mut().zip(weights) {
        *v *= inv * w;
    }
}

fn read_normed(
    c: &Checkpoint,
    cfg: &Config,
    streams: &[Vec<f32>],
    base: &str,
    norm: &str,
) -> Result<Vec<f32>, String> {
    let logits = vector(c, &format!("{base}.read_logit"), cfg.streams)?;
    let weights = vector(c, &format!("{norm}.weight"), cfg.hidden)?;
    let mut x = read_streams(streams, &logits);
    rms_norm(&mut x, &weights, cfg.eps);
    Ok(x)
}

fn write(
    c: &Checkpoint,
    cfg: &Config,
    streams: &mut [Vec<f32>],
    base: &str,
    update: &[f32],
) -> Result<(), String> {
    check_len(base, update, cfg.hidden)?;
    let gains = vector(c, &format!("{base}.write_logit"), cfg.streams)?;
    let retention = vector(c, &format!("{base}.retention_logit"), cfg.streams)?;
    write_streams(streams, update, &gains, &retention, cfg.max_forget);
    Ok(())
}

impl Layer {
    fn forward(
        &mut self,
        c: &Checkpoint,
        cfg: &Config,
        base: &str,
        streams: &mut [Vec<f32>],
    ) -> Result<(), String> {
        let attn = format!("{base}.self_attn");
        let residual = format!("{base}.attention_wide_residual");
        let mlp = format!("{base}.mlp");
        let input = read_normed(c, cfg, streams, &residual, &format!("{base}.input_layernorm"))?;
        let mixed = match &mut self.attention {
            Attention::Full(kv) => {
                let qkv = c.linear(&format!("{attn}.qkv_proj"), &input)?;
                check_len(&attn, &qkv, (cfg.heads + 2) * cfg.dim)?;
                kv.attend(&qkv, cfg.dim)
            }
            Attention::Linear(gdp) => gdp.forward(c, cfg, &attn, &input)?,
        };
        let update = c.linear(&format!("{attn}.o_proj"), &mixed)?;

        // Routed experts see the pre-attention streams through a separate
        // shortcut. Only the shared expert reads the post-attention streams.
        let routed = if matches!(self.ffn, Ffn::Moe) {
            let shortcut = read_normed(
                c,
                cfg,
                streams,
                &format!("{mlp}.shortcut_wide_residual"),
                &format!("{mlp}.shortcut_norm"),
            )?;
            Some(routed_experts(c, cfg, &mlp, &shortcut)?)
        } else {
            None
        };
        write(c, cfg, streams, &residual, &update)?;
        if matches!(self.ffn, Ffn::None) {
            return Ok(());
        }
        let residual = format!("{base}.ffn_wide_residual");
        let x = read_normed(c, cfg, streams, &residual, &format!("{base}.post_attention_layernorm"))?;
        let dense = if routed.is_some() {
            format!("{mlp}.shared_experts")
        } else {
            mlp
        };
        let mut h = c.linear(&format!("{dense}.w1"), &x)?;
        activate(&mut h, cfg.clamp);
        let mut output = c.linear(&format!("{dense}.w2"), &h)?;
        if let Some(routed) = routed {
            accumulate(&mut output, &routed, 1.);
        }
        write(c, cfg, streams, &residual, &output)
    }
}

fn routed_experts(
    c: &Checkpoint,
    cfg: &Config,
    base: &str,
    shortcut: &[f32],
) -> Result<Vec<f32>, String> {
    let [logits, latent] = c.linears([
        format!("{base}.gate"), format!("{base}.routed_expert_down_proj"),
    ], shortcut)?;
    check_len(base, &logits, cfg.experts)?;
    let bias = vector(c, &format!("{base}.router_biases"), cfg.experts)?;
    check_len(base, &latent, cfg.latent)?;
    let mut mixture = vec![0.; cfg.latent];
    let w1 = format!("{base}.switch_mlp.w1");
    let w2 = format!("{base}.switch_mlp.w2");
    let selected = route(&logits, &bias, cfg.top_k, cfg.scale);
    for chunk in selected.chunks(16) {
        for name in [&w1, &w2] {
            for &(id, _) in chunk { c.prefetch_expert(name, id)?; }
        }
        let jobs: Vec<_> = chunk.iter().map(|&(id, _)| {
            (w1.as_str(), Some(id), latent.as_slice())
        }).collect();
        let mut hidden = c.project_many(&jobs)?;
        for h in &mut hidden { activate(h, cfg.clamp); }
        let jobs: Vec<_> = chunk.iter().zip(&hidden).map(|(&(id, _), h)| {
            (w2.as_str(), Some(id), h.as_slice())
        }).collect();
        for (&(_, weight), result) in chunk.iter().zip(c.project_many(&jobs)?) {
            check_len(&w2, &result, cfg.latent)?;
            accumulate(&mut mixture, &result, weight);
        }
    }
    let weights = vector(c, &format!("{base}.routed_expert_norm.weight"), cfg.latent)?;
    rms_norm(&mut mixture, &weights, cfg.eps);
    let output = c.linear(&format!("{base}.routed_expert_up_proj"), &mixture)?;
    check_len(base, &output, cfg.hidden)?;
    Ok(output)
}

struct Gdp {
    conv: Vec<f32>,
    history: Vec<f32>,
    state: Vec<f32>,
    a_log: Vec<f32>,
    dt_bias: Vec<f32>,
    o_norm: Vec<f32>,
}

impl Gdp {
    fn new(c: &Checkpoint, cfg: &Config, base: &str) -> Result<Self, String> {
        let name = format!("{base}.conv1d.weight");
        let channels = cfg.channels();
        let heads = cfg.linear_heads;
        if c.shape(&name)? != [channels, cfg.kernel, 1] {
            return Err(format!(
                "{name}: expected MLX depthwise kernel [{channels}, {}, 1]",
                cfg.kernel
            ));
        }
        Ok(Self {
            conv: c.values(&name)?,
            history: vec![0.; channels * (cfg.kernel - 1)],
            state: vec![0.; heads * cfg.dk * cfg.dv],
            a_log: vector(c, &format!("{base}.A_log"), heads)?.into_owned(),
            dt_bias: vector(c, &format!("{base}.dt_bias"), heads)?.into_owned(),
            o_norm: vector(c, &format!("{base}.o_norm.weight"), heads * cfg.dv)?.into_owned(),
        })
    }

    fn forward(
        &mut self,
        c: &Checkpoint,
        cfg: &Config,
        base: &str,
        x: &[f32],
    ) -> Result<Vec<f32>, String> {
        let heads = cfg.linear_heads;
        let [mut packed, params] = c.linears([
            format!("{base}.wqkv_gate"), format!("{base}.w_decay_beta"),
        ], x)?;
        check_len(base, &packed, cfg.channels() + heads * cfg.dv)?;
        check_len(base, &params, heads * (1 + cfg.steps))?;
        let (decays, betas) = params.split_at(heads);
        let (qkv, gate) = packed.split_at_mut(cfg.channels());
        convolve(qkv, &self.conv, &mut self.history);
        let (queries, kv) = qkv.split_at_mut(heads * cfg.dk);
        let (keys, values) = kv.split_at_mut(heads * cfg.steps * cfg.dk);
        let mut output = vec![0.; heads * cfg.dv];
        for (h, out) in output.chunks_exact_mut(cfg.dv).enumerate() {
            // K, V, beta are head-major, then Householder step, then channel.
            let head = |width| h * width..(h + 1) * width;
            delta_product(
                &mut self.state[head(cfg.dv * cfg.dk)],
                &queries[head(cfg.dk)],
                &mut keys[head(cfg.steps * cfg.dk)],
                &values[head(cfg.steps * cfg.dv)],
                decay(decays[h], self.dt_bias[h], self.a_log[h]),
                &betas[head(cfg.steps)],
                out,
            );
        }
        gated_norm(&mut output, gate, &self.o_norm, cfg.dv, cfg.eps);
        Ok(output)
    }
}

fn gated_norm(output: &mut [f32], gate: &[f32], weights: &[f32], dim: usize, eps: f32) {
    for (y, &z) in output.iter_mut().zip(gate) {
        *y *= silu(z);
    }
    for (x, w) in output.chunks_exact_mut(dim).zip(weights.chunks_exact(dim)) {
        rms_norm(x, w, eps);
    }
}

fn sigmoid(x: f32) -> f32 {
    1. / (1. + (-x).exp())
}

fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

fn dot(x: &[f32], y: &[f32]) -> f32 {
    x.iter().zip(y).map(|(a, b)| a * b).sum()
}

fn accumulate(dst: &mut [f32], src: &[f32], scale: f32) {
    for (x, y) in dst.iter_mut().zip(src) {
        *x += scale * y;
    }
}

fn read_streams(streams: &[Vec<f32>], logits: &[f32]) -> Vec<f32> {
    let mut read = vec![0.; streams[0].len()];
    for (stream, &logit) in streams.iter().zip(logits) {
        accumulate(&mut read, stream, sigmoid(logit));
    }
    read
}

fn write_streams(
    streams: &mut [Vec<f32>],
    update: &[f32],
    write: &[f32],
    retention: &[f32],
    max_forget: f32,
) {
    for (i, stream) in streams.iter_mut().enumerate() {
        let keep = 1. - max_forget * sigmoid(-retention[i]);
        let gain = 2. * sigmoid(write[i]);
        for (x, y) in stream.iter_mut().zip(update) {
            *x = keep * *x + gain * y;
        }
    }
}

fn activate(x: &mut [f32], clamp: f32) {
    for v in x {
        *v = (clamp * (v.max(0.) / clamp).tanh()).powi(2);
    }
}

fn route(logits: &[f32], bias: &[f32], k: usize, scale: f32) -> Vec<(usize, f32)> {
    let mut routes: Vec<_> = logits.iter().map(|&z| sigmoid(z)).enumerate().collect();
    // Load-balancing bias changes selection only, not the mixture weights.
    routes.sort_by(|&(i, a), &(j, b)| (b + bias[j]).total_cmp(&(a + bias[i])));
    routes.truncate(k);
    let sum = routes.iter().map(|r| r.1).sum::<f32>().max(1e-20);
    for (_, weight) in &mut routes {
        *weight = *weight / sum * scale;
    }
    routes
}

#[derive(Default)]
struct Kv {
    keys: Vec<f32>,
    values: Vec<f32>,
}

impl Kv {
    // No positional rotation. A single K/V head serves every query head.
    fn attend(&mut self, qkv: &[f32], dim: usize) -> Vec<f32> {
        let (queries, kv) = qkv.split_at(qkv.len() - 2 * dim);
        self.keys.extend_from_slice(&kv[..dim]);
        self.values.extend_from_slice(&kv[dim..]);
        let mut output = vec![0.; queries.len()];
        let scale = (dim as f32).sqrt().recip();
        let mut scores = vec![0.; self.keys.len() / dim];
        for (q, out) in queries.chunks_exact(dim).zip(output.chunks_exact_mut(dim)) {
            for (s, key) in scores.iter_mut().zip(self.keys.chunks_exact(dim)) {
                *s = dot(q, key) * scale;
            }
            let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            for s in &mut scores {
                *s = (*s - max).exp();
            }
            let sum: f32 = scores.iter().sum();
            for (s, value) in scores.iter().zip(self.values.chunks_exact(dim)) {
                accumulate(out, value, s / sum);
            }
        }
        output
    }
}

// Channel-major history, oldest sample first. Store the raw projections, not
// the convolution's SiLU output. MLX weights are [channels, kernel, 1].
fn convolve(qkv: &mut [f32], weights: &[f32], history: &mut [f32]) {
    let kernel = weights.len() / qkv.len();
    let past = kernel - 1;
    for (i, x) in qkv.iter_mut().enumerate() {
        let w = &weights[i * kernel..(i + 1) * kernel];
        let h = &mut history[i * past..(i + 1) * past];
        let y = dot(h, &w[..past]) + *x * w[past];
        if past != 0 {
            h.copy_within(1.., 0);
            h[past - 1] = *x;
        }
        *x = silu(y);
    }
}

fn decay(logit: f32, dt_bias: f32, a_log: f32) -> f32 {
    let dt = logit + dt_bias;
    let softplus = dt.max(0.) + (-dt.abs()).exp().ln_1p();
    (-a_log.exp() * softplus).exp()
}

// One GDP head. The [value, key] state layout makes every row contiguous.
// L2 normalization uses the FLA epsilon, independent of the model's RMSNorm.
fn delta_product(
    state: &mut [f32],
    q: &[f32],
    keys: &mut [f32],
    values: &[f32],
    decay: f32,
    beta_logits: &[f32],
    out: &mut [f32],
) {
    let dk = q.len();
    for s in state.iter_mut() {
        *s *= decay;
    }
    for ((k, v), &b) in keys
        .chunks_exact_mut(dk)
        .zip(values.chunks_exact(out.len()))
        .zip(beta_logits)
    {
        let norm = (dot(k, k) + 1e-6).sqrt().recip();
        for x in k.iter_mut() {
            *x *= norm;
        }
        let beta = sigmoid(b);
        for (row, value) in state.chunks_exact_mut(dk).zip(v) {
            let delta = beta * (value - dot(row, k));
            accumulate(row, k, delta);
        }
    }
    let scale = ((dot(q, q) + 1e-6) * dk as f32).sqrt().recip();
    for (row, y) in state.chunks_exact(dk).zip(out) {
        *y = dot(row, q) * scale;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(actual: &[f32], expected: &[f32]) {
        assert_eq!(actual.len(), expected.len());
        for (x, y) in actual.iter().zip(expected) {
            assert!((x - y).abs() < 1e-5, "{actual:?} != {expected:?}");
        }
    }

    #[test]
    fn decay_once_then_three_ordered_updates_before_read() {
        let mut state = [4., 8., 2., 6.]; // two value rows
        let mut out = [0.; 2];
        // Decay halves each row, then write e0, e1 and e0 again. A repeated
        // key must read the updated state, not the state at token entry.
        delta_product(
            &mut state,
            &[3., 0.],
            &mut [2., 0., 0., 2., 2., 0.],
            &[6., 3., 8., 5., 0., 6.],
            decay(0., 0., 0.),
            &[0., 0., 0.],
            &mut out,
        );
        close(&state, &[2., 6., 4., 4.]);
        close(&out, &[2. / 2f32.sqrt(), 4. / 2f32.sqrt()]);
    }

    #[test]
    fn causal_conv_keeps_raw_inputs_and_separates_channels() {
        let weights = [1., 2., 3., 4., 5., 6.];
        let mut history = [0.; 4];
        let mut x = [1., 2.];
        convolve(&mut x, &weights, &mut history);
        close(&x, &[silu(3.), silu(12.)]);
        let mut y = [2., 1.];
        convolve(&mut y, &weights, &mut history);
        close(&y, &[silu(8.), silu(16.)]);
        let mut z = [0., 0.];
        convolve(&mut z, &weights, &mut history);
        close(&z, &[silu(5.), silu(13.)]);
    }

    #[test]
    fn router_bias_selects_but_does_not_weight() {
        let routes = route(&[0., 3f32.ln(), -3f32.ln()], &[0., -1., 1.], 2, 3.);
        assert_eq!(routes[0].0, 2);
        assert_eq!(routes[1].0, 0);
        close(&[routes[0].1, routes[1].1], &[1., 2.]);
    }

    #[test]
    fn residuals_use_independent_sigmoids_and_discount() {
        let mut streams = vec![vec![2., 1.], vec![4., 2.], vec![6., 3.]];
        close(&read_streams(&streams, &[0.; 3]), &[6., 3.]);
        let logits = [3f32.ln(), 0., -3f32.ln()];
        write_streams(&mut streams, &[2., -1.], &logits, &logits, 0.1);
        close(&streams[0], &[4.95, -0.525]);
        close(&streams[1], &[5.8, 0.9]);
        close(&streams[2], &[6.55, 2.275]);
    }

    #[test]
    fn full_attention_shares_kv_and_includes_current_token() {
        let mut kv = Kv::default();
        close(&kv.attend(&[1., -1., 0., 3.], 1), &[3., 3.]);
        close(&kv.attend(&[1., -1., 2f32.ln(), 6.], 1), &[5., 4.]);
    }

    #[test]
    fn indexer_boundary_includes_the_new_key() {
        assert!(check_position(2047, 2048).is_ok());
        assert!(check_position(2048, 2048).is_err());
    }

    #[test]
    fn gated_norm_is_per_head_and_gate_precedes_norm() {
        let mut y = [1., 3., 4., 1.];
        gated_norm(&mut y, &[0., 1., -1., 0.], &[1., 2., 3., 4.], 2, 1e-6);
        close(&y, &[0., 2. * 2f32.sqrt(), -3. * 2f32.sqrt(), 0.]);
    }

    #[test]
    fn clamped_squared_relu() {
        let mut x = [-10., 0., 16., 1000.];
        activate(&mut x, 16.);
        close(&x, &[0., 0., (16. * 1f32.tanh()).powi(2), 256.]);
    }
}
