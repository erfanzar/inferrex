//! Native Metal vision encoder for Qwen4 / Qwen3.5 / Qwen3-VL checkpoints.
//!
//! Uses Apple `ImageIO` + `CoreGraphics` for zero-dependency image decoding and
//! high-quality bicubic resizing, runs the full `Qwen3VLVisionModel` ViT trunk
//! (`patch_embed + bilinear pos_embed -> depth x ViT blocks with 2D RoPE -> PatchMerger`)
//! in a single Metal command buffer, and exposes exact 3D interleaved MRoPE
//! position computation plus bounded LRU feature caching across multi-turn chats.

use crate::Checkpoint;
use half::{bf16, f16};
use safetensors::Dtype;
use serde_json::Value;
use std::collections::VecDeque;
use std::ffi::{CStr, c_char};
use std::fs::File;
use std::io::BufReader;
use std::path::Path;
use std::sync::Arc;

const VISION_SHADER: &str = concat!(include_str!("../native/vision.metal"), "\0");
const MAX_IMAGE_FILE_BYTES: usize = 32 << 20; // 32 MiB safety cap
const DEFAULT_MAX_PIXELS_CAP: usize = 4_194_304; // 2048x2048 = 4096 vision tokens

#[repr(C)]
#[derive(Clone, Copy)]
struct VisionTensor {
    ptr: *const u8,
    bytes: usize,
    dtype: u32, // 0 = F32, 1 = F16, 2 = BF16
    pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct VisionBlockDesc {
    norm1_w: VisionTensor,
    norm1_b: VisionTensor,
    qkv_w: VisionTensor,
    qkv_b: VisionTensor,
    proj_w: VisionTensor,
    proj_b: VisionTensor,
    norm2_w: VisionTensor,
    norm2_b: VisionTensor,
    fc1_w: VisionTensor,
    fc1_b: VisionTensor,
    fc2_w: VisionTensor,
    fc2_b: VisionTensor,
}

#[repr(C)]
struct VisionEncodeDesc {
    seq_len: u32,
    patch_dim: u32,
    hidden: u32,
    intermediate: u32,
    heads: u32,
    head_dim: u32,
    merge_size: u32,
    out_hidden: u32,
    depth: u32,
    num_segs: u32,
    eps: f32,
    pad: u32,
    patches: *const f32,
    pos_embeds: *const f32,
    freqs: *const f32,
    cu_seqlens: *const u32,
    patch_w: VisionTensor,
    patch_b: VisionTensor,
    blocks: *const VisionBlockDesc,
    merger_norm_w: VisionTensor,
    merger_norm_b: VisionTensor,
    merger_fc1_w: VisionTensor,
    merger_fc1_b: VisionTensor,
    merger_fc2_w: VisionTensor,
    merger_fc2_b: VisionTensor,
}

unsafe extern "C" {
    fn emlx_decode_resize_image(
        bytes: *const u8,
        len: usize,
        target_w: u32,
        target_h: u32,
        out_rgb: *mut u8,
        out_src_w: *mut u32,
        out_src_h: *mut u32,
        error: *mut c_char,
        capacity: usize,
    ) -> bool;

    fn emlx_vision_encode(
        shader_src: *const c_char,
        desc: *const VisionEncodeDesc,
        out_embeddings: *mut f32,
        error: *mut c_char,
        capacity: usize,
    ) -> bool;
}

fn c_error(buf: &[u8]) -> String {
    let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
    CStr::from_bytes_with_nul(&buf[..=end.min(buf.len() - 1)])
        .ok()
        .and_then(|s| s.to_str().ok())
        .unwrap_or("vision encoder error")
        .to_owned()
}

fn vision_dtype(dt: Dtype) -> Result<u32, String> {
    match dt {
        Dtype::F32 => Ok(0),
        Dtype::F16 => Ok(1),
        Dtype::BF16 => Ok(2),
        other => Err(format!("unsupported vision tensor dtype: {other:?}")),
    }
}

fn dtype_bytes(dt: Dtype) -> Result<usize, String> {
    match dt {
        Dtype::F32 => Ok(4),
        Dtype::F16 | Dtype::BF16 => Ok(2),
        other => Err(format!("unsupported vision tensor dtype: {other:?}")),
    }
}

/// FNV-1a 64-bit content hash for image caching and multimodal prefix cache keys.
pub fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

/// Zero-dependency RFC 4648 base64 decoder (ignores ASCII whitespace and optional `=` padding).
pub fn decode_base64(input: &str) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity((input.len() * 3) / 4);
    let mut buf = 0u32;
    let mut bits = 0u32;
    for b in input.bytes() {
        let v = match b {
            b'A'..=b'Z' => (b - b'A') as u32,
            b'a'..=b'z' => (b - b'a' + 26) as u32,
            b'0'..=b'9' => (b - b'0' + 52) as u32,
            b'+' | b'-' => 62,
            b'/' | b'_' => 63,
            b'=' | b' ' | b'\n' | b'\r' | b'\t' => continue,
            _ => return Err(format!("invalid base64 byte: 0x{b:02x}")),
        };
        buf = (buf << 6) | v;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push(((buf >> bits) & 0xff) as u8);
        }
    }
    if out.is_empty() {
        return Err("empty base64 image payload".into());
    }
    Ok(out)
}

/// Source of an attached image extracted from OpenAI or Anthropic chat payloads.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ImageInput {
    Base64(String),
    DataUrl(String),
    FilePath(String),
}

impl ImageInput {
    /// Decode or load raw encoded image bytes (PNG/JPEG/WebP/HEIC/GIF/BMP/TIFF).
    pub fn load_bytes(&self) -> Result<Vec<u8>, String> {
        let bytes = match self {
            Self::Base64(b64) => decode_base64(b64)?,
            Self::DataUrl(url) => {
                let Some((_, payload)) = url.split_once(',') else {
                    return Err("malformed data: image URL (missing comma separator)".into());
                };
                decode_base64(payload)?
            }
            Self::FilePath(path) => {
                let p = path.strip_prefix("file://").unwrap_or(path);
                let meta = std::fs::metadata(p)
                    .map_err(|e| format!("cannot access image {p}: {e}"))?;
                if !meta.is_file() {
                    return Err(format!("image path is not a regular file: {p}"));
                }
                if meta.len() as usize > MAX_IMAGE_FILE_BYTES {
                    return Err(format!("image file exceeds 32 MiB limit: {p}"));
                }
                std::fs::read(p).map_err(|e| format!("reading image {p}: {e}"))?
            }
        };
        if bytes.is_empty() {
            return Err("empty image bytes".into());
        }
        if bytes.len() > MAX_IMAGE_FILE_BYTES {
            return Err("decoded image exceeds 32 MiB limit".into());
        }
        Ok(bytes)
    }
}

/// Exact match to Hugging Face `Qwen2VLImageProcessorFast.smart_resize`.
pub fn smart_resize(
    height: u32,
    width: u32,
    factor: u32,
    min_pixels: usize,
    max_pixels: usize,
) -> Result<(u32, u32), String> {
    if height == 0 || width == 0 || factor == 0 {
        return Err("invalid image or factor dimensions".into());
    }
    let hi = height.max(width) as f64;
    let lo = height.min(width) as f64;
    if hi / lo > 200.0 {
        return Err(format!(
            "image aspect ratio {:.1} exceeds 200:1 limit",
            hi / lo
        ));
    }
    let f = factor as f64;
    let h_f = height as f64;
    let w_f = width as f64;
    let mut h_bar = ((h_f / f).round().max(1.0) as usize) * (factor as usize);
    let mut w_bar = ((w_f / f).round().max(1.0) as usize) * (factor as usize);
    if h_bar * w_bar > max_pixels {
        let beta = ((h_f * w_f) / (max_pixels as f64)).sqrt();
        h_bar = ((h_f / beta / f).floor().max(1.0) as usize) * (factor as usize);
        w_bar = ((w_f / beta / f).floor().max(1.0) as usize) * (factor as usize);
    } else if h_bar * w_bar < min_pixels {
        let beta = ((min_pixels as f64) / (h_f * w_f)).sqrt();
        h_bar = ((h_f / f * beta).ceil().max(1.0) as usize) * (factor as usize);
        w_bar = ((w_f / f * beta).ceil().max(1.0) as usize) * (factor as usize);
    }
    Ok((h_bar as u32, w_bar as u32))
}

/// Decode and optionally resize raw image bytes via Apple ImageIO/CoreGraphics.
pub fn decode_and_resize_rgb(bytes: &[u8], target_w: u32, target_h: u32) -> Result<(Vec<u8>, u32, u32), String> {
    let mut src_w = 0u32;
    let mut src_h = 0u32;
    let mut err = [0u8; 1024];
    let mut out = if target_w > 0 && target_h > 0 {
        vec![0u8; (target_w as usize) * (target_h as usize) * 3]
    } else {
        Vec::new()
    };
    let ok = unsafe {
        emlx_decode_resize_image(
            bytes.as_ptr(),
            bytes.len(),
            target_w,
            target_h,
            if out.is_empty() { std::ptr::null_mut() } else { out.as_mut_ptr() },
            &mut src_w,
            &mut src_h,
            err.as_mut_ptr().cast(),
            err.len(),
        )
    };
    if !ok {
        return Err(c_error(&err));
    }
    Ok((out, src_w, src_h))
}

/// Validated Qwen4 / Qwen3.5 / Qwen3-VL vision encoder configuration.
#[derive(Clone, Debug)]
pub struct VisionConfig {
    pub prefix: &'static str,
    pub depth: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_heads: usize,
    pub head_dim: usize,
    pub in_channels: usize,
    pub patch_size: usize,
    pub temporal_patch_size: usize,
    pub spatial_merge_size: usize,
    pub num_position_embeddings: usize,
    pub num_grid_per_side: usize,
    pub out_hidden_size: usize,
    pub vision_start_token_id: u32,
    pub vision_end_token_id: u32,
    pub image_token_id: u32,
    pub min_pixels: usize,
    pub max_pixels: usize,
    pub image_mean: [f32; 3],
    pub image_std: [f32; 3],
    pub mrope_section: [usize; 3],
    pub mrope_interleaved: bool,
    pub rotary_pairs: usize,
}

impl VisionConfig {
    /// Detect a supported Qwen4 / Qwen3.5 / Qwen3-VL vision tower in `checkpoint`.
    /// Returns `None` cleanly for text-only checkpoints (e.g. Mistral 5).
    pub fn from_checkpoint(c: &Checkpoint) -> Option<Self> {
        let vc = c.config.get("vision_config").filter(|v| v.is_object())?;
        let prefix = if c.has("vision_tower.patch_embed.proj.weight") {
            "vision_tower"
        } else if c.has("model.visual.patch_embed.proj.weight") {
            "model.visual"
        } else if c.has("visual.patch_embed.proj.weight") {
            "visual"
        } else {
            return None;
        };
        let depth = vc.get("depth")?.as_u64()? as usize;
        let hidden_size = vc.get("hidden_size")?.as_u64()? as usize;
        let intermediate_size = vc.get("intermediate_size")?.as_u64()? as usize;
        let num_heads = vc.get("num_heads")?.as_u64()? as usize;
        let in_channels = vc.get("in_channels").and_then(Value::as_u64).unwrap_or(3) as usize;
        let patch_size = vc.get("patch_size").and_then(Value::as_u64).unwrap_or(16) as usize;
        let temporal_patch_size = vc.get("temporal_patch_size").and_then(Value::as_u64).unwrap_or(2) as usize;
        let spatial_merge_size = vc.get("spatial_merge_size").and_then(Value::as_u64).unwrap_or(2) as usize;
        let num_position_embeddings = vc.get("num_position_embeddings")?.as_u64()? as usize;
        let out_hidden_size = vc.get("out_hidden_size")?.as_u64()? as usize;
        if depth == 0 || num_heads == 0 || !hidden_size.is_multiple_of(num_heads)
            || in_channels != 3 || patch_size == 0 || temporal_patch_size == 0 || spatial_merge_size == 0
        {
            return None;
        }
        let head_dim = hidden_size / num_heads;
        if head_dim == 0 || head_dim > 128 || !head_dim.is_multiple_of(4) {
            return None;
        }
        let num_grid_per_side = (num_position_embeddings as f64).sqrt().round() as usize;
        if num_grid_per_side * num_grid_per_side != num_position_embeddings || num_grid_per_side == 0 {
            return None;
        }
        // Only checkpoints with unquantized float vision tower weights are supported.
        let (pw_dt, _, _) = c.raw_tensor(&format!("{prefix}.patch_embed.proj.weight")).ok()?;
        if !matches!(pw_dt, Dtype::F32 | Dtype::F16 | Dtype::BF16) {
            return None;
        }
        if !c.has(&format!("{prefix}.blocks.0.attn.qkv.weight"))
            || !c.has(&format!("{prefix}.merger.linear_fc2.weight"))
            || !c.has(&format!("{prefix}.pos_embed.weight"))
        {
            return None;
        }

        let vision_start_token_id = c.config.get("vision_start_token_id")
            .and_then(Value::as_u64).unwrap_or(248053) as u32;
        let vision_end_token_id = c.config.get("vision_end_token_id")
            .and_then(Value::as_u64).unwrap_or(248054) as u32;
        let image_token_id = c.config.get("image_token_id")
            .and_then(Value::as_u64).unwrap_or(248056) as u32;

        let mut min_pixels = 65536usize;
        let mut max_pixels = DEFAULT_MAX_PIXELS_CAP;
        let mut image_mean = [0.5f32; 3];
        let mut image_std = [0.5f32; 3];

        let pre_path = c.dir().join("preprocessor_config.json");
        if let Ok(file) = File::open(&pre_path) {
            if let Ok(pre) = serde_json::from_reader::<_, Value>(BufReader::new(file)) {
                if let Some(sz) = pre.get("size").and_then(Value::as_object) {
                    if let Some(lo) = sz.get("shortest_edge").and_then(Value::as_u64) {
                        min_pixels = lo as usize;
                    }
                    if let Some(hi) = sz.get("longest_edge").and_then(Value::as_u64) {
                        max_pixels = (hi as usize).min(DEFAULT_MAX_PIXELS_CAP);
                    }
                }
                if let Some(arr) = pre.get("image_mean").and_then(Value::as_array) {
                    if arr.len() == 3 {
                        for i in 0..3 {
                            if let Some(v) = arr[i].as_f64() { image_mean[i] = v as f32; }
                        }
                    }
                }
                if let Some(arr) = pre.get("image_std").and_then(Value::as_array) {
                    if arr.len() == 3 {
                        for i in 0..3 {
                            if let Some(v) = arr[i].as_f64() { image_std[i] = v as f32; }
                        }
                    }
                }
            }
        }
        if let Ok(env_cap) = std::env::var("EMLX_VISION_MAX_PIXELS") {
            if let Ok(v) = env_cap.parse::<usize>() {
                if v >= min_pixels {
                    max_pixels = v;
                }
            }
        }

        let text_cfg = c.text();
        let rope_obj = text_cfg.get("rope_parameters")
            .or_else(|| text_cfg.get("rope_scaling"))
            .and_then(Value::as_object);
        let mut mrope_section = [11usize, 11, 10];
        let mut mrope_interleaved = true;
        if let Some(ro) = rope_obj {
            if let Some(arr) = ro.get("mrope_section").and_then(Value::as_array) {
                if arr.len() == 3 {
                    if let (Some(a), Some(b), Some(cc)) = (arr[0].as_u64(), arr[1].as_u64(), arr[2].as_u64()) {
                        mrope_section = [a as usize, b as usize, cc as usize];
                    }
                }
            }
            if let Some(inter) = ro.get("mrope_interleaved").and_then(Value::as_bool) {
                mrope_interleaved = inter;
            }
        }

        let text_head_dim = text_cfg.get("head_dim").and_then(Value::as_u64).unwrap_or(256) as usize;
        let prf = text_cfg.get("partial_rotary_factor").and_then(Value::as_f64)
            .or_else(|| rope_obj.and_then(|ro| ro.get("partial_rotary_factor")).and_then(Value::as_f64))
            .unwrap_or(0.25);
        let rotary_pairs = (((text_head_dim as f64) * prf).round() as usize / 2).clamp(1, 64);

        Some(Self {
            prefix,
            depth,
            hidden_size,
            intermediate_size,
            num_heads,
            head_dim,
            in_channels,
            patch_size,
            temporal_patch_size,
            spatial_merge_size,
            num_position_embeddings,
            num_grid_per_side,
            out_hidden_size,
            vision_start_token_id,
            vision_end_token_id,
            image_token_id,
            min_pixels,
            max_pixels,
            image_mean,
            image_std,
            mrope_section,
            mrope_interleaved,
            rotary_pairs,
        })
    }

    pub fn factor(&self) -> u32 {
        (self.patch_size * self.spatial_merge_size) as u32
    }
}

/// Bit-pack MRoPE axis selectors (`0=T, 1=H, 2=W`, 2 bits per rotary pair, up to 64 pairs / rotary=128).
pub fn mrope_axis_bits(section: [usize; 3], interleaved: bool, pairs: usize) -> [u64; 2] {
    let n = pairs.min(64);
    let mut axes = [0u8; 64];
    if interleaved {
        for (dim, offset) in [(1u8, 1usize), (2u8, 2usize)] {
            let end = (section[dim as usize] * 3).min(n);
            let mut idx = offset;
            while idx < end {
                axes[idx] = dim;
                idx += 3;
            }
        }
    } else {
        let mut off = section[0].min(n);
        for dim in 1..=2u8 {
            let end = (off + section[dim as usize]).min(n);
            for slot in &mut axes[off..end] {
                *slot = dim;
            }
            off = end;
        }
    }
    let mut lo = 0u64;
    let mut hi = 0u64;
    for (i, &ax) in axes[..n].iter().enumerate() {
        if i < 32 {
            lo |= (ax as u64) << (2 * i);
        } else {
            hi |= (ax as u64) << (2 * (i - 32));
        }
    }
    [lo, hi]
}

/// Encoded vision token embeddings for one image.
#[derive(Clone)]
pub struct EncodedImage {
    pub hash: u64,
    pub grid_thw: [u32; 3],
    pub n_tokens: usize,
    pub out_hidden: usize,
    pub embeds: Arc<Vec<f32>>,
}

/// One image span inside a tokenized prompt (`start .. start + n_tokens` are `<|image_pad|>` tokens).
#[derive(Clone)]
pub struct ImageSpan {
    pub start: usize,
    pub grid_thw: [u32; 3],
    pub n_tokens: usize,
    pub out_hidden: usize,
    pub hash: u64,
    pub embeds: Arc<Vec<f32>>,
}

impl ImageSpan {
    pub fn end(&self) -> usize {
        self.start + self.n_tokens
    }

    pub fn key(&self) -> ImageSpanKey {
        ImageSpanKey {
            start: self.start,
            n_tokens: self.n_tokens,
            hash: self.hash,
        }
    }
}

/// Lightweight prefix-cache key for an image span (does not retain feature buffers).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImageSpanKey {
    pub start: usize,
    pub n_tokens: usize,
    pub hash: u64,
}

/// Multimodal metadata attached to a prompt: vision feature spans + exact 3D MRoPE positions.
#[derive(Clone, Default)]
pub struct PromptMultimodal {
    pub spans: Vec<ImageSpan>,
    /// Per-token `[t, h, w]` MRoPE coordinates for the entire prompt (`len == prompt_len`).
    pub mrope_positions: Vec<[u32; 3]>,
    /// Scalar delta applied to post-prompt decode tokens: `rope_pos = seq_pos + rope_delta`.
    pub rope_delta: i32,
    /// Packed 2-bit per rotary-pair axis selectors for GPU MRoPE kernels.
    pub axis_bits: [u64; 2],
}

impl PromptMultimodal {
    /// Build exact 3D MRoPE positions matching `mlx_vlm`'s `get_rope_index`.
    pub fn build(
        prompt_len: usize,
        mut spans: Vec<ImageSpan>,
        merge_size: usize,
        mrope_section: [usize; 3],
        mrope_interleaved: bool,
        rotary_pairs: usize,
    ) -> Self {
        if spans.is_empty() {
            return Self::default();
        }
        spans.sort_by_key(|s| s.start);
        let merge = (merge_size as u32).max(1);
        let mut mrope_positions = Vec::with_capacity(prompt_len);
        let mut st = 0usize;
        let mut cur_pos = 0u32;
        for sp in &spans {
            let text_len = sp.start.saturating_sub(st);
            for _ in 0..text_len {
                mrope_positions.push([cur_pos, cur_pos, cur_pos]);
                cur_pos += 1;
            }
            let llm_t = sp.grid_thw[0].max(1);
            let llm_h = (sp.grid_thw[1] / merge).max(1);
            let llm_w = (sp.grid_thw[2] / merge).max(1);
            for ti in 0..llm_t {
                for hi in 0..llm_h {
                    for wi in 0..llm_w {
                        mrope_positions.push([cur_pos + ti, cur_pos + hi, cur_pos + wi]);
                    }
                }
            }
            cur_pos += llm_t.max(llm_h).max(llm_w);
            st = sp.start + sp.n_tokens;
        }
        if st < prompt_len {
            for _ in st..prompt_len {
                mrope_positions.push([cur_pos, cur_pos, cur_pos]);
                cur_pos += 1;
            }
        }
        let rope_delta = (cur_pos as i64 - prompt_len as i64) as i32;
        let axis_bits = mrope_axis_bits(mrope_section, mrope_interleaved, rotary_pairs);
        Self {
            spans,
            mrope_positions,
            rope_delta,
            axis_bits,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.spans.is_empty()
    }

    /// Return the `[out_hidden]` vision feature slice if `pos` falls inside an image span.
    pub fn embed_at(&self, pos: usize) -> Option<&[f32]> {
        for sp in &self.spans {
            if pos >= sp.start && pos < sp.start + sp.n_tokens {
                let off = (pos - sp.start) * sp.out_hidden;
                return Some(&sp.embeds[off..off + sp.out_hidden]);
            }
        }
        None
    }

    /// Return the 3D `[t, h, w]` MRoPE position at sequence index `pos`.
    pub fn mrope_at(&self, pos: usize) -> [u32; 3] {
        if let Some(&p) = self.mrope_positions.get(pos) {
            p
        } else {
            let p = ((pos as i64) + (self.rope_delta as i64)).max(0) as u32;
            [p, p, p]
        }
    }

    /// True if any token in `[start .. start + len)` has non-uniform `[t, h, w]` or differs from `pos + rope_delta`.
    pub fn chunk_needs_mrope(&self, start: usize, len: usize) -> bool {
        if self.mrope_positions.is_empty() {
            return false;
        }
        let end = (start + len).min(self.mrope_positions.len());
        for pos in start..end {
            let p = self.mrope_positions[pos];
            let scalar = ((pos as i64) + (self.rope_delta as i64)).max(0) as u32;
            if p[0] != scalar || p[1] != scalar || p[2] != scalar {
                return true;
            }
        }
        false
    }

    /// Flat `[len * 3]` u32 array of `[t, h, w]` positions for `[start .. start + len)`.
    pub fn chunk_mrope_flat(&self, start: usize, len: usize) -> Vec<u32> {
        let mut out = Vec::with_capacity(len * 3);
        for pos in start..start + len {
            let p = self.mrope_at(pos);
            out.extend_from_slice(&p);
        }
        out
    }

    /// Collect keys for prefix-cache matching.
    pub fn keys(&self) -> Vec<ImageSpanKey> {
        self.spans.iter().map(ImageSpan::key).collect()
    }
}

/// Stateful vision encoder with lazy weight preprocessing and bounded LRU image cache.
pub struct VisionEncoder {
    cfg: VisionConfig,
    /// Lazily transposed `patch_embed.proj.weight` in `[hidden, C, T, pH, pW]` layout (raw dtype bytes).
    patch_w_reordered: Option<(Vec<u8>, u32)>,
    /// Lazily decoded `pos_embed.weight` as F32 `[num_position_embeddings, hidden_size]`.
    pos_embed_f32: Option<Vec<f32>>,
    /// Bounded LRU cache of encoded images keyed by `(content_hash, max_pixels)`.
    cache: VecDeque<((u64, usize), EncodedImage)>,
    cache_cap: usize,
}

impl VisionEncoder {
    pub fn new(cfg: VisionConfig) -> Self {
        Self {
            cfg,
            patch_w_reordered: None,
            pos_embed_f32: None,
            cache: VecDeque::new(),
            cache_cap: 16,
        }
    }

    pub fn config(&self) -> &VisionConfig {
        &self.cfg
    }

    fn ensure_prepared(&mut self, c: &Checkpoint) -> Result<(), String> {
        let pfx = self.cfg.prefix;
        if self.patch_w_reordered.is_none() {
            let (dt, shape, raw) = c.raw_tensor(&format!("{pfx}.patch_embed.proj.weight"))?;
            let dt_code = vision_dtype(dt)?;
            let eb = dtype_bytes(dt)?;
            let out_ch = self.cfg.hidden_size;
            let in_ch = self.cfg.in_channels;
            let tp = self.cfg.temporal_patch_size;
            let ps = self.cfg.patch_size;
            let expected_elems = out_ch * in_ch * tp * ps * ps;
            if raw.len() != expected_elems * eb {
                return Err(format!(
                    "vision patch_embed weight byte length {} != expected {}",
                    raw.len(),
                    expected_elems * eb
                ));
            }
            let buf = if shape == [out_ch, tp, ps, ps, in_ch] {
                // MLX Conv3d NDHWC [O, T, pH, pW, C] -> [O, C, T, pH, pW]
                let mut re = vec![0u8; raw.len()];
                let spatial = tp * ps * ps;
                for o in 0..out_ch {
                    for s in 0..spatial {
                        for ch in 0..in_ch {
                            let src_idx = (o * spatial + s) * in_ch + ch;
                            let dst_idx = (o * in_ch + ch) * spatial + s;
                            re[dst_idx * eb..(dst_idx + 1) * eb]
                                .copy_from_slice(&raw[src_idx * eb..(src_idx + 1) * eb]);
                        }
                    }
                }
                re
            } else if shape == [out_ch, in_ch, tp, ps, ps] || shape == [out_ch, in_ch * tp * ps * ps] {
                raw.to_vec()
            } else {
                return Err(format!("unexpected vision patch_embed.proj.weight shape: {shape:?}"));
            };
            self.patch_w_reordered = Some((buf, dt_code));
        }
        if self.pos_embed_f32.is_none() {
            let (dt, shape, raw) = c.raw_tensor(&format!("{pfx}.pos_embed.weight"))?;
            if shape != [self.cfg.num_position_embeddings, self.cfg.hidden_size] {
                return Err(format!("unexpected vision pos_embed shape: {shape:?}"));
            }
            let vals: Vec<f32> = match dt {
                Dtype::F32 => raw.chunks_exact(4)
                    .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect(),
                Dtype::BF16 => raw.chunks_exact(2)
                    .map(|b| bf16::from_le_bytes([b[0], b[1]]).to_f32()).collect(),
                Dtype::F16 => raw.chunks_exact(2)
                    .map(|b| f16::from_le_bytes([b[0], b[1]]).to_f32()).collect(),
                other => return Err(format!("unsupported pos_embed dtype: {other:?}")),
            };
            self.pos_embed_f32 = Some(vals);
        }
        Ok(())
    }

    /// Encode raw image bytes (PNG/JPEG/WebP/HEIC/etc.) into LLM-space vision embeddings.
    /// Hits the bounded LRU cache immediately on repeated images (0 ms).
    pub fn encode_bytes(&mut self, c: &Checkpoint, raw_bytes: &[u8]) -> Result<EncodedImage, String> {
        let hash = fnv1a_64(raw_bytes);
        let key = (hash, self.cfg.max_pixels);
        if let Some(pos) = self.cache.iter().position(|(k, _)| *k == key) {
            let item = self.cache.remove(pos).unwrap();
            let ret = item.1.clone();
            self.cache.push_back(item);
            return Ok(ret);
        }

        // 1. Query source dimensions and compute Qwen smart_resize target size
        let (_, src_w, src_h) = decode_and_resize_rgb(raw_bytes, 0, 0)?;
        let (target_h, target_w) = smart_resize(
            src_h,
            src_w,
            self.cfg.factor(),
            self.cfg.min_pixels,
            self.cfg.max_pixels,
        )?;
        let (rgb, _, _) = decode_and_resize_rgb(raw_bytes, target_w, target_h)?;
        let encoded = self.encode_rgb(c, &rgb, target_w, target_h, hash)?;

        if self.cache.len() >= self.cache_cap {
            self.cache.pop_front();
        }
        self.cache.push_back((key, encoded.clone()));
        Ok(encoded)
    }

    /// Encode an already-resized contiguous RGB8 image (`width` & `height` divisible by `factor()`).
    pub fn encode_rgb(
        &mut self,
        c: &Checkpoint,
        rgb: &[u8],
        width: u32,
        height: u32,
        hash: u64,
    ) -> Result<EncodedImage, String> {
        let factor = self.cfg.factor();
        if width == 0 || height == 0 || !width.is_multiple_of(factor) || !height.is_multiple_of(factor) {
            return Err(format!("resized image {width}x{height} not divisible by factor {factor}"));
        }
        if rgb.len() != (width as usize) * (height as usize) * 3 {
            return Err("RGB buffer size mismatch".into());
        }
        self.ensure_prepared(c)?;

        let ps = self.cfg.patch_size;
        let tp = self.cfg.temporal_patch_size;
        let ms = self.cfg.spatial_merge_size;
        let grid_h = (height as usize) / ps;
        let grid_w = (width as usize) / ps;
        let merged_h = grid_h / ms;
        let merged_w = grid_w / ms;
        let seq_len = grid_h * grid_w;
        let patch_dim = self.cfg.in_channels * tp * ps * ps;
        let w_usize = width as usize;

        // 2. Patchify in merge-block order (mh, mw, mr, mc), each patch [C=3, T=2, pH, pW]
        let mut patches = vec![0.0f32; seq_len * patch_dim];
        let inv_std = [
            1.0 / (255.0 * self.cfg.image_std[0]),
            1.0 / (255.0 * self.cfg.image_std[1]),
            1.0 / (255.0 * self.cfg.image_std[2]),
        ];
        let bias = [
            -self.cfg.image_mean[0] / self.cfg.image_std[0],
            -self.cfg.image_mean[1] / self.cfg.image_std[1],
            -self.cfg.image_mean[2] / self.cfg.image_std[2],
        ];
        let mut tok_idx = 0usize;
        for mh in 0..merged_h {
            for mw in 0..merged_w {
                for mr in 0..ms {
                    for mc in 0..ms {
                        let ph = mh * ms + mr;
                        let pw = mw * ms + mc;
                        let dst = &mut patches[tok_idx * patch_dim..(tok_idx + 1) * patch_dim];
                        let mut off = 0usize;
                        for ch in 0..3usize {
                            let s = inv_std[ch];
                            let b = bias[ch];
                            for _t in 0..tp {
                                for py in 0..ps {
                                    let row_base = ((ph * ps + py) * w_usize + pw * ps) * 3 + ch;
                                    for px in 0..ps {
                                        dst[off] = (rgb[row_base + px * 3] as f32) * s + b;
                                        off += 1;
                                    }
                                }
                            }
                        }
                        tok_idx += 1;
                    }
                }
            }
        }

        // 3. Bilinear positional embedding interpolation (exact match to fast_pos_embed_interpolate)
        let pos_table = self.pos_embed_f32.as_ref().unwrap();
        let g = self.cfg.num_grid_per_side;
        let hidden = self.cfg.hidden_size;
        let mut pos_embeds = vec![0.0f32; seq_len * hidden];
        let h_step = if grid_h > 1 { (g - 1) as f32 / (grid_h - 1) as f32 } else { 0.0 };
        let w_step = if grid_w > 1 { (g - 1) as f32 / (grid_w - 1) as f32 } else { 0.0 };
        let mut tok_idx = 0usize;
        for mh in 0..merged_h {
            for mw in 0..merged_w {
                for mr in 0..ms {
                    for mc in 0..ms {
                        let r = mh * ms + mr;
                        let col = mw * ms + mc;
                        let hi = (r as f32) * h_step;
                        let wi = (col as f32) * w_step;
                        let hf = (hi.floor() as usize).min(g - 1);
                        let wf = (wi.floor() as usize).min(g - 1);
                        let hc = (hf + 1).min(g - 1);
                        let wc = (wf + 1).min(g - 1);
                        let dh = hi - hf as f32;
                        let dw = wi - wf as f32;
                        let w00 = (1.0 - dh) * (1.0 - dw);
                        let w01 = (1.0 - dh) * dw;
                        let w10 = dh * (1.0 - dw);
                        let w11 = dh * dw;
                        let r00 = &pos_table[(hf * g + wf) * hidden..][..hidden];
                        let r01 = &pos_table[(hf * g + wc) * hidden..][..hidden];
                        let r10 = &pos_table[(hc * g + wf) * hidden..][..hidden];
                        let r11 = &pos_table[(hc * g + wc) * hidden..][..hidden];
                        let dst = &mut pos_embeds[tok_idx * hidden..(tok_idx + 1) * hidden];
                        for d in 0..hidden {
                            dst[d] = r00[d] * w00 + r01[d] * w01 + r10[d] * w10 + r11[d] * w11;
                        }
                        tok_idx += 1;
                    }
                }
            }
        }

        // 4. 2D vision rotary frequencies [seq_len, head_dim / 2]
        let half_d = self.cfg.head_dim / 2;
        let qtr_d = half_d / 2;
        let mut inv_freq = vec![0.0f32; qtr_d];
        for k in 0..qtr_d {
            inv_freq[k] = 1.0 / 10000.0_f32.powf((2 * k) as f32 / half_d as f32);
        }
        let mut freqs = vec![0.0f32; seq_len * half_d];
        let mut tok_idx = 0usize;
        for mh in 0..merged_h {
            for mw in 0..merged_w {
                for mr in 0..ms {
                    for mc in 0..ms {
                        let r = (mh * ms + mr) as f32;
                        let col = (mw * ms + mc) as f32;
                        let dst = &mut freqs[tok_idx * half_d..(tok_idx + 1) * half_d];
                        for k in 0..qtr_d {
                            dst[k] = r * inv_freq[k];
                            dst[qtr_d + k] = col * inv_freq[k];
                        }
                        tok_idx += 1;
                    }
                }
            }
        }

        // 5. Bind all checkpoint weights (zero-copy mmap pointers!) and execute single-CB Metal ViT
        let pfx = self.cfg.prefix;
        let tensor = |name: &str| -> Result<VisionTensor, String> {
            let (dt, _, raw) = c.raw_tensor(name)?;
            Ok(VisionTensor {
                ptr: raw.as_ptr(),
                bytes: raw.len(),
                dtype: vision_dtype(dt)?,
                pad: 0,
            })
        };
        let (pw_buf, pw_dt) = self.patch_w_reordered.as_ref().unwrap();
        let patch_w = VisionTensor {
            ptr: pw_buf.as_ptr(),
            bytes: pw_buf.len(),
            dtype: *pw_dt,
            pad: 0,
        };
        let patch_b = tensor(&format!("{pfx}.patch_embed.proj.bias"))?;
        let mut blocks = Vec::with_capacity(self.cfg.depth);
        for l in 0..self.cfg.depth {
            blocks.push(VisionBlockDesc {
                norm1_w: tensor(&format!("{pfx}.blocks.{l}.norm1.weight"))?,
                norm1_b: tensor(&format!("{pfx}.blocks.{l}.norm1.bias"))?,
                qkv_w: tensor(&format!("{pfx}.blocks.{l}.attn.qkv.weight"))?,
                qkv_b: tensor(&format!("{pfx}.blocks.{l}.attn.qkv.bias"))?,
                proj_w: tensor(&format!("{pfx}.blocks.{l}.attn.proj.weight"))?,
                proj_b: tensor(&format!("{pfx}.blocks.{l}.attn.proj.bias"))?,
                norm2_w: tensor(&format!("{pfx}.blocks.{l}.norm2.weight"))?,
                norm2_b: tensor(&format!("{pfx}.blocks.{l}.norm2.bias"))?,
                fc1_w: tensor(&format!("{pfx}.blocks.{l}.mlp.linear_fc1.weight"))?,
                fc1_b: tensor(&format!("{pfx}.blocks.{l}.mlp.linear_fc1.bias"))?,
                fc2_w: tensor(&format!("{pfx}.blocks.{l}.mlp.linear_fc2.weight"))?,
                fc2_b: tensor(&format!("{pfx}.blocks.{l}.mlp.linear_fc2.bias"))?,
            });
        }
        let merger_norm_w = tensor(&format!("{pfx}.merger.norm.weight"))?;
        let merger_norm_b = tensor(&format!("{pfx}.merger.norm.bias"))?;
        let merger_fc1_w = tensor(&format!("{pfx}.merger.linear_fc1.weight"))?;
        let merger_fc1_b = tensor(&format!("{pfx}.merger.linear_fc1.bias"))?;
        let merger_fc2_w = tensor(&format!("{pfx}.merger.linear_fc2.weight"))?;
        let merger_fc2_b = tensor(&format!("{pfx}.merger.linear_fc2.bias"))?;

        let cu_seqlens = [0u32, seq_len as u32];
        let desc = VisionEncodeDesc {
            seq_len: seq_len as u32,
            patch_dim: patch_dim as u32,
            hidden: self.cfg.hidden_size as u32,
            intermediate: self.cfg.intermediate_size as u32,
            heads: self.cfg.num_heads as u32,
            head_dim: self.cfg.head_dim as u32,
            merge_size: self.cfg.spatial_merge_size as u32,
            out_hidden: self.cfg.out_hidden_size as u32,
            depth: self.cfg.depth as u32,
            num_segs: 1,
            eps: 1e-6,
            pad: 0,
            patches: patches.as_ptr(),
            pos_embeds: pos_embeds.as_ptr(),
            freqs: freqs.as_ptr(),
            cu_seqlens: cu_seqlens.as_ptr(),
            patch_w,
            patch_b,
            blocks: blocks.as_ptr(),
            merger_norm_w,
            merger_norm_b,
            merger_fc1_w,
            merger_fc1_b,
            merger_fc2_w,
            merger_fc2_b,
        };

        let n_tokens = merged_h * merged_w;
        let mut out_embeds = vec![0.0f32; n_tokens * self.cfg.out_hidden_size];
        let mut err = [0u8; 4096];
        let ok = unsafe {
            emlx_vision_encode(
                VISION_SHADER.as_ptr().cast(),
                &desc,
                out_embeds.as_mut_ptr(),
                err.as_mut_ptr().cast(),
                err.len(),
            )
        };
        if !ok {
            return Err(c_error(&err));
        }
        if !crate::linear::all_finite(&out_embeds) {
            return Err("non-finite vision encoder output".into());
        }
        Ok(EncodedImage {
            hash,
            grid_thw: [1, grid_h as u32, grid_w as u32],
            n_tokens,
            out_hidden: self.cfg.out_hidden_size,
            embeds: Arc::new(out_embeds),
        })
    }
}

/// Read an image file from disk and return raw bytes.
pub fn read_image_file(path: &Path) -> Result<Vec<u8>, String> {
    ImageInput::FilePath(path.display().to_string()).load_bytes()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn base64_and_smart_resize_work() {
        assert_eq!(decode_base64("SGVsbG8=").unwrap(), b"Hello");
        assert_eq!(decode_base64("SGVs\nbG8sIHdvcmxkIQ==").unwrap(), b"Hello, world!");
        assert_eq!(smart_resize(512, 512, 32, 65536, 4_194_304).unwrap(), (512, 512));
        assert_eq!(smart_resize(100, 100, 32, 65536, 4_194_304).unwrap(), (256, 256));
        assert_eq!(smart_resize(100, 100, 32, 70000, 4_194_304).unwrap(), (288, 288));
        let (h, w) = smart_resize(4000, 3000, 32, 65536, 4_194_304).unwrap();
        assert!(h % 32 == 0 && w % 32 == 0 && (h as usize) * (w as usize) <= 4_194_304);
    }

    #[test]
    fn mrope_positions_and_axis_bits_match_qwen4() {
        let span = ImageSpan {
            start: 5,
            grid_thw: [1, 8, 8], // merged 4x4 = 16 tokens
            n_tokens: 16,
            out_hidden: 4,
            hash: 42,
            embeds: Arc::new(vec![0.0; 64]),
        };
        let mm = PromptMultimodal::build(24, vec![span], 2, [11, 11, 10], true, 32);
        assert_eq!(mm.mrope_positions.len(), 24);
        assert_eq!(mm.mrope_positions[0], [0, 0, 0]);
        assert_eq!(mm.mrope_positions[4], [4, 4, 4]);
        // Image grid starts at pos 5: (t=5, h=5..9, w=5..9)
        assert_eq!(mm.mrope_positions[5], [5, 5, 5]);
        assert_eq!(mm.mrope_positions[6], [5, 5, 6]);
        assert_eq!(mm.mrope_positions[9], [5, 6, 5]);
        assert_eq!(mm.mrope_positions[20], [5, 8, 8]);
        // Text resumes at 5 + max(1, 4, 4) = 9
        assert_eq!(mm.mrope_positions[21], [9, 9, 9]);
        assert_eq!(mm.mrope_positions[23], [11, 11, 11]);
        assert_eq!(mm.rope_delta, 12 - 24);
        assert_eq!(mm.mrope_at(24), [12, 12, 12]);

        let bits = mm.axis_bits[0];
        let mut counts = [0usize; 3];
        for i in 0..32 {
            let ax = ((bits >> (2 * i)) & 3) as usize;
            counts[ax] += 1;
        }
        assert_eq!(counts, [11, 11, 10]);
        assert_eq!((bits >> 0) & 3, 0);
        assert_eq!((bits >> 2) & 3, 1);
        assert_eq!((bits >> 4) & 3, 2);
        assert_eq!((bits >> 60) & 3, 0);
        assert_eq!((bits >> 62) & 3, 1);
    }

    #[test]
    fn imageio_decodes_minimal_png() {
        // Minimal valid 1x1 red RGB PNG
        const PNG_1X1: &[u8] = &[
            0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A, 0x00, 0x00, 0x00, 0x0D,
            0x49, 0x48, 0x44, 0x52, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01,
            0x08, 0x02, 0x00, 0x00, 0x00, 0x90, 0x77, 0x53, 0xDE, 0x00, 0x00, 0x00,
            0x0C, 0x49, 0x44, 0x41, 0x54, 0x08, 0xD7, 0x63, 0xF8, 0xCF, 0xC0, 0x00,
            0x00, 0x03, 0x01, 0x01, 0x00, 0x18, 0xDD, 0x8D, 0xB0, 0x00, 0x00, 0x00,
            0x00, 0x49, 0x45, 0x4E, 0x44, 0xAE, 0x42, 0x60, 0x82,
        ];
        let (empty, sw, sh) = decode_and_resize_rgb(PNG_1X1, 0, 0).unwrap();
        assert!(empty.is_empty());
        assert_eq!((sw, sh), (1, 1));
        let (rgb, _, _) = decode_and_resize_rgb(PNG_1X1, 32, 32).unwrap();
        assert_eq!(rgb.len(), 32 * 32 * 3);
        // Red pixel (255, 0, 0)
        assert!(rgb[0] > 240 && rgb[1] < 15 && rgb[2] < 15);
    }

    #[test]
    fn metal_vit_matches_cpu_reference() {
        // Synthetic 1-layer ViT parity test on Metal GPU vs pure Rust FP32 reference.
        let seq_len = 16usize; // 4x4 grid, merge=2 -> 4 output tokens
        let patch_dim = 32usize;
        let hidden = 64usize;
        let inter = 128usize;
        let heads = 4usize;
        let head_dim = hidden / heads; // 16
        let merge_size = 2usize;
        let out_hidden = 48usize;
        let out_toks = seq_len / (merge_size * merge_size);
        let merge_dim = hidden * merge_size * merge_size;

        let mut seed = 0x1234_5678_u64;
        let mut rand_vec = |n: usize, scale: f32| -> Vec<f32> {
            (0..n).map(|_| {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let u = ((seed >> 40) as f32) / ((1u32 << 24) as f32) - 0.5;
                u * scale
            }).collect()
        };

        let patches = rand_vec(seq_len * patch_dim, 0.8);
        let pos_embeds = rand_vec(seq_len * hidden, 0.2);
        let freqs = rand_vec(seq_len * (head_dim / 2), 1.5);
        let patch_w = rand_vec(hidden * patch_dim, 0.25);
        let patch_b = rand_vec(hidden, 0.1);
        let n1w = rand_vec(hidden, 0.2).into_iter().map(|v| 1.0 + v).collect::<Vec<_>>();
        let n1b = rand_vec(hidden, 0.05);
        let qkvw = rand_vec(3 * hidden * hidden, 0.15);
        let qkvb = rand_vec(3 * hidden, 0.05);
        let prw = rand_vec(hidden * hidden, 0.15);
        let prb = rand_vec(hidden, 0.05);
        let n2w = rand_vec(hidden, 0.2).into_iter().map(|v| 1.0 + v).collect::<Vec<_>>();
        let n2b = rand_vec(hidden, 0.05);
        let f1w = rand_vec(inter * hidden, 0.15);
        let f1b = rand_vec(inter, 0.05);
        let f2w = rand_vec(hidden * inter, 0.15);
        let f2b = rand_vec(hidden, 0.05);
        let mnw = rand_vec(hidden, 0.2).into_iter().map(|v| 1.0 + v).collect::<Vec<_>>();
        let mnb = rand_vec(hidden, 0.05);
        let m1w = rand_vec(merge_dim * merge_dim, 0.1);
        let m1b = rand_vec(merge_dim, 0.05);
        let m2w = rand_vec(out_hidden * merge_dim, 0.1);
        let m2b = rand_vec(out_hidden, 0.05);

        let vt = |v: &[f32]| VisionTensor {
            ptr: v.as_ptr().cast(),
            bytes: std::mem::size_of_val(v),
            dtype: 0,
            pad: 0,
        };
        let blk = VisionBlockDesc {
            norm1_w: vt(&n1w), norm1_b: vt(&n1b),
            qkv_w: vt(&qkvw), qkv_b: vt(&qkvb),
            proj_w: vt(&prw), proj_b: vt(&prb),
            norm2_w: vt(&n2w), norm2_b: vt(&n2b),
            fc1_w: vt(&f1w), fc1_b: vt(&f1b),
            fc2_w: vt(&f2w), fc2_b: vt(&f2b),
        };
        let cu = [0u32, seq_len as u32];
        let desc = VisionEncodeDesc {
            seq_len: seq_len as u32,
            patch_dim: patch_dim as u32,
            hidden: hidden as u32,
            intermediate: inter as u32,
            heads: heads as u32,
            head_dim: head_dim as u32,
            merge_size: merge_size as u32,
            out_hidden: out_hidden as u32,
            depth: 1,
            num_segs: 1,
            eps: 1e-6,
            pad: 0,
            patches: patches.as_ptr(),
            pos_embeds: pos_embeds.as_ptr(),
            freqs: freqs.as_ptr(),
            cu_seqlens: cu.as_ptr(),
            patch_w: vt(&patch_w),
            patch_b: vt(&patch_b),
            blocks: &blk,
            merger_norm_w: vt(&mnw),
            merger_norm_b: vt(&mnb),
            merger_fc1_w: vt(&m1w),
            merger_fc1_b: vt(&m1b),
            merger_fc2_w: vt(&m2w),
            merger_fc2_b: vt(&m2b),
        };
        let mut gpu_out = vec![0.0f32; out_toks * out_hidden];
        let mut err = [0u8; 2048];
        let ok = unsafe {
            emlx_vision_encode(VISION_SHADER.as_ptr().cast(), &desc, gpu_out.as_mut_ptr(), err.as_mut_ptr().cast(), err.len())
        };
        assert!(ok, "vision Metal encode failed: {}", c_error(&err));

        // Pure Rust FP32 reference
        let ln = |x: &[f32], rows: usize, cols: usize, w: &[f32], b: &[f32]| -> Vec<f32> {
            let mut y = vec![0.0f32; rows * cols];
            for r in 0..rows {
                let xr = &x[r * cols..(r + 1) * cols];
                let mean = xr.iter().sum::<f32>() / cols as f32;
                let var = xr.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / cols as f32;
                let inv = 1.0 / (var + 1e-6).sqrt();
                for c in 0..cols {
                    y[r * cols + c] = (xr[c] - mean) * inv * w[c] + b[c];
                }
            }
            y
        };
        let mm = |x: &[f32], m: usize, k: usize, w: &[f32], n: usize, b: &[f32]| -> Vec<f32> {
            let mut y = vec![0.0f32; m * n];
            for r in 0..m {
                for c in 0..n {
                    let mut s = b[c];
                    for kk in 0..k {
                        s += x[r * k + kk] * w[c * k + kk];
                    }
                    y[r * n + c] = s;
                }
            }
            y
        };
        let mut h = mm(&patches, seq_len, patch_dim, &patch_w, hidden, &patch_b);
        for (a, p) in h.iter_mut().zip(&pos_embeds) { *a += *p; }
        let xn = ln(&h, seq_len, hidden, &n1w, &n1b);
        let mut qkv = mm(&xn, seq_len, hidden, &qkvw, 3 * hidden, &qkvb);
        let half_d = head_dim / 2;
        for t in 0..seq_len {
            for hd in 0..heads {
                for d in 0..half_d {
                    let ang = freqs[t * half_d + d];
                    let (cs, sn) = (ang.cos(), ang.sin());
                    let q0_i = t * 3 * hidden + hd * head_dim + d;
                    let q1_i = q0_i + half_d;
                    let (q0, q1) = (qkv[q0_i], qkv[q1_i]);
                    qkv[q0_i] = q0 * cs - q1 * sn;
                    qkv[q1_i] = q1 * cs + q0 * sn;
                    let k0_i = t * 3 * hidden + hidden + hd * head_dim + d;
                    let k1_i = k0_i + half_d;
                    let (k0, k1) = (qkv[k0_i], qkv[k1_i]);
                    qkv[k0_i] = k0 * cs - k1 * sn;
                    qkv[k1_i] = k1 * cs + k0 * sn;
                }
            }
        }
        let mut attn = vec![0.0f32; seq_len * hidden];
        let scale = 1.0 / (head_dim as f32).sqrt();
        for t in 0..seq_len {
            for hd in 0..heads {
                let mut scores = vec![0.0f32; seq_len];
                let mut mx = f32::NEG_INFINITY;
                for s in 0..seq_len {
                    let mut dot = 0.0f32;
                    for d in 0..head_dim {
                        dot += qkv[t * 3 * hidden + hd * head_dim + d]
                             * qkv[s * 3 * hidden + hidden + hd * head_dim + d];
                    }
                    scores[s] = dot * scale;
                    mx = mx.max(scores[s]);
                }
                let mut denom = 0.0f32;
                for sc in &mut scores { *sc = (*sc - mx).exp(); denom += *sc; }
                for d in 0..head_dim {
                    let mut acc = 0.0f32;
                    for s in 0..seq_len {
                        acc += (scores[s] / denom) * qkv[s * 3 * hidden + 2 * hidden + hd * head_dim + d];
                    }
                    attn[t * hidden + hd * head_dim + d] = acc;
                }
            }
        }
        let proj = mm(&attn, seq_len, hidden, &prw, hidden, &prb);
        for (a, b) in h.iter_mut().zip(&proj) { *a += *b; }
        let xn2 = ln(&h, seq_len, hidden, &n2w, &n2b);
        let mut mlp = mm(&xn2, seq_len, hidden, &f1w, inter, &f1b);
        for v in &mut mlp {
            let inner = 0.7978845608_f32 * (*v + 0.044715 * (*v) * (*v) * (*v));
            *v = 0.5 * (*v) * (1.0 + inner.tanh());
        }
        let mlp2 = mm(&mlp, seq_len, inter, &f2w, hidden, &f2b);
        for (a, b) in h.iter_mut().zip(&mlp2) { *a += *b; }
        let mn = ln(&h, seq_len, hidden, &mnw, &mnb);
        let mut m1 = mm(&mn, out_toks, merge_dim, &m1w, merge_dim, &m1b);
        for v in &mut m1 {
            // exact erf approx matches standard GELU
            let x = *v * std::f32::consts::FRAC_1_SQRT_2;
            let s = if x < 0.0 { -1.0f32 } else { 1.0f32 };
            let ax = x.abs();
            let t = 1.0 / (1.0 + 0.3275911 * ax);
            let erf = s * (1.0 - (((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t
                                   - 0.284496736) * t + 0.254829592) * t) * (-ax * ax).exp());
            *v = 0.5 * (*v) * (1.0 + erf);
        }
        let cpu_out = mm(&m1, out_toks, merge_dim, &m2w, out_hidden, &m2b);

        let max_err = gpu_out.iter().zip(&cpu_out).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_err < 1e-2, "Metal ViT max_err={max_err} too high vs FP32 reference");
    }

    #[test]
    fn metal_tiled_vision_sdpa_and_gemm_match_cpu_reference_across_segments_and_tails() {
        // Exercises 64x64 GEMM tails, 32x32 tiled FlashAttention online-softmax rescaling,
        // multi-segment cu_seqlens straddling 32-query tile boundaries, and head_dim in {64, 72, 128}.
        let cases: &[(usize, usize, usize, usize, usize, &[u32])] = &[
            (80, 2, 128, 320, 128, &[0, 20, 52, 80]),
            (76, 1, 72, 144, 72, &[0, 36, 76]),
            (128, 2, 64, 192, 64, &[0, 36, 128]),
        ];
        for &(seq_len, heads, head_dim, inter, out_hidden, cu) in cases {
            let hidden = heads * head_dim;
            let patch_dim = 12usize;
            let merge_size = 2usize;
            let out_toks = seq_len / (merge_size * merge_size);
            let merge_dim = hidden * merge_size * merge_size;

            let make_vec = |n: usize, seed: u32, scale: f32| -> Vec<f32> {
                (0..n)
                    .map(|i| {
                        let x = ((i as u32).wrapping_mul(1664525).wrapping_add(seed)) >> 16;
                        ((x & 0xff) as f32 / 127.5 - 1.0) * scale
                    })
                    .collect()
            };
            let patches = make_vec(seq_len * patch_dim, 3, 0.5);
            let pos_embeds = make_vec(seq_len * hidden, 7, 0.2);
            let freqs = make_vec(seq_len * (head_dim / 2), 11, 0.3);
            let patch_w = make_vec(hidden * patch_dim, 17, 0.15);
            let patch_b = make_vec(hidden, 19, 0.05);
            let n1w: Vec<f32> = (0..hidden).map(|i| 0.9 + (i % 7) as f32 * 0.03).collect();
            let n1b = make_vec(hidden, 23, 0.05);
            let qkvw = make_vec(3 * hidden * hidden, 29, 0.08);
            let qkvb = make_vec(3 * hidden, 31, 0.05);
            let prw = make_vec(hidden * hidden, 37, 0.08);
            let prb = make_vec(hidden, 41, 0.05);
            let n2w: Vec<f32> = (0..hidden).map(|i| 1.0 + (i % 5) as f32 * 0.02).collect();
            let n2b = make_vec(hidden, 43, 0.05);
            let f1w = make_vec(inter * hidden, 47, 0.08);
            let f1b = make_vec(inter, 53, 0.05);
            let f2w = make_vec(hidden * inter, 59, 0.08);
            let f2b = make_vec(hidden, 61, 0.05);
            let mnw: Vec<f32> = (0..hidden).map(|i| 0.95 + (i % 4) as f32 * 0.03).collect();
            let mnb = make_vec(hidden, 67, 0.05);
            let m1w = make_vec(merge_dim * merge_dim, 71, 0.03);
            let m1b = make_vec(merge_dim, 73, 0.05);
            let m2w = make_vec(out_hidden * merge_dim, 79, 0.04);
            let m2b = make_vec(out_hidden, 83, 0.05);

            let vt = |v: &[f32]| VisionTensor {
                ptr: v.as_ptr().cast(),
                bytes: std::mem::size_of_val(v),
                dtype: 0,
                pad: 0,
            };
            let blk = VisionBlockDesc {
                norm1_w: vt(&n1w), norm1_b: vt(&n1b),
                qkv_w: vt(&qkvw), qkv_b: vt(&qkvb),
                proj_w: vt(&prw), proj_b: vt(&prb),
                norm2_w: vt(&n2w), norm2_b: vt(&n2b),
                fc1_w: vt(&f1w), fc1_b: vt(&f1b),
                fc2_w: vt(&f2w), fc2_b: vt(&f2b),
            };
            let desc = VisionEncodeDesc {
                seq_len: seq_len as u32,
                patch_dim: patch_dim as u32,
                hidden: hidden as u32,
                intermediate: inter as u32,
                heads: heads as u32,
                head_dim: head_dim as u32,
                merge_size: merge_size as u32,
                out_hidden: out_hidden as u32,
                depth: 1,
                num_segs: (cu.len() - 1) as u32,
                eps: 1e-6,
                pad: 0,
                patches: patches.as_ptr(),
                pos_embeds: pos_embeds.as_ptr(),
                freqs: freqs.as_ptr(),
                cu_seqlens: cu.as_ptr(),
                patch_w: vt(&patch_w),
                patch_b: vt(&patch_b),
                blocks: &blk,
                merger_norm_w: vt(&mnw),
                merger_norm_b: vt(&mnb),
                merger_fc1_w: vt(&m1w),
                merger_fc1_b: vt(&m1b),
                merger_fc2_w: vt(&m2w),
                merger_fc2_b: vt(&m2b),
            };
            let mut gpu_out = vec![0.0f32; out_toks * out_hidden];
            let mut err = [0u8; 2048];
            let ok = unsafe {
                emlx_vision_encode(
                    VISION_SHADER.as_ptr().cast(),
                    &desc,
                    gpu_out.as_mut_ptr(),
                    err.as_mut_ptr().cast(),
                    err.len(),
                )
            };
            assert!(ok, "tiled Metal vision encode failed (seq={seq_len}, D={head_dim}): {}", c_error(&err));

            let ln = |x: &[f32], rows: usize, cols: usize, w: &[f32], b: &[f32]| -> Vec<f32> {
                let mut y = vec![0.0f32; rows * cols];
                for r in 0..rows {
                    let xr = &x[r * cols..(r + 1) * cols];
                    let mean = xr.iter().sum::<f32>() / cols as f32;
                    let var = xr.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / cols as f32;
                    let inv = 1.0 / (var + 1e-6).sqrt();
                    for c in 0..cols {
                        y[r * cols + c] = (xr[c] - mean) * inv * w[c] + b[c];
                    }
                }
                y
            };
            let mm = |x: &[f32], m: usize, k: usize, w: &[f32], n: usize, b: &[f32]| -> Vec<f32> {
                let mut y = vec![0.0f32; m * n];
                for r in 0..m {
                    for c in 0..n {
                        let mut s = b[c];
                        for kk in 0..k {
                            s += x[r * k + kk] * w[c * k + kk];
                        }
                        y[r * n + c] = s;
                    }
                }
                y
            };
            let mut h = mm(&patches, seq_len, patch_dim, &patch_w, hidden, &patch_b);
            for (a, p) in h.iter_mut().zip(&pos_embeds) { *a += *p; }
            let xn = ln(&h, seq_len, hidden, &n1w, &n1b);
            let mut qkv = mm(&xn, seq_len, hidden, &qkvw, 3 * hidden, &qkvb);
            let half_d = head_dim / 2;
            for t in 0..seq_len {
                for hd in 0..heads {
                    for d in 0..half_d {
                        let ang = freqs[t * half_d + d];
                        let (cs, sn) = (ang.cos(), ang.sin());
                        let q0_i = t * 3 * hidden + hd * head_dim + d;
                        let q1_i = q0_i + half_d;
                        let (q0, q1) = (qkv[q0_i], qkv[q1_i]);
                        qkv[q0_i] = q0 * cs - q1 * sn;
                        qkv[q1_i] = q1 * cs + q0 * sn;
                        let k0_i = t * 3 * hidden + hidden + hd * head_dim + d;
                        let k1_i = k0_i + half_d;
                        let (k0, k1) = (qkv[k0_i], qkv[k1_i]);
                        qkv[k0_i] = k0 * cs - k1 * sn;
                        qkv[k1_i] = k1 * cs + k0 * sn;
                    }
                }
            }
            let mut attn = vec![0.0f32; seq_len * hidden];
            let scale = (head_dim as f32).sqrt().recip();
            for seg in cu.windows(2) {
                let (sa, sb) = (seg[0] as usize, seg[1] as usize);
                for t in sa..sb {
                    for hd in 0..heads {
                        let mut scores = vec![0.0f32; sb - sa];
                        let mut mx = f32::NEG_INFINITY;
                        for (idx, s) in (sa..sb).enumerate() {
                            let mut dot = 0.0f32;
                            for d in 0..head_dim {
                                dot += qkv[t * 3 * hidden + hd * head_dim + d]
                                     * qkv[s * 3 * hidden + hidden + hd * head_dim + d];
                            }
                            scores[idx] = dot * scale;
                            mx = mx.max(scores[idx]);
                        }
                        let mut denom = 0.0f32;
                        for sc in &mut scores { *sc = (*sc - mx).exp(); denom += *sc; }
                        for d in 0..head_dim {
                            let mut acc = 0.0f32;
                            for (idx, s) in (sa..sb).enumerate() {
                                acc += (scores[idx] / denom) * qkv[s * 3 * hidden + 2 * hidden + hd * head_dim + d];
                            }
                            attn[t * hidden + hd * head_dim + d] = acc;
                        }
                    }
                }
            }
            let proj = mm(&attn, seq_len, hidden, &prw, hidden, &prb);
            for (a, b) in h.iter_mut().zip(&proj) { *a += *b; }
            let xn2 = ln(&h, seq_len, hidden, &n2w, &n2b);
            let mut mlp = mm(&xn2, seq_len, hidden, &f1w, inter, &f1b);
            for v in &mut mlp {
                let inner = 0.7978845608_f32 * (*v + 0.044715 * (*v) * (*v) * (*v));
                *v = 0.5 * (*v) * (1.0 + inner.tanh());
            }
            let mlp2 = mm(&mlp, seq_len, inter, &f2w, hidden, &f2b);
            for (a, b) in h.iter_mut().zip(&mlp2) { *a += *b; }
            let mn = ln(&h, seq_len, hidden, &mnw, &mnb);
            let mut m1 = mm(&mn, out_toks, merge_dim, &m1w, merge_dim, &m1b);
            for v in &mut m1 {
                let x = *v * std::f32::consts::FRAC_1_SQRT_2;
                let s = if x < 0.0 { -1.0f32 } else { 1.0f32 };
                let ax = x.abs();
                let t = 1.0 / (1.0 + 0.3275911 * ax);
                let erf = s * (1.0 - (((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t
                                       - 0.284496736) * t + 0.254829592) * t) * (-ax * ax).exp());
                *v = 0.5 * (*v) * (1.0 + erf);
            }
            let cpu_out = mm(&m1, out_toks, merge_dim, &m2w, out_hidden, &m2b);

            let max_err = gpu_out.iter().zip(&cpu_out).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(
                max_err < 1e-2,
                "tiled Metal vision mismatch (seq={seq_len}, D={head_dim}, cu={cu:?}): max_err={max_err}"
            );
        }
    }

    #[test]
    fn metal_vision_nax_bf16_unaligned_zero_copy_matches_cpu_reference() {
        // Exercises Metal 4.0/4.1 NAX vision_gemm_nax and vision_sdpa_nax with BF16 weights
        // (w_dtype=2) at a 2-byte-aligned non-16-byte offset (matching real safetensors shard
        // offsets), zero-copy newBufferWithBytesNoCopy binding, and multi-segment cu_seqlens.
        let seq_len = 80usize;
        let heads = 2usize;
        let head_dim = 64usize;
        let hidden = heads * head_dim; // 128 (multiple of 64 -> hits vision_gemm_nax)
        let inter = 192usize;          // multiple of 64 -> hits vision_gemm_nax
        let out_hidden = 128usize;
        let patch_dim = 12usize;       // non-multiple of 64 -> exercises fallback to vision_gemm_bias
        let merge_size = 2usize;
        let out_toks = seq_len / (merge_size * merge_size);
        let merge_dim = hidden * merge_size * merge_size;

        let make_bf16 = |n: usize, seed: u32, scale: f32| -> (Vec<u16>, Vec<f32>) {
            // Prefix with 7 dummy u16s (14 bytes) so the tensor slice starts at +14 bytes (non-8/16-byte aligned).
            let mut raw = vec![0u16; 7 + n];
            let mut f32v = Vec::with_capacity(n);
            for i in 0..n {
                let x = ((i as u32).wrapping_mul(1664525).wrapping_add(seed)) >> 16;
                let v = ((x & 0xff) as f32 / 127.5 - 1.0) * scale;
                let bits = (v.to_bits() >> 16) as u16;
                raw[7 + i] = bits;
                f32v.push(f32::from_bits((bits as u32) << 16));
            }
            (raw, f32v)
        };
        let make_f32 = |n: usize, seed: u32, scale: f32| -> Vec<f32> {
            (0..n)
                .map(|i| {
                    let x = ((i as u32).wrapping_mul(1664525).wrapping_add(seed)) >> 16;
                    ((x & 0xff) as f32 / 127.5 - 1.0) * scale
                })
                .collect()
        };

        let patches = make_f32(seq_len * patch_dim, 5, 0.5);
        let pos_embeds = make_f32(seq_len * hidden, 9, 0.2);
        let freqs = make_f32(seq_len * (head_dim / 2), 13, 0.3);
        let (patch_b_w, patch_w) = make_bf16(hidden * patch_dim, 19, 0.15);
        let patch_b = make_f32(hidden, 21, 0.05);
        let n1w: Vec<f32> = (0..hidden).map(|i| 1.0 + (i % 7) as f32 * 0.015).collect();
        let n1b = make_f32(hidden, 23, 0.05);
        let (qkv_b_w, qkvw) = make_bf16(3 * hidden * hidden, 29, 0.08);
        let qkvb = make_f32(3 * hidden, 31, 0.05);
        let (pr_b_w, prw) = make_bf16(hidden * hidden, 37, 0.08);
        let prb = make_f32(hidden, 41, 0.05);
        let n2w: Vec<f32> = (0..hidden).map(|i| 0.9 + (i % 4) as f32 * 0.03).collect();
        let n2b = make_f32(hidden, 43, 0.05);
        let (f1_b_w, f1w) = make_bf16(inter * hidden, 47, 0.08);
        let f1b = make_f32(inter, 53, 0.05);
        let (f2_b_w, f2w) = make_bf16(hidden * inter, 59, 0.08);
        let f2b = make_f32(hidden, 61, 0.05);
        let mnw: Vec<f32> = (0..hidden).map(|i| 1.0 + (i % 3) as f32 * 0.03).collect();
        let mnb = make_f32(hidden, 67, 0.05);
        let (m1_b_w, m1w) = make_bf16(merge_dim * merge_dim, 71, 0.03);
        let m1b = make_f32(merge_dim, 73, 0.05);
        let (m2_b_w, m2w) = make_bf16(out_hidden * merge_dim, 79, 0.04);
        let m2b = make_f32(out_hidden, 83, 0.05);

        let vt_f32 = |v: &[f32]| VisionTensor {
            ptr: v.as_ptr().cast(),
            bytes: std::mem::size_of_val(v),
            dtype: 0,
            pad: 0,
        };
        let vt_bf16_unaligned = |v: &[u16]| VisionTensor {
            ptr: v[7..].as_ptr().cast(),
            bytes: std::mem::size_of_val(&v[7..]),
            dtype: 2,
            pad: 0,
        };
        let blk = VisionBlockDesc {
            norm1_w: vt_f32(&n1w), norm1_b: vt_f32(&n1b),
            qkv_w: vt_bf16_unaligned(&qkv_b_w), qkv_b: vt_f32(&qkvb),
            proj_w: vt_bf16_unaligned(&pr_b_w), proj_b: vt_f32(&prb),
            norm2_w: vt_f32(&n2w), norm2_b: vt_f32(&n2b),
            fc1_w: vt_bf16_unaligned(&f1_b_w), fc1_b: vt_f32(&f1b),
            fc2_w: vt_bf16_unaligned(&f2_b_w), fc2_b: vt_f32(&f2b),
        };
        let cu = [0u32, 36, seq_len as u32];
        let desc = VisionEncodeDesc {
            seq_len: seq_len as u32,
            patch_dim: patch_dim as u32,
            hidden: hidden as u32,
            intermediate: inter as u32,
            heads: heads as u32,
            head_dim: head_dim as u32,
            merge_size: merge_size as u32,
            out_hidden: out_hidden as u32,
            depth: 1,
            num_segs: 2,
            eps: 1e-6,
            pad: 0,
            patches: patches.as_ptr(),
            pos_embeds: pos_embeds.as_ptr(),
            freqs: freqs.as_ptr(),
            cu_seqlens: cu.as_ptr(),
            patch_w: vt_bf16_unaligned(&patch_b_w),
            patch_b: vt_f32(&patch_b),
            blocks: &blk,
            merger_norm_w: vt_f32(&mnw),
            merger_norm_b: vt_f32(&mnb),
            merger_fc1_w: vt_bf16_unaligned(&m1_b_w),
            merger_fc1_b: vt_f32(&m1b),
            merger_fc2_w: vt_bf16_unaligned(&m2_b_w),
            merger_fc2_b: vt_f32(&m2b),
        };
        let mut gpu_out = vec![0.0f32; out_toks * out_hidden];
        let mut err = [0u8; 2048];
        let ok = unsafe {
            emlx_vision_encode(
                VISION_SHADER.as_ptr().cast(),
                &desc,
                gpu_out.as_mut_ptr(),
                err.as_mut_ptr().cast(),
                err.len(),
            )
        };
        assert!(ok, "BF16 NAX Metal vision encode failed: {}", c_error(&err));

        let ln = |x: &[f32], rows: usize, cols: usize, w: &[f32], b: &[f32]| -> Vec<f32> {
            let mut y = vec![0.0f32; rows * cols];
            for r in 0..rows {
                let xr = &x[r * cols..(r + 1) * cols];
                let mean = xr.iter().sum::<f32>() / cols as f32;
                let var = xr.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / cols as f32;
                let inv = 1.0 / (var + 1e-6).sqrt();
                for c in 0..cols {
                    y[r * cols + c] = (xr[c] - mean) * inv * w[c] + b[c];
                }
            }
            y
        };
        let mm = |x: &[f32], m: usize, k: usize, w: &[f32], n: usize, b: &[f32]| -> Vec<f32> {
            let mut y = vec![0.0f32; m * n];
            for r in 0..m {
                for c in 0..n {
                    let mut s = b[c];
                    for kk in 0..k {
                        s += x[r * k + kk] * w[c * k + kk];
                    }
                    y[r * n + c] = s;
                }
            }
            y
        };
        let mut h = mm(&patches, seq_len, patch_dim, &patch_w, hidden, &patch_b);
        for (a, p) in h.iter_mut().zip(&pos_embeds) { *a += *p; }
        let xn = ln(&h, seq_len, hidden, &n1w, &n1b);
        let mut qkv = mm(&xn, seq_len, hidden, &qkvw, 3 * hidden, &qkvb);
        let half_d = head_dim / 2;
        for t in 0..seq_len {
            for hd in 0..heads {
                for d in 0..half_d {
                    let ang = freqs[t * half_d + d];
                    let (cs, sn) = (ang.cos(), ang.sin());
                    let q0_i = t * 3 * hidden + hd * head_dim + d;
                    let q1_i = q0_i + half_d;
                    let (q0, q1) = (qkv[q0_i], qkv[q1_i]);
                    qkv[q0_i] = q0 * cs - q1 * sn;
                    qkv[q1_i] = q1 * cs + q0 * sn;
                    let k0_i = t * 3 * hidden + hidden + hd * head_dim + d;
                    let k1_i = k0_i + half_d;
                    let (k0, k1) = (qkv[k0_i], qkv[k1_i]);
                    qkv[k0_i] = k0 * cs - k1 * sn;
                    qkv[k1_i] = k1 * cs + k0 * sn;
                }
            }
        }
        let mut attn = vec![0.0f32; seq_len * hidden];
        let scale = (head_dim as f32).sqrt().recip();
        for seg in cu.windows(2) {
            let (sa, sb) = (seg[0] as usize, seg[1] as usize);
            for t in sa..sb {
                for hd in 0..heads {
                    let mut scores = vec![0.0f32; sb - sa];
                    let mut mx = f32::NEG_INFINITY;
                    for (idx, s) in (sa..sb).enumerate() {
                        let mut dot = 0.0f32;
                        for d in 0..head_dim {
                            dot += qkv[t * 3 * hidden + hd * head_dim + d]
                                 * qkv[s * 3 * hidden + hidden + hd * head_dim + d];
                        }
                        scores[idx] = dot * scale;
                        mx = mx.max(scores[idx]);
                    }
                    let mut denom = 0.0f32;
                    for sc in &mut scores { *sc = (*sc - mx).exp(); denom += *sc; }
                    for d in 0..head_dim {
                        let mut acc = 0.0f32;
                        for (idx, s) in (sa..sb).enumerate() {
                            acc += (scores[idx] / denom) * qkv[s * 3 * hidden + 2 * hidden + hd * head_dim + d];
                        }
                        attn[t * hidden + hd * head_dim + d] = acc;
                    }
                }
            }
        }
        let proj = mm(&attn, seq_len, hidden, &prw, hidden, &prb);
        for (a, b) in h.iter_mut().zip(&proj) { *a += *b; }
        let xn2 = ln(&h, seq_len, hidden, &n2w, &n2b);
        let mut mlp = mm(&xn2, seq_len, hidden, &f1w, inter, &f1b);
        for v in &mut mlp {
            let inner = 0.7978845608_f32 * (*v + 0.044715 * (*v) * (*v) * (*v));
            *v = 0.5 * (*v) * (1.0 + inner.tanh());
        }
        let mlp2 = mm(&mlp, seq_len, inter, &f2w, hidden, &f2b);
        for (a, b) in h.iter_mut().zip(&mlp2) { *a += *b; }
        let mn = ln(&h, seq_len, hidden, &mnw, &mnb);
        let mut m1 = mm(&mn, out_toks, merge_dim, &m1w, merge_dim, &m1b);
        for v in &mut m1 {
            let x = *v * std::f32::consts::FRAC_1_SQRT_2;
            let s = if x < 0.0 { -1.0f32 } else { 1.0f32 };
            let ax = x.abs();
            let t = 1.0 / (1.0 + 0.3275911 * ax);
            let erf = s * (1.0 - (((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t
                                   - 0.284496736) * t + 0.254829592) * t) * (-ax * ax).exp());
            *v = 0.5 * (*v) * (1.0 + erf);
        }
        let cpu_out = mm(&m1, out_toks, merge_dim, &m2w, out_hidden, &m2b);

        let max_err = gpu_out.iter().zip(&cpu_out).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_err < 1e-2, "BF16 NAX Metal vision mismatch: max_err={max_err}");
    }
}
