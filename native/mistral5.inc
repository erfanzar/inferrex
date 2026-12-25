// Part of linear.m: GPU-resident Mistral Large 5 single-command-buffer forward pass.
// Reuses EmlxLinear's Metal 4 command queue / residency set, staging buffer, and private pool.

typedef struct {
    id<MTLComputePipelineState> wide_read_norm;
    id<MTLComputePipelineState> rms_norm;
    id<MTLComputePipelineState> rms_norm_out;
    id<MTLComputePipelineState> add_residual;
    id<MTLComputePipelineState> mtp_fuse_cat;
    id<MTLComputePipelineState> wide_write;
    id<MTLComputePipelineState> wide_write_read_norm;
    id<MTLComputePipelineState> gdp_conv;
    id<MTLComputePipelineState> gdp_delta_gate;
    id<MTLComputePipelineState> mqa_write_kv;
    id<MTLComputePipelineState> mqa_flash;
    id<MTLComputePipelineState> idx_qnorm;
    id<MTLComputePipelineState> idx_knorm_write;
    id<MTLComputePipelineState> idx_score;
    id<MTLComputePipelineState> idx_topk;
    id<MTLComputePipelineState> moe_select;
    id<MTLComputePipelineState> moe_group;
    id<MTLComputePipelineState> moe_w1_act;
    id<MTLComputePipelineState> moe_w1_act_grp;
    id<MTLComputePipelineState> moe_w2_combine;
    id<MTLComputePipelineState> moe_w2_grp;
    id<MTLComputePipelineState> moe_w1_act_u2;
    id<MTLComputePipelineState> moe_w1_act_grp_u2;
    id<MTLComputePipelineState> moe_w2_combine_u2;
    id<MTLComputePipelineState> moe_w2_grp_u2;
    id<MTLComputePipelineState> moe_reduce;
    id<MTLComputePipelineState> mxfp4_moe_w1_act;
    id<MTLComputePipelineState> mxfp4_moe_w2_combine;
    id<MTLComputePipelineState> quantize_q8_to_q2;
    id<MTLComputePipelineState> quantize_quant_to_q2;
    id<MTLComputePipelineState> q2_lm_head_topk;
    id<MTLComputePipelineState> q2_lm_head_topk_batch[4];
    id<MTLComputePipelineState> gather_rows;
    id<MTLComputePipelineState> q8_rescore_tiles;
    id<MTLComputePipelineState> quant_rescore_tiles;
    id<MTLComputePipelineState> greedy_tiles;
    id<MTLComputePipelineState> mtp_reduce_embed_q8;
    id<MTLComputePipelineState> q8_pairs[8];
    id<MTLComputePipelineState> q8_pairs512[8];
    id<MTLComputePipelineState> q8_quads512[8];
    id<MTLComputePipelineState> q8_k4[8];
    id<MTLComputePipelineState> bf16_k4[8];
    id<MTLComputePipelineState> bf16_pairs[8];
    // Optional Metal 4.1 NAX pipelines for count >= 5 batched Q8 projections (1 weight read per batch).
    id<MTLComputePipelineState> nax_q8_16x64;
    id<MTLComputePipelineState> cast_f32_to_f16;
    id<MTLComputePipelineState> m5_clamp_f32;
    id<MTLComputePipelineState> m5_clamp_f32_to_f16;
} M5Pipelines;

@interface EmlxM5State : NSObject {
@public
    M5Pipelines p;
    id prefill;
    // Shared 2-bit g64 GPU shadow of lm_head for fast MTP drafting (240 MiB, built once in ~3 ms).
    id<MTLBuffer> q2_head_buf;
    void *q2_src_packed;
    size_t q2_src_offset;
    uint32_t q2_rows;
    uint32_t q2_cols;
    uint32_t q2_fmt;
}
@end
@implementation EmlxM5State
- (void)dealloc {
    prefill = nil;
    if (q2_head_buf) {
        mtl4_untrack_buffer(q2_head_buf);
        q2_head_buf = nil;
    }
}
@end

static EmlxM5State *m5_ensure_pipelines(EmlxLinear *linear, char *error, size_t capacity) {
    if (linear->m5) return (EmlxM5State *)linear->m5;
    id<MTLDevice> device = linear->queue.device;
    id<MTLLibrary> lib = linear->library;
    EmlxM5State *st = [EmlxM5State new];
    if (!st || !lib) {
        report(error, capacity, @"Could not initialize Mistral 5 Metal pipelines");
        return nil;
    }
    NSError *err = nil;
    NSString *plainNames[] = {
        @"m5_wide_read_norm", @"m5_rms_norm", @"m5_rms_norm_out", @"m5_add_residual", @"m5_mtp_fuse_cat",
        @"m5_wide_write", @"m5_wide_write_read_norm",
        @"m5_gdp_conv", @"m5_gdp_delta_gate",
        @"m5_mqa_write_kv", @"m5_mqa_flash",
        @"m5_idx_qnorm", @"m5_idx_knorm_write", @"m5_idx_score", @"m5_idx_topk",
        @"m5_moe_select", @"m5_moe_group", @"m5_moe_w1_act", @"m5_moe_w1_act_grp",
        @"m5_moe_w2_combine", @"m5_moe_w2_grp",
        @"m5_moe_w1_act_u2", @"m5_moe_w1_act_grp_u2",
        @"m5_moe_w2_combine_u2", @"m5_moe_w2_grp_u2", @"m5_moe_reduce",
        @"m5_mxfp4_moe_w1_act", @"m5_mxfp4_moe_w2_combine",
        @"m5_quantize_q8_to_q2", @"m5_quantize_quant_to_q2", @"m5_q2_lm_head_topk", @"m5_gather_rows",
        @"m5_q8_rescore_tiles", @"m5_quant_rescore_tiles",
        @"m5_greedy_tiles", @"m5_mtp_reduce_embed_q8"
    };
    id<MTLComputePipelineState> __strong *plainDst[] = {
        &st->p.wide_read_norm, &st->p.rms_norm, &st->p.rms_norm_out, &st->p.add_residual, &st->p.mtp_fuse_cat,
        &st->p.wide_write, &st->p.wide_write_read_norm,
        &st->p.gdp_conv, &st->p.gdp_delta_gate,
        &st->p.mqa_write_kv, &st->p.mqa_flash,
        &st->p.idx_qnorm, &st->p.idx_knorm_write, &st->p.idx_score, &st->p.idx_topk,
        &st->p.moe_select, &st->p.moe_group, &st->p.moe_w1_act, &st->p.moe_w1_act_grp,
        &st->p.moe_w2_combine, &st->p.moe_w2_grp,
        &st->p.moe_w1_act_u2, &st->p.moe_w1_act_grp_u2,
        &st->p.moe_w2_combine_u2, &st->p.moe_w2_grp_u2, &st->p.moe_reduce,
        &st->p.mxfp4_moe_w1_act, &st->p.mxfp4_moe_w2_combine,
        &st->p.quantize_q8_to_q2, &st->p.quantize_quant_to_q2, &st->p.q2_lm_head_topk, &st->p.gather_rows,
        &st->p.q8_rescore_tiles, &st->p.quant_rescore_tiles,
        &st->p.greedy_tiles, &st->p.mtp_reduce_embed_q8
    };
    for (size_t i = 0; i < sizeof(plainNames) / sizeof(*plainNames); ++i) {
        id<MTLFunction> fn = [lib newFunctionWithName:plainNames[i]];
        if (!fn) {
            report(error, capacity, [NSString stringWithFormat:@"Missing Mistral 5 kernel %@", plainNames[i]]);
            return nil;
        }
        id<MTLComputePipelineState> pso = [device newComputePipelineStateWithFunction:fn error:&err];
        if (!pso) {
            report(error, capacity, err.localizedDescription ?: @"Mistral 5 pipeline creation failed");
            return nil;
        }
        *plainDst[i] = pso;
    }
    NSString *tileNames[6] = {@"m5_q8_pairs", @"m5_q8_pairs512", @"m5_q8_quads512", @"m5_q8_k4", @"m5_bf16_k4", @"m5_bf16_pairs"};
    id<MTLComputePipelineState> __strong *tileDst[6] = {st->p.q8_pairs, st->p.q8_pairs512, st->p.q8_quads512, st->p.q8_k4, st->p.bf16_k4, st->p.bf16_pairs};
    for (size_t k = 0; k < 6; ++k) {
        for (uint32_t t = 0; t < 8; ++t) {
            uint32_t val = t + 1u;
            MTLFunctionConstantValues *vals = [MTLFunctionConstantValues new];
            [vals setConstantValue:&val type:MTLDataTypeUInt atIndex:0];
            id<MTLFunction> fn = [lib newFunctionWithName:tileNames[k] constantValues:vals error:&err];
            if (!fn) {
                report(error, capacity, err.localizedDescription ?: @"Missing Mistral 5 tiled kernel");
                return nil;
            }
            id<MTLComputePipelineState> pso = [device newComputePipelineStateWithFunction:fn error:&err];
            if (!pso) {
                report(error, capacity, err.localizedDescription ?: @"Mistral 5 tiled pipeline failed");
                return nil;
            }
            tileDst[k][t] = pso;
        }
    }
    for (uint32_t t = 0; t < 4; ++t) {
        uint32_t val = t + 1u;
        MTLFunctionConstantValues *vals = [MTLFunctionConstantValues new];
        [vals setConstantValue:&val type:MTLDataTypeUInt atIndex:0];
        id<MTLFunction> fn = [lib newFunctionWithName:@"m5_q2_lm_head_topk_batch" constantValues:vals error:&err];
        if (!fn) {
            report(error, capacity, @"Missing Mistral 5 batched Q2 lm_head kernel");
            return nil;
        }
        id<MTLComputePipelineState> pso = [device newComputePipelineStateWithFunction:fn error:&err];
        if (!pso) {
            report(error, capacity, err.localizedDescription ?: @"Mistral 5 batched Q2 lm_head pipeline failed");
            return nil;
        }
        st->p.q2_lm_head_topk_batch[t] = pso;
    }
    if (linear->has_metal41) {
        st->p.nax_q8_16x64 = quant_get_pso(linear, @"quant_nax_int8_g64_hyb_16x64", 0, false);
        st->p.cast_f32_to_f16 = quant_get_pso(linear, @"quant_cast_f32_to_f16", 0, false);
        st->p.m5_clamp_f32 = quant_get_pso(linear, @"quant_apply_m5_clamp_f32", 0, false);
        st->p.m5_clamp_f32_to_f16 = quant_get_pso(linear, @"quant_apply_m5_clamp_f32_to_f16", 0, false);
    }
    linear->m5 = st;
    return st;
}

typedef struct {
    uint32_t hidden, count, logit_off, norm_off;
    float eps;
} M5ReadNormShape;

typedef struct {
    uint32_t width, count, norm_off;
    float eps;
} M5RmsShape;

typedef struct {
    uint32_t hidden, count, write_off, ret_off, has_extra;
    float max_forget;
} M5WriteShape;

typedef struct {
    uint32_t hidden, count, write_off, ret_off, read_off, norm_off;
    float max_forget, eps;
} M5WriteReadShape;

typedef struct {
    uint32_t cols, rows;
    float clamp_scale;
    uint32_t pad;
} M5ProjShape;

typedef struct {
    uint32_t m, rows, cols, pad;
    float clamp_scale;
} M5PrefillActParams;

typedef struct {
    uint32_t vocab, vocab_tiles, hidden, step_idx, do_embed;
    uint32_t embed_w_off, embed_s_off, embed_b_off;
} M5MtpBridgeShape;

typedef struct {
    uint32_t heads, dk, dv, steps, kernel_size, channels, packed_stride;
    uint32_t span, first;
    uint32_t conv_off, a_log_off, dt_bias_off, o_norm_off;
    uint32_t hist_off;
    float eps;
    uint32_t snap_stride;
} M5GdpShape;

typedef struct {
    uint32_t hidden, count, norm_e_off, norm_h_off;
    float eps;
} M5MtpFuseShape;

typedef struct {
    uint32_t width, count, has_b, pad;
} M5AddShape;

typedef struct {
    uint32_t rows, cols, cand_count, pad;
} M5Q2Shape;

typedef struct {
    uint32_t rows, cols, cand_count, fmt;
    float tensor_scale;
    uint32_t pad0, pad1, pad2;
} M5Q2QuantShape;

typedef struct {
    uint32_t heads, dim, qkv_stride;
    uint32_t base_pos, span, first;
    uint32_t kv_fp16, use_indices, topk;
} M5MqaShape;

typedef struct {
    uint32_t hidden, idx_heads, idx_dim, topk;
    uint32_t base_pos, count, kv_fp16, score_stride;
    uint32_t q_norm_w_off, q_norm_b_off, k_norm_w_off, k_norm_b_off;
    float eps;
} M5IdxShape;

typedef struct {
    uint32_t experts, top_k, latent, inter;
    uint32_t count, bias_off, layer_id, pad;
    float scale, clamp_scale;
} M5MoeShape;

// Per-sequence span metadata for cross-request batched Mistral 5 decode/verification.
typedef struct {
    uint32_t tok_off;
    uint32_t tok_len;
    uint32_t base_pos;
    uint32_t record_gdp_snaps;
    uint32_t restore_gdp_snap_idx;
    uint32_t pad;
} M5SeqSpan;

// Per-layer packed descriptor supplied by Rust.
// attn_kind: 0 = GDP (linear_attention), 1 = MQA (full_attention).
// ffn_kind:  0 = None, 1 = Dense, 2 = MoE.
typedef struct {
    uint32_t attn_kind;
    uint32_t ffn_kind;
    uint32_t has_indexer;
    uint32_t pad0;
    void *aux_buf;
    void **state_buf; // GDP [heads*dv*dk + channels*(k-1)] or MQA KV [pos*2*dim]
    void **idx_k_buf; // MQA DSA indexer key cache [pos*idx_dim]
    void **snap_buf;  // GDP transactional snapshot slots [count * gdp_bytes]
    // Offsets in floats into aux_buf:
    uint32_t attn_read_off, attn_write_off, attn_ret_off, input_norm_off;
    uint32_t conv_off, a_log_off, dt_bias_off, o_norm_off;
    uint32_t idx_qnorm_w_off, idx_qnorm_b_off, idx_knorm_w_off, idx_knorm_b_off;
    uint32_t shortcut_read_off, shortcut_norm_off, router_bias_off, routed_norm_off;
    uint32_t ffn_read_off, ffn_write_off, ffn_ret_off, post_norm_off;
    // Shared packed Metal projections (must be packed!):
    Projection attn_in_proj;   // wqkv_gate (8b) or qkv_proj (8b)
    Projection attn_beta_proj; // w_decay_beta (bf16, GDP only)
    Projection attn_o_proj;    // o_proj (8b)
    Projection idx_wq_b;       // indexer.wq_b (8b, MQA only)
    Projection idx_wk;         // indexer.wk (bf16, MQA only)
    Projection idx_wproj;      // indexer.weights_proj (bf16, MQA only)
    Projection ffn_w1;         // dense.w1 or shared_experts.w1 (8b)
    Projection ffn_w2;         // dense.w2 or shared_experts.w2 (8b)
    Projection moe_gate;       // gate (bf16)
    Projection moe_down;       // routed_expert_down_proj (8b)
    Projection moe_up;         // routed_expert_up_proj (8b)
    void *expert_table_buf;    // 512 x [w1_addr, w2_addr] Metal buffer
} M5LayerDesc;

typedef struct {
    uint32_t hidden, expert_bits;
    float eps, max_forget, clamp_scale, routed_scale;
    uint32_t heads, dim;
    uint32_t idx_heads, idx_dim, idx_topk;
    float idx_eps;
    uint32_t linear_heads, dk, dv, steps, kernel_size, channels;
    uint32_t experts, top_k, latent, moe_inter, dense_inter;
    uint32_t base_pos, kv_fp16;
    // Readout & optional lm_head:
    void *readout_aux_buf;
    uint32_t readout_logit_off, readout_norm_off;
    Projection lm_head;
    uint32_t do_readout;
    uint32_t do_greedy;
    uint32_t greedy_last_only;
    uint32_t record_gdp_snaps;
    uint32_t restore_gdp_snap_idx; // 0 = none; >0 = restore GDP from snap slot (idx - 1) before layer 0
} M5RunConfig;

static bool m5_bind_proj_direct(const Projection *job, id<MTLBuffer> __autoreleasing *buf,
                                size_t *w_off, size_t *s_off, size_t *b_off) {
    if (!job->packed || job->layout.quant_fmt != 0u) return false;
    id<MTLBuffer> wb = (__bridge id<MTLBuffer>)job->packed;
    size_t base = job->packed_offset;
    if (base > wb.length) return false;
    Slice tr = {0};
    Layout l = job->layout;
    if (!packed_regions(job->rows * l.weight_stride, job->rows * l.param_stride, wb.length - base, &tr))
        return false;
    *buf = wb;
    *w_off = base + tr.weights;
    *s_off = base + tr.scales;
    *b_off = base + tr.biases;
    return true;
}

static bool m5_encode_q8(EmlxLinear *linear, const M5Pipelines *p, id<MTLComputeCommandEncoder> enc,
                         const Projection *job, size_t in_off, size_t out_off, size_t stop_off,
                         size_t count, float clamp_scale) {
    if (job->layout.quant_fmt != 0u) {
        if (!job->packed) return false;
        uint32_t qfmt = job->layout.quant_fmt - 1u;
        id<MTLBuffer> wb = (__bridge id<MTLBuffer>)job->packed;
        uint32_t cols = job->layout.cols;
        uint32_t rows = (uint32_t)job->rows;
        uint64_t stop_addr = linear->staging.gpuAddress + (uint64_t)stop_off;
        size_t need = quant_work_bytes_needed((uint32_t)count, rows, cols);
        id<MTLBuffer> work = quant_ensure_scratch(linear, need);
        if (!encode_quant_matmul_ex(linear, enc, qfmt, 0u, 0u,
                                    linear->staging, in_off, wb, job->packed_offset,
                                    linear->staging, out_off,
                                    cols, rows, (uint32_t)count, job->layout.tensor_scale,
                                    work, 0, work ? work.length : 0, 0u, stop_addr, clamp_scale)) {
            return false;
        }
        return true;
    }
    id<MTLBuffer> wb = nil;
    size_t w_off = 0, s_off = 0, b_off = 0;
    if (!m5_bind_proj_direct(job, &wb, &w_off, &s_off, &b_off)) return false;
    uint32_t cols = job->layout.cols;
    uint32_t rows = (uint32_t)job->rows;
    M5ProjShape ps = {cols, rows, clamp_scale, 0u};
    bool use_k4 = (rows <= 1024u && cols >= 1024u && cols % 1024u == 0u &&
                   p->q8_k4[0].maxTotalThreadsPerThreadgroup >= 128);
    bool use_q512 = (!use_k4 && cols % 512u == 0u && rows >= 8192u && rows % 4u == 0u);
    bool use_p512 = (!use_k4 && !use_q512 && cols % 512u == 0u && rows >= 2048u && rows % 2u == 0u);
    [enc setBuffer:linear->staging offset:in_off atIndex:0];
    [enc setBuffer:wb offset:w_off atIndex:1];
    [enc setBuffer:linear->staging offset:out_off atIndex:2];
    [enc setBytes:&ps length:sizeof(ps) atIndex:3];
    [enc setBuffer:wb offset:s_off atIndex:4];
    [enc setBuffer:wb offset:b_off atIndex:5];
    [enc setBuffer:linear->staging offset:stop_off atIndex:6];
    for (size_t done = 0; done < count;) {
        size_t left = count - done;
        size_t max_t = (use_q512 || use_p512) ? (size_t)4 : (size_t)8;
        size_t tile = MIN(left, max_t);
        size_t groups = left / tile;
        if (done) {
            [enc setBufferOffset:in_off + done * cols * sizeof(float) atIndex:0];
            [enc setBufferOffset:out_off + done * rows * sizeof(float) atIndex:2];
        }
        if (use_k4) {
            [enc setComputePipelineState:p->q8_k4[tile - 1]];
            [enc dispatchThreadgroups:MTLSizeMake(rows, groups, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else if (use_q512) {
            id<MTLComputePipelineState> pso = p->q8_quads512[tile - 1];
            [enc setComputePipelineState:pso];
            size_t threads = pso.maxTotalThreadsPerThreadgroup >= 128 ? 128 : SimdWidth;
            [enc dispatchThreads:MTLSizeMake((size_t)(rows / 4) * SimdWidth, groups, 1)
           threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
        } else if (use_p512) {
            id<MTLComputePipelineState> pso = p->q8_pairs512[tile - 1];
            [enc setComputePipelineState:pso];
            size_t threads = pso.maxTotalThreadsPerThreadgroup >= 128 ? 128 : SimdWidth;
            [enc dispatchThreads:MTLSizeMake((size_t)(rows / 2) * SimdWidth, groups, 1)
           threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
        } else {
            id<MTLComputePipelineState> pso = p->q8_pairs[tile - 1];
            [enc setComputePipelineState:pso];
            size_t threads = (rows > 512 && pso.maxTotalThreadsPerThreadgroup >= 128) ? 128 : SimdWidth;
            [enc dispatchThreads:MTLSizeMake((size_t)(rows / 2) * SimdWidth, groups, 1)
           threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
        }
        done += groups * tile;
    }
    return true;
}

static inline bool m5_can_use_nax_q8(const M5Pipelines *p, const Projection *job,
                                     size_t count, float clamp_scale) {
    return count >= 5u && count <= 16u &&
           job->layout.quant_fmt == 0u &&
           job->layout.bits == 8u && job->layout.group == 64u && job->layout.format == 2u &&
           job->rows >= 2048u && job->layout.cols >= 1024u && (job->layout.cols % 64u) == 0u &&
           p->nax_q8_16x64 != nil && p->cast_f32_to_f16 != nil &&
           (clamp_scale == 0.0f || p->m5_clamp_f32 != nil);
}

static inline void m5_encode_cast_f16(EmlxLinear *linear, const M5Pipelines *p,
                                      id<MTLComputeCommandEncoder> enc,
                                      size_t src_off, size_t dst_off, size_t elems) {
    uint32_t n = (uint32_t)elems;
    [enc setComputePipelineState:p->cast_f32_to_f16];
    [enc setBuffer:linear->staging offset:src_off atIndex:0];
    [enc setBuffer:linear->staging offset:dst_off atIndex:1];
    [enc setBytes:&n length:sizeof(n) atIndex:2];
    [enc dispatchThreads:MTLSizeMake(elems, 1, 1)
   threadsPerThreadgroup:MTLSizeMake(MIN((size_t)256, elems), 1, 1)];
}

static bool m5_encode_q8_nax_ready(EmlxLinear *linear, const M5Pipelines *p,
                                   id<MTLComputeCommandEncoder> enc,
                                   const Projection *job, size_t a_f16_off, size_t out_off,
                                   size_t count) {
    id<MTLBuffer> wb = nil;
    size_t w_off = 0, s_off = 0, b_off = 0;
    if (!m5_bind_proj_direct(job, &wb, &w_off, &s_off, &b_off)) return false;
    uint32_t cols = job->layout.cols;
    uint32_t rows = (uint32_t)job->rows;
    QuantMatParams qp = {(uint32_t)count, rows, cols, 1u, 0u, 1u, 1.0f, 1.0f, 0u, 0.0f, 0u};
    [enc setComputePipelineState:p->nax_q8_16x64];
    [enc setBuffer:linear->staging offset:a_f16_off atIndex:0];
    [enc setBuffer:wb offset:w_off atIndex:1];
    [enc setBuffer:wb offset:s_off atIndex:2];
    [enc setBuffer:wb offset:b_off atIndex:3];
    [enc setBuffer:linear->staging offset:out_off atIndex:4];
    [enc setBytes:&qp length:sizeof(qp) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake((rows + 63u) / 64u, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    return true;
}

static bool m5_encode_q8_opt_nax(EmlxLinear *linear, const M5Pipelines *p,
                                 id<MTLComputeCommandEncoder> enc,
                                 const Projection *job, size_t in_off, size_t out_off,
                                 size_t cast_off, size_t stop_off,
                                 size_t count, float clamp_scale) {
    if (job->layout.quant_fmt != 0u && cast_off != SIZE_MAX &&
        count >= 5u && count <= 16u && job->rows >= 2048u &&
        linear->has_metal41 && p->cast_f32_to_f16 != nil &&
        (clamp_scale == 0.0f || p->m5_clamp_f32 != nil)) {
        uint32_t qfmt = job->layout.quant_fmt - 1u;
        if (job->packed && quant_nax_supported_shape(linear, qfmt, (uint32_t)job->rows, job->layout.cols)) {
            m5_encode_cast_f16(linear, p, enc, in_off, cast_off, count * (size_t)job->layout.cols);
            staging_barrier(linear, enc);
            id<MTLBuffer> wb = (__bridge id<MTLBuffer>)job->packed;
            size_t need = quant_work_bytes_needed((uint32_t)count, (uint32_t)job->rows, job->layout.cols);
            id<MTLBuffer> work = quant_ensure_scratch(linear, need);
            if (!encode_quant_matmul_ex(linear, enc, qfmt, 1u, 0u,
                                        linear->staging, cast_off, wb, job->packed_offset,
                                        linear->staging, out_off,
                                        job->layout.cols, (uint32_t)job->rows, (uint32_t)count,
                                        job->layout.tensor_scale,
                                        work, 0, work ? work.length : 0, 2u, 0u, 0.0f)) {
                return false;
            }
            if (clamp_scale > 0.0f) {
                staging_barrier(linear, enc);
                size_t total = count * job->rows;
                uint64_t stop_addr = linear->staging.gpuAddress + (uint64_t)stop_off;
                QuantActPostParams ap = {(uint32_t)total, clamp_scale, stop_addr};
                [enc setComputePipelineState:p->m5_clamp_f32];
                [enc setBuffer:linear->staging offset:out_off atIndex:0];
                [enc setBytes:&ap length:sizeof(ap) atIndex:1];
                [enc dispatchThreads:MTLSizeMake(total, 1, 1)
               threadsPerThreadgroup:MTLSizeMake(MIN((size_t)256, total), 1, 1)];
            }
            return true;
        }
    }
    if (cast_off != SIZE_MAX && m5_can_use_nax_q8(p, job, count, clamp_scale)) {
        m5_encode_cast_f16(linear, p, enc, in_off, cast_off, count * (size_t)job->layout.cols);
        staging_barrier(linear, enc);
        if (!m5_encode_q8_nax_ready(linear, p, enc, job, cast_off, out_off, count)) return false;
        if (clamp_scale > 0.0f) {
            staging_barrier(linear, enc);
            size_t total = count * job->rows;
            uint64_t stop_addr = linear->staging.gpuAddress + (uint64_t)stop_off;
            QuantActPostParams ap = {(uint32_t)total, clamp_scale, stop_addr};
            [enc setComputePipelineState:p->m5_clamp_f32];
            [enc setBuffer:linear->staging offset:out_off atIndex:0];
            [enc setBytes:&ap length:sizeof(ap) atIndex:1];
            [enc dispatchThreads:MTLSizeMake(total, 1, 1)
           threadsPerThreadgroup:MTLSizeMake(MIN((size_t)256, total), 1, 1)];
        }
        return true;
    }
    return m5_encode_q8(linear, p, enc, job, in_off, out_off, stop_off, count, clamp_scale);
}

static bool m5_encode_bf16(EmlxLinear *linear, const M5Pipelines *p, id<MTLComputeCommandEncoder> enc,
                           const Projection *job, size_t in_off, size_t out_off, size_t stop_off,
                           size_t count) {
    if (job->layout.quant_fmt != 0u) {
        return m5_encode_q8(linear, p, enc, job, in_off, out_off, stop_off, count, 0.0f);
    }
    id<MTLBuffer> wb = nil;
    size_t w_off = 0, s_off = 0, b_off = 0;
    if (!m5_bind_proj_direct(job, &wb, &w_off, &s_off, &b_off)) return false;
    uint32_t cols = job->layout.cols;
    uint32_t rows = (uint32_t)job->rows;
    M5ProjShape ps = {cols, rows, 0.0f, 0u};
    bool use_pairs = (rows > 512u && rows % 2u == 0u && cols % 256u == 0u);
    [enc setBuffer:linear->staging offset:in_off atIndex:0];
    [enc setBuffer:wb offset:w_off atIndex:1];
    [enc setBuffer:linear->staging offset:out_off atIndex:2];
    [enc setBytes:&ps length:sizeof(ps) atIndex:3];
    [enc setBuffer:linear->staging offset:stop_off atIndex:4];
    for (size_t done = 0; done < count;) {
        size_t left = count - done;
        size_t tile = MIN(left, (size_t)8);
        size_t groups = left / tile;
        if (done) {
            [enc setBufferOffset:in_off + done * cols * sizeof(float) atIndex:0];
            [enc setBufferOffset:out_off + done * rows * sizeof(float) atIndex:2];
        }
        if (use_pairs) {
            id<MTLComputePipelineState> pso = p->bf16_pairs[tile - 1];
            [enc setComputePipelineState:pso];
            size_t threads = pso.maxTotalThreadsPerThreadgroup >= 128 ? 128 : SimdWidth;
            [enc dispatchThreads:MTLSizeMake((size_t)(rows / 2) * SimdWidth, groups, 1)
           threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
        } else {
            [enc setComputePipelineState:p->bf16_k4[tile - 1]];
            [enc dispatchThreadgroups:MTLSizeMake(rows, groups, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
        done += groups * tile;
    }
    return true;
}

static id<MTLBuffer> m5_ensure_state_mtl3(EmlxLinear *linear, id<MTLCommandBuffer> cmd,
                                          id<MTLBlitCommandEncoder> __strong *blit_ref,
                                          id<MTLBuffer> old, size_t need_bytes, bool growable) {
    if (old && old.length >= need_bytes) return old;
    size_t bytes = growable ? MAX(need_bytes, old ? old.length * 2 : (size_t)65536) : need_bytes;
    if (bytes > cmd.device.maxBufferLength) return nil;
    id<MTLBuffer> mem = pool_take(linear, bytes);
    if (!mem) return nil;
    if (!growable || old) {
        if (!*blit_ref) {
            *blit_ref = [cmd blitCommandEncoder];
            if (!*blit_ref) return nil;
        }
        if (old) [*blit_ref copyFromBuffer:old sourceOffset:0 toBuffer:mem destinationOffset:0 size:old.length];
        else [*blit_ref fillBuffer:mem range:NSMakeRange(0, bytes) value:0];
    }
    return mem;
}

#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
API_AVAILABLE(macos(26.0))
static id<MTLBuffer> m5_ensure_state_mtl4(EmlxLinear *linear, EmlxMtl4State *m4,
                                          id<MTL4ComputeCommandEncoder> enc4, bool *did_blit,
                                          id<MTLBuffer> old, size_t need_bytes, bool growable) {
    if (old && old.length >= need_bytes) return old;
    size_t bytes = growable ? MAX(need_bytes, old ? old.length * 2 : (size_t)65536) : need_bytes;
    if (bytes > linear->queue.device.maxBufferLength) return nil;
    id<MTLBuffer> mem = pool_take(linear, bytes);
    if (!mem) return nil;
    if (!growable || old) {
        (void)mtl4_ensure_resident(m4, mem);
        if (old) {
            (void)mtl4_ensure_resident(m4, old);
            [enc4 copyFromBuffer:old sourceOffset:0 toBuffer:mem destinationOffset:0 size:old.length];
        } else {
            [enc4 fillBuffer:mem range:NSMakeRange(0, bytes) value:0];
        }
        *did_blit = true;
    }
    return mem;
}
#endif

// Execute Mistral 5 layers `start_layer..layer_count` across `seq_count` concurrent sequences
// (`1 <= seq_count <= 8`, total `count <= 16` tokens) in ONE Metal command buffer and ONE wait!
// All shared Q8/BF16 projections, MoE expert reads (grouped via moe_group), and greedy lm_head
// execute once across all `count` tokens, while GDP/MQA/DSA indexer state stays strictly isolated
// per sequence. On a cold MoE miss at layer L, `layer_status[L] & 1 != 0` before any sequence's
// layer-L state is mutated so the caller can load missing experts and resume cleanly at layer L.
bool emlx_mistral5_forward_batch(void *handle,
                                 const M5RunConfig *cfg,
                                 const M5LayerDesc *layers,
                                 size_t start_layer,
                                 size_t layer_count,
                                 const M5SeqSpan *seqs,
                                 size_t seq_count,
                                 void **seq_state_bufs,
                                 void **seq_idx_k_bufs,
                                 void **seq_snap_bufs,
                                 float *streams_io,
                                 size_t count,
                                 void *const *slabs,
                                 size_t slab_count,
                                 uint32_t *layer_status_out,
                                 uint32_t *layer_ids_out,
                                 float *final_hidden_out,
                                 uint32_t *greedy_tokens_out,
                                 char *error,
                                 size_t capacity) {
    @autoreleasepool {
        EmlxLinear *linear = (__bridge EmlxLinear *)handle;
        if (!ensure_staging(linear, error, capacity)) return false;
        EmlxM5State *m5 = m5_ensure_pipelines(linear, error, capacity);
        if (!m5) return false;
        if (!count || count > 16 || !seq_count || seq_count > 8 || !seqs || !seq_state_bufs ||
            start_layer > layer_count || layer_count > 64) {
            report(error, capacity, @"Invalid Mistral 5 batched dispatch bounds");
            return false;
        }
        size_t total_seq_toks = 0;
        size_t max_end = 0;
        for (size_t s = 0; s < seq_count; ++s) {
            if (!seqs[s].tok_len || seqs[s].tok_off != total_seq_toks) {
                report(error, capacity, @"Invalid Mistral 5 sequence span layout");
                return false;
            }
            total_seq_toks += seqs[s].tok_len;
            size_t end = (size_t)seqs[s].base_pos + seqs[s].tok_len;
            if (end > max_end) max_end = end;
        }
        if (total_seq_toks != count) {
            report(error, capacity, @"Mistral 5 sequence span sum disagrees with token count");
            return false;
        }

        const M5Pipelines *p = &m5->p;
        size_t hidden = cfg->hidden;
        size_t packed_stride = cfg->channels + (size_t)cfg->linear_heads * cfg->dv;
        size_t qkv_stride = ((size_t)cfg->heads + 2u) * cfg->dim;
        size_t param_stride = (size_t)cfg->linear_heads * (1u + cfg->steps);
        size_t max_qkv = MAX(packed_stride, qkv_stride);
        size_t max_mixed = MAX((size_t)cfg->linear_heads * cfg->dv, (size_t)cfg->heads * cfg->dim);
        size_t max_ffn = MAX((size_t)cfg->dense_inter, (size_t)cfg->moe_inter);
        size_t slots = count * cfg->top_k;
        size_t vocab = cfg->do_greedy ? cfg->lm_head.rows : 0;
        size_t greedy_rows = cfg->do_greedy ? (cfg->greedy_last_only ? 1u : count) : 0u;
        size_t vocab_tiles = vocab ? ((vocab + 511u) / 512u) : 0u;

        // Plan staging layout (everything fits in ~19 MiB of 64 MiB staging!).
        size_t cursor = 0, limit = linear->staging.length;
        size_t off_stop, off_invalid, off_streams;
        size_t off_attn_in, off_shortcut, off_ffn_in, off_attn_out, off_routed_out, off_ffn_out;
        size_t off_qkv, off_params, off_mixed, off_dense_h;
        size_t off_moe_logits, off_moe_latent, off_moe_hidden, off_moe_mix, off_moe_sel, off_moe_wt;
        size_t off_moe_grp = 0, off_moe_gcnt = 0, off_moe_slot_out = 0;
        size_t off_all_status, off_all_ids;
        bool use_moe_grp = (count > 1u);
        size_t off_idx_qn = 0, off_idx_q = 0, off_idx_k = 0, off_idx_w = 0, off_idx_sc = 0, off_idx_ind = 0;
        size_t off_final_h = 0, off_logits = 0, off_winners = 0;
        size_t off_nax_cast0 = SIZE_MAX, off_nax_cast1 = SIZE_MAX;
        bool use_nax_batch = (count >= 5u && count <= 16u && p->nax_q8_16x64 != nil && p->cast_f32_to_f16 != nil);
        bool has_any_idx = false;
        for (size_t l = start_layer; l < layer_count; ++l) {
            if (layers[l].attn_kind == 1 && layers[l].has_indexer) { has_any_idx = true; break; }
        }
        bool need_sparse = has_any_idx && (max_end > cfg->idx_topk);
        size_t score_stride = ((max_end + 3u) / 4u) * 4u;

        bool ok = region(&cursor, 1, sizeof(uint32_t), limit, &off_stop) &&
                  region(&cursor, 1, sizeof(uint32_t), limit, &off_invalid) &&
                  region(&cursor, count * 3u * hidden, sizeof(float), limit, &off_streams) &&
                  region(&cursor, count * hidden, sizeof(float), limit, &off_attn_in) &&
                  region(&cursor, count * hidden, sizeof(float), limit, &off_shortcut) &&
                  region(&cursor, count * hidden, sizeof(float), limit, &off_ffn_in) &&
                  region(&cursor, count * hidden, sizeof(float), limit, &off_attn_out) &&
                  region(&cursor, count * hidden, sizeof(float), limit, &off_routed_out) &&
                  region(&cursor, count * hidden, sizeof(float), limit, &off_ffn_out) &&
                  region(&cursor, count * max_qkv, sizeof(float), limit, &off_qkv) &&
                  region(&cursor, count * param_stride, sizeof(float), limit, &off_params) &&
                  region(&cursor, count * max_mixed, sizeof(float), limit, &off_mixed) &&
                  region(&cursor, count * max_ffn, sizeof(float), limit, &off_dense_h) &&
                  region(&cursor, count * cfg->experts, sizeof(float), limit, &off_moe_logits) &&
                  region(&cursor, count * cfg->latent, sizeof(float), limit, &off_moe_latent) &&
                  region(&cursor, slots * cfg->moe_inter, sizeof(float), limit, &off_moe_hidden) &&
                  region(&cursor, count * cfg->latent, sizeof(float), limit, &off_moe_mix) &&
                  region(&cursor, slots, 2 * sizeof(uint64_t), limit, &off_moe_sel) &&
                  region(&cursor, slots, sizeof(float), limit, &off_moe_wt) &&
                  region(&cursor, layer_count, sizeof(uint32_t), limit, &off_all_status) &&
                  region(&cursor, layer_count * slots, sizeof(uint32_t), limit, &off_all_ids);
        if (ok && use_moe_grp) {
            ok = region(&cursor, slots, 40u, limit, &off_moe_grp) &&
                 region(&cursor, 1, sizeof(uint32_t), limit, &off_moe_gcnt) &&
                 region(&cursor, slots * cfg->latent, sizeof(float), limit, &off_moe_slot_out);
        }
        if (ok && has_any_idx) {
            ok = region(&cursor, count * cfg->idx_dim, sizeof(float), limit, &off_idx_k);
        }
        if (ok && need_sparse) {
            ok = region(&cursor, count * hidden, sizeof(float), limit, &off_idx_qn) &&
                 region(&cursor, count * cfg->idx_heads * cfg->idx_dim, sizeof(float), limit, &off_idx_q) &&
                 region(&cursor, count * cfg->idx_heads, sizeof(float), limit, &off_idx_w) &&
                 region(&cursor, count * score_stride, sizeof(float), limit, &off_idx_sc) &&
                 region(&cursor, count * cfg->idx_topk, sizeof(uint32_t), limit, &off_idx_ind);
        }
        if (ok && cfg->do_readout) {
            ok = region(&cursor, count * hidden, sizeof(float), limit, &off_final_h);
        }
        if (ok && cfg->do_greedy) {
            ok = region(&cursor, greedy_rows * vocab, sizeof(float), limit, &off_logits) &&
                 region(&cursor, greedy_rows * vocab_tiles, 2 * sizeof(uint32_t), limit, &off_winners);
        }
        if (ok && use_nax_batch) {
            size_t cast0_cols = MAX(hidden, MAX(max_mixed, max_ffn));
            size_t cast1_cols = MAX(hidden, (size_t)cfg->latent);
            ok = region(&cursor, count * cast0_cols, sizeof(uint16_t), limit, &off_nax_cast0) &&
                 region(&cursor, count * cast1_cols, sizeof(uint16_t), limit, &off_nax_cast1);
        }
        if (!ok) {
            report(error, capacity, @"Mistral 5 scratch exceeds 64 MiB staging capacity");
            return false;
        }

        uint8_t *storage = linear->staging.contents;
        *(uint32_t *)(storage + off_stop) = 0u;
        *(uint32_t *)(storage + off_invalid) = 0u;
        memcpy(storage + off_streams, streams_io, count * 3u * hidden * sizeof(float));
        memset(storage + off_all_status, 0, layer_count * sizeof(uint32_t));

        size_t gdp_floats = (size_t)cfg->linear_heads * cfg->dv * cfg->dk +
                            (size_t)cfg->channels * (cfg->kernel_size - 1u);
        size_t gdp_bytes = gdp_floats * sizeof(float);
        size_t kv_elem_bytes = cfg->kv_fp16 ? sizeof(uint16_t) : sizeof(float);

        id<MTLBuffer> memories[8][64] = {{nil}};
        id<MTLBuffer> idx_k_mems[8][64] = {{nil}};
        id<MTLBuffer> snap_mems[8][64] = {{nil}};
        int prof_mode = emlx_profile_mode();
        bool use_mtl4 = false;
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
        EmlxMtl4State *m4 = nil;
        if (@available(macOS 26.0, *)) {
            m4 = (EmlxMtl4State *)linear->mtl4;
            if (m4 && prof_mode != 1) use_mtl4 = true;
        }
#endif
        ProfCtx prof = {0};
        if (prof_mode == 1) prof_begin(&prof, linear->queue.device, slabs, slab_count);
        uint64_t t_wall0 = prof_mode ? clock_gettime_nsec_np(CLOCK_UPTIME_RAW) : 0;
        id<MTLCommandBuffer> command = use_mtl4 ? nil : sync_command_buffer(linear->queue);
        if (!use_mtl4 && !command) {
            report(error, capacity, @"Could not create Mistral 5 command buffer");
            return false;
        }
        id<MTLComputeCommandEncoder> encoder = nil;

#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
        if (use_mtl4) {
            if (@available(macOS 26.0, *)) {
                m4->u_cursor = 0;
                m4->overflow = false;
                id<MTL4ComputeCommandEncoder> enc4 = mtl4_begin_cb(m4, 0);
                if (!enc4) {
                    report(error, capacity, @"Could not create Metal 4 Mistral 5 encoder");
                    return false;
                }
                bool did_blit = false;
                for (size_t s = 0; s < seq_count; ++s) {
                    bool do_restore = (start_layer == 0 && seqs[s].restore_gdp_snap_idx != 0u);
                    size_t rst_off = do_restore ? ((size_t)(seqs[s].restore_gdp_snap_idx - 1u) * gdp_bytes) : 0u;
                    bool rec_snaps = (seqs[s].record_gdp_snaps != 0u);
                    size_t snap_need = rec_snaps ? ((size_t)seqs[s].tok_len * gdp_bytes) : 0u;
                    size_t seq_end = (size_t)seqs[s].base_pos + seqs[s].tok_len;
                    size_t mqa_need = seq_end * 2u * cfg->dim * kv_elem_bytes;
                    size_t idx_k_need = has_any_idx ? (seq_end * cfg->idx_dim * kv_elem_bytes) : 0u;
                    for (size_t l = start_layer; l < layer_count; ++l) {
                        size_t sl = s * layer_count + l;
                        id<MTLBuffer> old = (__bridge id<MTLBuffer>)seq_state_bufs[sl];
                        if (layers[l].attn_kind == 0) {
                            memories[s][l] = m5_ensure_state_mtl4(linear, m4, enc4, &did_blit, old, gdp_bytes, false);
                            if (memories[s][l] && do_restore && seq_snap_bufs) {
                                id<MTLBuffer> sn = (__bridge id<MTLBuffer>)seq_snap_bufs[sl];
                                if (!sn || rst_off + gdp_bytes > sn.length) {
                                    [m4->enc_adapter endEncoding];
                                    report(error, capacity, @"Invalid deferred Mistral 5 GDP snapshot restore bounds");
                                    return false;
                                }
                                (void)mtl4_ensure_resident(m4, sn);
                                (void)mtl4_ensure_resident(m4, memories[s][l]);
                                [enc4 copyFromBuffer:sn sourceOffset:rst_off toBuffer:memories[s][l] destinationOffset:0 size:gdp_bytes];
                                did_blit = true;
                            }
                            if (memories[s][l] && rec_snaps && seq_snap_bufs) {
                                id<MTLBuffer> old_sn = (__bridge id<MTLBuffer>)seq_snap_bufs[sl];
                                if (old_sn && old_sn.length >= snap_need) {
                                    snap_mems[s][l] = old_sn;
                                } else {
                                    snap_mems[s][l] = pool_take(linear, snap_need);
                                    if (!snap_mems[s][l]) {
                                        [m4->enc_adapter endEncoding];
                                        report(error, capacity, @"Could not allocate Mistral 5 GDP snapshot buffer");
                                        return false;
                                    }
                                    (void)mtl4_ensure_resident(m4, snap_mems[s][l]);
                                }
                            }
                        } else {
                            memories[s][l] = m5_ensure_state_mtl4(linear, m4, enc4, &did_blit, old, mqa_need, true);
                            if (memories[s][l] && layers[l].has_indexer && seq_idx_k_bufs) {
                                id<MTLBuffer> old_ik = (__bridge id<MTLBuffer>)seq_idx_k_bufs[sl];
                                idx_k_mems[s][l] = m5_ensure_state_mtl4(linear, m4, enc4, &did_blit, old_ik, idx_k_need, true);
                                if (!idx_k_mems[s][l]) {
                                    [enc4 endEncoding];
                                    report(error, capacity, @"Could not allocate Mistral 5 indexer key buffer");
                                    return false;
                                }
                            }
                        }
                        if (!memories[s][l]) {
                            [enc4 endEncoding];
                            report(error, capacity, @"Could not allocate Mistral 5 private attention state");
                            return false;
                        }
                    }
                }
                if (did_blit) {
                    [enc4 barrierAfterEncoderStages:MTLStageBlit
                                beforeEncoderStages:MTLStageDispatch
                                  visibilityOptions:MTL4VisibilityOptionDevice];
                }
                encoder = (id<MTLComputeCommandEncoder>)(id)m4->enc_adapter;
            }
        } else
#endif
        {
            id<MTLBlitCommandEncoder> blit = nil;
            for (size_t s = 0; s < seq_count; ++s) {
                bool do_restore = (start_layer == 0 && seqs[s].restore_gdp_snap_idx != 0u);
                size_t rst_off = do_restore ? ((size_t)(seqs[s].restore_gdp_snap_idx - 1u) * gdp_bytes) : 0u;
                bool rec_snaps = (seqs[s].record_gdp_snaps != 0u);
                size_t snap_need = rec_snaps ? ((size_t)seqs[s].tok_len * gdp_bytes) : 0u;
                size_t seq_end = (size_t)seqs[s].base_pos + seqs[s].tok_len;
                size_t mqa_need = seq_end * 2u * cfg->dim * kv_elem_bytes;
                size_t idx_k_need = has_any_idx ? (seq_end * cfg->idx_dim * kv_elem_bytes) : 0u;
                for (size_t l = start_layer; l < layer_count; ++l) {
                    size_t sl = s * layer_count + l;
                    id<MTLBuffer> old = (__bridge id<MTLBuffer>)seq_state_bufs[sl];
                    if (layers[l].attn_kind == 0) {
                        memories[s][l] = m5_ensure_state_mtl3(linear, command, &blit, old, gdp_bytes, false);
                        if (memories[s][l] && do_restore && seq_snap_bufs) {
                            id<MTLBuffer> sn = (__bridge id<MTLBuffer>)seq_snap_bufs[sl];
                            if (!sn || rst_off + gdp_bytes > sn.length) {
                                if (blit) [blit endEncoding];
                                report(error, capacity, @"Invalid deferred Mistral 5 GDP snapshot restore bounds");
                                return false;
                            }
                            if (!blit) {
                                blit = [command blitCommandEncoder];
                                if (!blit) {
                                    report(error, capacity, @"Could not create deferred GDP restore blit encoder");
                                    return false;
                                }
                            }
                            [blit copyFromBuffer:sn sourceOffset:rst_off toBuffer:memories[s][l] destinationOffset:0 size:gdp_bytes];
                        }
                        if (memories[s][l] && rec_snaps && seq_snap_bufs) {
                            id<MTLBuffer> old_sn = (__bridge id<MTLBuffer>)seq_snap_bufs[sl];
                            if (old_sn && old_sn.length >= snap_need) {
                                snap_mems[s][l] = old_sn;
                            } else {
                                snap_mems[s][l] = pool_take(linear, snap_need);
                                if (!snap_mems[s][l]) {
                                    if (blit) [blit endEncoding];
                                    report(error, capacity, @"Could not allocate Mistral 5 GDP snapshot buffer");
                                    return false;
                                }
                            }
                        }
                    } else {
                        memories[s][l] = m5_ensure_state_mtl3(linear, command, &blit, old, mqa_need, true);
                        if (memories[s][l] && layers[l].has_indexer && seq_idx_k_bufs) {
                            id<MTLBuffer> old_ik = (__bridge id<MTLBuffer>)seq_idx_k_bufs[sl];
                            idx_k_mems[s][l] = m5_ensure_state_mtl3(linear, command, &blit, old_ik, idx_k_need, true);
                            if (!idx_k_mems[s][l]) {
                                if (blit) [blit endEncoding];
                                report(error, capacity, @"Could not allocate Mistral 5 indexer key buffer");
                                return false;
                            }
                        }
                    }
                    if (!memories[s][l]) {
                        if (blit) [blit endEncoding];
                        report(error, capacity, @"Could not allocate Mistral 5 private attention state");
                        return false;
                    }
                }
            }
            if (blit) [blit endEncoding];
            if (!prof.detailed) {
                encoder = [command computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                if (!encoder) {
                    report(error, capacity, @"Could not create Mistral 5 compute encoder");
                    return false;
                }
            }
        }

        if (encoder && slab_count && slabs) {
            use_void_resources(encoder, slabs, slab_count);
        }

        for (size_t l = start_layer; l < layer_count; ++l) {
            const M5LayerDesc *L = &layers[l];
            id<MTLBuffer> auxBuf = (__bridge id<MTLBuffer>)L->aux_buf;
            size_t st_off = off_all_status + l * sizeof(uint32_t);
            size_t ids_off = off_all_ids + l * slots * sizeof(uint32_t);

            // Step 1: Read pre-attention streams (for attn_in, and concurrently for MoE shortcut!).
            prof_stage(&prof, command, &encoder, ProfHcNormAttn);
            {
                M5ReadNormShape rn = {(uint32_t)hidden, (uint32_t)count, L->attn_read_off, L->input_norm_off, cfg->eps};
                [encoder setComputePipelineState:p->wide_read_norm];
                [encoder setBytes:&rn length:sizeof(rn) atIndex:0];
                [encoder setBuffer:linear->staging offset:off_streams atIndex:1];
                [encoder setBuffer:auxBuf offset:0 atIndex:2];
                [encoder setBuffer:linear->staging offset:off_attn_in atIndex:3];
                [encoder setBuffer:linear->staging offset:off_invalid atIndex:4];
                [encoder setBuffer:linear->staging offset:off_stop atIndex:5];
                [encoder dispatchThreadgroups:MTLSizeMake(count, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                if (L->ffn_kind == 2) {
                    M5ReadNormShape srn = {(uint32_t)hidden, (uint32_t)count, L->shortcut_read_off, L->shortcut_norm_off, cfg->eps};
                    [encoder setBytes:&srn length:sizeof(srn) atIndex:0];
                    [encoder setBuffer:linear->staging offset:off_shortcut atIndex:3];
                    [encoder dispatchThreadgroups:MTLSizeMake(count, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                staging_barrier(linear, encoder);
            }

            // Step 2 (MoE only): Route BEFORE attention mutates private state!
            // If any selected expert misses cache, *stop = 1 here and layer L stays 100% clean.
            if (L->ffn_kind == 2) {
                prof_stage(&prof, command, &encoder, ProfRouterProj);
                if (!m5_encode_bf16(linear, p, encoder, &L->moe_gate, off_shortcut, off_moe_logits, off_stop, count) ||
                    !m5_encode_q8(linear, p, encoder, &L->moe_down, off_shortcut, off_moe_latent, off_stop, count, 0.0f)) {
                    [encoder endEncoding];
                    report(error, capacity, @"Mistral 5 MoE router/down projection must be packed");
                    return false;
                }
                staging_barrier(linear, encoder);

                prof_stage(&prof, command, &encoder, ProfMoeSelect);

                id<MTLBuffer> tblBuf = (__bridge id<MTLBuffer>)L->expert_table_buf;
                M5MoeShape ms = {cfg->experts, cfg->top_k, cfg->latent, cfg->moe_inter,
                                 (uint32_t)count, L->router_bias_off, (uint32_t)(l + 1u), 0u,
                                 cfg->routed_scale, cfg->clamp_scale};
                [encoder setComputePipelineState:p->moe_select];
                [encoder setBytes:&ms length:sizeof(ms) atIndex:0];
                [encoder setBuffer:linear->staging offset:off_moe_logits atIndex:1];
                [encoder setBuffer:auxBuf offset:0 atIndex:2];
                [encoder setBuffer:tblBuf offset:0 atIndex:3];
                [encoder setBuffer:linear->staging offset:ids_off atIndex:4];
                [encoder setBuffer:linear->staging offset:off_moe_wt atIndex:5];
                [encoder setBuffer:linear->staging offset:off_moe_sel atIndex:6];
                [encoder setBuffer:linear->staging offset:st_off atIndex:7];
                [encoder setBuffer:linear->staging offset:off_stop atIndex:8];
                [encoder dispatchThreadgroups:MTLSizeMake(count, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                staging_barrier(linear, encoder);
                if (use_moe_grp) {
                    [encoder setComputePipelineState:p->moe_group];
                    [encoder setBytes:&ms length:sizeof(ms) atIndex:0];
                    [encoder setBuffer:linear->staging offset:ids_off atIndex:1];
                    [encoder setBuffer:linear->staging offset:off_moe_sel atIndex:2];
                    [encoder setBuffer:linear->staging offset:off_moe_grp atIndex:3];
                    [encoder setBuffer:linear->staging offset:off_moe_gcnt atIndex:4];
                    [encoder setBuffer:linear->staging offset:off_stop atIndex:5];
                    [encoder dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(SimdWidth, 1, 1)];
                    staging_barrier(linear, encoder);
                }
            }

            // Step 3: Concurrently run Attention input projections AND MoE 3-bit w1+act!
            prof_stage(&prof, command, &encoder, ProfAttnInProj);
            if (!m5_encode_q8_opt_nax(linear, p, encoder, &L->attn_in_proj, off_attn_in, off_qkv, off_nax_cast0, off_stop, count, 0.0f)) {
                [encoder endEncoding];
                report(error, capacity, @"Mistral 5 attention input projection must be packed");
                return false;
            }
            if (L->attn_kind == 0) {
                if (!m5_encode_bf16(linear, p, encoder, &L->attn_beta_proj, off_attn_in, off_params, off_stop, count)) {
                    [encoder endEncoding];
                    report(error, capacity, @"Mistral 5 GDP decay/beta projection must be packed");
                    return false;
                }
            } else if (L->has_indexer) {
                if (!m5_encode_bf16(linear, p, encoder, &L->idx_wk, off_attn_in, off_idx_k, off_stop, count)) {
                    [encoder endEncoding];
                    report(error, capacity, @"Mistral 5 indexer.wk must be packed");
                    return false;
                }
                if (need_sparse) {
                    if (!m5_encode_bf16(linear, p, encoder, &L->idx_wproj, off_attn_in, off_idx_w, off_stop, count)) {
                        [encoder endEncoding];
                        report(error, capacity, @"Mistral 5 indexer.weights_proj must be packed");
                        return false;
                    }
                    M5IdxShape is_q = {
                        (uint32_t)hidden, cfg->idx_heads, cfg->idx_dim, cfg->idx_topk,
                        cfg->base_pos, (uint32_t)count, cfg->kv_fp16, (uint32_t)score_stride,
                        L->idx_qnorm_w_off, L->idx_qnorm_b_off, L->idx_knorm_w_off, L->idx_knorm_b_off,
                        cfg->idx_eps
                    };
                    [encoder setComputePipelineState:p->idx_qnorm];
                    [encoder setBytes:&is_q length:sizeof(is_q) atIndex:0];
                    [encoder setBuffer:linear->staging offset:off_attn_in atIndex:1];
                    [encoder setBuffer:auxBuf offset:0 atIndex:2];
                    [encoder setBuffer:linear->staging offset:off_idx_qn atIndex:3];
                    [encoder setBuffer:linear->staging offset:off_stop atIndex:4];
                    [encoder dispatchThreadgroups:MTLSizeMake(count, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
            }
            if (L->ffn_kind == 2) {
                prof_stage(&prof, command, &encoder, ProfMoeGateUp);
                bool moe_u2 = (cfg->expert_bits == 2u);
                M5MoeShape ms = {cfg->experts, cfg->top_k, cfg->latent, cfg->moe_inter,
                                 (uint32_t)count, L->router_bias_off, (uint32_t)(l + 1u), 0u,
                                 cfg->routed_scale, cfg->clamp_scale};
                if (use_moe_grp) {
                    id<MTLComputePipelineState> w1p = moe_u2 ? p->moe_w1_act_grp_u2 : p->moe_w1_act_grp;
                    size_t threads = w1p.maxTotalThreadsPerThreadgroup >= 128 ? 128 : SimdWidth;
                    [encoder setComputePipelineState:w1p];
                    [encoder setBytes:&ms length:sizeof(ms) atIndex:0];
                    [encoder setBuffer:linear->staging offset:off_moe_grp atIndex:1];
                    [encoder setBuffer:linear->staging offset:off_moe_gcnt atIndex:2];
                    [encoder setBuffer:linear->staging offset:off_moe_latent atIndex:3];
                    [encoder setBuffer:linear->staging offset:off_moe_hidden atIndex:4];
                    [encoder setBuffer:linear->staging offset:off_stop atIndex:5];
                    [encoder dispatchThreads:MTLSizeMake((size_t)(cfg->moe_inter / 4) * SimdWidth, slots, 1)
                       threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
                } else {
                    id<MTLComputePipelineState> w1p = moe_u2 ? p->moe_w1_act_u2 : p->moe_w1_act;
                    size_t threads = w1p.maxTotalThreadsPerThreadgroup >= 128 ? 128 : SimdWidth;
                    [encoder setComputePipelineState:w1p];
                    [encoder setBytes:&ms length:sizeof(ms) atIndex:0];
                    [encoder setBuffer:linear->staging offset:off_moe_sel atIndex:1];
                    [encoder setBuffer:linear->staging offset:off_moe_latent atIndex:2];
                    [encoder setBuffer:linear->staging offset:off_moe_hidden atIndex:3];
                    [encoder setBuffer:linear->staging offset:off_stop atIndex:4];
                    [encoder dispatchThreads:MTLSizeMake((size_t)(cfg->moe_inter / 4) * SimdWidth, slots, 1)
                       threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
                }
            }
            staging_barrier(linear, encoder);

            // Step 4: Attention core (per-sequence GDP conv -> GDP delta_gate, or MQA write_kv -> MQA flash)
            //         overlapped with MoE w2+combine across all `count` tokens!
            if (L->attn_kind == 0) {
                prof_stage(&prof, command, &encoder, ProfDeltaAttn);
                [encoder setComputePipelineState:p->gdp_conv];
                for (size_t s = 0; s < seq_count; ++s) {
                    bool rec_s = (seqs[s].record_gdp_snaps != 0u) && (snap_mems[s][l] != nil);
                    id<MTLBuffer> snBuf = rec_s ? snap_mems[s][l] : memories[s][l];
                    M5GdpShape gs = {
                        cfg->linear_heads, cfg->dk, cfg->dv, cfg->steps, cfg->kernel_size,
                        cfg->channels, (uint32_t)packed_stride, seqs[s].tok_len, seqs[s].tok_off,
                        L->conv_off, L->a_log_off, L->dt_bias_off, L->o_norm_off,
                        cfg->linear_heads * cfg->dv * cfg->dk, cfg->eps,
                        rec_s ? (uint32_t)gdp_floats : 0u
                    };
                    [encoder setBytes:&gs length:sizeof(gs) atIndex:0];
                    [encoder setBuffer:linear->staging offset:off_qkv atIndex:1];
                    [encoder setBuffer:auxBuf offset:0 atIndex:2];
                    [encoder setBuffer:memories[s][l] offset:0 atIndex:3];
                    [encoder setBuffer:linear->staging offset:off_invalid atIndex:4];
                    [encoder setBuffer:linear->staging offset:off_stop atIndex:5];
                    [encoder setBuffer:snBuf offset:0 atIndex:6];
                    [encoder dispatchThreads:MTLSizeMake(cfg->channels, 1, 1)
                       threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                if (L->ffn_kind == 2) {
                    prof_stage(&prof, command, &encoder, ProfMoeDown);
                    bool moe_u2 = (cfg->expert_bits == 2u);
                    M5MoeShape ms = {cfg->experts, cfg->top_k, cfg->latent, cfg->moe_inter,
                                     (uint32_t)count, L->router_bias_off, (uint32_t)(l + 1u), 0u,
                                     cfg->routed_scale, cfg->clamp_scale};
                    if (use_moe_grp) {
                        id<MTLComputePipelineState> w2p = moe_u2 ? p->moe_w2_grp_u2 : p->moe_w2_grp;
                        size_t threads = w2p.maxTotalThreadsPerThreadgroup >= 128 ? 128 : SimdWidth;
                        [encoder setComputePipelineState:w2p];
                        [encoder setBytes:&ms length:sizeof(ms) atIndex:0];
                        [encoder setBuffer:linear->staging offset:off_moe_grp atIndex:1];
                        [encoder setBuffer:linear->staging offset:off_moe_gcnt atIndex:2];
                        [encoder setBuffer:linear->staging offset:off_moe_hidden atIndex:3];
                        [encoder setBuffer:linear->staging offset:off_moe_slot_out atIndex:4];
                        [encoder setBuffer:linear->staging offset:off_stop atIndex:5];
                        [encoder dispatchThreads:MTLSizeMake((size_t)(cfg->latent / 4) * SimdWidth, slots, 1)
                           threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
                    } else {
                        [encoder setComputePipelineState:moe_u2 ? p->moe_w2_combine_u2 : p->moe_w2_combine];
                        [encoder setBytes:&ms length:sizeof(ms) atIndex:0];
                        [encoder setBuffer:linear->staging offset:off_moe_sel atIndex:1];
                        [encoder setBuffer:linear->staging offset:off_moe_wt atIndex:2];
                        [encoder setBuffer:linear->staging offset:off_moe_hidden atIndex:3];
                        [encoder setBuffer:linear->staging offset:off_moe_mix atIndex:4];
                        [encoder setBuffer:linear->staging offset:off_invalid atIndex:5];
                        [encoder setBuffer:linear->staging offset:off_stop atIndex:6];
                        [encoder dispatchThreadgroups:MTLSizeMake(cfg->latent, count, 1)
                                threadsPerThreadgroup:MTLSizeMake((size_t)cfg->top_k * SimdWidth, 1, 1)];
                    }
                }
                staging_barrier(linear, encoder);

                if (L->ffn_kind == 2 && use_moe_grp) {
                    M5MoeShape ms = {cfg->experts, cfg->top_k, cfg->latent, cfg->moe_inter,
                                     (uint32_t)count, L->router_bias_off, (uint32_t)(l + 1u), 0u,
                                     cfg->routed_scale, cfg->clamp_scale};
                    [encoder setComputePipelineState:p->moe_reduce];
                    [encoder setBytes:&ms length:sizeof(ms) atIndex:0];
                    [encoder setBuffer:linear->staging offset:off_moe_slot_out atIndex:1];
                    [encoder setBuffer:linear->staging offset:off_moe_wt atIndex:2];
                    [encoder setBuffer:linear->staging offset:off_moe_mix atIndex:3];
                    [encoder setBuffer:linear->staging offset:off_invalid atIndex:4];
                    [encoder setBuffer:linear->staging offset:off_stop atIndex:5];
                    [encoder dispatchThreads:MTLSizeMake(cfg->latent, count, 1)
                       threadsPerThreadgroup:MTLSizeMake(MIN((size_t)256, (size_t)cfg->latent), 1, 1)];
                    staging_barrier(linear, encoder);
                }

                prof_stage(&prof, command, &encoder, ProfDeltaAttn);
                [encoder setComputePipelineState:p->gdp_delta_gate];
                for (size_t s = 0; s < seq_count; ++s) {
                    bool rec_s = (seqs[s].record_gdp_snaps != 0u) && (snap_mems[s][l] != nil);
                    id<MTLBuffer> snBuf = rec_s ? snap_mems[s][l] : memories[s][l];
                    M5GdpShape gs = {
                        cfg->linear_heads, cfg->dk, cfg->dv, cfg->steps, cfg->kernel_size,
                        cfg->channels, (uint32_t)packed_stride, seqs[s].tok_len, seqs[s].tok_off,
                        L->conv_off, L->a_log_off, L->dt_bias_off, L->o_norm_off,
                        cfg->linear_heads * cfg->dv * cfg->dk, cfg->eps,
                        rec_s ? (uint32_t)gdp_floats : 0u
                    };
                    [encoder setBytes:&gs length:sizeof(gs) atIndex:0];
                    [encoder setBuffer:linear->staging offset:off_qkv atIndex:1];
                    [encoder setBuffer:linear->staging offset:off_params atIndex:2];
                    [encoder setBuffer:auxBuf offset:0 atIndex:3];
                    [encoder setBuffer:memories[s][l] offset:0 atIndex:4];
                    [encoder setBuffer:linear->staging offset:off_mixed atIndex:5];
                    [encoder setBuffer:linear->staging offset:off_invalid atIndex:6];
                    [encoder setBuffer:linear->staging offset:off_stop atIndex:7];
                    [encoder setBuffer:snBuf offset:0 atIndex:8];
                    [encoder dispatchThreadgroups:MTLSizeMake(cfg->linear_heads, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                if (L->ffn_kind == 2) {
                    M5RmsShape rs = {cfg->latent, (uint32_t)count, L->routed_norm_off, cfg->eps};
                    [encoder setComputePipelineState:p->rms_norm];
                    [encoder setBytes:&rs length:sizeof(rs) atIndex:0];
                    [encoder setBuffer:linear->staging offset:off_moe_mix atIndex:1];
                    [encoder setBuffer:auxBuf offset:0 atIndex:2];
                    [encoder setBuffer:linear->staging offset:off_invalid atIndex:3];
                    [encoder setBuffer:linear->staging offset:off_stop atIndex:4];
                    [encoder dispatchThreadgroups:MTLSizeMake(count, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                staging_barrier(linear, encoder);
            } else {
                prof_stage(&prof, command, &encoder, ProfGqaAttn);
                bool layer_sparse = (L->has_indexer != 0u) && need_sparse;
                [encoder setComputePipelineState:p->mqa_write_kv];
                for (size_t s = 0; s < seq_count; ++s) {
                    M5MqaShape ms_q = {
                        cfg->heads, cfg->dim, (uint32_t)qkv_stride,
                        seqs[s].base_pos, seqs[s].tok_len, seqs[s].tok_off,
                        cfg->kv_fp16, 0u, cfg->idx_topk
                    };
                    [encoder setBytes:&ms_q length:sizeof(ms_q) atIndex:0];
                    [encoder setBuffer:linear->staging offset:off_qkv atIndex:1];
                    [encoder setBuffer:memories[s][l] offset:0 atIndex:2];
                    [encoder setBuffer:linear->staging offset:off_stop atIndex:3];
                    size_t kv_n = (size_t)seqs[s].tok_len * 2u * cfg->dim;
                    [encoder dispatchThreads:MTLSizeMake(kv_n, 1, 1)
                       threadsPerThreadgroup:MTLSizeMake(MIN((size_t)256, kv_n), 1, 1)];
                }
                if (L->has_indexer) {
                    [encoder setComputePipelineState:p->idx_knorm_write];
                    for (size_t s = 0; s < seq_count; ++s) {
                        M5IdxShape is_k = {
                            (uint32_t)hidden, cfg->idx_heads, cfg->idx_dim, cfg->idx_topk,
                            seqs[s].base_pos, seqs[s].tok_len, cfg->kv_fp16, (uint32_t)score_stride,
                            L->idx_qnorm_w_off, L->idx_qnorm_b_off, L->idx_knorm_w_off, L->idx_knorm_b_off,
                            cfg->idx_eps
                        };
                        size_t seq_k_off = off_idx_k + (size_t)seqs[s].tok_off * cfg->idx_dim * sizeof(float);
                        [encoder setBytes:&is_k length:sizeof(is_k) atIndex:0];
                        [encoder setBuffer:linear->staging offset:seq_k_off atIndex:1];
                        [encoder setBuffer:auxBuf offset:0 atIndex:2];
                        [encoder setBuffer:idx_k_mems[s][l] offset:0 atIndex:3];
                        [encoder setBuffer:linear->staging offset:off_stop atIndex:4];
                        [encoder dispatchThreadgroups:MTLSizeMake(seqs[s].tok_len, 1, 1)
                                threadsPerThreadgroup:MTLSizeMake(SimdWidth, 1, 1)];
                    }
                    if (layer_sparse) {
                        if (!m5_encode_q8(linear, p, encoder, &L->idx_wq_b, off_idx_qn, off_idx_q, off_stop, count, 0.0f)) {
                            [encoder endEncoding];
                            report(error, capacity, @"Mistral 5 indexer.wq_b must be packed");
                            return false;
                        }
                    }
                }
                if (L->ffn_kind == 2) {
                    bool moe_u2 = (cfg->expert_bits == 2u);
                    M5MoeShape ms = {cfg->experts, cfg->top_k, cfg->latent, cfg->moe_inter,
                                     (uint32_t)count, L->router_bias_off, (uint32_t)(l + 1u), 0u,
                                     cfg->routed_scale, cfg->clamp_scale};
                    if (use_moe_grp) {
                        id<MTLComputePipelineState> w2p = moe_u2 ? p->moe_w2_grp_u2 : p->moe_w2_grp;
                        size_t threads = w2p.maxTotalThreadsPerThreadgroup >= 128 ? 128 : SimdWidth;
                        [encoder setComputePipelineState:w2p];
                        [encoder setBytes:&ms length:sizeof(ms) atIndex:0];
                        [encoder setBuffer:linear->staging offset:off_moe_grp atIndex:1];
                        [encoder setBuffer:linear->staging offset:off_moe_gcnt atIndex:2];
                        [encoder setBuffer:linear->staging offset:off_moe_hidden atIndex:3];
                        [encoder setBuffer:linear->staging offset:off_moe_slot_out atIndex:4];
                        [encoder setBuffer:linear->staging offset:off_stop atIndex:5];
                        [encoder dispatchThreads:MTLSizeMake((size_t)(cfg->latent / 4) * SimdWidth, slots, 1)
                           threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
                    } else {
                        [encoder setComputePipelineState:moe_u2 ? p->moe_w2_combine_u2 : p->moe_w2_combine];
                        [encoder setBytes:&ms length:sizeof(ms) atIndex:0];
                        [encoder setBuffer:linear->staging offset:off_moe_sel atIndex:1];
                        [encoder setBuffer:linear->staging offset:off_moe_wt atIndex:2];
                        [encoder setBuffer:linear->staging offset:off_moe_hidden atIndex:3];
                        [encoder setBuffer:linear->staging offset:off_moe_mix atIndex:4];
                        [encoder setBuffer:linear->staging offset:off_invalid atIndex:5];
                        [encoder setBuffer:linear->staging offset:off_stop atIndex:6];
                        [encoder dispatchThreadgroups:MTLSizeMake(cfg->latent, count, 1)
                                threadsPerThreadgroup:MTLSizeMake((size_t)cfg->top_k * SimdWidth, 1, 1)];
                    }
                }
                staging_barrier(linear, encoder);

                if (L->ffn_kind == 2 && use_moe_grp) {
                    M5MoeShape ms = {cfg->experts, cfg->top_k, cfg->latent, cfg->moe_inter,
                                     (uint32_t)count, L->router_bias_off, (uint32_t)(l + 1u), 0u,
                                     cfg->routed_scale, cfg->clamp_scale};
                    [encoder setComputePipelineState:p->moe_reduce];
                    [encoder setBytes:&ms length:sizeof(ms) atIndex:0];
                    [encoder setBuffer:linear->staging offset:off_moe_slot_out atIndex:1];
                    [encoder setBuffer:linear->staging offset:off_moe_wt atIndex:2];
                    [encoder setBuffer:linear->staging offset:off_moe_mix atIndex:3];
                    [encoder setBuffer:linear->staging offset:off_invalid atIndex:4];
                    [encoder setBuffer:linear->staging offset:off_stop atIndex:5];
                    [encoder dispatchThreads:MTLSizeMake(cfg->latent, count, 1)
                       threadsPerThreadgroup:MTLSizeMake(MIN((size_t)256, (size_t)cfg->latent), 1, 1)];
                    staging_barrier(linear, encoder);
                }

                if (layer_sparse) {
                    [encoder setComputePipelineState:p->idx_score];
                    for (size_t s = 0; s < seq_count; ++s) {
                        if ((size_t)seqs[s].base_pos + seqs[s].tok_len <= cfg->idx_topk) continue;
                        M5IdxShape is_s = {
                            (uint32_t)hidden, cfg->idx_heads, cfg->idx_dim, cfg->idx_topk,
                            seqs[s].base_pos, seqs[s].tok_len, cfg->kv_fp16, (uint32_t)score_stride,
                            L->idx_qnorm_w_off, L->idx_qnorm_b_off, L->idx_knorm_w_off, L->idx_knorm_b_off,
                            cfg->idx_eps
                        };
                        size_t q_off = off_idx_q + (size_t)seqs[s].tok_off * cfg->idx_heads * cfg->idx_dim * sizeof(float);
                        size_t w_off = off_idx_w + (size_t)seqs[s].tok_off * cfg->idx_heads * sizeof(float);
                        size_t sc_off = off_idx_sc + (size_t)seqs[s].tok_off * score_stride * sizeof(float);
                        [encoder setBytes:&is_s length:sizeof(is_s) atIndex:0];
                        [encoder setBuffer:linear->staging offset:q_off atIndex:1];
                        [encoder setBuffer:linear->staging offset:w_off atIndex:2];
                        [encoder setBuffer:idx_k_mems[s][l] offset:0 atIndex:3];
                        [encoder setBuffer:linear->staging offset:sc_off atIndex:4];
                        [encoder setBuffer:linear->staging offset:off_stop atIndex:5];
                        [encoder dispatchThreadgroups:MTLSizeMake(score_stride / 4u, seqs[s].tok_len, 1)
                                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    }
                    staging_barrier(linear, encoder);

                    [encoder setComputePipelineState:p->idx_topk];
                    for (size_t s = 0; s < seq_count; ++s) {
                        if ((size_t)seqs[s].base_pos + seqs[s].tok_len <= cfg->idx_topk) continue;
                        M5IdxShape is_s = {
                            (uint32_t)hidden, cfg->idx_heads, cfg->idx_dim, cfg->idx_topk,
                            seqs[s].base_pos, seqs[s].tok_len, cfg->kv_fp16, (uint32_t)score_stride,
                            L->idx_qnorm_w_off, L->idx_qnorm_b_off, L->idx_knorm_w_off, L->idx_knorm_b_off,
                            cfg->idx_eps
                        };
                        size_t sc_off = off_idx_sc + (size_t)seqs[s].tok_off * score_stride * sizeof(float);
                        size_t ind_off = off_idx_ind + (size_t)seqs[s].tok_off * cfg->idx_topk * sizeof(uint32_t);
                        [encoder setBytes:&is_s length:sizeof(is_s) atIndex:0];
                        [encoder setBuffer:linear->staging offset:sc_off atIndex:1];
                        [encoder setBuffer:linear->staging offset:ind_off atIndex:2];
                        [encoder setBuffer:linear->staging offset:off_stop atIndex:3];
                        [encoder dispatchThreadgroups:MTLSizeMake(seqs[s].tok_len, 1, 1)
                                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }
                    staging_barrier(linear, encoder);
                }

                [encoder setComputePipelineState:p->mqa_flash];
                for (size_t s = 0; s < seq_count; ++s) {
                    bool seq_sparse = layer_sparse && ((size_t)seqs[s].base_pos + seqs[s].tok_len > cfg->idx_topk);
                    M5MqaShape ms_q = {
                        cfg->heads, cfg->dim, (uint32_t)qkv_stride,
                        seqs[s].base_pos, seqs[s].tok_len, seqs[s].tok_off,
                        cfg->kv_fp16, seq_sparse ? 1u : 0u, cfg->idx_topk
                    };
                    size_t ind_off = seq_sparse
                        ? (off_idx_ind + (size_t)seqs[s].tok_off * cfg->idx_topk * sizeof(uint32_t))
                        : off_stop;
                    [encoder setBytes:&ms_q length:sizeof(ms_q) atIndex:0];
                    [encoder setBuffer:linear->staging offset:off_qkv atIndex:1];
                    [encoder setBuffer:memories[s][l] offset:0 atIndex:2];
                    [encoder setBuffer:linear->staging offset:off_mixed atIndex:3];
                    [encoder setBuffer:linear->staging offset:ind_off atIndex:4];
                    [encoder setBuffer:linear->staging offset:off_invalid atIndex:5];
                    [encoder setBuffer:linear->staging offset:off_stop atIndex:6];
                    [encoder dispatchThreadgroups:MTLSizeMake(cfg->heads, seqs[s].tok_len, 1)
                            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                if (L->ffn_kind == 2) {
                    M5RmsShape rs = {cfg->latent, (uint32_t)count, L->routed_norm_off, cfg->eps};
                    [encoder setComputePipelineState:p->rms_norm];
                    [encoder setBytes:&rs length:sizeof(rs) atIndex:0];
                    [encoder setBuffer:linear->staging offset:off_moe_mix atIndex:1];
                    [encoder setBuffer:auxBuf offset:0 atIndex:2];
                    [encoder setBuffer:linear->staging offset:off_invalid atIndex:3];
                    [encoder setBuffer:linear->staging offset:off_stop atIndex:4];
                    [encoder dispatchThreadgroups:MTLSizeMake(count, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                staging_barrier(linear, encoder);
            }

            // Step 5: Attention o_proj concurrently with MoE routed_expert_up_proj!
            prof_stage(&prof, command, &encoder, ProfAttnOutProj);
            {
                bool o_nax = (off_nax_cast0 != SIZE_MAX) && m5_can_use_nax_q8(p, &L->attn_o_proj, count, 0.0f);
                bool u_nax = (L->ffn_kind == 2) && (off_nax_cast1 != SIZE_MAX) && m5_can_use_nax_q8(p, &L->moe_up, count, 0.0f);
                if (o_nax || u_nax) {
                    if (o_nax) {
                        m5_encode_cast_f16(linear, p, encoder, off_mixed, off_nax_cast0, count * (size_t)L->attn_o_proj.layout.cols);
                    }
                    if (u_nax) {
                        m5_encode_cast_f16(linear, p, encoder, off_moe_mix, off_nax_cast1, count * (size_t)L->moe_up.layout.cols);
                    }
                    staging_barrier(linear, encoder);
                }
                bool o_ok = o_nax
                    ? m5_encode_q8_nax_ready(linear, p, encoder, &L->attn_o_proj, off_nax_cast0, off_attn_out, count)
                    : m5_encode_q8(linear, p, encoder, &L->attn_o_proj, off_mixed, off_attn_out, off_stop, count, 0.0f);
                if (!o_ok) {
                    [encoder endEncoding];
                    report(error, capacity, @"Mistral 5 attention o_proj must be packed");
                    return false;
                }
                if (L->ffn_kind == 2) {
                    bool u_ok = u_nax
                        ? m5_encode_q8_nax_ready(linear, p, encoder, &L->moe_up, off_nax_cast1, off_routed_out, count)
                        : m5_encode_q8(linear, p, encoder, &L->moe_up, off_moe_mix, off_routed_out, off_stop, count, 0.0f);
                    if (!u_ok) {
                        [encoder endEncoding];
                        report(error, capacity, @"Mistral 5 routed_expert_up_proj must be packed");
                        return false;
                    }
                }
            }
            staging_barrier(linear, encoder);

            // Step 6 + 7a: If FFN present, fuse attention wide_write + FFN wide_read_norm into 1 dispatch!
            prof_stage(&prof, command, &encoder, ProfHcNormMlp);
            if (L->ffn_kind == 0) {
                M5WriteShape ws = {(uint32_t)hidden, (uint32_t)count, L->attn_write_off, L->attn_ret_off, 0u, cfg->max_forget};
                [encoder setComputePipelineState:p->wide_write];
                [encoder setBytes:&ws length:sizeof(ws) atIndex:0];
                [encoder setBuffer:linear->staging offset:off_streams atIndex:1];
                [encoder setBuffer:auxBuf offset:0 atIndex:2];
                [encoder setBuffer:linear->staging offset:off_attn_out atIndex:3];
                [encoder setBuffer:linear->staging offset:off_routed_out atIndex:4];
                [encoder setBuffer:linear->staging offset:off_invalid atIndex:5];
                [encoder setBuffer:linear->staging offset:off_stop atIndex:6];
                size_t total4 = count * (hidden / 4u);
                [encoder dispatchThreads:MTLSizeMake(total4, 1, 1)
                   threadsPerThreadgroup:MTLSizeMake(MIN((size_t)256, total4), 1, 1)];
                staging_barrier(linear, encoder);
                continue;
            }
            {
                M5WriteReadShape wr = {(uint32_t)hidden, (uint32_t)count,
                                       L->attn_write_off, L->attn_ret_off,
                                       L->ffn_read_off, L->post_norm_off,
                                       cfg->max_forget, cfg->eps};
                [encoder setComputePipelineState:p->wide_write_read_norm];
                [encoder setBytes:&wr length:sizeof(wr) atIndex:0];
                [encoder setBuffer:linear->staging offset:off_streams atIndex:1];
                [encoder setBuffer:auxBuf offset:0 atIndex:2];
                [encoder setBuffer:linear->staging offset:off_attn_out atIndex:3];
                [encoder setBuffer:linear->staging offset:off_ffn_in atIndex:4];
                [encoder setBuffer:linear->staging offset:off_invalid atIndex:5];
                [encoder setBuffer:linear->staging offset:off_stop atIndex:6];
                [encoder dispatchThreadgroups:MTLSizeMake(count, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                staging_barrier(linear, encoder);
            }
            prof_stage(&prof, command, &encoder, ProfHcDownMlp);
            bool w1_nax = (off_nax_cast0 != SIZE_MAX) && m5_can_use_nax_q8(p, &L->ffn_w1, count, cfg->clamp_scale);
            bool w2_nax = (off_nax_cast0 != SIZE_MAX) && m5_can_use_nax_q8(p, &L->ffn_w2, count, 0.0f);
            if (w1_nax && w2_nax && cfg->clamp_scale > 0.0f && p->m5_clamp_f32_to_f16 != nil) {
                // Fused NAX FFN: cast ffn_in->f16 -> w1 NAX -> clamp_f32_to_f16 -> w2 NAX (1 weight read each!)
                m5_encode_cast_f16(linear, p, encoder, off_ffn_in, off_nax_cast0, count * (size_t)L->ffn_w1.layout.cols);
                staging_barrier(linear, encoder);
                if (!m5_encode_q8_nax_ready(linear, p, encoder, &L->ffn_w1, off_nax_cast0, off_dense_h, count)) {
                    [encoder endEncoding];
                    report(error, capacity, @"Mistral 5 FFN w1 must be packed");
                    return false;
                }
                staging_barrier(linear, encoder);
                size_t total = count * L->ffn_w1.rows;
                uint64_t stop_addr = linear->staging.gpuAddress + (uint64_t)off_stop;
                QuantActPostParams ap = {(uint32_t)total, cfg->clamp_scale, stop_addr};
                [encoder setComputePipelineState:p->m5_clamp_f32_to_f16];
                [encoder setBuffer:linear->staging offset:off_dense_h atIndex:0];
                [encoder setBuffer:linear->staging offset:off_nax_cast0 atIndex:1];
                [encoder setBytes:&ap length:sizeof(ap) atIndex:2];
                [encoder dispatchThreads:MTLSizeMake(total, 1, 1)
                   threadsPerThreadgroup:MTLSizeMake(MIN((size_t)256, total), 1, 1)];
                staging_barrier(linear, encoder);
                prof_stage(&prof, command, &encoder, ProfHcUpMlp);
                if (!m5_encode_q8_nax_ready(linear, p, encoder, &L->ffn_w2, off_nax_cast0, off_ffn_out, count)) {
                    [encoder endEncoding];
                    report(error, capacity, @"Mistral 5 FFN w2 must be packed");
                    return false;
                }
            } else {
                if (!m5_encode_q8_opt_nax(linear, p, encoder, &L->ffn_w1, off_ffn_in, off_dense_h, off_nax_cast0, off_stop, count, cfg->clamp_scale)) {
                    [encoder endEncoding];
                    report(error, capacity, @"Mistral 5 FFN w1 must be packed");
                    return false;
                }
                staging_barrier(linear, encoder);
                prof_stage(&prof, command, &encoder, ProfHcUpMlp);
                if (!m5_encode_q8_opt_nax(linear, p, encoder, &L->ffn_w2, off_dense_h, off_ffn_out, off_nax_cast0, off_stop, count, 0.0f)) {
                    [encoder endEncoding];
                    report(error, capacity, @"Mistral 5 FFN w2 must be packed");
                    return false;
                }
            }
            staging_barrier(linear, encoder);
            {
                M5WriteShape ws = {(uint32_t)hidden, (uint32_t)count, L->ffn_write_off, L->ffn_ret_off,
                                   L->ffn_kind == 2 ? 1u : 0u, cfg->max_forget};
                [encoder setComputePipelineState:p->wide_write];
                [encoder setBytes:&ws length:sizeof(ws) atIndex:0];
                [encoder setBuffer:linear->staging offset:off_streams atIndex:1];
                [encoder setBuffer:auxBuf offset:0 atIndex:2];
                [encoder setBuffer:linear->staging offset:off_ffn_out atIndex:3];
                [encoder setBuffer:linear->staging offset:off_routed_out atIndex:4];
                [encoder setBuffer:linear->staging offset:off_invalid atIndex:5];
                [encoder setBuffer:linear->staging offset:off_stop atIndex:6];
                size_t total4 = count * (hidden / 4u);
                [encoder dispatchThreads:MTLSizeMake(total4, 1, 1)
                   threadsPerThreadgroup:MTLSizeMake(MIN((size_t)256, total4), 1, 1)];
                staging_barrier(linear, encoder);
            }
        }

        // Optional Final Readout + GPU Greedy lm_head in the SAME command buffer!
        if (cfg->do_readout) {
            prof_stage(&prof, command, &encoder, ProfFinalMixer);
            id<MTLBuffer> roAux = (__bridge id<MTLBuffer>)cfg->readout_aux_buf;
            M5ReadNormShape rn = {(uint32_t)hidden, (uint32_t)count,
                                  cfg->readout_logit_off, cfg->readout_norm_off, cfg->eps};
            [encoder setComputePipelineState:p->wide_read_norm];
            [encoder setBytes:&rn length:sizeof(rn) atIndex:0];
            [encoder setBuffer:linear->staging offset:off_streams atIndex:1];
            [encoder setBuffer:roAux offset:0 atIndex:2];
            [encoder setBuffer:linear->staging offset:off_final_h atIndex:3];
            [encoder setBuffer:linear->staging offset:off_invalid atIndex:4];
            [encoder setBuffer:linear->staging offset:off_stop atIndex:5];
            [encoder dispatchThreadgroups:MTLSizeMake(count, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            if (cfg->do_greedy) {
                staging_barrier(linear, encoder);
                prof_stage(&prof, command, &encoder, ProfLmHead);
                size_t head_in_off = cfg->greedy_last_only
                    ? (off_final_h + (count - 1u) * hidden * sizeof(float))
                    : off_final_h;
                if (!m5_encode_q8_opt_nax(linear, p, encoder, &cfg->lm_head, head_in_off, off_logits, off_nax_cast0, off_stop, greedy_rows, 0.0f)) {
                    [encoder endEncoding];
                    report(error, capacity, @"Mistral 5 lm_head must be packed");
                    return false;
                }
                staging_barrier(linear, encoder);
                prof_stage(&prof, command, &encoder, ProfGreedy);
                uint32_t vocab_u32 = (uint32_t)vocab;
                [encoder setComputePipelineState:p->greedy_tiles];
                [encoder setBuffer:linear->staging offset:off_logits atIndex:0];
                [encoder setBuffer:linear->staging offset:off_winners atIndex:1];
                [encoder setBytes:&vocab_u32 length:sizeof(vocab_u32) atIndex:2];
                [encoder setBuffer:linear->staging offset:off_stop atIndex:3];
                [encoder dispatchThreadgroups:MTLSizeMake(vocab_tiles, greedy_rows, 1)
                        threadsPerThreadgroup:MTLSizeMake(SimdWidth, 1, 1)];
            }
        }

        [encoder endEncoding];
        uint64_t t_enc1 = prof_mode ? clock_gettime_nsec_np(CLOCK_UPTIME_RAW) : 0;
        bool wait_ok = false;
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
        if (use_mtl4) {
            if (@available(macOS 26.0, *)) {
                if (m4->overflow) {
                    report(error, capacity, @"Metal 4 uniform buffer overflow in Mistral 5");
                    return false;
                }
                mtl4_commit_cb(m4, 0, nil);
                wait_ok = mtl4_signal_and_wait(m4, &linear->waits, error, capacity);
            }
        } else
#endif
        {
            wait_ok = complete(linear, command, error, capacity);
        }
        if (!wait_ok) return false;
        if (prof_mode && start_layer == 0 && *(const uint32_t *)(storage + off_stop) == 0u) {
            uint64_t t_wall1 = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
            double wall_ms = (double)(t_wall1 - t_wall0) * 1e-6;
            double enc_ms = (double)(t_enc1 - t_wall0) * 1e-6;
            double gpu_ms = command ? (command.GPUEndTime - command.GPUStartTime) * 1000.0 : wall_ms;
            if (prof.detailed) {
                prof_record_detailed(&prof, count, wall_ms, enc_ms, gpu_ms);
            } else {
                prof_record_mode2(count, wall_ms, enc_ms, gpu_ms);
            }
        }

        // Publish any newly allocated/grown private state buffers back to Rust.
        for (size_t s = 0; s < seq_count; ++s) {
            bool rec_s = (seqs[s].record_gdp_snaps != 0u);
            for (size_t l = start_layer; l < layer_count; ++l) {
                size_t sl = s * layer_count + l;
                id<MTLBuffer> old = (__bridge id<MTLBuffer>)seq_state_bufs[sl];
                if (memories[s][l] != old) {
                    if (old) {
                        mtl4_untrack_buffer(old);
                        CFRelease(seq_state_bufs[sl]);
                    }
                    seq_state_bufs[sl] = (__bridge_retained void *)memories[s][l];
                }
                if (layers[l].has_indexer && seq_idx_k_bufs && idx_k_mems[s][l]) {
                    id<MTLBuffer> old_ik = (__bridge id<MTLBuffer>)seq_idx_k_bufs[sl];
                    if (idx_k_mems[s][l] != old_ik) {
                        if (old_ik) {
                            mtl4_untrack_buffer(old_ik);
                            CFRelease(seq_idx_k_bufs[sl]);
                        }
                        seq_idx_k_bufs[sl] = (__bridge_retained void *)idx_k_mems[s][l];
                    }
                }
                if (rec_s && layers[l].attn_kind == 0 && seq_snap_bufs && snap_mems[s][l]) {
                    id<MTLBuffer> old_sn = (__bridge id<MTLBuffer>)seq_snap_bufs[sl];
                    if (snap_mems[s][l] != old_sn) {
                        if (old_sn) {
                            mtl4_untrack_buffer(old_sn);
                            CFRelease(seq_snap_bufs[sl]);
                        }
                        seq_snap_bufs[sl] = (__bridge_retained void *)snap_mems[s][l];
                    }
                }
            }
        }

        uint32_t stopped = *(const uint32_t *)(storage + off_stop);
        uint32_t inv_bits = *(const uint32_t *)(storage + off_invalid);
        memcpy(layer_status_out, storage + off_all_status, layer_count * sizeof(uint32_t));
        memcpy(layer_ids_out, storage + off_all_ids, layer_count * slots * sizeof(uint32_t));
        memcpy(streams_io, storage + off_streams, count * 3u * hidden * sizeof(float));

        if (!stopped && inv_bits != 0u) {
            report(error, capacity, @"non-finite value in Mistral 5 GPU pass");
            return false;
        }
        if (!stopped && cfg->do_readout) {
            if (final_hidden_out) {
                memcpy(final_hidden_out, storage + off_final_h, count * hidden * sizeof(float));
            }
            if (cfg->do_greedy && greedy_tokens_out) {
                typedef struct { uint32_t score, id; } Winner;
                const Winner *winners = (const Winner *)(storage + off_winners);
                for (size_t i = 0; i < greedy_rows; ++i) {
                    Winner best = {0u, (uint32_t)vocab};
                    for (size_t j = 0; j < vocab_tiles; ++j) {
                        Winner w = winners[i * vocab_tiles + j];
                        if (w.score > best.score) best = w;
                    }
                    if (best.score == UINT32_MAX || best.id >= vocab) {
                        report(error, capacity, @"non-finite Mistral 5 lm_head logit");
                        return false;
                    }
                    greedy_tokens_out[i] = best.id;
                }
            }
        }
        return true;
    }
}

bool emlx_mistral5_forward(void *handle,
                           const M5RunConfig *cfg,
                           const M5LayerDesc *layers,
                           size_t start_layer,
                           size_t layer_count,
                           float *streams_io,
                           size_t count,
                           void *const *slabs,
                           size_t slab_count,
                           uint32_t *layer_status_out,
                           uint32_t *layer_ids_out,
                           float *final_hidden_out,
                           uint32_t *greedy_tokens_out,
                           char *error,
                           size_t capacity) {
    if (layer_count > 64) {
        report(error, capacity, @"Invalid Mistral 5 layer count");
        return false;
    }
    void *state_bufs[64] = {NULL};
    void *idx_k_bufs[64] = {NULL};
    void *snap_bufs[64] = {NULL};
    for (size_t l = 0; l < layer_count; ++l) {
        state_bufs[l] = layers[l].state_buf ? *layers[l].state_buf : NULL;
        idx_k_bufs[l] = layers[l].idx_k_buf ? *layers[l].idx_k_buf : NULL;
        snap_bufs[l]  = layers[l].snap_buf  ? *layers[l].snap_buf  : NULL;
    }
    M5SeqSpan span = {
        0u, (uint32_t)count, cfg->base_pos, cfg->record_gdp_snaps, cfg->restore_gdp_snap_idx, 0u
    };
    bool ok = emlx_mistral5_forward_batch(
        handle, cfg, layers, start_layer, layer_count,
        &span, 1u, state_bufs, idx_k_bufs, snap_bufs,
        streams_io, count, slabs, slab_count,
        layer_status_out, layer_ids_out, final_hidden_out, greedy_tokens_out,
        error, capacity);
    for (size_t l = 0; l < layer_count; ++l) {
        if (layers[l].state_buf) *layers[l].state_buf = state_bufs[l];
        if (layers[l].idx_k_buf) *layers[l].idx_k_buf = idx_k_bufs[l];
        if (layers[l].snap_buf)  *layers[l].snap_buf  = snap_bufs[l];
    }
    return ok;
}

// Lazily build a shared 2-bit affine g64 private GPU shadow of lm_head (~240 MiB,
// quantized once on GPU in ~3 ms) for 3x faster MTP draft selection with exact rescore
// (supports both native packed 8-bit g64 and any QuantFormat lm_head!).
static id<MTLBuffer> m5_ensure_q2_head(EmlxLinear *linear, EmlxM5State *m5,
                                       const Projection *lm_head,
                                       char *error, size_t capacity) {
    uint32_t rows = (uint32_t)lm_head->rows;
    uint32_t cols = lm_head->layout.cols;
    uint32_t qfmt_tag = lm_head->layout.quant_fmt;
    if (!lm_head->packed || rows == 0 || (rows % 128u) != 0u || (cols % 1024u) != 0u) {
        return nil;
    }
    if (m5->q2_head_buf && m5->q2_src_packed == lm_head->packed &&
        m5->q2_src_offset == lm_head->packed_offset &&
        m5->q2_rows == rows && m5->q2_cols == cols && m5->q2_fmt == qfmt_tag) {
        return m5->q2_head_buf;
    }
    id<MTLBuffer> wb = nil;
    size_t w_off = 0, s_off = 0, b_off = 0;
    if (qfmt_tag != 0u) {
        size_t sc_rel = 0, bi_rel = 0;
        if (!quant_layout_offsets(qfmt_tag - 1u, rows, cols, &sc_rel, &bi_rel, NULL)) return nil;
        wb = (__bridge id<MTLBuffer>)lm_head->packed;
        w_off = lm_head->packed_offset;
        s_off = w_off + sc_rel;
        b_off = w_off + bi_rel;
    } else {
        if (!m5_bind_proj_direct(lm_head, &wb, &w_off, &s_off, &b_off)) return nil;
    }

    size_t w2_bytes = (size_t)rows * (cols >> 4) * sizeof(uint32_t);
    size_t p2_bytes = (size_t)rows * (cols >> 6) * sizeof(uint16_t);
    size_t total = w2_bytes + 2u * p2_bytes;
    id<MTLBuffer> buf = [linear->queue.device newBufferWithLength:total
                                                          options:MTLResourceStorageModePrivate];
    if (!buf) return nil;

    id<MTLCommandBuffer> cmd = sync_command_buffer(linear->queue);
    if (!cmd) return nil;
    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
    if (!enc) return nil;
    if (qfmt_tag != 0u) {
        M5Q2QuantShape qqs = {rows, cols, rows / 128u, qfmt_tag - 1u, lm_head->layout.tensor_scale, 0u, 0u, 0u};
        [enc setComputePipelineState:m5->p.quantize_quant_to_q2];
        [enc setBytes:&qqs length:sizeof(qqs) atIndex:0];
    } else {
        M5Q2Shape qs = {rows, cols, rows / 128u, 0u};
        [enc setComputePipelineState:m5->p.quantize_q8_to_q2];
        [enc setBytes:&qs length:sizeof(qs) atIndex:0];
    }
    [enc setBuffer:wb offset:w_off atIndex:1];
    [enc setBuffer:wb offset:s_off atIndex:2];
    [enc setBuffer:wb offset:b_off atIndex:3];
    [enc setBuffer:buf offset:0 atIndex:4];
    [enc setBuffer:buf offset:w2_bytes atIndex:5];
    [enc setBuffer:buf offset:w2_bytes + p2_bytes atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(SimdWidth, 1, 1)];
    [enc endEncoding];
    if (!complete(linear, cmd, error, capacity)) return nil;

    if (m5->q2_head_buf) mtl4_untrack_buffer(m5->q2_head_buf);
    m5->q2_head_buf = buf;
    m5->q2_src_packed = lm_head->packed;
    m5->q2_src_offset = lm_head->packed_offset;
    m5->q2_rows = rows;
    m5->q2_cols = cols;
    m5->q2_fmt = qfmt_tag;
    return buf;
}

static bool m5_bind_head_rescore(const Projection *lm_head, id<MTLBuffer> __autoreleasing *buf,
                                 size_t *w_off, size_t *s_off, size_t *b_off) {
    if (!lm_head->packed) return false;
    if (lm_head->layout.quant_fmt != 0u) {
        size_t sc_rel = 0, bi_rel = 0;
        if (!quant_layout_offsets(lm_head->layout.quant_fmt - 1u,
                                  (uint32_t)lm_head->rows, lm_head->layout.cols,
                                  &sc_rel, &bi_rel, NULL)) {
            return false;
        }
        *buf = (__bridge id<MTLBuffer>)lm_head->packed;
        *w_off = lm_head->packed_offset;
        *s_off = *w_off + sc_rel;
        *b_off = *w_off + bi_rel;
        return true;
    }
    return m5_bind_proj_direct(lm_head, buf, w_off, s_off, b_off);
}

typedef struct {
    uint32_t hidden, heads, dim;
    uint32_t idx_heads, idx_dim, idx_topk, has_indexer;
    float eps, idx_eps, clamp_scale, routed_scale;
    uint32_t experts, top_k, latent, moe_inter;
    uint32_t base_pos, kv_fp16, do_greedy;
    void *aux_buf;
    void **kv_buf;
    void **idx_k_buf;
    // Float offsets into aux_buf:
    uint32_t norm_e_off, norm_h_off, input_norm_off, shortcut_norm_off;
    uint32_t post_norm_off, routed_norm_off, out_norm_off, router_bias_off;
    uint32_t idx_qnorm_w_off, idx_qnorm_b_off, idx_knorm_w_off, idx_knorm_b_off;
    // Packed projections:
    Projection eagle_linear;
    Projection qkv_proj;
    Projection o_proj;
    Projection idx_wq_b;
    Projection idx_wk;
    Projection idx_wproj;
    Projection moe_gate;
    Projection moe_down;
    Projection moe_up;
    Projection shared_w1;
    Projection shared_w2;
    Projection lm_head;
    void *expert_table_buf; // 512 x [w1_addr, w2_addr] MXFP4 slab addresses
    // Optional zero-copy mmap 8-bit g64 embed_tokens buffers for fused multi-step MTP chain:
    void *embed_w_buf;
    size_t embed_w_off;
    void *embed_s_buf;
    size_t embed_s_off;
    void *embed_b_buf;
    size_t embed_b_off;
    uint32_t embed_vocab;
    uint32_t embed_pad;
} M5MtpDesc;

// Execute 1 batched Mistral 5 built-in MTP pass (count = 1..16) in ONE single Metal 4 CB & wait.
// Preserves lazy MXFP4 expert loading: on cold miss, *status_out & 1 != 0, ids_out holds exact
// selected expert IDs, and KV/indexer buffers are completely untouched so caller can load & retry.
bool emlx_mistral5_mtp_step(void *handle,
                            const M5MtpDesc *m,
                            const float *emb_in,
                            const float *h_in,
                            size_t count,
                            void *const *slabs,
                            size_t slab_count,
                            uint32_t *status_out,
                            uint32_t *ids_out,
                            float *h_last_out,
                            uint32_t *greedy_token_out,
                            char *error,
                            size_t capacity) {
    @autoreleasepool {
        EmlxLinear *linear = (__bridge EmlxLinear *)handle;
        if (!ensure_staging(linear, error, capacity)) return false;
        EmlxM5State *m5 = m5_ensure_pipelines(linear, error, capacity);
        if (!m5) return false;
        if (!count || count > 16) {
            report(error, capacity, @"Invalid Mistral 5 MTP batch size");
            return false;
        }
        const M5Pipelines *p = &m5->p;
        size_t hidden = m->hidden;
        size_t qkv_stride = ((size_t)m->heads + 2u) * m->dim;
        size_t mixed_stride = (size_t)m->heads * m->dim;
        size_t slots = count * m->top_k;
        size_t vocab = m->do_greedy ? m->lm_head.rows : 0u;
        id<MTLBuffer> q2_head = m->do_greedy ? m5_ensure_q2_head(linear, m5, &m->lm_head, error, capacity) : nil;
        size_t cand_count = q2_head ? (vocab / 128u) : 0u;
        size_t vocab_tiles = q2_head ? ((cand_count + 7u) / 8u) : (vocab ? ((vocab + 511u) / 512u) : 0u);
        bool has_idx = (m->has_indexer != 0u);
        bool need_sparse = has_idx && (m->base_pos + count > m->idx_topk);
        size_t score_stride = ((m->base_pos + count + 3u) / 4u) * 4u;

        size_t cursor = 0, limit = linear->staging.length;
        size_t off_stop, off_invalid, off_status, off_ids;
        size_t off_emb, off_hin, off_cat, off_x, off_attn_in, off_shortcut, off_ffn_in;
        size_t off_qkv, off_mixed, off_attn_out, off_routed_out, off_ffn_out, off_dense_h, off_hout;
        size_t off_moe_logits, off_moe_latent, off_moe_hidden, off_moe_mix, off_moe_sel, off_moe_wt;
        size_t off_idx_qn = 0, off_idx_q = 0, off_idx_k = 0, off_idx_w = 0, off_idx_sc = 0, off_idx_ind = 0;
        size_t off_cands = 0, off_logits = 0, off_winners = 0;

        bool ok = region(&cursor, 1, sizeof(uint32_t), limit, &off_stop) &&
                  region(&cursor, 1, sizeof(uint32_t), limit, &off_invalid) &&
                  region(&cursor, 1, sizeof(uint32_t), limit, &off_status) &&
                  region(&cursor, slots, sizeof(uint32_t), limit, &off_ids) &&
                  region(&cursor, count * hidden, sizeof(float), limit, &off_emb) &&
                  region(&cursor, count * hidden, sizeof(float), limit, &off_hin) &&
                  region(&cursor, count * 2u * hidden, sizeof(float), limit, &off_cat) &&
                  region(&cursor, count * hidden, sizeof(float), limit, &off_x) &&
                  region(&cursor, count * hidden, sizeof(float), limit, &off_attn_in) &&
                  region(&cursor, count * hidden, sizeof(float), limit, &off_shortcut) &&
                  region(&cursor, count * hidden, sizeof(float), limit, &off_ffn_in) &&
                  region(&cursor, count * qkv_stride, sizeof(float), limit, &off_qkv) &&
                  region(&cursor, count * mixed_stride, sizeof(float), limit, &off_mixed) &&
                  region(&cursor, count * hidden, sizeof(float), limit, &off_attn_out) &&
                  region(&cursor, count * hidden, sizeof(float), limit, &off_routed_out) &&
                  region(&cursor, count * hidden, sizeof(float), limit, &off_ffn_out) &&
                  region(&cursor, count * m->moe_inter, sizeof(float), limit, &off_dense_h) &&
                  region(&cursor, count * hidden, sizeof(float), limit, &off_hout) &&
                  region(&cursor, count * m->experts, sizeof(float), limit, &off_moe_logits) &&
                  region(&cursor, count * m->latent, sizeof(float), limit, &off_moe_latent) &&
                  region(&cursor, slots * m->moe_inter, sizeof(float), limit, &off_moe_hidden) &&
                  region(&cursor, count * m->latent, sizeof(float), limit, &off_moe_mix) &&
                  region(&cursor, slots, 2 * sizeof(uint64_t), limit, &off_moe_sel) &&
                  region(&cursor, slots, sizeof(float), limit, &off_moe_wt);
        if (ok && has_idx) {
            ok = region(&cursor, count * m->idx_dim, sizeof(float), limit, &off_idx_k);
        }
        if (ok && need_sparse) {
            ok = region(&cursor, count * hidden, sizeof(float), limit, &off_idx_qn) &&
                 region(&cursor, count * m->idx_heads * m->idx_dim, sizeof(float), limit, &off_idx_q) &&
                 region(&cursor, count * m->idx_heads, sizeof(float), limit, &off_idx_w) &&
                 region(&cursor, count * score_stride, sizeof(float), limit, &off_idx_sc) &&
                 region(&cursor, count * m->idx_topk, sizeof(uint32_t), limit, &off_idx_ind);
        }
        if (ok && m->do_greedy) {
            if (q2_head) {
                ok = region(&cursor, cand_count, sizeof(uint32_t), limit, &off_cands) &&
                     region(&cursor, vocab_tiles, 2 * sizeof(uint32_t), limit, &off_winners);
            } else {
                ok = region(&cursor, vocab, sizeof(float), limit, &off_logits) &&
                     region(&cursor, vocab_tiles, 2 * sizeof(uint32_t), limit, &off_winners);
            }
        }
        if (!ok) {
            report(error, capacity, @"Mistral 5 MTP scratch exceeds staging capacity");
            return false;
        }

        uint8_t *storage = linear->staging.contents;
        *(uint32_t *)(storage + off_stop) = 0u;
        *(uint32_t *)(storage + off_invalid) = 0u;
        *(uint32_t *)(storage + off_status) = 0u;
        memcpy(storage + off_emb, emb_in, count * hidden * sizeof(float));
        memcpy(storage + off_hin, h_in, count * hidden * sizeof(float));

        size_t mqa_need = (size_t)(m->base_pos + count) * 2u * m->dim *
                          (m->kv_fp16 ? sizeof(uint16_t) : sizeof(float));
        size_t idx_k_need = has_idx ? ((size_t)(m->base_pos + count) * m->idx_dim *
                          (m->kv_fp16 ? sizeof(uint16_t) : sizeof(float))) : 0u;

        id<MTLBuffer> kv_mem = nil;
        id<MTLBuffer> idx_k_mem = nil;
        bool use_mtl4 = false;
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
        EmlxMtl4State *m4 = nil;
        if (@available(macOS 26.0, *)) {
            m4 = (EmlxMtl4State *)linear->mtl4;
            if (m4) use_mtl4 = true;
        }
#endif
        id<MTLCommandBuffer> command = use_mtl4 ? nil : sync_command_buffer(linear->queue);
        if (!use_mtl4 && !command) {
            report(error, capacity, @"Could not create Mistral 5 MTP command buffer");
            return false;
        }
        id<MTLComputeCommandEncoder> encoder = nil;

#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
        if (use_mtl4) {
            if (@available(macOS 26.0, *)) {
                m4->u_cursor = 0;
                m4->overflow = false;
                id<MTL4ComputeCommandEncoder> enc4 = mtl4_begin_cb(m4, 0);
                if (!enc4) {
                    report(error, capacity, @"Could not create Metal 4 MTP encoder");
                    return false;
                }
                bool did_blit = false;
                id<MTLBuffer> old_kv = (__bridge id<MTLBuffer>)*m->kv_buf;
                kv_mem = m5_ensure_state_mtl4(linear, m4, enc4, &did_blit, old_kv, mqa_need, true);
                if (!kv_mem) {
                    [enc4 endEncoding];
                    report(error, capacity, @"Could not allocate Mistral 5 MTP KV buffer");
                    return false;
                }
                if (has_idx && m->idx_k_buf) {
                    id<MTLBuffer> old_ik = (__bridge id<MTLBuffer>)*m->idx_k_buf;
                    idx_k_mem = m5_ensure_state_mtl4(linear, m4, enc4, &did_blit, old_ik, idx_k_need, true);
                    if (!idx_k_mem) {
                        [enc4 endEncoding];
                        report(error, capacity, @"Could not allocate Mistral 5 MTP indexer buffer");
                        return false;
                    }
                }
                if (did_blit) {
                    [enc4 barrierAfterEncoderStages:MTLStageBlit
                                beforeEncoderStages:MTLStageDispatch
                                  visibilityOptions:MTL4VisibilityOptionDevice];
                }
                encoder = (id<MTLComputeCommandEncoder>)(id)m4->enc_adapter;
            }
        } else
#endif
        {
            id<MTLBlitCommandEncoder> blit = nil;
            id<MTLBuffer> old_kv = (__bridge id<MTLBuffer>)*m->kv_buf;
            kv_mem = m5_ensure_state_mtl3(linear, command, &blit, old_kv, mqa_need, true);
            if (!kv_mem) {
                if (blit) [blit endEncoding];
                report(error, capacity, @"Could not allocate Mistral 5 MTP KV buffer");
                return false;
            }
            if (has_idx && m->idx_k_buf) {
                id<MTLBuffer> old_ik = (__bridge id<MTLBuffer>)*m->idx_k_buf;
                idx_k_mem = m5_ensure_state_mtl3(linear, command, &blit, old_ik, idx_k_need, true);
                if (!idx_k_mem) {
                    if (blit) [blit endEncoding];
                    report(error, capacity, @"Could not allocate Mistral 5 MTP indexer buffer");
                    return false;
                }
            }
            if (blit) [blit endEncoding];
            encoder = [command computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            if (!encoder) {
                report(error, capacity, @"Could not create Mistral 5 MTP compute encoder");
                return false;
            }
        }

        if (slab_count && slabs) {
            use_void_resources(encoder, slabs, slab_count);
        }
        id<MTLBuffer> auxBuf = (__bridge id<MTLBuffer>)m->aux_buf;
        id<MTLBuffer> tblBuf = (__bridge id<MTLBuffer>)m->expert_table_buf;

        // 1. Fuse concat([rms_norm(emb, norm_e), rms_norm(h_in, norm_h)]) -> cat [count, 2*H]
        {
            M5MtpFuseShape fs = {(uint32_t)hidden, (uint32_t)count, m->norm_e_off, m->norm_h_off, m->eps};
            [encoder setComputePipelineState:p->mtp_fuse_cat];
            [encoder setBytes:&fs length:sizeof(fs) atIndex:0];
            [encoder setBuffer:linear->staging offset:off_emb atIndex:1];
            [encoder setBuffer:linear->staging offset:off_hin atIndex:2];
            [encoder setBuffer:auxBuf offset:0 atIndex:3];
            [encoder setBuffer:linear->staging offset:off_cat atIndex:4];
            [encoder setBuffer:linear->staging offset:off_invalid atIndex:5];
            [encoder setBuffer:linear->staging offset:off_stop atIndex:6];
            [encoder dispatchThreadgroups:MTLSizeMake(count, 2, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            staging_barrier(linear, encoder);
        }

        // 2. eagle_linear(cat) -> x [count, H] (BF16 [3072, 6144])
        if (!m5_encode_bf16(linear, p, encoder, &m->eagle_linear, off_cat, off_x, off_stop, count)) {
            [encoder endEncoding];
            report(error, capacity, @"Mistral 5 MTP eagle_linear must be packed");
            return false;
        }
        staging_barrier(linear, encoder);

        // 3. Concurrently compute attn_in = rms_norm(x, input_layernorm) and shortcut = rms_norm(x, shortcut_norm)
        {
            M5RmsShape r_in = {(uint32_t)hidden, (uint32_t)count, m->input_norm_off, m->eps};
            [encoder setComputePipelineState:p->rms_norm_out];
            [encoder setBytes:&r_in length:sizeof(r_in) atIndex:0];
            [encoder setBuffer:linear->staging offset:off_x atIndex:1];
            [encoder setBuffer:auxBuf offset:0 atIndex:2];
            [encoder setBuffer:linear->staging offset:off_attn_in atIndex:3];
            [encoder setBuffer:linear->staging offset:off_invalid atIndex:4];
            [encoder setBuffer:linear->staging offset:off_stop atIndex:5];
            [encoder dispatchThreadgroups:MTLSizeMake(count, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            M5RmsShape r_sc = {(uint32_t)hidden, (uint32_t)count, m->shortcut_norm_off, m->eps};
            [encoder setBytes:&r_sc length:sizeof(r_sc) atIndex:0];
            [encoder setBuffer:linear->staging offset:off_shortcut atIndex:3];
            [encoder dispatchThreadgroups:MTLSizeMake(count, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            staging_barrier(linear, encoder);
        }

        // 4. Route MXFP4 MoE BEFORE KV cache mutates!
        if (!m5_encode_bf16(linear, p, encoder, &m->moe_gate, off_shortcut, off_moe_logits, off_stop, count) ||
            !m5_encode_q8(linear, p, encoder, &m->moe_down, off_shortcut, off_moe_latent, off_stop, count, 0.0f)) {
            [encoder endEncoding];
            report(error, capacity, @"Mistral 5 MTP MoE gate/down must be packed");
            return false;
        }
        staging_barrier(linear, encoder);

        M5MoeShape ms = {m->experts, m->top_k, m->latent, m->moe_inter,
                         (uint32_t)count, m->router_bias_off, 1u, 0u,
                         m->routed_scale, m->clamp_scale};
        {
            [encoder setComputePipelineState:p->moe_select];
            [encoder setBytes:&ms length:sizeof(ms) atIndex:0];
            [encoder setBuffer:linear->staging offset:off_moe_logits atIndex:1];
            [encoder setBuffer:auxBuf offset:0 atIndex:2];
            [encoder setBuffer:tblBuf offset:0 atIndex:3];
            [encoder setBuffer:linear->staging offset:off_ids atIndex:4];
            [encoder setBuffer:linear->staging offset:off_moe_wt atIndex:5];
            [encoder setBuffer:linear->staging offset:off_moe_sel atIndex:6];
            [encoder setBuffer:linear->staging offset:off_status atIndex:7];
            [encoder setBuffer:linear->staging offset:off_stop atIndex:8];
            [encoder dispatchThreadgroups:MTLSizeMake(count, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            staging_barrier(linear, encoder);
        }

        // 5. Concurrently run qkv_proj (+ optional indexer) AND indirect MXFP4 w1+act!
        if (!m5_encode_q8(linear, p, encoder, &m->qkv_proj, off_attn_in, off_qkv, off_stop, count, 0.0f)) {
            [encoder endEncoding];
            report(error, capacity, @"Mistral 5 MTP qkv_proj must be packed");
            return false;
        }
        if (has_idx) {
            if (!m5_encode_bf16(linear, p, encoder, &m->idx_wk, off_attn_in, off_idx_k, off_stop, count)) {
                [encoder endEncoding];
                report(error, capacity, @"Mistral 5 MTP indexer.wk must be packed");
                return false;
            }
            if (need_sparse) {
                if (!m5_encode_bf16(linear, p, encoder, &m->idx_wproj, off_attn_in, off_idx_w, off_stop, count)) {
                    [encoder endEncoding];
                    report(error, capacity, @"Mistral 5 MTP indexer.weights_proj must be packed");
                    return false;
                }
                M5IdxShape is_q = {
                    (uint32_t)hidden, m->idx_heads, m->idx_dim, m->idx_topk,
                    m->base_pos, (uint32_t)count, m->kv_fp16, (uint32_t)score_stride,
                    m->idx_qnorm_w_off, m->idx_qnorm_b_off, m->idx_knorm_w_off, m->idx_knorm_b_off,
                    m->idx_eps
                };
                [encoder setComputePipelineState:p->idx_qnorm];
                [encoder setBytes:&is_q length:sizeof(is_q) atIndex:0];
                [encoder setBuffer:linear->staging offset:off_attn_in atIndex:1];
                [encoder setBuffer:auxBuf offset:0 atIndex:2];
                [encoder setBuffer:linear->staging offset:off_idx_qn atIndex:3];
                [encoder setBuffer:linear->staging offset:off_stop atIndex:4];
                [encoder dispatchThreadgroups:MTLSizeMake(count, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
        }
        {
            id<MTLComputePipelineState> w1p = p->mxfp4_moe_w1_act;
            size_t threads = w1p.maxTotalThreadsPerThreadgroup >= 128 ? 128 : SimdWidth;
            [encoder setComputePipelineState:w1p];
            [encoder setBytes:&ms length:sizeof(ms) atIndex:0];
            [encoder setBuffer:linear->staging offset:off_moe_sel atIndex:1];
            [encoder setBuffer:linear->staging offset:off_moe_latent atIndex:2];
            [encoder setBuffer:linear->staging offset:off_moe_hidden atIndex:3];
            [encoder setBuffer:linear->staging offset:off_stop atIndex:4];
            [encoder dispatchThreads:MTLSizeMake((size_t)(m->moe_inter / 4) * SimdWidth, slots, 1)
               threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
        }
        staging_barrier(linear, encoder);

        // 6. Concurrently write KV (+ optional indexer K/Q) AND indirect MXFP4 w2+combine!
        M5MqaShape ms_q = {
            m->heads, m->dim, (uint32_t)qkv_stride,
            m->base_pos, (uint32_t)count, 0u,
            m->kv_fp16, need_sparse ? 1u : 0u, m->idx_topk
        };
        {
            [encoder setComputePipelineState:p->mqa_write_kv];
            [encoder setBytes:&ms_q length:sizeof(ms_q) atIndex:0];
            [encoder setBuffer:linear->staging offset:off_qkv atIndex:1];
            [encoder setBuffer:kv_mem offset:0 atIndex:2];
            [encoder setBuffer:linear->staging offset:off_stop atIndex:3];
            size_t kv_n = count * 2u * m->dim;
            [encoder dispatchThreads:MTLSizeMake(kv_n, 1, 1)
               threadsPerThreadgroup:MTLSizeMake(MIN((size_t)256, kv_n), 1, 1)];
        }
        if (has_idx) {
            M5IdxShape is_k = {
                (uint32_t)hidden, m->idx_heads, m->idx_dim, m->idx_topk,
                m->base_pos, (uint32_t)count, m->kv_fp16, (uint32_t)score_stride,
                m->idx_qnorm_w_off, m->idx_qnorm_b_off, m->idx_knorm_w_off, m->idx_knorm_b_off,
                m->idx_eps
            };
            [encoder setComputePipelineState:p->idx_knorm_write];
            [encoder setBytes:&is_k length:sizeof(is_k) atIndex:0];
            [encoder setBuffer:linear->staging offset:off_idx_k atIndex:1];
            [encoder setBuffer:auxBuf offset:0 atIndex:2];
            [encoder setBuffer:idx_k_mem offset:0 atIndex:3];
            [encoder setBuffer:linear->staging offset:off_stop atIndex:4];
            [encoder dispatchThreadgroups:MTLSizeMake(count, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(SimdWidth, 1, 1)];
            if (need_sparse) {
                if (!m5_encode_q8(linear, p, encoder, &m->idx_wq_b, off_idx_qn, off_idx_q, off_stop, count, 0.0f)) {
                    [encoder endEncoding];
                    report(error, capacity, @"Mistral 5 MTP indexer.wq_b must be packed");
                    return false;
                }
            }
        }
        {
            [encoder setComputePipelineState:p->mxfp4_moe_w2_combine];
            [encoder setBytes:&ms length:sizeof(ms) atIndex:0];
            [encoder setBuffer:linear->staging offset:off_moe_sel atIndex:1];
            [encoder setBuffer:linear->staging offset:off_moe_wt atIndex:2];
            [encoder setBuffer:linear->staging offset:off_moe_hidden atIndex:3];
            [encoder setBuffer:linear->staging offset:off_moe_mix atIndex:4];
            [encoder setBuffer:linear->staging offset:off_invalid atIndex:5];
            [encoder setBuffer:linear->staging offset:off_stop atIndex:6];
            [encoder dispatchThreadgroups:MTLSizeMake(m->latent, count, 1)
                    threadsPerThreadgroup:MTLSizeMake((size_t)m->top_k * SimdWidth, 1, 1)];
        }
        staging_barrier(linear, encoder);

        if (need_sparse) {
            M5IdxShape is_s = {
                (uint32_t)hidden, m->idx_heads, m->idx_dim, m->idx_topk,
                m->base_pos, (uint32_t)count, m->kv_fp16, (uint32_t)score_stride,
                m->idx_qnorm_w_off, m->idx_qnorm_b_off, m->idx_knorm_w_off, m->idx_knorm_b_off,
                m->idx_eps
            };
            [encoder setComputePipelineState:p->idx_score];
            [encoder setBytes:&is_s length:sizeof(is_s) atIndex:0];
            [encoder setBuffer:linear->staging offset:off_idx_q atIndex:1];
            [encoder setBuffer:linear->staging offset:off_idx_w atIndex:2];
            [encoder setBuffer:idx_k_mem offset:0 atIndex:3];
            [encoder setBuffer:linear->staging offset:off_idx_sc atIndex:4];
            [encoder setBuffer:linear->staging offset:off_stop atIndex:5];
            [encoder dispatchThreadgroups:MTLSizeMake(score_stride / 4u, count, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            staging_barrier(linear, encoder);

            [encoder setComputePipelineState:p->idx_topk];
            [encoder setBytes:&is_s length:sizeof(is_s) atIndex:0];
            [encoder setBuffer:linear->staging offset:off_idx_sc atIndex:1];
            [encoder setBuffer:linear->staging offset:off_idx_ind atIndex:2];
            [encoder setBuffer:linear->staging offset:off_stop atIndex:3];
            [encoder dispatchThreadgroups:MTLSizeMake(count, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            staging_barrier(linear, encoder);
        }

        // 7. Concurrently run MQA FlashAttention AND routed_expert_norm!
        {
            [encoder setComputePipelineState:p->mqa_flash];
            [encoder setBytes:&ms_q length:sizeof(ms_q) atIndex:0];
            [encoder setBuffer:linear->staging offset:off_qkv atIndex:1];
            [encoder setBuffer:kv_mem offset:0 atIndex:2];
            [encoder setBuffer:linear->staging offset:off_mixed atIndex:3];
            [encoder setBuffer:linear->staging offset:(need_sparse ? off_idx_ind : off_stop) atIndex:4];
            [encoder setBuffer:linear->staging offset:off_invalid atIndex:5];
            [encoder setBuffer:linear->staging offset:off_stop atIndex:6];
            [encoder dispatchThreadgroups:MTLSizeMake(m->heads, count, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            M5RmsShape rs = {m->latent, (uint32_t)count, m->routed_norm_off, m->eps};
            [encoder setComputePipelineState:p->rms_norm];
            [encoder setBytes:&rs length:sizeof(rs) atIndex:0];
            [encoder setBuffer:linear->staging offset:off_moe_mix atIndex:1];
            [encoder setBuffer:auxBuf offset:0 atIndex:2];
            [encoder setBuffer:linear->staging offset:off_invalid atIndex:3];
            [encoder setBuffer:linear->staging offset:off_stop atIndex:4];
            [encoder dispatchThreadgroups:MTLSizeMake(count, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            staging_barrier(linear, encoder);
        }

        // 8. Concurrently run o_proj AND moe_up!
        if (!m5_encode_q8(linear, p, encoder, &m->o_proj, off_mixed, off_attn_out, off_stop, count, 0.0f) ||
            !m5_encode_q8(linear, p, encoder, &m->moe_up, off_moe_mix, off_routed_out, off_stop, count, 0.0f)) {
            [encoder endEncoding];
            report(error, capacity, @"Mistral 5 MTP o_proj/moe_up must be packed");
            return false;
        }
        staging_barrier(linear, encoder);

        // 9. x += attn_out
        {
            M5AddShape as = {(uint32_t)hidden, (uint32_t)count, 0u, 0u};
            [encoder setComputePipelineState:p->add_residual];
            [encoder setBytes:&as length:sizeof(as) atIndex:0];
            [encoder setBuffer:linear->staging offset:off_x atIndex:1];
            [encoder setBuffer:linear->staging offset:off_attn_out atIndex:2];
            [encoder setBuffer:linear->staging offset:off_routed_out atIndex:3];
            [encoder setBuffer:linear->staging offset:off_invalid atIndex:4];
            [encoder setBuffer:linear->staging offset:off_stop atIndex:5];
            size_t total4 = count * (hidden / 4u);
            [encoder dispatchThreads:MTLSizeMake(total4, 1, 1)
               threadsPerThreadgroup:MTLSizeMake(MIN((size_t)256, total4), 1, 1)];
            staging_barrier(linear, encoder);
        }

        // 10. ffn_in = rms_norm(x, post_attention_layernorm) -> shared_w1 (clamped sq ReLU) -> shared_w2
        {
            M5RmsShape rp = {(uint32_t)hidden, (uint32_t)count, m->post_norm_off, m->eps};
            [encoder setComputePipelineState:p->rms_norm_out];
            [encoder setBytes:&rp length:sizeof(rp) atIndex:0];
            [encoder setBuffer:linear->staging offset:off_x atIndex:1];
            [encoder setBuffer:auxBuf offset:0 atIndex:2];
            [encoder setBuffer:linear->staging offset:off_ffn_in atIndex:3];
            [encoder setBuffer:linear->staging offset:off_invalid atIndex:4];
            [encoder setBuffer:linear->staging offset:off_stop atIndex:5];
            [encoder dispatchThreadgroups:MTLSizeMake(count, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            staging_barrier(linear, encoder);
        }
        if (!m5_encode_q8(linear, p, encoder, &m->shared_w1, off_ffn_in, off_dense_h, off_stop, count, m->clamp_scale)) {
            [encoder endEncoding];
            report(error, capacity, @"Mistral 5 MTP shared_experts.w1 must be packed");
            return false;
        }
        staging_barrier(linear, encoder);
        if (!m5_encode_q8(linear, p, encoder, &m->shared_w2, off_dense_h, off_ffn_out, off_stop, count, 0.0f)) {
            [encoder endEncoding];
            report(error, capacity, @"Mistral 5 MTP shared_experts.w2 must be packed");
            return false;
        }
        staging_barrier(linear, encoder);

        // 11. x += ffn_out + routed_out -> h_out = rms_norm(x, mtp.norm) -> optional lm_head greedy
        {
            M5AddShape as = {(uint32_t)hidden, (uint32_t)count, 1u, 0u};
            [encoder setComputePipelineState:p->add_residual];
            [encoder setBytes:&as length:sizeof(as) atIndex:0];
            [encoder setBuffer:linear->staging offset:off_x atIndex:1];
            [encoder setBuffer:linear->staging offset:off_ffn_out atIndex:2];
            [encoder setBuffer:linear->staging offset:off_routed_out atIndex:3];
            [encoder setBuffer:linear->staging offset:off_invalid atIndex:4];
            [encoder setBuffer:linear->staging offset:off_stop atIndex:5];
            size_t total4 = count * (hidden / 4u);
            [encoder dispatchThreads:MTLSizeMake(total4, 1, 1)
               threadsPerThreadgroup:MTLSizeMake(MIN((size_t)256, total4), 1, 1)];
            staging_barrier(linear, encoder);
        }
        if (m->do_greedy || h_last_out) {
            M5RmsShape ro = {(uint32_t)hidden, (uint32_t)count, m->out_norm_off, m->eps};
            [encoder setComputePipelineState:p->rms_norm_out];
            [encoder setBytes:&ro length:sizeof(ro) atIndex:0];
            [encoder setBuffer:linear->staging offset:off_x atIndex:1];
            [encoder setBuffer:auxBuf offset:0 atIndex:2];
            [encoder setBuffer:linear->staging offset:off_hout atIndex:3];
            [encoder setBuffer:linear->staging offset:off_invalid atIndex:4];
            [encoder setBuffer:linear->staging offset:off_stop atIndex:5];
            [encoder dispatchThreadgroups:MTLSizeMake(count, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            if (m->do_greedy) {
                staging_barrier(linear, encoder);
                size_t last_h_off = off_hout + (count - 1u) * hidden * sizeof(float);
                if (q2_head) {
                    id<MTLBuffer> wb8 = nil;
                    size_t w8_off = 0, s8_off = 0, b8_off = 0;
                    if (!m5_bind_head_rescore(&m->lm_head, &wb8, &w8_off, &s8_off, &b8_off)) {
                        [encoder endEncoding];
                        report(error, capacity, @"Mistral 5 MTP lm_head must be packed");
                        return false;
                    }
                    size_t w2_bytes = vocab * (hidden >> 4) * sizeof(uint32_t);
                    size_t p2_bytes = vocab * (hidden >> 6) * sizeof(uint16_t);
                    M5Q2Shape qs = {(uint32_t)vocab, (uint32_t)hidden, (uint32_t)cand_count, 0u};
                    [encoder setComputePipelineState:p->q2_lm_head_topk];
                    [encoder setBytes:&qs length:sizeof(qs) atIndex:0];
                    [encoder setBuffer:linear->staging offset:last_h_off atIndex:1];
                    [encoder setBuffer:q2_head offset:0 atIndex:2];
                    [encoder setBuffer:q2_head offset:w2_bytes atIndex:3];
                    [encoder setBuffer:q2_head offset:w2_bytes + p2_bytes atIndex:4];
                    [encoder setBuffer:linear->staging offset:off_cands atIndex:5];
                    [encoder setBuffer:linear->staging offset:off_stop atIndex:6];
                    [encoder dispatchThreadgroups:MTLSizeMake(cand_count, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    staging_barrier(linear, encoder);

                    if (m->lm_head.layout.quant_fmt != 0u) {
                        M5Q2QuantShape qqs = {(uint32_t)vocab, (uint32_t)hidden, (uint32_t)cand_count,
                                              m->lm_head.layout.quant_fmt - 1u, m->lm_head.layout.tensor_scale, 0u, 0u, 0u};
                        [encoder setComputePipelineState:p->quant_rescore_tiles];
                        [encoder setBytes:&qqs length:sizeof(qqs) atIndex:0];
                    } else {
                        [encoder setComputePipelineState:p->q8_rescore_tiles];
                        [encoder setBytes:&qs length:sizeof(qs) atIndex:0];
                    }
                    [encoder setBuffer:linear->staging offset:last_h_off atIndex:1];
                    [encoder setBuffer:wb8 offset:w8_off atIndex:2];
                    [encoder setBuffer:wb8 offset:s8_off atIndex:3];
                    [encoder setBuffer:wb8 offset:b8_off atIndex:4];
                    [encoder setBuffer:linear->staging offset:off_cands atIndex:5];
                    [encoder setBuffer:linear->staging offset:off_winners atIndex:6];
                    [encoder setBuffer:linear->staging offset:off_stop atIndex:7];
                    [encoder dispatchThreadgroups:MTLSizeMake(vocab_tiles, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                } else {
                    if (!m5_encode_q8(linear, p, encoder, &m->lm_head, last_h_off, off_logits, off_stop, 1u, 0.0f)) {
                        [encoder endEncoding];
                        report(error, capacity, @"Mistral 5 MTP lm_head must be packed");
                        return false;
                    }
                    staging_barrier(linear, encoder);
                    uint32_t vocab_u32 = (uint32_t)vocab;
                    [encoder setComputePipelineState:p->greedy_tiles];
                    [encoder setBuffer:linear->staging offset:off_logits atIndex:0];
                    [encoder setBuffer:linear->staging offset:off_winners atIndex:1];
                    [encoder setBytes:&vocab_u32 length:sizeof(vocab_u32) atIndex:2];
                    [encoder setBuffer:linear->staging offset:off_stop atIndex:3];
                    [encoder dispatchThreadgroups:MTLSizeMake(vocab_tiles, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(SimdWidth, 1, 1)];
                }
            }
        }

        [encoder endEncoding];
        bool wait_ok = false;
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
        if (use_mtl4) {
            if (@available(macOS 26.0, *)) {
                if (m4->overflow) {
                    report(error, capacity, @"Metal 4 uniform buffer overflow in Mistral 5 MTP");
                    return false;
                }
                mtl4_commit_cb(m4, 0, nil);
                wait_ok = mtl4_signal_and_wait(m4, &linear->waits, error, capacity);
            }
        } else
#endif
        {
            wait_ok = complete(linear, command, error, capacity);
        }
        if (!wait_ok) return false;

        id<MTLBuffer> old_kv = (__bridge id<MTLBuffer>)*m->kv_buf;
        if (kv_mem != old_kv) {
            if (old_kv) {
                mtl4_untrack_buffer(old_kv);
                CFRelease(*m->kv_buf);
            }
            *m->kv_buf = (__bridge_retained void *)kv_mem;
        }
        if (has_idx && m->idx_k_buf) {
            id<MTLBuffer> old_ik = (__bridge id<MTLBuffer>)*m->idx_k_buf;
            if (idx_k_mem != old_ik) {
                if (old_ik) {
                    mtl4_untrack_buffer(old_ik);
                    CFRelease(*m->idx_k_buf);
                }
                *m->idx_k_buf = (__bridge_retained void *)idx_k_mem;
            }
        }

        uint32_t st = *(const uint32_t *)(storage + off_status);
        uint32_t stopped = *(const uint32_t *)(storage + off_stop);
        uint32_t inv_bits = *(const uint32_t *)(storage + off_invalid);
        *status_out = st;
        memcpy(ids_out, storage + off_ids, slots * sizeof(uint32_t));
        if (!stopped && inv_bits != 0u) {
            report(error, capacity, @"non-finite value in Mistral 5 MTP pass");
            return false;
        }
        if (!stopped) {
            if (h_last_out) {
                memcpy(h_last_out, storage + off_hout + (count - 1u) * hidden * sizeof(float),
                       hidden * sizeof(float));
            }
            if (m->do_greedy && greedy_token_out) {
                typedef struct { uint32_t score, id; } Winner;
                const Winner *winners = (const Winner *)(storage + off_winners);
                Winner best = {0u, (uint32_t)vocab};
                for (size_t j = 0; j < vocab_tiles; ++j) {
                    Winner w = winners[j];
                    if (w.score > best.score) best = w;
                }
                if (best.score == UINT32_MAX || best.id >= vocab) {
                    report(error, capacity, @"non-finite Mistral 5 MTP lm_head logit");
                    return false;
                }
                *greedy_token_out = best.id;
            }
        }
        return true;
    }
}

// Execute `num_steps` (1..8) autoregressive Mistral 5 MTP draft steps inside ONE
// single Metal 4 command buffer and ONE GPU wait! Between consecutive steps,
// `m5_mtp_reduce_embed_q8` reduces winners and dequantizes the next token's row
// from zero-copy mmap'd `embed_tokens` directly on GPU (~1.5 us, 0 bytes extra RAM).
// Preserves lazy MXFP4 expert loading: on cold miss at step `s`, `step_status_out[s] & 1 != 0`,
// steps `0..s-1` have completed cleanly (with `draft_tokens_out[0..s-1]` valid and `resume_h_out`
// holding step `s-1`'s output hidden state), and step `s` KV cache is untouched.
bool emlx_mistral5_mtp_chain(void *handle,
                             const M5MtpDesc *m,
                             const float *emb_in,
                             const float *h_in,
                             size_t step0_count,
                             size_t num_steps,
                             void *const *slabs,
                             size_t slab_count,
                             uint32_t *step_status_out,
                             uint32_t *step_ids_out,
                             uint32_t *draft_tokens_out,
                             float *resume_h_out,
                             char *error,
                             size_t capacity) {
    @autoreleasepool {
        EmlxLinear *linear = (__bridge EmlxLinear *)handle;
        if (!ensure_staging(linear, error, capacity)) return false;
        EmlxM5State *m5 = m5_ensure_pipelines(linear, error, capacity);
        if (!m5) return false;
        if (!step0_count || step0_count > 16 || !num_steps || num_steps > 8 ||
            !m->embed_w_buf || !m->embed_s_buf || !m->embed_b_buf) {
            report(error, capacity, @"Invalid Mistral 5 MTP chain parameters");
            return false;
        }
        const M5Pipelines *p = &m5->p;
        size_t hidden = m->hidden;
        size_t qkv_stride = ((size_t)m->heads + 2u) * m->dim;
        size_t mixed_stride = (size_t)m->heads * m->dim;
        size_t total_tokens = step0_count + (num_steps - 1u);
        size_t total_slots = total_tokens * m->top_k;
        size_t max_step_slots = step0_count * m->top_k;
        size_t vocab = m->lm_head.rows;
        if (!vocab || vocab != (size_t)m->embed_vocab) {
            report(error, capacity, @"Mistral 5 MTP chain vocab mismatch");
            return false;
        }
        id<MTLBuffer> q2_head = m5_ensure_q2_head(linear, m5, &m->lm_head, error, capacity);
        size_t cand_count = q2_head ? (vocab / 128u) : 0u;
        size_t vocab_tiles = q2_head ? ((cand_count + 7u) / 8u) : ((vocab + 511u) / 512u);
        bool has_idx = (m->has_indexer != 0u);
        size_t total_pos = (size_t)m->base_pos + total_tokens;
        bool need_sparse = has_idx && (total_pos > m->idx_topk);
        size_t score_stride = ((total_pos + 3u) / 4u) * 4u;

        size_t cursor = 0, limit = linear->staging.length;
        size_t off_stop, off_invalid, off_all_status, off_all_ids;
        size_t off_draft_ids, off_draft_scores;
        size_t off_emb, off_hin, off_cat, off_x, off_attn_in, off_shortcut, off_ffn_in;
        size_t off_qkv, off_mixed, off_attn_out, off_routed_out, off_ffn_out, off_dense_h, off_hout;
        size_t off_moe_logits, off_moe_latent, off_moe_hidden, off_moe_mix, off_moe_sel, off_moe_wt;
        size_t off_idx_qn = 0, off_idx_q = 0, off_idx_k = 0, off_idx_w = 0, off_idx_sc = 0, off_idx_ind = 0;
        size_t off_cands = 0, off_logits = 0, off_winners = 0;

        bool ok = region(&cursor, 1, sizeof(uint32_t), limit, &off_stop) &&
                  region(&cursor, 1, sizeof(uint32_t), limit, &off_invalid) &&
                  region(&cursor, num_steps, sizeof(uint32_t), limit, &off_all_status) &&
                  region(&cursor, total_slots, sizeof(uint32_t), limit, &off_all_ids) &&
                  region(&cursor, num_steps, sizeof(uint32_t), limit, &off_draft_ids) &&
                  region(&cursor, num_steps, sizeof(uint32_t), limit, &off_draft_scores) &&
                  region(&cursor, step0_count * hidden, sizeof(float), limit, &off_emb) &&
                  region(&cursor, step0_count * hidden, sizeof(float), limit, &off_hin) &&
                  region(&cursor, step0_count * 2u * hidden, sizeof(float), limit, &off_cat) &&
                  region(&cursor, step0_count * hidden, sizeof(float), limit, &off_x) &&
                  region(&cursor, step0_count * hidden, sizeof(float), limit, &off_attn_in) &&
                  region(&cursor, step0_count * hidden, sizeof(float), limit, &off_shortcut) &&
                  region(&cursor, step0_count * hidden, sizeof(float), limit, &off_ffn_in) &&
                  region(&cursor, step0_count * qkv_stride, sizeof(float), limit, &off_qkv) &&
                  region(&cursor, step0_count * mixed_stride, sizeof(float), limit, &off_mixed) &&
                  region(&cursor, step0_count * hidden, sizeof(float), limit, &off_attn_out) &&
                  region(&cursor, step0_count * hidden, sizeof(float), limit, &off_routed_out) &&
                  region(&cursor, step0_count * hidden, sizeof(float), limit, &off_ffn_out) &&
                  region(&cursor, step0_count * m->moe_inter, sizeof(float), limit, &off_dense_h) &&
                  region(&cursor, step0_count * hidden, sizeof(float), limit, &off_hout) &&
                  region(&cursor, step0_count * m->experts, sizeof(float), limit, &off_moe_logits) &&
                  region(&cursor, step0_count * m->latent, sizeof(float), limit, &off_moe_latent) &&
                  region(&cursor, max_step_slots * m->moe_inter, sizeof(float), limit, &off_moe_hidden) &&
                  region(&cursor, step0_count * m->latent, sizeof(float), limit, &off_moe_mix) &&
                  region(&cursor, max_step_slots, 2 * sizeof(uint64_t), limit, &off_moe_sel) &&
                  region(&cursor, max_step_slots, sizeof(float), limit, &off_moe_wt);
        if (ok && has_idx) {
            ok = region(&cursor, step0_count * m->idx_dim, sizeof(float), limit, &off_idx_k);
        }
        if (ok && need_sparse) {
            ok = region(&cursor, step0_count * hidden, sizeof(float), limit, &off_idx_qn) &&
                 region(&cursor, step0_count * m->idx_heads * m->idx_dim, sizeof(float), limit, &off_idx_q) &&
                 region(&cursor, step0_count * m->idx_heads, sizeof(float), limit, &off_idx_w) &&
                 region(&cursor, step0_count * score_stride, sizeof(float), limit, &off_idx_sc) &&
                 region(&cursor, step0_count * m->idx_topk, sizeof(uint32_t), limit, &off_idx_ind);
        }
        if (ok) {
            if (q2_head) {
                ok = region(&cursor, cand_count, sizeof(uint32_t), limit, &off_cands) &&
                     region(&cursor, vocab_tiles, 2 * sizeof(uint32_t), limit, &off_winners);
            } else {
                ok = region(&cursor, vocab, sizeof(float), limit, &off_logits) &&
                     region(&cursor, vocab_tiles, 2 * sizeof(uint32_t), limit, &off_winners);
            }
        }
        if (!ok) {
            report(error, capacity, @"Mistral 5 MTP chain scratch exceeds staging capacity");
            return false;
        }

        uint8_t *storage = linear->staging.contents;
        *(uint32_t *)(storage + off_stop) = 0u;
        *(uint32_t *)(storage + off_invalid) = 0u;
        memset(storage + off_all_status, 0, num_steps * sizeof(uint32_t));
        memcpy(storage + off_emb, emb_in, step0_count * hidden * sizeof(float));
        memcpy(storage + off_hin, h_in, step0_count * hidden * sizeof(float));

        size_t mqa_need = total_pos * 2u * m->dim * (m->kv_fp16 ? sizeof(uint16_t) : sizeof(float));
        size_t idx_k_need = has_idx ? (total_pos * m->idx_dim * (m->kv_fp16 ? sizeof(uint16_t) : sizeof(float))) : 0u;

        id<MTLBuffer> kv_mem = nil;
        id<MTLBuffer> idx_k_mem = nil;
        bool use_mtl4 = false;
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
        EmlxMtl4State *m4 = nil;
        if (@available(macOS 26.0, *)) {
            m4 = (EmlxMtl4State *)linear->mtl4;
            if (m4) use_mtl4 = true;
        }
#endif
        id<MTLCommandBuffer> command = use_mtl4 ? nil : sync_command_buffer(linear->queue);
        if (!use_mtl4 && !command) {
            report(error, capacity, @"Could not create Mistral 5 MTP chain command buffer");
            return false;
        }
        id<MTLComputeCommandEncoder> encoder = nil;

#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
        if (use_mtl4) {
            if (@available(macOS 26.0, *)) {
                m4->u_cursor = 0;
                m4->overflow = false;
                id<MTL4ComputeCommandEncoder> enc4 = mtl4_begin_cb(m4, 0);
                if (!enc4) {
                    report(error, capacity, @"Could not create Metal 4 MTP chain encoder");
                    return false;
                }
                bool did_blit = false;
                id<MTLBuffer> old_kv = (__bridge id<MTLBuffer>)*m->kv_buf;
                kv_mem = m5_ensure_state_mtl4(linear, m4, enc4, &did_blit, old_kv, mqa_need, true);
                if (!kv_mem) {
                    [enc4 endEncoding];
                    report(error, capacity, @"Could not allocate Mistral 5 MTP KV buffer");
                    return false;
                }
                if (has_idx && m->idx_k_buf) {
                    id<MTLBuffer> old_ik = (__bridge id<MTLBuffer>)*m->idx_k_buf;
                    idx_k_mem = m5_ensure_state_mtl4(linear, m4, enc4, &did_blit, old_ik, idx_k_need, true);
                    if (!idx_k_mem) {
                        [enc4 endEncoding];
                        report(error, capacity, @"Could not allocate Mistral 5 MTP indexer buffer");
                        return false;
                    }
                }
                if (did_blit) {
                    [enc4 barrierAfterEncoderStages:MTLStageBlit
                                beforeEncoderStages:MTLStageDispatch
                                  visibilityOptions:MTL4VisibilityOptionDevice];
                }
                encoder = (id<MTLComputeCommandEncoder>)(id)m4->enc_adapter;
            }
        } else
#endif
        {
            id<MTLBlitCommandEncoder> blit = nil;
            id<MTLBuffer> old_kv = (__bridge id<MTLBuffer>)*m->kv_buf;
            kv_mem = m5_ensure_state_mtl3(linear, command, &blit, old_kv, mqa_need, true);
            if (!kv_mem) {
                if (blit) [blit endEncoding];
                report(error, capacity, @"Could not allocate Mistral 5 MTP KV buffer");
                return false;
            }
            if (has_idx && m->idx_k_buf) {
                id<MTLBuffer> old_ik = (__bridge id<MTLBuffer>)*m->idx_k_buf;
                idx_k_mem = m5_ensure_state_mtl3(linear, command, &blit, old_ik, idx_k_need, true);
                if (!idx_k_mem) {
                    if (blit) [blit endEncoding];
                    report(error, capacity, @"Could not allocate Mistral 5 MTP indexer buffer");
                    return false;
                }
            }
            if (blit) [blit endEncoding];
            encoder = [command computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            if (!encoder) {
                report(error, capacity, @"Could not create Mistral 5 MTP chain compute encoder");
                return false;
            }
        }

        if (slab_count && slabs) {
            use_void_resources(encoder, slabs, slab_count);
        }
        id<MTLBuffer> auxBuf = (__bridge id<MTLBuffer>)m->aux_buf;
        id<MTLBuffer> tblBuf = (__bridge id<MTLBuffer>)m->expert_table_buf;
        id<MTLBuffer> embW = (__bridge id<MTLBuffer>)m->embed_w_buf;
        id<MTLBuffer> embS = (__bridge id<MTLBuffer>)m->embed_s_buf;
        id<MTLBuffer> embB = (__bridge id<MTLBuffer>)m->embed_b_buf;
        id<MTLBuffer> wb8 = nil;
        size_t w8_off = 0, s8_off = 0, b8_off = 0;
        if (q2_head && !m5_bind_head_rescore(&m->lm_head, &wb8, &w8_off, &s8_off, &b8_off)) {
            [encoder endEncoding];
            report(error, capacity, @"Mistral 5 MTP lm_head must be packed");
            return false;
        }
        size_t w2_bytes = q2_head ? (vocab * (hidden >> 4) * sizeof(uint32_t)) : 0u;
        size_t p2_bytes = q2_head ? (vocab * (hidden >> 6) * sizeof(uint16_t)) : 0u;

        for (size_t step = 0; step < num_steps; ++step) {
            size_t count = (step == 0) ? step0_count : 1u;
            uint32_t sbase = m->base_pos + (uint32_t)(step == 0 ? 0u : (step0_count + step - 1u));
            size_t slots = count * m->top_k;
            size_t st_off = off_all_status + step * sizeof(uint32_t);
            size_t ids_off = off_all_ids + (step == 0 ? 0u : (step0_count + step - 1u) * m->top_k) * sizeof(uint32_t);
            bool step_sparse = has_idx && ((size_t)sbase + count > m->idx_topk);

            // 1. Fuse concat([rms_norm(emb, norm_e), rms_norm(h_in, norm_h)]) -> cat [count, 2*H]
            {
                M5MtpFuseShape fs = {(uint32_t)hidden, (uint32_t)count, m->norm_e_off, m->norm_h_off, m->eps};
                [encoder setComputePipelineState:p->mtp_fuse_cat];
                [encoder setBytes:&fs length:sizeof(fs) atIndex:0];
                [encoder setBuffer:linear->staging offset:off_emb atIndex:1];
                [encoder setBuffer:linear->staging offset:off_hin atIndex:2];
                [encoder setBuffer:auxBuf offset:0 atIndex:3];
                [encoder setBuffer:linear->staging offset:off_cat atIndex:4];
                [encoder setBuffer:linear->staging offset:off_invalid atIndex:5];
                [encoder setBuffer:linear->staging offset:off_stop atIndex:6];
                [encoder dispatchThreadgroups:MTLSizeMake(count, 2, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                staging_barrier(linear, encoder);
            }

            // 2. eagle_linear(cat) -> x [count, H]
            if (!m5_encode_bf16(linear, p, encoder, &m->eagle_linear, off_cat, off_x, off_stop, count)) {
                [encoder endEncoding];
                report(error, capacity, @"Mistral 5 MTP eagle_linear must be packed");
                return false;
            }
            staging_barrier(linear, encoder);

            // 3. Concurrently compute attn_in and shortcut
            {
                M5RmsShape r_in = {(uint32_t)hidden, (uint32_t)count, m->input_norm_off, m->eps};
                [encoder setComputePipelineState:p->rms_norm_out];
                [encoder setBytes:&r_in length:sizeof(r_in) atIndex:0];
                [encoder setBuffer:linear->staging offset:off_x atIndex:1];
                [encoder setBuffer:auxBuf offset:0 atIndex:2];
                [encoder setBuffer:linear->staging offset:off_attn_in atIndex:3];
                [encoder setBuffer:linear->staging offset:off_invalid atIndex:4];
                [encoder setBuffer:linear->staging offset:off_stop atIndex:5];
                [encoder dispatchThreadgroups:MTLSizeMake(count, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                M5RmsShape r_sc = {(uint32_t)hidden, (uint32_t)count, m->shortcut_norm_off, m->eps};
                [encoder setBytes:&r_sc length:sizeof(r_sc) atIndex:0];
                [encoder setBuffer:linear->staging offset:off_shortcut atIndex:3];
                [encoder dispatchThreadgroups:MTLSizeMake(count, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                staging_barrier(linear, encoder);
            }

            // 4. Route MXFP4 MoE BEFORE KV mutates!
            if (!m5_encode_bf16(linear, p, encoder, &m->moe_gate, off_shortcut, off_moe_logits, off_stop, count) ||
                !m5_encode_q8(linear, p, encoder, &m->moe_down, off_shortcut, off_moe_latent, off_stop, count, 0.0f)) {
                [encoder endEncoding];
                report(error, capacity, @"Mistral 5 MTP MoE gate/down must be packed");
                return false;
            }
            staging_barrier(linear, encoder);

            M5MoeShape ms = {m->experts, m->top_k, m->latent, m->moe_inter,
                             (uint32_t)count, m->router_bias_off, (uint32_t)(step + 1u), 0u,
                             m->routed_scale, m->clamp_scale};
            {
                [encoder setComputePipelineState:p->moe_select];
                [encoder setBytes:&ms length:sizeof(ms) atIndex:0];
                [encoder setBuffer:linear->staging offset:off_moe_logits atIndex:1];
                [encoder setBuffer:auxBuf offset:0 atIndex:2];
                [encoder setBuffer:tblBuf offset:0 atIndex:3];
                [encoder setBuffer:linear->staging offset:ids_off atIndex:4];
                [encoder setBuffer:linear->staging offset:off_moe_wt atIndex:5];
                [encoder setBuffer:linear->staging offset:off_moe_sel atIndex:6];
                [encoder setBuffer:linear->staging offset:st_off atIndex:7];
                [encoder setBuffer:linear->staging offset:off_stop atIndex:8];
                [encoder dispatchThreadgroups:MTLSizeMake(count, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                staging_barrier(linear, encoder);
            }

            // 5. Concurrently run qkv_proj (+ optional indexer) AND indirect MXFP4 w1+act
            if (!m5_encode_q8(linear, p, encoder, &m->qkv_proj, off_attn_in, off_qkv, off_stop, count, 0.0f)) {
                [encoder endEncoding];
                report(error, capacity, @"Mistral 5 MTP qkv_proj must be packed");
                return false;
            }
            if (has_idx) {
                if (!m5_encode_bf16(linear, p, encoder, &m->idx_wk, off_attn_in, off_idx_k, off_stop, count)) {
                    [encoder endEncoding];
                    report(error, capacity, @"Mistral 5 MTP indexer.wk must be packed");
                    return false;
                }
                if (step_sparse) {
                    if (!m5_encode_bf16(linear, p, encoder, &m->idx_wproj, off_attn_in, off_idx_w, off_stop, count)) {
                        [encoder endEncoding];
                        report(error, capacity, @"Mistral 5 MTP indexer.weights_proj must be packed");
                        return false;
                    }
                    M5IdxShape is_q = {
                        (uint32_t)hidden, m->idx_heads, m->idx_dim, m->idx_topk,
                        sbase, (uint32_t)count, m->kv_fp16, (uint32_t)score_stride,
                        m->idx_qnorm_w_off, m->idx_qnorm_b_off, m->idx_knorm_w_off, m->idx_knorm_b_off,
                        m->idx_eps
                    };
                    [encoder setComputePipelineState:p->idx_qnorm];
                    [encoder setBytes:&is_q length:sizeof(is_q) atIndex:0];
                    [encoder setBuffer:linear->staging offset:off_attn_in atIndex:1];
                    [encoder setBuffer:auxBuf offset:0 atIndex:2];
                    [encoder setBuffer:linear->staging offset:off_idx_qn atIndex:3];
                    [encoder setBuffer:linear->staging offset:off_stop atIndex:4];
                    [encoder dispatchThreadgroups:MTLSizeMake(count, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
            }
            {
                id<MTLComputePipelineState> w1p = p->mxfp4_moe_w1_act;
                size_t threads = w1p.maxTotalThreadsPerThreadgroup >= 128 ? 128 : SimdWidth;
                [encoder setComputePipelineState:w1p];
                [encoder setBytes:&ms length:sizeof(ms) atIndex:0];
                [encoder setBuffer:linear->staging offset:off_moe_sel atIndex:1];
                [encoder setBuffer:linear->staging offset:off_moe_latent atIndex:2];
                [encoder setBuffer:linear->staging offset:off_moe_hidden atIndex:3];
                [encoder setBuffer:linear->staging offset:off_stop atIndex:4];
                [encoder dispatchThreads:MTLSizeMake((size_t)(m->moe_inter / 4) * SimdWidth, slots, 1)
                   threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
            }
            staging_barrier(linear, encoder);

            // 6. Concurrently write KV (+ optional indexer) AND MXFP4 w2+combine
            M5MqaShape ms_q = {
                m->heads, m->dim, (uint32_t)qkv_stride,
                sbase, (uint32_t)count, 0u,
                m->kv_fp16, step_sparse ? 1u : 0u, m->idx_topk
            };
            {
                [encoder setComputePipelineState:p->mqa_write_kv];
                [encoder setBytes:&ms_q length:sizeof(ms_q) atIndex:0];
                [encoder setBuffer:linear->staging offset:off_qkv atIndex:1];
                [encoder setBuffer:kv_mem offset:0 atIndex:2];
                [encoder setBuffer:linear->staging offset:off_stop atIndex:3];
                size_t kv_n = count * 2u * m->dim;
                [encoder dispatchThreads:MTLSizeMake(kv_n, 1, 1)
                   threadsPerThreadgroup:MTLSizeMake(MIN((size_t)256, kv_n), 1, 1)];
            }
            if (has_idx) {
                M5IdxShape is_k = {
                    (uint32_t)hidden, m->idx_heads, m->idx_dim, m->idx_topk,
                    sbase, (uint32_t)count, m->kv_fp16, (uint32_t)score_stride,
                    m->idx_qnorm_w_off, m->idx_qnorm_b_off, m->idx_knorm_w_off, m->idx_knorm_b_off,
                    m->idx_eps
                };
                [encoder setComputePipelineState:p->idx_knorm_write];
                [encoder setBytes:&is_k length:sizeof(is_k) atIndex:0];
                [encoder setBuffer:linear->staging offset:off_idx_k atIndex:1];
                [encoder setBuffer:auxBuf offset:0 atIndex:2];
                [encoder setBuffer:idx_k_mem offset:0 atIndex:3];
                [encoder setBuffer:linear->staging offset:off_stop atIndex:4];
                [encoder dispatchThreadgroups:MTLSizeMake(count, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(SimdWidth, 1, 1)];
                if (step_sparse) {
                    if (!m5_encode_q8(linear, p, encoder, &m->idx_wq_b, off_idx_qn, off_idx_q, off_stop, count, 0.0f)) {
                        [encoder endEncoding];
                        report(error, capacity, @"Mistral 5 MTP indexer.wq_b must be packed");
                        return false;
                    }
                }
            }
            {
                [encoder setComputePipelineState:p->mxfp4_moe_w2_combine];
                [encoder setBytes:&ms length:sizeof(ms) atIndex:0];
                [encoder setBuffer:linear->staging offset:off_moe_sel atIndex:1];
                [encoder setBuffer:linear->staging offset:off_moe_wt atIndex:2];
                [encoder setBuffer:linear->staging offset:off_moe_hidden atIndex:3];
                [encoder setBuffer:linear->staging offset:off_moe_mix atIndex:4];
                [encoder setBuffer:linear->staging offset:off_invalid atIndex:5];
                [encoder setBuffer:linear->staging offset:off_stop atIndex:6];
                [encoder dispatchThreadgroups:MTLSizeMake(m->latent, count, 1)
                        threadsPerThreadgroup:MTLSizeMake((size_t)m->top_k * SimdWidth, 1, 1)];
            }
            staging_barrier(linear, encoder);

            if (step_sparse) {
                M5IdxShape is_s = {
                    (uint32_t)hidden, m->idx_heads, m->idx_dim, m->idx_topk,
                    sbase, (uint32_t)count, m->kv_fp16, (uint32_t)score_stride,
                    m->idx_qnorm_w_off, m->idx_qnorm_b_off, m->idx_knorm_w_off, m->idx_knorm_b_off,
                    m->idx_eps
                };
                [encoder setComputePipelineState:p->idx_score];
                [encoder setBytes:&is_s length:sizeof(is_s) atIndex:0];
                [encoder setBuffer:linear->staging offset:off_idx_q atIndex:1];
                [encoder setBuffer:linear->staging offset:off_idx_w atIndex:2];
                [encoder setBuffer:idx_k_mem offset:0 atIndex:3];
                [encoder setBuffer:linear->staging offset:off_idx_sc atIndex:4];
                [encoder setBuffer:linear->staging offset:off_stop atIndex:5];
                [encoder dispatchThreadgroups:MTLSizeMake(score_stride / 4u, count, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                staging_barrier(linear, encoder);

                [encoder setComputePipelineState:p->idx_topk];
                [encoder setBytes:&is_s length:sizeof(is_s) atIndex:0];
                [encoder setBuffer:linear->staging offset:off_idx_sc atIndex:1];
                [encoder setBuffer:linear->staging offset:off_idx_ind atIndex:2];
                [encoder setBuffer:linear->staging offset:off_stop atIndex:3];
                [encoder dispatchThreadgroups:MTLSizeMake(count, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                staging_barrier(linear, encoder);
            }

            // 7. MQA FlashAttention + routed_expert_norm
            {
                [encoder setComputePipelineState:p->mqa_flash];
                [encoder setBytes:&ms_q length:sizeof(ms_q) atIndex:0];
                [encoder setBuffer:linear->staging offset:off_qkv atIndex:1];
                [encoder setBuffer:kv_mem offset:0 atIndex:2];
                [encoder setBuffer:linear->staging offset:off_mixed atIndex:3];
                [encoder setBuffer:linear->staging offset:(step_sparse ? off_idx_ind : off_stop) atIndex:4];
                [encoder setBuffer:linear->staging offset:off_invalid atIndex:5];
                [encoder setBuffer:linear->staging offset:off_stop atIndex:6];
                [encoder dispatchThreadgroups:MTLSizeMake(m->heads, count, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                M5RmsShape rs = {m->latent, (uint32_t)count, m->routed_norm_off, m->eps};
                [encoder setComputePipelineState:p->rms_norm];
                [encoder setBytes:&rs length:sizeof(rs) atIndex:0];
                [encoder setBuffer:linear->staging offset:off_moe_mix atIndex:1];
                [encoder setBuffer:auxBuf offset:0 atIndex:2];
                [encoder setBuffer:linear->staging offset:off_invalid atIndex:3];
                [encoder setBuffer:linear->staging offset:off_stop atIndex:4];
                [encoder dispatchThreadgroups:MTLSizeMake(count, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                staging_barrier(linear, encoder);
            }

            // 8. o_proj + moe_up
            if (!m5_encode_q8(linear, p, encoder, &m->o_proj, off_mixed, off_attn_out, off_stop, count, 0.0f) ||
                !m5_encode_q8(linear, p, encoder, &m->moe_up, off_moe_mix, off_routed_out, off_stop, count, 0.0f)) {
                [encoder endEncoding];
                report(error, capacity, @"Mistral 5 MTP o_proj/moe_up must be packed");
                return false;
            }
            staging_barrier(linear, encoder);

            // 9. x += attn_out
            {
                M5AddShape as = {(uint32_t)hidden, (uint32_t)count, 0u, 0u};
                [encoder setComputePipelineState:p->add_residual];
                [encoder setBytes:&as length:sizeof(as) atIndex:0];
                [encoder setBuffer:linear->staging offset:off_x atIndex:1];
                [encoder setBuffer:linear->staging offset:off_attn_out atIndex:2];
                [encoder setBuffer:linear->staging offset:off_routed_out atIndex:3];
                [encoder setBuffer:linear->staging offset:off_invalid atIndex:4];
                [encoder setBuffer:linear->staging offset:off_stop atIndex:5];
                size_t total4 = count * (hidden / 4u);
                [encoder dispatchThreads:MTLSizeMake(total4, 1, 1)
                   threadsPerThreadgroup:MTLSizeMake(MIN((size_t)256, total4), 1, 1)];
                staging_barrier(linear, encoder);
            }

            // 10. post_attention_layernorm -> shared_w1 -> shared_w2
            {
                M5RmsShape rp = {(uint32_t)hidden, (uint32_t)count, m->post_norm_off, m->eps};
                [encoder setComputePipelineState:p->rms_norm_out];
                [encoder setBytes:&rp length:sizeof(rp) atIndex:0];
                [encoder setBuffer:linear->staging offset:off_x atIndex:1];
                [encoder setBuffer:auxBuf offset:0 atIndex:2];
                [encoder setBuffer:linear->staging offset:off_ffn_in atIndex:3];
                [encoder setBuffer:linear->staging offset:off_invalid atIndex:4];
                [encoder setBuffer:linear->staging offset:off_stop atIndex:5];
                [encoder dispatchThreadgroups:MTLSizeMake(count, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                staging_barrier(linear, encoder);
            }
            if (!m5_encode_q8(linear, p, encoder, &m->shared_w1, off_ffn_in, off_dense_h, off_stop, count, m->clamp_scale)) {
                [encoder endEncoding];
                report(error, capacity, @"Mistral 5 MTP shared_experts.w1 must be packed");
                return false;
            }
            staging_barrier(linear, encoder);
            if (!m5_encode_q8(linear, p, encoder, &m->shared_w2, off_dense_h, off_ffn_out, off_stop, count, 0.0f)) {
                [encoder endEncoding];
                report(error, capacity, @"Mistral 5 MTP shared_experts.w2 must be packed");
                return false;
            }
            staging_barrier(linear, encoder);

            // 11. x += ffn_out + routed_out -> h_out = rms_norm(x, mtp.norm) -> greedy lm_head
            {
                M5AddShape as = {(uint32_t)hidden, (uint32_t)count, 1u, 0u};
                [encoder setComputePipelineState:p->add_residual];
                [encoder setBytes:&as length:sizeof(as) atIndex:0];
                [encoder setBuffer:linear->staging offset:off_x atIndex:1];
                [encoder setBuffer:linear->staging offset:off_ffn_out atIndex:2];
                [encoder setBuffer:linear->staging offset:off_routed_out atIndex:3];
                [encoder setBuffer:linear->staging offset:off_invalid atIndex:4];
                [encoder setBuffer:linear->staging offset:off_stop atIndex:5];
                size_t total4 = count * (hidden / 4u);
                [encoder dispatchThreads:MTLSizeMake(total4, 1, 1)
                   threadsPerThreadgroup:MTLSizeMake(MIN((size_t)256, total4), 1, 1)];
                staging_barrier(linear, encoder);
            }
            {
                M5RmsShape ro = {(uint32_t)hidden, (uint32_t)count, m->out_norm_off, m->eps};
                [encoder setComputePipelineState:p->rms_norm_out];
                [encoder setBytes:&ro length:sizeof(ro) atIndex:0];
                [encoder setBuffer:linear->staging offset:off_x atIndex:1];
                [encoder setBuffer:auxBuf offset:0 atIndex:2];
                [encoder setBuffer:linear->staging offset:off_hout atIndex:3];
                [encoder setBuffer:linear->staging offset:off_invalid atIndex:4];
                [encoder setBuffer:linear->staging offset:off_stop atIndex:5];
                [encoder dispatchThreadgroups:MTLSizeMake(count, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                staging_barrier(linear, encoder);
            }
            size_t last_h_off = off_hout + (count - 1u) * hidden * sizeof(float);
            if (q2_head) {
                M5Q2Shape qs = {(uint32_t)vocab, (uint32_t)hidden, (uint32_t)cand_count, 0u};
                [encoder setComputePipelineState:p->q2_lm_head_topk];
                [encoder setBytes:&qs length:sizeof(qs) atIndex:0];
                [encoder setBuffer:linear->staging offset:last_h_off atIndex:1];
                [encoder setBuffer:q2_head offset:0 atIndex:2];
                [encoder setBuffer:q2_head offset:w2_bytes atIndex:3];
                [encoder setBuffer:q2_head offset:w2_bytes + p2_bytes atIndex:4];
                [encoder setBuffer:linear->staging offset:off_cands atIndex:5];
                [encoder setBuffer:linear->staging offset:off_stop atIndex:6];
                [encoder dispatchThreadgroups:MTLSizeMake(cand_count, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                staging_barrier(linear, encoder);

                if (m->lm_head.layout.quant_fmt != 0u) {
                    M5Q2QuantShape qqs = {(uint32_t)vocab, (uint32_t)hidden, (uint32_t)cand_count,
                                          m->lm_head.layout.quant_fmt - 1u, m->lm_head.layout.tensor_scale, 0u, 0u, 0u};
                    [encoder setComputePipelineState:p->quant_rescore_tiles];
                    [encoder setBytes:&qqs length:sizeof(qqs) atIndex:0];
                } else {
                    [encoder setComputePipelineState:p->q8_rescore_tiles];
                    [encoder setBytes:&qs length:sizeof(qs) atIndex:0];
                }
                [encoder setBuffer:linear->staging offset:last_h_off atIndex:1];
                [encoder setBuffer:wb8 offset:w8_off atIndex:2];
                [encoder setBuffer:wb8 offset:s8_off atIndex:3];
                [encoder setBuffer:wb8 offset:b8_off atIndex:4];
                [encoder setBuffer:linear->staging offset:off_cands atIndex:5];
                [encoder setBuffer:linear->staging offset:off_winners atIndex:6];
                [encoder setBuffer:linear->staging offset:off_stop atIndex:7];
                [encoder dispatchThreadgroups:MTLSizeMake(vocab_tiles, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else {
                if (!m5_encode_q8(linear, p, encoder, &m->lm_head, last_h_off, off_logits, off_stop, 1u, 0.0f)) {
                    [encoder endEncoding];
                    report(error, capacity, @"Mistral 5 MTP lm_head must be packed");
                    return false;
                }
                staging_barrier(linear, encoder);
                uint32_t vocab_u32 = (uint32_t)vocab;
                [encoder setComputePipelineState:p->greedy_tiles];
                [encoder setBuffer:linear->staging offset:off_logits atIndex:0];
                [encoder setBuffer:linear->staging offset:off_winners atIndex:1];
                [encoder setBytes:&vocab_u32 length:sizeof(vocab_u32) atIndex:2];
                [encoder setBuffer:linear->staging offset:off_stop atIndex:3];
                [encoder dispatchThreadgroups:MTLSizeMake(vocab_tiles, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(SimdWidth, 1, 1)];
            }
            staging_barrier(linear, encoder);

            // 12. GPU bridge: reduce winners -> draft_ids[step] + embed_tokens lookup + h_out -> h_in!
            {
                M5MtpBridgeShape bs = {
                    (uint32_t)vocab, (uint32_t)vocab_tiles, (uint32_t)hidden,
                    (uint32_t)step, (step + 1u < num_steps) ? 1u : 0u,
                    (uint32_t)m->embed_w_off, (uint32_t)m->embed_s_off, (uint32_t)m->embed_b_off
                };
                [encoder setComputePipelineState:p->mtp_reduce_embed_q8];
                [encoder setBytes:&bs length:sizeof(bs) atIndex:0];
                [encoder setBuffer:linear->staging offset:off_winners atIndex:1];
                [encoder setBuffer:embW offset:0 atIndex:2];
                [encoder setBuffer:embS offset:0 atIndex:3];
                [encoder setBuffer:embB offset:0 atIndex:4];
                [encoder setBuffer:linear->staging offset:last_h_off atIndex:5];
                [encoder setBuffer:linear->staging offset:off_emb atIndex:6];
                [encoder setBuffer:linear->staging offset:off_hin atIndex:7];
                [encoder setBuffer:linear->staging offset:off_draft_ids atIndex:8];
                [encoder setBuffer:linear->staging offset:off_draft_scores atIndex:9];
                [encoder setBuffer:linear->staging offset:off_invalid atIndex:10];
                [encoder setBuffer:linear->staging offset:off_stop atIndex:11];
                [encoder dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                if (step + 1u < num_steps) {
                    staging_barrier(linear, encoder);
                }
            }
        }

        [encoder endEncoding];
        bool wait_ok = false;
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
        if (use_mtl4) {
            if (@available(macOS 26.0, *)) {
                if (m4->overflow) {
                    report(error, capacity, @"Metal 4 uniform buffer overflow in Mistral 5 MTP chain");
                    return false;
                }
                mtl4_commit_cb(m4, 0, nil);
                wait_ok = mtl4_signal_and_wait(m4, &linear->waits, error, capacity);
            }
        } else
#endif
        {
            wait_ok = complete(linear, command, error, capacity);
        }
        if (!wait_ok) return false;

        id<MTLBuffer> old_kv = (__bridge id<MTLBuffer>)*m->kv_buf;
        if (kv_mem != old_kv) {
            if (old_kv) {
                mtl4_untrack_buffer(old_kv);
                CFRelease(*m->kv_buf);
            }
            *m->kv_buf = (__bridge_retained void *)kv_mem;
        }
        if (has_idx && m->idx_k_buf) {
            id<MTLBuffer> old_ik = (__bridge id<MTLBuffer>)*m->idx_k_buf;
            if (idx_k_mem != old_ik) {
                if (old_ik) {
                    mtl4_untrack_buffer(old_ik);
                    CFRelease(*m->idx_k_buf);
                }
                *m->idx_k_buf = (__bridge_retained void *)idx_k_mem;
            }
        }

        uint32_t stopped = *(const uint32_t *)(storage + off_stop);
        uint32_t inv_bits = *(const uint32_t *)(storage + off_invalid);
        memcpy(step_status_out, storage + off_all_status, num_steps * sizeof(uint32_t));
        memcpy(step_ids_out, storage + off_all_ids, total_slots * sizeof(uint32_t));
        memcpy(draft_tokens_out, storage + off_draft_ids, num_steps * sizeof(uint32_t));
        const uint32_t *scores = (const uint32_t *)(storage + off_draft_scores);

        if (!stopped && inv_bits != 0u) {
            report(error, capacity, @"non-finite value in Mistral 5 MTP chain");
            return false;
        }
        size_t completed = stopped ? (size_t)(stopped - 1u) : num_steps;
        for (size_t i = 0; i < completed; ++i) {
            if (scores[i] == UINT32_MAX || draft_tokens_out[i] >= vocab) {
                report(error, capacity, @"non-finite Mistral 5 MTP chain lm_head logit");
                return false;
            }
        }
        if (stopped > 1u && resume_h_out) {
            memcpy(resume_h_out, storage + off_hin, hidden * sizeof(float));
        }
        return true;
    }
}

typedef struct {
    uint32_t tok_off;
    uint32_t tok_len;
    uint32_t base_pos;
    uint32_t num_steps;
} M5MtpSeqSpan;

typedef struct {
    uint32_t hidden;
    uint32_t count;
    uint32_t rows[8];
} M5GatherShape;

// Multi-sequence fused MTP drafting chain: runs 1..=8 concurrent sequences across
// `max_steps` draft steps in ONE Metal command buffer and ONE wait, sharing all MTP
// weights, deduplicating MXFP4 experts via `m5_moe_group`, and reading the 2-bit
// `lm_head` shadow ONCE per step across up to 4 sequences simultaneously.
bool emlx_mistral5_mtp_chain_batch(void *handle,
                                   const M5MtpDesc *m,
                                   const M5MtpSeqSpan *seqs,
                                   size_t seq_count,
                                   void **seq_kv_bufs,
                                   void **seq_idx_k_bufs,
                                   const float *emb_in,
                                   const float *h_in,
                                   size_t step0_count,
                                   size_t max_steps,
                                   void *const *slabs,
                                   size_t slab_count,
                                   uint32_t *step_status_out,
                                   uint32_t *step_ids_out,
                                   uint32_t *draft_tokens_out,
                                   float *resume_h_out,
                                   char *error,
                                   size_t capacity) {
    @autoreleasepool {
        EmlxLinear *linear = (__bridge EmlxLinear *)handle;
        if (!ensure_staging(linear, error, capacity)) return false;
        EmlxM5State *m5 = m5_ensure_pipelines(linear, error, capacity);
        if (!m5) return false;
        if (!seqs || !seq_count || seq_count > 8 || !seq_kv_bufs ||
            !step0_count || step0_count > 16 || !max_steps || max_steps > 8 ||
            !m->embed_w_buf || !m->embed_s_buf || !m->embed_b_buf) {
            report(error, capacity, @"Invalid Mistral 5 batched MTP chain parameters");
            return false;
        }
        size_t max_pos_end = 0;
        size_t span_sum = 0;
        bool need_step0_gather = false;
        for (size_t s = 0; s < seq_count; ++s) {
            if (!seqs[s].tok_len || !seqs[s].num_steps || seqs[s].num_steps > max_steps ||
                (size_t)seqs[s].tok_off + seqs[s].tok_len > step0_count) {
                report(error, capacity, @"Invalid Mistral 5 batched MTP sequence span");
                return false;
            }
            if (seqs[s].tok_len > 1u || seqs[s].tok_off != (uint32_t)s) need_step0_gather = true;
            span_sum += seqs[s].tok_len;
            size_t end_p = (size_t)seqs[s].base_pos + seqs[s].tok_len + (seqs[s].num_steps - 1u);
            if (end_p > max_pos_end) max_pos_end = end_p;
        }
        if (span_sum != step0_count) {
            report(error, capacity, @"Mistral 5 batched MTP span sum mismatch");
            return false;
        }
        const M5Pipelines *p = &m5->p;
        size_t hidden = m->hidden;
        size_t qkv_stride = ((size_t)m->heads + 2u) * m->dim;
        size_t mixed_stride = (size_t)m->heads * m->dim;
        size_t max_count = MAX(step0_count, seq_count);
        size_t total_tokens = step0_count + (max_steps - 1u) * seq_count;
        size_t total_slots = total_tokens * m->top_k;
        size_t max_step_slots = max_count * m->top_k;
        size_t vocab = m->lm_head.rows;
        if (!vocab || vocab != (size_t)m->embed_vocab) {
            report(error, capacity, @"Mistral 5 batched MTP chain vocab mismatch");
            return false;
        }
        id<MTLBuffer> q2_head = m5_ensure_q2_head(linear, m5, &m->lm_head, error, capacity);
        size_t cand_count = q2_head ? (vocab / 128u) : 0u;
        size_t vocab_tiles = q2_head ? ((cand_count + 7u) / 8u) : ((vocab + 511u) / 512u);
        bool has_idx = (m->has_indexer != 0u);
        bool need_sparse = has_idx && (max_pos_end > m->idx_topk);
        size_t score_stride = ((max_pos_end + 3u) / 4u) * 4u;
        bool use_moe_grp = false;
        bool use_nax_batch = (max_count >= 5u && max_count <= 16u &&
                              p->nax_q8_16x64 != nil && p->cast_f32_to_f16 != nil);

        size_t cursor = 0, limit = linear->staging.length;
        size_t off_stop, off_invalid, off_all_status, off_all_ids;
        size_t off_draft_ids, off_draft_scores;
        size_t off_emb, off_hin, off_cat, off_x, off_attn_in, off_shortcut, off_ffn_in;
        size_t off_qkv, off_mixed, off_attn_out, off_routed_out, off_ffn_out, off_dense_h, off_hout, off_head_h;
        size_t off_moe_logits, off_moe_latent, off_moe_hidden, off_moe_mix, off_moe_sel, off_moe_wt;
        size_t off_moe_grp = 0, off_moe_gcnt = 0, off_moe_slot_out = 0;
        size_t off_idx_qn = 0, off_idx_q = 0, off_idx_k = 0, off_idx_w = 0, off_idx_sc = 0, off_idx_ind = 0;
        size_t off_cands = 0, off_logits = 0, off_winners = 0;
        size_t off_nax_cast0 = SIZE_MAX, off_nax_cast1 = SIZE_MAX;

        bool ok = region(&cursor, 1, sizeof(uint32_t), limit, &off_stop) &&
                  region(&cursor, 1, sizeof(uint32_t), limit, &off_invalid) &&
                  region(&cursor, max_steps, sizeof(uint32_t), limit, &off_all_status) &&
                  region(&cursor, total_slots, sizeof(uint32_t), limit, &off_all_ids) &&
                  region(&cursor, seq_count * max_steps, sizeof(uint32_t), limit, &off_draft_ids) &&
                  region(&cursor, seq_count * max_steps, sizeof(uint32_t), limit, &off_draft_scores) &&
                  region(&cursor, max_count * hidden, sizeof(float), limit, &off_emb) &&
                  region(&cursor, max_count * hidden, sizeof(float), limit, &off_hin) &&
                  region(&cursor, max_count * 2u * hidden, sizeof(float), limit, &off_cat) &&
                  region(&cursor, max_count * hidden, sizeof(float), limit, &off_x) &&
                  region(&cursor, max_count * hidden, sizeof(float), limit, &off_attn_in) &&
                  region(&cursor, max_count * hidden, sizeof(float), limit, &off_shortcut) &&
                  region(&cursor, max_count * hidden, sizeof(float), limit, &off_ffn_in) &&
                  region(&cursor, max_count * qkv_stride, sizeof(float), limit, &off_qkv) &&
                  region(&cursor, max_count * mixed_stride, sizeof(float), limit, &off_mixed) &&
                  region(&cursor, max_count * hidden, sizeof(float), limit, &off_attn_out) &&
                  region(&cursor, max_count * hidden, sizeof(float), limit, &off_routed_out) &&
                  region(&cursor, max_count * hidden, sizeof(float), limit, &off_ffn_out) &&
                  region(&cursor, max_count * m->moe_inter, sizeof(float), limit, &off_dense_h) &&
                  region(&cursor, max_count * hidden, sizeof(float), limit, &off_hout) &&
                  region(&cursor, seq_count * hidden, sizeof(float), limit, &off_head_h) &&
                  region(&cursor, max_count * m->experts, sizeof(float), limit, &off_moe_logits) &&
                  region(&cursor, max_count * m->latent, sizeof(float), limit, &off_moe_latent) &&
                  region(&cursor, max_step_slots * m->moe_inter, sizeof(float), limit, &off_moe_hidden) &&
                  region(&cursor, max_count * m->latent, sizeof(float), limit, &off_moe_mix) &&
                  region(&cursor, max_step_slots, 2 * sizeof(uint64_t), limit, &off_moe_sel) &&
                  region(&cursor, max_step_slots, sizeof(float), limit, &off_moe_wt);
        if (ok && use_moe_grp) {
            ok = region(&cursor, max_step_slots, 40u, limit, &off_moe_grp) &&
                 region(&cursor, 1, sizeof(uint32_t), limit, &off_moe_gcnt) &&
                 region(&cursor, max_step_slots * m->latent, sizeof(float), limit, &off_moe_slot_out);
        }
        if (ok && has_idx) {
            ok = region(&cursor, max_count * m->idx_dim, sizeof(float), limit, &off_idx_k);
        }
        if (ok && need_sparse) {
            ok = region(&cursor, max_count * hidden, sizeof(float), limit, &off_idx_qn) &&
                 region(&cursor, max_count * m->idx_heads * m->idx_dim, sizeof(float), limit, &off_idx_q) &&
                 region(&cursor, max_count * m->idx_heads, sizeof(float), limit, &off_idx_w) &&
                 region(&cursor, max_count * score_stride, sizeof(float), limit, &off_idx_sc) &&
                 region(&cursor, max_count * m->idx_topk, sizeof(uint32_t), limit, &off_idx_ind);
        }
        if (ok) {
            if (q2_head) {
                ok = region(&cursor, seq_count * cand_count, sizeof(uint32_t), limit, &off_cands) &&
                     region(&cursor, seq_count * vocab_tiles, 2 * sizeof(uint32_t), limit, &off_winners);
            } else {
                ok = region(&cursor, seq_count * vocab, sizeof(float), limit, &off_logits) &&
                     region(&cursor, seq_count * vocab_tiles, 2 * sizeof(uint32_t), limit, &off_winners);
            }
        }
        if (ok && use_nax_batch) {
            size_t cast0_cols = MAX(hidden, MAX(mixed_stride, (size_t)m->moe_inter));
            size_t cast1_cols = MAX(hidden, (size_t)m->latent);
            ok = region(&cursor, max_count * cast0_cols, sizeof(uint16_t), limit, &off_nax_cast0) &&
                 region(&cursor, max_count * cast1_cols, sizeof(uint16_t), limit, &off_nax_cast1);
        }
        if (!ok) {
            report(error, capacity, @"Mistral 5 batched MTP chain scratch exceeds staging capacity");
            return false;
        }

        uint8_t *storage = linear->staging.contents;
        *(uint32_t *)(storage + off_stop) = 0u;
        *(uint32_t *)(storage + off_invalid) = 0u;
        memset(storage + off_all_status, 0, max_steps * sizeof(uint32_t));
        memset(storage + off_draft_ids, 0, seq_count * max_steps * sizeof(uint32_t));
        memset(storage + off_draft_scores, 0, seq_count * max_steps * sizeof(uint32_t));
        memcpy(storage + off_emb, emb_in, step0_count * hidden * sizeof(float));
        memcpy(storage + off_hin, h_in, step0_count * hidden * sizeof(float));

        size_t kv_elem_bytes = m->kv_fp16 ? sizeof(uint16_t) : sizeof(float);
        id<MTLBuffer> kv_mems[8] = {nil};
        id<MTLBuffer> idx_k_mems[8] = {nil};
        bool use_mtl4 = false;
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
        EmlxMtl4State *m4 = nil;
        if (@available(macOS 26.0, *)) {
            m4 = (EmlxMtl4State *)linear->mtl4;
            if (m4) use_mtl4 = true;
        }
#endif
        id<MTLCommandBuffer> command = use_mtl4 ? nil : sync_command_buffer(linear->queue);
        if (!use_mtl4 && !command) {
            report(error, capacity, @"Could not create Mistral 5 batched MTP chain command buffer");
            return false;
        }
        id<MTLComputeCommandEncoder> encoder = nil;

#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
        if (use_mtl4) {
            if (@available(macOS 26.0, *)) {
                m4->u_cursor = 0;
                m4->overflow = false;
                id<MTL4ComputeCommandEncoder> enc4 = mtl4_begin_cb(m4, 0);
                if (!enc4) {
                    report(error, capacity, @"Could not create Metal 4 batched MTP chain encoder");
                    return false;
                }
                bool did_blit = false;
                for (size_t s = 0; s < seq_count; ++s) {
                    size_t end_p = (size_t)seqs[s].base_pos + seqs[s].tok_len + (seqs[s].num_steps - 1u);
                    size_t mqa_need = end_p * 2u * m->dim * kv_elem_bytes;
                    id<MTLBuffer> old_kv = (__bridge id<MTLBuffer>)seq_kv_bufs[s];
                    kv_mems[s] = m5_ensure_state_mtl4(linear, m4, enc4, &did_blit, old_kv, mqa_need, true);
                    if (!kv_mems[s]) {
                        [enc4 endEncoding];
                        report(error, capacity, @"Could not allocate Mistral 5 batched MTP KV buffer");
                        return false;
                    }
                    if (has_idx && seq_idx_k_bufs) {
                        size_t idx_k_need = end_p * m->idx_dim * kv_elem_bytes;
                        id<MTLBuffer> old_ik = (__bridge id<MTLBuffer>)seq_idx_k_bufs[s];
                        idx_k_mems[s] = m5_ensure_state_mtl4(linear, m4, enc4, &did_blit, old_ik, idx_k_need, true);
                        if (!idx_k_mems[s]) {
                            [enc4 endEncoding];
                            report(error, capacity, @"Could not allocate Mistral 5 batched MTP indexer buffer");
                            return false;
                        }
                    }
                }
                if (did_blit) {
                    [enc4 barrierAfterEncoderStages:MTLStageBlit
                                beforeEncoderStages:MTLStageDispatch
                                  visibilityOptions:MTL4VisibilityOptionDevice];
                }
                encoder = (id<MTLComputeCommandEncoder>)(id)m4->enc_adapter;
            }
        } else
#endif
        {
            id<MTLBlitCommandEncoder> blit = nil;
            for (size_t s = 0; s < seq_count; ++s) {
                size_t end_p = (size_t)seqs[s].base_pos + seqs[s].tok_len + (seqs[s].num_steps - 1u);
                size_t mqa_need = end_p * 2u * m->dim * kv_elem_bytes;
                id<MTLBuffer> old_kv = (__bridge id<MTLBuffer>)seq_kv_bufs[s];
                kv_mems[s] = m5_ensure_state_mtl3(linear, command, &blit, old_kv, mqa_need, true);
                if (!kv_mems[s]) {
                    if (blit) [blit endEncoding];
                    report(error, capacity, @"Could not allocate Mistral 5 batched MTP KV buffer");
                    return false;
                }
                if (has_idx && seq_idx_k_bufs) {
                    size_t idx_k_need = end_p * m->idx_dim * kv_elem_bytes;
                    id<MTLBuffer> old_ik = (__bridge id<MTLBuffer>)seq_idx_k_bufs[s];
                    idx_k_mems[s] = m5_ensure_state_mtl3(linear, command, &blit, old_ik, idx_k_need, true);
                    if (!idx_k_mems[s]) {
                        if (blit) [blit endEncoding];
                        report(error, capacity, @"Could not allocate Mistral 5 batched MTP indexer buffer");
                        return false;
                    }
                }
            }
            if (blit) [blit endEncoding];
            encoder = [command computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            if (!encoder) {
                report(error, capacity, @"Could not create Mistral 5 batched MTP compute encoder");
                return false;
            }
        }

        if (slab_count && slabs) {
            use_void_resources(encoder, slabs, slab_count);
        }
        id<MTLBuffer> auxBuf = (__bridge id<MTLBuffer>)m->aux_buf;
        id<MTLBuffer> tblBuf = (__bridge id<MTLBuffer>)m->expert_table_buf;
        id<MTLBuffer> embW = (__bridge id<MTLBuffer>)m->embed_w_buf;
        id<MTLBuffer> embS = (__bridge id<MTLBuffer>)m->embed_s_buf;
        id<MTLBuffer> embB = (__bridge id<MTLBuffer>)m->embed_b_buf;
        id<MTLBuffer> wb8 = nil;
        size_t w8_off = 0, s8_off = 0, b8_off = 0;
        if (q2_head && !m5_bind_head_rescore(&m->lm_head, &wb8, &w8_off, &s8_off, &b8_off)) {
            [encoder endEncoding];
            report(error, capacity, @"Mistral 5 batched MTP lm_head must be packed");
            return false;
        }
        size_t w2_bytes = q2_head ? (vocab * (hidden >> 4) * sizeof(uint32_t)) : 0u;
        size_t p2_bytes = q2_head ? (vocab * (hidden >> 6) * sizeof(uint16_t)) : 0u;
        bool has_shortcut = (m->shortcut_norm_off != UINT32_MAX);

        for (size_t step = 0; step < max_steps; ++step) {
            size_t count = (step == 0) ? step0_count : seq_count;
            size_t slots = count * m->top_k;
            size_t st_off = off_all_status + step * sizeof(uint32_t);
            size_t ids_off = off_all_ids + (step == 0 ? 0u : (step0_count + (step - 1u) * seq_count) * m->top_k) * sizeof(uint32_t);
            bool step_moe_grp = use_moe_grp && (count > 1u);
            bool step_sparse = false;
            if (has_idx) {
                for (size_t s = 0; s < seq_count; ++s) {
                    if (step >= seqs[s].num_steps) continue;
                    size_t sb = (step == 0) ? seqs[s].base_pos : (seqs[s].base_pos + seqs[s].tok_len + step - 1u);
                    size_t sl = (step == 0) ? seqs[s].tok_len : 1u;
                    if (sb + sl > m->idx_topk) { step_sparse = true; break; }
                }
            }

            // 1. Fuse concat([rms_norm(emb, norm_e), rms_norm(h_in, norm_h)]) -> cat [count, 2*H]
            {
                M5MtpFuseShape fs = {(uint32_t)hidden, (uint32_t)count, m->norm_e_off, m->norm_h_off, m->eps};
                [encoder setComputePipelineState:p->mtp_fuse_cat];
                [encoder setBytes:&fs length:sizeof(fs) atIndex:0];
                [encoder setBuffer:linear->staging offset:off_emb atIndex:1];
                [encoder setBuffer:linear->staging offset:off_hin atIndex:2];
                [encoder setBuffer:auxBuf offset:0 atIndex:3];
                [encoder setBuffer:linear->staging offset:off_cat atIndex:4];
                [encoder setBuffer:linear->staging offset:off_invalid atIndex:5];
                [encoder setBuffer:linear->staging offset:off_stop atIndex:6];
                [encoder dispatchThreadgroups:MTLSizeMake(count, 2, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                staging_barrier(linear, encoder);
            }

            // 2. eagle_linear(cat) -> x [count, H]
            if (!m5_encode_bf16(linear, p, encoder, &m->eagle_linear, off_cat, off_x, off_stop, count)) {
                [encoder endEncoding];
                report(error, capacity, @"Mistral 5 batched MTP eagle_linear must be packed");
                return false;
            }
            staging_barrier(linear, encoder);

            // 3. Compute attn_in (+ shortcut if shortcut_moe)
            {
                M5RmsShape r_in = {(uint32_t)hidden, (uint32_t)count, m->input_norm_off, m->eps};
                [encoder setComputePipelineState:p->rms_norm_out];
                [encoder setBytes:&r_in length:sizeof(r_in) atIndex:0];
                [encoder setBuffer:linear->staging offset:off_x atIndex:1];
                [encoder setBuffer:auxBuf offset:0 atIndex:2];
                [encoder setBuffer:linear->staging offset:off_attn_in atIndex:3];
                [encoder setBuffer:linear->staging offset:off_invalid atIndex:4];
                [encoder setBuffer:linear->staging offset:off_stop atIndex:5];
                [encoder dispatchThreadgroups:MTLSizeMake(count, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                if (has_shortcut) {
                    M5RmsShape r_sc = {(uint32_t)hidden, (uint32_t)count, m->shortcut_norm_off, m->eps};
                    [encoder setBytes:&r_sc length:sizeof(r_sc) atIndex:0];
                    [encoder setBuffer:linear->staging offset:off_shortcut atIndex:3];
                    [encoder dispatchThreadgroups:MTLSizeMake(count, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                staging_barrier(linear, encoder);
            }

            M5MoeShape ms = {m->experts, m->top_k, m->latent, m->moe_inter,
                             (uint32_t)count, m->router_bias_off, (uint32_t)(step + 1u), 0u,
                             m->routed_scale, m->clamp_scale};
            // 4. Route MXFP4 MoE BEFORE KV mutates (when shortcut_moe)!
            if (has_shortcut) {
                if (!m5_encode_bf16(linear, p, encoder, &m->moe_gate, off_shortcut, off_moe_logits, off_stop, count) ||
                    !m5_encode_q8(linear, p, encoder, &m->moe_down, off_shortcut, off_moe_latent, off_stop, count, 0.0f)) {
                    [encoder endEncoding];
                    report(error, capacity, @"Mistral 5 batched MTP MoE gate/down must be packed");
                    return false;
                }
                staging_barrier(linear, encoder);

                [encoder setComputePipelineState:p->moe_select];
                [encoder setBytes:&ms length:sizeof(ms) atIndex:0];
                [encoder setBuffer:linear->staging offset:off_moe_logits atIndex:1];
                [encoder setBuffer:auxBuf offset:0 atIndex:2];
                [encoder setBuffer:tblBuf offset:0 atIndex:3];
                [encoder setBuffer:linear->staging offset:ids_off atIndex:4];
                [encoder setBuffer:linear->staging offset:off_moe_wt atIndex:5];
                [encoder setBuffer:linear->staging offset:off_moe_sel atIndex:6];
                [encoder setBuffer:linear->staging offset:st_off atIndex:7];
                [encoder setBuffer:linear->staging offset:off_stop atIndex:8];
                [encoder dispatchThreadgroups:MTLSizeMake(count, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                staging_barrier(linear, encoder);
                if (step_moe_grp) {
                    [encoder setComputePipelineState:p->moe_group];
                    [encoder setBytes:&ms length:sizeof(ms) atIndex:0];
                    [encoder setBuffer:linear->staging offset:ids_off atIndex:1];
                    [encoder setBuffer:linear->staging offset:off_moe_sel atIndex:2];
                    [encoder setBuffer:linear->staging offset:off_moe_grp atIndex:3];
                    [encoder setBuffer:linear->staging offset:off_moe_gcnt atIndex:4];
                    [encoder setBuffer:linear->staging offset:off_stop atIndex:5];
                    [encoder dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(SimdWidth, 1, 1)];
                    staging_barrier(linear, encoder);
                }
            }

            // 5. Concurrently run qkv_proj (+ optional indexer) AND indirect MXFP4 w1+act
            if (!m5_encode_q8_opt_nax(linear, p, encoder, &m->qkv_proj, off_attn_in, off_qkv, off_nax_cast0, off_stop, count, 0.0f)) {
                [encoder endEncoding];
                report(error, capacity, @"Mistral 5 batched MTP qkv_proj must be packed");
                return false;
            }
            if (has_idx) {
                if (!m5_encode_bf16(linear, p, encoder, &m->idx_wk, off_attn_in, off_idx_k, off_stop, count)) {
                    [encoder endEncoding];
                    report(error, capacity, @"Mistral 5 batched MTP indexer.wk must be packed");
                    return false;
                }
                if (step_sparse) {
                    if (!m5_encode_bf16(linear, p, encoder, &m->idx_wproj, off_attn_in, off_idx_w, off_stop, count)) {
                        [encoder endEncoding];
                        report(error, capacity, @"Mistral 5 batched MTP indexer.weights_proj must be packed");
                        return false;
                    }
                    M5IdxShape is_q = {
                        (uint32_t)hidden, m->idx_heads, m->idx_dim, m->idx_topk,
                        0u, (uint32_t)count, m->kv_fp16, (uint32_t)score_stride,
                        m->idx_qnorm_w_off, m->idx_qnorm_b_off, m->idx_knorm_w_off, m->idx_knorm_b_off,
                        m->idx_eps
                    };
                    [encoder setComputePipelineState:p->idx_qnorm];
                    [encoder setBytes:&is_q length:sizeof(is_q) atIndex:0];
                    [encoder setBuffer:linear->staging offset:off_attn_in atIndex:1];
                    [encoder setBuffer:auxBuf offset:0 atIndex:2];
                    [encoder setBuffer:linear->staging offset:off_idx_qn atIndex:3];
                    [encoder setBuffer:linear->staging offset:off_stop atIndex:4];
                    [encoder dispatchThreadgroups:MTLSizeMake(count, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
            }
            if (has_shortcut) {
                id<MTLComputePipelineState> w1p = p->mxfp4_moe_w1_act;
                size_t threads = w1p.maxTotalThreadsPerThreadgroup >= 128 ? 128 : SimdWidth;
                [encoder setComputePipelineState:w1p];
                [encoder setBytes:&ms length:sizeof(ms) atIndex:0];
                [encoder setBuffer:linear->staging offset:off_moe_sel atIndex:1];
                [encoder setBuffer:linear->staging offset:off_moe_latent atIndex:2];
                [encoder setBuffer:linear->staging offset:off_moe_hidden atIndex:3];
                [encoder setBuffer:linear->staging offset:off_stop atIndex:4];
                [encoder dispatchThreads:MTLSizeMake((size_t)(m->moe_inter / 4) * SimdWidth, slots, 1)
                   threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
            }
            staging_barrier(linear, encoder);

            // 6. Per-sequence KV write (+ optional indexer) concurrently with MXFP4 w2
            [encoder setComputePipelineState:p->mqa_write_kv];
            for (size_t s = 0; s < seq_count; ++s) {
                if (step >= seqs[s].num_steps) continue;
                uint32_t s_off = (step == 0) ? seqs[s].tok_off : (uint32_t)s;
                uint32_t s_len = (step == 0) ? seqs[s].tok_len : 1u;
                uint32_t s_base = (step == 0) ? seqs[s].base_pos : (seqs[s].base_pos + seqs[s].tok_len + (uint32_t)(step - 1u));
                M5MqaShape ms_q = {
                    m->heads, m->dim, (uint32_t)qkv_stride,
                    s_base, s_len, s_off, m->kv_fp16, 0u, m->idx_topk
                };
                [encoder setBytes:&ms_q length:sizeof(ms_q) atIndex:0];
                [encoder setBuffer:linear->staging offset:off_qkv atIndex:1];
                [encoder setBuffer:kv_mems[s] offset:0 atIndex:2];
                [encoder setBuffer:linear->staging offset:off_stop atIndex:3];
                size_t kv_n = (size_t)s_len * 2u * m->dim;
                [encoder dispatchThreads:MTLSizeMake(kv_n, 1, 1)
                   threadsPerThreadgroup:MTLSizeMake(MIN((size_t)256, kv_n), 1, 1)];
            }
            if (has_idx) {
                [encoder setComputePipelineState:p->idx_knorm_write];
                for (size_t s = 0; s < seq_count; ++s) {
                    if (step >= seqs[s].num_steps) continue;
                    uint32_t s_off = (step == 0) ? seqs[s].tok_off : (uint32_t)s;
                    uint32_t s_len = (step == 0) ? seqs[s].tok_len : 1u;
                    uint32_t s_base = (step == 0) ? seqs[s].base_pos : (seqs[s].base_pos + seqs[s].tok_len + (uint32_t)(step - 1u));
                    M5IdxShape is_k = {
                        (uint32_t)hidden, m->idx_heads, m->idx_dim, m->idx_topk,
                        s_base, s_len, m->kv_fp16, (uint32_t)score_stride,
                        m->idx_qnorm_w_off, m->idx_qnorm_b_off, m->idx_knorm_w_off, m->idx_knorm_b_off,
                        m->idx_eps
                    };
                    size_t seq_k_off = off_idx_k + (size_t)s_off * m->idx_dim * sizeof(float);
                    [encoder setBytes:&is_k length:sizeof(is_k) atIndex:0];
                    [encoder setBuffer:linear->staging offset:seq_k_off atIndex:1];
                    [encoder setBuffer:auxBuf offset:0 atIndex:2];
                    [encoder setBuffer:idx_k_mems[s] offset:0 atIndex:3];
                    [encoder setBuffer:linear->staging offset:off_stop atIndex:4];
                    [encoder dispatchThreadgroups:MTLSizeMake(s_len, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(SimdWidth, 1, 1)];
                }
                if (step_sparse) {
                    if (!m5_encode_q8(linear, p, encoder, &m->idx_wq_b, off_idx_qn, off_idx_q, off_stop, count, 0.0f)) {
                        [encoder endEncoding];
                        report(error, capacity, @"Mistral 5 batched MTP indexer.wq_b must be packed");
                        return false;
                    }
                }
            }
            if (has_shortcut) {
                [encoder setComputePipelineState:p->mxfp4_moe_w2_combine];
                [encoder setBytes:&ms length:sizeof(ms) atIndex:0];
                [encoder setBuffer:linear->staging offset:off_moe_sel atIndex:1];
                [encoder setBuffer:linear->staging offset:off_moe_wt atIndex:2];
                [encoder setBuffer:linear->staging offset:off_moe_hidden atIndex:3];
                [encoder setBuffer:linear->staging offset:off_moe_mix atIndex:4];
                [encoder setBuffer:linear->staging offset:off_invalid atIndex:5];
                [encoder setBuffer:linear->staging offset:off_stop atIndex:6];
                [encoder dispatchThreadgroups:MTLSizeMake(m->latent, count, 1)
                        threadsPerThreadgroup:MTLSizeMake((size_t)m->top_k * SimdWidth, 1, 1)];
            }
            staging_barrier(linear, encoder);

            if (has_shortcut && step_moe_grp) {
                [encoder setComputePipelineState:p->moe_reduce];
                [encoder setBytes:&ms length:sizeof(ms) atIndex:0];
                [encoder setBuffer:linear->staging offset:off_moe_slot_out atIndex:1];
                [encoder setBuffer:linear->staging offset:off_moe_wt atIndex:2];
                [encoder setBuffer:linear->staging offset:off_moe_mix atIndex:3];
                [encoder setBuffer:linear->staging offset:off_invalid atIndex:4];
                [encoder setBuffer:linear->staging offset:off_stop atIndex:5];
                [encoder dispatchThreads:MTLSizeMake(m->latent, count, 1)
                   threadsPerThreadgroup:MTLSizeMake(MIN((size_t)256, (size_t)m->latent), 1, 1)];
                staging_barrier(linear, encoder);
            }

            if (step_sparse) {
                [encoder setComputePipelineState:p->idx_score];
                for (size_t s = 0; s < seq_count; ++s) {
                    if (step >= seqs[s].num_steps) continue;
                    uint32_t s_off = (step == 0) ? seqs[s].tok_off : (uint32_t)s;
                    uint32_t s_len = (step == 0) ? seqs[s].tok_len : 1u;
                    uint32_t s_base = (step == 0) ? seqs[s].base_pos : (seqs[s].base_pos + seqs[s].tok_len + (uint32_t)(step - 1u));
                    if ((size_t)s_base + s_len <= m->idx_topk) continue;
                    M5IdxShape is_s = {
                        (uint32_t)hidden, m->idx_heads, m->idx_dim, m->idx_topk,
                        s_base, s_len, m->kv_fp16, (uint32_t)score_stride,
                        m->idx_qnorm_w_off, m->idx_qnorm_b_off, m->idx_knorm_w_off, m->idx_knorm_b_off,
                        m->idx_eps
                    };
                    size_t q_off = off_idx_q + (size_t)s_off * m->idx_heads * m->idx_dim * sizeof(float);
                    size_t w_off = off_idx_w + (size_t)s_off * m->idx_heads * sizeof(float);
                    size_t sc_off = off_idx_sc + (size_t)s_off * score_stride * sizeof(float);
                    [encoder setBytes:&is_s length:sizeof(is_s) atIndex:0];
                    [encoder setBuffer:linear->staging offset:q_off atIndex:1];
                    [encoder setBuffer:linear->staging offset:w_off atIndex:2];
                    [encoder setBuffer:idx_k_mems[s] offset:0 atIndex:3];
                    [encoder setBuffer:linear->staging offset:sc_off atIndex:4];
                    [encoder setBuffer:linear->staging offset:off_stop atIndex:5];
                    [encoder dispatchThreadgroups:MTLSizeMake(score_stride / 4u, s_len, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
                staging_barrier(linear, encoder);

                [encoder setComputePipelineState:p->idx_topk];
                for (size_t s = 0; s < seq_count; ++s) {
                    if (step >= seqs[s].num_steps) continue;
                    uint32_t s_off = (step == 0) ? seqs[s].tok_off : (uint32_t)s;
                    uint32_t s_len = (step == 0) ? seqs[s].tok_len : 1u;
                    uint32_t s_base = (step == 0) ? seqs[s].base_pos : (seqs[s].base_pos + seqs[s].tok_len + (uint32_t)(step - 1u));
                    if ((size_t)s_base + s_len <= m->idx_topk) continue;
                    M5IdxShape is_s = {
                        (uint32_t)hidden, m->idx_heads, m->idx_dim, m->idx_topk,
                        s_base, s_len, m->kv_fp16, (uint32_t)score_stride,
                        m->idx_qnorm_w_off, m->idx_qnorm_b_off, m->idx_knorm_w_off, m->idx_knorm_b_off,
                        m->idx_eps
                    };
                    size_t sc_off = off_idx_sc + (size_t)s_off * score_stride * sizeof(float);
                    size_t ind_off = off_idx_ind + (size_t)s_off * m->idx_topk * sizeof(uint32_t);
                    [encoder setBytes:&is_s length:sizeof(is_s) atIndex:0];
                    [encoder setBuffer:linear->staging offset:sc_off atIndex:1];
                    [encoder setBuffer:linear->staging offset:ind_off atIndex:2];
                    [encoder setBuffer:linear->staging offset:off_stop atIndex:3];
                    [encoder dispatchThreadgroups:MTLSizeMake(s_len, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                staging_barrier(linear, encoder);
            }

            // 7. Per-sequence MQA FlashAttention (+ routed_expert_norm if shortcut_moe)
            [encoder setComputePipelineState:p->mqa_flash];
            for (size_t s = 0; s < seq_count; ++s) {
                if (step >= seqs[s].num_steps) continue;
                uint32_t s_off = (step == 0) ? seqs[s].tok_off : (uint32_t)s;
                uint32_t s_len = (step == 0) ? seqs[s].tok_len : 1u;
                uint32_t s_base = (step == 0) ? seqs[s].base_pos : (seqs[s].base_pos + seqs[s].tok_len + (uint32_t)(step - 1u));
                bool seq_sparse = step_sparse && ((size_t)s_base + s_len > m->idx_topk);
                M5MqaShape ms_q = {
                    m->heads, m->dim, (uint32_t)qkv_stride,
                    s_base, s_len, s_off, m->kv_fp16, seq_sparse ? 1u : 0u, m->idx_topk
                };
                size_t ind_off = seq_sparse
                    ? (off_idx_ind + (size_t)s_off * m->idx_topk * sizeof(uint32_t))
                    : off_stop;
                [encoder setBytes:&ms_q length:sizeof(ms_q) atIndex:0];
                [encoder setBuffer:linear->staging offset:off_qkv atIndex:1];
                [encoder setBuffer:kv_mems[s] offset:0 atIndex:2];
                [encoder setBuffer:linear->staging offset:off_mixed atIndex:3];
                [encoder setBuffer:linear->staging offset:ind_off atIndex:4];
                [encoder setBuffer:linear->staging offset:off_invalid atIndex:5];
                [encoder setBuffer:linear->staging offset:off_stop atIndex:6];
                [encoder dispatchThreadgroups:MTLSizeMake(m->heads, s_len, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            if (has_shortcut) {
                M5RmsShape rs = {m->latent, (uint32_t)count, m->routed_norm_off, m->eps};
                [encoder setComputePipelineState:p->rms_norm];
                [encoder setBytes:&rs length:sizeof(rs) atIndex:0];
                [encoder setBuffer:linear->staging offset:off_moe_mix atIndex:1];
                [encoder setBuffer:auxBuf offset:0 atIndex:2];
                [encoder setBuffer:linear->staging offset:off_invalid atIndex:3];
                [encoder setBuffer:linear->staging offset:off_stop atIndex:4];
                [encoder dispatchThreadgroups:MTLSizeMake(count, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            staging_barrier(linear, encoder);

            // 8. o_proj (+ moe_up if shortcut_moe)
            {
                bool o_nax = (off_nax_cast0 != SIZE_MAX) && m5_can_use_nax_q8(p, &m->o_proj, count, 0.0f);
                bool u_nax = has_shortcut && (off_nax_cast1 != SIZE_MAX) && m5_can_use_nax_q8(p, &m->moe_up, count, 0.0f);
                if (o_nax || u_nax) {
                    if (o_nax) m5_encode_cast_f16(linear, p, encoder, off_mixed, off_nax_cast0, count * (size_t)m->o_proj.layout.cols);
                    if (u_nax) m5_encode_cast_f16(linear, p, encoder, off_moe_mix, off_nax_cast1, count * (size_t)m->moe_up.layout.cols);
                    staging_barrier(linear, encoder);
                }
                bool o_ok = o_nax
                    ? m5_encode_q8_nax_ready(linear, p, encoder, &m->o_proj, off_nax_cast0, off_attn_out, count)
                    : m5_encode_q8(linear, p, encoder, &m->o_proj, off_mixed, off_attn_out, off_stop, count, 0.0f);
                bool u_ok = !has_shortcut || (u_nax
                    ? m5_encode_q8_nax_ready(linear, p, encoder, &m->moe_up, off_nax_cast1, off_routed_out, count)
                    : m5_encode_q8(linear, p, encoder, &m->moe_up, off_moe_mix, off_routed_out, off_stop, count, 0.0f));
                if (!o_ok || !u_ok) {
                    [encoder endEncoding];
                    report(error, capacity, @"Mistral 5 batched MTP o_proj/moe_up must be packed");
                    return false;
                }
            }
            staging_barrier(linear, encoder);

            // 9. x += attn_out
            {
                M5AddShape as = {(uint32_t)hidden, (uint32_t)count, 0u, 0u};
                [encoder setComputePipelineState:p->add_residual];
                [encoder setBytes:&as length:sizeof(as) atIndex:0];
                [encoder setBuffer:linear->staging offset:off_x atIndex:1];
                [encoder setBuffer:linear->staging offset:off_attn_out atIndex:2];
                [encoder setBuffer:linear->staging offset:off_routed_out atIndex:3];
                [encoder setBuffer:linear->staging offset:off_invalid atIndex:4];
                [encoder setBuffer:linear->staging offset:off_stop atIndex:5];
                size_t total4 = count * (hidden / 4u);
                [encoder dispatchThreads:MTLSizeMake(total4, 1, 1)
                   threadsPerThreadgroup:MTLSizeMake(MIN((size_t)256, total4), 1, 1)];
                staging_barrier(linear, encoder);
            }

            // 10. post_attention_layernorm -> shared_experts (+ sequential routed MoE if !has_shortcut)
            {
                M5RmsShape rp = {(uint32_t)hidden, (uint32_t)count, m->post_norm_off, m->eps};
                [encoder setComputePipelineState:p->rms_norm_out];
                [encoder setBytes:&rp length:sizeof(rp) atIndex:0];
                [encoder setBuffer:linear->staging offset:off_x atIndex:1];
                [encoder setBuffer:auxBuf offset:0 atIndex:2];
                [encoder setBuffer:linear->staging offset:off_ffn_in atIndex:3];
                [encoder setBuffer:linear->staging offset:off_invalid atIndex:4];
                [encoder setBuffer:linear->staging offset:off_stop atIndex:5];
                [encoder dispatchThreadgroups:MTLSizeMake(count, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                staging_barrier(linear, encoder);
            }
            if (!has_shortcut) {
                if (!m5_encode_bf16(linear, p, encoder, &m->moe_gate, off_ffn_in, off_moe_logits, off_stop, count) ||
                    !m5_encode_q8(linear, p, encoder, &m->moe_down, off_ffn_in, off_moe_latent, off_stop, count, 0.0f) ||
                    !m5_encode_q8_opt_nax(linear, p, encoder, &m->shared_w1, off_ffn_in, off_dense_h, off_nax_cast0, off_stop, count, m->clamp_scale)) {
                    [encoder endEncoding];
                    report(error, capacity, @"Mistral 5 batched MTP sequential MoE/shared must be packed");
                    return false;
                }
                staging_barrier(linear, encoder);
                [encoder setComputePipelineState:p->moe_select];
                [encoder setBytes:&ms length:sizeof(ms) atIndex:0];
                [encoder setBuffer:linear->staging offset:off_moe_logits atIndex:1];
                [encoder setBuffer:auxBuf offset:0 atIndex:2];
                [encoder setBuffer:tblBuf offset:0 atIndex:3];
                [encoder setBuffer:linear->staging offset:ids_off atIndex:4];
                [encoder setBuffer:linear->staging offset:off_moe_wt atIndex:5];
                [encoder setBuffer:linear->staging offset:off_moe_sel atIndex:6];
                [encoder setBuffer:linear->staging offset:st_off atIndex:7];
                [encoder setBuffer:linear->staging offset:off_stop atIndex:8];
                [encoder dispatchThreadgroups:MTLSizeMake(count, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                if (!m5_encode_q8_opt_nax(linear, p, encoder, &m->shared_w2, off_dense_h, off_ffn_out, off_nax_cast0, off_stop, count, 0.0f)) {
                    [encoder endEncoding];
                    report(error, capacity, @"Mistral 5 batched MTP shared_experts.w2 must be packed");
                    return false;
                }
                staging_barrier(linear, encoder);
                if (step_moe_grp) {
                    [encoder setComputePipelineState:p->moe_group];
                    [encoder setBytes:&ms length:sizeof(ms) atIndex:0];
                    [encoder setBuffer:linear->staging offset:ids_off atIndex:1];
                    [encoder setBuffer:linear->staging offset:off_moe_sel atIndex:2];
                    [encoder setBuffer:linear->staging offset:off_moe_grp atIndex:3];
                    [encoder setBuffer:linear->staging offset:off_moe_gcnt atIndex:4];
                    [encoder setBuffer:linear->staging offset:off_stop atIndex:5];
                    [encoder dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(SimdWidth, 1, 1)];
                    staging_barrier(linear, encoder);
                }
                {
                    id<MTLComputePipelineState> w1p = p->mxfp4_moe_w1_act;
                    size_t threads = w1p.maxTotalThreadsPerThreadgroup >= 128 ? 128 : SimdWidth;
                    [encoder setComputePipelineState:w1p];
                    [encoder setBytes:&ms length:sizeof(ms) atIndex:0];
                    [encoder setBuffer:linear->staging offset:off_moe_sel atIndex:1];
                    [encoder setBuffer:linear->staging offset:off_moe_latent atIndex:2];
                    [encoder setBuffer:linear->staging offset:off_moe_hidden atIndex:3];
                    [encoder setBuffer:linear->staging offset:off_stop atIndex:4];
                    [encoder dispatchThreads:MTLSizeMake((size_t)(m->moe_inter / 4) * SimdWidth, slots, 1)
                       threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
                }
                staging_barrier(linear, encoder);
                {
                    [encoder setComputePipelineState:p->mxfp4_moe_w2_combine];
                    [encoder setBytes:&ms length:sizeof(ms) atIndex:0];
                    [encoder setBuffer:linear->staging offset:off_moe_sel atIndex:1];
                    [encoder setBuffer:linear->staging offset:off_moe_wt atIndex:2];
                    [encoder setBuffer:linear->staging offset:off_moe_hidden atIndex:3];
                    [encoder setBuffer:linear->staging offset:off_moe_mix atIndex:4];
                    [encoder setBuffer:linear->staging offset:off_invalid atIndex:5];
                    [encoder setBuffer:linear->staging offset:off_stop atIndex:6];
                    [encoder dispatchThreadgroups:MTLSizeMake(m->latent, count, 1)
                            threadsPerThreadgroup:MTLSizeMake((size_t)m->top_k * SimdWidth, 1, 1)];
                }
                staging_barrier(linear, encoder);
                {
                    M5RmsShape rs = {m->latent, (uint32_t)count, m->routed_norm_off, m->eps};
                    [encoder setComputePipelineState:p->rms_norm];
                    [encoder setBytes:&rs length:sizeof(rs) atIndex:0];
                    [encoder setBuffer:linear->staging offset:off_moe_mix atIndex:1];
                    [encoder setBuffer:auxBuf offset:0 atIndex:2];
                    [encoder setBuffer:linear->staging offset:off_invalid atIndex:3];
                    [encoder setBuffer:linear->staging offset:off_stop atIndex:4];
                    [encoder dispatchThreadgroups:MTLSizeMake(count, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                staging_barrier(linear, encoder);
                if (!m5_encode_q8_opt_nax(linear, p, encoder, &m->moe_up, off_moe_mix, off_routed_out, off_nax_cast0, off_stop, count, 0.0f)) {
                    [encoder endEncoding];
                    report(error, capacity, @"Mistral 5 batched MTP moe_up must be packed");
                    return false;
                }
                staging_barrier(linear, encoder);
            } else {
                bool w1_nax = (off_nax_cast0 != SIZE_MAX) && m5_can_use_nax_q8(p, &m->shared_w1, count, m->clamp_scale);
                bool w2_nax = (off_nax_cast0 != SIZE_MAX) && m5_can_use_nax_q8(p, &m->shared_w2, count, 0.0f);
                if (w1_nax && w2_nax && m->clamp_scale > 0.0f && p->m5_clamp_f32_to_f16 != nil) {
                    m5_encode_cast_f16(linear, p, encoder, off_ffn_in, off_nax_cast0, count * (size_t)m->shared_w1.layout.cols);
                    staging_barrier(linear, encoder);
                    if (!m5_encode_q8_nax_ready(linear, p, encoder, &m->shared_w1, off_nax_cast0, off_dense_h, count)) {
                        [encoder endEncoding];
                        report(error, capacity, @"Mistral 5 batched MTP shared_experts.w1 must be packed");
                        return false;
                    }
                    staging_barrier(linear, encoder);
                    size_t total = count * m->shared_w1.rows;
                    uint64_t stop_addr = linear->staging.gpuAddress + (uint64_t)off_stop;
                    QuantActPostParams ap = {(uint32_t)total, m->clamp_scale, stop_addr};
                    [encoder setComputePipelineState:p->m5_clamp_f32_to_f16];
                    [encoder setBuffer:linear->staging offset:off_dense_h atIndex:0];
                    [encoder setBuffer:linear->staging offset:off_nax_cast0 atIndex:1];
                    [encoder setBytes:&ap length:sizeof(ap) atIndex:2];
                    [encoder dispatchThreads:MTLSizeMake(total, 1, 1)
                       threadsPerThreadgroup:MTLSizeMake(MIN((size_t)256, total), 1, 1)];
                    staging_barrier(linear, encoder);
                    if (!m5_encode_q8_nax_ready(linear, p, encoder, &m->shared_w2, off_nax_cast0, off_ffn_out, count)) {
                        [encoder endEncoding];
                        report(error, capacity, @"Mistral 5 batched MTP shared_experts.w2 must be packed");
                        return false;
                    }
                } else {
                    if (!m5_encode_q8_opt_nax(linear, p, encoder, &m->shared_w1, off_ffn_in, off_dense_h, off_nax_cast0, off_stop, count, m->clamp_scale)) {
                        [encoder endEncoding];
                        report(error, capacity, @"Mistral 5 batched MTP shared_experts.w1 must be packed");
                        return false;
                    }
                    staging_barrier(linear, encoder);
                    if (!m5_encode_q8_opt_nax(linear, p, encoder, &m->shared_w2, off_dense_h, off_ffn_out, off_nax_cast0, off_stop, count, 0.0f)) {
                        [encoder endEncoding];
                        report(error, capacity, @"Mistral 5 batched MTP shared_experts.w2 must be packed");
                        return false;
                    }
                }
                staging_barrier(linear, encoder);
            }

            // 11. x += ffn_out + routed_out -> h_out = rms_norm(x, mtp.norm) -> batched greedy lm_head
            {
                M5AddShape as = {(uint32_t)hidden, (uint32_t)count, 1u, 0u};
                [encoder setComputePipelineState:p->add_residual];
                [encoder setBytes:&as length:sizeof(as) atIndex:0];
                [encoder setBuffer:linear->staging offset:off_x atIndex:1];
                [encoder setBuffer:linear->staging offset:off_ffn_out atIndex:2];
                [encoder setBuffer:linear->staging offset:off_routed_out atIndex:3];
                [encoder setBuffer:linear->staging offset:off_invalid atIndex:4];
                [encoder setBuffer:linear->staging offset:off_stop atIndex:5];
                size_t total4 = count * (hidden / 4u);
                [encoder dispatchThreads:MTLSizeMake(total4, 1, 1)
                   threadsPerThreadgroup:MTLSizeMake(MIN((size_t)256, total4), 1, 1)];
                staging_barrier(linear, encoder);
            }
            {
                M5RmsShape ro = {(uint32_t)hidden, (uint32_t)count, m->out_norm_off, m->eps};
                [encoder setComputePipelineState:p->rms_norm_out];
                [encoder setBytes:&ro length:sizeof(ro) atIndex:0];
                [encoder setBuffer:linear->staging offset:off_x atIndex:1];
                [encoder setBuffer:auxBuf offset:0 atIndex:2];
                [encoder setBuffer:linear->staging offset:off_hout atIndex:3];
                [encoder setBuffer:linear->staging offset:off_invalid atIndex:4];
                [encoder setBuffer:linear->staging offset:off_stop atIndex:5];
                [encoder dispatchThreadgroups:MTLSizeMake(count, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                staging_barrier(linear, encoder);
            }

            size_t head_h_off = off_hout;
            if (step == 0 && need_step0_gather) {
                M5GatherShape gs = {(uint32_t)hidden, (uint32_t)seq_count, {0}};
                for (size_t s = 0; s < seq_count; ++s) {
                    gs.rows[s] = seqs[s].tok_off + seqs[s].tok_len - 1u;
                }
                [encoder setComputePipelineState:p->gather_rows];
                [encoder setBytes:&gs length:sizeof(gs) atIndex:0];
                [encoder setBuffer:linear->staging offset:off_hout atIndex:1];
                [encoder setBuffer:linear->staging offset:off_head_h atIndex:2];
                [encoder setBuffer:linear->staging offset:off_stop atIndex:3];
                [encoder dispatchThreads:MTLSizeMake(hidden, seq_count, 1)
                   threadsPerThreadgroup:MTLSizeMake(MIN((size_t)256, hidden), 1, 1)];
                staging_barrier(linear, encoder);
                head_h_off = off_head_h;
            }

            if (q2_head) {
                // Read 240 MiB 2-bit lm_head ONCE per up to 4 concurrent sequences!
                M5Q2Shape qs = {(uint32_t)vocab, (uint32_t)hidden, (uint32_t)cand_count, 0u};
                for (size_t done = 0; done < seq_count;) {
                    size_t tile = MIN(seq_count - done, (size_t)4);
                    [encoder setComputePipelineState:p->q2_lm_head_topk_batch[tile - 1]];
                    [encoder setBytes:&qs length:sizeof(qs) atIndex:0];
                    [encoder setBuffer:linear->staging offset:(head_h_off + done * hidden * sizeof(float)) atIndex:1];
                    [encoder setBuffer:q2_head offset:0 atIndex:2];
                    [encoder setBuffer:q2_head offset:w2_bytes atIndex:3];
                    [encoder setBuffer:q2_head offset:w2_bytes + p2_bytes atIndex:4];
                    [encoder setBuffer:linear->staging offset:(off_cands + done * cand_count * sizeof(uint32_t)) atIndex:5];
                    [encoder setBuffer:linear->staging offset:off_stop atIndex:6];
                    [encoder dispatchThreadgroups:MTLSizeMake(cand_count, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    done += tile;
                }
                staging_barrier(linear, encoder);

                for (size_t s = 0; s < seq_count; ++s) {
                    if (step >= seqs[s].num_steps) continue;
                    if (m->lm_head.layout.quant_fmt != 0u) {
                        M5Q2QuantShape qqs = {(uint32_t)vocab, (uint32_t)hidden, (uint32_t)cand_count,
                                              m->lm_head.layout.quant_fmt - 1u, m->lm_head.layout.tensor_scale, 0u, 0u, 0u};
                        [encoder setComputePipelineState:p->quant_rescore_tiles];
                        [encoder setBytes:&qqs length:sizeof(qqs) atIndex:0];
                    } else {
                        [encoder setComputePipelineState:p->q8_rescore_tiles];
                        [encoder setBytes:&qs length:sizeof(qs) atIndex:0];
                    }
                    [encoder setBuffer:linear->staging offset:(head_h_off + s * hidden * sizeof(float)) atIndex:1];
                    [encoder setBuffer:wb8 offset:w8_off atIndex:2];
                    [encoder setBuffer:wb8 offset:s8_off atIndex:3];
                    [encoder setBuffer:wb8 offset:b8_off atIndex:4];
                    [encoder setBuffer:linear->staging offset:(off_cands + s * cand_count * sizeof(uint32_t)) atIndex:5];
                    [encoder setBuffer:linear->staging offset:(off_winners + s * vocab_tiles * 2u * sizeof(uint32_t)) atIndex:6];
                    [encoder setBuffer:linear->staging offset:off_stop atIndex:7];
                    [encoder dispatchThreadgroups:MTLSizeMake(vocab_tiles, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
            } else {
                if (!m5_encode_q8_opt_nax(linear, p, encoder, &m->lm_head, head_h_off, off_logits, off_nax_cast0, off_stop, seq_count, 0.0f)) {
                    [encoder endEncoding];
                    report(error, capacity, @"Mistral 5 batched MTP lm_head must be packed");
                    return false;
                }
                staging_barrier(linear, encoder);
                uint32_t vocab_u32 = (uint32_t)vocab;
                [encoder setComputePipelineState:p->greedy_tiles];
                [encoder setBuffer:linear->staging offset:off_logits atIndex:0];
                [encoder setBuffer:linear->staging offset:off_winners atIndex:1];
                [encoder setBytes:&vocab_u32 length:sizeof(vocab_u32) atIndex:2];
                [encoder setBuffer:linear->staging offset:off_stop atIndex:3];
                [encoder dispatchThreadgroups:MTLSizeMake(vocab_tiles, seq_count, 1)
                        threadsPerThreadgroup:MTLSizeMake(SimdWidth, 1, 1)];
            }
            staging_barrier(linear, encoder);

            // 12. Per-sequence GPU bridge: reduce winners -> draft_ids[s, step] + embed lookup + h_out -> h_in!
            [encoder setComputePipelineState:p->mtp_reduce_embed_q8];
            for (size_t s = 0; s < seq_count; ++s) {
                if (step >= seqs[s].num_steps) continue;
                uint32_t do_emb = (step + 1u < seqs[s].num_steps) ? 1u : 0u;
                M5MtpBridgeShape bs = {
                    (uint32_t)vocab, (uint32_t)vocab_tiles, (uint32_t)hidden,
                    (uint32_t)step, do_emb,
                    (uint32_t)m->embed_w_off, (uint32_t)m->embed_s_off, (uint32_t)m->embed_b_off
                };
                [encoder setBytes:&bs length:sizeof(bs) atIndex:0];
                [encoder setBuffer:linear->staging offset:(off_winners + s * vocab_tiles * 2u * sizeof(uint32_t)) atIndex:1];
                [encoder setBuffer:embW offset:0 atIndex:2];
                [encoder setBuffer:embS offset:0 atIndex:3];
                [encoder setBuffer:embB offset:0 atIndex:4];
                [encoder setBuffer:linear->staging offset:(head_h_off + s * hidden * sizeof(float)) atIndex:5];
                [encoder setBuffer:linear->staging offset:(off_emb + s * hidden * sizeof(float)) atIndex:6];
                [encoder setBuffer:linear->staging offset:(off_hin + s * hidden * sizeof(float)) atIndex:7];
                [encoder setBuffer:linear->staging offset:(off_draft_ids + s * max_steps * sizeof(uint32_t)) atIndex:8];
                [encoder setBuffer:linear->staging offset:(off_draft_scores + s * max_steps * sizeof(uint32_t)) atIndex:9];
                [encoder setBuffer:linear->staging offset:off_invalid atIndex:10];
                [encoder setBuffer:linear->staging offset:off_stop atIndex:11];
                [encoder dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            if (step + 1u < max_steps) {
                staging_barrier(linear, encoder);
            }
        }

        [encoder endEncoding];
        bool wait_ok = false;
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
        if (use_mtl4) {
            if (@available(macOS 26.0, *)) {
                if (m4->overflow) {
                    report(error, capacity, @"Metal 4 uniform buffer overflow in Mistral 5 batched MTP chain");
                    return false;
                }
                mtl4_commit_cb(m4, 0, nil);
                wait_ok = mtl4_signal_and_wait(m4, &linear->waits, error, capacity);
            }
        } else
#endif
        {
            wait_ok = complete(linear, command, error, capacity);
        }
        if (!wait_ok) return false;

        for (size_t s = 0; s < seq_count; ++s) {
            id<MTLBuffer> old_kv = (__bridge id<MTLBuffer>)seq_kv_bufs[s];
            if (kv_mems[s] != old_kv) {
                if (old_kv) {
                    mtl4_untrack_buffer(old_kv);
                    CFRelease(seq_kv_bufs[s]);
                }
                seq_kv_bufs[s] = (__bridge_retained void *)kv_mems[s];
            }
            if (has_idx && seq_idx_k_bufs && idx_k_mems[s]) {
                id<MTLBuffer> old_ik = (__bridge id<MTLBuffer>)seq_idx_k_bufs[s];
                if (idx_k_mems[s] != old_ik) {
                    if (old_ik) {
                        mtl4_untrack_buffer(old_ik);
                        CFRelease(seq_idx_k_bufs[s]);
                    }
                    seq_idx_k_bufs[s] = (__bridge_retained void *)idx_k_mems[s];
                }
            }
        }

        uint32_t stopped = *(const uint32_t *)(storage + off_stop);
        uint32_t inv_bits = *(const uint32_t *)(storage + off_invalid);
        memcpy(step_status_out, storage + off_all_status, max_steps * sizeof(uint32_t));
        memcpy(step_ids_out, storage + off_all_ids, total_slots * sizeof(uint32_t));
        memcpy(draft_tokens_out, storage + off_draft_ids, seq_count * max_steps * sizeof(uint32_t));
        const uint32_t *scores = (const uint32_t *)(storage + off_draft_scores);

        if (!stopped && inv_bits != 0u) {
            report(error, capacity, @"non-finite value in Mistral 5 batched MTP chain");
            return false;
        }
        size_t completed = stopped ? (size_t)(stopped - 1u) : max_steps;
        for (size_t s = 0; s < seq_count; ++s) {
            size_t lim = MIN(completed, (size_t)seqs[s].num_steps);
            for (size_t i = 0; i < lim; ++i) {
                size_t idx = s * max_steps + i;
                if (scores[idx] == UINT32_MAX || draft_tokens_out[idx] >= vocab) {
                    report(error, capacity, @"non-finite Mistral 5 batched MTP lm_head logit");
                    return false;
                }
            }
        }
        if (stopped > 1u && resume_h_out) {
            memcpy(resume_h_out, storage + off_hin, seq_count * hidden * sizeof(float));
        }
        return true;
    }
}

// ===========================================================================
// Mistral Large 5 Layer-Major Metal 4.1 NAX Batched Prefill Engine
// ===========================================================================

enum {
    M5PrefillSlabMax = 512,
    M5PrefillMaxSlots = 8192,
    M5PrefillOuterMax = 4608,
};

typedef struct {
    uint32_t latent, inter, num_tiles, k;
    float clamp_scale;
    uint32_t pad[3];
} M5PrefillMoeParams;

typedef struct {
    uint32_t P, width, k, slot_base, slot_end, init_zero;
} M5PrefillWaveAddParams;

typedef struct {
    const PrefillMoeTile *tiles;
    uint32_t num_tiles;
    uint32_t total_slots;
    uint32_t max_len;
    uint32_t pad;
    const uint32_t *sorted_tok;
    const float *sorted_wt;
} M5PrefillMoeWave;

typedef struct {
    uint32_t flags; // bit 0: first cache group (init_zero), bit 1: final cache group (norm + moe_up + wide_write)
    uint32_t pad;
    const uint32_t *tok_slots;      // P * top_k
    const uint64_t *expert_addrs;   // 512 * 2
    void *const *slabs;
    size_t slab_count;
    const M5PrefillMoeWave *waves;
    size_t num_waves;
} M5PrefillMoeDesc;

@interface EmlxM5PrefillArena : NSObject {
@public
    size_t cap_p;
    size_t cur_p;
    size_t hidden;
    size_t latent;
    size_t moe_inter;
    size_t dense_inter;
    size_t top_k;
    size_t max_qkv;
    size_t max_mixed;
    // Persistent across layers for the outer chunk [0..P]
    id<MTLBuffer> streams_all;       // P * 3 * hidden * 4 (shared)
    id<MTLBuffer> moe_latent_h_all;  // P * latent * 2 (private)
    id<MTLBuffer> moe_mix_all;       // P * latent * 4 (private)
    id<MTLBuffer> ffn_out_all;       // P * hidden * 4 (private)
    id<MTLBuffer> top_ids_all;       // P * top_k * 4 (shared)
    id<MTLBuffer> top_wts_all;       // P * top_k * 4 (shared)
    id<MTLBuffer> tok_slots;         // P * top_k * 4 (shared)
    id<MTLBuffer> final_h_all;       // P * hidden * 4 (shared)
    // Reusable per-inner-slab (m <= M5PrefillSlabMax) scratch buffers
    id<MTLBuffer> x_f32;             // S * max(2*hidden, max_mixed) * 4 (private)
    id<MTLBuffer> x_h;               // S * max(2*hidden, max_mixed) * 2 (private)
    id<MTLBuffer> qkv;               // S * max_qkv * 4 (private)
    id<MTLBuffer> params;            // S * param_stride * 4 (private)
    id<MTLBuffer> mixed;             // S * max_mixed * 4 (private)
    id<MTLBuffer> y_f32;             // S * max(hidden, experts, latent) * 4 (private)
    id<MTLBuffer> ffn_h;             // S * max(dense_inter, moe_inter) * 2 (private)
    id<MTLBuffer> idx_k;             // S * idx_dim * 4 (private)
    id<MTLBuffer> idx_w;             // S * idx_heads * 4 (private)
    id<MTLBuffer> idx_qn;            // S * hidden * 4 (private)
    id<MTLBuffer> idx_q;             // S * idx_heads * idx_dim * 4 (private)
    id<MTLBuffer> idx_sc;            // dynamic S * score_stride * 4 (private)
    id<MTLBuffer> idx_ind;           // S * idx_topk * 4 (private)
    id<MTLBuffer> mqa_q_h;           // S * heads * dim * 2 (private, repacked for dense NAX FlashAttn)
    // MoE wave buffers (up to M5PrefillMaxSlots)
    id<MTLBuffer> moe_x_h;           // M5PrefillMaxSlots * latent * 2 (private)
    id<MTLBuffer> moe_h;             // M5PrefillMaxSlots * moe_inter * 2 (private)
    id<MTLBuffer> moe_out;           // M5PrefillMaxSlots * latent * 4 (private)
    id<MTLBuffer> moe_table;         // 512 * 2 * 8 (shared)
    id<MTLBuffer> moe_tiles;         // dynamic (shared)
    id<MTLBuffer> moe_sorted_tok;    // dynamic (shared)
    id<MTLBuffer> moe_sorted_wt;     // dynamic (shared)
    // Greedy head scratch + control flags
    id<MTLBuffer> head_logits;       // vocab * 4 (private)
    id<MTLBuffer> head_winners;      // vocab_tiles * 8 (shared)
    id<MTLBuffer> stop_zero;         // 256 (shared, always 0)
    id<MTLBuffer> invalid_flag;      // 256 (shared)
    id<MTLBuffer> dummy_sum;         // 256 (private)
    // Cached pipelines
    id<MTLComputePipelineState> pso_f32_to_half;
    id<MTLComputePipelineState> pso_q8_nax;
    id<MTLComputePipelineState> pso_q8_nax_act;
    id<MTLComputePipelineState> pso_bf16_nax;
    id<MTLComputePipelineState> pso_moe_w1_nax_m16;
    id<MTLComputePipelineState> pso_moe_w1_nax_m32;
    id<MTLComputePipelineState> pso_moe_w1_nax;
    id<MTLComputePipelineState> pso_moe_w2_nax_m16;
    id<MTLComputePipelineState> pso_moe_w2_nax_m32;
    id<MTLComputePipelineState> pso_moe_w2_nax;
    id<MTLComputePipelineState> pso_moe_w1_u2_nax_m16;
    id<MTLComputePipelineState> pso_moe_w1_u2_nax_m32;
    id<MTLComputePipelineState> pso_moe_w1_u2_nax;
    id<MTLComputePipelineState> pso_moe_w2_u2_nax_m16;
    id<MTLComputePipelineState> pso_moe_w2_u2_nax_m32;
    id<MTLComputePipelineState> pso_moe_w2_u2_nax;
    id<MTLComputePipelineState> pso_gather_x;
    id<MTLComputePipelineState> pso_wave_add;
    id<MTLComputePipelineState> pso_moe_select;
    id<MTLComputePipelineState> pso_mqa_repack_q;
    id<MTLComputePipelineState> pso_mqa_dense_nax;
    id<MTLComputePipelineState> pso_mqa_sparse_nax;
    __unsafe_unretained EmlxLinear *linear;
    bool psos_ready;
}
@end
@implementation EmlxM5PrefillArena
@end

static EmlxM5PrefillArena *m5_prefill_ensure_psos(EmlxLinear *linear, EmlxM5State *m5,
                                                  char *error, size_t capacity) {
    if (!linear || !m5) return nil;
    EmlxM5PrefillArena *a = (EmlxM5PrefillArena *)m5->prefill;
    if (!a) {
        a = [EmlxM5PrefillArena new];
        m5->prefill = a;
    }
    a->linear = linear;
    if (a->psos_ready) return a;
    id<MTLDevice> dev = linear->queue.device;
    id<MTLLibrary> safe = linear->library;
    id<MTLLibrary> fast = linear->nax_library ?: safe;
    a->pso_f32_to_half = prefill_pso(dev, safe, @"prefill_f32_to_half_bulk");
    a->pso_q8_nax      = prefill_pso(dev, fast, @"prefill_q8_nax");
    a->pso_q8_nax_act  = prefill_pso(dev, fast, @"m5_prefill_q8_nax_act");
    a->pso_bf16_nax    = prefill_pso(dev, fast, @"m5_prefill_bf16_nax");
    a->pso_moe_w1_nax_m16 = prefill_pso(dev, fast, @"m5_prefill_moe_w1_nax_m16");
    a->pso_moe_w1_nax_m32 = prefill_pso(dev, fast, @"m5_prefill_moe_w1_nax_m32");
    a->pso_moe_w1_nax     = prefill_pso(dev, fast, @"m5_prefill_moe_w1_nax");
    a->pso_moe_w2_nax_m16 = prefill_pso(dev, fast, @"m5_prefill_moe_w2_nax_m16");
    a->pso_moe_w2_nax_m32 = prefill_pso(dev, fast, @"m5_prefill_moe_w2_nax_m32");
    a->pso_moe_w2_nax     = prefill_pso(dev, fast, @"m5_prefill_moe_w2_nax");
    a->pso_moe_w1_u2_nax_m16 = prefill_pso(dev, fast, @"m5_prefill_moe_w1_u2_nax_m16");
    a->pso_moe_w1_u2_nax_m32 = prefill_pso(dev, fast, @"m5_prefill_moe_w1_u2_nax_m32");
    a->pso_moe_w1_u2_nax     = prefill_pso(dev, fast, @"m5_prefill_moe_w1_u2_nax");
    a->pso_moe_w2_u2_nax_m16 = prefill_pso(dev, fast, @"m5_prefill_moe_w2_u2_nax_m16");
    a->pso_moe_w2_u2_nax_m32 = prefill_pso(dev, fast, @"m5_prefill_moe_w2_u2_nax_m32");
    a->pso_moe_w2_u2_nax     = prefill_pso(dev, fast, @"m5_prefill_moe_w2_u2_nax");
    a->pso_gather_x    = prefill_pso(dev, safe, @"m5_prefill_gather_x");
    a->pso_wave_add    = prefill_pso(dev, safe, @"m5_prefill_moe_wave_add");
    a->pso_moe_select  = prefill_pso(dev, safe, @"m5_prefill_moe_select");
    a->pso_mqa_repack_q      = prefill_pso(dev, safe, @"m5_prefill_mqa_repack_q");
    a->pso_mqa_dense_nax     = prefill_pso(dev, fast, @"prefill_gqa_flash_nax");
    a->pso_mqa_sparse_nax    = prefill_pso(dev, fast, @"m5_prefill_mqa_sparse_nax");
    a->psos_ready = (a->pso_f32_to_half && a->pso_q8_nax && a->pso_q8_nax_act &&
                     a->pso_bf16_nax &&
                     a->pso_moe_w1_nax_m16 && a->pso_moe_w1_nax_m32 && a->pso_moe_w1_nax &&
                     a->pso_moe_w2_nax_m16 && a->pso_moe_w2_nax_m32 && a->pso_moe_w2_nax &&
                     a->pso_moe_w1_u2_nax_m16 && a->pso_moe_w1_u2_nax_m32 && a->pso_moe_w1_u2_nax &&
                     a->pso_moe_w2_u2_nax_m16 && a->pso_moe_w2_u2_nax_m32 && a->pso_moe_w2_u2_nax &&
                     a->pso_gather_x && a->pso_wave_add && a->pso_moe_select);
    if (!a->psos_ready) {
        report(error, capacity, @"Mistral 5 Metal 4.1 NAX prefill pipelines unavailable");
        return nil;
    }
    return a;
}

static bool m5_prefill_ensure_arena(EmlxLinear *linear, EmlxM5PrefillArena *a,
                                    const M5RunConfig *cfg, size_t P,
                                    char *error, size_t capacity) {
    id<MTLDevice> dev = linear->queue.device;
    MTLResourceOptions priv = MTLResourceStorageModePrivate;
    MTLResourceOptions shared = MTLResourceStorageModeShared;

    size_t hidden = cfg->hidden;
    size_t latent = cfg->latent;
    size_t moe_inter = cfg->moe_inter;
    size_t dense_inter = cfg->dense_inter;
    size_t top_k = cfg->top_k;
    size_t packed_stride = cfg->channels + (size_t)cfg->linear_heads * cfg->dv;
    size_t qkv_stride = ((size_t)cfg->heads + 2u) * cfg->dim;
    size_t param_stride = (size_t)cfg->linear_heads * (1u + cfg->steps);
    size_t max_qkv = MAX(packed_stride, qkv_stride);
    size_t max_mixed = MAX((size_t)cfg->linear_heads * cfg->dv, (size_t)cfg->heads * cfg->dim);
    size_t max_x = MAX(2u * hidden, max_mixed);
    size_t max_y = MAX(MAX(hidden, (size_t)cfg->experts), latent);
    size_t max_ffn = MAX(dense_inter, moe_inter);

    bool dims_changed = (hidden != a->hidden || latent != a->latent || moe_inter != a->moe_inter ||
                         dense_inter != a->dense_inter || top_k != a->top_k ||
                         max_qkv != a->max_qkv || max_mixed != a->max_mixed);
    if (P > a->cap_p || dims_changed) {
        a->streams_all      = prefill_alloc(dev, a->streams_all,      P * 3u * hidden * sizeof(float),    shared);
        a->moe_latent_h_all = prefill_alloc(dev, a->moe_latent_h_all, P * latent * sizeof(uint16_t),      priv);
        a->moe_mix_all      = prefill_alloc(dev, a->moe_mix_all,      P * latent * sizeof(float),         priv);
        a->ffn_out_all      = prefill_alloc(dev, a->ffn_out_all,      P * hidden * sizeof(float),         priv);
        a->top_ids_all      = prefill_alloc(dev, a->top_ids_all,      P * top_k * sizeof(uint32_t),       shared);
        a->top_wts_all      = prefill_alloc(dev, a->top_wts_all,      P * top_k * sizeof(float),          shared);
        a->tok_slots        = prefill_alloc(dev, a->tok_slots,        P * top_k * sizeof(uint32_t),       shared);
        a->final_h_all      = prefill_alloc(dev, a->final_h_all,      P * hidden * sizeof(float),         shared);
        a->cap_p = P;
    }
    if (!a->x_f32 || dims_changed) {
        size_t S = M5PrefillSlabMax;
        a->x_f32        = prefill_alloc(dev, a->x_f32,        S * max_x * sizeof(float),                       priv);
        a->x_h          = prefill_alloc(dev, a->x_h,          S * max_x * sizeof(uint16_t),                    priv);
        a->qkv          = prefill_alloc(dev, a->qkv,          S * max_qkv * sizeof(float),                     priv);
        a->params       = prefill_alloc(dev, a->params,       S * param_stride * sizeof(float),                priv);
        a->mixed        = prefill_alloc(dev, a->mixed,        S * max_mixed * sizeof(float),                   priv);
        a->y_f32        = prefill_alloc(dev, a->y_f32,        S * max_y * sizeof(float),                       priv);
        a->ffn_h        = prefill_alloc(dev, a->ffn_h,        S * max_ffn * sizeof(uint16_t),                  priv);
        a->idx_k        = prefill_alloc(dev, a->idx_k,        S * MAX((size_t)cfg->idx_dim, 16u) * sizeof(float), priv);
        a->idx_w        = prefill_alloc(dev, a->idx_w,        S * MAX((size_t)cfg->idx_heads, 16u) * sizeof(float), priv);
        a->idx_qn       = prefill_alloc(dev, a->idx_qn,       S * hidden * sizeof(float),                      priv);
        a->idx_q        = prefill_alloc(dev, a->idx_q,        S * MAX((size_t)cfg->idx_heads * cfg->idx_dim, 16u) * sizeof(float), priv);
        a->idx_ind      = prefill_alloc(dev, a->idx_ind,      S * MAX((size_t)cfg->idx_topk, 64u) * sizeof(uint32_t), priv);
        a->mqa_q_h      = prefill_alloc(dev, a->mqa_q_h,      (S + 8u) * (size_t)cfg->heads * cfg->dim * sizeof(uint16_t), priv);
        a->moe_x_h      = prefill_alloc(dev, a->moe_x_h,      M5PrefillMaxSlots * latent * sizeof(uint16_t),   priv);
        a->moe_h        = prefill_alloc(dev, a->moe_h,        M5PrefillMaxSlots * moe_inter * sizeof(uint16_t), priv);
        a->moe_out      = prefill_alloc(dev, a->moe_out,      M5PrefillMaxSlots * latent * sizeof(float),      priv);
        a->moe_table    = prefill_alloc(dev, a->moe_table,    512 * 2 * sizeof(uint64_t),                      shared);
        a->stop_zero    = prefill_alloc(dev, a->stop_zero,    256,                                             shared);
        a->invalid_flag = prefill_alloc(dev, a->invalid_flag, 256,                                             shared);
        a->dummy_sum    = prefill_alloc(dev, a->dummy_sum,    256,                                             priv);
        *(uint32_t *)a->stop_zero.contents = 0u;
        a->hidden = hidden;
        a->latent = latent;
        a->moe_inter = moe_inter;
        a->dense_inter = dense_inter;
        a->top_k = top_k;
        a->max_qkv = max_qkv;
        a->max_mixed = max_mixed;
    }
    if (!a->streams_all || !a->moe_h || !a->qkv || !a->ffn_out_all || !a->invalid_flag) {
        report(error, capacity, @"Could not allocate Mistral 5 prefill arena buffers");
        return false;
    }
    return true;
}

static inline void m5_pf_cast_f16(id<MTLComputeCommandEncoder> enc, EmlxM5PrefillArena *a,
                                  id<MTLBuffer> src, size_t src_off,
                                  id<MTLBuffer> dst, size_t dst_off,
                                  size_t floats) {
    uint32_t n4 = (uint32_t)(floats >> 2);
    [enc setComputePipelineState:a->pso_f32_to_half];
    [enc setBuffer:src offset:src_off atIndex:0];
    [enc setBuffer:dst offset:dst_off atIndex:1];
    [enc setBytes:&n4 length:sizeof(n4) atIndex:2];
    [enc dispatchThreads:MTLSizeMake(n4, 1, 1)
   threadsPerThreadgroup:MTLSizeMake(MIN((size_t)256, (size_t)n4), 1, 1)];
}

static bool m5_pf_q8(id<MTLComputeCommandEncoder> enc, EmlxM5PrefillArena *a,
                     const Projection *job, id<MTLBuffer> x_h, size_t x_off,
                     id<MTLBuffer> y, size_t y_off, uint32_t m,
                     char *error, size_t capacity) {
    if (job->layout.quant_fmt != 0u) {
        if (!job->packed || !a->linear) {
            report(error, capacity, @"Mistral 5 quantized prefill projection not packed");
            return false;
        }
        uint32_t qfmt = job->layout.quant_fmt - 1u;
        id<MTLBuffer> wb = (__bridge id<MTLBuffer>)job->packed;
        size_t need = quant_work_bytes_needed(m, (uint32_t)job->rows, job->layout.cols);
        id<MTLBuffer> work = quant_ensure_scratch(a->linear, need);
        if (!encode_quant_matmul(a->linear, enc, qfmt, 1u, 0u,
                                 x_h, x_off, wb, job->packed_offset, y, y_off,
                                 job->layout.cols, (uint32_t)job->rows, m, job->layout.tensor_scale,
                                 work, 0, work ? work.length : 0, 0u)) {
            report(error, capacity, @"Mistral 5 quantized prefill projection failed");
            return false;
        }
        return true;
    }
    id<MTLBuffer> wb = nil;
    size_t w_off = 0, s_off = 0, b_off = 0;
    if (!m5_bind_proj_direct(job, &wb, &w_off, &s_off, &b_off) ||
        job->layout.bits != 8 || job->layout.group != 64 || (job->layout.cols % 64u) != 0) {
        report(error, capacity, @"Mistral 5 prefill Q8 NAX projection layout mismatch");
        return false;
    }
    PrefillGemmParams gp = {m, (uint32_t)job->rows, job->layout.cols, job->layout.format};
    [enc setComputePipelineState:a->pso_q8_nax];
    [enc setBuffer:x_h offset:x_off atIndex:0];
    [enc setBuffer:a->dummy_sum offset:0 atIndex:1];
    [enc setBuffer:wb offset:w_off atIndex:2];
    [enc setBuffer:wb offset:s_off atIndex:3];
    [enc setBuffer:wb offset:b_off atIndex:4];
    [enc setBuffer:y offset:y_off atIndex:5];
    [enc setBytes:&gp length:sizeof(gp) atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake((job->rows + 63u) / 64u, (m + 63u) / 64u, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    return true;
}

static bool m5_pf_q8_act(id<MTLComputeCommandEncoder> enc, EmlxM5PrefillArena *a,
                         const Projection *job, id<MTLBuffer> x_h, size_t x_off,
                         id<MTLBuffer> y_h, size_t y_off, uint32_t m, float clamp_scale,
                         char *error, size_t capacity) {
    if (job->layout.quant_fmt != 0u) {
        if (!job->packed || !a->linear) {
            report(error, capacity, @"Mistral 5 quantized prefill FFN projection not packed");
            return false;
        }
        uint32_t qfmt = job->layout.quant_fmt - 1u;
        id<MTLBuffer> wb = (__bridge id<MTLBuffer>)job->packed;
        size_t tmp_bytes = quant_align256((size_t)m * job->rows * sizeof(float));
        size_t w_need = quant_work_bytes_needed(m, (uint32_t)job->rows, job->layout.cols);
        id<MTLBuffer> work = quant_ensure_scratch(a->linear, tmp_bytes + w_need);
        if (!work || !encode_quant_matmul(a->linear, enc, qfmt, 1u, 0u,
                                          x_h, x_off, wb, job->packed_offset,
                                          work, 0,
                                          job->layout.cols, (uint32_t)job->rows, m, job->layout.tensor_scale,
                                          work, tmp_bytes, w_need, 0u)) {
            report(error, capacity, @"Mistral 5 quantized prefill FFN matmul failed");
            return false;
        }
        if (!encode_quant_post_act(a->linear, enc, @"quant_apply_m5_clamp_f32_to_f16",
                                   work, 0, y_h, y_off, m * (uint32_t)job->rows, clamp_scale)) {
            report(error, capacity, @"Mistral 5 quantized prefill FFN activation failed");
            return false;
        }
        return true;
    }
    id<MTLBuffer> wb = nil;
    size_t w_off = 0, s_off = 0, b_off = 0;
    if (!m5_bind_proj_direct(job, &wb, &w_off, &s_off, &b_off) ||
        job->layout.bits != 8 || job->layout.group != 64 ||
        (job->layout.cols % 64u) != 0 || (job->rows % 4u) != 0) {
        report(error, capacity, @"Mistral 5 prefill Q8+act NAX projection layout mismatch");
        return false;
    }
    M5PrefillActParams ap = {m, (uint32_t)job->rows, job->layout.cols, 0u, clamp_scale};
    [enc setComputePipelineState:a->pso_q8_nax_act];
    [enc setBuffer:x_h offset:x_off atIndex:0];
    [enc setBuffer:wb offset:w_off atIndex:1];
    [enc setBuffer:wb offset:s_off atIndex:2];
    [enc setBuffer:wb offset:b_off atIndex:3];
    [enc setBuffer:y_h offset:y_off atIndex:4];
    [enc setBytes:&ap length:sizeof(ap) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake((job->rows + 63u) / 64u, (m + 63u) / 64u, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    return true;
}

static bool m5_pf_bf16(id<MTLComputeCommandEncoder> enc, EmlxM5PrefillArena *a,
                       const Projection *job, id<MTLBuffer> x_h, size_t x_off,
                       id<MTLBuffer> y, size_t y_off, uint32_t m,
                       char *error, size_t capacity) {
    if (job->layout.quant_fmt != 0u) {
        return m5_pf_q8(enc, a, job, x_h, x_off, y, y_off, m, error, capacity);
    }
    id<MTLBuffer> wb = nil;
    size_t w_off = 0, s_off = 0, b_off = 0;
    if (!m5_bind_proj_direct(job, &wb, &w_off, &s_off, &b_off) ||
        job->layout.bits != 0 || job->layout.format != 2 || (job->layout.cols % 64u) != 0) {
        report(error, capacity, @"Mistral 5 prefill BF16 NAX projection layout mismatch");
        return false;
    }
    PrefillGemmParams gp = {m, (uint32_t)job->rows, job->layout.cols, 2u};
    [enc setComputePipelineState:a->pso_bf16_nax];
    [enc setBuffer:x_h offset:x_off atIndex:0];
    [enc setBuffer:wb offset:w_off atIndex:1];
    [enc setBuffer:y offset:y_off atIndex:2];
    [enc setBytes:&gp length:sizeof(gp) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake((job->rows + 63u) / 64u, (m + 63u) / 64u, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    return true;
}

bool emlx_m5_prefill_supported(void *handle) {
    @autoreleasepool {
        EmlxLinear *linear = (__bridge EmlxLinear *)handle;
        if (!linear) return false;
        char err[256] = {0};
        EmlxM5State *m5 = m5_ensure_pipelines(linear, err, sizeof(err));
        if (!m5) return false;
        return m5_prefill_ensure_psos(linear, m5, err, sizeof(err)) != nil;
    }
}

bool emlx_m5_prefill_begin(void *handle, const M5RunConfig *cfg, const float *streams_host,
                           size_t P, char *error, size_t capacity) {
    @autoreleasepool {
        EmlxLinear *linear = (__bridge EmlxLinear *)handle;
        if (!P || P > M5PrefillOuterMax || !cfg || !streams_host) {
            report(error, capacity, @"Invalid Mistral 5 prefill begin bounds");
            return false;
        }
        EmlxM5State *m5 = m5_ensure_pipelines(linear, error, capacity);
        if (!m5) return false;
        EmlxM5PrefillArena *a = m5_prefill_ensure_psos(linear, m5, error, capacity);
        if (!a || !m5_prefill_ensure_arena(linear, a, cfg, P, error, capacity)) return false;
        a->cur_p = P;
        *(uint32_t *)a->stop_zero.contents = 0u;
        *(uint32_t *)a->invalid_flag.contents = 0u;
        memcpy(a->streams_all.contents, streams_host, P * 3u * cfg->hidden * sizeof(float));
        return true;
    }
}

// Execute layer L across all P tokens in the current outer slab:
// - phase == 0: full pre-MoE pass (None/Dense complete; MoE runs route + attn + shared FFN)
// - phase == 1: MoE route-only (~0.8 ms: shortcut norm -> moe_gate -> moe_select -> moe_down),
//               returning exact selected top_ids/top_wts so host can overlap 8-thread selected
//               expert I/O with phase == 2 GPU Attention + Shared FFN!
// - phase == 2: MoE attn + shared FFN only (runs in parallel with background selected expert I/O)
bool emlx_m5_prefill_layer_pre(void *handle, const M5RunConfig *cfg, const M5LayerDesc *L,
                               uint32_t phase, uint32_t *out_top_ids, float *out_top_wts,
                               char *error, size_t capacity) {
    @autoreleasepool {
        EmlxLinear *linear = (__bridge EmlxLinear *)handle;
        EmlxM5State *m5 = (EmlxM5State *)linear->m5;
        EmlxM5PrefillArena *a = m5 ? (EmlxM5PrefillArena *)m5->prefill : nil;
        if (!m5 || !a || !a->cur_p) {
            report(error, capacity, @"Mistral 5 prefill arena not initialized");
            return false;
        }
        const M5Pipelines *p = &m5->p;
        size_t P = a->cur_p;
        size_t hidden = cfg->hidden;
        size_t latent = cfg->latent;
        size_t packed_stride = cfg->channels + (size_t)cfg->linear_heads * cfg->dv;
        size_t qkv_stride = ((size_t)cfg->heads + 2u) * cfg->dim;
        id<MTLBuffer> auxBuf = (__bridge id<MTLBuffer>)L->aux_buf;
        *(uint32_t *)a->invalid_flag.contents = 0u;

        bool do_route = (L->ffn_kind == 2) && (phase != 2u);
        bool do_attn = (phase != 1u);

        id<MTLCommandBuffer> cmd = sync_command_buffer(linear->queue);
        if (!cmd) {
            report(error, capacity, @"Could not create Mistral 5 prefill command buffer");
            return false;
        }
        id<MTLBuffer> old_mem = nil, mem = nil, old_ik = nil, ik_mem = nil;
        if (do_attn) {
            size_t gdp_floats = (size_t)cfg->linear_heads * cfg->dv * cfg->dk +
                                (size_t)cfg->channels * (cfg->kernel_size - 1u);
            size_t gdp_bytes = gdp_floats * sizeof(float);
            size_t mqa_need = (size_t)(cfg->base_pos + P) * 2u * cfg->dim *
                              (cfg->kv_fp16 ? sizeof(uint16_t) : sizeof(float));
            size_t idx_k_need = (L->attn_kind == 1 && L->has_indexer)
                ? ((size_t)(cfg->base_pos + P) * cfg->idx_dim *
                   (cfg->kv_fp16 ? sizeof(uint16_t) : sizeof(float)))
                : 0u;
            bool need_sparse_any = (L->attn_kind == 1 && L->has_indexer && (cfg->base_pos + P > cfg->idx_topk));
            size_t max_score_stride = ((cfg->base_pos + P + 3u) / 4u) * 4u;
            if (need_sparse_any) {
                a->idx_sc = prefill_alloc(linear->queue.device, a->idx_sc,
                                          M5PrefillSlabMax * max_score_stride * sizeof(float),
                                          MTLResourceStorageModePrivate);
                if (!a->idx_sc) {
                    report(error, capacity, @"Could not allocate Mistral 5 prefill indexer score buffer");
                    return false;
                }
            }
            id<MTLBlitCommandEncoder> blit = nil;
            old_mem = (__bridge id<MTLBuffer>)*L->state_buf;
            mem = (L->attn_kind == 0)
                ? m5_ensure_state_mtl3(linear, cmd, &blit, old_mem, gdp_bytes, false)
                : m5_ensure_state_mtl3(linear, cmd, &blit, old_mem, mqa_need, true);
            old_ik = (L->attn_kind == 1 && L->has_indexer && L->idx_k_buf)
                ? (__bridge id<MTLBuffer>)*L->idx_k_buf : nil;
            ik_mem = (L->attn_kind == 1 && L->has_indexer && L->idx_k_buf)
                ? m5_ensure_state_mtl3(linear, cmd, &blit, old_ik, idx_k_need, true) : nil;
            if (!mem || (L->attn_kind == 1 && L->has_indexer && L->idx_k_buf && !ik_mem)) {
                if (blit) [blit endEncoding];
                report(error, capacity, @"Could not allocate Mistral 5 prefill attention state");
                return false;
            }
            if (blit) [blit endEncoding];
        }

        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        if (!enc) {
            report(error, capacity, @"Could not create Mistral 5 prefill compute encoder");
            return false;
        }

        for (size_t off = 0; off < P; off += M5PrefillSlabMax) {
            uint32_t m = (uint32_t)MIN((size_t)M5PrefillSlabMax, P - off);
            uint32_t slab_pos = cfg->base_pos + (uint32_t)off;
            size_t streams_off = off * 3u * hidden * sizeof(float);

            // 1. MoE shortcut path (reads pre-attention streams!)
            if (do_route) {
                M5ReadNormShape srn = {(uint32_t)hidden, m, L->shortcut_read_off, L->shortcut_norm_off, cfg->eps};
                [enc setComputePipelineState:p->wide_read_norm];
                [enc setBytes:&srn length:sizeof(srn) atIndex:0];
                [enc setBuffer:a->streams_all offset:streams_off atIndex:1];
                [enc setBuffer:auxBuf offset:0 atIndex:2];
                [enc setBuffer:a->x_f32 offset:0 atIndex:3];
                [enc setBuffer:a->invalid_flag offset:0 atIndex:4];
                [enc setBuffer:a->stop_zero offset:0 atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(m, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                m5_pf_cast_f16(enc, a, a->x_f32, 0, a->x_h, 0, (size_t)m * hidden);
                if (!m5_pf_bf16(enc, a, &L->moe_gate, a->x_h, 0, a->y_f32, 0, m, error, capacity)) {
                    [enc endEncoding];
                    return false;
                }
                M5MoeShape ms = {cfg->experts, cfg->top_k, cfg->latent, cfg->moe_inter,
                                 m, L->router_bias_off, 0u, 0u, cfg->routed_scale, cfg->clamp_scale};
                [enc setComputePipelineState:a->pso_moe_select];
                [enc setBytes:&ms length:sizeof(ms) atIndex:0];
                [enc setBuffer:a->y_f32 offset:0 atIndex:1];
                [enc setBuffer:auxBuf offset:0 atIndex:2];
                [enc setBuffer:a->top_ids_all offset:off * cfg->top_k * sizeof(uint32_t) atIndex:3];
                [enc setBuffer:a->top_wts_all offset:off * cfg->top_k * sizeof(float) atIndex:4];
                [enc setBuffer:a->invalid_flag offset:0 atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(m, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                if (!m5_pf_q8(enc, a, &L->moe_down, a->x_h, 0, a->y_f32, 0, m, error, capacity)) {
                    [enc endEncoding];
                    return false;
                }
                m5_pf_cast_f16(enc, a, a->y_f32, 0, a->moe_latent_h_all,
                               off * latent * sizeof(uint16_t), (size_t)m * latent);
            }
            if (!do_attn) continue;

            // 2. Attention read+norm + input projections
            {
                M5ReadNormShape rn = {(uint32_t)hidden, m, L->attn_read_off, L->input_norm_off, cfg->eps};
                [enc setComputePipelineState:p->wide_read_norm];
                [enc setBytes:&rn length:sizeof(rn) atIndex:0];
                [enc setBuffer:a->streams_all offset:streams_off atIndex:1];
                [enc setBuffer:auxBuf offset:0 atIndex:2];
                [enc setBuffer:a->x_f32 offset:0 atIndex:3];
                [enc setBuffer:a->invalid_flag offset:0 atIndex:4];
                [enc setBuffer:a->stop_zero offset:0 atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(m, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            m5_pf_cast_f16(enc, a, a->x_f32, 0, a->x_h, 0, (size_t)m * hidden);
            if (!m5_pf_q8(enc, a, &L->attn_in_proj, a->x_h, 0, a->qkv, 0, m, error, capacity)) {
                [enc endEncoding];
                return false;
            }

            // 3. Attention core (GDP or MQA + optional DSA Indexer)
            if (L->attn_kind == 0) {
                if (!m5_pf_bf16(enc, a, &L->attn_beta_proj, a->x_h, 0, a->params, 0, m, error, capacity)) {
                    [enc endEncoding];
                    return false;
                }
                M5GdpShape gs = {
                    cfg->linear_heads, cfg->dk, cfg->dv, cfg->steps, cfg->kernel_size,
                    cfg->channels, (uint32_t)packed_stride, m, 0u,
                    L->conv_off, L->a_log_off, L->dt_bias_off, L->o_norm_off,
                    cfg->linear_heads * cfg->dv * cfg->dk, cfg->eps, 0u
                };
                [enc setComputePipelineState:p->gdp_conv];
                [enc setBytes:&gs length:sizeof(gs) atIndex:0];
                [enc setBuffer:a->qkv offset:0 atIndex:1];
                [enc setBuffer:auxBuf offset:0 atIndex:2];
                [enc setBuffer:mem offset:0 atIndex:3];
                [enc setBuffer:a->invalid_flag offset:0 atIndex:4];
                [enc setBuffer:a->stop_zero offset:0 atIndex:5];
                [enc setBuffer:mem offset:0 atIndex:6];
                [enc dispatchThreads:MTLSizeMake(cfg->channels, 1, 1)
               threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                [enc setComputePipelineState:p->gdp_delta_gate];
                [enc setBytes:&gs length:sizeof(gs) atIndex:0];
                [enc setBuffer:a->qkv offset:0 atIndex:1];
                [enc setBuffer:a->params offset:0 atIndex:2];
                [enc setBuffer:auxBuf offset:0 atIndex:3];
                [enc setBuffer:mem offset:0 atIndex:4];
                [enc setBuffer:a->mixed offset:0 atIndex:5];
                [enc setBuffer:a->invalid_flag offset:0 atIndex:6];
                [enc setBuffer:a->stop_zero offset:0 atIndex:7];
                [enc setBuffer:mem offset:0 atIndex:8];
                [enc dispatchThreadgroups:MTLSizeMake(cfg->linear_heads, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else {
                bool slab_sparse = (L->has_indexer != 0u) && (slab_pos + m > cfg->idx_topk);
                uint32_t score_stride = ((slab_pos + m + 3u) / 4u) * 4u;
                M5MqaShape ms_q = {
                    cfg->heads, cfg->dim, (uint32_t)qkv_stride,
                    slab_pos, m, 0u, cfg->kv_fp16, slab_sparse ? 1u : 0u, cfg->idx_topk
                };
                [enc setComputePipelineState:p->mqa_write_kv];
                [enc setBytes:&ms_q length:sizeof(ms_q) atIndex:0];
                [enc setBuffer:a->qkv offset:0 atIndex:1];
                [enc setBuffer:mem offset:0 atIndex:2];
                [enc setBuffer:a->stop_zero offset:0 atIndex:3];
                size_t kv_n = (size_t)m * 2u * cfg->dim;
                [enc dispatchThreads:MTLSizeMake(kv_n, 1, 1)
               threadsPerThreadgroup:MTLSizeMake(MIN((size_t)256, kv_n), 1, 1)];

                if (L->has_indexer) {
                    if (!m5_pf_bf16(enc, a, &L->idx_wk, a->x_h, 0, a->idx_k, 0, m, error, capacity)) {
                        [enc endEncoding];
                        return false;
                    }
                    M5IdxShape is_k = {
                        (uint32_t)hidden, cfg->idx_heads, cfg->idx_dim, cfg->idx_topk,
                        slab_pos, m, cfg->kv_fp16, score_stride,
                        L->idx_qnorm_w_off, L->idx_qnorm_b_off, L->idx_knorm_w_off, L->idx_knorm_b_off,
                        cfg->idx_eps
                    };
                    [enc setComputePipelineState:p->idx_knorm_write];
                    [enc setBytes:&is_k length:sizeof(is_k) atIndex:0];
                    [enc setBuffer:a->idx_k offset:0 atIndex:1];
                    [enc setBuffer:auxBuf offset:0 atIndex:2];
                    [enc setBuffer:ik_mem offset:0 atIndex:3];
                    [enc setBuffer:a->stop_zero offset:0 atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(m, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(SimdWidth, 1, 1)];

                    if (slab_sparse) {
                        if (!m5_pf_bf16(enc, a, &L->idx_wproj, a->x_h, 0, a->idx_w, 0, m, error, capacity)) {
                            [enc endEncoding];
                            return false;
                        }
                        [enc setComputePipelineState:p->idx_qnorm];
                        [enc setBytes:&is_k length:sizeof(is_k) atIndex:0];
                        [enc setBuffer:a->x_f32 offset:0 atIndex:1];
                        [enc setBuffer:auxBuf offset:0 atIndex:2];
                        [enc setBuffer:a->idx_qn offset:0 atIndex:3];
                        [enc setBuffer:a->stop_zero offset:0 atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake(m, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                        m5_pf_cast_f16(enc, a, a->idx_qn, 0, a->x_h, 0, (size_t)m * hidden);
                        if (!m5_pf_q8(enc, a, &L->idx_wq_b, a->x_h, 0, a->idx_q, 0, m, error, capacity)) {
                            [enc endEncoding];
                            return false;
                        }
                        [enc setComputePipelineState:p->idx_score];
                        [enc setBytes:&is_k length:sizeof(is_k) atIndex:0];
                        [enc setBuffer:a->idx_q offset:0 atIndex:1];
                        [enc setBuffer:a->idx_w offset:0 atIndex:2];
                        [enc setBuffer:ik_mem offset:0 atIndex:3];
                        [enc setBuffer:a->idx_sc offset:0 atIndex:4];
                        [enc setBuffer:a->stop_zero offset:0 atIndex:5];
                        [enc dispatchThreadgroups:MTLSizeMake(score_stride / 4u, m, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                        [enc setComputePipelineState:p->idx_topk];
                        [enc setBytes:&is_k length:sizeof(is_k) atIndex:0];
                        [enc setBuffer:a->idx_sc offset:0 atIndex:1];
                        [enc setBuffer:a->idx_ind offset:0 atIndex:2];
                        [enc setBuffer:a->stop_zero offset:0 atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake(m, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }
                }

                if (cfg->kv_fp16 && cfg->heads == 16u && cfg->dim == 256u &&
                    !slab_sparse && a->pso_mqa_repack_q && a->pso_mqa_dense_nax) {
                    // Dense prefix (<= 2048): 8-Q-head x 8-token hardware Metal 4.1 NAX FlashAttention (64x KV reuse!)
                    uint32_t q_blocks = (m + 7u) / 8u;
                    uint32_t prep_rows = q_blocks * 8u;
                    uint32_t rdims[3] = {m, (uint32_t)qkv_stride, cfg->heads};
                    [enc setComputePipelineState:a->pso_mqa_repack_q];
                    [enc setBuffer:a->qkv offset:0 atIndex:0];
                    [enc setBuffer:a->mqa_q_h offset:0 atIndex:1];
                    [enc setBytes:rdims length:sizeof(rdims) atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(cfg->heads, prep_rows, 1)
                        threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

                    PrefillGqaParams gp = {1u, cfg->heads, cfg->dim, m, slab_pos, 0u, 0u, 8u, cfg->eps, 0.0f, 0.0f, 0};
                    [enc setComputePipelineState:a->pso_mqa_dense_nax];
                    [enc setBytes:&gp length:sizeof(gp) atIndex:0];
                    [enc setBuffer:mem offset:0 atIndex:1];
                    [enc setBuffer:a->mqa_q_h offset:0 atIndex:2];
                    [enc setBuffer:a->qkv offset:0 atIndex:3];
                    [enc setBuffer:a->mixed offset:0 atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(cfg->heads / 8u, q_blocks, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                } else if (cfg->kv_fp16 && cfg->heads == 16u && cfg->dim == 256u && a->pso_mqa_sparse_nax) {
                    // Sparse DSA (> 2048): 16-Q-head-shared hardware Metal 4.1 NAX FlashAttention (16x less KV!)
                    [enc setComputePipelineState:a->pso_mqa_sparse_nax];
                    [enc setBytes:&ms_q length:sizeof(ms_q) atIndex:0];
                    [enc setBuffer:a->qkv offset:0 atIndex:1];
                    [enc setBuffer:mem offset:0 atIndex:2];
                    [enc setBuffer:(slab_sparse ? a->idx_ind : a->stop_zero) offset:0 atIndex:3];
                    [enc setBuffer:a->mixed offset:0 atIndex:4];
                    [enc setBuffer:a->invalid_flag offset:0 atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(m, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                } else {
                    [enc setComputePipelineState:p->mqa_flash];
                    [enc setBytes:&ms_q length:sizeof(ms_q) atIndex:0];
                    [enc setBuffer:a->qkv offset:0 atIndex:1];
                    [enc setBuffer:mem offset:0 atIndex:2];
                    [enc setBuffer:a->mixed offset:0 atIndex:3];
                    [enc setBuffer:(slab_sparse ? a->idx_ind : a->stop_zero) offset:0 atIndex:4];
                    [enc setBuffer:a->invalid_flag offset:0 atIndex:5];
                    [enc setBuffer:a->stop_zero offset:0 atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(cfg->heads, m, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
            }

            // 4. Attention output projection -> y_f32 (attn_out)
            size_t mixed_cols = L->attn_o_proj.layout.cols;
            m5_pf_cast_f16(enc, a, a->mixed, 0, a->x_h, 0, (size_t)m * mixed_cols);
            if (!m5_pf_q8(enc, a, &L->attn_o_proj, a->x_h, 0, a->y_f32, 0, m, error, capacity)) {
                [enc endEncoding];
                return false;
            }

            // 5. Post-attention residual write + Dense / Shared FFN
            if (L->ffn_kind == 0) {
                M5WriteShape ws = {(uint32_t)hidden, m, L->attn_write_off, L->attn_ret_off, 0u, cfg->max_forget};
                [enc setComputePipelineState:p->wide_write];
                [enc setBytes:&ws length:sizeof(ws) atIndex:0];
                [enc setBuffer:a->streams_all offset:streams_off atIndex:1];
                [enc setBuffer:auxBuf offset:0 atIndex:2];
                [enc setBuffer:a->y_f32 offset:0 atIndex:3];
                [enc setBuffer:a->y_f32 offset:0 atIndex:4];
                [enc setBuffer:a->invalid_flag offset:0 atIndex:5];
                [enc setBuffer:a->stop_zero offset:0 atIndex:6];
                size_t total4 = (size_t)m * (hidden / 4u);
                [enc dispatchThreads:MTLSizeMake(total4, 1, 1)
               threadsPerThreadgroup:MTLSizeMake(MIN((size_t)256, total4), 1, 1)];
                continue;
            }
            {
                M5WriteReadShape wr = {(uint32_t)hidden, m,
                                       L->attn_write_off, L->attn_ret_off,
                                       L->ffn_read_off, L->post_norm_off,
                                       cfg->max_forget, cfg->eps};
                [enc setComputePipelineState:p->wide_write_read_norm];
                [enc setBytes:&wr length:sizeof(wr) atIndex:0];
                [enc setBuffer:a->streams_all offset:streams_off atIndex:1];
                [enc setBuffer:auxBuf offset:0 atIndex:2];
                [enc setBuffer:a->y_f32 offset:0 atIndex:3];
                [enc setBuffer:a->x_f32 offset:0 atIndex:4];
                [enc setBuffer:a->invalid_flag offset:0 atIndex:5];
                [enc setBuffer:a->stop_zero offset:0 atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(m, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            m5_pf_cast_f16(enc, a, a->x_f32, 0, a->x_h, 0, (size_t)m * hidden);
            if (!m5_pf_q8_act(enc, a, &L->ffn_w1, a->x_h, 0, a->ffn_h, 0, m, cfg->clamp_scale, error, capacity)) {
                [enc endEncoding];
                return false;
            }
            if (L->ffn_kind == 1) {
                if (!m5_pf_q8(enc, a, &L->ffn_w2, a->ffn_h, 0, a->y_f32, 0, m, error, capacity)) {
                    [enc endEncoding];
                    return false;
                }
                M5WriteShape ws = {(uint32_t)hidden, m, L->ffn_write_off, L->ffn_ret_off, 0u, cfg->max_forget};
                [enc setComputePipelineState:p->wide_write];
                [enc setBytes:&ws length:sizeof(ws) atIndex:0];
                [enc setBuffer:a->streams_all offset:streams_off atIndex:1];
                [enc setBuffer:auxBuf offset:0 atIndex:2];
                [enc setBuffer:a->y_f32 offset:0 atIndex:3];
                [enc setBuffer:a->y_f32 offset:0 atIndex:4];
                [enc setBuffer:a->invalid_flag offset:0 atIndex:5];
                [enc setBuffer:a->stop_zero offset:0 atIndex:6];
                size_t total4 = (size_t)m * (hidden / 4u);
                [enc dispatchThreads:MTLSizeMake(total4, 1, 1)
               threadsPerThreadgroup:MTLSizeMake(MIN((size_t)256, total4), 1, 1)];
            } else {
                if (!m5_pf_q8(enc, a, &L->ffn_w2, a->ffn_h, 0, a->ffn_out_all,
                              off * hidden * sizeof(float), m, error, capacity)) {
                    [enc endEncoding];
                    return false;
                }
            }
        }

        [enc endEncoding];
        if (!complete(linear, cmd, error, capacity)) {
            if (mem != old_mem) prefill_pool_recycle(linear, mem);
            if (ik_mem && ik_mem != old_ik) prefill_pool_recycle(linear, ik_mem);
            return false;
        }
        if (*(const uint32_t *)a->invalid_flag.contents != 0u) {
            if (mem != old_mem) prefill_pool_recycle(linear, mem);
            if (ik_mem && ik_mem != old_ik) prefill_pool_recycle(linear, ik_mem);
            report(error, capacity, @"Non-finite value in Mistral 5 prefill pre-MoE layer");
            return false;
        }
        if (do_attn) {
            if (mem != old_mem) {
                if (old_mem) {
                    mtl4_untrack_buffer(old_mem);
                    CFRelease(*L->state_buf);
                }
                *L->state_buf = (__bridge_retained void *)mem;
            }
            if (L->attn_kind == 1 && L->has_indexer && L->idx_k_buf && ik_mem != old_ik) {
                if (old_ik) {
                    mtl4_untrack_buffer(old_ik);
                    CFRelease(*L->idx_k_buf);
                }
                *L->idx_k_buf = (__bridge_retained void *)ik_mem;
            }
        }
        if (do_route && out_top_ids && out_top_wts) {
            memcpy(out_top_ids, a->top_ids_all.contents, P * cfg->top_k * sizeof(uint32_t));
            memcpy(out_top_wts, a->top_wts_all.contents, P * cfg->top_k * sizeof(float));
        }
        return true;
    }
}

// Execute one cache-safe expert group (all its slot waves in ONE CB) for MoE layer L,
// plus final routed_norm -> moe_up -> wide_write when (desc->flags & 2) != 0!
bool emlx_m5_prefill_layer_moe(void *handle, const M5RunConfig *cfg, const M5LayerDesc *L,
                               const M5PrefillMoeDesc *desc, char *error, size_t capacity) {
    @autoreleasepool {
        EmlxLinear *linear = (__bridge EmlxLinear *)handle;
        EmlxM5State *m5 = (EmlxM5State *)linear->m5;
        EmlxM5PrefillArena *a = m5 ? (EmlxM5PrefillArena *)m5->prefill : nil;
        if (!m5 || !a || !a->cur_p || !desc) {
            report(error, capacity, @"Mistral 5 prefill MoE arena not initialized");
            return false;
        }
        const M5Pipelines *p = &m5->p;
        size_t P = a->cur_p;
        size_t hidden = cfg->hidden;
        size_t latent = cfg->latent;
        size_t moe_inter = cfg->moe_inter;
        id<MTLBuffer> auxBuf = (__bridge id<MTLBuffer>)L->aux_buf;
        *(uint32_t *)a->invalid_flag.contents = 0u;

        size_t sum_tiles = 0, sum_slots = 0;
        for (size_t w = 0; w < desc->num_waves; ++w) {
            const M5PrefillMoeWave *wv = &desc->waves[w];
            if (wv->num_tiles == 0 || wv->total_slots == 0) continue;
            if (wv->total_slots > M5PrefillMaxSlots) {
                report(error, capacity, @"Mistral 5 prefill MoE wave exceeds slot capacity");
                return false;
            }
            sum_tiles += wv->num_tiles;
            sum_slots += wv->total_slots;
        }

        id<MTLCommandBuffer> cmd = sync_command_buffer(linear->queue);
        if (!cmd) {
            report(error, capacity, @"Could not create Mistral 5 prefill MoE command buffer");
            return false;
        }
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        if (!enc) {
            report(error, capacity, @"Could not create Mistral 5 prefill MoE compute encoder");
            return false;
        }

        if (sum_tiles > 0 && sum_slots > 0) {
            id<MTLDevice> dev = linear->queue.device;
            a->moe_tiles      = prefill_alloc(dev, a->moe_tiles,      sum_tiles * sizeof(PrefillMoeTile), MTLResourceStorageModeShared);
            a->moe_sorted_tok = prefill_alloc(dev, a->moe_sorted_tok, sum_slots * sizeof(uint32_t),       MTLResourceStorageModeShared);
            a->moe_sorted_wt  = prefill_alloc(dev, a->moe_sorted_wt,  sum_slots * sizeof(float),          MTLResourceStorageModeShared);
            memcpy(a->moe_table.contents, desc->expert_addrs, 512 * 2 * sizeof(uint64_t));
            memcpy(a->tok_slots.contents, desc->tok_slots, P * cfg->top_k * sizeof(uint32_t));

            PrefillMoeTile *tiles_dst = (PrefillMoeTile *)a->moe_tiles.contents;
            uint32_t *tok_dst = (uint32_t *)a->moe_sorted_tok.contents;
            float *wt_dst = (float *)a->moe_sorted_wt.contents;
            size_t t_cur = 0, s_cur = 0;
            for (size_t w = 0; w < desc->num_waves; ++w) {
                const M5PrefillMoeWave *wv = &desc->waves[w];
                if (wv->num_tiles == 0 || wv->total_slots == 0) continue;
                memcpy(tiles_dst + t_cur, wv->tiles, (size_t)wv->num_tiles * sizeof(PrefillMoeTile));
                memcpy(tok_dst + s_cur, wv->sorted_tok, (size_t)wv->total_slots * sizeof(uint32_t));
                memcpy(wt_dst + s_cur, wv->sorted_wt, (size_t)wv->total_slots * sizeof(float));
                t_cur += wv->num_tiles;
                s_cur += wv->total_slots;
            }
            for (size_t si = 0; si < desc->slab_count; ++si) {
                id<MTLResource> res = (__bridge id<MTLResource>)desc->slabs[si];
                if (res) [enc useResource:res usage:MTLResourceUsageRead];
            }

            uint32_t tile_off = 0, slot_off = 0;
            bool first_wave = true;
            for (size_t w = 0; w < desc->num_waves; ++w) {
                const M5PrefillMoeWave *wv = &desc->waves[w];
                if (wv->num_tiles == 0 || wv->total_slots == 0) continue;
                size_t tiles_byte_off = (size_t)tile_off * sizeof(PrefillMoeTile);
                size_t slots_byte_off = (size_t)slot_off * sizeof(uint32_t);

                uint32_t gdims[2] = {wv->total_slots, (uint32_t)latent};
                [enc setComputePipelineState:a->pso_gather_x];
                [enc setBuffer:a->moe_latent_h_all offset:0 atIndex:0];
                [enc setBuffer:a->moe_sorted_tok offset:slots_byte_off atIndex:1];
                [enc setBuffer:a->moe_x_h offset:0 atIndex:2];
                [enc setBytes:gdims length:sizeof(gdims) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(wv->total_slots, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                bool moe_u2 = (cfg->expert_bits == 2u);
                M5PrefillMoeParams mp = {(uint32_t)latent, (uint32_t)moe_inter,
                                         wv->num_tiles, cfg->top_k, cfg->clamp_scale, {0, 0, 0}};
                id<MTLComputePipelineState> pso_w1 = moe_u2
                    ? ((wv->max_len <= 16u) ? a->pso_moe_w1_u2_nax_m16 : (wv->max_len <= 32u) ? a->pso_moe_w1_u2_nax_m32 : a->pso_moe_w1_u2_nax)
                    : ((wv->max_len <= 16u) ? a->pso_moe_w1_nax_m16    : (wv->max_len <= 32u) ? a->pso_moe_w1_nax_m32    : a->pso_moe_w1_nax);
                id<MTLComputePipelineState> pso_w2 = moe_u2
                    ? ((wv->max_len <= 16u) ? a->pso_moe_w2_u2_nax_m16 : (wv->max_len <= 32u) ? a->pso_moe_w2_u2_nax_m32 : a->pso_moe_w2_u2_nax)
                    : ((wv->max_len <= 16u) ? a->pso_moe_w2_nax_m16    : (wv->max_len <= 32u) ? a->pso_moe_w2_nax_m32    : a->pso_moe_w2_nax);
                [enc setComputePipelineState:pso_w1];
                [enc setBuffer:a->moe_x_h offset:0 atIndex:0];
                [enc setBuffer:a->moe_table offset:0 atIndex:1];
                [enc setBuffer:a->moe_tiles offset:tiles_byte_off atIndex:2];
                [enc setBuffer:a->moe_h offset:0 atIndex:3];
                [enc setBytes:&mp length:sizeof(mp) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((moe_inter + 63u) / 64u, wv->num_tiles, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                [enc setComputePipelineState:pso_w2];
                [enc setBuffer:a->moe_h offset:0 atIndex:0];
                [enc setBuffer:a->moe_table offset:0 atIndex:1];
                [enc setBuffer:a->moe_tiles offset:tiles_byte_off atIndex:2];
                [enc setBuffer:a->moe_out offset:0 atIndex:3];
                [enc setBytes:&mp length:sizeof(mp) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((latent + 63u) / 64u, wv->num_tiles, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                uint32_t init_zero = ((desc->flags & 1u) != 0u && first_wave) ? 1u : 0u;
                M5PrefillWaveAddParams wp = {(uint32_t)P, (uint32_t)latent, cfg->top_k,
                                             slot_off, slot_off + wv->total_slots, init_zero};
                [enc setComputePipelineState:a->pso_wave_add];
                [enc setBuffer:a->moe_mix_all offset:0 atIndex:0];
                [enc setBuffer:a->moe_out offset:0 atIndex:1];
                [enc setBuffer:a->tok_slots offset:0 atIndex:2];
                [enc setBuffer:a->moe_sorted_wt offset:0 atIndex:3];
                [enc setBytes:&wp length:sizeof(wp) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(P, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                tile_off += wv->num_tiles;
                slot_off += wv->total_slots;
                first_wave = false;
            }
        }

        if (desc->flags & 2u) {
            M5RmsShape rs = {(uint32_t)latent, (uint32_t)P, L->routed_norm_off, cfg->eps};
            [enc setComputePipelineState:p->rms_norm];
            [enc setBytes:&rs length:sizeof(rs) atIndex:0];
            [enc setBuffer:a->moe_mix_all offset:0 atIndex:1];
            [enc setBuffer:auxBuf offset:0 atIndex:2];
            [enc setBuffer:a->invalid_flag offset:0 atIndex:3];
            [enc setBuffer:a->stop_zero offset:0 atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(P, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            for (size_t off = 0; off < P; off += M5PrefillSlabMax) {
                uint32_t m = (uint32_t)MIN((size_t)M5PrefillSlabMax, P - off);
                m5_pf_cast_f16(enc, a, a->moe_mix_all, off * latent * sizeof(float),
                               a->x_h, 0, (size_t)m * latent);
                if (!m5_pf_q8(enc, a, &L->moe_up, a->x_h, 0, a->y_f32, 0, m, error, capacity)) {
                    [enc endEncoding];
                    return false;
                }
                M5WriteShape ws = {(uint32_t)hidden, m, L->ffn_write_off, L->ffn_ret_off, 1u, cfg->max_forget};
                [enc setComputePipelineState:p->wide_write];
                [enc setBytes:&ws length:sizeof(ws) atIndex:0];
                [enc setBuffer:a->streams_all offset:off * 3u * hidden * sizeof(float) atIndex:1];
                [enc setBuffer:auxBuf offset:0 atIndex:2];
                [enc setBuffer:a->ffn_out_all offset:off * hidden * sizeof(float) atIndex:3];
                [enc setBuffer:a->y_f32 offset:0 atIndex:4];
                [enc setBuffer:a->invalid_flag offset:0 atIndex:5];
                [enc setBuffer:a->stop_zero offset:0 atIndex:6];
                size_t total4 = (size_t)m * (hidden / 4u);
                [enc dispatchThreads:MTLSizeMake(total4, 1, 1)
               threadsPerThreadgroup:MTLSizeMake(MIN((size_t)256, total4), 1, 1)];
            }
        }

        [enc endEncoding];
        if (!complete(linear, cmd, error, capacity)) return false;
        if (*(const uint32_t *)a->invalid_flag.contents != 0u) {
            report(error, capacity, @"Non-finite value in Mistral 5 prefill MoE finalize");
            return false;
        }
        return true;
    }
}

// Compute final wide-residual readout (+ optional exact 8-bit greedy lm_head on the last token)
// in ONE command buffer!
bool emlx_m5_prefill_finish(void *handle, const M5RunConfig *cfg,
                            bool copy_all_hiddens, float *out_hiddens,
                            bool do_greedy, uint32_t *out_greedy,
                            char *error, size_t capacity) {
    @autoreleasepool {
        EmlxLinear *linear = (__bridge EmlxLinear *)handle;
        EmlxM5State *m5 = (EmlxM5State *)linear->m5;
        EmlxM5PrefillArena *a = m5 ? (EmlxM5PrefillArena *)m5->prefill : nil;
        if (!m5 || !a || !a->cur_p) {
            report(error, capacity, @"Mistral 5 prefill arena not initialized");
            return false;
        }
        const M5Pipelines *p = &m5->p;
        size_t P = a->cur_p;
        size_t hidden = cfg->hidden;
        id<MTLBuffer> roAux = (__bridge id<MTLBuffer>)cfg->readout_aux_buf;
        *(uint32_t *)a->invalid_flag.contents = 0u;

        size_t vocab = do_greedy ? cfg->lm_head.rows : 0u;
        size_t vocab_tiles = vocab ? ((vocab + 511u) / 512u) : 0u;
        if (do_greedy) {
            id<MTLDevice> dev = linear->queue.device;
            a->head_logits  = prefill_alloc(dev, a->head_logits,  vocab * sizeof(float),              MTLResourceStorageModePrivate);
            a->head_winners = prefill_alloc(dev, a->head_winners, vocab_tiles * 2 * sizeof(uint32_t), MTLResourceStorageModeShared);
        }

        id<MTLCommandBuffer> cmd = sync_command_buffer(linear->queue);
        id<MTLComputeCommandEncoder> enc = cmd ? [cmd computeCommandEncoder] : nil;
        if (!cmd || !enc) {
            report(error, capacity, @"Could not create Mistral 5 prefill finish encoder");
            return false;
        }

        size_t start_tok = copy_all_hiddens ? 0u : (P - 1u);
        uint32_t count = (uint32_t)(P - start_tok);
        M5ReadNormShape rn = {(uint32_t)hidden, count, cfg->readout_logit_off, cfg->readout_norm_off, cfg->eps};
        [enc setComputePipelineState:p->wide_read_norm];
        [enc setBytes:&rn length:sizeof(rn) atIndex:0];
        [enc setBuffer:a->streams_all offset:start_tok * 3u * hidden * sizeof(float) atIndex:1];
        [enc setBuffer:roAux offset:0 atIndex:2];
        [enc setBuffer:a->final_h_all offset:0 atIndex:3];
        [enc setBuffer:a->invalid_flag offset:0 atIndex:4];
        [enc setBuffer:a->stop_zero offset:0 atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(count, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        if (do_greedy) {
            uint32_t cols = cfg->lm_head.layout.cols;
            uint32_t rows = (uint32_t)cfg->lm_head.rows;
            size_t last_off = (size_t)(count - 1u) * hidden * sizeof(float);
            if (cfg->lm_head.layout.quant_fmt != 0u) {
                if (!cfg->lm_head.packed) {
                    [enc endEncoding];
                    report(error, capacity, @"Mistral 5 quantized prefill lm_head must be packed");
                    return false;
                }
                uint32_t qfmt = cfg->lm_head.layout.quant_fmt - 1u;
                id<MTLBuffer> wb = (__bridge id<MTLBuffer>)cfg->lm_head.packed;
                id<MTLBuffer> work = quant_ensure_scratch(linear, quant_work_bytes_needed(1u, rows, cols));
                if (!encode_quant_matmul(linear, enc, qfmt, 0u, 0u,
                                         a->final_h_all, last_off, wb, cfg->lm_head.packed_offset,
                                         a->head_logits, 0,
                                         cols, rows, 1u, cfg->lm_head.layout.tensor_scale,
                                         work, 0, work ? work.length : 0, 0u)) {
                    [enc endEncoding];
                    report(error, capacity, @"Mistral 5 quantized prefill lm_head failed");
                    return false;
                }
            } else {
                id<MTLBuffer> wb = nil;
                size_t w_off = 0, s_off = 0, b_off = 0;
                if (!m5_bind_proj_direct(&cfg->lm_head, &wb, &w_off, &s_off, &b_off)) {
                    [enc endEncoding];
                    report(error, capacity, @"Mistral 5 prefill lm_head must be packed");
                    return false;
                }
                M5ProjShape ps = {cols, rows, 0.0f, 0u};
                id<MTLComputePipelineState> hpso = (cols % 512u == 0u && rows >= 8192u && rows % 4u == 0u)
                    ? p->q8_quads512[0] : p->q8_pairs[0];
                size_t rows_per_simd = (hpso == p->q8_quads512[0]) ? 4u : 2u;
                size_t threads = hpso.maxTotalThreadsPerThreadgroup >= 128 ? 128 : SimdWidth;
                [enc setComputePipelineState:hpso];
                [enc setBuffer:a->final_h_all offset:last_off atIndex:0];
                [enc setBuffer:wb offset:w_off atIndex:1];
                [enc setBuffer:a->head_logits offset:0 atIndex:2];
                [enc setBytes:&ps length:sizeof(ps) atIndex:3];
                [enc setBuffer:wb offset:s_off atIndex:4];
                [enc setBuffer:wb offset:b_off atIndex:5];
                [enc setBuffer:a->stop_zero offset:0 atIndex:6];
                [enc dispatchThreads:MTLSizeMake((size_t)(rows / rows_per_simd) * SimdWidth, 1, 1)
               threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
            }

            uint32_t vocab_u32 = (uint32_t)vocab;
            [enc setComputePipelineState:p->greedy_tiles];
            [enc setBuffer:a->head_logits offset:0 atIndex:0];
            [enc setBuffer:a->head_winners offset:0 atIndex:1];
            [enc setBytes:&vocab_u32 length:sizeof(vocab_u32) atIndex:2];
            [enc setBuffer:a->stop_zero offset:0 atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(vocab_tiles, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(SimdWidth, 1, 1)];
        }

        [enc endEncoding];
        if (!complete(linear, cmd, error, capacity)) return false;
        if (*(const uint32_t *)a->invalid_flag.contents != 0u) {
            report(error, capacity, @"Non-finite value in Mistral 5 prefill finish");
            return false;
        }
        if (out_hiddens) {
            memcpy(out_hiddens, a->final_h_all.contents, (size_t)count * hidden * sizeof(float));
        }
        if (do_greedy && out_greedy) {
            typedef struct { uint32_t score, id; } Winner;
            const Winner *winners = (const Winner *)a->head_winners.contents;
            Winner best = {0u, (uint32_t)vocab};
            for (size_t j = 0; j < vocab_tiles; ++j) {
                Winner w = winners[j];
                if (w.score > best.score) best = w;
            }
            if (best.score == UINT32_MAX || best.id >= vocab) {
                report(error, capacity, @"Non-finite Mistral 5 prefill lm_head logit");
                return false;
            }
            *out_greedy = best.id;
        }
        return true;
    }
}

// Ultra-fast (<5 ms for 2K tokens!) exact MTP prefix KV & indexer-K cache sync using NAX!
// Because MTP has only 1 pure MQA layer, prefix tokens' KV and indexer-K caches depend
// exclusively on fuse_cat -> eagle_linear -> input_layernorm -> qkv_proj (+ idx_wk) —
// touching ZERO MXFP4 MTP experts and eliminating ~500 ms + 1.2 GiB cache churn per 2K prompt!
bool emlx_m5_prefill_mtp_kv(void *handle, const M5MtpDesc *m,
                            const float *emb_in, const float *h_in, size_t count,
                            char *error, size_t capacity) {
    @autoreleasepool {
        EmlxLinear *linear = (__bridge EmlxLinear *)handle;
        if (!count || !m || !emb_in || !h_in) {
            report(error, capacity, @"Invalid Mistral 5 prefill MTP KV sync arguments");
            return false;
        }
        EmlxM5State *m5 = m5_ensure_pipelines(linear, error, capacity);
        if (!m5) return false;
        EmlxM5PrefillArena *a = m5_prefill_ensure_psos(linear, m5, error, capacity);
        if (!a) return false;
        const M5Pipelines *p = &m5->p;
        size_t hidden = m->hidden;
        size_t qkv_stride = ((size_t)m->heads + 2u) * m->dim;
        bool has_idx = (m->has_indexer != 0u);
        id<MTLBuffer> auxBuf = (__bridge id<MTLBuffer>)m->aux_buf;
        size_t stage_cap = MIN(count, (size_t)M5PrefillSlabMax);
        id<MTLDevice> dev = linear->queue.device;
        a->streams_all  = prefill_alloc(dev, a->streams_all,  stage_cap * 2u * hidden * sizeof(float), MTLResourceStorageModeShared);
        a->x_f32        = prefill_alloc(dev, a->x_f32,        stage_cap * 2u * hidden * sizeof(float), MTLResourceStorageModePrivate);
        a->x_h          = prefill_alloc(dev, a->x_h,          stage_cap * 2u * hidden * sizeof(uint16_t), MTLResourceStorageModePrivate);
        a->qkv          = prefill_alloc(dev, a->qkv,          stage_cap * MAX(qkv_stride, hidden) * sizeof(float), MTLResourceStorageModePrivate);
        a->idx_k        = prefill_alloc(dev, a->idx_k,        stage_cap * MAX((size_t)m->idx_dim, 16u) * sizeof(float), MTLResourceStorageModePrivate);
        a->stop_zero    = prefill_alloc(dev, a->stop_zero,    256, MTLResourceStorageModeShared);
        a->invalid_flag = prefill_alloc(dev, a->invalid_flag, 256, MTLResourceStorageModeShared);
        a->dummy_sum    = prefill_alloc(dev, a->dummy_sum,    256, MTLResourceStorageModePrivate);
        if (!a->streams_all || !a->x_f32 || !a->x_h || !a->qkv || !a->stop_zero || !a->invalid_flag) {
            report(error, capacity, @"Could not allocate Mistral 5 prefill MTP scratch");
            return false;
        }
        *(uint32_t *)a->stop_zero.contents = 0u;
        *(uint32_t *)a->invalid_flag.contents = 0u;

        size_t mqa_need = (size_t)(m->base_pos + count) * 2u * m->dim *
                          (m->kv_fp16 ? sizeof(uint16_t) : sizeof(float));
        size_t idx_k_need = has_idx ? ((size_t)(m->base_pos + count) * m->idx_dim *
                          (m->kv_fp16 ? sizeof(uint16_t) : sizeof(float))) : 0u;

        id<MTLCommandBuffer> cmd = sync_command_buffer(linear->queue);
        if (!cmd) {
            report(error, capacity, @"Could not create Mistral 5 prefill MTP command buffer");
            return false;
        }
        id<MTLBlitCommandEncoder> blit = nil;
        id<MTLBuffer> old_kv = (__bridge id<MTLBuffer>)*m->kv_buf;
        id<MTLBuffer> kv_mem = m5_ensure_state_mtl3(linear, cmd, &blit, old_kv, mqa_need, true);
        id<MTLBuffer> old_ik = (has_idx && m->idx_k_buf) ? (__bridge id<MTLBuffer>)*m->idx_k_buf : nil;
        id<MTLBuffer> ik_mem = (has_idx && m->idx_k_buf)
            ? m5_ensure_state_mtl3(linear, cmd, &blit, old_ik, idx_k_need, true) : nil;
        if (!kv_mem || (has_idx && m->idx_k_buf && !ik_mem)) {
            if (blit) [blit endEncoding];
            report(error, capacity, @"Could not allocate Mistral 5 prefill MTP KV buffer");
            return false;
        }
        if (blit) [blit endEncoding];

        size_t max_chunk = stage_cap;
        for (size_t off = 0; off < count; off += max_chunk) {
            uint32_t len = (uint32_t)MIN(max_chunk, count - off);
            size_t emb_off = 0u;
            size_t h_off = (size_t)len * hidden * sizeof(float);
            memcpy((uint8_t *)a->streams_all.contents + emb_off, emb_in + off * hidden, (size_t)len * hidden * sizeof(float));
            memcpy((uint8_t *)a->streams_all.contents + h_off, h_in + off * hidden, (size_t)len * hidden * sizeof(float));

            id<MTLCommandBuffer> cbuf = (off == 0) ? cmd : sync_command_buffer(linear->queue);
            id<MTLComputeCommandEncoder> enc = cbuf ? [cbuf computeCommandEncoder] : nil;
            if (!cbuf || !enc) {
                report(error, capacity, @"Could not create Mistral 5 prefill MTP compute encoder");
                return false;
            }
            M5MtpFuseShape fs = {(uint32_t)hidden, len, m->norm_e_off, m->norm_h_off, m->eps};
            [enc setComputePipelineState:p->mtp_fuse_cat];
            [enc setBytes:&fs length:sizeof(fs) atIndex:0];
            [enc setBuffer:a->streams_all offset:emb_off atIndex:1];
            [enc setBuffer:a->streams_all offset:h_off atIndex:2];
            [enc setBuffer:auxBuf offset:0 atIndex:3];
            [enc setBuffer:a->x_f32 offset:0 atIndex:4];
            [enc setBuffer:a->invalid_flag offset:0 atIndex:5];
            [enc setBuffer:a->stop_zero offset:0 atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(len, 2, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            m5_pf_cast_f16(enc, a, a->x_f32, 0, a->x_h, 0, (size_t)len * 2u * hidden);
            if (!m5_pf_bf16(enc, a, &m->eagle_linear, a->x_h, 0, a->qkv, 0, len, error, capacity)) {
                [enc endEncoding];
                return false;
            }

            M5RmsShape rs = {(uint32_t)hidden, len, m->input_norm_off, m->eps};
            [enc setComputePipelineState:p->rms_norm_out];
            [enc setBytes:&rs length:sizeof(rs) atIndex:0];
            [enc setBuffer:a->qkv offset:0 atIndex:1];
            [enc setBuffer:auxBuf offset:0 atIndex:2];
            [enc setBuffer:a->x_f32 offset:0 atIndex:3];
            [enc setBuffer:a->invalid_flag offset:0 atIndex:4];
            [enc setBuffer:a->stop_zero offset:0 atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(len, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            m5_pf_cast_f16(enc, a, a->x_f32, 0, a->x_h, 0, (size_t)len * hidden);
            if (!m5_pf_q8(enc, a, &m->qkv_proj, a->x_h, 0, a->qkv, 0, len, error, capacity)) {
                [enc endEncoding];
                return false;
            }
            M5MqaShape ms_q = {m->heads, m->dim, (uint32_t)qkv_stride,
                               m->base_pos + (uint32_t)off, len, 0u, m->kv_fp16, 0u, m->idx_topk};
            [enc setComputePipelineState:p->mqa_write_kv];
            [enc setBytes:&ms_q length:sizeof(ms_q) atIndex:0];
            [enc setBuffer:a->qkv offset:0 atIndex:1];
            [enc setBuffer:kv_mem offset:0 atIndex:2];
            [enc setBuffer:a->stop_zero offset:0 atIndex:3];
            size_t kv_n = (size_t)len * 2u * m->dim;
            [enc dispatchThreads:MTLSizeMake(kv_n, 1, 1)
           threadsPerThreadgroup:MTLSizeMake(MIN((size_t)256, kv_n), 1, 1)];

            if (has_idx && ik_mem) {
                if (!m5_pf_bf16(enc, a, &m->idx_wk, a->x_h, 0, a->idx_k, 0, len, error, capacity)) {
                    [enc endEncoding];
                    return false;
                }
                M5IdxShape is_k = {
                    (uint32_t)hidden, m->idx_heads, m->idx_dim, m->idx_topk,
                    m->base_pos + (uint32_t)off, len, m->kv_fp16, 0u,
                    m->idx_qnorm_w_off, m->idx_qnorm_b_off, m->idx_knorm_w_off, m->idx_knorm_b_off,
                    m->idx_eps
                };
                [enc setComputePipelineState:p->idx_knorm_write];
                [enc setBytes:&is_k length:sizeof(is_k) atIndex:0];
                [enc setBuffer:a->idx_k offset:0 atIndex:1];
                [enc setBuffer:auxBuf offset:0 atIndex:2];
                [enc setBuffer:ik_mem offset:0 atIndex:3];
                [enc setBuffer:a->stop_zero offset:0 atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(len, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(SimdWidth, 1, 1)];
            }

            [enc endEncoding];
            if (!complete(linear, cbuf, error, capacity)) {
                if (kv_mem != old_kv) prefill_pool_recycle(linear, kv_mem);
                if (ik_mem && ik_mem != old_ik) prefill_pool_recycle(linear, ik_mem);
                return false;
            }
        }
        if (*(const uint32_t *)a->invalid_flag.contents != 0u) {
            if (kv_mem != old_kv) prefill_pool_recycle(linear, kv_mem);
            if (ik_mem && ik_mem != old_ik) prefill_pool_recycle(linear, ik_mem);
            report(error, capacity, @"Non-finite value in Mistral 5 prefill MTP KV sync");
            return false;
        }
        if (kv_mem != old_kv) {
            if (old_kv) {
                mtl4_untrack_buffer(old_kv);
                CFRelease(*m->kv_buf);
            }
            *m->kv_buf = (__bridge_retained void *)kv_mem;
        }
        if (has_idx && m->idx_k_buf && ik_mem != old_ik) {
            if (old_ik) {
                mtl4_untrack_buffer(old_ik);
                CFRelease(*m->idx_k_buf);
            }
            *m->idx_k_buf = (__bridge_retained void *)ik_mem;
        }
        return true;
    }
}
