// Native Metal kernels for GPU-resident Mistral Large 5 execution:
// 3-stream Wide Residual, 3-step Householder GDP linear attention, MQA full
// attention (FP32/FP16 KV + optional DSA sparse indices), stop-aware 8-bit/BF16
// projections (reusing seq8_dot / seq3_dot), and indirect 3-bit MoE (512 experts).

inline float m5_sigmoid(float x) {
    return 1.0f / (1.0f + exp(-x));
}

inline float m5_silu(float x) {
    return x * m5_sigmoid(x);
}

inline float m5_clamp_sq_relu(float x, float clamp_scale) {
    if (x <= 0.0f) return 0.0f;
    float t = clamp_scale * tanh(x / clamp_scale);
    return t * t;
}

inline float m5_decay(float logit, float dt_bias, float a_log, float decay_lb) {
    float dt = logit + dt_bias;
    float softplus = max(dt, 0.0f) + log(1.0f + exp(-fabs(dt)));
    float g = -exp(a_log) * softplus;
    if (isfinite(decay_lb)) g = max(g, decay_lb);
    return exp(g);
}

// ---------------------------------------------------------------------------
// 3-stream Wide Residual Read + RMSNorm, Standalone RMSNorm, and Write
// ---------------------------------------------------------------------------

struct M5ReadNormShape {
    uint hidden, count;
    uint logit_off, norm_off;
    float eps;
};

kernel void m5_wide_read_norm(constant M5ReadNormShape &s [[buffer(0)]],
                              device const float *streams [[buffer(1)]],
                              device const float *aux [[buffer(2)]],
                              device float *out [[buffer(3)]],
                              device atomic_uint *invalid [[buffer(4)]],
                              device const uint *stop [[buffer(5)]],
                              uint token [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]],
                              uint sg [[simdgroup_index_in_threadgroup]]) {
    if (*stop || token >= s.count) return;
    threadgroup float partials[8], inv;
    float g0 = m5_sigmoid(aux[s.logit_off + 0u]);
    float g1 = m5_sigmoid(aux[s.logit_off + 1u]);
    float g2 = m5_sigmoid(aux[s.logit_off + 2u]);
    uint h4 = s.hidden >> 2;
    device const float4 *s0 = reinterpret_cast<device const float4 *>(streams + ulong(token) * 3u * s.hidden);
    device const float4 *s1 = s0 + h4;
    device const float4 *s2 = s1 + h4;
    device const float4 *w4 = reinterpret_cast<device const float4 *>(aux + s.norm_off);
    device float4 *o4 = reinterpret_cast<device float4 *>(out + ulong(token) * s.hidden);

    if (h4 <= 1536u) {
        float4 vals[6];
        float sum_sq = 0.0f;
        #pragma clang loop unroll(full)
        for (uint k = 0; k < 6u; ++k) {
            uint i = tid + k * 256u;
            if (i < h4) {
                float4 v = g0 * s0[i] + g1 * s1[i] + g2 * s2[i];
                vals[k] = v;
                sum_sq += dot(v, v);
            }
        }
        float sg_sum = simd_sum(sum_sq);
        if (lane == 0) partials[sg] = sg_sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
            float tot = simd_sum(lane < 8u ? partials[lane] : 0.0f);
            if (lane == 0) {
                if (!isfinite(tot)) atomic_fetch_or_explicit(invalid, 1u << (token & 31u), memory_order_relaxed);
                inv = rsqrt(tot / float(s.hidden) + s.eps);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv_v = inv;
        bool bad = false;
        #pragma clang loop unroll(full)
        for (uint k = 0; k < 6u; ++k) {
            uint i = tid + k * 256u;
            if (i < h4) {
                float4 y = vals[k] * inv_v * w4[i];
                bad |= !isfinite(y.x) || !isfinite(y.y) || !isfinite(y.z) || !isfinite(y.w);
                o4[i] = y;
            }
        }
        if (simd_any(bad) && lane == 0) atomic_fetch_or_explicit(invalid, 1u << (token & 31u), memory_order_relaxed);
        return;
    }

    float sum_sq = 0.0f;
    for (uint i = tid; i < h4; i += 256u) {
        float4 v = g0 * s0[i] + g1 * s1[i] + g2 * s2[i];
        o4[i] = v;
        sum_sq += dot(v, v);
    }
    float sg_sum = simd_sum(sum_sq);
    if (lane == 0) partials[sg] = sg_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float tot = simd_sum(lane < 8u ? partials[lane] : 0.0f);
        if (lane == 0) {
            if (!isfinite(tot)) atomic_fetch_or_explicit(invalid, 1u << (token & 31u), memory_order_relaxed);
            inv = rsqrt(tot / float(s.hidden) + s.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_v = inv;
    bool bad = false;
    for (uint i = tid; i < h4; i += 256u) {
        float4 y = o4[i] * inv_v * w4[i];
        bad |= !isfinite(y.x) || !isfinite(y.y) || !isfinite(y.z) || !isfinite(y.w);
        o4[i] = y;
    }
    if (simd_any(bad) && lane == 0) atomic_fetch_or_explicit(invalid, 1u << (token & 31u), memory_order_relaxed);
}

struct M5RmsShape {
    uint width, count, norm_off;
    float eps;
};

kernel void m5_rms_norm(constant M5RmsShape &s [[buffer(0)]],
                        device float *x [[buffer(1)]],
                        device const float *aux [[buffer(2)]],
                        device atomic_uint *invalid [[buffer(3)]],
                        device const uint *stop [[buffer(4)]],
                        uint token [[threadgroup_position_in_grid]],
                        uint tid [[thread_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]],
                        uint sg [[simdgroup_index_in_threadgroup]]) {
    if (*stop || token >= s.count) return;
    threadgroup float partials[8], inv;
    uint w4 = s.width >> 2;
    device float4 *x4 = reinterpret_cast<device float4 *>(x + ulong(token) * s.width);
    device const float4 *wt4 = reinterpret_cast<device const float4 *>(aux + s.norm_off);
    float sum_sq = 0.0f;
    for (uint i = tid; i < w4; i += 256u) {
        float4 v = x4[i];
        sum_sq += dot(v, v);
    }
    float sg_sum = simd_sum(sum_sq);
    if (lane == 0) partials[sg] = sg_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float tot = simd_sum(lane < 8u ? partials[lane] : 0.0f);
        if (lane == 0) {
            if (!isfinite(tot)) atomic_fetch_or_explicit(invalid, 1u << (token & 31u), memory_order_relaxed);
            inv = rsqrt(tot / float(s.width) + s.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_v = inv;
    bool bad = false;
    for (uint i = tid; i < w4; i += 256u) {
        float4 y = x4[i] * inv_v * wt4[i];
        bad |= !isfinite(y.x) || !isfinite(y.y) || !isfinite(y.z) || !isfinite(y.w);
        x4[i] = y;
    }
    if (simd_any(bad) && lane == 0) atomic_fetch_or_explicit(invalid, 1u << (token & 31u), memory_order_relaxed);
}

struct M5WriteShape {
    uint hidden, count;
    uint write_off, ret_off;
    uint has_extra;
    float max_forget;
};

kernel void m5_wide_write(constant M5WriteShape &s [[buffer(0)]],
                          device float *streams [[buffer(1)]],
                          device const float *aux [[buffer(2)]],
                          device const float *update [[buffer(3)]],
                          device const float *extra [[buffer(4)]],
                          device atomic_uint *invalid [[buffer(5)]],
                          device const uint *stop [[buffer(6)]],
                          uint gid [[thread_position_in_grid]]) {
    if (*stop) return;
    uint h4 = s.hidden >> 2;
    uint total = s.count * h4;
    if (gid >= total) return;
    uint token = gid / h4;
    uint col4 = gid - token * h4;
    float4 u = reinterpret_cast<device const float4 *>(update + ulong(token) * s.hidden)[col4];
    if (s.has_extra) {
        u += reinterpret_cast<device const float4 *>(extra + ulong(token) * s.hidden)[col4];
    }
    bool bad = !isfinite(u.x) || !isfinite(u.y) || !isfinite(u.z) || !isfinite(u.w);
    device float4 *st = reinterpret_cast<device float4 *>(streams + ulong(token) * 3u * s.hidden);
    #pragma clang loop unroll(full)
    for (uint k = 0; k < 3u; ++k) {
        float keep = 1.0f - s.max_forget * m5_sigmoid(-aux[s.ret_off + k]);
        float gain = 2.0f * m5_sigmoid(aux[s.write_off + k]);
        float4 v = keep * st[k * h4 + col4] + gain * u;
        bad |= !isfinite(v.x) || !isfinite(v.y) || !isfinite(v.z) || !isfinite(v.w);
        st[k * h4 + col4] = v;
    }
    if (bad) atomic_fetch_or_explicit(invalid, 1u << (token & 31u), memory_order_relaxed);
}

// Fused 3-stream Wide Residual Write + next Read+RMSNorm (eliminates 1 full GPU
// barrier and 1 complete streams DRAM round-trip between attention and FFN!).
struct M5WriteReadShape {
    uint hidden, count;
    uint write_off, ret_off, read_off, norm_off;
    float max_forget, eps;
};

kernel void m5_wide_write_read_norm(constant M5WriteReadShape &s [[buffer(0)]],
                                    device float *streams [[buffer(1)]],
                                    device const float *aux [[buffer(2)]],
                                    device const float *update [[buffer(3)]],
                                    device float *out [[buffer(4)]],
                                    device atomic_uint *invalid [[buffer(5)]],
                                    device const uint *stop [[buffer(6)]],
                                    uint token [[threadgroup_position_in_grid]],
                                    uint tid [[thread_index_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]],
                                    uint sg [[simdgroup_index_in_threadgroup]]) {
    if (*stop || token >= s.count) return;
    threadgroup float partials[8], inv;
    float keep0 = 1.0f - s.max_forget * m5_sigmoid(-aux[s.ret_off + 0u]);
    float keep1 = 1.0f - s.max_forget * m5_sigmoid(-aux[s.ret_off + 1u]);
    float keep2 = 1.0f - s.max_forget * m5_sigmoid(-aux[s.ret_off + 2u]);
    float gain0 = 2.0f * m5_sigmoid(aux[s.write_off + 0u]);
    float gain1 = 2.0f * m5_sigmoid(aux[s.write_off + 1u]);
    float gain2 = 2.0f * m5_sigmoid(aux[s.write_off + 2u]);
    float g0 = m5_sigmoid(aux[s.read_off + 0u]);
    float g1 = m5_sigmoid(aux[s.read_off + 1u]);
    float g2 = m5_sigmoid(aux[s.read_off + 2u]);

    uint h4 = s.hidden >> 2;
    device float4 *s0 = reinterpret_cast<device float4 *>(streams + ulong(token) * 3u * s.hidden);
    device float4 *s1 = s0 + h4;
    device float4 *s2 = s1 + h4;
    device const float4 *u4 = reinterpret_cast<device const float4 *>(update + ulong(token) * s.hidden);
    device const float4 *w4 = reinterpret_cast<device const float4 *>(aux + s.norm_off);
    device float4 *o4 = reinterpret_cast<device float4 *>(out + ulong(token) * s.hidden);

    float4 vals[6];
    float sum_sq = 0.0f;
    bool bad = false;
    #pragma clang loop unroll(full)
    for (uint k = 0; k < 6u; ++k) {
        uint i = tid + k * 256u;
        if (i < h4) {
            float4 u = u4[i];
            float4 ns0 = keep0 * s0[i] + gain0 * u;
            float4 ns1 = keep1 * s1[i] + gain1 * u;
            float4 ns2 = keep2 * s2[i] + gain2 * u;
            s0[i] = ns0;
            s1[i] = ns1;
            s2[i] = ns2;
            float4 v = g0 * ns0 + g1 * ns1 + g2 * ns2;
            vals[k] = v;
            sum_sq += dot(v, v);
        }
    }
    float sg_sum = simd_sum(sum_sq);
    if (lane == 0) partials[sg] = sg_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float tot = simd_sum(lane < 8u ? partials[lane] : 0.0f);
        if (lane == 0) {
            if (!isfinite(tot)) atomic_fetch_or_explicit(invalid, 1u << (token & 31u), memory_order_relaxed);
            inv = rsqrt(tot / float(s.hidden) + s.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_v = inv;
    #pragma clang loop unroll(full)
    for (uint k = 0; k < 6u; ++k) {
        uint i = tid + k * 256u;
        if (i < h4) {
            float4 y = vals[k] * inv_v * w4[i];
            bad |= !isfinite(y.x) || !isfinite(y.y) || !isfinite(y.z) || !isfinite(y.w);
            o4[i] = y;
        }
    }
    if (simd_any(bad) && lane == 0) atomic_fetch_or_explicit(invalid, 1u << (token & 31u), memory_order_relaxed);
}

// ---------------------------------------------------------------------------
// Stop-aware 8-bit g64, BF16, and Greedy-Tile wrappers (reusing seq8_dot)
// ---------------------------------------------------------------------------

struct M5ProjShape {
    uint cols, rows;
    float clamp_scale; // > 0 applies clamped squared ReLU inline
    uint pad;
};

template <uint N>
inline void m5_q8_pairs_run(device const float *x, device const uchar *weights,
                            device const ushort *scales, device const ushort *biases,
                            device float *y, constant M5ProjShape &s, uint row, uint lane) {
    Seq8Row tile[2] = {
        seq8_row(weights, scales, biases, s.cols, row),
        seq8_row(weights, scales, biases, s.cols, row + 1u),
    };
    float sum[N][2] = {};
    if (N <= 2 && s.cols % 512 == 0) seq8_dot<2, N, 2>(x, tile, s.cols, lane, sum);
    else seq8_dot<2, N, 1>(x, tile, s.cols, lane, sum);
    if (lane == 0) {
        for (uint i = 0; i < N; ++i) {
            float v0 = sum[i][0], v1 = sum[i][1];
            if (s.clamp_scale > 0.0f) {
                v0 = m5_clamp_sq_relu(v0, s.clamp_scale);
                v1 = m5_clamp_sq_relu(v1, s.clamp_scale);
            }
            y[ulong(i) * s.rows + row] = v0;
            y[ulong(i) * s.rows + row + 1u] = v1;
        }
    }
}

kernel void m5_q8_pairs(device const float *x [[buffer(0)]],
                        device const uchar *weights [[buffer(1)]],
                        device float *y [[buffer(2)]],
                        constant M5ProjShape &s [[buffer(3)]],
                        device const ushort *scales [[buffer(4)]],
                        device const ushort *biases [[buffer(5)]],
                        device const uint *stop [[buffer(6)]],
                        uint3 pos [[thread_position_in_grid]],
                        uint lane [[thread_index_in_simdgroup]]) {
    if (*stop) return;
    uint row = (pos.x / 32u) * 2u;
    if (row >= s.rows) return;
    uint first = pos.y * PairTile;
    x += ulong(first) * s.cols;
    y += ulong(first) * s.rows;
    if (PairTile == 8) m5_q8_pairs_run<8>(x, weights, scales, biases, y, s, row, lane);
    else if (PairTile == 7) m5_q8_pairs_run<7>(x, weights, scales, biases, y, s, row, lane);
    else if (PairTile == 6) m5_q8_pairs_run<6>(x, weights, scales, biases, y, s, row, lane);
    else if (PairTile == 5) m5_q8_pairs_run<5>(x, weights, scales, biases, y, s, row, lane);
    else if (PairTile == 4) m5_q8_pairs_run<4>(x, weights, scales, biases, y, s, row, lane);
    else if (PairTile == 3) m5_q8_pairs_run<3>(x, weights, scales, biases, y, s, row, lane);
    else if (PairTile == 2) m5_q8_pairs_run<2>(x, weights, scales, biases, y, s, row, lane);
    else m5_q8_pairs_run<1>(x, weights, scales, biases, y, s, row, lane);
}

// High-bandwidth 16-byte uint4 coalesced 4-row-per-SIMD 8-bit g64 GEMV/GEMM
// (cols % 512 == 0, rows % 4 == 0). Each lane owns 16 contiguous bytes in ONE
// group (g = col/64 + (lane>>2)): halves load instructions, halves scale/bias
// loads, and shares activation loads + sx across 4 output rows!
template <uint N>
inline void m5_q8_quads512_run(device const float *x, device const uchar *weights,
                               device const ushort *scales, device const ushort *biases,
                               device float *y, constant M5ProjShape &s, uint row, uint lane) {
    uint lg = lane >> 2;
    uint cols4 = s.cols >> 2;
    ulong w16_stride = s.cols >> 4;
    ulong p_stride = s.cols >> 6;
    auto w0 = reinterpret_cast<device const uint4 *>(weights + ulong(row) * s.cols);
    auto w1 = w0 + w16_stride;
    auto w2 = w1 + w16_stride;
    auto w3 = w2 + w16_stride;
    auto s0 = scales + ulong(row) * p_stride;
    auto b0 = biases + ulong(row) * p_stride;
    auto x4 = reinterpret_cast<device const float4 *>(x);
    float sum[N][4] = {};
    for (uint col = 0; col < s.cols; col += 512u) {
        uint wi = (col >> 4) + lane;
        uint gi = (col >> 6) + lg;
        uint4 p0 = w0[wi], p1 = w1[wi], p2 = w2[wi], p3 = w3[wi];
        float sc0 = unpack_bf16_1(s0[gi]),                   bi0 = unpack_bf16_1(b0[gi]);
        float sc1 = unpack_bf16_1(s0[p_stride + gi]),        bi1 = unpack_bf16_1(b0[p_stride + gi]);
        float sc2 = unpack_bf16_1(s0[2u * p_stride + gi]),   bi2 = unpack_bf16_1(b0[2u * p_stride + gi]);
        float sc3 = unpack_bf16_1(s0[3u * p_stride + gi]),   bi3 = unpack_bf16_1(b0[3u * p_stride + gi]);
        uint xoff4 = (col >> 2) + lane * 4u;
        if constexpr (N == 1) {
            device const float4 *xi = x4 + xoff4;
            float4 xa = xi[0], xb = xi[1], xc = xi[2], xd = xi[3];
            float sx = ((xa.x + xa.y) + (xa.z + xa.w)) + ((xb.x + xb.y) + (xb.z + xb.w))
                     + ((xc.x + xc.y) + (xc.z + xc.w)) + ((xd.x + xd.y) + (xd.z + xd.w));
            float d0 = dot(float4(as_type<uchar4>(p0.x)), xa) + dot(float4(as_type<uchar4>(p0.y)), xb)
                     + dot(float4(as_type<uchar4>(p0.z)), xc) + dot(float4(as_type<uchar4>(p0.w)), xd);
            float d1 = dot(float4(as_type<uchar4>(p1.x)), xa) + dot(float4(as_type<uchar4>(p1.y)), xb)
                     + dot(float4(as_type<uchar4>(p1.z)), xc) + dot(float4(as_type<uchar4>(p1.w)), xd);
            float d2 = dot(float4(as_type<uchar4>(p2.x)), xa) + dot(float4(as_type<uchar4>(p2.y)), xb)
                     + dot(float4(as_type<uchar4>(p2.z)), xc) + dot(float4(as_type<uchar4>(p2.w)), xd);
            float d3 = dot(float4(as_type<uchar4>(p3.x)), xa) + dot(float4(as_type<uchar4>(p3.y)), xb)
                     + dot(float4(as_type<uchar4>(p3.z)), xc) + dot(float4(as_type<uchar4>(p3.w)), xd);
            sum[0][0] = fma(d0, sc0, fma(sx, bi0, sum[0][0]));
            sum[0][1] = fma(d1, sc1, fma(sx, bi1, sum[0][1]));
            sum[0][2] = fma(d2, sc2, fma(sx, bi2, sum[0][2]));
            sum[0][3] = fma(d3, sc3, fma(sx, bi3, sum[0][3]));
        } else {
            // Hoist uchar4->float4 unpacks ONCE per row across all N tokens (eliminates 4x redundant ALU!).
            float sx[N];
            #pragma clang loop unroll(full)
            for (uint i = 0; i < N; ++i) {
                device const float4 *xi = x4 + ulong(i) * cols4 + xoff4;
                float4 xa = xi[0], xb = xi[1], xc = xi[2], xd = xi[3];
                sx[i] = ((xa.x + xa.y) + (xa.z + xa.w)) + ((xb.x + xb.y) + (xb.z + xb.w))
                      + ((xc.x + xc.y) + (xc.z + xc.w)) + ((xd.x + xd.y) + (xd.z + xd.w));
            }
            {
                float4 wa = float4(as_type<uchar4>(p0.x)), wb = float4(as_type<uchar4>(p0.y)),
                       wc = float4(as_type<uchar4>(p0.z)), wd = float4(as_type<uchar4>(p0.w));
                #pragma clang loop unroll(full)
                for (uint i = 0; i < N; ++i) {
                    device const float4 *xi = x4 + ulong(i) * cols4 + xoff4;
                    float d = dot(wa, xi[0]) + dot(wb, xi[1]) + dot(wc, xi[2]) + dot(wd, xi[3]);
                    sum[i][0] = fma(d, sc0, fma(sx[i], bi0, sum[i][0]));
                }
            }
            {
                float4 wa = float4(as_type<uchar4>(p1.x)), wb = float4(as_type<uchar4>(p1.y)),
                       wc = float4(as_type<uchar4>(p1.z)), wd = float4(as_type<uchar4>(p1.w));
                #pragma clang loop unroll(full)
                for (uint i = 0; i < N; ++i) {
                    device const float4 *xi = x4 + ulong(i) * cols4 + xoff4;
                    float d = dot(wa, xi[0]) + dot(wb, xi[1]) + dot(wc, xi[2]) + dot(wd, xi[3]);
                    sum[i][1] = fma(d, sc1, fma(sx[i], bi1, sum[i][1]));
                }
            }
            {
                float4 wa = float4(as_type<uchar4>(p2.x)), wb = float4(as_type<uchar4>(p2.y)),
                       wc = float4(as_type<uchar4>(p2.z)), wd = float4(as_type<uchar4>(p2.w));
                #pragma clang loop unroll(full)
                for (uint i = 0; i < N; ++i) {
                    device const float4 *xi = x4 + ulong(i) * cols4 + xoff4;
                    float d = dot(wa, xi[0]) + dot(wb, xi[1]) + dot(wc, xi[2]) + dot(wd, xi[3]);
                    sum[i][2] = fma(d, sc2, fma(sx[i], bi2, sum[i][2]));
                }
            }
            {
                float4 wa = float4(as_type<uchar4>(p3.x)), wb = float4(as_type<uchar4>(p3.y)),
                       wc = float4(as_type<uchar4>(p3.z)), wd = float4(as_type<uchar4>(p3.w));
                #pragma clang loop unroll(full)
                for (uint i = 0; i < N; ++i) {
                    device const float4 *xi = x4 + ulong(i) * cols4 + xoff4;
                    float d = dot(wa, xi[0]) + dot(wb, xi[1]) + dot(wc, xi[2]) + dot(wd, xi[3]);
                    sum[i][3] = fma(d, sc3, fma(sx[i], bi3, sum[i][3]));
                }
            }
        }
    }
    #pragma clang loop unroll(full)
    for (uint i = 0; i < N; ++i) {
        #pragma clang loop unroll(full)
        for (uint r = 0; r < 4u; ++r) sum[i][r] = simd_sum(sum[i][r]);
    }
    if (lane == 0) {
        for (uint i = 0; i < N; ++i) {
            device float *ym = y + ulong(i) * s.rows + row;
            #pragma clang loop unroll(full)
            for (uint r = 0; r < 4u; ++r) {
                float v = sum[i][r];
                if (s.clamp_scale > 0.0f) v = m5_clamp_sq_relu(v, s.clamp_scale);
                ym[r] = v;
            }
        }
    }
}

// High-occupancy 16-byte uint4 coalesced 2-row-per-SIMD 8-bit g64 GEMV/GEMM
// (cols % 512 == 0, rows % 2 == 0). Doubles SIMD occupancy on medium-width
// projections (rows 2048..4608) and supports PairTile up to 8 with zero spills!
template <uint N>
inline void m5_q8_pairs512_run(device const float *x, device const uchar *weights,
                               device const ushort *scales, device const ushort *biases,
                               device float *y, constant M5ProjShape &s, uint row, uint lane) {
    uint lg = lane >> 2;
    uint cols4 = s.cols >> 2;
    ulong w16_stride = s.cols >> 4;
    ulong p_stride = s.cols >> 6;
    auto w0 = reinterpret_cast<device const uint4 *>(weights + ulong(row) * s.cols);
    auto w1 = w0 + w16_stride;
    auto s0 = scales + ulong(row) * p_stride;
    auto b0 = biases + ulong(row) * p_stride;
    auto x4 = reinterpret_cast<device const float4 *>(x);
    float sum[N][2] = {};
    for (uint col = 0; col < s.cols; col += 512u) {
        uint wi = (col >> 4) + lane;
        uint gi = (col >> 6) + lg;
        uint4 p0 = w0[wi], p1 = w1[wi];
        float sc0 = unpack_bf16_1(s0[gi]),             bi0 = unpack_bf16_1(b0[gi]);
        float sc1 = unpack_bf16_1(s0[p_stride + gi]),  bi1 = unpack_bf16_1(b0[p_stride + gi]);
        uint xoff4 = (col >> 2) + lane * 4u;
        if constexpr (N == 1) {
            device const float4 *xi = x4 + xoff4;
            float4 xa = xi[0], xb = xi[1], xc = xi[2], xd = xi[3];
            float sx = ((xa.x + xa.y) + (xa.z + xa.w)) + ((xb.x + xb.y) + (xb.z + xb.w))
                     + ((xc.x + xc.y) + (xc.z + xc.w)) + ((xd.x + xd.y) + (xd.z + xd.w));
            float d0 = dot(float4(as_type<uchar4>(p0.x)), xa) + dot(float4(as_type<uchar4>(p0.y)), xb)
                     + dot(float4(as_type<uchar4>(p0.z)), xc) + dot(float4(as_type<uchar4>(p0.w)), xd);
            float d1 = dot(float4(as_type<uchar4>(p1.x)), xa) + dot(float4(as_type<uchar4>(p1.y)), xb)
                     + dot(float4(as_type<uchar4>(p1.z)), xc) + dot(float4(as_type<uchar4>(p1.w)), xd);
            sum[0][0] = fma(d0, sc0, fma(sx, bi0, sum[0][0]));
            sum[0][1] = fma(d1, sc1, fma(sx, bi1, sum[0][1]));
        } else {
            float sx[N];
            #pragma clang loop unroll(full)
            for (uint i = 0; i < N; ++i) {
                device const float4 *xi = x4 + ulong(i) * cols4 + xoff4;
                float4 xa = xi[0], xb = xi[1], xc = xi[2], xd = xi[3];
                sx[i] = ((xa.x + xa.y) + (xa.z + xa.w)) + ((xb.x + xb.y) + (xb.z + xb.w))
                      + ((xc.x + xc.y) + (xc.z + xc.w)) + ((xd.x + xd.y) + (xd.z + xd.w));
            }
            {
                float4 wa = float4(as_type<uchar4>(p0.x)), wb = float4(as_type<uchar4>(p0.y)),
                       wc = float4(as_type<uchar4>(p0.z)), wd = float4(as_type<uchar4>(p0.w));
                #pragma clang loop unroll(full)
                for (uint i = 0; i < N; ++i) {
                    device const float4 *xi = x4 + ulong(i) * cols4 + xoff4;
                    float d = dot(wa, xi[0]) + dot(wb, xi[1]) + dot(wc, xi[2]) + dot(wd, xi[3]);
                    sum[i][0] = fma(d, sc0, fma(sx[i], bi0, sum[i][0]));
                }
            }
            {
                float4 wa = float4(as_type<uchar4>(p1.x)), wb = float4(as_type<uchar4>(p1.y)),
                       wc = float4(as_type<uchar4>(p1.z)), wd = float4(as_type<uchar4>(p1.w));
                #pragma clang loop unroll(full)
                for (uint i = 0; i < N; ++i) {
                    device const float4 *xi = x4 + ulong(i) * cols4 + xoff4;
                    float d = dot(wa, xi[0]) + dot(wb, xi[1]) + dot(wc, xi[2]) + dot(wd, xi[3]);
                    sum[i][1] = fma(d, sc1, fma(sx[i], bi1, sum[i][1]));
                }
            }
        }
    }
    #pragma clang loop unroll(full)
    for (uint i = 0; i < N; ++i) {
        sum[i][0] = simd_sum(sum[i][0]);
        sum[i][1] = simd_sum(sum[i][1]);
    }
    if (lane == 0) {
        for (uint i = 0; i < N; ++i) {
            device float *ym = y + ulong(i) * s.rows + row;
            float v0 = sum[i][0], v1 = sum[i][1];
            if (s.clamp_scale > 0.0f) {
                v0 = m5_clamp_sq_relu(v0, s.clamp_scale);
                v1 = m5_clamp_sq_relu(v1, s.clamp_scale);
            }
            ym[0] = v0;
            ym[1] = v1;
        }
    }
}

kernel void m5_q8_pairs512(device const float *x [[buffer(0)]],
                           device const uchar *weights [[buffer(1)]],
                           device float *y [[buffer(2)]],
                           constant M5ProjShape &s [[buffer(3)]],
                           device const ushort *scales [[buffer(4)]],
                           device const ushort *biases [[buffer(5)]],
                           device const uint *stop [[buffer(6)]],
                           uint3 pos [[thread_position_in_grid]],
                           uint lane [[thread_index_in_simdgroup]]) {
    if (*stop) return;
    uint row = (pos.x / 32u) * 2u;
    if (row >= s.rows) return;
    uint first = pos.y * PairTile;
    x += ulong(first) * s.cols;
    y += ulong(first) * s.rows;
    if (PairTile == 8) m5_q8_pairs512_run<8>(x, weights, scales, biases, y, s, row, lane);
    else if (PairTile == 7) m5_q8_pairs512_run<7>(x, weights, scales, biases, y, s, row, lane);
    else if (PairTile == 6) m5_q8_pairs512_run<6>(x, weights, scales, biases, y, s, row, lane);
    else if (PairTile == 5) m5_q8_pairs512_run<5>(x, weights, scales, biases, y, s, row, lane);
    else if (PairTile == 4) m5_q8_pairs512_run<4>(x, weights, scales, biases, y, s, row, lane);
    else if (PairTile == 3) m5_q8_pairs512_run<3>(x, weights, scales, biases, y, s, row, lane);
    else if (PairTile == 2) m5_q8_pairs512_run<2>(x, weights, scales, biases, y, s, row, lane);
    else m5_q8_pairs512_run<1>(x, weights, scales, biases, y, s, row, lane);
}

kernel void m5_q8_quads512(device const float *x [[buffer(0)]],
                           device const uchar *weights [[buffer(1)]],
                           device float *y [[buffer(2)]],
                           constant M5ProjShape &s [[buffer(3)]],
                           device const ushort *scales [[buffer(4)]],
                           device const ushort *biases [[buffer(5)]],
                           device const uint *stop [[buffer(6)]],
                           uint3 pos [[thread_position_in_grid]],
                           uint lane [[thread_index_in_simdgroup]]) {
    if (*stop) return;
    uint row = (pos.x / 32u) * 4u;
    if (row >= s.rows) return;
    uint first = pos.y * PairTile;
    x += ulong(first) * s.cols;
    y += ulong(first) * s.rows;
    if (PairTile == 8) m5_q8_quads512_run<8>(x, weights, scales, biases, y, s, row, lane);
    else if (PairTile == 7) m5_q8_quads512_run<7>(x, weights, scales, biases, y, s, row, lane);
    else if (PairTile == 6) m5_q8_quads512_run<6>(x, weights, scales, biases, y, s, row, lane);
    else if (PairTile == 5) m5_q8_quads512_run<5>(x, weights, scales, biases, y, s, row, lane);
    else if (PairTile == 4) m5_q8_quads512_run<4>(x, weights, scales, biases, y, s, row, lane);
    else if (PairTile == 3) m5_q8_quads512_run<3>(x, weights, scales, biases, y, s, row, lane);
    else if (PairTile == 2) m5_q8_quads512_run<2>(x, weights, scales, biases, y, s, row, lane);
    else m5_q8_quads512_run<1>(x, weights, scales, biases, y, s, row, lane);
}

template <uint N>
inline void m5_q8_k4_run(device const float *x, device const uchar *weights,
                         device const ushort *scales, device const ushort *biases,
                         device float *y, constant M5ProjShape &s, uint row, uint lane, uint sg,
                         threadgroup float (*partials)[8]) {
    uint chunk = s.cols / 4u;
    uint start = sg * chunk;
    auto w8 = reinterpret_cast<device const uint2 *>(weights + ulong(row) * s.cols);
    auto a = scales + ulong(row) * (s.cols >> 6);
    auto b = biases + ulong(row) * (s.cols >> 6);
    auto x4 = reinterpret_cast<device const float4 *>(x);
    uint cols4 = s.cols >> 2;
    uint lg = lane >> 3;
    float sum[N] = {};
    for (uint col = start; col < start + chunk; col += 256u) {
        uint2 p = w8[(col >> 3) + lane];
        uint gi = (col >> 6) + lg;
        float sc = unpack_bf16_1(a[gi]);
        float bi = unpack_bf16_1(b[gi]);
        float4 wa = fma(float4(as_type<uchar4>(p.x)), sc, bi);
        float4 wb = fma(float4(as_type<uchar4>(p.y)), sc, bi);
        uint xoff4 = (col >> 2) + lane * 2u;
        #pragma clang loop unroll(full)
        for (uint m = 0; m < N; ++m) {
            sum[m] += dot(wa, x4[ulong(m) * cols4 + xoff4])
                    + dot(wb, x4[ulong(m) * cols4 + xoff4 + 1u]);
        }
    }
    #pragma clang loop unroll(full)
    for (uint m = 0; m < N; ++m) {
        float sg_val = simd_sum(sum[m]);
        if (lane == 0) partials[sg][m] = sg_val;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && lane < N) {
        float total = (partials[0][lane] + partials[1][lane]) + (partials[2][lane] + partials[3][lane]);
        if (s.clamp_scale > 0.0f) total = m5_clamp_sq_relu(total, s.clamp_scale);
        y[ulong(lane) * s.rows + row] = total;
    }
}

kernel void m5_q8_k4(device const float *x [[buffer(0)]],
                     device const uchar *weights [[buffer(1)]],
                     device float *y [[buffer(2)]],
                     constant M5ProjShape &s [[buffer(3)]],
                     device const ushort *scales [[buffer(4)]],
                     device const ushort *biases [[buffer(5)]],
                     device const uint *stop [[buffer(6)]],
                     uint2 group [[threadgroup_position_in_grid]],
                     uint lane [[thread_index_in_simdgroup]],
                     uint sg [[simdgroup_index_in_threadgroup]]) {
    if (*stop) return;
    threadgroup float partials[4][8];
    uint row = group.x;
    if (row >= s.rows) return;
    uint first = group.y * PairTile;
    x += ulong(first) * s.cols;
    y += ulong(first) * s.rows;
    if (PairTile == 8) m5_q8_k4_run<8>(x, weights, scales, biases, y, s, row, lane, sg, partials);
    else if (PairTile == 7) m5_q8_k4_run<7>(x, weights, scales, biases, y, s, row, lane, sg, partials);
    else if (PairTile == 6) m5_q8_k4_run<6>(x, weights, scales, biases, y, s, row, lane, sg, partials);
    else if (PairTile == 5) m5_q8_k4_run<5>(x, weights, scales, biases, y, s, row, lane, sg, partials);
    else if (PairTile == 4) m5_q8_k4_run<4>(x, weights, scales, biases, y, s, row, lane, sg, partials);
    else if (PairTile == 3) m5_q8_k4_run<3>(x, weights, scales, biases, y, s, row, lane, sg, partials);
    else if (PairTile == 2) m5_q8_k4_run<2>(x, weights, scales, biases, y, s, row, lane, sg, partials);
    else m5_q8_k4_run<1>(x, weights, scales, biases, y, s, row, lane, sg, partials);
}

template <uint N>
inline void m5_bf16_k4_run(device const float *x, device const ushort *weights,
                           device float *y, constant M5ProjShape &s, uint row, uint lane, uint sg,
                           threadgroup float (*partials)[8]) {
    uint chunk4 = s.cols >> 4;
    uint start4 = sg * chunk4;
    uint cols4 = s.cols >> 2;
    auto w4 = reinterpret_cast<device const ushort4 *>(weights + ulong(row) * s.cols);
    auto x4 = reinterpret_cast<device const float4 *>(x);
    float sum[N] = {};
    for (uint c4 = start4 + lane; c4 < start4 + chunk4; c4 += 32u) {
        ushort4 bv = w4[c4];
#if __METAL_VERSION__ >= 310
        float4 wv = float4(as_type<bfloat4>(bv));
#else
        float4 wv = float4(unpack_bf16_1(bv.x), unpack_bf16_1(bv.y),
                           unpack_bf16_1(bv.z), unpack_bf16_1(bv.w));
#endif
        #pragma clang loop unroll(full)
        for (uint m = 0; m < N; ++m) {
            sum[m] += dot(wv, x4[ulong(m) * cols4 + c4]);
        }
    }
    #pragma clang loop unroll(full)
    for (uint m = 0; m < N; ++m) {
        float sg_val = simd_sum(sum[m]);
        if (lane == 0) partials[sg][m] = sg_val;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && lane < N) {
        float total = (partials[0][lane] + partials[1][lane]) + (partials[2][lane] + partials[3][lane]);
        y[ulong(lane) * s.rows + row] = total;
    }
}

kernel void m5_bf16_k4(device const float *x [[buffer(0)]],
                       device const ushort *weights [[buffer(1)]],
                       device float *y [[buffer(2)]],
                       constant M5ProjShape &s [[buffer(3)]],
                       device const uint *stop [[buffer(4)]],
                       uint2 group [[threadgroup_position_in_grid]],
                       uint lane [[thread_index_in_simdgroup]],
                       uint sg [[simdgroup_index_in_threadgroup]]) {
    if (*stop) return;
    threadgroup float partials[4][8];
    uint row = group.x;
    if (row >= s.rows) return;
    uint first = group.y * PairTile;
    x += ulong(first) * s.cols;
    y += ulong(first) * s.rows;
    if (PairTile == 8) m5_bf16_k4_run<8>(x, weights, y, s, row, lane, sg, partials);
    else if (PairTile == 7) m5_bf16_k4_run<7>(x, weights, y, s, row, lane, sg, partials);
    else if (PairTile == 6) m5_bf16_k4_run<6>(x, weights, y, s, row, lane, sg, partials);
    else if (PairTile == 5) m5_bf16_k4_run<5>(x, weights, y, s, row, lane, sg, partials);
    else if (PairTile == 4) m5_bf16_k4_run<4>(x, weights, y, s, row, lane, sg, partials);
    else if (PairTile == 3) m5_bf16_k4_run<3>(x, weights, y, s, row, lane, sg, partials);
    else if (PairTile == 2) m5_bf16_k4_run<2>(x, weights, y, s, row, lane, sg, partials);
    else m5_bf16_k4_run<1>(x, weights, y, s, row, lane, sg, partials);
}

template <uint N>
inline void m5_bf16_pairs_run(device const float *x, device const ushort *weights,
                              device float *y, constant M5ProjShape &s, uint row, uint lane) {
    uint cols4 = s.cols >> 2;
    ulong w16_stride = s.cols >> 3;
    auto w0 = reinterpret_cast<device const uint4 *>(weights + ulong(row) * s.cols);
    auto w1 = w0 + w16_stride;
    auto x4 = reinterpret_cast<device const float4 *>(x);
    float sum[N][2] = {};
    for (uint col = 0; col < s.cols; col += 256u) {
        uint wi = (col >> 3) + lane;
        uint4 p0 = w0[wi];
        uint4 p1 = w1[wi];
#if __METAL_VERSION__ >= 310
        float4 w0a = float4(as_type<bfloat4>(p0.xy));
        float4 w0b = float4(as_type<bfloat4>(p0.zw));
        float4 w1a = float4(as_type<bfloat4>(p1.xy));
        float4 w1b = float4(as_type<bfloat4>(p1.zw));
#else
        ushort4 q0a = as_type<ushort4>(p0.xy), q0b = as_type<ushort4>(p0.zw);
        ushort4 q1a = as_type<ushort4>(p1.xy), q1b = as_type<ushort4>(p1.zw);
        float4 w0a = float4(unpack_bf16_1(q0a.x), unpack_bf16_1(q0a.y), unpack_bf16_1(q0a.z), unpack_bf16_1(q0a.w));
        float4 w0b = float4(unpack_bf16_1(q0b.x), unpack_bf16_1(q0b.y), unpack_bf16_1(q0b.z), unpack_bf16_1(q0b.w));
        float4 w1a = float4(unpack_bf16_1(q1a.x), unpack_bf16_1(q1a.y), unpack_bf16_1(q1a.z), unpack_bf16_1(q1a.w));
        float4 w1b = float4(unpack_bf16_1(q1b.x), unpack_bf16_1(q1b.y), unpack_bf16_1(q1b.z), unpack_bf16_1(q1b.w));
#endif
        uint xoff4 = (col >> 2) + lane * 2u;
        #pragma clang loop unroll(full)
        for (uint i = 0; i < N; ++i) {
            device const float4 *xi = x4 + ulong(i) * cols4 + xoff4;
            float4 xa = xi[0], xb = xi[1];
            sum[i][0] += dot(w0a, xa) + dot(w0b, xb);
            sum[i][1] += dot(w1a, xa) + dot(w1b, xb);
        }
    }
    #pragma clang loop unroll(full)
    for (uint i = 0; i < N; ++i) {
        sum[i][0] = simd_sum(sum[i][0]);
        sum[i][1] = simd_sum(sum[i][1]);
    }
    if (lane == 0) {
        for (uint i = 0; i < N; ++i) {
            y[ulong(i) * s.rows + row] = sum[i][0];
            y[ulong(i) * s.rows + row + 1u] = sum[i][1];
        }
    }
}

kernel void m5_bf16_pairs(device const float *x [[buffer(0)]],
                          device const ushort *weights [[buffer(1)]],
                          device float *y [[buffer(2)]],
                          constant M5ProjShape &s [[buffer(3)]],
                          device const uint *stop [[buffer(4)]],
                          uint3 pos [[thread_position_in_grid]],
                          uint lane [[thread_index_in_simdgroup]]) {
    if (*stop) return;
    uint row = (pos.x / 32u) * 2u;
    if (row >= s.rows) return;
    uint first = pos.y * PairTile;
    x += ulong(first) * s.cols;
    y += ulong(first) * s.rows;
    if (PairTile == 8) m5_bf16_pairs_run<8>(x, weights, y, s, row, lane);
    else if (PairTile == 7) m5_bf16_pairs_run<7>(x, weights, y, s, row, lane);
    else if (PairTile == 6) m5_bf16_pairs_run<6>(x, weights, y, s, row, lane);
    else if (PairTile == 5) m5_bf16_pairs_run<5>(x, weights, y, s, row, lane);
    else if (PairTile == 4) m5_bf16_pairs_run<4>(x, weights, y, s, row, lane);
    else if (PairTile == 3) m5_bf16_pairs_run<3>(x, weights, y, s, row, lane);
    else if (PairTile == 2) m5_bf16_pairs_run<2>(x, weights, y, s, row, lane);
    else m5_bf16_pairs_run<1>(x, weights, y, s, row, lane);
}

kernel void m5_greedy_tiles(device const uint *logits [[buffer(0)]],
                            device uint2 *tiles [[buffer(1)]],
                            constant uint &vocab [[buffer(2)]],
                            device const uint *stop [[buffer(3)]],
                            uint2 group [[threadgroup_position_in_grid]],
                            uint2 grid [[threadgroups_per_grid]],
                            uint lane [[thread_index_in_simdgroup]]) {
    if (*stop) return;
    uint best = 0, token = vocab;
    uint start = group.x * 512u;
    for (uint id = start + lane; id < min(start + 512u, vocab); id += 32u) {
        uint bits = logits[group.y * vocab + id];
        uint absbits = bits & 0x7fffffffu;
        uint key = absbits >= 0x7f800000u ? 0xffffffffu :
                   (bits > 0x80000000u ? ~bits : (absbits | 0x80000000u));
        if (key > best) { best = key; token = id; }
    }
    uint peak = simd_max(best);
    uint winner = simd_min(best == peak ? token : vocab);
    if (lane == 0) tiles[group.y * grid.x + group.x] = uint2(peak, winner);
}

// ---------------------------------------------------------------------------
// GPU-Resident GDP Linear Attention (Causal Conv1d + 3-step Householder + Gate)
// ---------------------------------------------------------------------------

struct M5GdpShape {
    uint heads, dk, dv, steps, kernel_size, channels, packed_stride;
    uint span, first;
    uint conv_off, a_log_off, dt_bias_off, o_norm_off;
    uint hist_off; // offset in floats into private state buffer (after heads*dv*dk)
    float eps;
    uint snap_stride; // 0 = no snapshots; >0 = floats per snapshot slot (0=initial, k=after token k-1)
    float decay_lower_bound;
};

kernel void m5_gdp_conv(constant M5GdpShape &s [[buffer(0)]],
                        device float *packed [[buffer(1)]],
                        device const float *aux [[buffer(2)]],
                        device float *mem [[buffer(3)]],
                        device atomic_uint *invalid [[buffer(4)]],
                        device const uint *stop [[buffer(5)]],
                        device float *snap [[buffer(6)]],
                        uint ch [[thread_position_in_grid]]) {
    if (*stop || ch >= s.channels) return;
    uint past = s.kernel_size - 1u;
    device const float *w = aux + s.conv_off + ulong(ch) * s.kernel_size;
    device float *h = mem + s.hist_off + ulong(ch) * past;
    if (past == 3u) {
        float h0 = h[0], h1 = h[1], h2 = h[2];
        float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];
        if (s.snap_stride > 0u) {
            device float *s0 = snap + s.hist_off + ulong(ch) * 3u;
            s0[0] = h0; s0[1] = h1; s0[2] = h2;
        }
        for (uint t = 0; t < s.span; ++t) {
            ulong idx = ulong(s.first + t) * s.packed_stride + ch;
            float x = packed[idx];
            float y = h0 * w0 + h1 * w1 + h2 * w2 + x * w3;
            h0 = h1; h1 = h2; h2 = x;
            if (s.snap_stride > 0u && t + 1u < s.span) {
                device float *sn = snap + ulong(t + 1u) * s.snap_stride + s.hist_off + ulong(ch) * 3u;
                sn[0] = h0; sn[1] = h1; sn[2] = h2;
            }
            float out = m5_silu(y);
            if (!isfinite(out)) atomic_fetch_or_explicit(invalid, 1u << ((s.first + t) & 31u), memory_order_relaxed);
            packed[idx] = out;
        }
        h[0] = h0; h[1] = h1; h[2] = h2;
    } else {
        if (s.snap_stride > 0u) {
            device float *s0 = snap + s.hist_off + ulong(ch) * past;
            for (uint p = 0; p < past; ++p) s0[p] = h[p];
        }
        for (uint t = 0; t < s.span; ++t) {
            ulong idx = ulong(s.first + t) * s.packed_stride + ch;
            float x = packed[idx];
            float y = x * w[past];
            for (uint p = 0; p < past; ++p) y += h[p] * w[p];
            if (past > 0u) {
                for (uint p = 0; p + 1u < past; ++p) h[p] = h[p + 1u];
                h[past - 1u] = x;
            }
            if (s.snap_stride > 0u && t + 1u < s.span) {
                device float *sn = snap + ulong(t + 1u) * s.snap_stride + s.hist_off + ulong(ch) * past;
                for (uint p = 0; p < past; ++p) sn[p] = h[p];
            }
            float out = m5_silu(y);
            if (!isfinite(out)) atomic_fetch_or_explicit(invalid, 1u << ((s.first + t) & 31u), memory_order_relaxed);
            packed[idx] = out;
        }
    }
}

// 1 threadgroup per head (24 TGs x 256 threads = 8 SIMDs).
// For dk == 128, dv == 64: each SIMD owns 8 rows of S[64, 128] and each lane
// holds 8 x float4 = 32 floats 100% in registers across all `span` tokens and
// all 3 Householder updates (zero intermediate DRAM traffic!).
kernel void m5_gdp_delta_gate(constant M5GdpShape &s [[buffer(0)]],
                              device const float *packed [[buffer(1)]],
                              device const float *params [[buffer(2)]],
                              device const float *aux [[buffer(3)]],
                              device float *mem [[buffer(4)]],
                              device float *output [[buffer(5)]],
                              device atomic_uint *invalid [[buffer(6)]],
                              device const uint *stop [[buffer(7)]],
                              device float *snap [[buffer(8)]],
                              uint h [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]],
                              uint sg [[simdgroup_index_in_threadgroup]]) {
    if (*stop || h >= s.heads) return;
    threadgroup float tg_y[64];
    uint param_stride = s.heads * (1u + s.steps);
    uint out_stride = s.heads * s.dv;
    float a_log = aux[s.a_log_off + h];
    float dt_bias = aux[s.dt_bias_off + h];
    device const float *o_norm = aux + s.o_norm_off + ulong(h) * s.dv;

    if (s.dk == 128u && s.dv == 64u) {
        device float4 *state4 = reinterpret_cast<device float4 *>(mem + ulong(h) * (64u * 128u));
        float4 st[8];
        #pragma clang loop unroll(full)
        for (uint j = 0; j < 8u; ++j) {
            st[j] = state4[(sg * 8u + j) * 32u + lane];
        }
        if (s.snap_stride > 0u) {
            device float4 *sn0 = reinterpret_cast<device float4 *>(snap + ulong(h) * (64u * 128u));
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 8u; ++j) {
                sn0[(sg * 8u + j) * 32u + lane] = st[j];
            }
        }
        uint k_base_off = s.heads * 128u + h * s.steps * 128u;
        uint v_base_off = s.heads * 128u + s.heads * s.steps * 128u + h * s.steps * 64u;
        uint g_base_off = s.channels + h * 64u;

        for (uint t = 0; t < s.span; ++t) {
            uint tok = s.first + t;
            device const float *pk = packed + ulong(tok) * s.packed_stride;
            device const float *pr = params + ulong(tok) * param_stride;
            float dec = m5_decay(pr[h], dt_bias, a_log, s.decay_lower_bound);
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 8u; ++j) st[j] *= dec;

            for (uint step = 0; step < s.steps; ++step) {
                device const float4 *k4p = reinterpret_cast<device const float4 *>(pk + k_base_off + step * 128u);
                float4 k4 = k4p[lane];
                float kn2 = simd_sum(dot(k4, k4));
                k4 *= rsqrt(kn2 + 1e-6f);
                float beta = m5_sigmoid(pr[s.heads + h * s.steps + step]);
                device const float *vp = pk + v_base_off + step * 64u;
                #pragma clang loop unroll(full)
                for (uint j = 0; j < 8u; ++j) {
                    float pred = simd_sum(dot(st[j], k4));
                    float delta = beta * (vp[sg * 8u + j] - pred);
                    st[j] = fma(k4, delta, st[j]);
                }
            }

            if (s.snap_stride > 0u && t + 1u < s.span) {
                device float4 *snt = reinterpret_cast<device float4 *>(
                    snap + ulong(t + 1u) * s.snap_stride + ulong(h) * (64u * 128u));
                #pragma clang loop unroll(full)
                for (uint j = 0; j < 8u; ++j) {
                    snt[(sg * 8u + j) * 32u + lane] = st[j];
                }
            }

            device const float4 *q4p = reinterpret_cast<device const float4 *>(pk + h * 128u);
            float4 q4 = q4p[lane];
            float qn2 = simd_sum(dot(q4, q4));
            float q_scale = rsqrt((qn2 + 1e-6f) * 128.0f);
            device const float *gp = pk + g_base_off;
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 8u; ++j) {
                float yv = simd_sum(dot(st[j], q4)) * q_scale;
                if (lane == 0) {
                    uint r = sg * 8u + j;
                    tg_y[r] = yv * m5_silu(gp[r]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0) {
                float y0 = tg_y[lane];
                float y1 = tg_y[lane + 32u];
                float sq = simd_sum(y0 * y0 + y1 * y1);
                float inv = rsqrt(sq / 64.0f + s.eps);
                float o0 = y0 * inv * o_norm[lane];
                float o1 = y1 * inv * o_norm[lane + 32u];
                if (!isfinite(o0) || !isfinite(o1)) {
                    atomic_fetch_or_explicit(invalid, 1u << (tok & 31u), memory_order_relaxed);
                }
                device float *op = output + ulong(tok) * out_stride + h * 64u;
                op[lane] = o0;
                op[lane + 32u] = o1;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        #pragma clang loop unroll(full)
        for (uint j = 0; j < 8u; ++j) {
            state4[(sg * 8u + j) * 32u + lane] = st[j];
        }
    }
}

// ---------------------------------------------------------------------------
// GPU-Resident MQA Full Attention + DSA Lightning Sparse Indexer (> 2048 ctx)
// ---------------------------------------------------------------------------

struct M5MqaShape {
    uint heads, dim, qkv_stride;
    uint base_pos, span, first;
    uint kv_fp16, use_indices, topk;
};

struct M5IdxShape {
    uint hidden, idx_heads, idx_dim, topk;
    uint base_pos, count, kv_fp16, score_stride;
    uint q_norm_w_off, q_norm_b_off, k_norm_w_off, k_norm_b_off;
    float eps;
};

// LayerNorm(x, w, b, eps) on hidden (3072) for indexer query input.
kernel void m5_idx_qnorm(constant M5IdxShape &s [[buffer(0)]],
                         device const float *x [[buffer(1)]],
                         device const float *aux [[buffer(2)]],
                         device float *out [[buffer(3)]],
                         device const uint *stop [[buffer(4)]],
                         uint token [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]],
                         uint sg [[simdgroup_index_in_threadgroup]]) {
    if (*stop || token >= s.count) return;
    threadgroup float p_sum[8], p_sq[8], mu, inv;
    uint h4 = s.hidden >> 2;
    device const float4 *x4 = reinterpret_cast<device const float4 *>(x + ulong(token) * s.hidden);
    device const float4 *w4 = reinterpret_cast<device const float4 *>(aux + s.q_norm_w_off);
    device const float4 *b4 = reinterpret_cast<device const float4 *>(aux + s.q_norm_b_off);
    device float4 *o4 = reinterpret_cast<device float4 *>(out + ulong(token) * s.hidden);

    float4 vals[6];
    float ls = 0.0f;
    #pragma clang loop unroll(full)
    for (uint k = 0; k < 6u; ++k) {
        uint i = tid + k * 256u;
        if (i < h4) {
            float4 v = x4[i];
            vals[k] = v;
            ls += (v.x + v.y) + (v.z + v.w);
        }
    }
    float sgs = simd_sum(ls);
    if (lane == 0) p_sum[sg] = sgs;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float tot = simd_sum(lane < 8u ? p_sum[lane] : 0.0f);
        if (lane == 0) mu = tot / float(s.hidden);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float m = mu;
    float lv = 0.0f;
    #pragma clang loop unroll(full)
    for (uint k = 0; k < 6u; ++k) {
        uint i = tid + k * 256u;
        if (i < h4) {
            float4 d = vals[k] - m;
            vals[k] = d;
            lv += dot(d, d);
        }
    }
    float sgv = simd_sum(lv);
    if (lane == 0) p_sq[sg] = sgv;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float tot = simd_sum(lane < 8u ? p_sq[lane] : 0.0f);
        if (lane == 0) inv = rsqrt(tot / float(s.hidden) + s.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float iv = inv;
    #pragma clang loop unroll(full)
    for (uint k = 0; k < 6u; ++k) {
        uint i = tid + k * 256u;
        if (i < h4) {
            o4[i] = vals[k] * iv * w4[i] + b4[i];
        }
    }
}

// LayerNorm(wk_out, k_norm.w, k_norm.b, eps) on idx_dim == 128 and append to idx_k_buf.
// 1 SIMD (32 threads) per token: each lane owns 1 float4 (4 elems).
kernel void m5_idx_knorm_write(constant M5IdxShape &s [[buffer(0)]],
                               device const float *k_in [[buffer(1)]],
                               device const float *aux [[buffer(2)]],
                               device uchar *idx_k_raw [[buffer(3)]],
                               device const uint *stop [[buffer(4)]],
                               uint token [[threadgroup_position_in_grid]],
                               uint lane [[thread_index_in_simdgroup]]) {
    if (*stop || token >= s.count) return;
    device const float4 *k4p = reinterpret_cast<device const float4 *>(k_in + ulong(token) * 128u);
    device const float4 *w4 = reinterpret_cast<device const float4 *>(aux + s.k_norm_w_off);
    device const float4 *b4 = reinterpret_cast<device const float4 *>(aux + s.k_norm_b_off);
    float4 v = k4p[lane];
    float mu = simd_sum((v.x + v.y) + (v.z + v.w)) / 128.0f;
    float4 d = v - mu;
    float inv = rsqrt(simd_sum(dot(d, d)) / 128.0f + s.eps);
    float4 y = d * inv * w4[lane] + b4[lane];
    ulong dst = ulong(s.base_pos + token) * 32u + lane;
    if (s.kv_fp16) {
        reinterpret_cast<device half4 *>(idx_k_raw)[dst] = half4(y);
    } else {
        reinterpret_cast<device float4 *>(idx_k_raw)[dst] = y;
    }
}

// Compute DSA indexer scores for (token, key_pos):
// score[t, j] = sum_{h=0..idx_heads} (weights[t, h] * rsqrt(idx_heads)) * relu(dot(q[t, h], k[j]) * rsqrt(128))
// 1 SIMD (32 threads) per key position j; 4 SIMDs (128 threads) per threadgroup.
kernel void m5_idx_score(constant M5IdxShape &s [[buffer(0)]],
                         device const float *q_all [[buffer(1)]],
                         device const float *w_all [[buffer(2)]],
                         device const uchar *idx_k_raw [[buffer(3)]],
                         device float *scores [[buffer(4)]],
                         device const uint *stop [[buffer(5)]],
                         uint2 group [[threadgroup_position_in_grid]],
                         uint lane [[thread_index_in_simdgroup]],
                         uint sg [[simdgroup_index_in_threadgroup]]) {
    if (*stop) return;
    uint token = group.y;
    if (token >= s.count) return;
    uint seq_len = s.base_pos + token + 1u;
    if (seq_len <= s.topk) return;
    uint j = group.x * 4u + sg;
    if (j >= s.score_stride) return;
    if (j >= seq_len) {
        if (lane == 0) scores[ulong(token) * s.score_stride + j] = -INFINITY;
        return;
    }
    float4 k4;
    ulong k_off = ulong(j) * 32u + lane;
    if (s.kv_fp16) {
        k4 = float4(reinterpret_cast<device const half4 *>(idx_k_raw)[k_off]);
    } else {
        k4 = reinterpret_cast<device const float4 *>(idx_k_raw)[k_off];
    }
    device const float4 *q4 = reinterpret_cast<device const float4 *>(
        q_all + ulong(token) * (s.idx_heads * 128u));
    device const float *wt = w_all + ulong(token) * s.idx_heads;
    float d_scale = rsqrt(128.0f);
    float h_scale = rsqrt(float(s.idx_heads));
    float total = 0.0f;
    for (uint h = 0; h < s.idx_heads; ++h) {
        float4 qh = q4[h * 32u + lane];
        float d = simd_sum(dot(qh, k4)) * d_scale;
        total += max(d, 0.0f) * (wt[h] * h_scale);
    }
    if (lane == 0) scores[ulong(token) * s.score_stride + j] = total;
}

inline uint m5_float_to_ord(float f) {
    uint bits = as_type<uint>(f);
    uint absbits = bits & 0x7fffffffu;
    if (absbits >= 0x7f800000u) return (bits & 0x80000000u) ? 0u : 0xffffffffu;
    return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
}

// Exact 3-pass 256-bin histogram radix top-k selection (topk <= 2048) per token.
// Zero extra DRAM scratch; runs in ~15 us at 32K context.
kernel void m5_idx_topk(constant M5IdxShape &s [[buffer(0)]],
                        device const float *scores [[buffer(1)]],
                        device uint *indices [[buffer(2)]],
                        device const uint *stop [[buffer(3)]],
                        uint token [[threadgroup_position_in_grid]],
                        uint tid [[thread_index_in_threadgroup]]) {
    if (*stop || token >= s.count) return;
    uint seq_len = s.base_pos + token + 1u;
    if (seq_len <= s.topk) return;
    device const float *sc = scores + ulong(token) * s.score_stride;
    device uint *dst = indices + ulong(token) * s.topk;

    threadgroup atomic_uint hist[256];
    threadgroup uint chosen_prefix;
    threadgroup uint remaining;
    threadgroup atomic_uint out_cnt;

    if (tid == 0) {
        chosen_prefix = 0u;
        remaining = s.topk;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 3 radix passes (bits 24..31, 16..23, 8..15) narrow the threshold to 24 bits.
    for (uint pass = 0; pass < 3u; ++pass) {
        atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint shift = 24u - pass * 8u;
        uint pfx = chosen_prefix;
        for (uint j = tid; j < seq_len; j += 256u) {
            uint k = m5_float_to_ord(sc[j]);
            if (pass == 0u || (k >> (shift + 8u)) == pfx) {
                uint bin = (k >> shift) & 255u;
                atomic_fetch_add_explicit(&hist[bin], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            uint rem = remaining;
            uint b = 255u;
            for (int i = 255; i >= 0; --i) {
                uint c = atomic_load_explicit(&hist[i], memory_order_relaxed);
                if (c >= rem) {
                    b = uint(i);
                    break;
                }
                rem -= c;
            }
            chosen_prefix = (pfx << 8u) | b;
            remaining = rem;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint thresh_hi = chosen_prefix;
    if (tid == 0) atomic_store_explicit(&out_cnt, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Pass 4a: emit all strictly greater keys ((k >> 8) > thresh_hi).
    for (uint j = tid; j < seq_len; j += 256u) {
        uint k = m5_float_to_ord(sc[j]);
        if ((k >> 8u) > thresh_hi) {
            uint pos = atomic_fetch_add_explicit(&out_cnt, 1u, memory_order_relaxed);
            if (pos < s.topk) dst[pos] = j;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Pass 4b: fill exact remaining slots with boundary keys ((k >> 8) == thresh_hi).
    for (uint j = tid; j < seq_len; j += 256u) {
        uint k = m5_float_to_ord(sc[j]);
        if ((k >> 8u) == thresh_hi) {
            uint pos = atomic_fetch_add_explicit(&out_cnt, 1u, memory_order_relaxed);
            if (pos < s.topk) dst[pos] = j;
        }
    }
}

kernel void m5_mqa_write_kv(constant M5MqaShape &s [[buffer(0)]],
                            device const float *qkv [[buffer(1)]],
                            device uchar *kv_raw [[buffer(2)]],
                            device const uint *stop [[buffer(3)]],
                            uint gid [[thread_position_in_grid]]) {
    if (*stop) return;
    uint total = s.span * (2u * s.dim);
    if (gid >= total) return;
    uint t = gid / (2u * s.dim);
    uint c = gid - t * (2u * s.dim);
    uint tok = s.first + t;
    float v = qkv[ulong(tok) * s.qkv_stride + ulong(s.heads) * s.dim + c];
    ulong dst_idx = ulong(s.base_pos + t) * (2u * s.dim) + c;
    if (s.kv_fp16) {
        reinterpret_cast<device half *>(kv_raw)[dst_idx] = half(v);
    } else {
        reinterpret_cast<device float *>(kv_raw)[dst_idx] = v;
    }
}

// 8 SIMDs (256 threads) per (head, token) for dim == 256 (each lane owns 2 x float4 = 8 floats).
kernel void m5_mqa_flash(constant M5MqaShape &s [[buffer(0)]],
                         device const float *qkv [[buffer(1)]],
                         device const uchar *kv_raw [[buffer(2)]],
                         device float *output [[buffer(3)]],
                         device const uint *indices [[buffer(4)]],
                         device atomic_uint *invalid [[buffer(5)]],
                         device const uint *stop [[buffer(6)]],
                         uint2 group [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]],
                         uint sg [[simdgroup_index_in_threadgroup]]) {
    if (*stop) return;
    uint head = group.x;
    uint t = group.y;
    if (head >= s.heads || t >= s.span) return;
    uint tok = s.first + t;
    uint seq_len = s.base_pos + t + 1u;
    bool indexed = (s.use_indices != 0u) && (seq_len > s.topk);
    uint attend_len = indexed ? s.topk : seq_len;
    float scale = rsqrt(float(s.dim));

    device const float4 *q4 = reinterpret_cast<device const float4 *>(
        qkv + ulong(tok) * s.qkv_stride + ulong(head) * s.dim);
    float4 qa = q4[lane];
    float4 qb = q4[lane + 32u];

    float m_val = -INFINITY;
    float l_val = 0.0f;
    float4 acc_a = float4(0.0f);
    float4 acc_b = float4(0.0f);

    if (s.kv_fp16) {
        auto kv_h4 = reinterpret_cast<device const half4 *>(kv_raw);
        for (uint j = sg; j < attend_len; j += 8u) {
            uint p = indexed ? indices[ulong(t) * s.topk + j] : j;
            ulong k_off = ulong(p) * 128u;
            float4 ka = float4(kv_h4[k_off + lane]);
            float4 kb = float4(kv_h4[k_off + lane + 32u]);
            float score = simd_sum(dot(qa, ka) + dot(qb, kb)) * scale;
            float m_new = max(m_val, score);
            float alpha = (m_val == -INFINITY) ? 0.0f : exp(m_val - m_new);
            float w = exp(score - m_new);
            float4 va = float4(kv_h4[k_off + 64u + lane]);
            float4 vb = float4(kv_h4[k_off + 64u + lane + 32u]);
            acc_a = acc_a * alpha + w * va;
            acc_b = acc_b * alpha + w * vb;
            l_val = l_val * alpha + w;
            m_val = m_new;
        }
    } else {
        auto kv_f4 = reinterpret_cast<device const float4 *>(kv_raw);
        for (uint j = sg; j < attend_len; j += 8u) {
            uint p = indexed ? indices[ulong(t) * s.topk + j] : j;
            ulong k_off = ulong(p) * 128u;
            float4 ka = kv_f4[k_off + lane];
            float4 kb = kv_f4[k_off + lane + 32u];
            float score = simd_sum(dot(qa, ka) + dot(qb, kb)) * scale;
            float m_new = max(m_val, score);
            float alpha = (m_val == -INFINITY) ? 0.0f : exp(m_val - m_new);
            float w = exp(score - m_new);
            float4 va = kv_f4[k_off + 64u + lane];
            float4 vb = kv_f4[k_off + 64u + lane + 32u];
            acc_a = acc_a * alpha + w * va;
            acc_b = acc_b * alpha + w * vb;
            l_val = l_val * alpha + w;
            m_val = m_new;
        }
    }

    threadgroup float tg_m[8], tg_l[8];
    threadgroup float4 tg_o[8][64];
    if (lane == 0) {
        tg_m[sg] = m_val;
        tg_l[sg] = l_val;
    }
    tg_o[sg][lane] = acc_a;
    tg_o[sg][lane + 32u] = acc_b;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 64u) {
        float gm = -INFINITY;
        #pragma clang loop unroll(full)
        for (uint k = 0; k < 8u; ++k) gm = max(gm, tg_m[k]);
        float gl = 0.0f;
        float4 sum4 = float4(0.0f);
        #pragma clang loop unroll(full)
        for (uint k = 0; k < 8u; ++k) {
            if (tg_l[k] > 0.0f) {
                float c = exp(tg_m[k] - gm);
                gl += tg_l[k] * c;
                sum4 += tg_o[k][tid] * c;
            }
        }
        float4 res = sum4 / gl;
        if (!isfinite(res.x) || !isfinite(res.y) || !isfinite(res.z) || !isfinite(res.w)) {
            atomic_fetch_or_explicit(invalid, 1u << (tok & 31u), memory_order_relaxed);
        }
        device float4 *out4 = reinterpret_cast<device float4 *>(
            output + ulong(tok) * (s.heads * s.dim) + ulong(head) * s.dim);
        out4[tid] = res;
    }
}

// ---------------------------------------------------------------------------
// GPU-Resident 3-bit Indirect MoE (512 experts, top_k == 10, latent 768 -> 4096 -> 768)
// ---------------------------------------------------------------------------

struct M5ExpertPlane {
    device const uint *w1;
    device const uint *w2;
};

struct M5MoeShape {
    uint experts, top_k, latent, inter;
    uint count, bias_off, layer_id, pad;
    float scale, clamp_scale;
};

// 8 SIMDs (256 threads) per token: exact sigmoid + bias top-k with lowest-ID tie-break.
// On any missing expert in table[512], sets status |= 1 AND *stop = layer_id BEFORE attention mutates.
// Using layer_id (1-indexed) lets sibling tokens in the SAME layer all finish reporting missing experts
// while every subsequent kernel (and later layers) exits immediately!
kernel void m5_moe_select(constant M5MoeShape &s [[buffer(0)]],
                          device const float *logits [[buffer(1)]],
                          device const float *aux [[buffer(2)]],
                          device const M5ExpertPlane *table [[buffer(3)]],
                          device uint *ids [[buffer(4)]],
                          device float *weights [[buffer(5)]],
                          device M5ExpertPlane *selected [[buffer(6)]],
                          device atomic_uint *status [[buffer(7)]],
                          device atomic_uint *stop [[buffer(8)]],
                          uint token [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]],
                          uint sg [[simdgroup_index_in_threadgroup]]) {
    uint cur_stop = atomic_load_explicit(stop, memory_order_relaxed);
    if (cur_stop != 0u && cur_stop < s.layer_id) {
        if (tid == 0) atomic_fetch_or_explicit(status, 2u, memory_order_relaxed);
        return;
    }
    if (token >= s.count) return;
    threadgroup float cand_sel[128];
    threadgroup float cand_prob[128];
    threadgroup uint cand_id[128];
    threadgroup uint sg_bad[8];
    threadgroup uint chosen_id[16];
    threadgroup float chosen_prob[16];

    uint id0 = tid;
    uint id1 = tid + 256u;
    device const float *row_logits = logits + ulong(token) * s.experts;
    device const float *bias = aux + s.bias_off;

    float p0 = (id0 < s.experts) ? m5_sigmoid(row_logits[id0]) : 0.0f;
    float p1 = (id1 < s.experts) ? m5_sigmoid(row_logits[id1]) : 0.0f;
    float s0 = (id0 < s.experts) ? (((s.pad != 0u) ? row_logits[id0] : p0) + bias[id0]) : -INFINITY;
    float s1 = (id1 < s.experts) ? (((s.pad != 0u) ? row_logits[id1] : p1) + bias[id1]) : -INFINITY;
    bool bad = (id0 < s.experts && (!isfinite(row_logits[id0]) || !isfinite(s0))) ||
               (id1 < s.experts && (!isfinite(row_logits[id1]) || !isfinite(s1)));
    if (lane == 0) sg_bad[sg] = simd_any(bad) ? 1u : 0u;

    // Phase 1 (0 barriers): each SIMD finds its local top_k out of 64 experts (2 per lane).
    float cur0 = s0, cur1 = s1;
    for (uint r = 0; r < s.top_k; ++r) {
        bool pick0 = (cur0 >= cur1);
        float best = pick0 ? cur0 : cur1;
        uint bid = pick0 ? id0 : id1;
        float gm = simd_max(best);
        uint winner = simd_min(best == gm ? bid : s.experts);
        float wp = (winner == id0) ? p0 : (winner == id1) ? p1 : 0.0f;
        float win_prob = simd_sum(wp);
        if (winner == id0) cur0 = -INFINITY;
        if (winner == id1) cur1 = -INFINITY;
        if (lane == 0) {
            cand_sel[sg * 16u + r] = gm;
            cand_prob[sg * 16u + r] = win_prob;
            cand_id[sg * 16u + r] = winner;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint any_bad = (sg_bad[0] | sg_bad[1] | sg_bad[2] | sg_bad[3] |
                    sg_bad[4] | sg_bad[5] | sg_bad[6] | sg_bad[7]);
    if (any_bad) {
        if (tid == 0) {
            atomic_fetch_or_explicit(status, 4u, memory_order_relaxed);
            atomic_store_explicit(stop, s.layer_id, memory_order_relaxed);
        }
        return;
    }

    // Phase 2 (sg == 0, 0 barriers): merge 8 * top_k candidates (<= 128 -> 4 per lane).
    if (sg == 0) {
        uint total_c = 8u * 16u;
        float vs[4], vp[4];
        uint vi[4];
        #pragma clang loop unroll(full)
        for (uint c = 0; c < 4u; ++c) {
            uint idx = c * 32u + lane;
            uint r_in_sg = idx & 15u;
            if (idx < total_c && r_in_sg < s.top_k) {
                vs[c] = cand_sel[idx];
                vp[c] = cand_prob[idx];
                vi[c] = cand_id[idx];
            } else {
                vs[c] = -INFINITY;
                vp[c] = 0.0f;
                vi[c] = s.experts;
            }
        }
        for (uint r = 0; r < s.top_k; ++r) {
            float best = vs[0];
            uint bid = vi[0];
            float bp = vp[0];
            #pragma clang loop unroll(full)
            for (uint c = 1; c < 4u; ++c) {
                if (vs[c] > best || (vs[c] == best && vi[c] < bid)) {
                    best = vs[c];
                    bid = vi[c];
                    bp = vp[c];
                }
            }
            float gm = simd_max(best);
            uint winner = simd_min(best == gm ? bid : s.experts);
            float win_prob = simd_sum(bid == winner ? bp : 0.0f);
            #pragma clang loop unroll(full)
            for (uint c = 0; c < 4u; ++c) {
                if (vi[c] == winner) vs[c] = -INFINITY;
            }
            if (lane == 0) {
                chosen_id[r] = winner;
                chosen_prob[r] = win_prob;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0) {
        float p = (lane < s.top_k) ? chosen_prob[lane] : 0.0f;
        float mass = max(simd_sum(p), 1e-20f);
        if (lane < s.top_k) {
            ulong base = ulong(token) * s.top_k;
            uint id = chosen_id[lane];
            ids[base + lane] = id;
            weights[base + lane] = p / mass * s.scale;
            M5ExpertPlane pl = table[id];
            if (pl.w1 == nullptr || pl.w2 == nullptr) {
                atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
                atomic_store_explicit(stop, s.layer_id, memory_order_relaxed);
            } else {
                selected[base + lane] = pl;
            }
        }
    }
}

inline Seq3Row m5_expert_row3(device const uint *base, uint row, uint cols, uint rows) {
    ulong w_words = ulong(rows) * ((cols >> 5) * 3u);
    ulong p_count = ulong(rows) * (cols >> 6);
    auto scales = reinterpret_cast<device const ushort *>(base + w_words);
    return seq3_row(base, scales, scales + p_count, cols, row);
}

inline Seq2Row m5_expert_row2(device const uint *base, uint row, uint cols, uint rows) {
    ulong w_words = ulong(rows) * (cols >> 4);
    ulong p_count = ulong(rows) * (cols >> 6);
    auto scales = reinterpret_cast<device const ushort *>(base + w_words);
    return seq2_row(base, scales, scales + p_count, cols, row);
}

// Indirect 2-bit w1 [inter, latent] + fused clamped squared ReLU.
kernel void m5_moe_w1_act_u2(constant M5MoeShape &s [[buffer(0)]],
                             device const M5ExpertPlane *selected [[buffer(1)]],
                             device const float *latent [[buffer(2)]],
                             device float *hidden [[buffer(3)]],
                             device const uint *stop [[buffer(4)]],
                             uint3 pos [[thread_position_in_grid]],
                             uint lane [[thread_index_in_simdgroup]]) {
    if (*stop) return;
    uint row = (pos.x / 32u) * 4u;
    uint slot = pos.y;
    if (row >= s.inter || slot >= s.count * s.top_k) return;
    uint token = slot / s.top_k;
    device const uint *w1 = selected[slot].w1;
    Seq2Row tile[4] = {
        m5_expert_row2(w1, row + 0u, s.latent, s.inter),
        m5_expert_row2(w1, row + 1u, s.latent, s.inter),
        m5_expert_row2(w1, row + 2u, s.latent, s.inter),
        m5_expert_row2(w1, row + 3u, s.latent, s.inter),
    };
    float sum[1][4] = {};
    seq2_dot<4, 1, 1>(latent + ulong(token) * s.latent, tile, s.latent, lane, sum);
    if (lane == 0) {
        device float *dst = hidden + ulong(slot) * s.inter + row;
        dst[0] = m5_clamp_sq_relu(sum[0][0], s.clamp_scale);
        dst[1] = m5_clamp_sq_relu(sum[0][1], s.clamp_scale);
        dst[2] = m5_clamp_sq_relu(sum[0][2], s.clamp_scale);
        dst[3] = m5_clamp_sq_relu(sum[0][3], s.clamp_scale);
    }
}

// Fused indirect 2-bit w2 [latent, inter] + weighted sum across top_k experts.
kernel void m5_moe_w2_combine_u2(constant M5MoeShape &s [[buffer(0)]],
                                 device const M5ExpertPlane *selected [[buffer(1)]],
                                 device const float *weights [[buffer(2)]],
                                 device const float *hidden [[buffer(3)]],
                                 device float *mixture [[buffer(4)]],
                                 device atomic_uint *invalid [[buffer(5)]],
                                 device const uint *stop [[buffer(6)]],
                                 uint2 group [[threadgroup_position_in_grid]],
                                 uint lane [[thread_index_in_simdgroup]],
                                 uint sg [[simdgroup_index_in_threadgroup]]) {
    if (*stop) return;
    threadgroup float partials[16];
    threadgroup float tg_w[16];
    uint row = group.x;
    uint token = group.y;
    if (row >= s.latent || token >= s.count || sg >= s.top_k) return;
    uint slot = token * s.top_k + sg;
    device const uint *w2 = selected[slot].w2;
    Seq2Row tile[1] = { m5_expert_row2(w2, row, s.inter, s.latent) };
    float sum[1][1] = {};
    if (s.inter % 512 == 0) seq2_dot<1, 1, 2>(hidden + ulong(slot) * s.inter, tile, s.inter, lane, sum);
    else seq2_dot<1, 1, 1>(hidden + ulong(slot) * s.inter, tile, s.inter, lane, sum);
    if (lane == 0) {
        partials[sg] = sum[0][0];
        tg_w[sg] = weights[slot];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && lane == 0) {
        float total = 0.0f;
        for (uint r = 0u; r < s.top_k; ++r) total = fma(partials[r], tg_w[r], total);
        if (!isfinite(total)) atomic_fetch_or_explicit(invalid, 1u << (token & 31u), memory_order_relaxed);
        mixture[ulong(token) * s.latent + row] = total;
    }
}

// Indirect 3-bit w1 [inter=4096, latent=768] + fused clamped squared ReLU.
// 4 rows per SIMD across (inter/4, count * top_k): halves L1 latent reads.
kernel void m5_moe_w1_act(constant M5MoeShape &s [[buffer(0)]],
                          device const M5ExpertPlane *selected [[buffer(1)]],
                          device const float *latent [[buffer(2)]],
                          device float *hidden [[buffer(3)]],
                          device const uint *stop [[buffer(4)]],
                          uint3 pos [[thread_position_in_grid]],
                          uint lane [[thread_index_in_simdgroup]]) {
    if (*stop) return;
    uint row = (pos.x / 32u) * 4u;
    uint slot = pos.y;
    if (row >= s.inter || slot >= s.count * s.top_k) return;
    uint token = slot / s.top_k;
    device const uint *w1 = selected[slot].w1;
    Seq3Row tile[4] = {
        m5_expert_row3(w1, row + 0u, s.latent, s.inter),
        m5_expert_row3(w1, row + 1u, s.latent, s.inter),
        m5_expert_row3(w1, row + 2u, s.latent, s.inter),
        m5_expert_row3(w1, row + 3u, s.latent, s.inter),
    };
    float sum[1][4] = {};
    seq3_dot<4, 1, 1>(latent + ulong(token) * s.latent, tile, s.latent, lane, sum);
    if (lane == 0) {
        device float *dst = hidden + ulong(slot) * s.inter + row;
        dst[0] = m5_clamp_sq_relu(sum[0][0], s.clamp_scale);
        dst[1] = m5_clamp_sq_relu(sum[0][1], s.clamp_scale);
        dst[2] = m5_clamp_sq_relu(sum[0][2], s.clamp_scale);
        dst[3] = m5_clamp_sq_relu(sum[0][3], s.clamp_scale);
    }
}

// Fused indirect 3-bit w2 [latent=768, inter=4096] + weighted sum across top_k experts.
// Grid: (latent, count, 1), TG: (top_k * 32, 1, 1) -> SIMD `sg` owns rank `sg`.
kernel void m5_moe_w2_combine(constant M5MoeShape &s [[buffer(0)]],
                              device const M5ExpertPlane *selected [[buffer(1)]],
                              device const float *weights [[buffer(2)]],
                              device const float *hidden [[buffer(3)]],
                              device float *mixture [[buffer(4)]],
                              device atomic_uint *invalid [[buffer(5)]],
                              device const uint *stop [[buffer(6)]],
                              uint2 group [[threadgroup_position_in_grid]],
                              uint lane [[thread_index_in_simdgroup]],
                              uint sg [[simdgroup_index_in_threadgroup]]) {
    if (*stop) return;
    threadgroup float partials[16];
    threadgroup float tg_w[16];
    uint row = group.x;
    uint token = group.y;
    if (row >= s.latent || token >= s.count || sg >= s.top_k) return;
    uint slot = token * s.top_k + sg;
    device const uint *w2 = selected[slot].w2;
    Seq3Row tile[1] = { m5_expert_row3(w2, row, s.inter, s.latent) };
    float sum[1][1] = {};
    if (s.inter % 512 == 0) seq3_dot<1, 1, 2>(hidden + ulong(slot) * s.inter, tile, s.inter, lane, sum);
    else seq3_dot<1, 1, 1>(hidden + ulong(slot) * s.inter, tile, s.inter, lane, sum);
    if (lane == 0) {
        partials[sg] = sum[0][0];
        tg_w[sg] = weights[slot];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && lane == 0) {
        float total = 0.0f;
        for (uint r = 0u; r < s.top_k; ++r) total = fma(partials[r], tg_w[r], total);
        if (!isfinite(total)) atomic_fetch_or_explicit(invalid, 1u << (token & 31u), memory_order_relaxed);
        mixture[ulong(token) * s.latent + row] = total;
    }
}

// ---------------------------------------------------------------------------
// Expert-Grouped 3-bit MoE for count > 1 (deduplicates expert DRAM loads
// across consecutive tokens in MTP verification & chunked prefill!)
// ---------------------------------------------------------------------------

struct M5ExpertGroup {
    M5ExpertPlane plane;
    uint n; // 1..4 slots sharing this expert
    uint pad;
    uint slots[4];
};

// Single-TG (32-thread) fast bucket grouper: maps slots (<= 160) into unique
// expert groups of up to 4 tokens in ~1 us of TG SRAM.
kernel void m5_moe_group(constant M5MoeShape &s [[buffer(0)]],
                         device const uint *ids [[buffer(1)]],
                         device const M5ExpertPlane *selected [[buffer(2)]],
                         device M5ExpertGroup *groups [[buffer(3)]],
                         device uint *group_count [[buffer(4)]],
                         device const uint *stop [[buffer(5)]],
                         uint lane [[thread_index_in_simdgroup]]) {
    if (*stop) return;
    threadgroup uchar b_cnt[512];
    threadgroup ushort b_gid[512];
    for (uint i = lane; i < 512u; i += 32u) b_cnt[i] = 0;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) {
        uint total_slots = s.count * s.top_k;
        uint ng = 0u;
        for (uint slot = 0u; slot < total_slots; ++slot) {
            uint eid = ids[slot];
            uchar cnt = b_cnt[eid];
            if (cnt == 0u || cnt == 4u) {
                uint g = ng++;
                b_gid[eid] = ushort(g);
                b_cnt[eid] = 1u;
                groups[g].plane = selected[slot];
                groups[g].n = 1u;
                groups[g].pad = 0u;
                groups[g].slots[0] = slot;
            } else {
                uint g = b_gid[eid];
                groups[g].slots[cnt] = slot;
                groups[g].n = uint(cnt) + 1u;
                b_cnt[eid] = cnt + 1u;
            }
        }
        *group_count = ng;
    }
}

template <uint N>
inline void m5_moe_w1_grp_run(device const float *latent, thread const Seq3Row (&tile)[4],
                              thread const M5ExpertGroup &grp, constant M5MoeShape &s,
                              device float *hidden, uint row, uint lane) {
    uint inputs[N];
    #pragma clang loop unroll(full)
    for (uint i = 0; i < N; ++i) inputs[i] = grp.slots[i] / s.top_k;
    float sum[N][4] = {};
    seq3_dot_at<4, N, 1>(latent, inputs, tile, s.latent, lane, sum);
    if (lane == 0) {
        #pragma clang loop unroll(full)
        for (uint i = 0; i < N; ++i) {
            device float *dst = hidden + ulong(grp.slots[i]) * s.inter + row;
            dst[0] = m5_clamp_sq_relu(sum[i][0], s.clamp_scale);
            dst[1] = m5_clamp_sq_relu(sum[i][1], s.clamp_scale);
            dst[2] = m5_clamp_sq_relu(sum[i][2], s.clamp_scale);
            dst[3] = m5_clamp_sq_relu(sum[i][3], s.clamp_scale);
        }
    }
}

kernel void m5_moe_w1_act_grp(constant M5MoeShape &s [[buffer(0)]],
                              device const M5ExpertGroup *groups [[buffer(1)]],
                              device const uint *group_count [[buffer(2)]],
                              device const float *latent [[buffer(3)]],
                              device float *hidden [[buffer(4)]],
                              device const uint *stop [[buffer(5)]],
                              uint3 pos [[thread_position_in_grid]],
                              uint lane [[thread_index_in_simdgroup]]) {
    if (*stop) return;
    uint g = pos.y;
    if (g >= *group_count) return;
    uint row = (pos.x / 32u) * 4u;
    if (row >= s.inter) return;
    M5ExpertGroup grp = groups[g];
    device const uint *w1 = grp.plane.w1;
    Seq3Row tile[4] = {
        m5_expert_row3(w1, row + 0u, s.latent, s.inter),
        m5_expert_row3(w1, row + 1u, s.latent, s.inter),
        m5_expert_row3(w1, row + 2u, s.latent, s.inter),
        m5_expert_row3(w1, row + 3u, s.latent, s.inter),
    };
    if (grp.n == 4u) m5_moe_w1_grp_run<4>(latent, tile, grp, s, hidden, row, lane);
    else if (grp.n == 3u) m5_moe_w1_grp_run<3>(latent, tile, grp, s, hidden, row, lane);
    else if (grp.n == 2u) m5_moe_w1_grp_run<2>(latent, tile, grp, s, hidden, row, lane);
    else m5_moe_w1_grp_run<1>(latent, tile, grp, s, hidden, row, lane);
}

template <uint N>
inline void m5_moe_w2_grp_run(device const float *hidden, thread const Seq3Row (&tile)[4],
                              thread const M5ExpertGroup &grp, constant M5MoeShape &s,
                              device float *slot_out, uint row, uint lane) {
    uint inputs[N];
    #pragma clang loop unroll(full)
    for (uint i = 0; i < N; ++i) inputs[i] = grp.slots[i];
    float sum[N][4] = {};
    if (N == 1u && s.inter % 512u == 0u) seq3_dot_at<4, N, 2>(hidden, inputs, tile, s.inter, lane, sum);
    else seq3_dot_at<4, N, 1>(hidden, inputs, tile, s.inter, lane, sum);
    if (lane == 0) {
        #pragma clang loop unroll(full)
        for (uint i = 0; i < N; ++i) {
            device float *dst = slot_out + ulong(grp.slots[i]) * s.latent + row;
            dst[0] = sum[i][0];
            dst[1] = sum[i][1];
            dst[2] = sum[i][2];
            dst[3] = sum[i][3];
        }
    }
}

kernel void m5_moe_w2_grp(constant M5MoeShape &s [[buffer(0)]],
                          device const M5ExpertGroup *groups [[buffer(1)]],
                          device const uint *group_count [[buffer(2)]],
                          device const float *hidden [[buffer(3)]],
                          device float *slot_out [[buffer(4)]],
                          device const uint *stop [[buffer(5)]],
                          uint3 pos [[thread_position_in_grid]],
                          uint lane [[thread_index_in_simdgroup]]) {
    if (*stop) return;
    uint g = pos.y;
    if (g >= *group_count) return;
    uint row = (pos.x / 32u) * 4u;
    if (row >= s.latent) return;
    M5ExpertGroup grp = groups[g];
    device const uint *w2 = grp.plane.w2;
    Seq3Row tile[4] = {
        m5_expert_row3(w2, row + 0u, s.inter, s.latent),
        m5_expert_row3(w2, row + 1u, s.inter, s.latent),
        m5_expert_row3(w2, row + 2u, s.inter, s.latent),
        m5_expert_row3(w2, row + 3u, s.inter, s.latent),
    };
    if (grp.n == 4u) m5_moe_w2_grp_run<4>(hidden, tile, grp, s, slot_out, row, lane);
    else if (grp.n == 3u) m5_moe_w2_grp_run<3>(hidden, tile, grp, s, slot_out, row, lane);
    else if (grp.n == 2u) m5_moe_w2_grp_run<2>(hidden, tile, grp, s, slot_out, row, lane);
    else m5_moe_w2_grp_run<1>(hidden, tile, grp, s, slot_out, row, lane);
}

template <uint N>
inline void m5_moe_w1_grp_u2_run(device const float *latent, thread const Seq2Row (&tile)[4],
                                 thread const M5ExpertGroup &grp, constant M5MoeShape &s,
                                 device float *hidden, uint row, uint lane) {
    uint inputs[N];
    #pragma clang loop unroll(full)
    for (uint i = 0; i < N; ++i) inputs[i] = grp.slots[i] / s.top_k;
    float sum[N][4] = {};
    seq2_dot_at<4, N, 1>(latent, inputs, tile, s.latent, lane, sum);
    if (lane == 0) {
        #pragma clang loop unroll(full)
        for (uint i = 0; i < N; ++i) {
            device float *dst = hidden + ulong(grp.slots[i]) * s.inter + row;
            dst[0] = m5_clamp_sq_relu(sum[i][0], s.clamp_scale);
            dst[1] = m5_clamp_sq_relu(sum[i][1], s.clamp_scale);
            dst[2] = m5_clamp_sq_relu(sum[i][2], s.clamp_scale);
            dst[3] = m5_clamp_sq_relu(sum[i][3], s.clamp_scale);
        }
    }
}

kernel void m5_moe_w1_act_grp_u2(constant M5MoeShape &s [[buffer(0)]],
                                 device const M5ExpertGroup *groups [[buffer(1)]],
                                 device const uint *group_count [[buffer(2)]],
                                 device const float *latent [[buffer(3)]],
                                 device float *hidden [[buffer(4)]],
                                 device const uint *stop [[buffer(5)]],
                                 uint3 pos [[thread_position_in_grid]],
                                 uint lane [[thread_index_in_simdgroup]]) {
    if (*stop) return;
    uint g = pos.y;
    if (g >= *group_count) return;
    uint row = (pos.x / 32u) * 4u;
    if (row >= s.inter) return;
    M5ExpertGroup grp = groups[g];
    device const uint *w1 = grp.plane.w1;
    Seq2Row tile[4] = {
        m5_expert_row2(w1, row + 0u, s.latent, s.inter),
        m5_expert_row2(w1, row + 1u, s.latent, s.inter),
        m5_expert_row2(w1, row + 2u, s.latent, s.inter),
        m5_expert_row2(w1, row + 3u, s.latent, s.inter),
    };
    if (grp.n == 4u) m5_moe_w1_grp_u2_run<4>(latent, tile, grp, s, hidden, row, lane);
    else if (grp.n == 3u) m5_moe_w1_grp_u2_run<3>(latent, tile, grp, s, hidden, row, lane);
    else if (grp.n == 2u) m5_moe_w1_grp_u2_run<2>(latent, tile, grp, s, hidden, row, lane);
    else m5_moe_w1_grp_u2_run<1>(latent, tile, grp, s, hidden, row, lane);
}

template <uint N>
inline void m5_moe_w2_grp_u2_run(device const float *hidden, thread const Seq2Row (&tile)[4],
                                 thread const M5ExpertGroup &grp, constant M5MoeShape &s,
                                 device float *slot_out, uint row, uint lane) {
    uint inputs[N];
    #pragma clang loop unroll(full)
    for (uint i = 0; i < N; ++i) inputs[i] = grp.slots[i];
    float sum[N][4] = {};
    if (N == 1u && s.inter % 512u == 0u) seq2_dot_at<4, N, 2>(hidden, inputs, tile, s.inter, lane, sum);
    else seq2_dot_at<4, N, 1>(hidden, inputs, tile, s.inter, lane, sum);
    if (lane == 0) {
        #pragma clang loop unroll(full)
        for (uint i = 0; i < N; ++i) {
            device float *dst = slot_out + ulong(grp.slots[i]) * s.latent + row;
            dst[0] = sum[i][0];
            dst[1] = sum[i][1];
            dst[2] = sum[i][2];
            dst[3] = sum[i][3];
        }
    }
}

kernel void m5_moe_w2_grp_u2(constant M5MoeShape &s [[buffer(0)]],
                             device const M5ExpertGroup *groups [[buffer(1)]],
                             device const uint *group_count [[buffer(2)]],
                             device const float *hidden [[buffer(3)]],
                             device float *slot_out [[buffer(4)]],
                             device const uint *stop [[buffer(5)]],
                             uint3 pos [[thread_position_in_grid]],
                             uint lane [[thread_index_in_simdgroup]]) {
    if (*stop) return;
    uint g = pos.y;
    if (g >= *group_count) return;
    uint row = (pos.x / 32u) * 4u;
    if (row >= s.latent) return;
    M5ExpertGroup grp = groups[g];
    device const uint *w2 = grp.plane.w2;
    Seq2Row tile[4] = {
        m5_expert_row2(w2, row + 0u, s.inter, s.latent),
        m5_expert_row2(w2, row + 1u, s.inter, s.latent),
        m5_expert_row2(w2, row + 2u, s.inter, s.latent),
        m5_expert_row2(w2, row + 3u, s.inter, s.latent),
    };
    if (grp.n == 4u) m5_moe_w2_grp_u2_run<4>(hidden, tile, grp, s, slot_out, row, lane);
    else if (grp.n == 3u) m5_moe_w2_grp_u2_run<3>(hidden, tile, grp, s, slot_out, row, lane);
    else if (grp.n == 2u) m5_moe_w2_grp_u2_run<2>(hidden, tile, grp, s, slot_out, row, lane);
    else m5_moe_w2_grp_u2_run<1>(hidden, tile, grp, s, slot_out, row, lane);
}

kernel void m5_moe_reduce(constant M5MoeShape &s [[buffer(0)]],
                          device const float *slot_out [[buffer(1)]],
                          device const float *weights [[buffer(2)]],
                          device float *mixture [[buffer(3)]],
                          device atomic_uint *invalid [[buffer(4)]],
                          device const uint *stop [[buffer(5)]],
                          uint2 pos [[thread_position_in_grid]]) {
    if (*stop) return;
    uint row = pos.x;
    uint tok = pos.y;
    if (row >= s.latent || tok >= s.count) return;
    uint base_slot = tok * s.top_k;
    float total = 0.0f;
    for (uint r = 0u; r < s.top_k; ++r) {
        total = fma(slot_out[ulong(base_slot + r) * s.latent + row], weights[base_slot + r], total);
    }
    if (!isfinite(total)) atomic_fetch_or_explicit(invalid, 1u << (tok & 31u), memory_order_relaxed);
    mixture[ulong(tok) * s.latent + row] = total;
}

// ---------------------------------------------------------------------------
// Mistral 5 Built-in MTP Kernels (Fusion, Non-Mutating RMSNorm, Residual Add,
// and Indirect MXFP4 MoE reusing quant.metal's OCP FP4/UE8M0 primitives)
// ---------------------------------------------------------------------------

struct M5MtpFuseShape {
    uint hidden, count, norm_e_off, norm_h_off;
    float eps;
};

// Grid: (count, 2, 1), TG: (256, 1, 1).
// group.y == 0 writes rms_norm(emb, norm_e) into cat[tok, 0..H].
// group.y == 1 writes rms_norm(h_in, norm_h) into cat[tok, H..2H].
kernel void m5_mtp_fuse_cat(constant M5MtpFuseShape &s [[buffer(0)]],
                            device const float *emb [[buffer(1)]],
                            device const float *h_in [[buffer(2)]],
                            device const float *aux [[buffer(3)]],
                            device float *cat [[buffer(4)]],
                            device atomic_uint *invalid [[buffer(5)]],
                            device const uint *stop [[buffer(6)]],
                            uint2 group [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]],
                            uint sg [[simdgroup_index_in_threadgroup]]) {
    if (*stop || group.x >= s.count) return;
    threadgroup float partials[8], inv;
    uint token = group.x;
    uint half_idx = group.y;
    uint h4 = s.hidden >> 2;
    device const float4 *src = reinterpret_cast<device const float4 *>(
        (half_idx == 0u ? emb : h_in) + ulong(token) * s.hidden);
    device const float4 *wt = reinterpret_cast<device const float4 *>(
        aux + (half_idx == 0u ? s.norm_e_off : s.norm_h_off));
    device float4 *dst = reinterpret_cast<device float4 *>(
        cat + ulong(token) * (2u * s.hidden) + ulong(half_idx) * s.hidden);

    float4 vals[6];
    float sum_sq = 0.0f;
    #pragma clang loop unroll(full)
    for (uint k = 0; k < 6u; ++k) {
        uint i = tid + k * 256u;
        if (i < h4) {
            float4 v = src[i];
            vals[k] = v;
            sum_sq += dot(v, v);
        }
    }
    float sg_sum = simd_sum(sum_sq);
    if (lane == 0) partials[sg] = sg_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float tot = simd_sum(lane < 8u ? partials[lane] : 0.0f);
        if (lane == 0) {
            if (!isfinite(tot)) atomic_fetch_or_explicit(invalid, 1u << (token & 31u), memory_order_relaxed);
            inv = rsqrt(tot / float(s.hidden) + s.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float iv = inv;
    bool bad = false;
    #pragma clang loop unroll(full)
    for (uint k = 0; k < 6u; ++k) {
        uint i = tid + k * 256u;
        if (i < h4) {
            float4 y = vals[k] * iv * wt[i];
            bad |= !isfinite(y.x) || !isfinite(y.y) || !isfinite(y.z) || !isfinite(y.w);
            dst[i] = y;
        }
    }
    if (simd_any(bad) && lane == 0) atomic_fetch_or_explicit(invalid, 1u << (token & 31u), memory_order_relaxed);
}

// Non-mutating RMSNorm (x -> out), preserving x for residual add / shortcut path.
kernel void m5_rms_norm_out(constant M5RmsShape &s [[buffer(0)]],
                            device const float *x [[buffer(1)]],
                            device const float *aux [[buffer(2)]],
                            device float *out [[buffer(3)]],
                            device atomic_uint *invalid [[buffer(4)]],
                            device const uint *stop [[buffer(5)]],
                            uint token [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]],
                            uint sg [[simdgroup_index_in_threadgroup]]) {
    if (*stop || token >= s.count) return;
    threadgroup float partials[8], inv;
    uint w4 = s.width >> 2;
    device const float4 *x4 = reinterpret_cast<device const float4 *>(x + ulong(token) * s.width);
    device const float4 *wt4 = reinterpret_cast<device const float4 *>(aux + s.norm_off);
    device float4 *o4 = reinterpret_cast<device float4 *>(out + ulong(token) * s.width);
    float4 vals[6];
    float sum_sq = 0.0f;
    if (w4 <= 1536u) {
        #pragma clang loop unroll(full)
        for (uint k = 0; k < 6u; ++k) {
            uint i = tid + k * 256u;
            if (i < w4) {
                float4 v = x4[i];
                vals[k] = v;
                sum_sq += dot(v, v);
            }
        }
        float sg_sum = simd_sum(sum_sq);
        if (lane == 0) partials[sg] = sg_sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
            float tot = simd_sum(lane < 8u ? partials[lane] : 0.0f);
            if (lane == 0) {
                if (!isfinite(tot)) atomic_fetch_or_explicit(invalid, 1u << (token & 31u), memory_order_relaxed);
                inv = rsqrt(tot / float(s.width) + s.eps);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float iv = inv;
        bool bad = false;
        #pragma clang loop unroll(full)
        for (uint k = 0; k < 6u; ++k) {
            uint i = tid + k * 256u;
            if (i < w4) {
                float4 y = vals[k] * iv * wt4[i];
                bad |= !isfinite(y.x) || !isfinite(y.y) || !isfinite(y.z) || !isfinite(y.w);
                o4[i] = y;
            }
        }
        if (simd_any(bad) && lane == 0) atomic_fetch_or_explicit(invalid, 1u << (token & 31u), memory_order_relaxed);
        return;
    }
    for (uint i = tid; i < w4; i += 256u) {
        float4 v = x4[i];
        sum_sq += dot(v, v);
    }
    float sg_sum = simd_sum(sum_sq);
    if (lane == 0) partials[sg] = sg_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float tot = simd_sum(lane < 8u ? partials[lane] : 0.0f);
        if (lane == 0) {
            if (!isfinite(tot)) atomic_fetch_or_explicit(invalid, 1u << (token & 31u), memory_order_relaxed);
            inv = rsqrt(tot / float(s.width) + s.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float iv = inv;
    bool bad = false;
    for (uint i = tid; i < w4; i += 256u) {
        float4 y = x4[i] * iv * wt4[i];
        bad |= !isfinite(y.x) || !isfinite(y.y) || !isfinite(y.z) || !isfinite(y.w);
        o4[i] = y;
    }
    if (simd_any(bad) && lane == 0) atomic_fetch_or_explicit(invalid, 1u << (token & 31u), memory_order_relaxed);
}

struct M5AddShape {
    uint width, count, has_b, pad;
};

kernel void m5_add_residual(constant M5AddShape &s [[buffer(0)]],
                            device float *x [[buffer(1)]],
                            device const float *a [[buffer(2)]],
                            device const float *b [[buffer(3)]],
                            device atomic_uint *invalid [[buffer(4)]],
                            device const uint *stop [[buffer(5)]],
                            uint gid [[thread_position_in_grid]]) {
    if (*stop) return;
    uint w4 = s.width >> 2;
    if (gid >= s.count * w4) return;
    uint token = gid / w4;
    auto x4 = reinterpret_cast<device float4 *>(x);
    auto a4 = reinterpret_cast<device const float4 *>(a);
    float4 v = x4[gid] + a4[gid];
    if (s.has_b) {
        auto b4 = reinterpret_cast<device const float4 *>(b);
        v += b4[gid];
    }
    if (!isfinite(v.x) || !isfinite(v.y) || !isfinite(v.z) || !isfinite(v.w)) {
        atomic_fetch_or_explicit(invalid, 1u << (token & 31u), memory_order_relaxed);
    }
    x4[gid] = v;
}

// Indirect MXFP4 (4-bit E2M1, UE8M0 group-32) w1 [inter, latent] + clamped squared ReLU.
// 4 rows per SIMD across (inter/4, count * top_k): each lane owns 8 contiguous FP4
// nibbles inside ONE single group-32 (gi = (col >> 5) + (lane >> 2)).
kernel void m5_mxfp4_moe_w1_act(constant M5MoeShape &s [[buffer(0)]],
                                device const M5ExpertPlane *selected [[buffer(1)]],
                                device const float *latent [[buffer(2)]],
                                device float *hidden [[buffer(3)]],
                                device const uint *stop [[buffer(4)]],
                                uint3 pos [[thread_position_in_grid]],
                                uint lane [[thread_index_in_simdgroup]]) {
    if (*stop) return;
    uint row = (pos.x / 32u) * 4u;
    uint slot = pos.y;
    if (row >= s.inter || slot >= s.count * s.top_k) return;
    uint token = slot / s.top_k;
    device const uint *base = selected[slot].w1;
    uint w_stride = s.latent >> 3;
    uint s_stride = s.latent >> 5;
    device const uint *w0 = base + ulong(row) * w_stride;
    device const uchar *sc_base = reinterpret_cast<device const uchar *>(base + ulong(s.inter) * w_stride);
    device const uchar *s0 = sc_base + ulong(row) * s_stride;
    auto x4 = reinterpret_cast<device const float4 *>(latent + ulong(token) * s.latent);

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    uint lg = lane >> 2;
    for (uint col = 0; col < s.latent; col += 256u) {
        uint wi = (col >> 3) + lane;
        uint gi = (col >> 5) + lg;
        uint xoff4 = (col >> 2) + lane * 2u;
        float4 xa = x4[xoff4];
        float4 xb = x4[xoff4 + 1u];

        uint p0 = w0[wi];
        uint p1 = w0[w_stride + wi];
        uint p2 = w0[2u * w_stride + wi];
        uint p3 = w0[3u * w_stride + wi];

        float sc0 = quant_ue8m0_to_float(s0[gi]);
        float sc1 = quant_ue8m0_to_float(s0[s_stride + gi]);
        float sc2 = quant_ue8m0_to_float(s0[2u * s_stride + gi]);
        float sc3 = quant_ue8m0_to_float(s0[3u * s_stride + gi]);

        float d0 = dot(float4(quant_decode_fp4_u16(ushort(p0))), xa)
                 + dot(float4(quant_decode_fp4_u16(ushort(p0 >> 16))), xb);
        float d1 = dot(float4(quant_decode_fp4_u16(ushort(p1))), xa)
                 + dot(float4(quant_decode_fp4_u16(ushort(p1 >> 16))), xb);
        float d2 = dot(float4(quant_decode_fp4_u16(ushort(p2))), xa)
                 + dot(float4(quant_decode_fp4_u16(ushort(p2 >> 16))), xb);
        float d3 = dot(float4(quant_decode_fp4_u16(ushort(p3))), xa)
                 + dot(float4(quant_decode_fp4_u16(ushort(p3 >> 16))), xb);

        acc0 = fma(d0, sc0, acc0);
        acc1 = fma(d1, sc1, acc1);
        acc2 = fma(d2, sc2, acc2);
        acc3 = fma(d3, sc3, acc3);
    }
    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);
    acc2 = simd_sum(acc2);
    acc3 = simd_sum(acc3);
    if (lane < 4u) {
        float v = (lane == 0u) ? acc0 : (lane == 1u) ? acc1 : (lane == 2u) ? acc2 : acc3;
        hidden[ulong(slot) * s.inter + row + lane] = m5_clamp_sq_relu(v, s.clamp_scale);
    }
}

// Fused indirect MXFP4 w2 [latent, inter] + weighted sum across top_k experts.
// Grid: (latent, count, 1), TG: (top_k * 32, 1, 1).
// When inter % 512 == 0: 8-byte uint2 coalesced loads (16 FP4 elements/lane, all inside ONE group-32!).
kernel void m5_mxfp4_moe_w2_combine(constant M5MoeShape &s [[buffer(0)]],
                                    device const M5ExpertPlane *selected [[buffer(1)]],
                                    device const float *weights [[buffer(2)]],
                                    device const float *hidden [[buffer(3)]],
                                    device float *mixture [[buffer(4)]],
                                    device atomic_uint *invalid [[buffer(5)]],
                                    device const uint *stop [[buffer(6)]],
                                    uint2 group [[threadgroup_position_in_grid]],
                                    uint lane [[thread_index_in_simdgroup]],
                                    uint sg [[simdgroup_index_in_threadgroup]]) {
    if (*stop) return;
    threadgroup float partials[16];
    uint row = group.x;
    uint token = group.y;
    if (row >= s.latent || token >= s.count || sg >= s.top_k) return;
    uint slot = token * s.top_k + sg;
    device const uint *base = selected[slot].w2;
    uint w_stride = s.inter >> 3;
    uint s_stride = s.inter >> 5;
    device const uint *wrow = base + ulong(row) * w_stride;
    device const uchar *srow = reinterpret_cast<device const uchar *>(base + ulong(s.latent) * w_stride)
                             + ulong(row) * s_stride;
    auto x4 = reinterpret_cast<device const float4 *>(hidden + ulong(slot) * s.inter);

    float acc = 0.0f;
    if (s.inter % 512u == 0u) {
        auto w64 = reinterpret_cast<device const uint2 *>(wrow);
        uint lg = lane >> 1;
        for (uint col = 0; col < s.inter; col += 512u) {
            uint2 pk = w64[(col >> 4) + lane];
            float sc = quant_ue8m0_to_float(srow[(col >> 5) + lg]);
            uint xoff4 = (col >> 2) + lane * 4u;
            float d = dot(float4(quant_decode_fp4_u16(ushort(pk.x))),       x4[xoff4 + 0u])
                    + dot(float4(quant_decode_fp4_u16(ushort(pk.x >> 16))), x4[xoff4 + 1u])
                    + dot(float4(quant_decode_fp4_u16(ushort(pk.y))),       x4[xoff4 + 2u])
                    + dot(float4(quant_decode_fp4_u16(ushort(pk.y >> 16))), x4[xoff4 + 3u]);
            acc = fma(d, sc, acc);
        }
    } else {
        uint lg = lane >> 2;
        for (uint col = 0; col < s.inter; col += 256u) {
            uint pk = wrow[(col >> 3) + lane];
            float sc = quant_ue8m0_to_float(srow[(col >> 5) + lg]);
            uint xoff4 = (col >> 2) + lane * 2u;
            float d = dot(float4(quant_decode_fp4_u16(ushort(pk))),       x4[xoff4 + 0u])
                    + dot(float4(quant_decode_fp4_u16(ushort(pk >> 16))), x4[xoff4 + 1u]);
            acc = fma(d, sc, acc);
        }
    }
    acc = simd_sum(acc);
    if (lane == 0) {
        partials[sg] = acc * weights[slot];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float v = (lane < s.top_k) ? partials[lane] : 0.0f;
        float total = simd_sum(v);
        if (lane == 0) {
            if (!isfinite(total)) atomic_fetch_or_explicit(invalid, 1u << (token & 31u), memory_order_relaxed);
            mixture[ulong(token) * s.latent + row] = total;
        }
    }
}

// Grouped indirect MXFP4 w1 [inter, latent] + clamped squared ReLU for N = 1..4 slots
// sharing the SAME expert plane: reads each MXFP4 weight row ONCE across all N tokens!
template <uint N>
inline void m5_mxfp4_moe_w1_grp_run(device const float *latent,
                                    device const uint *base,
                                    thread const M5ExpertGroup &grp,
                                    constant M5MoeShape &s,
                                    device float *hidden,
                                    uint row,
                                    uint lane) {
    uint inputs[N];
    #pragma clang loop unroll(full)
    for (uint i = 0; i < N; ++i) inputs[i] = grp.slots[i] / s.top_k;
    uint w_stride = s.latent >> 3;
    uint s_stride = s.latent >> 5;
    uint cols4 = s.latent >> 2;
    device const uint *w0 = base + ulong(row) * w_stride;
    device const uchar *sc_base = reinterpret_cast<device const uchar *>(base + ulong(s.inter) * w_stride);
    device const uchar *s0 = sc_base + ulong(row) * s_stride;
    auto x4 = reinterpret_cast<device const float4 *>(latent);

    float acc[N][4] = {};
    uint lg = lane >> 2;
    for (uint col = 0; col < s.latent; col += 256u) {
        uint wi = (col >> 3) + lane;
        uint gi = (col >> 5) + lg;
        uint p0 = w0[wi];
        uint p1 = w0[w_stride + wi];
        uint p2 = w0[2u * w_stride + wi];
        uint p3 = w0[3u * w_stride + wi];
        float sc0 = quant_ue8m0_to_float(s0[gi]);
        float sc1 = quant_ue8m0_to_float(s0[s_stride + gi]);
        float sc2 = quant_ue8m0_to_float(s0[2u * s_stride + gi]);
        float sc3 = quant_ue8m0_to_float(s0[3u * s_stride + gi]);

        float4 w0a = float4(quant_decode_fp4_u16(ushort(p0))) * sc0;
        float4 w0b = float4(quant_decode_fp4_u16(ushort(p0 >> 16))) * sc0;
        float4 w1a = float4(quant_decode_fp4_u16(ushort(p1))) * sc1;
        float4 w1b = float4(quant_decode_fp4_u16(ushort(p1 >> 16))) * sc1;
        float4 w2a = float4(quant_decode_fp4_u16(ushort(p2))) * sc2;
        float4 w2b = float4(quant_decode_fp4_u16(ushort(p2 >> 16))) * sc2;
        float4 w3a = float4(quant_decode_fp4_u16(ushort(p3))) * sc3;
        float4 w3b = float4(quant_decode_fp4_u16(ushort(p3 >> 16))) * sc3;

        uint xoff4 = (col >> 2) + lane * 2u;
        #pragma clang loop unroll(full)
        for (uint i = 0; i < N; ++i) {
            ulong base4 = ulong(inputs[i]) * cols4 + xoff4;
            float4 xa = x4[base4];
            float4 xb = x4[base4 + 1u];
            acc[i][0] += dot(w0a, xa) + dot(w0b, xb);
            acc[i][1] += dot(w1a, xa) + dot(w1b, xb);
            acc[i][2] += dot(w2a, xa) + dot(w2b, xb);
            acc[i][3] += dot(w3a, xa) + dot(w3b, xb);
        }
    }
    #pragma clang loop unroll(full)
    for (uint i = 0; i < N; ++i) {
        float r0 = simd_sum(acc[i][0]);
        float r1 = simd_sum(acc[i][1]);
        float r2 = simd_sum(acc[i][2]);
        float r3 = simd_sum(acc[i][3]);
        if (lane < 4u) {
            float v = (lane == 0u) ? r0 : (lane == 1u) ? r1 : (lane == 2u) ? r2 : r3;
            hidden[ulong(grp.slots[i]) * s.inter + row + lane] = m5_clamp_sq_relu(v, s.clamp_scale);
        }
    }
}

kernel void m5_mxfp4_moe_w1_act_grp(constant M5MoeShape &s [[buffer(0)]],
                                    device const M5ExpertGroup *groups [[buffer(1)]],
                                    device const uint *group_count [[buffer(2)]],
                                    device const float *latent [[buffer(3)]],
                                    device float *hidden [[buffer(4)]],
                                    device const uint *stop [[buffer(5)]],
                                    uint3 pos [[thread_position_in_grid]],
                                    uint lane [[thread_index_in_simdgroup]]) {
    if (*stop) return;
    uint g = pos.y;
    if (g >= *group_count) return;
    uint row = (pos.x / 32u) * 4u;
    if (row >= s.inter) return;
    M5ExpertGroup grp = groups[g];
    device const uint *w1 = grp.plane.w1;
    if (grp.n == 4u) m5_mxfp4_moe_w1_grp_run<4>(latent, w1, grp, s, hidden, row, lane);
    else if (grp.n == 3u) m5_mxfp4_moe_w1_grp_run<3>(latent, w1, grp, s, hidden, row, lane);
    else if (grp.n == 2u) m5_mxfp4_moe_w1_grp_run<2>(latent, w1, grp, s, hidden, row, lane);
    else m5_mxfp4_moe_w1_grp_run<1>(latent, w1, grp, s, hidden, row, lane);
}

// Grouped indirect MXFP4 w2 [latent, inter] for N = 1..4 slots sharing the SAME expert plane.
template <uint N>
inline void m5_mxfp4_moe_w2_grp_run(device const float *hidden,
                                    device const uint *base,
                                    thread const M5ExpertGroup &grp,
                                    constant M5MoeShape &s,
                                    device float *slot_out,
                                    uint row,
                                    uint lane) {
    uint w_stride = s.inter >> 3;
    uint s_stride = s.inter >> 5;
    uint cols4 = s.inter >> 2;
    device const uint *w0 = base + ulong(row) * w_stride;
    device const uchar *sc_base = reinterpret_cast<device const uchar *>(base + ulong(s.latent) * w_stride);
    device const uchar *s0 = sc_base + ulong(row) * s_stride;
    auto x4 = reinterpret_cast<device const float4 *>(hidden);

    float acc[N][4] = {};
    uint lg = lane >> 2;
    for (uint col = 0; col < s.inter; col += 256u) {
        uint wi = (col >> 3) + lane;
        uint gi = (col >> 5) + lg;
        uint p0 = w0[wi];
        uint p1 = w0[w_stride + wi];
        uint p2 = w0[2u * w_stride + wi];
        uint p3 = w0[3u * w_stride + wi];
        float sc0 = quant_ue8m0_to_float(s0[gi]);
        float sc1 = quant_ue8m0_to_float(s0[s_stride + gi]);
        float sc2 = quant_ue8m0_to_float(s0[2u * s_stride + gi]);
        float sc3 = quant_ue8m0_to_float(s0[3u * s_stride + gi]);

        float4 w0a = float4(quant_decode_fp4_u16(ushort(p0))) * sc0;
        float4 w0b = float4(quant_decode_fp4_u16(ushort(p0 >> 16))) * sc0;
        float4 w1a = float4(quant_decode_fp4_u16(ushort(p1))) * sc1;
        float4 w1b = float4(quant_decode_fp4_u16(ushort(p1 >> 16))) * sc1;
        float4 w2a = float4(quant_decode_fp4_u16(ushort(p2))) * sc2;
        float4 w2b = float4(quant_decode_fp4_u16(ushort(p2 >> 16))) * sc2;
        float4 w3a = float4(quant_decode_fp4_u16(ushort(p3))) * sc3;
        float4 w3b = float4(quant_decode_fp4_u16(ushort(p3 >> 16))) * sc3;

        uint xoff4 = (col >> 2) + lane * 2u;
        #pragma clang loop unroll(full)
        for (uint i = 0; i < N; ++i) {
            ulong base4 = ulong(grp.slots[i]) * cols4 + xoff4;
            float4 xa = x4[base4];
            float4 xb = x4[base4 + 1u];
            acc[i][0] += dot(w0a, xa) + dot(w0b, xb);
            acc[i][1] += dot(w1a, xa) + dot(w1b, xb);
            acc[i][2] += dot(w2a, xa) + dot(w2b, xb);
            acc[i][3] += dot(w3a, xa) + dot(w3b, xb);
        }
    }
    #pragma clang loop unroll(full)
    for (uint i = 0; i < N; ++i) {
        float r0 = simd_sum(acc[i][0]);
        float r1 = simd_sum(acc[i][1]);
        float r2 = simd_sum(acc[i][2]);
        float r3 = simd_sum(acc[i][3]);
        if (lane < 4u) {
            float v = (lane == 0u) ? r0 : (lane == 1u) ? r1 : (lane == 2u) ? r2 : r3;
            slot_out[ulong(grp.slots[i]) * s.latent + row + lane] = v;
        }
    }
}

kernel void m5_mxfp4_moe_w2_grp(constant M5MoeShape &s [[buffer(0)]],
                                device const M5ExpertGroup *groups [[buffer(1)]],
                                device const uint *group_count [[buffer(2)]],
                                device const float *hidden [[buffer(3)]],
                                device float *slot_out [[buffer(4)]],
                                device const uint *stop [[buffer(5)]],
                                uint3 pos [[thread_position_in_grid]],
                                uint lane [[thread_index_in_simdgroup]]) {
    if (*stop) return;
    uint g = pos.y;
    if (g >= *group_count) return;
    uint row = (pos.x / 32u) * 4u;
    if (row >= s.latent) return;
    M5ExpertGroup grp = groups[g];
    device const uint *w2 = grp.plane.w2;
    if (grp.n == 4u) m5_mxfp4_moe_w2_grp_run<4>(hidden, w2, grp, s, slot_out, row, lane);
    else if (grp.n == 3u) m5_mxfp4_moe_w2_grp_run<3>(hidden, w2, grp, s, slot_out, row, lane);
    else if (grp.n == 2u) m5_mxfp4_moe_w2_grp_run<2>(hidden, w2, grp, s, slot_out, row, lane);
    else m5_mxfp4_moe_w2_grp_run<1>(hidden, w2, grp, s, slot_out, row, lane);
}

// ---------------------------------------------------------------------------
// Fast 2-bit g64 Draft lm_head Shadow + Top-K Exact 8-bit Rescore (MTP only!)
// Target verification ALWAYS uses the full unmodified 8-bit lm_head for 100%
// bit-exact output parity.
// ---------------------------------------------------------------------------

struct M5Q2Shape {
    uint rows, cols, cand_count, pad;
};

inline ushort m5_pack_bf16(float v) {
    uint u = as_type<uint>(v);
    uint abs_u = u & 0x7fffffffu;
    if (abs_u > 0x7f800000u) return ushort((u >> 16) | 0x0040u); // preserve NaN
    return ushort((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

inline float m5_dot_q2_16(uint pk, float4 a, float4 b, float4 c, float4 d) {
    return dot(float4(pk & 3u, (pk >> 2) & 3u, (pk >> 4) & 3u, (pk >> 6) & 3u), a)
         + dot(float4((pk >> 8) & 3u, (pk >> 10) & 3u, (pk >> 12) & 3u, (pk >> 14) & 3u), b)
         + dot(float4((pk >> 16) & 3u, (pk >> 18) & 3u, (pk >> 20) & 3u, (pk >> 22) & 3u), c)
         + dot(float4((pk >> 24) & 3u, (pk >> 26) & 3u, (pk >> 28) & 3u, pk >> 30), d);
}

// One-time GPU quantization of packed 8-bit g64 lm_head -> 2-bit affine g64 (~3 ms once).
// Grid: (rows, 1, 1), TG: (32, 1, 1).
kernel void m5_quantize_q8_to_q2(constant M5Q2Shape &s [[buffer(0)]],
                                 device const uchar *w8 [[buffer(1)]],
                                 device const ushort *s8 [[buffer(2)]],
                                 device const ushort *b8 [[buffer(3)]],
                                 device uint *w2 [[buffer(4)]],
                                 device ushort *s2 [[buffer(5)]],
                                 device ushort *b2 [[buffer(6)]],
                                 uint row [[threadgroup_position_in_grid]],
                                 uint lane [[thread_index_in_simdgroup]]) {
    if (row >= s.rows) return;
    uint groups = s.cols >> 6;
    device const uchar *wr8 = w8 + ulong(row) * s.cols;
    device const ushort *sr8 = s8 + ulong(row) * groups;
    device const ushort *br8 = b8 + ulong(row) * groups;
    device uint *wr2 = w2 + ulong(row) * (s.cols >> 4);
    device ushort *sr2 = s2 + ulong(row) * groups;
    device ushort *br2 = b2 + ulong(row) * groups;
    uint sub = lane & 7u;
    uint word_in_grp = lane >> 3;

    for (uint g = 0u; g < groups; ++g) {
        float sc8 = unpack_bf16_1(sr8[g]);
        float bi8 = unpack_bf16_1(br8[g]);
        uint base = g * 64u + lane * 2u;
        float v0 = fma(float(wr8[base]), sc8, bi8);
        float v1 = fma(float(wr8[base + 1u]), sc8, bi8);
        float lo = simd_min(min(v0, v1));
        float hi = simd_max(max(v0, v1));
        float span = hi - lo;
        ushort bi2_u = m5_pack_bf16(lo);
        ushort sc2_u = m5_pack_bf16(span * (1.0f / 3.0f));
        float bi2 = unpack_bf16_1(bi2_u);
        float sc2 = unpack_bf16_1(sc2_u);
        float inv = (sc2 > 1e-12f) ? (1.0f / sc2) : 0.0f;
        uint q0 = (sc2 > 1e-12f) ? uint(clamp(rint((v0 - bi2) * inv), 0.0f, 3.0f)) : 0u;
        uint q1 = (sc2 > 1e-12f) ? uint(clamp(rint((v1 - bi2) * inv), 0.0f, 3.0f)) : 0u;
        uint w = (q0 | (q1 << 2u)) << (sub * 4u);
        w |= simd_shuffle_xor(w, 1);
        w |= simd_shuffle_xor(w, 2);
        w |= simd_shuffle_xor(w, 4);
        if (sub == 0u) wr2[g * 4u + word_in_grp] = w;
        if (lane == 0u) {
            sr2[g] = sc2_u;
            br2[g] = bi2_u;
        }
    }
}

// Stage 1: Scan all vocab rows at 2-bit g64 (240 MiB -> ~0.43 ms), emitting 1 best
// candidate token ID per 128-row block (2,048 candidates, zero full logits write!).
// Grid: (rows / 128, 1, 1), TG: (128, 1, 1) (4 SIMDs x 8 quads = 128 rows/TG).
kernel void m5_q2_lm_head_topk(constant M5Q2Shape &s [[buffer(0)]],
                               device const float *x [[buffer(1)]],
                               device const uint *w2 [[buffer(2)]],
                               device const ushort *s2 [[buffer(3)]],
                               device const ushort *b2 [[buffer(4)]],
                               device uint *cand_ids [[buffer(5)]],
                               device const uint *stop [[buffer(6)]],
                               uint group [[threadgroup_position_in_grid]],
                               uint lane [[thread_index_in_simdgroup]],
                               uint sg [[simdgroup_index_in_threadgroup]]) {
    if (*stop) return;
    threadgroup float tg_val[4];
    threadgroup uint tg_id[4];
    uint base_row = group * 128u + sg * 32u;
    if (base_row >= s.rows) return;
    ulong w64_stride = s.cols >> 5; // uint2 per row (32 elems/uint2)
    ulong p_stride = s.cols >> 6;   // groups per row
    auto w64 = reinterpret_cast<device const uint2 *>(w2);
    auto x4 = reinterpret_cast<device const float4 *>(x);
    uint lg = lane >> 1;

    float best_val = -INFINITY;
    uint best_id = base_row;

    for (uint q = 0u; q < 8u; ++q) {
        uint row = base_row + q * 4u;
        auto w0 = w64 + ulong(row) * w64_stride;
        auto w1 = w0 + w64_stride;
        auto w2r = w1 + w64_stride;
        auto w3 = w2r + w64_stride;
        auto sr0 = s2 + ulong(row) * p_stride;
        auto br0 = b2 + ulong(row) * p_stride;

        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        uint col_end = s.cols & ~1023u;
        for (uint col = 0u; col < col_end; col += 1024u) {
            uint xoff4 = (col >> 2) + lane * 8u;
            float4 x0 = x4[xoff4 + 0u], x1 = x4[xoff4 + 1u], x2 = x4[xoff4 + 2u], x3 = x4[xoff4 + 3u];
            float4 x4v = x4[xoff4 + 4u], x5 = x4[xoff4 + 5u], x6 = x4[xoff4 + 6u], x7 = x4[xoff4 + 7u];
            float sx = ((x0.x + x0.y) + (x0.z + x0.w)) + ((x1.x + x1.y) + (x1.z + x1.w))
                     + ((x2.x + x2.y) + (x2.z + x2.w)) + ((x3.x + x3.y) + (x3.z + x3.w))
                     + ((x4v.x + x4v.y) + (x4v.z + x4v.w)) + ((x5.x + x5.y) + (x5.z + x5.w))
                     + ((x6.x + x6.y) + (x6.z + x6.w)) + ((x7.x + x7.y) + (x7.z + x7.w));
            uint wi = (col >> 5) + lane;
            uint gi = (col >> 6) + lg;

            uint2 p0 = w0[wi];
            float d0 = m5_dot_q2_16(p0.x, x0, x1, x2, x3) + m5_dot_q2_16(p0.y, x4v, x5, x6, x7);
            a0 = fma(d0, unpack_bf16_1(sr0[gi]), fma(sx, unpack_bf16_1(br0[gi]), a0));

            uint2 p1 = w1[wi];
            float d1 = m5_dot_q2_16(p1.x, x0, x1, x2, x3) + m5_dot_q2_16(p1.y, x4v, x5, x6, x7);
            a1 = fma(d1, unpack_bf16_1(sr0[p_stride + gi]), fma(sx, unpack_bf16_1(br0[p_stride + gi]), a1));

            uint2 p2 = w2r[wi];
            float d2 = m5_dot_q2_16(p2.x, x0, x1, x2, x3) + m5_dot_q2_16(p2.y, x4v, x5, x6, x7);
            a2 = fma(d2, unpack_bf16_1(sr0[2u * p_stride + gi]), fma(sx, unpack_bf16_1(br0[2u * p_stride + gi]), a2));

            uint2 p3 = w3[wi];
            float d3 = m5_dot_q2_16(p3.x, x0, x1, x2, x3) + m5_dot_q2_16(p3.y, x4v, x5, x6, x7);
            a3 = fma(d3, unpack_bf16_1(sr0[3u * p_stride + gi]), fma(sx, unpack_bf16_1(br0[3u * p_stride + gi]), a3));
        }
        if ((s.cols & 512u) != 0u && lane < 16u) {
            uint col = col_end;
            uint xoff4 = (col >> 2) + lane * 8u;
            float4 x0 = x4[xoff4 + 0u], x1 = x4[xoff4 + 1u], x2 = x4[xoff4 + 2u], x3 = x4[xoff4 + 3u];
            float4 x4v = x4[xoff4 + 4u], x5 = x4[xoff4 + 5u], x6 = x4[xoff4 + 6u], x7 = x4[xoff4 + 7u];
            float sx = ((x0.x + x0.y) + (x0.z + x0.w)) + ((x1.x + x1.y) + (x1.z + x1.w))
                     + ((x2.x + x2.y) + (x2.z + x2.w)) + ((x3.x + x3.y) + (x3.z + x3.w))
                     + ((x4v.x + x4v.y) + (x4v.z + x4v.w)) + ((x5.x + x5.y) + (x5.z + x5.w))
                     + ((x6.x + x6.y) + (x6.z + x6.w)) + ((x7.x + x7.y) + (x7.z + x7.w));
            uint wi = (col >> 5) + lane;
            uint gi = (col >> 6) + lg;

            uint2 p0 = w0[wi];
            float d0 = m5_dot_q2_16(p0.x, x0, x1, x2, x3) + m5_dot_q2_16(p0.y, x4v, x5, x6, x7);
            a0 = fma(d0, unpack_bf16_1(sr0[gi]), fma(sx, unpack_bf16_1(br0[gi]), a0));

            uint2 p1 = w1[wi];
            float d1 = m5_dot_q2_16(p1.x, x0, x1, x2, x3) + m5_dot_q2_16(p1.y, x4v, x5, x6, x7);
            a1 = fma(d1, unpack_bf16_1(sr0[p_stride + gi]), fma(sx, unpack_bf16_1(br0[p_stride + gi]), a1));

            uint2 p2 = w2r[wi];
            float d2 = m5_dot_q2_16(p2.x, x0, x1, x2, x3) + m5_dot_q2_16(p2.y, x4v, x5, x6, x7);
            a2 = fma(d2, unpack_bf16_1(sr0[2u * p_stride + gi]), fma(sx, unpack_bf16_1(br0[2u * p_stride + gi]), a2));

            uint2 p3 = w3[wi];
            float d3 = m5_dot_q2_16(p3.x, x0, x1, x2, x3) + m5_dot_q2_16(p3.y, x4v, x5, x6, x7);
            a3 = fma(d3, unpack_bf16_1(sr0[3u * p_stride + gi]), fma(sx, unpack_bf16_1(br0[3u * p_stride + gi]), a3));
        }
        a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);
        if (lane == 0u) {
            if (a0 > best_val) { best_val = a0; best_id = row + 0u; }
            if (a1 > best_val) { best_val = a1; best_id = row + 1u; }
            if (a2 > best_val) { best_val = a2; best_id = row + 2u; }
            if (a3 > best_val) { best_val = a3; best_id = row + 3u; }
        }
    }
    if (lane == 0u) {
        tg_val[sg] = best_val;
        tg_id[sg] = best_id;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane == 0u) {
        float bv = tg_val[0];
        uint bi = tg_id[0];
        for (uint k = 1u; k < 4u; ++k) {
            if (tg_val[k] > bv || (tg_val[k] == bv && tg_id[k] < bi)) {
                bv = tg_val[k];
                bi = tg_id[k];
            }
        }
        cand_ids[group] = bi;
    }
}

// Stage 2: Exact 8-bit lm_head rescore of the 2,048 candidates (~15 us) -> 256 Winners.
// Grid: (cand_count / 8, 1, 1), TG: (256, 1, 1) (8 SIMDs, 1 candidate per SIMD).
kernel void m5_q8_rescore_tiles(constant M5Q2Shape &s [[buffer(0)]],
                                device const float *x [[buffer(1)]],
                                device const uchar *w8 [[buffer(2)]],
                                device const ushort *s8 [[buffer(3)]],
                                device const ushort *b8 [[buffer(4)]],
                                device const uint *cand_ids [[buffer(5)]],
                                device uint2 *winners [[buffer(6)]],
                                device const uint *stop [[buffer(7)]],
                                uint group [[threadgroup_position_in_grid]],
                                uint lane [[thread_index_in_simdgroup]],
                                uint sg [[simdgroup_index_in_threadgroup]]) {
    if (*stop) return;
    threadgroup uint tg_key[8], tg_tok[8];
    uint cidx = group * 8u + sg;
    uint key = 0u;
    uint tok = s.rows;
    if (cidx < s.cand_count) {
        tok = cand_ids[cidx];
        uint lg = lane >> 2;
        ulong p_stride = s.cols >> 6;
        auto w16 = reinterpret_cast<device const uint4 *>(w8 + ulong(tok) * s.cols);
        auto sr = s8 + ulong(tok) * p_stride;
        auto br = b8 + ulong(tok) * p_stride;
        auto x4 = reinterpret_cast<device const float4 *>(x);
        float acc = 0.0f;
        for (uint col = 0u; col < s.cols; col += 512u) {
            uint4 p = w16[(col >> 4) + lane];
            uint gi = (col >> 6) + lg;
            float sc = unpack_bf16_1(sr[gi]);
            float bi = unpack_bf16_1(br[gi]);
            uint xoff4 = (col >> 2) + lane * 4u;
            float4 xa = x4[xoff4 + 0u], xb = x4[xoff4 + 1u], xc = x4[xoff4 + 2u], xd = x4[xoff4 + 3u];
            float sx = ((xa.x + xa.y) + (xa.z + xa.w)) + ((xb.x + xb.y) + (xb.z + xb.w))
                     + ((xc.x + xc.y) + (xc.z + xc.w)) + ((xd.x + xd.y) + (xd.z + xd.w));
            float d = dot(float4(as_type<uchar4>(p.x)), xa) + dot(float4(as_type<uchar4>(p.y)), xb)
                    + dot(float4(as_type<uchar4>(p.z)), xc) + dot(float4(as_type<uchar4>(p.w)), xd);
            acc = fma(d, sc, fma(sx, bi, acc));
        }
        float val = simd_sum(acc);
        uint bits = as_type<uint>(val);
        uint absbits = bits & 0x7fffffffu;
        key = absbits >= 0x7f800000u ? 0xffffffffu :
              (bits > 0x80000000u ? ~bits : (absbits | 0x80000000u));
    }
    if (lane == 0u) {
        tg_key[sg] = key;
        tg_tok[sg] = tok;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane == 0u) {
        uint bk = 0u, bt = s.rows;
        for (uint k = 0u; k < 8u; ++k) {
            if (tg_key[k] > bk || (tg_key[k] == bk && tg_tok[k] < bt)) {
                bk = tg_key[k];
                bt = tg_tok[k];
            }
        }
        winners[group] = uint2(bk, bt);
    }
}

struct M5Q2QuantShape {
    uint rows, cols, cand_count, fmt;
    float tensor_scale;
    uint pad0, pad1, pad2;
};

inline float m5_quant_decode_elem(device const uchar *w, device const uchar *s,
                                  device const uchar *b, uint row, uint col,
                                  uint cols, uint fmt, float tensor_scale) {
    if (fmt == 0u) {
        return float(reinterpret_cast<device const half *>(w)[ulong(row) * cols + col]);
    } else if (fmt == 1u) {
        return float(reinterpret_cast<device const bfloat *>(w)[ulong(row) * cols + col]);
    } else if (fmt == 2u) {
        ulong g = ulong(row) * (cols >> 6) + (col >> 6);
        float sc = float(reinterpret_cast<device const bfloat *>(s)[g]);
        float bi = float(reinterpret_cast<device const bfloat *>(b)[g]);
        return fma(float(w[ulong(row) * cols + col]), sc, bi);
    } else if (fmt == 3u) {
        float sc = reinterpret_cast<device const float *>(s)[row];
        return float(reinterpret_cast<device const char *>(w)[ulong(row) * cols + col]) * sc;
    } else if (fmt == 4u) {
        float sc = quant_ue8m0_to_float(s[ulong(row) * (cols >> 5) + (col >> 5)]);
        return float(reinterpret_cast<device const char *>(w)[ulong(row) * cols + col]) * sc;
    } else if (fmt == 5u) {
        uchar byte = w[ulong(row) * (cols >> 1) + (col >> 1)];
        uint nib = (col & 1u) ? (byte >> 4) : (byte & 15u);
        ulong g = ulong(row) * (cols >> 6) + (col >> 6);
        float sc = float(reinterpret_cast<device const bfloat *>(s)[g]);
        float bi = float(reinterpret_cast<device const bfloat *>(b)[g]);
        return fma(float(nib), sc, bi);
    } else if (fmt == 6u) {
        uchar byte = w[ulong(row) * (cols >> 1) + (col >> 1)];
        uint nib = (col & 1u) ? (byte >> 4) : (byte & 15u);
        float sc = quant_ue8m0_to_float(s[ulong(row) * (cols >> 5) + (col >> 5)]);
        return float(kQuantI4[nib]) * sc;
    } else if (fmt == 7u) {
        float sc = quant_ue8m0_to_float(s[ulong(row) * (cols >> 5) + (col >> 5)]);
        return float(kQuantFp8E4M3[w[ulong(row) * cols + col]]) * sc;
    } else if (fmt == 8u) {
        uchar byte = w[ulong(row) * (cols >> 1) + (col >> 1)];
        uint nib = (col & 1u) ? (byte >> 4) : (byte & 15u);
        float sc = quant_ue8m0_to_float(s[ulong(row) * (cols >> 5) + (col >> 5)]);
        return float(kQuantFp4E2M1[nib]) * sc;
    } else if (fmt == 9u) {
        float sc = reinterpret_cast<device const float *>(s)[row];
        return float(kQuantFp8E4M3[w[ulong(row) * cols + col]]) * sc;
    } else if (fmt == 10u) {
        uchar byte = w[ulong(row) * (cols >> 1) + (col >> 1)];
        uint nib = (col & 1u) ? (byte >> 4) : (byte & 15u);
        float sc = float(kQuantFp8E4M3[s[ulong(row) * (cols >> 4) + (col >> 4)]]) * tensor_scale;
        return float(kQuantFp4E2M1[nib]) * sc;
    } else {
        uchar byte = w[ulong(row) * (cols >> 1) + (col >> 1)];
        uint nib = (col & 1u) ? (byte >> 4) : (byte & 15u);
        float sc = reinterpret_cast<device const float *>(s)[row];
        return float(kQuantI4[nib]) * sc;
    }
}

// One-time GPU quantization of ANY QuantFormat lm_head -> 2-bit affine g64 (~3 ms once).
kernel void m5_quantize_quant_to_q2(constant M5Q2QuantShape &s [[buffer(0)]],
                                    device const uchar *wq [[buffer(1)]],
                                    device const uchar *sq [[buffer(2)]],
                                    device const uchar *bq [[buffer(3)]],
                                    device uint *w2 [[buffer(4)]],
                                    device ushort *s2 [[buffer(5)]],
                                    device ushort *b2 [[buffer(6)]],
                                    uint row [[threadgroup_position_in_grid]],
                                    uint lane [[thread_index_in_simdgroup]]) {
    if (row >= s.rows) return;
    uint groups = s.cols >> 6;
    device uint *wr2 = w2 + ulong(row) * (s.cols >> 4);
    device ushort *sr2 = s2 + ulong(row) * groups;
    device ushort *br2 = b2 + ulong(row) * groups;
    uint sub = lane & 7u;
    uint word_in_grp = lane >> 3;

    for (uint g = 0u; g < groups; ++g) {
        uint base = g * 64u + lane * 2u;
        float v0 = m5_quant_decode_elem(wq, sq, bq, row, base,      s.cols, s.fmt, s.tensor_scale);
        float v1 = m5_quant_decode_elem(wq, sq, bq, row, base + 1u, s.cols, s.fmt, s.tensor_scale);
        float lo = simd_min(min(v0, v1));
        float hi = simd_max(max(v0, v1));
        float span = hi - lo;
        ushort bi2_u = m5_pack_bf16(lo);
        ushort sc2_u = m5_pack_bf16(span * (1.0f / 3.0f));
        float bi2 = unpack_bf16_1(bi2_u);
        float sc2 = unpack_bf16_1(sc2_u);
        float inv = (sc2 > 1e-12f) ? (1.0f / sc2) : 0.0f;
        uint q0 = (sc2 > 1e-12f) ? uint(clamp(rint((v0 - bi2) * inv), 0.0f, 3.0f)) : 0u;
        uint q1 = (sc2 > 1e-12f) ? uint(clamp(rint((v1 - bi2) * inv), 0.0f, 3.0f)) : 0u;
        uint w = (q0 | (q1 << 2u)) << (sub * 4u);
        w |= simd_shuffle_xor(w, 1);
        w |= simd_shuffle_xor(w, 2);
        w |= simd_shuffle_xor(w, 4);
        if (sub == 0u) wr2[g * 4u + word_in_grp] = w;
        if (lane == 0u) {
            sr2[g] = sc2_u;
            br2[g] = bi2_u;
        }
    }
}

// Stage 2 (QuantFormat): Exact rescore of the 2,048 candidates (~20 us) -> 256 Winners.
kernel void m5_quant_rescore_tiles(constant M5Q2QuantShape &s [[buffer(0)]],
                                   device const float *x [[buffer(1)]],
                                   device const uchar *wq [[buffer(2)]],
                                   device const uchar *sq [[buffer(3)]],
                                   device const uchar *bq [[buffer(4)]],
                                   device const uint *cand_ids [[buffer(5)]],
                                   device uint2 *winners [[buffer(6)]],
                                   device const uint *stop [[buffer(7)]],
                                   uint group [[threadgroup_position_in_grid]],
                                   uint lane [[thread_index_in_simdgroup]],
                                   uint sg [[simdgroup_index_in_threadgroup]]) {
    if (*stop) return;
    threadgroup uint tg_key[8], tg_tok[8];
    uint cidx = group * 8u + sg;
    uint key = 0u;
    uint tok = s.rows;
    if (cidx < s.cand_count) {
        tok = cand_ids[cidx];
        float acc = 0.0f;
        for (uint col = lane * 4u; col < s.cols; col += 128u) {
            float4 xv = *reinterpret_cast<device const float4 *>(x + col);
            float4 wv = float4(
                m5_quant_decode_elem(wq, sq, bq, tok, col + 0u, s.cols, s.fmt, s.tensor_scale),
                m5_quant_decode_elem(wq, sq, bq, tok, col + 1u, s.cols, s.fmt, s.tensor_scale),
                m5_quant_decode_elem(wq, sq, bq, tok, col + 2u, s.cols, s.fmt, s.tensor_scale),
                m5_quant_decode_elem(wq, sq, bq, tok, col + 3u, s.cols, s.fmt, s.tensor_scale));
            acc += dot(wv, xv);
        }
        float val = simd_sum(acc);
        uint bits = as_type<uint>(val);
        uint absbits = bits & 0x7fffffffu;
        key = absbits >= 0x7f800000u ? 0xffffffffu :
              (bits > 0x80000000u ? ~bits : (absbits | 0x80000000u));
    }
    if (lane == 0u) {
        tg_key[sg] = key;
        tg_tok[sg] = tok;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane == 0u) {
        uint bk = 0u, bt = s.rows;
        for (uint k = 0u; k < 8u; ++k) {
            if (tg_key[k] > bk || (tg_key[k] == bk && tg_tok[k] < bt)) {
                bk = tg_key[k];
                bt = tg_tok[k];
            }
        }
        winners[group] = uint2(bk, bt);
    }
}

// ---------------------------------------------------------------------------
// Layer-Major Metal 4.1 NAX Batched Prefill Primitives for Mistral Large 5
// (BF16 NAX, 8-bit g64 NAX + fused clamped squared ReLU, and 3-bit g64 NAX
//  grouped MoE w1/w2 — cuts 2K+ TTFT 6-10x while preserving bounded residency)
// ---------------------------------------------------------------------------

struct M5PrefillActParams {
    uint m, rows, cols, pad;
    float clamp_scale;
};

struct M5PrefillMoeParams {
    uint latent, inter, num_tiles, k;
    float clamp_scale;
    uint pad[3];
};

struct M5PrefillWaveAddParams {
    uint P, width, k, slot_base, slot_end, init_zero;
};

// Gather latent FP16 rows into contiguous wave-slot order for hardware NAX DMA.
kernel void m5_prefill_gather_x(device const half4 *x_h [[buffer(0)]],
                                device const uint *sorted_tok [[buffer(1)]],
                                device half4 *out_h [[buffer(2)]],
                                constant uint2 &dims [[buffer(3)]], // (total_slots, latent)
                                uint slot [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]]) {
    if (slot >= dims.x) return;
    uint tok = sorted_tok[slot];
    uint w4 = dims.y >> 2;
    device const half4 *src = x_h + ulong(tok) * w4;
    device half4 *dst = out_h + ulong(slot) * w4;
    for (uint i = tid; i < w4; i += 256u) dst[i] = src[i];
}

// Deterministic lock-free wave accumulation into moe_mix[0..P, latent] for top_k <= 16.
kernel void m5_prefill_moe_wave_add(device float4 *accum4 [[buffer(0)]],
                                    device const float4 *moe_out4 [[buffer(1)]],
                                    device const uint *tok_slots [[buffer(2)]],
                                    device const float *sorted_wt [[buffer(3)]],
                                    constant M5PrefillWaveAddParams &params [[buffer(4)]],
                                    uint token [[threadgroup_position_in_grid]],
                                    uint tid [[thread_index_in_threadgroup]]) {
    uint P = params.P, w4 = params.width >> 2, k = params.k;
    uint sb = params.slot_base, se = params.slot_end;
    if (token >= P) return;
    device const uint *slots = tok_slots + ulong(token) * k;
    uint act_sl[16];
    float act_wt[16];
    uint n_act = 0u;
    for (uint j = 0; j < k; ++j) {
        uint sl = slots[j];
        if (sl >= sb && sl < se) {
            act_sl[n_act] = sl - sb;
            act_wt[n_act] = sorted_wt[sl];
            ++n_act;
        }
    }
    if (n_act == 0u && params.init_zero == 0u) return;
    device float4 *dst = accum4 + ulong(token) * w4;
    for (uint col = tid; col < w4; col += 256u) {
        float4 sum = params.init_zero ? float4(0.0f) : dst[col];
        for (uint j = 0; j < n_act; ++j) {
            sum = fma(moe_out4[ulong(act_sl[j]) * w4 + col], act_wt[j], sum);
        }
        dst[col] = sum;
    }
}

// Batched top-k sigmoid+bias router selection for prefill (arbitrary M, no table lookup).
kernel void m5_prefill_moe_select(constant M5MoeShape &s [[buffer(0)]],
                                  device const float *logits [[buffer(1)]],
                                  device const float *aux [[buffer(2)]],
                                  device uint *ids [[buffer(3)]],
                                  device float *weights [[buffer(4)]],
                                  device atomic_uint *invalid [[buffer(5)]],
                                  uint token [[threadgroup_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]],
                                  uint sg [[simdgroup_index_in_threadgroup]]) {
    if (token >= s.count) return;
    threadgroup float cand_sel[128];
    threadgroup float cand_prob[128];
    threadgroup uint cand_id[128];
    threadgroup uint sg_bad[8];
    threadgroup uint chosen_id[16];
    threadgroup float chosen_prob[16];

    uint id0 = tid;
    uint id1 = tid + 256u;
    device const float *row_logits = logits + ulong(token) * s.experts;
    device const float *bias = aux + s.bias_off;

    float p0 = (id0 < s.experts) ? m5_sigmoid(row_logits[id0]) : 0.0f;
    float p1 = (id1 < s.experts) ? m5_sigmoid(row_logits[id1]) : 0.0f;
    float s0 = (id0 < s.experts) ? (((s.pad != 0u) ? row_logits[id0] : p0) + bias[id0]) : -INFINITY;
    float s1 = (id1 < s.experts) ? (((s.pad != 0u) ? row_logits[id1] : p1) + bias[id1]) : -INFINITY;
    bool bad = (id0 < s.experts && (!isfinite(row_logits[id0]) || !isfinite(s0))) ||
               (id1 < s.experts && (!isfinite(row_logits[id1]) || !isfinite(s1)));
    if (lane == 0) sg_bad[sg] = simd_any(bad) ? 1u : 0u;

    float cur0 = s0, cur1 = s1;
    for (uint r = 0; r < s.top_k; ++r) {
        bool pick0 = (cur0 >= cur1);
        float best = pick0 ? cur0 : cur1;
        uint bid = pick0 ? id0 : id1;
        float gm = simd_max(best);
        uint winner = simd_min(best == gm ? bid : s.experts);
        float wp = (winner == id0) ? p0 : (winner == id1) ? p1 : 0.0f;
        float win_prob = simd_sum(wp);
        if (winner == id0) cur0 = -INFINITY;
        if (winner == id1) cur1 = -INFINITY;
        if (lane == 0) {
            cand_sel[sg * 16u + r] = gm;
            cand_prob[sg * 16u + r] = win_prob;
            cand_id[sg * 16u + r] = winner;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint any_bad = (sg_bad[0] | sg_bad[1] | sg_bad[2] | sg_bad[3] |
                    sg_bad[4] | sg_bad[5] | sg_bad[6] | sg_bad[7]);
    if (any_bad) {
        if (tid == 0) atomic_fetch_or_explicit(invalid, 1u, memory_order_relaxed);
        return;
    }

    if (sg == 0) {
        uint total_c = 8u * 16u;
        float vs[4], vp[4];
        uint vi[4];
        #pragma clang loop unroll(full)
        for (uint c = 0; c < 4u; ++c) {
            uint idx = c * 32u + lane;
            uint r_in_sg = idx & 15u;
            if (idx < total_c && r_in_sg < s.top_k) {
                vs[c] = cand_sel[idx];
                vp[c] = cand_prob[idx];
                vi[c] = cand_id[idx];
            } else {
                vs[c] = -INFINITY;
                vp[c] = 0.0f;
                vi[c] = s.experts;
            }
        }
        for (uint r = 0; r < s.top_k; ++r) {
            float best = vs[0];
            uint bid = vi[0];
            float bp = vp[0];
            #pragma clang loop unroll(full)
            for (uint c = 1; c < 4u; ++c) {
                if (vs[c] > best || (vs[c] == best && vi[c] < bid)) {
                    best = vs[c];
                    bid = vi[c];
                    bp = vp[c];
                }
            }
            float gm = simd_max(best);
            uint winner = simd_min(best == gm ? bid : s.experts);
            float win_prob = simd_sum(bid == winner ? bp : 0.0f);
            #pragma clang loop unroll(full)
            for (uint c = 0; c < 4u; ++c) {
                if (vi[c] == winner) vs[c] = -INFINITY;
            }
            if (lane == 0) {
                chosen_id[r] = winner;
                chosen_prob[r] = win_prob;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0) {
        float p = (lane < s.top_k) ? chosen_prob[lane] : 0.0f;
        float mass = max(simd_sum(p), 1e-20f);
        if (lane < s.top_k) {
            ulong base = ulong(token) * s.top_k;
            ids[base + lane] = chosen_id[lane];
            weights[base + lane] = p / mass * s.scale;
        }
    }
}

#if __METAL_VERSION__ >= 310
inline void prefill_load_bf16_tile(device const ushort *w_bf16,
                                   threadgroup half *W_tg,
                                   int n0, int k, uint N, uint K, uint tid) {
    uint r_base = tid >> 2;  // 0..31
    uint chunk  = tid & 3u;  // 0..3 (16 elems each)
    #pragma clang loop unroll(full)
    for (uint pass = 0; pass < 2u; ++pass) {
        uint r_local = r_base + pass * 32u;
        uint row_g = min(uint(n0) + r_local, N - 1u);
        device const ushort4 *src4 = reinterpret_cast<device const ushort4 *>(
            w_bf16 + ulong(row_g) * K + uint(k) + chunk * 16u);
        threadgroup half4 *dst4 = reinterpret_cast<threadgroup half4 *>(W_tg + r_local * 64u + chunk * 16u);
        dst4[0] = half4(as_type<bfloat4>(src4[0]));
        dst4[1] = half4(as_type<bfloat4>(src4[1]));
        dst4[2] = half4(as_type<bfloat4>(src4[2]));
        dst4[3] = half4(as_type<bfloat4>(src4[3]));
    }
}

inline half4 prefill_decode_u3_4(uint bits) {
    return half4(half(bits & 7u), half((bits >> 3) & 7u),
                 half((bits >> 6) & 7u), half((bits >> 9) & 7u));
}

// Zero-loop 64x64 3-bit g64 affine tile loader into threadgroup half[64*64] (8 KB).
// 128 threads: each thread owns 1 row x 32 elements (3 uint32 words = 96 bits) inside 1 group-64!
inline void prefill_load_u3_tile(device const uint *w_u3,
                                 device const ushort *scales,
                                 device const ushort *biases,
                                 threadgroup half *W_tg,
                                 int n0, int k, uint N, uint K, uint tid) {
    uint G = K >> 6;
    uint g = uint(k) >> 6;
    uint r_local = tid >> 1;  // 0..63
    uint half_g  = tid & 1u;  // 0 (cols 0..31) or 1 (cols 32..63)
    uint row_g = min(uint(n0) + r_local, N - 1u);
    ulong w_off = ulong(row_g) * ((K >> 5) * 3u) + ulong(uint(k) >> 5) * 3u + half_g * 3u;
    uint w0 = w_u3[w_off + 0u];
    uint w1 = w_u3[w_off + 1u];
    uint w2 = w_u3[w_off + 2u];
    ulong sb_idx = ulong(row_g) * G + g;
    half sc = half(as_type<bfloat>(scales[sb_idx]));
    half bi = half(as_type<bfloat>(biases[sb_idx]));
    uint u0 = w0;
    uint u1 = (w0 >> 24) | (w1 << 8);
    uint u2 = (w1 >> 16) | (w2 << 16);
    uint u3 = (w2 >> 8);
    threadgroup half4 *dst4 = reinterpret_cast<threadgroup half4 *>(W_tg + r_local * 64u + half_g * 32u);
    dst4[0] = prefill_decode_u3_4(u0)       * sc + bi;
    dst4[1] = prefill_decode_u3_4(u0 >> 12) * sc + bi;
    dst4[2] = prefill_decode_u3_4(u1)       * sc + bi;
    dst4[3] = prefill_decode_u3_4(u1 >> 12) * sc + bi;
    dst4[4] = prefill_decode_u3_4(u2)       * sc + bi;
    dst4[5] = prefill_decode_u3_4(u2 >> 12) * sc + bi;
    dst4[6] = prefill_decode_u3_4(u3)       * sc + bi;
    dst4[7] = prefill_decode_u3_4(u3 >> 12) * sc + bi;
}

inline half4 prefill_decode_u2_4(uint bits) {
    return half4(half(bits & 3u), half((bits >> 2) & 3u),
                 half((bits >> 4) & 3u), half((bits >> 6) & 3u));
}

// Zero-loop 64x64 2-bit g64 affine tile loader into threadgroup half[64*64] (8 KB).
// 128 threads: each thread owns 1 row x 32 elements (2 uint32 words = 64 bits) inside 1 group-64.
inline void prefill_load_u2_tile(device const uint *w_u2,
                                 device const ushort *scales,
                                 device const ushort *biases,
                                 threadgroup half *W_tg,
                                 int n0, int k, uint N, uint K, uint tid) {
    uint G = K >> 6;
    uint g = uint(k) >> 6;
    uint r_local = tid >> 1;  // 0..63
    uint half_g  = tid & 1u;  // 0 (cols 0..31) or 1 (cols 32..63)
    uint row_g = min(uint(n0) + r_local, N - 1u);
    ulong w_off = ulong(row_g) * (K >> 4) + ulong(uint(k) >> 4) + ulong(half_g) * 2u;
    uint w0 = w_u2[w_off + 0u];
    uint w1 = w_u2[w_off + 1u];
    ulong sb_idx = ulong(row_g) * G + g;
    half sc = half(as_type<bfloat>(scales[sb_idx]));
    half bi = half(as_type<bfloat>(biases[sb_idx]));
    threadgroup half4 *dst4 = reinterpret_cast<threadgroup half4 *>(W_tg + r_local * 64u + half_g * 32u);
    dst4[0] = prefill_decode_u2_4(w0)       * sc + bi;
    dst4[1] = prefill_decode_u2_4(w0 >> 8)  * sc + bi;
    dst4[2] = prefill_decode_u2_4(w0 >> 16) * sc + bi;
    dst4[3] = prefill_decode_u2_4(w0 >> 24) * sc + bi;
    dst4[4] = prefill_decode_u2_4(w1)       * sc + bi;
    dst4[5] = prefill_decode_u2_4(w1 >> 8)  * sc + bi;
    dst4[6] = prefill_decode_u2_4(w1 >> 16) * sc + bi;
    dst4[7] = prefill_decode_u2_4(w1 >> 24) * sc + bi;
}

// Zero-loop 64x64 MXFP4 (4-bit E2M1, UE8M0 group-32) tile loader into threadgroup half[64*64].
// 128 threads: each thread owns 1 row x 32 elements (4 uint32 words = 1 MXFP4 group-32).
inline void prefill_load_mxfp4_tile(device const uint *w_base,
                                    threadgroup half *W_tg,
                                    int n0, int k, uint N, uint K, uint tid) {
    uint r_local = tid >> 1;  // 0..63
    uint half_g  = tid & 1u;  // 0 (cols 0..31) or 1 (cols 32..63)
    uint row_g = min(uint(n0) + r_local, N - 1u);
    uint w_stride = K >> 3;
    uint s_stride = K >> 5;
    device const uint *w_ptr = w_base + ulong(row_g) * w_stride + (uint(k) >> 3) + half_g * 4u;
    device const uchar *sc_base = reinterpret_cast<device const uchar *>(w_base + ulong(N) * w_stride);
    float sc = quant_ue8m0_to_float(sc_base[ulong(row_g) * s_stride + (uint(k) >> 5) + half_g]);
    uint w0 = w_ptr[0];
    uint w1 = w_ptr[1];
    uint w2 = w_ptr[2];
    uint w3 = w_ptr[3];
    threadgroup half4 *dst4 = reinterpret_cast<threadgroup half4 *>(W_tg + r_local * 64u + half_g * 32u);
    dst4[0] = half4(float4(quant_decode_fp4_u16(ushort(w0)))       * sc);
    dst4[1] = half4(float4(quant_decode_fp4_u16(ushort(w0 >> 16))) * sc);
    dst4[2] = half4(float4(quant_decode_fp4_u16(ushort(w1)))       * sc);
    dst4[3] = half4(float4(quant_decode_fp4_u16(ushort(w1 >> 16))) * sc);
    dst4[4] = half4(float4(quant_decode_fp4_u16(ushort(w2)))       * sc);
    dst4[5] = half4(float4(quant_decode_fp4_u16(ushort(w2 >> 16))) * sc);
    dst4[6] = half4(float4(quant_decode_fp4_u16(ushort(w3)))       * sc);
    dst4[7] = half4(float4(quant_decode_fp4_u16(ushort(w3 >> 16))) * sc);
}

#if __METAL_VERSION__ >= 400 && defined(__HAVE_TENSOR__)
// Double-buffered Metal 4.1 NAX BF16 GEMM (BM=64, BN=64, BK=64, NSG=4).
kernel void m5_prefill_bf16_nax(device half *x_h [[buffer(0)]],
                                device const ushort *w_bf16 [[buffer(1)]],
                                device float *y [[buffer(2)]],
                                constant PrefillGemmParams &p [[buffer(3)]],
                                uint2 tgid [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]]) {
    constexpr int BM = 64, BN = 64, BK = 64, NSG = 4;
    threadgroup half W_tg[2][BN * BK];

    int n0 = int(tgid.x) * BN;
    int n_rem = min(BN, int(p.rows) - n0);
    int m0 = int(tgid.y) * BM;
    int m_len = min(BM, int(p.m) - m0);
    if (n_rem <= 0 || m_len <= 0) return;

    int K = int(p.cols);
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        BM, BN, BK, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<NSG>> op;

    auto tA0 = tensor<device half, dextents<int, 2>, tensor_inline>(
        x_h + ulong(m0) * K, dextents<int, 2>(BK, m_len), array<int, 2>{1, K});
    auto tW0 = tensor<threadgroup half, extents<int, BK, BN>, tensor_inline>(W_tg[0], extents<int, BK, BN>());
    auto tW1 = tensor<threadgroup half, extents<int, BK, BN>, tensor_inline>(W_tg[1], extents<int, BK, BN>());
    auto acc = op.template get_destination_cooperative_tensor<decltype(tA0), decltype(tW0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) acc[i] = 0.0f;

    prefill_load_bf16_tile(w_bf16, W_tg[0], n0, 0, p.rows, p.cols, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int buf = 0;
    for (int k = 0; k < K; k += BK) {
        auto tA = tensor<device half, dextents<int, 2>, tensor_inline>(
            x_h + ulong(m0) * K + k, dextents<int, 2>(BK, m_len), array<int, 2>{1, K});
        if (buf == 0) op.run(tA, tW0, acc);
        else          op.run(tA, tW1, acc);
        int next_k = k + BK;
        if (next_k < K) {
            prefill_load_bf16_tile(w_bf16, W_tg[buf ^ 1], n0, next_k, p.rows, p.cols, tid);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            buf ^= 1;
        }
    }

    auto tY = tensor<device float, dextents<int, 2>, tensor_inline>(
        y + ulong(m0) * p.rows + n0, dextents<int, 2>(n_rem, m_len), array<int, 2>{1, int(p.rows)});
    acc.store(tY);
}

// Double-buffered Metal 4.1 NAX 8-bit g64 GEMM + fused clamped squared ReLU -> half!
kernel void m5_prefill_q8_nax_act(device half *x_h [[buffer(0)]],
                                  device const uchar *w_u8 [[buffer(1)]],
                                  device const ushort *scales [[buffer(2)]],
                                  device const ushort *biases [[buffer(3)]],
                                  device half *y_h [[buffer(4)]],
                                  constant M5PrefillActParams &p [[buffer(5)]],
                                  uint2 tgid [[threadgroup_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]]) {
    constexpr int BM = 64, BN = 64, BK = 64, NSG = 4;
    threadgroup uint smem[4096]; // 16 KB: W_tg[2][64*64] half aliased with tg_c[64*64] float
    threadgroup half *W0 = reinterpret_cast<threadgroup half *>(smem);
    threadgroup half *W1 = reinterpret_cast<threadgroup half *>(smem + 2048);
    threadgroup float *tg_c = reinterpret_cast<threadgroup float *>(smem);

    int n0 = int(tgid.x) * BN;
    int n_rem = min(BN, int(p.rows) - n0);
    int m0 = int(tgid.y) * BM;
    int m_len = min(BM, int(p.m) - m0);
    if (n_rem <= 0 || m_len <= 0) return;

    int K = int(p.cols);
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        BM, BN, BK, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<NSG>> op;

    auto tA0 = tensor<device half, dextents<int, 2>, tensor_inline>(
        x_h + ulong(m0) * K, dextents<int, 2>(BK, m_len), array<int, 2>{1, K});
    auto tW0 = tensor<threadgroup half, extents<int, BK, BN>, tensor_inline>(W0, extents<int, BK, BN>());
    auto tW1 = tensor<threadgroup half, extents<int, BK, BN>, tensor_inline>(W1, extents<int, BK, BN>());
    auto acc = op.template get_destination_cooperative_tensor<decltype(tA0), decltype(tW0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) acc[i] = 0.0f;

    prefill_load_q8_tile(w_u8, scales, biases, W0, n0, 0, p.rows, p.cols, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int buf = 0;
    for (int k = 0; k < K; k += BK) {
        auto tA = tensor<device half, dextents<int, 2>, tensor_inline>(
            x_h + ulong(m0) * K + k, dextents<int, 2>(BK, m_len), array<int, 2>{1, K});
        if (buf == 0) op.run(tA, tW0, acc);
        else          op.run(tA, tW1, acc);
        int next_k = k + BK;
        if (next_k < K) {
            prefill_load_q8_tile(w_u8, scales, biases, buf == 0 ? W1 : W0, n0, next_k, p.rows, p.cols, tid);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            buf ^= 1;
        }
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = m5_clamp_sq_relu(acc[i], p.clamp_scale);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto tC = tensor<threadgroup float, extents<int, BN, BM>, tensor_inline>(tg_c, extents<int, BN, BM>());
    acc.store(tC);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device half4 *y_h4 = reinterpret_cast<device half4 *>(y_h);
    uint r4 = p.rows >> 2;
    uint n0_4 = uint(n0) >> 2;
    uint n_rem4 = uint(n_rem) >> 2;
    for (uint idx = tid; idx < uint(m_len) * 16u; idx += 128u) {
        uint r = idx >> 4;
        uint c4 = idx & 15u;
        if (c4 < n_rem4) {
            float4 v = reinterpret_cast<threadgroup const float4 *>(tg_c)[r * 16u + c4];
            y_h4[ulong(m0 + int(r)) * r4 + n0_4 + c4] = half4(v);
        }
    }
}

// Double-buffered Metal 4.1 NAX 2/3-bit g64 Grouped MoE w1 + clamped squared ReLU -> half!
// Templated on BM (16 / 32 / 64) and Bits (2 / 3).
template <int BM, int Bits>
inline void m5_prefill_moe_w1_nax_impl(device half *x_h,
                                       device const M5ExpertPlane *table,
                                       device const PrefillMoeTile *tiles,
                                       device half *h_out,
                                       constant M5PrefillMoeParams &p,
                                       threadgroup uint *smem,
                                       uint2 tgid,
                                       uint tid) {
    constexpr int BN = 64, BK = 64, NSG = 4;
    threadgroup half *W0 = reinterpret_cast<threadgroup half *>(smem);
    threadgroup half *W1 = reinterpret_cast<threadgroup half *>(smem + 2048);
    threadgroup float *tg_c = reinterpret_cast<threadgroup float *>(smem);

    if (tgid.y >= p.num_tiles) return;
    PrefillMoeTile tile = tiles[tgid.y];
    int n0 = int(tgid.x) * BN;
    int n_rem = min(BN, int(p.inter) - n0);
    int m0 = int(tile.slot_start);
    int m_len = int(tile.len);
    if (n_rem <= 0 || m_len <= 0) return;

    device const uint *w1 = table[tile.expert_id].w1;
    ulong w_words = ulong(p.inter) * ((p.latent >> 5) * uint(Bits));
    ulong p_count = ulong(p.inter) * (p.latent >> 6);
    device const ushort *sc = reinterpret_cast<device const ushort *>(w1 + w_words);
    device const ushort *bi = sc + p_count;

    int K = int(p.latent);
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        BM, BN, BK, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<NSG>> op;

    auto tA0 = tensor<device half, dextents<int, 2>, tensor_inline>(
        x_h + ulong(m0) * K, dextents<int, 2>(BK, m_len), array<int, 2>{1, K});
    auto tW0 = tensor<threadgroup half, extents<int, BK, BN>, tensor_inline>(W0, extents<int, BK, BN>());
    auto tW1 = tensor<threadgroup half, extents<int, BK, BN>, tensor_inline>(W1, extents<int, BK, BN>());
    auto acc = op.template get_destination_cooperative_tensor<decltype(tA0), decltype(tW0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) acc[i] = 0.0f;

    if constexpr (Bits == 2) prefill_load_u2_tile(w1, sc, bi, W0, n0, 0, p.inter, p.latent, tid);
    else if (p.pad[0] != 0u) prefill_load_mxfp4_tile(w1, W0, n0, 0, p.inter, p.latent, tid);
    else                     prefill_load_u3_tile(w1, sc, bi, W0, n0, 0, p.inter, p.latent, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int buf = 0;
    for (int k = 0; k < K; k += BK) {
        auto tA = tensor<device half, dextents<int, 2>, tensor_inline>(
            x_h + ulong(m0) * K + k, dextents<int, 2>(BK, m_len), array<int, 2>{1, K});
        if (buf == 0) op.run(tA, tW0, acc);
        else          op.run(tA, tW1, acc);
        int next_k = k + BK;
        if (next_k < K) {
            threadgroup half *Wdst = (buf == 0) ? W1 : W0;
            if constexpr (Bits == 2) prefill_load_u2_tile(w1, sc, bi, Wdst, n0, next_k, p.inter, p.latent, tid);
            else if (p.pad[0] != 0u) prefill_load_mxfp4_tile(w1, Wdst, n0, next_k, p.inter, p.latent, tid);
            else                     prefill_load_u3_tile(w1, sc, bi, Wdst, n0, next_k, p.inter, p.latent, tid);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            buf ^= 1;
        }
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = m5_clamp_sq_relu(acc[i], p.clamp_scale);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto tC = tensor<threadgroup float, extents<int, BN, BM>, tensor_inline>(tg_c, extents<int, BN, BM>());
    acc.store(tC);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device half4 *h_out4 = reinterpret_cast<device half4 *>(h_out);
    uint h4 = p.inter >> 2;
    uint n0_4 = uint(n0) >> 2;
    uint n_rem4 = uint(n_rem) >> 2;
    for (uint idx = tid; idx < uint(m_len) * 16u; idx += 128u) {
        uint r = idx >> 4;
        uint c4 = idx & 15u;
        if (c4 < n_rem4) {
            float4 v = reinterpret_cast<threadgroup const float4 *>(tg_c)[r * 16u + c4];
            h_out4[ulong(m0 + int(r)) * h4 + n0_4 + c4] = half4(v);
        }
    }
}

kernel void m5_prefill_moe_w1_nax_m16(device half *x_h [[buffer(0)]],
                                      device const M5ExpertPlane *table [[buffer(1)]],
                                      device const PrefillMoeTile *tiles [[buffer(2)]],
                                      device half *h_out [[buffer(3)]],
                                      constant M5PrefillMoeParams &p [[buffer(4)]],
                                      uint2 tgid [[threadgroup_position_in_grid]],
                                      uint tid [[thread_index_in_threadgroup]]) {
    threadgroup uint smem[4096];
    m5_prefill_moe_w1_nax_impl<16, 3>(x_h, table, tiles, h_out, p, smem, tgid, tid);
}

kernel void m5_prefill_moe_w1_nax_m32(device half *x_h [[buffer(0)]],
                                      device const M5ExpertPlane *table [[buffer(1)]],
                                      device const PrefillMoeTile *tiles [[buffer(2)]],
                                      device half *h_out [[buffer(3)]],
                                      constant M5PrefillMoeParams &p [[buffer(4)]],
                                      uint2 tgid [[threadgroup_position_in_grid]],
                                      uint tid [[thread_index_in_threadgroup]]) {
    threadgroup uint smem[4096];
    m5_prefill_moe_w1_nax_impl<32, 3>(x_h, table, tiles, h_out, p, smem, tgid, tid);
}

kernel void m5_prefill_moe_w1_nax(device half *x_h [[buffer(0)]],
                                  device const M5ExpertPlane *table [[buffer(1)]],
                                  device const PrefillMoeTile *tiles [[buffer(2)]],
                                  device half *h_out [[buffer(3)]],
                                  constant M5PrefillMoeParams &p [[buffer(4)]],
                                  uint2 tgid [[threadgroup_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]]) {
    threadgroup uint smem[4096];
    m5_prefill_moe_w1_nax_impl<64, 3>(x_h, table, tiles, h_out, p, smem, tgid, tid);
}

kernel void m5_prefill_moe_w1_u2_nax_m16(device half *x_h [[buffer(0)]],
                                         device const M5ExpertPlane *table [[buffer(1)]],
                                         device const PrefillMoeTile *tiles [[buffer(2)]],
                                         device half *h_out [[buffer(3)]],
                                         constant M5PrefillMoeParams &p [[buffer(4)]],
                                         uint2 tgid [[threadgroup_position_in_grid]],
                                         uint tid [[thread_index_in_threadgroup]]) {
    threadgroup uint smem[4096];
    m5_prefill_moe_w1_nax_impl<16, 2>(x_h, table, tiles, h_out, p, smem, tgid, tid);
}

kernel void m5_prefill_moe_w1_u2_nax_m32(device half *x_h [[buffer(0)]],
                                         device const M5ExpertPlane *table [[buffer(1)]],
                                         device const PrefillMoeTile *tiles [[buffer(2)]],
                                         device half *h_out [[buffer(3)]],
                                         constant M5PrefillMoeParams &p [[buffer(4)]],
                                         uint2 tgid [[threadgroup_position_in_grid]],
                                         uint tid [[thread_index_in_threadgroup]]) {
    threadgroup uint smem[4096];
    m5_prefill_moe_w1_nax_impl<32, 2>(x_h, table, tiles, h_out, p, smem, tgid, tid);
}

kernel void m5_prefill_moe_w1_u2_nax(device half *x_h [[buffer(0)]],
                                     device const M5ExpertPlane *table [[buffer(1)]],
                                     device const PrefillMoeTile *tiles [[buffer(2)]],
                                     device half *h_out [[buffer(3)]],
                                     constant M5PrefillMoeParams &p [[buffer(4)]],
                                     uint2 tgid [[threadgroup_position_in_grid]],
                                     uint tid [[thread_index_in_threadgroup]]) {
    threadgroup uint smem[4096];
    m5_prefill_moe_w1_nax_impl<64, 2>(x_h, table, tiles, h_out, p, smem, tgid, tid);
}

// Double-buffered Metal 4.1 NAX 2/3-bit g64 Grouped MoE w2 -> float!
template <int BM, int Bits>
inline void m5_prefill_moe_w2_nax_impl(device half *h_in,
                                       device const M5ExpertPlane *table,
                                       device const PrefillMoeTile *tiles,
                                       device float *out,
                                       constant M5PrefillMoeParams &p,
                                       threadgroup half (*W_tg)[64 * 64],
                                       uint2 tgid,
                                       uint tid) {
    constexpr int BN = 64, BK = 64, NSG = 4;

    if (tgid.y >= p.num_tiles) return;
    PrefillMoeTile tile = tiles[tgid.y];
    int n0 = int(tgid.x) * BN;
    int n_rem = min(BN, int(p.latent) - n0);
    int m0 = int(tile.slot_start);
    int m_len = int(tile.len);
    if (n_rem <= 0 || m_len <= 0) return;

    device const uint *w2 = table[tile.expert_id].w2;
    ulong w_words = ulong(p.latent) * ((p.inter >> 5) * uint(Bits));
    ulong p_count = ulong(p.latent) * (p.inter >> 6);
    device const ushort *sc = reinterpret_cast<device const ushort *>(w2 + w_words);
    device const ushort *bi = sc + p_count;

    int K = int(p.inter);
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        BM, BN, BK, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<NSG>> op;

    auto tA0 = tensor<device half, dextents<int, 2>, tensor_inline>(
        h_in + ulong(m0) * K, dextents<int, 2>(BK, m_len), array<int, 2>{1, K});
    auto tW0 = tensor<threadgroup half, extents<int, BK, BN>, tensor_inline>(W_tg[0], extents<int, BK, BN>());
    auto tW1 = tensor<threadgroup half, extents<int, BK, BN>, tensor_inline>(W_tg[1], extents<int, BK, BN>());
    auto acc = op.template get_destination_cooperative_tensor<decltype(tA0), decltype(tW0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) acc[i] = 0.0f;

    if constexpr (Bits == 2) prefill_load_u2_tile(w2, sc, bi, W_tg[0], n0, 0, p.latent, p.inter, tid);
    else if (p.pad[0] != 0u) prefill_load_mxfp4_tile(w2, W_tg[0], n0, 0, p.latent, p.inter, tid);
    else                     prefill_load_u3_tile(w2, sc, bi, W_tg[0], n0, 0, p.latent, p.inter, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int buf = 0;
    for (int k = 0; k < K; k += BK) {
        auto tA = tensor<device half, dextents<int, 2>, tensor_inline>(
            h_in + ulong(m0) * K + k, dextents<int, 2>(BK, m_len), array<int, 2>{1, K});
        if (buf == 0) op.run(tA, tW0, acc);
        else          op.run(tA, tW1, acc);
        int next_k = k + BK;
        if (next_k < K) {
            if constexpr (Bits == 2) prefill_load_u2_tile(w2, sc, bi, W_tg[buf ^ 1], n0, next_k, p.latent, p.inter, tid);
            else if (p.pad[0] != 0u) prefill_load_mxfp4_tile(w2, W_tg[buf ^ 1], n0, next_k, p.latent, p.inter, tid);
            else                     prefill_load_u3_tile(w2, sc, bi, W_tg[buf ^ 1], n0, next_k, p.latent, p.inter, tid);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            buf ^= 1;
        }
    }

    auto tOut = tensor<device float, dextents<int, 2>, tensor_inline>(
        out + ulong(m0) * p.latent + n0, dextents<int, 2>(n_rem, m_len), array<int, 2>{1, int(p.latent)});
    acc.store(tOut);
}

kernel void m5_prefill_moe_w2_nax_m16(device half *h_in [[buffer(0)]],
                                      device const M5ExpertPlane *table [[buffer(1)]],
                                      device const PrefillMoeTile *tiles [[buffer(2)]],
                                      device float *out [[buffer(3)]],
                                      constant M5PrefillMoeParams &p [[buffer(4)]],
                                      uint2 tgid [[threadgroup_position_in_grid]],
                                      uint tid [[thread_index_in_threadgroup]]) {
    threadgroup half W_tg[2][64 * 64];
    m5_prefill_moe_w2_nax_impl<16, 3>(h_in, table, tiles, out, p, W_tg, tgid, tid);
}

kernel void m5_prefill_moe_w2_nax_m32(device half *h_in [[buffer(0)]],
                                      device const M5ExpertPlane *table [[buffer(1)]],
                                      device const PrefillMoeTile *tiles [[buffer(2)]],
                                      device float *out [[buffer(3)]],
                                      constant M5PrefillMoeParams &p [[buffer(4)]],
                                      uint2 tgid [[threadgroup_position_in_grid]],
                                      uint tid [[thread_index_in_threadgroup]]) {
    threadgroup half W_tg[2][64 * 64];
    m5_prefill_moe_w2_nax_impl<32, 3>(h_in, table, tiles, out, p, W_tg, tgid, tid);
}

kernel void m5_prefill_moe_w2_nax(device half *h_in [[buffer(0)]],
                                  device const M5ExpertPlane *table [[buffer(1)]],
                                  device const PrefillMoeTile *tiles [[buffer(2)]],
                                  device float *out [[buffer(3)]],
                                  constant M5PrefillMoeParams &p [[buffer(4)]],
                                  uint2 tgid [[threadgroup_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]]) {
    threadgroup half W_tg[2][64 * 64];
    m5_prefill_moe_w2_nax_impl<64, 3>(h_in, table, tiles, out, p, W_tg, tgid, tid);
}

kernel void m5_prefill_moe_w2_u2_nax_m16(device half *h_in [[buffer(0)]],
                                         device const M5ExpertPlane *table [[buffer(1)]],
                                         device const PrefillMoeTile *tiles [[buffer(2)]],
                                         device float *out [[buffer(3)]],
                                         constant M5PrefillMoeParams &p [[buffer(4)]],
                                         uint2 tgid [[threadgroup_position_in_grid]],
                                         uint tid [[thread_index_in_threadgroup]]) {
    threadgroup half W_tg[2][64 * 64];
    m5_prefill_moe_w2_nax_impl<16, 2>(h_in, table, tiles, out, p, W_tg, tgid, tid);
}

kernel void m5_prefill_moe_w2_u2_nax_m32(device half *h_in [[buffer(0)]],
                                         device const M5ExpertPlane *table [[buffer(1)]],
                                         device const PrefillMoeTile *tiles [[buffer(2)]],
                                         device float *out [[buffer(3)]],
                                         constant M5PrefillMoeParams &p [[buffer(4)]],
                                         uint2 tgid [[threadgroup_position_in_grid]],
                                         uint tid [[thread_index_in_threadgroup]]) {
    threadgroup half W_tg[2][64 * 64];
    m5_prefill_moe_w2_nax_impl<32, 2>(h_in, table, tiles, out, p, W_tg, tgid, tid);
}

kernel void m5_prefill_moe_w2_u2_nax(device half *h_in [[buffer(0)]],
                                     device const M5ExpertPlane *table [[buffer(1)]],
                                     device const PrefillMoeTile *tiles [[buffer(2)]],
                                     device float *out [[buffer(3)]],
                                     constant M5PrefillMoeParams &p [[buffer(4)]],
                                     uint2 tgid [[threadgroup_position_in_grid]],
                                     uint tid [[thread_index_in_threadgroup]]) {
    threadgroup half W_tg[2][64 * 64];
    m5_prefill_moe_w2_nax_impl<64, 2>(h_in, table, tiles, out, p, W_tg, tgid, tid);
}

// ---------------------------------------------------------------------------
// High-Throughput MQA NAX FlashAttention (Dense 64x KV reuse + Sparse 16x KV!)
// ---------------------------------------------------------------------------

// 16-Head-Shared Metal 4.1 NAX Sparse/Dense MQA FlashAttention for Mistral 5 (heads=16, dim=256, kv_fp16=1).
// 1 TG per token (BM=16 Q heads, BK=64 KV tokens, BD=64, NSG=4): reads each indexed K/V token ONCE
// instead of 16 times (16x less KV DRAM traffic!) and computes Q@K^T & P@V on NAX tensor cores!
kernel void m5_prefill_mqa_sparse_nax(constant M5MqaShape &s [[buffer(0)]],
                                      device const float *qkv [[buffer(1)]],
                                      device const half *kv_h [[buffer(2)]],
                                      device const uint *indices [[buffer(3)]],
                                      device float *output [[buffer(4)]],
                                      device atomic_uint *invalid [[buffer(5)]],
                                      uint t [[threadgroup_position_in_grid]],
                                      uint tid [[thread_index_in_threadgroup]],
                                      uint lane [[thread_index_in_simdgroup]],
                                      uint sg [[simdgroup_index_in_threadgroup]]) {
    if (t >= s.span) return;
    constexpr int BM = 16, BK = 64, BD = 64, NSG = 4;
    threadgroup half tg_q[BM * 256];      // 8 KB: all 16 Q heads of token t
    threadgroup half tg_kv[BK * BD];      // 8 KB: gathered 64 x 64 K or V chunk
    threadgroup float tg_s[BM * BK];      // 4 KB: scores (aliased with tg_out[16*64] at end)
    threadgroup half tg_p[BM * BK];       // 2 KB: softmax probabilities
    threadgroup uint tg_idx[BK];          // 256 B: gathered KV positions
    threadgroup float tg_m[BM];
    threadgroup float tg_l[BM];
    threadgroup float tg_alpha[BM];

    uint tok = s.first + t;
    uint seq_len = s.base_pos + t + 1u;
    bool indexed = (s.use_indices != 0u) && (seq_len > s.topk);
    uint attend_len = indexed ? s.topk : seq_len;
    float inv_sqrt_d = rsqrt(256.0f);

    // Load & cast all 16 Q heads [16, 256] -> tg_q once (128 threads x 8 float4 = 1024 float4).
    device const float4 *q4_src = reinterpret_cast<device const float4 *>(qkv + ulong(tok) * s.qkv_stride);
    threadgroup half4 *qh4_dst = reinterpret_cast<threadgroup half4 *>(tg_q);
    for (uint i = tid; i < 1024u; i += 128u) {
        qh4_dst[i] = half4(q4_src[i]);
    }
    if (tid < uint(BM)) {
        tg_m[tid] = -INFINITY;
        tg_l[tid] = 0.0f;
        tg_alpha[tid] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto desc_qk = mpp::tensor_ops::matmul2d_descriptor(
        BM, BK, BD, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto desc_pv = mpp::tensor_ops::matmul2d_descriptor(
        BM, BD, BK, false, false, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc_qk, execution_simdgroups<NSG>> op_qk;
    mpp::tensor_ops::matmul2d<desc_pv, execution_simdgroups<NSG>> op_pv;

    auto tQ0 = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(tg_q, dextents<int, 2>(BD, BM), array<int, 2>{1, 256});
    auto tKV = tensor<threadgroup half, extents<int, BD, BK>, tensor_inline>(tg_kv, extents<int, BD, BK>());
    auto tP  = tensor<threadgroup half, extents<int, BK, BM>, tensor_inline>(tg_p, extents<int, BK, BM>());
    auto s_acc = op_qk.template get_destination_cooperative_tensor<decltype(tQ0), decltype(tKV), float>();
    auto o0 = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tKV), float>();
    auto o1 = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tKV), float>();
    auto o2 = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tKV), float>();
    auto o3 = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tKV), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < o0.get_capacity(); ++i) {
        if (o0.is_valid_element(i)) { o0[i] = 0.0f; o1[i] = 0.0f; o2[i] = 0.0f; o3[i] = 0.0f; }
    }

    device const half4 *kv_h4 = reinterpret_cast<device const half4 *>(kv_h);
    threadgroup half4 *tg_kv4 = reinterpret_cast<threadgroup half4 *>(tg_kv);
    uint r_base = tid >> 2;  // 0..31
    uint chunk  = tid & 3u;  // 0..3 (4 x half4 = 16 elems)

    for (uint k0 = 0; k0 < attend_len; k0 += uint(BK)) {
        uint k_len = min(uint(BK), attend_len - k0);
        if (tid < uint(BK)) {
            uint j = min(tid, k_len - 1u);
            tg_idx[tid] = indexed ? indices[ulong(t) * s.topk + k0 + j] : (k0 + j);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 1. S[16, 64] = Q[16, 256] @ K[64, 256]^T across 4 x 64-dim chunks.
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < s_acc.get_capacity(); ++i) {
            if (s_acc.is_valid_element(i)) s_acc[i] = 0.0f;
        }
        for (int dc = 0; dc < 4; ++dc) {
            uint d4 = uint(dc) * 16u + chunk * 4u;
            #pragma clang loop unroll(full)
            for (uint pass = 0; pass < 2u; ++pass) {
                uint r = r_base + pass * 32u;
                ulong pos = tg_idx[r];
                device const half4 *src = kv_h4 + pos * 128u + d4;
                threadgroup half4 *dst = tg_kv4 + r * 16u + chunk * 4u;
                dst[0] = src[0]; dst[1] = src[1]; dst[2] = src[2]; dst[3] = src[3];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto tQc = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(
                tg_q + uint(dc) * 64u, dextents<int, 2>(BD, BM), array<int, 2>{1, 256});
            op_qk.run(tQc, tKV, s_acc);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        auto tS = tensor<threadgroup float, extents<int, BK, BM>, tensor_inline>(tg_s, extents<int, BK, BM>());
        s_acc.store(tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. Exact FP32 online softmax over all 16 Q heads (4 SIMDs x 4 heads, 2 KV cols/lane).
        for (uint r = sg; r < uint(BM); r += 4u) {
            bool va = (lane < k_len);
            bool vb = (lane + 32u < k_len);
            float sa = va ? (tg_s[r * 64u + lane] * inv_sqrt_d) : -INFINITY;
            float sb = vb ? (tg_s[r * 64u + lane + 32u] * inv_sqrt_d) : -INFINITY;
            float m_tile = simd_max(max(sa, sb));
            float m_old = tg_m[r];
            float m_new = max(m_old, m_tile);
            float alpha = (m_old == -INFINITY) ? 0.0f : exp(m_old - m_new);
            float pa = (va && isfinite(m_new)) ? exp(sa - m_new) : 0.0f;
            float pb = (vb && isfinite(m_new)) ? exp(sb - m_new) : 0.0f;
            float l_tile = simd_sum(pa + pb);
            tg_p[r * 64u + lane] = half(pa);
            tg_p[r * 64u + lane + 32u] = half(pb);
            if (lane == 0) {
                tg_m[r] = m_new;
                tg_alpha[r] = alpha;
                tg_l[r] = tg_l[r] * alpha + l_tile;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Rescale O accumulators and run O[16, 256] += P[16, 64] @ V[64, 256].
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < o0.get_capacity(); ++i) {
            if (o0.is_valid_element(i)) {
                auto idx = o0.get_multidimensional_index(i);
                float al = tg_alpha[idx[1]];
                o0[i] *= al; o1[i] *= al; o2[i] *= al; o3[i] *= al;
            }
        }
        for (int dc = 0; dc < 4; ++dc) {
            uint d4 = 64u + uint(dc) * 16u + chunk * 4u;
            #pragma clang loop unroll(full)
            for (uint pass = 0; pass < 2u; ++pass) {
                uint r = r_base + pass * 32u;
                ulong pos = tg_idx[r];
                device const half4 *src = kv_h4 + pos * 128u + d4;
                threadgroup half4 *dst = tg_kv4 + r * 16u + chunk * 4u;
                dst[0] = src[0]; dst[1] = src[1]; dst[2] = src[2]; dst[3] = src[3];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (dc == 0) op_pv.run(tP, tKV, o0);
            else if (dc == 1) op_pv.run(tP, tKV, o1);
            else if (dc == 2) op_pv.run(tP, tKV, o2);
            else op_pv.run(tP, tKV, o3);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // 4. Normalize by l_row and write coalesced float4 output[tok, 0..16, 256].
    auto tO = tensor<threadgroup float, extents<int, BD, BM>, tensor_inline>(tg_s, extents<int, BD, BM>());
    device float4 *out4 = reinterpret_cast<device float4 *>(output + ulong(tok) * (16u * 256u));
    for (int dc = 0; dc < 4; ++dc) {
        if (dc == 0) o0.store(tO);
        else if (dc == 1) o1.store(tO);
        else if (dc == 2) o2.store(tO);
        else o3.store(tO);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint d4 = uint(dc) * 16u;
        for (uint idx = tid; idx < 256u; idx += 128u) {
            uint h = idx >> 4;
            uint c4 = idx & 15u;
            float denom = tg_l[h];
            float inv_l = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
            float4 y = reinterpret_cast<threadgroup const float4 *>(tg_s)[idx] * inv_l;
            if (!isfinite(y.x) || !isfinite(y.y) || !isfinite(y.z) || !isfinite(y.w)) {
                atomic_fetch_or_explicit(invalid, 1u << (tok & 31u), memory_order_relaxed);
            }
            out4[h * 64u + d4 + c4] = y;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
#else
// Metal 3 (macOS 15 / Apple7-9) hardware simdgroup_matrix (8x8) batched prefill for Mistral 5!
template <int BM>
inline void m3_load_a_tile_bm(device const half *x_h,
                              threadgroup half *A_tg,
                              int m0, int m_len, int k, uint K, uint tid) {
    uint r_base = tid >> 2;  // 0..31
    uint chunk  = tid & 3u;  // 0..3 (16 elems = 4 x half4)
    uint col_off = uint(k) + chunk * 16u;
    constexpr uint PASSES = (BM <= 32) ? 1u : 2u;
    #pragma clang loop unroll(full)
    for (uint pass = 0; pass < PASSES; ++pass) {
        uint r_local = r_base + pass * 32u;
        if (r_local < uint(BM)) {
            threadgroup half4 *dst4 = reinterpret_cast<threadgroup half4 *>(A_tg + r_local * 64u + chunk * 16u);
            if (int(r_local) < m_len) {
                device const half4 *src4 = reinterpret_cast<device const half4 *>(
                    x_h + ulong(m0 + int(r_local)) * K + col_off);
                dst4[0] = src4[0]; dst4[1] = src4[1]; dst4[2] = src4[2]; dst4[3] = src4[3];
            } else {
                dst4[0] = half4(0.0h); dst4[1] = half4(0.0h); dst4[2] = half4(0.0h); dst4[3] = half4(0.0h);
            }
        }
    }
}

template <int BM>
inline void m3_mma_bm_64(threadgroup const half *A_tg,
                         threadgroup const half *W_tg,
                         thread simdgroup_float8x8 (&acc)[BM / 16][4],
                         uint sg) {
    constexpr uint IM = uint(BM) / 16u;
    uint sg_m = (sg >> 1) * (uint(BM) / 2u);
    uint sg_n = (sg & 1u) * 32u;
    for (uint kk = 0; kk < 64u; kk += 8u) {
        simdgroup_half8x8 a[IM], b[4];
        #pragma clang loop unroll(full)
        for (uint im = 0; im < IM; ++im) {
            simdgroup_load(a[im], A_tg + (sg_m + im * 8u) * 64u + kk, 64u);
        }
        #pragma clang loop unroll(full)
        for (uint in = 0; in < 4u; ++in) {
            simdgroup_load(b[in], W_tg + (sg_n + in * 8u) * 64u + kk, 64u, ulong2(0, 0), true);
        }
        #pragma clang loop unroll(full)
        for (uint im = 0; im < IM; ++im) {
            #pragma clang loop unroll(full)
            for (uint in = 0; in < 4u; ++in) {
                simdgroup_multiply_accumulate(acc[im][in], a[im], b[in], acc[im][in]);
            }
        }
    }
}

kernel void m5_prefill_bf16_nax(device half *x_h [[buffer(0)]],
                                device const ushort *w_bf16 [[buffer(1)]],
                                device float *y [[buffer(2)]],
                                constant PrefillGemmParams &p [[buffer(3)]],
                                uint2 tgid [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]],
                                uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup uint smem[4096];
    threadgroup half *A_tg = reinterpret_cast<threadgroup half *>(smem);
    threadgroup half *W_tg = reinterpret_cast<threadgroup half *>(smem + 2048);

    int n0 = int(tgid.x) * 64;
    int n_rem = min(64, int(p.rows) - n0);
    int m0 = int(tgid.y) * 64;
    int m_len = min(64, int(p.m) - m0);
    if (n_rem <= 0 || m_len <= 0) return;

    simdgroup_float8x8 acc[4][4];
    m3_zero_acc(acc);
    int K = int(p.cols);
    for (int k = 0; k < K; k += 64) {
        m3_load_a_tile(x_h, A_tg, m0, m_len, k, p.cols, tid);
        prefill_load_bf16_tile(w_bf16, W_tg, n0, k, p.rows, p.cols, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        m3_mma_64x64(A_tg, W_tg, acc, sg);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    m3_store_f32_64x64(acc, reinterpret_cast<threadgroup float *>(smem), y, m0, m_len, n0, n_rem, p.rows, sg, tid);
}

kernel void m5_prefill_q8_nax_act(device half *x_h [[buffer(0)]],
                                  device const uchar *w_u8 [[buffer(1)]],
                                  device const ushort *scales [[buffer(2)]],
                                  device const ushort *biases [[buffer(3)]],
                                  device half *y_h [[buffer(4)]],
                                  constant M5PrefillActParams &p [[buffer(5)]],
                                  uint2 tgid [[threadgroup_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]],
                                  uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup uint smem[4096];
    threadgroup half *A_tg = reinterpret_cast<threadgroup half *>(smem);
    threadgroup half *W_tg = reinterpret_cast<threadgroup half *>(smem + 2048);
    threadgroup float *tg_c = reinterpret_cast<threadgroup float *>(smem);

    int n0 = int(tgid.x) * 64;
    int n_rem = min(64, int(p.rows) - n0);
    int m0 = int(tgid.y) * 64;
    int m_len = min(64, int(p.m) - m0);
    if (n_rem <= 0 || m_len <= 0) return;

    simdgroup_float8x8 acc[4][4];
    m3_zero_acc(acc);
    int K = int(p.cols);
    for (int k = 0; k < K; k += 64) {
        m3_load_a_tile(x_h, A_tg, m0, m_len, k, p.cols, tid);
        prefill_load_q8_tile(w_u8, scales, biases, W_tg, n0, k, p.rows, p.cols, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        m3_mma_64x64(A_tg, W_tg, acc, sg);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    uint sg_m = (sg >> 1) * 32u;
    uint sg_n = (sg & 1u) * 32u;
    #pragma clang loop unroll(full)
    for (uint im = 0; im < 4u; ++im) {
        #pragma clang loop unroll(full)
        for (uint in = 0; in < 4u; ++in) {
            simdgroup_store(acc[im][in], tg_c + (sg_m + im * 8u) * 64u + (sg_n + in * 8u), 64u);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device half4 *y_h4 = reinterpret_cast<device half4 *>(y_h);
    uint r4 = p.rows >> 2;
    uint n0_4 = uint(n0) >> 2;
    uint n_rem4 = uint(n_rem) >> 2;
    for (uint idx = tid; idx < uint(m_len) * 16u; idx += 128u) {
        uint r = idx >> 4;
        uint c4 = idx & 15u;
        if (c4 < n_rem4) {
            float4 v = reinterpret_cast<threadgroup const float4 *>(tg_c)[r * 16u + c4];
            float4 av = float4(m5_clamp_sq_relu(v.x, p.clamp_scale), m5_clamp_sq_relu(v.y, p.clamp_scale),
                               m5_clamp_sq_relu(v.z, p.clamp_scale), m5_clamp_sq_relu(v.w, p.clamp_scale));
            y_h4[ulong(m0 + int(r)) * r4 + n0_4 + c4] = half4(clamp(av, -65504.0f, 65504.0f));
        }
    }
}

template <int BM, int Bits>
inline void m3_m5_prefill_moe_w1_impl(device half *x_h,
                                      device const M5ExpertPlane *table,
                                      device const PrefillMoeTile *tiles,
                                      device half *h_out,
                                      constant M5PrefillMoeParams &p,
                                      threadgroup uint *smem,
                                      uint2 tgid,
                                      uint tid,
                                      uint sg) {
    constexpr uint IM = uint(BM) / 16u;
    threadgroup half *A_tg = reinterpret_cast<threadgroup half *>(smem);
    threadgroup half *W_tg = reinterpret_cast<threadgroup half *>(smem + 2048);
    threadgroup float *tg_c = reinterpret_cast<threadgroup float *>(smem);

    if (tgid.y >= p.num_tiles) return;
    PrefillMoeTile tile = tiles[tgid.y];
    int n0 = int(tgid.x) * 64;
    int n_rem = min(64, int(p.inter) - n0);
    int m0 = int(tile.slot_start);
    int m_len = int(tile.len);
    if (n_rem <= 0 || m_len <= 0) return;

    device const uint *w1 = table[tile.expert_id].w1;
    ulong w_words = ulong(p.inter) * ((p.latent >> 5) * uint(Bits));
    ulong p_count = ulong(p.inter) * (p.latent >> 6);
    device const ushort *sc = reinterpret_cast<device const ushort *>(w1 + w_words);
    device const ushort *bi = sc + p_count;

    simdgroup_float8x8 acc[BM / 16][4];
    #pragma clang loop unroll(full)
    for (uint im = 0; im < IM; ++im) {
        #pragma clang loop unroll(full)
        for (uint in = 0; in < 4u; ++in) {
            acc[im][in] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }
    int K = int(p.latent);
    for (int k = 0; k < K; k += 64) {
        m3_load_a_tile_bm<BM>(x_h, A_tg, m0, m_len, k, p.latent, tid);
        if constexpr (Bits == 2) prefill_load_u2_tile(w1, sc, bi, W_tg, n0, k, p.inter, p.latent, tid);
        else if (p.pad[0] != 0u) prefill_load_mxfp4_tile(w1, W_tg, n0, k, p.inter, p.latent, tid);
        else                     prefill_load_u3_tile(w1, sc, bi, W_tg, n0, k, p.inter, p.latent, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        m3_mma_bm_64<BM>(A_tg, W_tg, acc, sg);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    uint sg_m = (sg >> 1) * (uint(BM) / 2u);
    uint sg_n = (sg & 1u) * 32u;
    #pragma clang loop unroll(full)
    for (uint im = 0; im < IM; ++im) {
        #pragma clang loop unroll(full)
        for (uint in = 0; in < 4u; ++in) {
            simdgroup_store(acc[im][in], tg_c + (sg_m + im * 8u) * 64u + (sg_n + in * 8u), 64u);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device half4 *h_out4 = reinterpret_cast<device half4 *>(h_out);
    uint h4 = p.inter >> 2;
    uint n0_4 = uint(n0) >> 2;
    uint n_rem4 = uint(n_rem) >> 2;
    for (uint idx = tid; idx < uint(m_len) * 16u; idx += 128u) {
        uint r = idx >> 4;
        uint c4 = idx & 15u;
        if (c4 < n_rem4) {
            float4 v = reinterpret_cast<threadgroup const float4 *>(tg_c)[r * 16u + c4];
            float4 av = float4(m5_clamp_sq_relu(v.x, p.clamp_scale), m5_clamp_sq_relu(v.y, p.clamp_scale),
                               m5_clamp_sq_relu(v.z, p.clamp_scale), m5_clamp_sq_relu(v.w, p.clamp_scale));
            h_out4[ulong(m0 + int(r)) * h4 + n0_4 + c4] = half4(clamp(av, -65504.0f, 65504.0f));
        }
    }
}

kernel void m5_prefill_moe_w1_nax_m16(device half *x_h [[buffer(0)]],
                                      device const M5ExpertPlane *table [[buffer(1)]],
                                      device const PrefillMoeTile *tiles [[buffer(2)]],
                                      device half *h_out [[buffer(3)]],
                                      constant M5PrefillMoeParams &p [[buffer(4)]],
                                      uint2 tgid [[threadgroup_position_in_grid]],
                                      uint tid [[thread_index_in_threadgroup]],
                                      uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup uint smem[4096];
    m3_m5_prefill_moe_w1_impl<16, 3>(x_h, table, tiles, h_out, p, smem, tgid, tid, sg);
}

kernel void m5_prefill_moe_w1_nax_m32(device half *x_h [[buffer(0)]],
                                      device const M5ExpertPlane *table [[buffer(1)]],
                                      device const PrefillMoeTile *tiles [[buffer(2)]],
                                      device half *h_out [[buffer(3)]],
                                      constant M5PrefillMoeParams &p [[buffer(4)]],
                                      uint2 tgid [[threadgroup_position_in_grid]],
                                      uint tid [[thread_index_in_threadgroup]],
                                      uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup uint smem[4096];
    m3_m5_prefill_moe_w1_impl<32, 3>(x_h, table, tiles, h_out, p, smem, tgid, tid, sg);
}

kernel void m5_prefill_moe_w1_nax(device half *x_h [[buffer(0)]],
                                  device const M5ExpertPlane *table [[buffer(1)]],
                                  device const PrefillMoeTile *tiles [[buffer(2)]],
                                  device half *h_out [[buffer(3)]],
                                  constant M5PrefillMoeParams &p [[buffer(4)]],
                                  uint2 tgid [[threadgroup_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]],
                                  uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup uint smem[4096];
    m3_m5_prefill_moe_w1_impl<64, 3>(x_h, table, tiles, h_out, p, smem, tgid, tid, sg);
}

kernel void m5_prefill_moe_w1_u2_nax_m16(device half *x_h [[buffer(0)]],
                                         device const M5ExpertPlane *table [[buffer(1)]],
                                         device const PrefillMoeTile *tiles [[buffer(2)]],
                                         device half *h_out [[buffer(3)]],
                                         constant M5PrefillMoeParams &p [[buffer(4)]],
                                         uint2 tgid [[threadgroup_position_in_grid]],
                                         uint tid [[thread_index_in_threadgroup]],
                                         uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup uint smem[4096];
    m3_m5_prefill_moe_w1_impl<16, 2>(x_h, table, tiles, h_out, p, smem, tgid, tid, sg);
}

kernel void m5_prefill_moe_w1_u2_nax_m32(device half *x_h [[buffer(0)]],
                                         device const M5ExpertPlane *table [[buffer(1)]],
                                         device const PrefillMoeTile *tiles [[buffer(2)]],
                                         device half *h_out [[buffer(3)]],
                                         constant M5PrefillMoeParams &p [[buffer(4)]],
                                         uint2 tgid [[threadgroup_position_in_grid]],
                                         uint tid [[thread_index_in_threadgroup]],
                                         uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup uint smem[4096];
    m3_m5_prefill_moe_w1_impl<32, 2>(x_h, table, tiles, h_out, p, smem, tgid, tid, sg);
}

kernel void m5_prefill_moe_w1_u2_nax(device half *x_h [[buffer(0)]],
                                     device const M5ExpertPlane *table [[buffer(1)]],
                                     device const PrefillMoeTile *tiles [[buffer(2)]],
                                     device half *h_out [[buffer(3)]],
                                     constant M5PrefillMoeParams &p [[buffer(4)]],
                                     uint2 tgid [[threadgroup_position_in_grid]],
                                     uint tid [[thread_index_in_threadgroup]],
                                     uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup uint smem[4096];
    m3_m5_prefill_moe_w1_impl<64, 2>(x_h, table, tiles, h_out, p, smem, tgid, tid, sg);
}

template <int BM, int Bits>
inline void m3_m5_prefill_moe_w2_impl(device half *h_in,
                                      device const M5ExpertPlane *table,
                                      device const PrefillMoeTile *tiles,
                                      device float *out,
                                      constant M5PrefillMoeParams &p,
                                      threadgroup uint *smem,
                                      uint2 tgid,
                                      uint tid,
                                      uint sg) {
    constexpr uint IM = uint(BM) / 16u;
    threadgroup half *A_tg = reinterpret_cast<threadgroup half *>(smem);
    threadgroup half *W_tg = reinterpret_cast<threadgroup half *>(smem + 2048);
    threadgroup float *tg_c = reinterpret_cast<threadgroup float *>(smem);

    if (tgid.y >= p.num_tiles) return;
    PrefillMoeTile tile = tiles[tgid.y];
    int n0 = int(tgid.x) * 64;
    int n_rem = min(64, int(p.latent) - n0);
    int m0 = int(tile.slot_start);
    int m_len = int(tile.len);
    if (n_rem <= 0 || m_len <= 0) return;

    device const uint *w2 = table[tile.expert_id].w2;
    ulong w_words = ulong(p.latent) * ((p.inter >> 5) * uint(Bits));
    ulong p_count = ulong(p.latent) * (p.inter >> 6);
    device const ushort *sc = reinterpret_cast<device const ushort *>(w2 + w_words);
    device const ushort *bi = sc + p_count;

    simdgroup_float8x8 acc[BM / 16][4];
    #pragma clang loop unroll(full)
    for (uint im = 0; im < IM; ++im) {
        #pragma clang loop unroll(full)
        for (uint in = 0; in < 4u; ++in) {
            acc[im][in] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }
    int K = int(p.inter);
    for (int k = 0; k < K; k += 64) {
        m3_load_a_tile_bm<BM>(h_in, A_tg, m0, m_len, k, p.inter, tid);
        if constexpr (Bits == 2) prefill_load_u2_tile(w2, sc, bi, W_tg, n0, k, p.latent, p.inter, tid);
        else if (p.pad[0] != 0u) prefill_load_mxfp4_tile(w2, W_tg, n0, k, p.latent, p.inter, tid);
        else                     prefill_load_u3_tile(w2, sc, bi, W_tg, n0, k, p.latent, p.inter, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        m3_mma_bm_64<BM>(A_tg, W_tg, acc, sg);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    uint sg_m = (sg >> 1) * (uint(BM) / 2u);
    uint sg_n = (sg & 1u) * 32u;
    #pragma clang loop unroll(full)
    for (uint im = 0; im < IM; ++im) {
        #pragma clang loop unroll(full)
        for (uint in = 0; in < 4u; ++in) {
            simdgroup_store(acc[im][in], tg_c + (sg_m + im * 8u) * 64u + (sg_n + in * 8u), 64u);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint total = uint(m_len) * 64u;
    for (uint idx = tid; idx < total; idx += 128u) {
        uint r = idx >> 6;
        uint c = idx & 63u;
        if (int(c) < n_rem) {
            out[ulong(m0 + int(r)) * p.latent + uint(n0) + c] = tg_c[idx];
        }
    }
}

kernel void m5_prefill_moe_w2_nax_m16(device half *h_in [[buffer(0)]],
                                      device const M5ExpertPlane *table [[buffer(1)]],
                                      device const PrefillMoeTile *tiles [[buffer(2)]],
                                      device float *out [[buffer(3)]],
                                      constant M5PrefillMoeParams &p [[buffer(4)]],
                                      uint2 tgid [[threadgroup_position_in_grid]],
                                      uint tid [[thread_index_in_threadgroup]],
                                      uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup uint smem[4096];
    m3_m5_prefill_moe_w2_impl<16, 3>(h_in, table, tiles, out, p, smem, tgid, tid, sg);
}

kernel void m5_prefill_moe_w2_nax_m32(device half *h_in [[buffer(0)]],
                                      device const M5ExpertPlane *table [[buffer(1)]],
                                      device const PrefillMoeTile *tiles [[buffer(2)]],
                                      device float *out [[buffer(3)]],
                                      constant M5PrefillMoeParams &p [[buffer(4)]],
                                      uint2 tgid [[threadgroup_position_in_grid]],
                                      uint tid [[thread_index_in_threadgroup]],
                                      uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup uint smem[4096];
    m3_m5_prefill_moe_w2_impl<32, 3>(h_in, table, tiles, out, p, smem, tgid, tid, sg);
}

kernel void m5_prefill_moe_w2_nax(device half *h_in [[buffer(0)]],
                                  device const M5ExpertPlane *table [[buffer(1)]],
                                  device const PrefillMoeTile *tiles [[buffer(2)]],
                                  device float *out [[buffer(3)]],
                                  constant M5PrefillMoeParams &p [[buffer(4)]],
                                  uint2 tgid [[threadgroup_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]],
                                  uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup uint smem[4096];
    m3_m5_prefill_moe_w2_impl<64, 3>(h_in, table, tiles, out, p, smem, tgid, tid, sg);
}

kernel void m5_prefill_moe_w2_u2_nax_m16(device half *h_in [[buffer(0)]],
                                         device const M5ExpertPlane *table [[buffer(1)]],
                                         device const PrefillMoeTile *tiles [[buffer(2)]],
                                         device float *out [[buffer(3)]],
                                         constant M5PrefillMoeParams &p [[buffer(4)]],
                                         uint2 tgid [[threadgroup_position_in_grid]],
                                         uint tid [[thread_index_in_threadgroup]],
                                         uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup uint smem[4096];
    m3_m5_prefill_moe_w2_impl<16, 2>(h_in, table, tiles, out, p, smem, tgid, tid, sg);
}

kernel void m5_prefill_moe_w2_u2_nax_m32(device half *h_in [[buffer(0)]],
                                         device const M5ExpertPlane *table [[buffer(1)]],
                                         device const PrefillMoeTile *tiles [[buffer(2)]],
                                         device float *out [[buffer(3)]],
                                         constant M5PrefillMoeParams &p [[buffer(4)]],
                                         uint2 tgid [[threadgroup_position_in_grid]],
                                         uint tid [[thread_index_in_threadgroup]],
                                         uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup uint smem[4096];
    m3_m5_prefill_moe_w2_impl<32, 2>(h_in, table, tiles, out, p, smem, tgid, tid, sg);
}

kernel void m5_prefill_moe_w2_u2_nax(device half *h_in [[buffer(0)]],
                                     device const M5ExpertPlane *table [[buffer(1)]],
                                     device const PrefillMoeTile *tiles [[buffer(2)]],
                                     device float *out [[buffer(3)]],
                                     constant M5PrefillMoeParams &p [[buffer(4)]],
                                     uint2 tgid [[threadgroup_position_in_grid]],
                                     uint tid [[thread_index_in_threadgroup]],
                                     uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup uint smem[4096];
    m3_m5_prefill_moe_w2_impl<64, 2>(h_in, table, tiles, out, p, smem, tgid, tid, sg);
}

inline void m3_m5_rescale_chunk(thread simdgroup_float8x8 (&o)[4],
                                threadgroup float *tg_s,
                                threadgroup const float *tg_alpha,
                                uint sg, uint tid) {
    uint sg_m = (sg >> 1) * 8u;
    uint sg_n = (sg & 1u) * 32u;
    #pragma clang loop unroll(full)
    for (uint j = 0; j < 4u; ++j) {
        simdgroup_store(o[j], tg_s + sg_m * 64u + sg_n + j * 8u, 64u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float4 *tg_s4 = reinterpret_cast<threadgroup float4 *>(tg_s);
    for (uint idx = tid; idx < 16u * 16u; idx += 128u) {
        tg_s4[idx] *= tg_alpha[idx >> 4];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma clang loop unroll(full)
    for (uint j = 0; j < 4u; ++j) {
        simdgroup_load(o[j], tg_s + sg_m * 64u + sg_n + j * 8u, 64u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

inline void m3_m5_pv_chunk(thread simdgroup_float8x8 (&o)[4],
                           threadgroup const half *tg_p,
                           threadgroup const half *tg_kv,
                           uint sg) {
    uint sg_m = (sg >> 1) * 8u;
    uint sg_n = (sg & 1u) * 32u;
    for (uint kk = 0; kk < 64u; kk += 8u) {
        simdgroup_half8x8 pm;
        simdgroup_load(pm, tg_p + sg_m * 64u + kk, 64u);
        #pragma clang loop unroll(full)
        for (uint j = 0; j < 4u; ++j) {
            simdgroup_half8x8 vm;
            simdgroup_load(vm, tg_kv + kk * 64u + sg_n + j * 8u, 64u);
            simdgroup_multiply_accumulate(o[j], pm, vm, o[j]);
        }
    }
}

inline void m3_m5_store_chunk(thread const simdgroup_float8x8 (&o)[4],
                              threadgroup float *tg_s,
                              uint sg) {
    uint sg_m = (sg >> 1) * 8u;
    uint sg_n = (sg & 1u) * 32u;
    #pragma clang loop unroll(full)
    for (uint j = 0; j < 4u; ++j) {
        simdgroup_store(o[j], tg_s + sg_m * 64u + sg_n + j * 8u, 64u);
    }
}

kernel void m5_prefill_mqa_sparse_nax(constant M5MqaShape &s [[buffer(0)]],
                                      device const float *qkv [[buffer(1)]],
                                      device const half *kv_h [[buffer(2)]],
                                      device const uint *indices [[buffer(3)]],
                                      device float *output [[buffer(4)]],
                                      device atomic_uint *invalid [[buffer(5)]],
                                      uint t [[threadgroup_position_in_grid]],
                                      uint tid [[thread_index_in_threadgroup]],
                                      uint lane [[thread_index_in_simdgroup]],
                                      uint sg [[simdgroup_index_in_threadgroup]]) {
    if (t >= s.span) return;
    constexpr int BM = 16, BK = 64;
    threadgroup half tg_q[BM * 256];      // 8 KB
    threadgroup half tg_kv[BK * 64];      // 8 KB
    threadgroup float tg_s[BM * BK];      // 4 KB
    threadgroup half tg_p[BM * BK];       // 2 KB
    threadgroup uint tg_idx[BK];
    threadgroup float tg_m[BM];
    threadgroup float tg_l[BM];
    threadgroup float tg_alpha[BM];

    uint tok = s.first + t;
    uint seq_len = s.base_pos + t + 1u;
    bool indexed = (s.use_indices != 0u) && (seq_len > s.topk);
    uint attend_len = indexed ? s.topk : seq_len;
    float inv_sqrt_d = rsqrt(256.0f);

    device const float4 *q4_src = reinterpret_cast<device const float4 *>(qkv + ulong(tok) * s.qkv_stride);
    threadgroup half4 *qh4_dst = reinterpret_cast<threadgroup half4 *>(tg_q);
    for (uint i = tid; i < 1024u; i += 128u) {
        qh4_dst[i] = half4(q4_src[i]);
    }
    if (tid < uint(BM)) {
        tg_m[tid] = -INFINITY;
        tg_l[tid] = 0.0f;
        tg_alpha[tid] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 o0[4], o1[4], o2[4], o3[4];
    #pragma clang loop unroll(full)
    for (uint j = 0; j < 4u; ++j) {
        o0[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        o1[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        o2[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        o3[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    device const half4 *kv_h4 = reinterpret_cast<device const half4 *>(kv_h);
    threadgroup half4 *tg_kv4 = reinterpret_cast<threadgroup half4 *>(tg_kv);
    uint r_base = tid >> 2;
    uint chunk  = tid & 3u;
    uint sg_m = (sg >> 1) * 8u;
    uint sg_n = (sg & 1u) * 32u;

    for (uint k0 = 0; k0 < attend_len; k0 += uint(BK)) {
        uint k_len = min(uint(BK), attend_len - k0);
        if (tid < uint(BK)) {
            uint j = min(tid, k_len - 1u);
            tg_idx[tid] = indexed ? indices[ulong(t) * s.topk + k0 + j] : (k0 + j);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 s_acc[4];
        #pragma clang loop unroll(full)
        for (uint j = 0; j < 4u; ++j) s_acc[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (int dc = 0; dc < 4; ++dc) {
            uint d4 = uint(dc) * 16u + chunk * 4u;
            #pragma clang loop unroll(full)
            for (uint pass = 0; pass < 2u; ++pass) {
                uint r = r_base + pass * 32u;
                ulong pos = tg_idx[r];
                device const half4 *src = kv_h4 + pos * 128u + d4;
                threadgroup half4 *dst = tg_kv4 + r * 16u + chunk * 4u;
                dst[0] = src[0]; dst[1] = src[1]; dst[2] = src[2]; dst[3] = src[3];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint kk = 0; kk < 64u; kk += 8u) {
                simdgroup_half8x8 qm;
                simdgroup_load(qm, tg_q + sg_m * 256u + uint(dc) * 64u + kk, 256u);
                #pragma clang loop unroll(full)
                for (uint j = 0; j < 4u; ++j) {
                    simdgroup_half8x8 km;
                    simdgroup_load(km, tg_kv + (sg_n + j * 8u) * 64u + kk, 64u, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(s_acc[j], qm, km, s_acc[j]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        #pragma clang loop unroll(full)
        for (uint j = 0; j < 4u; ++j) {
            simdgroup_store(s_acc[j], tg_s + sg_m * 64u + sg_n + j * 8u, 64u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint r = sg; r < uint(BM); r += 4u) {
            bool va = (lane < k_len);
            bool vb = (lane + 32u < k_len);
            float sa = va ? (tg_s[r * 64u + lane] * inv_sqrt_d) : -INFINITY;
            float sb = vb ? (tg_s[r * 64u + lane + 32u] * inv_sqrt_d) : -INFINITY;
            float m_tile = simd_max(max(sa, sb));
            float m_old = tg_m[r];
            float m_new = max(m_old, m_tile);
            float alpha = (m_old == -INFINITY) ? 0.0f : exp(m_old - m_new);
            float pa = (va && isfinite(m_new)) ? exp(sa - m_new) : 0.0f;
            float pb = (vb && isfinite(m_new)) ? exp(sb - m_new) : 0.0f;
            float l_tile = simd_sum(pa + pb);
            tg_p[r * 64u + lane] = half(pa);
            tg_p[r * 64u + lane + 32u] = half(pb);
            if (lane == 0) {
                tg_m[r] = m_new;
                tg_alpha[r] = alpha;
                tg_l[r] = tg_l[r] * alpha + l_tile;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (k0 > 0u) {
            m3_m5_rescale_chunk(o0, tg_s, tg_alpha, sg, tid);
            m3_m5_rescale_chunk(o1, tg_s, tg_alpha, sg, tid);
            m3_m5_rescale_chunk(o2, tg_s, tg_alpha, sg, tid);
            m3_m5_rescale_chunk(o3, tg_s, tg_alpha, sg, tid);
        }
        for (int dc = 0; dc < 4; ++dc) {
            uint d4 = 64u + uint(dc) * 16u + chunk * 4u;
            #pragma clang loop unroll(full)
            for (uint pass = 0; pass < 2u; ++pass) {
                uint r = r_base + pass * 32u;
                ulong pos = tg_idx[r];
                device const half4 *src = kv_h4 + pos * 128u + d4;
                threadgroup half4 *dst = tg_kv4 + r * 16u + chunk * 4u;
                dst[0] = src[0]; dst[1] = src[1]; dst[2] = src[2]; dst[3] = src[3];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (dc == 0) m3_m5_pv_chunk(o0, tg_p, tg_kv, sg);
            else if (dc == 1) m3_m5_pv_chunk(o1, tg_p, tg_kv, sg);
            else if (dc == 2) m3_m5_pv_chunk(o2, tg_p, tg_kv, sg);
            else m3_m5_pv_chunk(o3, tg_p, tg_kv, sg);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    device float4 *out4 = reinterpret_cast<device float4 *>(output + ulong(tok) * (16u * 256u));
    for (int dc = 0; dc < 4; ++dc) {
        if (dc == 0) m3_m5_store_chunk(o0, tg_s, sg);
        else if (dc == 1) m3_m5_store_chunk(o1, tg_s, sg);
        else if (dc == 2) m3_m5_store_chunk(o2, tg_s, sg);
        else m3_m5_store_chunk(o3, tg_s, sg);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint d4 = uint(dc) * 16u;
        for (uint idx = tid; idx < 256u; idx += 128u) {
            uint h = idx >> 4;
            uint c4 = idx & 15u;
            float denom = tg_l[h];
            float inv_l = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
            float4 y = reinterpret_cast<threadgroup const float4 *>(tg_s)[idx] * inv_l;
            if (!isfinite(y.x) || !isfinite(y.y) || !isfinite(y.z) || !isfinite(y.w)) {
                atomic_fetch_or_explicit(invalid, 1u << (tok & 31u), memory_order_relaxed);
            }
            out4[h * 64u + d4 + c4] = y;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
#endif // __METAL_VERSION__ >= 400 && defined(__HAVE_TENSOR__)
#endif // __METAL_VERSION__ >= 310

struct M5MtpBridgeShape {
    uint vocab, vocab_tiles, hidden, step_idx, do_embed;
    uint embed_w_off, embed_s_off, embed_b_off;
};

// Single-TG (256 threads) GPU bridge between consecutive fused MTP chain steps:
// 1. Reduces winners[0..vocab_tiles] -> winning token ID + score (exact tie-break).
// 2. If do_embed != 0, dequantizes embed_tokens[best_tok] (8-bit g64 BF16 zero-copy mmap,
//    byte-addressed to support arbitrary SafeTensors header alignment) into dst_emb[0..hidden]
//    AND copies src_hout[0..hidden] -> dst_hin[0..hidden] (<2 us!).
kernel void m5_mtp_reduce_embed_q8(constant M5MtpBridgeShape &s [[buffer(0)]],
                                   device const uint2 *winners [[buffer(1)]],
                                   device const uchar *embed_w [[buffer(2)]],
                                   device const uchar *embed_s [[buffer(3)]],
                                   device const uchar *embed_b [[buffer(4)]],
                                   device const float *src_hout [[buffer(5)]],
                                   device float *dst_emb [[buffer(6)]],
                                   device float *dst_hin [[buffer(7)]],
                                   device uint *draft_ids [[buffer(8)]],
                                   device uint *draft_scores [[buffer(9)]],
                                   device atomic_uint *invalid [[buffer(10)]],
                                   device const uint *stop [[buffer(11)]],
                                   uint tid [[thread_index_in_threadgroup]],
                                   uint lane [[thread_index_in_simdgroup]],
                                   uint sg [[simdgroup_index_in_threadgroup]]) {
    if (*stop) return;
    threadgroup uint tg_key[8], tg_tok[8];
    threadgroup uint tg_best_key, tg_best_tok;

    uint bk = 0u, bt = s.vocab;
    for (uint j = tid; j < s.vocab_tiles; j += 256u) {
        uint2 w = winners[j];
        if (w.x > bk || (w.x == bk && w.y < bt)) {
            bk = w.x;
            bt = w.y;
        }
    }
    uint sg_peak = simd_max(bk);
    uint sg_tok = simd_min(bk == sg_peak ? bt : s.vocab);
    if (lane == 0u) {
        tg_key[sg] = sg_peak;
        tg_tok[sg] = sg_tok;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        uint k = (lane < 8u) ? tg_key[lane] : 0u;
        uint t = (lane < 8u) ? tg_tok[lane] : s.vocab;
        uint peak = simd_max(k);
        uint tok = simd_min(k == peak ? t : s.vocab);
        if (lane == 0u) {
            tg_best_key = peak;
            tg_best_tok = tok;
            draft_ids[s.step_idx] = tok;
            draft_scores[s.step_idx] = peak;
            if (peak == 0xffffffffu || tok >= s.vocab) {
                atomic_fetch_or_explicit(invalid, 1u, memory_order_relaxed);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (s.do_embed == 0u) return;
    uint tok = tg_best_tok;
    uint key = tg_best_key;
    if (key == 0xffffffffu || tok >= s.vocab) return;

    uint groups = s.hidden >> 6;
    device const uchar *wrow = embed_w + ulong(s.embed_w_off) + ulong(tok) * s.hidden;
    device const uchar *srow = embed_s + ulong(s.embed_s_off) + ulong(tok) * (groups * 2u);
    device const uchar *brow = embed_b + ulong(s.embed_b_off) + ulong(tok) * (groups * 2u);
    for (uint i = tid; i < s.hidden; i += 256u) {
        uint g2 = (i >> 6) * 2u;
        ushort su = ushort(srow[g2]) | (ushort(srow[g2 + 1u]) << 8u);
        ushort bu = ushort(brow[g2]) | (ushort(brow[g2 + 1u]) << 8u);
        dst_emb[i] = fma(float(wrow[i]), unpack_bf16_1(su), unpack_bf16_1(bu));
        dst_hin[i] = src_hout[i];
    }
}

// Repack MQA Q [m, heads=16, dim=256] float -> group-major half q_h (q_grp=8) for prefill_gqa_flash_nax!
// Grid: (16, ceil(m/8)*8, 1), TG: (64, 1, 1) -> 1 float4->half4 per thread.
kernel void m5_prefill_mqa_repack_q(device const float *qkv [[buffer(0)]],
                                    device half *q_h [[buffer(1)]],
                                    constant uint3 &dims [[buffer(2)]], // (m, qkv_stride, heads=16)
                                    uint2 pos [[threadgroup_position_in_grid]],
                                    uint tid [[thread_index_in_threadgroup]]) {
    uint h = pos.x;
    uint tok = pos.y;
    uint m = dims.x, qkv_stride = dims.y, heads = dims.z;
    ulong dst_row = prefill_qh_row_index(tok, h, heads, 256u, 8u);
    device half4 *dst4 = reinterpret_cast<device half4 *>(q_h + dst_row);
    if (tok >= m) {
        dst4[tid] = half4(0.0h);
        return;
    }
    device const float4 *src4 = reinterpret_cast<device const float4 *>(
        qkv + ulong(tok) * qkv_stride + ulong(h) * 256u);
    dst4[tid] = half4(src4[tid]);
}
