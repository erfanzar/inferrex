#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <CoreGraphics/CoreGraphics.h>
#import <ImageIO/ImageIO.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static void v_report(char *err, size_t cap, NSString *msg) {
    if (err && cap) snprintf(err, cap, "%s", msg.UTF8String ?: "vision error");
}

// Decode PNG / JPEG / WebP / HEIC / GIF / BMP / TIFF via Apple ImageIO.
// If target_w == 0 || target_h == 0, only queries source dimensions (*out_src_w, *out_src_h).
// Otherwise resizes with high-quality bicubic interpolation into contiguous RGB8 (target_w * target_h * 3).
bool emlx_decode_resize_image(const uint8_t *bytes, size_t len,
                              uint32_t target_w, uint32_t target_h,
                              uint8_t *out_rgb,
                              uint32_t *out_src_w, uint32_t *out_src_h,
                              char *error, size_t capacity) {
    @autoreleasepool {
        if (!bytes || !len) {
            v_report(error, capacity, @"empty image payload");
            return false;
        }
        CFDataRef data = CFDataCreateWithBytesNoCopy(kCFAllocatorDefault, bytes, (CFIndex)len, kCFAllocatorNull);
        if (!data) {
            v_report(error, capacity, @"failed to wrap image bytes");
            return false;
        }
        CGImageSourceRef src = CGImageSourceCreateWithData(data, NULL);
        CFRelease(data);
        if (!src) {
            v_report(error, capacity, @"unsupported or invalid image data");
            return false;
        }
        CGImageRef img = CGImageSourceCreateImageAtIndex(src, 0, NULL);
        CFRelease(src);
        if (!img) {
            v_report(error, capacity, @"failed to decode image frame");
            return false;
        }
        size_t sw = CGImageGetWidth(img);
        size_t sh = CGImageGetHeight(img);
        if (out_src_w) *out_src_w = (uint32_t)sw;
        if (out_src_h) *out_src_h = (uint32_t)sh;
        if (sw == 0 || sh == 0) {
            CGImageRelease(img);
            v_report(error, capacity, @"decoded image has zero dimensions");
            return false;
        }
        if (target_w == 0 || target_h == 0) {
            CGImageRelease(img);
            return true;
        }
        if (!out_rgb) {
            CGImageRelease(img);
            v_report(error, capacity, @"null output RGB buffer");
            return false;
        }
        size_t tw = (size_t)target_w;
        size_t th = (size_t)target_h;
        size_t rgba_bytes = tw * th * 4u;
        uint8_t *rgba = (uint8_t *)malloc(rgba_bytes);
        if (!rgba) {
            CGImageRelease(img);
            v_report(error, capacity, @"out of memory allocating image bitmap");
            return false;
        }
        CGColorSpaceRef cs = CGColorSpaceCreateDeviceRGB();
        CGContextRef ctx = CGBitmapContextCreate(
            rgba, tw, th, 8, tw * 4u, cs,
            (CGBitmapInfo)(kCGImageAlphaPremultipliedLast | kCGBitmapByteOrder32Big));
        CGColorSpaceRelease(cs);
        if (!ctx) {
            free(rgba);
            CGImageRelease(img);
            v_report(error, capacity, @"failed to create RGB bitmap context");
            return false;
        }
        // Fill opaque white background so transparent PNGs match PIL .convert("RGB")
        CGContextSetRGBFillColor(ctx, 1.0, 1.0, 1.0, 1.0);
        CGContextFillRect(ctx, CGRectMake(0, 0, (CGFloat)tw, (CGFloat)th));
        CGContextSetInterpolationQuality(ctx, kCGInterpolationHigh);
        CGContextDrawImage(ctx, CGRectMake(0, 0, (CGFloat)tw, (CGFloat)th), img);
        CGContextRelease(ctx);
        CGImageRelease(img);

        size_t n_px = tw * th;
        for (size_t i = 0; i < n_px; ++i) {
            out_rgb[i * 3u + 0u] = rgba[i * 4u + 0u];
            out_rgb[i * 3u + 1u] = rgba[i * 4u + 1u];
            out_rgb[i * 3u + 2u] = rgba[i * 4u + 2u];
        }
        free(rgba);
        return true;
    }
}

typedef struct {
    const uint8_t *ptr;
    size_t bytes;
    uint32_t dtype; // 0 = F32, 1 = F16, 2 = BF16
    uint32_t pad;
} VisionTensor;

typedef struct {
    VisionTensor norm1_w, norm1_b;
    VisionTensor qkv_w, qkv_b;
    VisionTensor proj_w, proj_b;
    VisionTensor norm2_w, norm2_b;
    VisionTensor fc1_w, fc1_b;
    VisionTensor fc2_w, fc2_b;
} VisionBlockDesc;

typedef struct {
    uint32_t seq_len;
    uint32_t patch_dim;
    uint32_t hidden;
    uint32_t intermediate;
    uint32_t heads;
    uint32_t head_dim;
    uint32_t merge_size;
    uint32_t out_hidden;
    uint32_t depth;
    uint32_t num_segs;
    float eps;
    uint32_t pad;
    const float *patches;     // [seq_len, patch_dim] F32
    const float *pos_embeds;  // [seq_len, hidden] F32
    const float *freqs;       // [seq_len, head_dim / 2] F32
    const uint32_t *cu_seqlens; // [num_segs + 1]
    VisionTensor patch_w;     // [hidden, patch_dim] F32/F16/BF16 (reordered to [hidden, C, T, pH, pW])
    VisionTensor patch_b;     // [hidden]
    const VisionBlockDesc *blocks; // [depth]
    VisionTensor merger_norm_w, merger_norm_b;
    VisionTensor merger_fc1_w, merger_fc1_b;
    VisionTensor merger_fc2_w, merger_fc2_b;
} VisionEncodeDesc;

typedef struct {
    uint32_t rows, cols, w_dtype, b_dtype;
    float eps;
} VisionNormParams;

typedef struct {
    uint32_t m, n, k;
    uint32_t w_dtype, b_dtype, has_bias, act_mode;
    uint32_t y_stride, y_col_off, w_off, pad0, pad1;
} VisionGemmParams;

typedef struct {
    uint32_t seq_len, heads, head_dim, num_segs;
    uint32_t seq_pad, d_pad, pad1, pad2;
} VisionAttnParams;

@interface EmlxVisionEngine : NSObject {
@public
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLComputePipelineState> pso_norm;
    id<MTLComputePipelineState> pso_gemm;
    id<MTLComputePipelineState> pso_gemm_nax;
    id<MTLComputePipelineState> pso_f32_to_half;
    id<MTLComputePipelineState> pso_rope;
    id<MTLComputePipelineState> pso_rope_half;
    id<MTLComputePipelineState> pso_sdpa;
    id<MTLComputePipelineState> pso_sdpa_nax;
}
@end
@implementation EmlxVisionEngine
@end

static EmlxVisionEngine *g_vision_engine = nil;

static int v_requested_metal_cap(void) {
    const char *env = getenv("EMLX_METAL_CAP");
    if (!env || !*env) return 9999;
    int v = atoi(env);
    return v > 0 ? v : 9999;
}

static EmlxVisionEngine *vision_ensure_engine(const char *shader_src, char *error, size_t cap) {
    if (g_vision_engine) return g_vision_engine;
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    if (!dev) {
        v_report(error, cap, @"Could not initialize Metal device for vision encoder");
        return nil;
    }
    id<MTLCommandQueue> q = [dev newCommandQueue];
    NSString *src = [NSString stringWithUTF8String:shader_src];
    MTLCompileOptions *opts = [MTLCompileOptions new];
#if __MAC_OS_X_VERSION_MIN_REQUIRED >= 150000
    opts.mathMode = MTLMathModeFast;
#else
    opts.fastMathEnabled = YES;
#endif
    int metal_cap = v_requested_metal_cap();
    NSError *err = nil;
    id<MTLLibrary> lib = nil;
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 270000
    if (metal_cap >= 410) {
        if (@available(macOS 27.0, *)) {
            opts.languageVersion = MTLLanguageVersion4_1;
            lib = [dev newLibraryWithSource:src options:opts error:&err];
        }
    }
#endif
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
    if (!lib && metal_cap >= 400) {
        if (@available(macOS 26.0, *)) {
            opts.languageVersion = MTLLanguageVersion4_0;
            err = nil;
            lib = [dev newLibraryWithSource:src options:opts error:&err];
        }
    }
#endif
    if (!lib) {
        opts.languageVersion = MTLLanguageVersion3_2;
        err = nil;
        lib = [dev newLibraryWithSource:src options:opts error:&err];
    }
    if (!lib) {
        v_report(error, cap, err.localizedDescription ?: @"vision.metal compilation failed");
        return nil;
    }
    EmlxVisionEngine *eng = [EmlxVisionEngine new];
    eng->device = dev;
    eng->queue = q;
    eng->pso_norm = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"vision_layernorm"] error:&err];
    eng->pso_gemm = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"vision_gemm_bias"] error:&err];
    eng->pso_f32_to_half = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"vision_f32_to_half"] error:&err];
    id<MTLFunction> fn_nax = [lib newFunctionWithName:@"vision_gemm_nax"];
    if (fn_nax) {
        eng->pso_gemm_nax = [dev newComputePipelineStateWithFunction:fn_nax error:nil];
    }
    eng->pso_rope = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"vision_rope_qk"] error:&err];
    eng->pso_rope_half = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"vision_rope_qk_to_half"] error:&err];
    eng->pso_sdpa = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"vision_sdpa"] error:&err];
    id<MTLFunction> fn_sdpa_nax = [lib newFunctionWithName:@"vision_sdpa_nax"];
    if (fn_sdpa_nax) {
        eng->pso_sdpa_nax = [dev newComputePipelineStateWithFunction:fn_sdpa_nax error:nil];
    }
    if (!eng->pso_norm || !eng->pso_gemm || !eng->pso_f32_to_half || !eng->pso_rope || !eng->pso_rope_half || !eng->pso_sdpa) {
        v_report(error, cap, err.localizedDescription ?: @"vision Metal pipeline creation failed");
        return nil;
    }
    g_vision_engine = eng;
    return eng;
}

typedef struct {
    __unsafe_unretained id<MTLBuffer> buf;
    NSUInteger buf_off;
    uint32_t w_off;
} VisionBufRef;

static id<MTLBuffer> v_upload(id<MTLDevice> dev, const void *ptr, size_t bytes) {
    size_t sz = bytes < 256 ? 256 : bytes;
    id<MTLBuffer> b = [dev newBufferWithLength:sz options:MTLResourceStorageModeShared];
    if (b && ptr && bytes) memcpy(b.contents, ptr, bytes);
    return b;
}

// Bind a read-only weight tensor zero-copy when mmap/page-wrappable, falling back to v_upload.
// Retains the backing MTLBuffer in `keep` until the command buffer finishes.
static VisionBufRef v_bind_tensor(id<MTLDevice> dev, VisionTensor t, NSMutableArray<id<MTLBuffer>> *keep) {
    VisionBufRef ref = {nil, 0, 0};
    if (!t.ptr || !t.bytes) return ref;
    size_t elem_align = (t.dtype == 0u) ? 4u : 2u;
    uintptr_t addr = (uintptr_t)t.ptr;
    if (t.bytes >= 4096u && (addr % elem_align) == 0u) {
        size_t ps = (size_t)getpagesize();
        uintptr_t start = addr & ~(ps - 1u);
        size_t lead = (size_t)(addr - start);
        size_t aligned = ((lead + t.bytes) + ps - 1u) & ~(ps - 1u);
        if (aligned && aligned <= dev.maxBufferLength) {
            id<MTLBuffer> buf = [dev newBufferWithBytesNoCopy:(void *)start
                                                       length:aligned
                                                      options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked
                                                  deallocator:nil];
            if (buf) {
                [keep addObject:buf];
                ref.buf = buf;
                ref.buf_off = (NSUInteger)(lead & ~(size_t)15u);
                ref.w_off = (uint32_t)(lead & 15u);
                return ref;
            }
        }
    }
    id<MTLBuffer> buf = v_upload(dev, t.ptr, t.bytes);
    if (buf) {
        [keep addObject:buf];
        ref.buf = buf;
    }
    return ref;
}

static void v_encode_f32_to_half(id<MTLComputeCommandEncoder> enc, EmlxVisionEngine *eng,
                                 id<MTLBuffer> x, id<MTLBuffer> xh, uint32_t count) {
    [enc setComputePipelineState:eng->pso_f32_to_half];
    [enc setBuffer:x offset:0 atIndex:0];
    [enc setBuffer:xh offset:0 atIndex:1];
    [enc setBytes:&count length:sizeof(count) atIndex:2];
    uint32_t n4 = (count + 3u) / 4u;
    [enc dispatchThreads:MTLSizeMake(n4, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

static void v_encode_norm(id<MTLComputeCommandEncoder> enc, EmlxVisionEngine *eng,
                          id<MTLBuffer> x, id<MTLBuffer> w, id<MTLBuffer> b, id<MTLBuffer> y,
                          uint32_t rows, uint32_t cols, uint32_t w_dt, uint32_t b_dt, float eps) {
    VisionNormParams p = {rows, cols, w_dt, b_dt, eps};
    [enc setComputePipelineState:eng->pso_norm];
    [enc setBuffer:x offset:0 atIndex:0];
    [enc setBuffer:w offset:0 atIndex:1];
    [enc setBuffer:b offset:0 atIndex:2];
    [enc setBuffer:y offset:0 atIndex:3];
    [enc setBytes:&p length:sizeof(p) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

static void v_encode_gemm_ex(id<MTLComputeCommandEncoder> enc, EmlxVisionEngine *eng,
                             id<MTLBuffer> x, id<MTLBuffer> xh, bool xh_ready,
                             VisionBufRef w, id<MTLBuffer> b,
                             id<MTLBuffer> y, id<MTLBuffer> extra,
                             uint32_t m, uint32_t n, uint32_t k,
                             uint32_t y_stride, uint32_t y_col_off,
                             uint32_t w_dt, uint32_t b_dt, uint32_t has_bias, uint32_t act_mode) {
    VisionGemmParams p = {m, n, k, w_dt, b_dt, has_bias, act_mode, y_stride, y_col_off, w.w_off, 0u, 0u};
    bool use_nax = (eng->pso_gemm_nax != nil) && (xh != nil) && ((k & 63u) == 0u);
    if (use_nax) {
        if (!xh_ready) {
            v_encode_f32_to_half(enc, eng, x, xh, m * k);
        }
        [enc setComputePipelineState:eng->pso_gemm_nax];
        [enc setBuffer:xh offset:0 atIndex:0];
    } else {
        [enc setComputePipelineState:eng->pso_gemm];
        [enc setBuffer:x offset:0 atIndex:0];
    }
    [enc setBuffer:w.buf offset:w.buf_off atIndex:1];
    [enc setBuffer:b ?: x offset:0 atIndex:2];
    [enc setBuffer:y offset:0 atIndex:3];
    [enc setBuffer:extra ?: y offset:0 atIndex:4];
    [enc setBytes:&p length:sizeof(p) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake((n + 63u) / 64u, (m + 63u) / 64u, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

static void v_encode_gemm(id<MTLComputeCommandEncoder> enc, EmlxVisionEngine *eng,
                          id<MTLBuffer> x, id<MTLBuffer> xh, bool xh_ready,
                          VisionBufRef w, id<MTLBuffer> b,
                          id<MTLBuffer> y, id<MTLBuffer> extra,
                          uint32_t m, uint32_t n, uint32_t k,
                          uint32_t w_dt, uint32_t b_dt, uint32_t has_bias, uint32_t act_mode) {
    v_encode_gemm_ex(enc, eng, x, xh, xh_ready, w, b, y, extra, m, n, k, n, 0u, w_dt, b_dt, has_bias, act_mode);
}

static void v_encode_rope_sdpa(id<MTLComputeCommandEncoder> enc, EmlxVisionEngine *eng,
                               id<MTLBuffer> b_qkv, id<MTLBuffer> b_qkv_h,
                               id<MTLBuffer> b_freqs, id<MTLBuffer> b_cu, id<MTLBuffer> b_attn,
                               const VisionAttnParams *ap) {
    bool use_nax = (eng->pso_sdpa_nax != nil) && (b_qkv_h != nil) && (ap->head_dim > 0u && ap->head_dim <= 128u);
    if (use_nax) {
        [enc setComputePipelineState:eng->pso_rope_half];
        [enc setBuffer:b_qkv offset:0 atIndex:0];
        [enc setBuffer:b_freqs offset:0 atIndex:1];
        [enc setBuffer:b_qkv_h offset:0 atIndex:2];
        [enc setBytes:ap length:sizeof(*ap) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(ap->seq_pad, ap->heads, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

        [enc setComputePipelineState:eng->pso_sdpa_nax];
        [enc setBuffer:b_qkv_h offset:0 atIndex:0];
        [enc setBuffer:b_cu offset:0 atIndex:1];
        [enc setBuffer:b_attn offset:0 atIndex:2];
        [enc setBytes:ap length:sizeof(*ap) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((ap->seq_len + 31u) / 32u, ap->heads, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else {
        [enc setComputePipelineState:eng->pso_rope];
        [enc setBuffer:b_qkv offset:0 atIndex:0];
        [enc setBuffer:b_freqs offset:0 atIndex:1];
        [enc setBytes:ap length:sizeof(*ap) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(ap->seq_len, ap->heads, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

        [enc setComputePipelineState:eng->pso_sdpa];
        [enc setBuffer:b_qkv offset:0 atIndex:0];
        [enc setBuffer:b_cu offset:0 atIndex:1];
        [enc setBuffer:b_attn offset:0 atIndex:2];
        [enc setBytes:ap length:sizeof(*ap) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((ap->seq_len + 31u) / 32u, ap->heads, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
}

bool emlx_vision_encode(const char *shader_src, const VisionEncodeDesc *d,
                        float *out_embeddings, char *error, size_t capacity) {
    @autoreleasepool {
        if (!d || !d->seq_len || !d->hidden || !d->depth || !out_embeddings) {
            v_report(error, capacity, @"invalid vision encode descriptor");
            return false;
        }
        EmlxVisionEngine *eng = vision_ensure_engine(shader_src, error, capacity);
        if (!eng) return false;
        id<MTLDevice> dev = eng->device;

        size_t S = d->seq_len;
        size_t D = d->hidden;
        size_t I = d->intermediate;
        size_t merge_sq = (size_t)d->merge_size * (size_t)d->merge_size;
        if (merge_sq == 0 || S % merge_sq != 0) {
            v_report(error, capacity, @"vision seq_len not divisible by merge_size^2");
            return false;
        }
        size_t out_toks = S / merge_sq;
        size_t merge_dim = D * merge_sq;

        // Allocate activation buffers
        id<MTLBuffer> b_patches = v_upload(dev, d->patches, S * d->patch_dim * sizeof(float));
        id<MTLBuffer> b_pos     = v_upload(dev, d->pos_embeds, S * D * sizeof(float));
        id<MTLBuffer> b_freqs   = v_upload(dev, d->freqs, S * (d->head_dim / 2u) * sizeof(float));
        id<MTLBuffer> b_cu      = v_upload(dev, d->cu_seqlens, (size_t)(d->num_segs + 1u) * sizeof(uint32_t));
        id<MTLBuffer> b_hidden  = [dev newBufferWithLength:S * D * sizeof(float) options:MTLResourceStorageModePrivate];
        id<MTLBuffer> b_norm    = [dev newBufferWithLength:S * D * sizeof(float) options:MTLResourceStorageModePrivate];
        size_t max_in = S * D;
        if (S * (size_t)d->patch_dim > max_in) max_in = S * (size_t)d->patch_dim;
        if (S * I > max_in) max_in = S * I;
        if (out_toks * merge_dim > max_in) max_in = out_toks * merge_dim;
        id<MTLBuffer> b_xh      = eng->pso_gemm_nax
            ? [dev newBufferWithLength:max_in * sizeof(uint16_t) options:MTLResourceStorageModePrivate]
            : nil;
        // Add 64 extra zero-padded tail rows so non-64-aligned cu_seqlens segments (tile_ks + k*64)
        // never read past s_pad when vision_sdpa_nax loads full BK=64 key/value tiles.
        size_t s_pad = ((S + 63u) & ~(size_t)63u) + 64u;
        size_t d_pad = (d->head_dim <= 64u) ? 64u : 128u;
        id<MTLBuffer> b_qkv_h   = (eng->pso_sdpa_nax && d->head_dim <= 128u)
            ? [dev newBufferWithLength:s_pad * 3u * (size_t)d->heads * d_pad * sizeof(uint16_t) options:MTLResourceStorageModePrivate]
            : nil;
        id<MTLBuffer> b_qkv     = [dev newBufferWithLength:S * 3u * D * sizeof(float) options:MTLResourceStorageModePrivate];
        id<MTLBuffer> b_attn    = [dev newBufferWithLength:S * D * sizeof(float) options:MTLResourceStorageModePrivate];
        id<MTLBuffer> b_mlp     = [dev newBufferWithLength:S * I * sizeof(float) options:MTLResourceStorageModePrivate];
        id<MTLBuffer> b_m1      = [dev newBufferWithLength:out_toks * merge_dim * sizeof(float) options:MTLResourceStorageModePrivate];
        id<MTLBuffer> b_out     = [dev newBufferWithLength:out_toks * d->out_hidden * sizeof(float) options:MTLResourceStorageModeShared];
        if (!b_patches || !b_pos || !b_freqs || !b_cu || !b_hidden || !b_norm || !b_qkv || !b_attn || !b_mlp || !b_m1 || !b_out) {
            v_report(error, capacity, @"out of GPU memory allocating vision activation buffers");
            return false;
        }

        // Keep bound/uploaded layer weight buffers retained until the command buffer completes!
        NSMutableArray<id<MTLBuffer>> *keep = [NSMutableArray arrayWithCapacity:d->depth * 12 + 8];
        id<MTLCommandBuffer> cmd = [eng->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        if (!cmd || !enc) {
            v_report(error, capacity, @"failed to create Metal command encoder for vision");
            return false;
        }

        // 1. PatchEmbed + pos_embeds -> b_hidden
        VisionBufRef pw = v_bind_tensor(dev, d->patch_w, keep);
        id<MTLBuffer> pb = v_upload(dev, d->patch_b.ptr, d->patch_b.bytes);
        if (!pw.buf || !pb) { [enc endEncoding]; v_report(error, capacity, @"vision patch weight upload failed"); return false; }
        [keep addObject:pb];
        v_encode_gemm(enc, eng, b_patches, b_xh, false, pw, pb, b_hidden, b_pos,
                      d->seq_len, d->hidden, d->patch_dim, d->patch_w.dtype, d->patch_b.dtype, 1u, 4u);

        // 2. Transformer blocks (depth = 27)
        VisionAttnParams ap = {d->seq_len, d->heads, d->head_dim, d->num_segs, (uint32_t)s_pad, (uint32_t)d_pad, 0u, 0u};
        for (uint32_t l = 0; l < d->depth; ++l) {
            const VisionBlockDesc *blk = &d->blocks[l];
            id<MTLBuffer> n1w = v_upload(dev, blk->norm1_w.ptr, blk->norm1_w.bytes);
            id<MTLBuffer> n1b = v_upload(dev, blk->norm1_b.ptr, blk->norm1_b.bytes);
            VisionBufRef qkvw = v_bind_tensor(dev, blk->qkv_w, keep);
            id<MTLBuffer> qkvb = v_upload(dev, blk->qkv_b.ptr, blk->qkv_b.bytes);
            VisionBufRef prw = v_bind_tensor(dev, blk->proj_w, keep);
            id<MTLBuffer> prb = v_upload(dev, blk->proj_b.ptr, blk->proj_b.bytes);
            id<MTLBuffer> n2w = v_upload(dev, blk->norm2_w.ptr, blk->norm2_w.bytes);
            id<MTLBuffer> n2b = v_upload(dev, blk->norm2_b.ptr, blk->norm2_b.bytes);
            VisionBufRef f1w = v_bind_tensor(dev, blk->fc1_w, keep);
            id<MTLBuffer> f1b = v_upload(dev, blk->fc1_b.ptr, blk->fc1_b.bytes);
            VisionBufRef f2w = v_bind_tensor(dev, blk->fc2_w, keep);
            id<MTLBuffer> f2b = v_upload(dev, blk->fc2_b.ptr, blk->fc2_b.bytes);
            if (!n1w || !n1b || !qkvw.buf || !qkvb || !prw.buf || !prb || !n2w || !n2b || !f1w.buf || !f1b || !f2w.buf || !f2b) {
                [enc endEncoding];
                v_report(error, capacity, @"vision block weight upload failed");
                return false;
            }
            [keep addObject:n1w]; [keep addObject:n1b]; [keep addObject:qkvb];
            [keep addObject:prb]; [keep addObject:n2w]; [keep addObject:n2b];
            [keep addObject:f1b]; [keep addObject:f2b];

            // norm1 -> qkv -> rope -> sdpa -> proj + residual
            v_encode_norm(enc, eng, b_hidden, n1w, n1b, b_norm,
                          d->seq_len, d->hidden, blk->norm1_w.dtype, blk->norm1_b.dtype, d->eps);
            v_encode_gemm(enc, eng, b_norm, b_xh, false, qkvw, qkvb, b_qkv, nil,
                          d->seq_len, 3u * d->hidden, d->hidden, blk->qkv_w.dtype, blk->qkv_b.dtype, 1u, 0u);
            v_encode_rope_sdpa(enc, eng, b_qkv, b_qkv_h, b_freqs, b_cu, b_attn, &ap);
            v_encode_gemm(enc, eng, b_attn, b_xh, false, prw, prb, b_hidden, nil,
                          d->seq_len, d->hidden, d->hidden, blk->proj_w.dtype, blk->proj_b.dtype, 1u, 3u);

            // norm2 -> fc1 (gelu_tanh) -> fc2 + residual
            v_encode_norm(enc, eng, b_hidden, n2w, n2b, b_norm,
                          d->seq_len, d->hidden, blk->norm2_w.dtype, blk->norm2_b.dtype, d->eps);
            v_encode_gemm(enc, eng, b_norm, b_xh, false, f1w, f1b, b_mlp, nil,
                          d->seq_len, d->intermediate, d->hidden, blk->fc1_w.dtype, blk->fc1_b.dtype, 1u, 1u);
            v_encode_gemm(enc, eng, b_mlp, b_xh, false, f2w, f2b, b_hidden, nil,
                          d->seq_len, d->hidden, d->intermediate, blk->fc2_w.dtype, blk->fc2_b.dtype, 1u, 3u);
        }

        // 3. PatchMerger: LayerNorm(D) -> view [out_toks, merge_dim] -> fc1 (gelu_erf) -> fc2
        id<MTLBuffer> mnw = v_upload(dev, d->merger_norm_w.ptr, d->merger_norm_w.bytes);
        id<MTLBuffer> mnb = v_upload(dev, d->merger_norm_b.ptr, d->merger_norm_b.bytes);
        VisionBufRef m1w = v_bind_tensor(dev, d->merger_fc1_w, keep);
        id<MTLBuffer> m1b = v_upload(dev, d->merger_fc1_b.ptr, d->merger_fc1_b.bytes);
        VisionBufRef m2w = v_bind_tensor(dev, d->merger_fc2_w, keep);
        id<MTLBuffer> m2b = v_upload(dev, d->merger_fc2_b.ptr, d->merger_fc2_b.bytes);
        if (!mnw || !mnb || !m1w.buf || !m1b || !m2w.buf || !m2b) {
            [enc endEncoding];
            v_report(error, capacity, @"vision merger weight upload failed");
            return false;
        }
        [keep addObject:mnw]; [keep addObject:mnb]; [keep addObject:m1b]; [keep addObject:m2b];

        v_encode_norm(enc, eng, b_hidden, mnw, mnb, b_norm,
                      d->seq_len, d->hidden, d->merger_norm_w.dtype, d->merger_norm_b.dtype, d->eps);
        // b_norm has contiguous [seq_len, D] == [out_toks, merge_dim] because patches are already
        // ordered in spatial-merge blocks [merged_h, merged_w, merge, merge]!
        v_encode_gemm(enc, eng, b_norm, b_xh, false, m1w, m1b, b_m1, nil,
                      (uint32_t)out_toks, (uint32_t)merge_dim, (uint32_t)merge_dim,
                      d->merger_fc1_w.dtype, d->merger_fc1_b.dtype, 1u, 2u);
        v_encode_gemm(enc, eng, b_m1, b_xh, false, m2w, m2b, b_out, nil,
                      (uint32_t)out_toks, d->out_hidden, (uint32_t)merge_dim,
                      d->merger_fc2_w.dtype, d->merger_fc2_b.dtype, 1u, 0u);

        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted) {
            v_report(error, capacity, cmd.error.localizedDescription ?: @"vision Metal execution failed");
            return false;
        }
        memcpy(out_embeddings, b_out.contents, out_toks * (size_t)d->out_hidden * sizeof(float));
        (void)keep;
        return true;
    }
}
