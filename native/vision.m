#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <CoreGraphics/CoreGraphics.h>
#import <ImageIO/ImageIO.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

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
    uint32_t w_dtype, b_dtype, has_bias, act_mode, pad;
} VisionGemmParams;

typedef struct {
    uint32_t seq_len, heads, head_dim, num_segs;
} VisionAttnParams;

@interface EmlxVisionEngine : NSObject {
@public
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLComputePipelineState> pso_norm;
    id<MTLComputePipelineState> pso_gemm;
    id<MTLComputePipelineState> pso_rope;
    id<MTLComputePipelineState> pso_sdpa;
}
@end
@implementation EmlxVisionEngine
@end

static EmlxVisionEngine *g_vision_engine = nil;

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
    opts.languageVersion = MTLLanguageVersion3_2;
#if __MAC_OS_X_VERSION_MIN_REQUIRED >= 150000
    opts.mathMode = MTLMathModeFast;
#else
    opts.fastMathEnabled = YES;
#endif
    NSError *err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&err];
    if (!lib) {
        v_report(error, cap, err.localizedDescription ?: @"vision.metal compilation failed");
        return nil;
    }
    EmlxVisionEngine *eng = [EmlxVisionEngine new];
    eng->device = dev;
    eng->queue = q;
    eng->pso_norm = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"vision_layernorm"] error:&err];
    eng->pso_gemm = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"vision_gemm_bias"] error:&err];
    eng->pso_rope = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"vision_rope_qk"] error:&err];
    eng->pso_sdpa = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"vision_sdpa"] error:&err];
    if (!eng->pso_norm || !eng->pso_gemm || !eng->pso_rope || !eng->pso_sdpa) {
        v_report(error, cap, err.localizedDescription ?: @"vision Metal pipeline creation failed");
        return nil;
    }
    g_vision_engine = eng;
    return eng;
}

static id<MTLBuffer> v_upload(id<MTLDevice> dev, const void *ptr, size_t bytes) {
    size_t sz = bytes < 256 ? 256 : bytes;
    id<MTLBuffer> b = [dev newBufferWithLength:sz options:MTLResourceStorageModeShared];
    if (b && ptr && bytes) memcpy(b.contents, ptr, bytes);
    return b;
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

static void v_encode_gemm(id<MTLComputeCommandEncoder> enc, EmlxVisionEngine *eng,
                          id<MTLBuffer> x, id<MTLBuffer> w, id<MTLBuffer> b,
                          id<MTLBuffer> y, id<MTLBuffer> extra,
                          uint32_t m, uint32_t n, uint32_t k,
                          uint32_t w_dt, uint32_t b_dt, uint32_t has_bias, uint32_t act_mode) {
    VisionGemmParams p = {m, n, k, w_dt, b_dt, has_bias, act_mode, 0u};
    [enc setComputePipelineState:eng->pso_gemm];
    [enc setBuffer:x offset:0 atIndex:0];
    [enc setBuffer:w offset:0 atIndex:1];
    [enc setBuffer:b ?: x offset:0 atIndex:2];
    [enc setBuffer:y offset:0 atIndex:3];
    [enc setBuffer:extra ?: y offset:0 atIndex:4];
    [enc setBytes:&p length:sizeof(p) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake((n + 63u) / 64u, (m + 63u) / 64u, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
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
        id<MTLBuffer> b_qkv     = [dev newBufferWithLength:S * 3u * D * sizeof(float) options:MTLResourceStorageModePrivate];
        id<MTLBuffer> b_attn    = [dev newBufferWithLength:S * D * sizeof(float) options:MTLResourceStorageModePrivate];
        id<MTLBuffer> b_mlp     = [dev newBufferWithLength:S * I * sizeof(float) options:MTLResourceStorageModePrivate];
        id<MTLBuffer> b_m1      = [dev newBufferWithLength:out_toks * merge_dim * sizeof(float) options:MTLResourceStorageModePrivate];
        id<MTLBuffer> b_out     = [dev newBufferWithLength:out_toks * d->out_hidden * sizeof(float) options:MTLResourceStorageModeShared];
        if (!b_patches || !b_pos || !b_freqs || !b_cu || !b_hidden || !b_norm || !b_qkv || !b_attn || !b_mlp || !b_m1 || !b_out) {
            v_report(error, capacity, @"out of GPU memory allocating vision activation buffers");
            return false;
        }

        // Keep uploaded layer weight buffers retained until the command buffer completes!
        NSMutableArray<id<MTLBuffer>> *keep = [NSMutableArray arrayWithCapacity:d->depth * 12 + 8];
        id<MTLCommandBuffer> cmd = [eng->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        if (!cmd || !enc) {
            v_report(error, capacity, @"failed to create Metal command encoder for vision");
            return false;
        }

        // 1. PatchEmbed + pos_embeds -> b_hidden
        id<MTLBuffer> pw = v_upload(dev, d->patch_w.ptr, d->patch_w.bytes);
        id<MTLBuffer> pb = v_upload(dev, d->patch_b.ptr, d->patch_b.bytes);
        if (!pw || !pb) { [enc endEncoding]; v_report(error, capacity, @"vision patch weight upload failed"); return false; }
        [keep addObject:pw]; [keep addObject:pb];
        v_encode_gemm(enc, eng, b_patches, pw, pb, b_hidden, b_pos,
                      d->seq_len, d->hidden, d->patch_dim, d->patch_w.dtype, d->patch_b.dtype, 1u, 4u);

        // 2. Transformer blocks (depth = 27)
        VisionAttnParams ap = {d->seq_len, d->heads, d->head_dim, d->num_segs};
        for (uint32_t l = 0; l < d->depth; ++l) {
            const VisionBlockDesc *blk = &d->blocks[l];
            id<MTLBuffer> n1w = v_upload(dev, blk->norm1_w.ptr, blk->norm1_w.bytes);
            id<MTLBuffer> n1b = v_upload(dev, blk->norm1_b.ptr, blk->norm1_b.bytes);
            id<MTLBuffer> qkvw = v_upload(dev, blk->qkv_w.ptr, blk->qkv_w.bytes);
            id<MTLBuffer> qkvb = v_upload(dev, blk->qkv_b.ptr, blk->qkv_b.bytes);
            id<MTLBuffer> prw = v_upload(dev, blk->proj_w.ptr, blk->proj_w.bytes);
            id<MTLBuffer> prb = v_upload(dev, blk->proj_b.ptr, blk->proj_b.bytes);
            id<MTLBuffer> n2w = v_upload(dev, blk->norm2_w.ptr, blk->norm2_w.bytes);
            id<MTLBuffer> n2b = v_upload(dev, blk->norm2_b.ptr, blk->norm2_b.bytes);
            id<MTLBuffer> f1w = v_upload(dev, blk->fc1_w.ptr, blk->fc1_w.bytes);
            id<MTLBuffer> f1b = v_upload(dev, blk->fc1_b.ptr, blk->fc1_b.bytes);
            id<MTLBuffer> f2w = v_upload(dev, blk->fc2_w.ptr, blk->fc2_w.bytes);
            id<MTLBuffer> f2b = v_upload(dev, blk->fc2_b.ptr, blk->fc2_b.bytes);
            if (!n1w || !n1b || !qkvw || !qkvb || !prw || !prb || !n2w || !n2b || !f1w || !f1b || !f2w || !f2b) {
                [enc endEncoding];
                v_report(error, capacity, @"vision block weight upload failed");
                return false;
            }
            [keep addObject:n1w]; [keep addObject:n1b]; [keep addObject:qkvw]; [keep addObject:qkvb];
            [keep addObject:prw]; [keep addObject:prb]; [keep addObject:n2w]; [keep addObject:n2b];
            [keep addObject:f1w]; [keep addObject:f1b]; [keep addObject:f2w]; [keep addObject:f2b];

            // norm1 -> qkv -> rope -> sdpa -> proj + residual
            v_encode_norm(enc, eng, b_hidden, n1w, n1b, b_norm,
                          d->seq_len, d->hidden, blk->norm1_w.dtype, blk->norm1_b.dtype, d->eps);
            v_encode_gemm(enc, eng, b_norm, qkvw, qkvb, b_qkv, nil,
                          d->seq_len, 3u * d->hidden, d->hidden, blk->qkv_w.dtype, blk->qkv_b.dtype, 1u, 0u);

            [enc setComputePipelineState:eng->pso_rope];
            [enc setBuffer:b_qkv offset:0 atIndex:0];
            [enc setBuffer:b_freqs offset:0 atIndex:1];
            [enc setBytes:&ap length:sizeof(ap) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(d->seq_len, d->heads, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

            [enc setComputePipelineState:eng->pso_sdpa];
            [enc setBuffer:b_qkv offset:0 atIndex:0];
            [enc setBuffer:b_cu offset:0 atIndex:1];
            [enc setBuffer:b_attn offset:0 atIndex:2];
            [enc setBytes:&ap length:sizeof(ap) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((d->seq_len + 31u) / 32u, d->heads, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            v_encode_gemm(enc, eng, b_attn, prw, prb, b_hidden, nil,
                          d->seq_len, d->hidden, d->hidden, blk->proj_w.dtype, blk->proj_b.dtype, 1u, 3u);

            // norm2 -> fc1 (gelu_tanh) -> fc2 + residual
            v_encode_norm(enc, eng, b_hidden, n2w, n2b, b_norm,
                          d->seq_len, d->hidden, blk->norm2_w.dtype, blk->norm2_b.dtype, d->eps);
            v_encode_gemm(enc, eng, b_norm, f1w, f1b, b_mlp, nil,
                          d->seq_len, d->intermediate, d->hidden, blk->fc1_w.dtype, blk->fc1_b.dtype, 1u, 1u);
            v_encode_gemm(enc, eng, b_mlp, f2w, f2b, b_hidden, nil,
                          d->seq_len, d->hidden, d->intermediate, blk->fc2_w.dtype, blk->fc2_b.dtype, 1u, 3u);
        }

        // 3. PatchMerger: LayerNorm(D) -> view [out_toks, merge_dim] -> fc1 (gelu_erf) -> fc2
        id<MTLBuffer> mnw = v_upload(dev, d->merger_norm_w.ptr, d->merger_norm_w.bytes);
        id<MTLBuffer> mnb = v_upload(dev, d->merger_norm_b.ptr, d->merger_norm_b.bytes);
        id<MTLBuffer> m1w = v_upload(dev, d->merger_fc1_w.ptr, d->merger_fc1_w.bytes);
        id<MTLBuffer> m1b = v_upload(dev, d->merger_fc1_b.ptr, d->merger_fc1_b.bytes);
        id<MTLBuffer> m2w = v_upload(dev, d->merger_fc2_w.ptr, d->merger_fc2_w.bytes);
        id<MTLBuffer> m2b = v_upload(dev, d->merger_fc2_b.ptr, d->merger_fc2_b.bytes);
        if (!mnw || !mnb || !m1w || !m1b || !m2w || !m2b) {
            [enc endEncoding];
            v_report(error, capacity, @"vision merger weight upload failed");
            return false;
        }
        [keep addObject:mnw]; [keep addObject:mnb]; [keep addObject:m1w]; [keep addObject:m1b]; [keep addObject:m2w]; [keep addObject:m2b];

        v_encode_norm(enc, eng, b_hidden, mnw, mnb, b_norm,
                      d->seq_len, d->hidden, d->merger_norm_w.dtype, d->merger_norm_b.dtype, d->eps);
        // b_norm has contiguous [seq_len, D] == [out_toks, merge_dim] because patches are already
        // ordered in spatial-merge blocks [merged_h, merged_w, merge, merge]!
        v_encode_gemm(enc, eng, b_norm, m1w, m1b, b_m1, nil,
                      (uint32_t)out_toks, (uint32_t)merge_dim, (uint32_t)merge_dim,
                      d->merger_fc1_w.dtype, d->merger_fc1_b.dtype, 1u, 2u);
        v_encode_gemm(enc, eng, b_m1, m2w, m2b, b_out, nil,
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
