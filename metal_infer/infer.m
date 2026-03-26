// infer_9b.m — Pure C/Metal inference engine for Qwen3.5-9B (dense model)
//
// Architecture: 32 layers, 4096 hidden, 12288 FFN intermediate
//   Pattern: [linear_attn × 3, full_attn] × 8  (24 GatedDeltaNet + 8 full-attn)
// All weights mmap'd at startup (~4.5GB). No expert streaming.
// Pipeline: CMD1 (attn projections + linear-attn GPU path)
//           CMD2 (o_proj + residual + norm + FFN gate/up + swiglu + down + residual2)
//
// Build: clang -O2 -Wall -fobjc-arc -framework Metal -framework Foundation \
//               -framework Accelerate -DACCELERATE_NEW_LAPACK -lpthread infer_9b.m -o infer_9b

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <Accelerate/Accelerate.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <pthread.h>
#include <netinet/in.h>
#include <arpa/inet.h>
#include <sys/socket.h>
#include <signal.h>
#include <time.h>

// BPE tokenizer (single-header, same as 35B engine)
#define TOKENIZER_IMPL
#include "tokenizer.h"

// ============================================================
// Constants
// ============================================================
#define NUM_LAYERS       32
#define HIDDEN_DIM       4096
#define NUM_ATTN_HEADS   16
#define NUM_KV_HEADS     4
#define HEAD_DIM         256
#define ROTARY_DIM       64    // head_dim * partial_rotary_factor (256 * 0.25)
#define INTERMEDIATE     12288
#define VOCAB_SIZE       248320
#define GROUP_SIZE       64
#define RMS_EPS          1e-6f
#define ROPE_THETA       1e7f

// Linear attention (GatedDeltaNet) params
#define LIN_NUM_K_HEADS  16
#define LIN_NUM_V_HEADS  32
#define LIN_KEY_DIM      128
#define LIN_VALUE_DIM    128
#define LIN_CONV_DIM     8192   // q+k+v projection dim = (k+k+v)*heads = 16*128+16*128+32*128
#define LIN_TOTAL_KEY    2048   // LIN_NUM_K_HEADS * LIN_KEY_DIM
#define LIN_TOTAL_VALUE  4096   // LIN_NUM_V_HEADS * LIN_VALUE_DIM
#define CONV_KERNEL      4

// Full-attention params
#define KV_DIM           1024   // NUM_KV_HEADS * HEAD_DIM
#define Q_DIM            4096   // NUM_ATTN_HEADS * HEAD_DIM (also linear_total_value)
#define Q_PROJ_DIM       8192   // NUM_ATTN_HEADS * HEAD_DIM * 2 (q + q_gate interleaved)

// Layer type: full-attention at indices 3,7,11,15,19,23,27,31
#define FULL_ATTN_INTERVAL 4
#define NUM_LINEAR_LAYERS  24
#define NUM_FULL_LAYERS    8
#define GPU_KV_SEQ         4096  // max KV cache entries on GPU

// Batch output slots used in GPU batch-matvec
#define SLOT_Q_PROJ   0   // q_proj [Q_PROJ_DIM] or qkv [LIN_CONV_DIM]
#define SLOT_K_PROJ   1   // k_proj [KV_DIM]     or z   [LIN_TOTAL_VALUE]
#define SLOT_V_PROJ   2   // v_proj [KV_DIM]     or beta[LIN_NUM_V_HEADS]
#define SLOT_ALPHA    3   // (linear only) alpha [LIN_NUM_V_HEADS]
#define SLOT_GATE     4   // FFN gate_proj [INTERMEDIATE]
#define SLOT_UP       5   // FFN up_proj   [INTERMEDIATE]
#define SLOT_ATTN_OUT 6   // attn output for o_proj input [Q_DIM or LIN_TOTAL_VALUE]
#define NUM_BATCH_SLOTS 7

// ============================================================
// Tiny utilities
// ============================================================
static inline float bf16_to_f32(uint16_t v) {
    uint32_t u = (uint32_t)v << 16;
    float f; memcpy(&f, &u, 4); return f;
}

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
}

// ============================================================
// Tensor manifest (JSON key→{offset,size,shape,dtype})
// ============================================================
typedef struct {
    char   name[128];
    size_t offset;
    size_t size;
    int    shape[4];
    int    ndim;
    int    dtype;   // 0=U32, 1=BF16, 2=F32
} TensorInfo;

#define MAX_TENSORS 4096
static TensorInfo g_tensors[MAX_TENSORS];
static int        g_num_tensors = 0;

// Simple JSON string extractor — no full parser needed
static int json_str_field(const char *json, const char *key, char *out, int cap) {
    char pat[128]; snprintf(pat, sizeof(pat), "\"%s\":", key);
    const char *p = strstr(json, pat);
    if (!p) return 0;
    p += strlen(pat);
    while (*p == ' ') p++;
    if (*p != '"') return 0;
    p++;
    int i = 0;
    while (*p && *p != '"' && i < cap-1) out[i++] = *p++;
    out[i] = 0;
    return 1;
}
static long long json_int_field(const char *json, const char *key, long long def) {
    char pat[128]; snprintf(pat, sizeof(pat), "\"%s\":", key);
    const char *p = strstr(json, pat);
    if (!p) return def;
    p += strlen(pat);
    while (*p == ' ') p++;
    return strtoll(p, NULL, 10);
}

static int parse_shape(const char *s, int *shape, int *ndim) {
    // parse "[a,b,c,d]"
    *ndim = 0;
    while (*s && *s != '[') s++;
    if (!*s) return 0;
    s++;
    while (*s && *s != ']') {
        while (*s == ' ') s++;
        if (*s == ']') break;
        shape[(*ndim)++] = (int)strtol(s, (char **)&s, 10);
        while (*s == ' ' || *s == ',') s++;
    }
    return 1;
}

// Parse manifest JSON produced by extract_weights_9b.py
// Line-by-line fgets parser — no fseek/ftell, no large buffer, cannot infinite-loop.
// JSON structure (indent=2):
//   "tensors": {
//     "name": {
//       "offset": N,
//       "size":   N,
//       "shape":  [ a, b, ... ],
//       "dtype":  "U32|BF16|F32"
//     }, ...
//   }
static int load_manifest(const char *path) {
    FILE *f = fopen(path, "r");
    if (!f) { fprintf(stderr, "Cannot open manifest: %s\n", path); return 0; }

    g_num_tensors = 0;
    char line[512];
    int in_tensors = 0, in_tensor = 0, in_shape = 0;
    TensorInfo cur; memset(&cur, 0, sizeof(cur));

    while (fgets(line, sizeof(line), f) && g_num_tensors < MAX_TENSORS) {
        // Strip trailing whitespace
        int len = (int)strlen(line);
        while (len > 0 && ((unsigned char)line[len-1] <= ' ')) line[--len] = 0;
        if (len == 0) continue;

        if (!in_tensors) {
            // Wait for the "tensors": { line
            if (strstr(line, "\"tensors\"") && strchr(line, '{')) in_tensors = 1;
            continue;
        }

        if (!in_tensor) {
            // Expect: `    "tensor.name": {`
            char *q1 = strchr(line, '"');
            if (!q1) continue;
            char *q2 = strchr(q1 + 1, '"');
            if (!q2) continue;
            if (!strchr(q2 + 1, '{')) continue;   // must end with {
            int nlen = (int)(q2 - q1 - 1);
            if (nlen <= 0 || nlen >= (int)sizeof(cur.name)) continue;
            memset(&cur, 0, sizeof(cur));
            memcpy(cur.name, q1 + 1, nlen);
            in_tensor = 1;
            in_shape  = 0;
        } else {
            // Inside a tensor's value object
            if (strchr(line, '}')) {
                // Closing brace — commit tensor
                if (cur.name[0] && g_num_tensors < MAX_TENSORS)
                    g_tensors[g_num_tensors++] = cur;
                in_tensor = 0;
                in_shape  = 0;
            } else if (in_shape) {
                const char *p = line; while (*p == ' ' || *p == '\t') p++;
                if (*p == ']') {
                    in_shape = 0;
                } else if (*p >= '0' && *p <= '9') {
                    if (cur.ndim < 4)
                        cur.shape[cur.ndim++] = (int)strtol(p, NULL, 10);
                }
            } else if (strstr(line, "\"offset\"")) {
                const char *p = strchr(line, ':');
                if (p) cur.offset = (size_t)strtoull(p + 1, NULL, 10);
            } else if (strstr(line, "\"size\"")) {
                const char *p = strchr(line, ':');
                if (p) cur.size = (size_t)strtoull(p + 1, NULL, 10);
            } else if (strstr(line, "\"dtype\"")) {
                char dt[16] = {0};
                const char *p = strchr(line, ':');
                if (p) { p++; while (*p == ' ') p++; if (*p == '"') p++; }
                if (p) { int i = 0; while (*p && *p != '"' && i < 15) dt[i++] = *p++; }
                if      (strstr(dt, "U32"))  cur.dtype = 0;
                else if (strstr(dt, "BF16")) cur.dtype = 1;
                else if (strstr(dt, "F32"))  cur.dtype = 2;
                else                          cur.dtype = 2;
            } else if (strstr(line, "\"shape\"")) {
                const char *bs = strchr(line, '[');
                const char *be = bs ? strchr(bs, ']') : NULL;
                if (bs && be) {
                    parse_shape(bs, cur.shape, &cur.ndim);  // single-line shape
                } else if (bs) {
                    cur.ndim = 0;
                    in_shape = 1;
                }
            }
        }
    }

    fclose(f);
    return 1;
}

// Lookup a tensor by name; returns NULL if not found
static TensorInfo *get_tensor_info(const char *name) {
    for (int i = 0; i < g_num_tensors; i++)
        if (strcmp(g_tensors[i].name, name) == 0)
            return &g_tensors[i];
    return NULL;
}

// ============================================================
// Weight file (mmap)
// ============================================================
typedef struct {
    void   *data;
    size_t  size;
    int     fd;
} WeightFile;

static WeightFile *open_weights(const char *path) {
    WeightFile *wf = calloc(1, sizeof(WeightFile));
    wf->fd = open(path, O_RDONLY);
    if (wf->fd < 0) { perror(path); free(wf); return NULL; }
    struct stat st; fstat(wf->fd, &st);
    wf->size = st.st_size;
    wf->data = mmap(NULL, wf->size, PROT_READ, MAP_PRIVATE, wf->fd, 0);
    if (wf->data == MAP_FAILED) { perror("mmap"); close(wf->fd); free(wf); return NULL; }
    fprintf(stderr, "[weights] Mapped %.1f GB from %s\n", wf->size / 1e9, path);
    return wf;
}

// Get raw pointer to tensor data; returns NULL if not found
static void *get_tensor_ptr(WeightFile *wf, const char *name) {
    TensorInfo *ti = get_tensor_info(name);
    if (!ti) return NULL;
    return (char *)wf->data + ti->offset;
}

// ============================================================
// Metal context — pipelines + all GPU buffers
// ============================================================
typedef struct {
    id<MTLDevice>       device;
    id<MTLCommandQueue> queue;

    // Compute pipelines (kernel functions from shaders.metal)
    id<MTLComputePipelineState> matvec_v3;       // dequant_matvec_4bit_v3  (in_dim<=4096)
    id<MTLComputePipelineState> matvec_fast;     // dequant_matvec_4bit_fast (in_dim>4096)
    id<MTLComputePipelineState> residual_add;    // residual_add
    id<MTLComputePipelineState> rms_norm_sum;    // rms_norm_sum_sq
    id<MTLComputePipelineState> rms_norm_apply;  // rms_norm_apply_bf16
    id<MTLComputePipelineState> swiglu;          // swiglu_fused
    id<MTLComputePipelineState> delta_net_step;  // gated_delta_net_step
    id<MTLComputePipelineState> conv1d_step;     // conv1d_step
    id<MTLComputePipelineState> rms_norm_qk;     // rms_norm_qk (linear-attn Q/K norm)
    id<MTLComputePipelineState> decay_beta;      // compute_decay_beta
    id<MTLComputePipelineState> gated_rms_norm;  // gated_rms_norm
    id<MTLComputePipelineState> attn_scores;     // attn_scores_batched
    id<MTLComputePipelineState> attn_softmax;    // attn_softmax_batched
    id<MTLComputePipelineState> attn_values;     // attn_values_batched
    id<MTLComputePipelineState> sigmoid_gate;    // sigmoid_gate

    // Weights as Metal shared buffer (wraps mmap'd data — zero copy)
    id<MTLBuffer> wf_buf;

    // Per-layer working buffers
    id<MTLBuffer> buf_input;      // [HIDDEN_DIM] normed hidden state input for matvec
    id<MTLBuffer> buf_residual;   // [HIDDEN_DIM] saved residual (pre-attention)
    id<MTLBuffer> buf_h_mid;      // [HIDDEN_DIM] post-attention residual (= residual + o_proj)
    id<MTLBuffer> buf_output;     // [INTERMEDIATE] general output (o_proj / FFN down)
    id<MTLBuffer> buf_sum_sq;     // [4] float — RMS norm scalar

    // Projection output slots (batch matvec writes here)
    id<MTLBuffer> batch_out[NUM_BATCH_SLOTS];

    // Linear attention internal buffers
    id<MTLBuffer> buf_conv_output;                          // [LIN_CONV_DIM] after conv1d
    id<MTLBuffer> buf_delta_g_decay;                        // [LIN_NUM_V_HEADS]
    id<MTLBuffer> buf_delta_beta;                           // [LIN_NUM_V_HEADS]
    id<MTLBuffer> buf_delta_output;                         // [LIN_TOTAL_VALUE]
    id<MTLBuffer> buf_conv_state[NUM_LINEAR_LAYERS];        // [LIN_CONV_DIM*(CONV_KERNEL-1)]
    id<MTLBuffer> buf_delta_state[NUM_LINEAR_LAYERS];       // [LIN_NUM_V_HEADS*LIN_KEY_DIM^2]

    // Full attention GPU buffers
    id<MTLBuffer> buf_attn_q;         // [Q_DIM]
    id<MTLBuffer> buf_attn_gate;      // [Q_DIM]
    id<MTLBuffer> buf_attn_scores;    // [NUM_ATTN_HEADS * GPU_KV_SEQ]
    id<MTLBuffer> buf_attn_out;       // [Q_DIM]
    id<MTLBuffer> buf_kv_k[NUM_FULL_LAYERS];  // [GPU_KV_SEQ * KV_DIM]
    id<MTLBuffer> buf_kv_v[NUM_FULL_LAYERS];  // [GPU_KV_SEQ * KV_DIM]

    // FFN buffers
    id<MTLBuffer> buf_ffn_act;   // [INTERMEDIATE] swiglu output (alias batch_out[SLOT_GATE])
    // down_proj output goes into buf_output, then residual_add into buf_input
} MetalCtx;

static MetalCtx *g_metal = NULL;

// ============================================================
// Shaders source (read from shaders.metal at runtime)
// ============================================================
static NSString *load_shader_source(const char *shader_path) {
    NSString *path = [NSString stringWithUTF8String:shader_path];
    NSError *err = nil;
    NSString *src = [NSString stringWithContentsOfFile:path encoding:NSUTF8StringEncoding error:&err];
    if (!src) { fprintf(stderr, "Cannot read %s: %s\n", shader_path, [[err localizedDescription] UTF8String]); }
    return src;
}

static id<MTLComputePipelineState> make_pipe(id<MTLDevice> dev, id<MTLLibrary> lib, NSString *fn) {
    NSError *err = nil;
    id<MTLFunction> func = [lib newFunctionWithName:fn];
    if (!func) { fprintf(stderr, "Kernel not found: %s\n", [fn UTF8String]); return nil; }
    id<MTLComputePipelineState> ps = [dev newComputePipelineStateWithFunction:func error:&err];
    if (!ps) fprintf(stderr, "Pipeline error for %s: %s\n", [fn UTF8String], [[err localizedDescription] UTF8String]);
    return ps;
}

static id<MTLBuffer> new_buf(id<MTLDevice> dev, size_t bytes) {
    return [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
}

static MetalCtx *init_metal(WeightFile *wf, const char *shader_path) {
    MetalCtx *ctx = (MetalCtx *)calloc(1, sizeof(MetalCtx));
    ctx->device = MTLCreateSystemDefaultDevice();
    if (!ctx->device) { fprintf(stderr, "No Metal device\n"); free(ctx); return NULL; }
    ctx->queue = [ctx->device newCommandQueue];

    NSString *src = load_shader_source(shader_path);
    if (!src) { free(ctx); return NULL; }
    MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
    NSError *err = nil;
    id<MTLLibrary> lib = [ctx->device newLibraryWithSource:src options:opts error:&err];
    if (!lib) {
        fprintf(stderr, "Shader compile error: %s\n", [[err localizedDescription] UTF8String]);
        free(ctx); return NULL;
    }

    #define MP(name) make_pipe(ctx->device, lib, @#name)
    ctx->matvec_v3      = MP(dequant_matvec_4bit_v3);
    ctx->matvec_fast    = MP(dequant_matvec_4bit_fast);
    ctx->residual_add   = MP(residual_add);
    ctx->rms_norm_sum   = MP(rms_norm_sum_sq);
    ctx->rms_norm_apply = MP(rms_norm_apply_bf16);
    ctx->swiglu         = MP(swiglu_fused);
    ctx->delta_net_step = MP(gated_delta_net_step);
    ctx->conv1d_step    = MP(conv1d_step);
    ctx->rms_norm_qk    = MP(rms_norm_qk);
    ctx->decay_beta     = MP(compute_decay_beta);
    ctx->gated_rms_norm = MP(gated_rms_norm);
    ctx->attn_scores    = MP(attn_scores_batched);
    ctx->attn_softmax   = MP(attn_softmax_batched);
    ctx->attn_values    = MP(attn_values_batched);
    ctx->sigmoid_gate   = MP(sigmoid_gate);
    #undef MP

    if (!ctx->matvec_v3 || !ctx->matvec_fast || !ctx->swiglu || !ctx->delta_net_step) {
        fprintf(stderr, "Critical kernels missing\n"); free(ctx); return NULL;
    }

    // Wrap mmap'd weights as Metal shared buffer (zero-copy)
    ctx->wf_buf = [ctx->device newBufferWithBytesNoCopy:wf->data
                                                 length:wf->size
                                                options:MTLResourceStorageModeShared
                                            deallocator:nil];
    if (!ctx->wf_buf) { fprintf(stderr, "Cannot create wf_buf\n"); free(ctx); return NULL; }

    // Working buffers
    ctx->buf_input    = new_buf(ctx->device, HIDDEN_DIM    * sizeof(float));
    ctx->buf_residual = new_buf(ctx->device, HIDDEN_DIM    * sizeof(float));
    ctx->buf_h_mid    = new_buf(ctx->device, HIDDEN_DIM    * sizeof(float));
    ctx->buf_output   = new_buf(ctx->device, INTERMEDIATE  * sizeof(float));
    ctx->buf_sum_sq   = new_buf(ctx->device, 16);  // 1 float, padded

    // Batch output slots — sized for largest possible output
    size_t slot_sizes[NUM_BATCH_SLOTS] = {
        Q_PROJ_DIM    * sizeof(float),   // SLOT_Q_PROJ: max(Q_PROJ_DIM, LIN_CONV_DIM) = 8192
        LIN_TOTAL_VALUE * sizeof(float), // SLOT_K_PROJ: max(KV_DIM, LIN_TOTAL_VALUE) = 4096
        KV_DIM        * sizeof(float),   // SLOT_V_PROJ: max(KV_DIM, LIN_NUM_V_HEADS) = 1024
        LIN_NUM_V_HEADS * sizeof(float) * 4, // SLOT_ALPHA: 32 (pad)
        INTERMEDIATE  * sizeof(float),   // SLOT_GATE: 12288
        INTERMEDIATE  * sizeof(float),   // SLOT_UP: 12288
        LIN_TOTAL_VALUE * sizeof(float), // SLOT_ATTN_OUT: 4096
    };
    for (int i = 0; i < NUM_BATCH_SLOTS; i++)
        ctx->batch_out[i] = new_buf(ctx->device, slot_sizes[i]);

    // Linear attention state buffers (one per linear layer)
    size_t conv_state_sz  = (size_t)(CONV_KERNEL - 1) * LIN_CONV_DIM * sizeof(float);
    size_t delta_state_sz = (size_t)LIN_NUM_V_HEADS * LIN_KEY_DIM * LIN_KEY_DIM * sizeof(float);
    for (int i = 0; i < NUM_LINEAR_LAYERS; i++) {
        ctx->buf_conv_state[i]  = new_buf(ctx->device, conv_state_sz);
        ctx->buf_delta_state[i] = new_buf(ctx->device, delta_state_sz);
        memset([ctx->buf_conv_state[i]  contents], 0, conv_state_sz);
        memset([ctx->buf_delta_state[i] contents], 0, delta_state_sz);
    }

    ctx->buf_conv_output   = new_buf(ctx->device, LIN_CONV_DIM    * sizeof(float));
    ctx->buf_delta_g_decay = new_buf(ctx->device, LIN_NUM_V_HEADS * sizeof(float));
    ctx->buf_delta_beta    = new_buf(ctx->device, LIN_NUM_V_HEADS * sizeof(float));
    ctx->buf_delta_output  = new_buf(ctx->device, LIN_TOTAL_VALUE * sizeof(float));

    // Full attention GPU buffers
    ctx->buf_attn_q      = new_buf(ctx->device, Q_DIM * sizeof(float));
    ctx->buf_attn_gate   = new_buf(ctx->device, Q_DIM * sizeof(float));
    ctx->buf_attn_scores = new_buf(ctx->device, (size_t)NUM_ATTN_HEADS * GPU_KV_SEQ * sizeof(float));
    ctx->buf_attn_out    = new_buf(ctx->device, Q_DIM * sizeof(float));
    for (int i = 0; i < NUM_FULL_LAYERS; i++) {
        ctx->buf_kv_k[i] = new_buf(ctx->device, (size_t)GPU_KV_SEQ * KV_DIM * sizeof(float));
        ctx->buf_kv_v[i] = new_buf(ctx->device, (size_t)GPU_KV_SEQ * KV_DIM * sizeof(float));
        memset([ctx->buf_kv_k[i] contents], 0, (size_t)GPU_KV_SEQ * KV_DIM * sizeof(float));
        memset([ctx->buf_kv_v[i] contents], 0, (size_t)GPU_KV_SEQ * KV_DIM * sizeof(float));
    }

    // FFN activation buffer — SEPARATE from SLOT_GATE to avoid read-write conflict in swiglu
    ctx->buf_ffn_act = new_buf(ctx->device, INTERMEDIATE * sizeof(float));

    fprintf(stderr, "[metal] Device: %s\n", [[ctx->device name] UTF8String]);
    return ctx;
}

// ============================================================
// Reset Metal state (new conversation)
// ============================================================
static void reset_metal_state(MetalCtx *ctx) {
    size_t conv_state_sz  = (size_t)(CONV_KERNEL - 1) * LIN_CONV_DIM * sizeof(float);
    size_t delta_state_sz = (size_t)LIN_NUM_V_HEADS * LIN_KEY_DIM * LIN_KEY_DIM * sizeof(float);
    for (int i = 0; i < NUM_LINEAR_LAYERS; i++) {
        memset([ctx->buf_conv_state[i]  contents], 0, conv_state_sz);
        memset([ctx->buf_delta_state[i] contents], 0, delta_state_sz);
    }
    for (int i = 0; i < NUM_FULL_LAYERS; i++) {
        memset([ctx->buf_kv_k[i] contents], 0, (size_t)GPU_KV_SEQ * KV_DIM * sizeof(float));
        memset([ctx->buf_kv_v[i] contents], 0, (size_t)GPU_KV_SEQ * KV_DIM * sizeof(float));
    }
}

// ============================================================
// KV cache (CPU side, for full-attention layers)
// ============================================================
typedef struct {
    float *k_cache;  // [GPU_KV_SEQ × KV_DIM]
    float *v_cache;  // [GPU_KV_SEQ × KV_DIM]
    int    len;
} KVCache;

static KVCache *new_kv_cache(void) {
    KVCache *kv = calloc(1, sizeof(KVCache));
    kv->k_cache = calloc(GPU_KV_SEQ * KV_DIM, sizeof(float));
    kv->v_cache = calloc(GPU_KV_SEQ * KV_DIM, sizeof(float));
    return kv;
}

// ============================================================
// CPU math helpers
// ============================================================
static void cpu_rms_norm(const float *x, const uint16_t *w, float *out, int dim, float eps) {
    float ss = 0.0f;
    for (int i = 0; i < dim; i++) ss += x[i] * x[i];
    float inv = 1.0f / sqrtf(ss / dim + eps);
    for (int i = 0; i < dim; i++) out[i] = x[i] * inv * bf16_to_f32(w[i]);
}

static void cpu_softmax(float *x, int n) {
    float mx = x[0]; for (int i=1;i<n;i++) if(x[i]>mx) mx=x[i];
    float s = 0.0f; for (int i=0;i<n;i++) { x[i]=expf(x[i]-mx); s+=x[i]; }
    for (int i=0;i<n;i++) x[i] /= s;
}

static int cpu_argmax(const float *x, int n) {
    int idx=0; for (int i=1;i<n;i++) if(x[i]>x[idx]) idx=i; return idx;
}

// RoPE: apply rotary position embedding to Q and K
// partial_rotary_factor=0.25 → only first ROTARY_DIM dims rotated per head
static void apply_rope(float *q, float *k, int pos,
                        int nq, int nk, int head_dim, int rot_dim) {
    // Q
    for (int h = 0; h < nq; h++) {
        float *qh = q + h * head_dim;
        for (int i = 0; i < rot_dim/2; i++) {
            float freq = 1.0f / powf(ROPE_THETA, (float)(2*i) / rot_dim);
            float theta = pos * freq;
            float cos_t = cosf(theta), sin_t = sinf(theta);
            float q0 = qh[i], q1 = qh[i + rot_dim/2];
            qh[i]           = q0 * cos_t - q1 * sin_t;
            qh[i + rot_dim/2] = q0 * sin_t + q1 * cos_t;
        }
    }
    // K
    for (int h = 0; h < nk; h++) {
        float *kh = k + h * head_dim;
        for (int i = 0; i < rot_dim/2; i++) {
            float freq = 1.0f / powf(ROPE_THETA, (float)(2*i) / rot_dim);
            float theta = pos * freq;
            float cos_t = cosf(theta), sin_t = sinf(theta);
            float k0 = kh[i], k1 = kh[i + rot_dim/2];
            kh[i]           = k0 * cos_t - k1 * sin_t;
            kh[i + rot_dim/2] = k0 * sin_t + k1 * cos_t;
        }
    }
}

// CPU dequant 4-bit matvec: y = W_dequant × x
// W: [out_dim, in_dim/8] U32, scales/biases: [out_dim, in_dim/group_size] BF16
static void cpu_dequant_matvec(
    const uint32_t *W, const uint16_t *scales, const uint16_t *biases,
    const float *x, float *y, int out_dim, int in_dim, int gs)
{
    int packed_per_row = in_dim / 8;
    int groups_per_row = in_dim / gs;
    int packed_per_group = gs / 8;
    for (int r = 0; r < out_dim; r++) {
        float acc = 0.0f;
        const uint32_t *wr = W + (size_t)r * packed_per_row;
        const uint16_t *sr = scales + r * groups_per_row;
        const uint16_t *br = biases + r * groups_per_row;
        for (int g = 0; g < groups_per_row; g++) {
            float sc = bf16_to_f32(sr[g]), bi = bf16_to_f32(br[g]);
            int base = g * gs;
            for (int p = 0; p < packed_per_group; p++) {
                uint32_t packed = wr[g * packed_per_group + p];
                for (int n = 0; n < 8; n++) {
                    float val = (float)((packed >> (n*4)) & 0xF) * sc + bi;
                    acc += val * x[base + p*8 + n];
                }
            }
        }
        y[r] = acc;
    }
}

// ============================================================
// GPU helpers: encode a single matvec into a command buffer
// Reads from buf_input (or a custom input buffer), writes to a batch_out slot.
// ============================================================
typedef struct {
    uint32_t *W; uint16_t *scales, *biases;
    float    *out_cpu;
    uint32_t  out_dim, in_dim, group_size, batch_slot;
} BatchSpec;

static void gpu_encode_matvec(
    MetalCtx *ctx, id<MTLCommandBuffer> cmd,
    const void *W, const void *scales, const void *biases,
    id<MTLBuffer> in_buf, id<MTLBuffer> out_buf,
    uint32_t out_dim, uint32_t in_dim, uint32_t gs)
{
    NSUInteger w_off = (NSUInteger)((const char *)W      - (const char *)[ctx->wf_buf contents]);
    NSUInteger s_off = (NSUInteger)((const char *)scales - (const char *)[ctx->wf_buf contents]);
    NSUInteger b_off = (NSUInteger)((const char *)biases - (const char *)[ctx->wf_buf contents]);

    int use_v3 = (in_dim <= 4096);
    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
    [enc setComputePipelineState: use_v3 ? ctx->matvec_v3 : ctx->matvec_fast];
    [enc setBuffer:ctx->wf_buf offset:w_off atIndex:0];
    [enc setBuffer:ctx->wf_buf offset:s_off atIndex:1];
    [enc setBuffer:ctx->wf_buf offset:b_off atIndex:2];
    [enc setBuffer:in_buf      offset:0     atIndex:3];
    [enc setBuffer:out_buf     offset:0     atIndex:4];
    [enc setBytes:&out_dim  length:4 atIndex:5];
    [enc setBytes:&in_dim   length:4 atIndex:6];
    [enc setBytes:&gs       length:4 atIndex:7];
    if (use_v3) {
        uint32_t ntg = (out_dim + 15) / 16;
        [enc dispatchThreadgroups:MTLSizeMake(ntg,1,1) threadsPerThreadgroup:MTLSizeMake(512,1,1)];
    } else {
        [enc dispatchThreadgroups:MTLSizeMake(out_dim,1,1) threadsPerThreadgroup:MTLSizeMake(64,1,1)];
    }
    [enc endEncoding];
}

// Batch variant: encode multiple matvecs from buf_input into batch_out[slot]
static void gpu_encode_batch(MetalCtx *ctx, id<MTLCommandBuffer> cmd,
                              BatchSpec *specs, int n) {
    for (int i = 0; i < n; i++) {
        BatchSpec *s = &specs[i];
        gpu_encode_matvec(ctx, cmd,
            s->W, s->scales, s->biases,
            ctx->buf_input, ctx->batch_out[s->batch_slot],
            s->out_dim, s->in_dim, s->group_size);
    }
}
static void flush_batch(MetalCtx *ctx, BatchSpec *specs, int n) {
    for (int i = 0; i < n; i++)
        if (specs[i].out_cpu)
            memcpy(specs[i].out_cpu, [ctx->batch_out[specs[i].batch_slot] contents],
                   specs[i].out_dim * sizeof(float));
}

// ============================================================
// Per-layer weight cache (pointers into mmap'd file)
// ============================================================
typedef struct {
    // Layer norms
    uint16_t *input_norm_w;      // model.layers.N.input_layernorm.weight
    uint16_t *post_attn_norm_w;  // model.layers.N.post_attention_layernorm.weight

    // Full-attention weights
    uint32_t *q_w,  *k_w,  *v_w,  *o_w;
    uint16_t *q_s,  *q_b,  *k_s,  *k_b,  *v_s,  *v_b,  *o_s,  *o_b;
    uint16_t *q_norm_w, *k_norm_w;

    // Linear-attention weights
    uint32_t *qkv_w, *z_w, *b_w, *a_w, *out_w;
    uint16_t *qkv_s, *qkv_b, *z_s, *z_b, *b_s, *b_b, *a_s, *a_b;
    uint16_t *out_s, *out_b;
    uint16_t *conv1d_w;       // conv1d filter (BF16)
    float    *A_log;           // decay (F32)
    uint16_t *dt_bias;         // dt bias (BF16)
    uint16_t *inner_norm_w;    // gated_rms_norm weight (BF16)

    // Dense FFN weights
    uint32_t *gate_w, *up_w, *down_w;
    uint16_t *gate_s, *gate_b, *up_s, *up_b, *down_s, *down_b;
} LayerCache;

static LayerCache g_layer_cache[NUM_LAYERS];
static int        g_cache_built = 0;

static void build_layer_cache(WeightFile *wf) {
    if (g_cache_built) return;
    char name[128];
    for (int i = 0; i < NUM_LAYERS; i++) {
        LayerCache *lc = &g_layer_cache[i];
        #define GP(field, fmt, ...) \
            snprintf(name, sizeof(name), fmt, ##__VA_ARGS__); \
            lc->field = get_tensor_ptr(wf, name);
        // Layer norms
        GP(input_norm_w,     "model.layers.%d.input_layernorm.weight", i)
        GP(post_attn_norm_w, "model.layers.%d.post_attention_layernorm.weight", i)
        // Check if full-attention layer
        int is_full = ((i + 1) % FULL_ATTN_INTERVAL == 0);
        if (is_full) {
            GP(q_w, "model.layers.%d.self_attn.q_proj.weight", i)
            GP(q_s, "model.layers.%d.self_attn.q_proj.scales", i)
            GP(q_b, "model.layers.%d.self_attn.q_proj.biases", i)
            GP(k_w, "model.layers.%d.self_attn.k_proj.weight", i)
            GP(k_s, "model.layers.%d.self_attn.k_proj.scales", i)
            GP(k_b, "model.layers.%d.self_attn.k_proj.biases", i)
            GP(v_w, "model.layers.%d.self_attn.v_proj.weight", i)
            GP(v_s, "model.layers.%d.self_attn.v_proj.scales", i)
            GP(v_b, "model.layers.%d.self_attn.v_proj.biases", i)
            GP(o_w, "model.layers.%d.self_attn.o_proj.weight", i)
            GP(o_s, "model.layers.%d.self_attn.o_proj.scales", i)
            GP(o_b, "model.layers.%d.self_attn.o_proj.biases", i)
            GP(q_norm_w, "model.layers.%d.self_attn.q_norm.weight", i)
            GP(k_norm_w, "model.layers.%d.self_attn.k_norm.weight", i)
        } else {
            GP(qkv_w, "model.layers.%d.linear_attn.in_proj_qkv.weight", i)
            GP(qkv_s, "model.layers.%d.linear_attn.in_proj_qkv.scales", i)
            GP(qkv_b, "model.layers.%d.linear_attn.in_proj_qkv.biases", i)
            GP(z_w,   "model.layers.%d.linear_attn.in_proj_z.weight",   i)
            GP(z_s,   "model.layers.%d.linear_attn.in_proj_z.scales",   i)
            GP(z_b,   "model.layers.%d.linear_attn.in_proj_z.biases",   i)
            GP(b_w,   "model.layers.%d.linear_attn.in_proj_b.weight",   i)
            GP(b_s,   "model.layers.%d.linear_attn.in_proj_b.scales",   i)
            GP(b_b,   "model.layers.%d.linear_attn.in_proj_b.biases",   i)
            GP(a_w,   "model.layers.%d.linear_attn.in_proj_a.weight",   i)
            GP(a_s,   "model.layers.%d.linear_attn.in_proj_a.scales",   i)
            GP(a_b,   "model.layers.%d.linear_attn.in_proj_a.biases",   i)
            GP(out_w, "model.layers.%d.linear_attn.out_proj.weight",    i)
            GP(out_s, "model.layers.%d.linear_attn.out_proj.scales",    i)
            GP(out_b, "model.layers.%d.linear_attn.out_proj.biases",    i)
            GP(conv1d_w,    "model.layers.%d.linear_attn.conv1d.weight",     i)
            GP(A_log,       "model.layers.%d.linear_attn.A_log",             i)
            GP(dt_bias,     "model.layers.%d.linear_attn.dt_bias",           i)
            GP(inner_norm_w,"model.layers.%d.linear_attn.norm.weight", i)
        }
        // Dense FFN (all layers)
        GP(gate_w, "model.layers.%d.mlp.gate_proj.weight", i)
        GP(gate_s, "model.layers.%d.mlp.gate_proj.scales", i)
        GP(gate_b, "model.layers.%d.mlp.gate_proj.biases", i)
        GP(up_w,   "model.layers.%d.mlp.up_proj.weight",   i)
        GP(up_s,   "model.layers.%d.mlp.up_proj.scales",   i)
        GP(up_b,   "model.layers.%d.mlp.up_proj.biases",   i)
        GP(down_w, "model.layers.%d.mlp.down_proj.weight", i)
        GP(down_s, "model.layers.%d.mlp.down_proj.scales", i)
        GP(down_b, "model.layers.%d.mlp.down_proj.biases", i)
        #undef GP
    }
    g_cache_built = 1;
}

// ============================================================
// Layer-index helpers
// ============================================================
// full-attn layers: 3,7,11,... → linear index among full layers
static int full_attn_index(int layer) {
    // count how many full layers before this one
    int cnt = 0;
    for (int i = 0; i < layer; i++)
        if ((i+1) % FULL_ATTN_INTERVAL == 0) cnt++;
    return cnt;
}
// linear-attn layers → linear index among linear layers
static int linear_attn_index(int layer) {
    int cnt = 0;
    for (int i = 0; i < layer; i++)
        if ((i+1) % FULL_ATTN_INTERVAL != 0) cnt++;
    return cnt;
}

// Pre-computed lookup tables (built once in main)
static int g_is_full[NUM_LAYERS];
static int g_full_idx[NUM_LAYERS];
static int g_lin_idx[NUM_LAYERS];

static void build_layer_maps(void) {
    for (int i = 0; i < NUM_LAYERS; i++) {
        g_is_full[i]  = ((i+1) % FULL_ATTN_INTERVAL == 0);
        g_full_idx[i] = g_is_full[i] ? full_attn_index(i) : -1;
        g_lin_idx[i]  = g_is_full[i] ? -1 : linear_attn_index(i);
    }
}

// ============================================================
// Globals for generation
// ============================================================
static WeightFile *g_wf     = NULL;
static KVCache   *g_kv[NUM_LAYERS];  // full-attn layers only

// Think-mode globals
static int g_think_budget = 0;   // 0 = no budget
static int g_show_think   = 0;

// ============================================================
// Embed lookup (4-bit quantized vocab embedding)
// ============================================================
static void embed_lookup(int token_id, float *out) {
    static uint32_t *W=NULL; static uint16_t *S=NULL, *B=NULL;
    static int       packed_cols=0, num_groups=0;
    if (!W) {
        W = get_tensor_ptr(g_wf, "model.embed_tokens.weight");
        S = get_tensor_ptr(g_wf, "model.embed_tokens.scales");
        B = get_tensor_ptr(g_wf, "model.embed_tokens.biases");
        TensorInfo *wi = get_tensor_info("model.embed_tokens.weight");
        TensorInfo *si = get_tensor_info("model.embed_tokens.scales");
        if (wi) packed_cols = wi->shape[1];  // HIDDEN_DIM/8 = 512
        if (si) num_groups  = si->shape[1];  // HIDDEN_DIM/GROUP_SIZE = 64
    }
    if (!W) { memset(out, 0, HIDDEN_DIM * sizeof(float)); return; }
    int gs = HIDDEN_DIM / num_groups, ppg = gs / 8;
    const uint32_t *wr = W + (size_t)token_id * packed_cols;
    const uint16_t *sr = S + (size_t)token_id * num_groups;
    const uint16_t *br = B + (size_t)token_id * num_groups;
    for (int g = 0; g < num_groups; g++) {
        float sc = bf16_to_f32(sr[g]), bi = bf16_to_f32(br[g]);
        for (int p = 0; p < ppg; p++) {
            uint32_t pk = wr[g * ppg + p];
            int base = g * gs + p * 8;
            for (int n = 0; n < 8; n++)
                out[base + n] = (float)((pk >> (n*4)) & 0xF) * sc + bi;
        }
    }
}

// ============================================================
// LM head (logits projection, GPU-accelerated)
// ============================================================
static void lm_head_forward(const float *hidden, float *logits) {
    static uint32_t *W=NULL; static uint16_t *S=NULL, *B=NULL;
    if (!W) {
        // Try lm_head first, fall back to tied embed_tokens
        W = get_tensor_ptr(g_wf, "lm_head.weight");
        S = get_tensor_ptr(g_wf, "lm_head.scales");
        B = get_tensor_ptr(g_wf, "lm_head.biases");
        if (!W) {
            W = get_tensor_ptr(g_wf, "model.embed_tokens.weight");
            S = get_tensor_ptr(g_wf, "model.embed_tokens.scales");
            B = get_tensor_ptr(g_wf, "model.embed_tokens.biases");
        }
    }
    if (!W || !g_metal) { memset(logits, 0, VOCAB_SIZE * sizeof(float)); return; }

    // Upload hidden to buf_input, run GPU matvec → buf_output (not large enough for vocab)
    // For vocab_size=248320 we need a big output buffer — allocate once
    static id<MTLBuffer> buf_logits = nil;
    if (!buf_logits)
        buf_logits = [g_metal->device newBufferWithLength:(size_t)VOCAB_SIZE * sizeof(float)
                                                  options:MTLResourceStorageModeShared];

    memcpy([g_metal->buf_input contents], hidden, HIDDEN_DIM * sizeof(float));
    id<MTLCommandBuffer> cmd = [g_metal->queue commandBufferWithUnretainedReferences];
    gpu_encode_matvec(g_metal, cmd, W, S, B,
                      g_metal->buf_input, buf_logits,
                      VOCAB_SIZE, HIDDEN_DIM, GROUP_SIZE);
    [cmd commit]; [cmd waitUntilCompleted];
    memcpy(logits, [buf_logits contents], VOCAB_SIZE * sizeof(float));
}

// ============================================================
// layer_forward_9b — core per-token per-layer computation
//
// Pipeline:
//   CMD1: attention projections (batch matvec) + GatedDeltaNet (linear layers)
//   wait CMD1
//   CPU: full attention (short seq) or prep GPU attention (long seq)
//   CMD2 (fused): [GPU attn] + o_proj + residual + norm + gate+up matvec
//                 + swiglu + down_proj + residual2
//   wait CMD2
//   out: hidden updated in place
// ============================================================
static void layer_forward_9b(int layer, float *hidden, int pos) {
    if (!g_cache_built) build_layer_cache(g_wf);
    LayerCache *lc = &g_layer_cache[layer];
    int is_full   = g_is_full[layer];
    int fa_idx    = g_full_idx[layer];
    int la_idx    = g_lin_idx[layer];

    // ---- 1. Save residual, compute input norm, upload to GPU ----
    static float residual[HIDDEN_DIM];
    static float normed[HIDDEN_DIM];
    memcpy(residual, hidden, HIDDEN_DIM * sizeof(float));
    if (lc->input_norm_w)
        cpu_rms_norm(hidden, lc->input_norm_w, normed, HIDDEN_DIM, RMS_EPS);
    else
        memcpy(normed, hidden, HIDDEN_DIM * sizeof(float));
    memcpy([g_metal->buf_input contents], normed, HIDDEN_DIM * sizeof(float));

    // ---- 2. CMD1: attention projections + optional GatedDeltaNet ----
    id<MTLCommandBuffer> cmd1 = [g_metal->queue commandBufferWithUnretainedReferences];

    int gpu_linear = 0;   // set to 1 if linear attn done fully on GPU in CMD1

    if (is_full) {
        // Q/K/V projections (q_proj outputs Q_PROJ_DIM=8192 = q+q_gate interleaved)
        if (lc->q_w && lc->k_w && lc->v_w) {
            gpu_encode_matvec(g_metal, cmd1, lc->q_w, lc->q_s, lc->q_b,
                              g_metal->buf_input, g_metal->batch_out[SLOT_Q_PROJ],
                              Q_PROJ_DIM, HIDDEN_DIM, GROUP_SIZE);
            gpu_encode_matvec(g_metal, cmd1, lc->k_w, lc->k_s, lc->k_b,
                              g_metal->buf_input, g_metal->batch_out[SLOT_K_PROJ],
                              KV_DIM, HIDDEN_DIM, GROUP_SIZE);
            gpu_encode_matvec(g_metal, cmd1, lc->v_w, lc->v_s, lc->v_b,
                              g_metal->buf_input, g_metal->batch_out[SLOT_V_PROJ],
                              KV_DIM, HIDDEN_DIM, GROUP_SIZE);
        }
    } else {
        // Linear attention: qkv/z/beta/alpha projections
        if (lc->qkv_w && lc->z_w && lc->b_w && lc->a_w) {
            gpu_encode_matvec(g_metal, cmd1, lc->qkv_w, lc->qkv_s, lc->qkv_b,
                              g_metal->buf_input, g_metal->batch_out[SLOT_Q_PROJ],
                              LIN_CONV_DIM, HIDDEN_DIM, GROUP_SIZE);
            gpu_encode_matvec(g_metal, cmd1, lc->z_w, lc->z_s, lc->z_b,
                              g_metal->buf_input, g_metal->batch_out[SLOT_K_PROJ],
                              LIN_TOTAL_VALUE, HIDDEN_DIM, GROUP_SIZE);
            gpu_encode_matvec(g_metal, cmd1, lc->b_w, lc->b_s, lc->b_b,
                              g_metal->buf_input, g_metal->batch_out[SLOT_V_PROJ],
                              LIN_NUM_V_HEADS, HIDDEN_DIM, GROUP_SIZE);
            gpu_encode_matvec(g_metal, cmd1, lc->a_w, lc->a_s, lc->a_b,
                              g_metal->buf_input, g_metal->batch_out[SLOT_ALPHA],
                              LIN_NUM_V_HEADS, HIDDEN_DIM, GROUP_SIZE);

            // Full GatedDeltaNet pipeline on GPU (5 encoders chained in CMD1)
            if (g_metal->conv1d_step && g_metal->rms_norm_qk && g_metal->decay_beta &&
                g_metal->delta_net_step && g_metal->gated_rms_norm &&
                lc->conv1d_w && lc->A_log && lc->dt_bias && lc->inner_norm_w &&
                la_idx >= 0 && la_idx < NUM_LINEAR_LAYERS)
            {
                uint32_t conv_dim = LIN_CONV_DIM;
                NSUInteger conv_w_off = (NSUInteger)((const char *)lc->conv1d_w -
                                                     (const char *)[g_metal->wf_buf contents]);
                // L1: conv1d_step (qkv projection → conv_output)
                {
                    id<MTLComputeCommandEncoder> enc = [cmd1 computeCommandEncoder];
                    [enc setComputePipelineState:g_metal->conv1d_step];
                    [enc setBuffer:g_metal->buf_conv_state[la_idx]  offset:0          atIndex:0];
                    [enc setBuffer:g_metal->batch_out[SLOT_Q_PROJ]  offset:0          atIndex:1];
                    [enc setBuffer:g_metal->wf_buf                  offset:conv_w_off atIndex:2];
                    [enc setBuffer:g_metal->buf_conv_output          offset:0          atIndex:3];
                    [enc setBytes:&conv_dim length:4 atIndex:4];
                    uint32_t tgs = (conv_dim + 255) / 256;
                    [enc dispatchThreadgroups:MTLSizeMake(tgs,1,1)
                        threadsPerThreadgroup:MTLSizeMake(256,1,1)];
                    [enc endEncoding];
                }
                // L2: rms_norm_qk (normalize Q and K in conv_output in-place)
                {
                    uint32_t key_dim = LIN_KEY_DIM;
                    float inv_scale = 1.0f / sqrtf((float)LIN_KEY_DIM);
                    id<MTLComputeCommandEncoder> enc = [cmd1 computeCommandEncoder];
                    [enc setComputePipelineState:g_metal->rms_norm_qk];
                    [enc setBuffer:g_metal->buf_conv_output offset:0 atIndex:0];
                    [enc setBuffer:g_metal->buf_conv_output
                             offset:(NSUInteger)LIN_TOTAL_KEY * sizeof(float) atIndex:1];
                    [enc setBytes:&key_dim   length:4 atIndex:2];
                    [enc setBytes:&inv_scale length:4 atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(LIN_NUM_K_HEADS,1,1)
                        threadsPerThreadgroup:MTLSizeMake(LIN_KEY_DIM,1,1)];
                    [enc endEncoding];
                }
                // L3: compute_decay_beta (alpha + beta → g_decay, beta_gate)
                {
                    NSUInteger a_off = (NSUInteger)((const char *)lc->A_log  -
                                                    (const char *)[g_metal->wf_buf contents]);
                    NSUInteger d_off = (NSUInteger)((const char *)lc->dt_bias -
                                                    (const char *)[g_metal->wf_buf contents]);
                    id<MTLComputeCommandEncoder> enc = [cmd1 computeCommandEncoder];
                    [enc setComputePipelineState:g_metal->decay_beta];
                    [enc setBuffer:g_metal->batch_out[SLOT_ALPHA]  offset:0    atIndex:0];
                    [enc setBuffer:g_metal->batch_out[SLOT_V_PROJ] offset:0    atIndex:1];
                    [enc setBuffer:g_metal->wf_buf                 offset:a_off atIndex:2];
                    [enc setBuffer:g_metal->wf_buf                 offset:d_off atIndex:3];
                    [enc setBuffer:g_metal->buf_delta_g_decay       offset:0    atIndex:4];
                    [enc setBuffer:g_metal->buf_delta_beta          offset:0    atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(1,1,1)
                        threadsPerThreadgroup:MTLSizeMake(LIN_NUM_V_HEADS,1,1)];
                    [enc endEncoding];
                }
                // L4: gated_delta_net_step (main recurrence → buf_delta_output)
                {
                    uint32_t khpv = LIN_NUM_V_HEADS / LIN_NUM_K_HEADS;  // 2
                    id<MTLComputeCommandEncoder> enc = [cmd1 computeCommandEncoder];
                    [enc setComputePipelineState:g_metal->delta_net_step];
                    [enc setBuffer:g_metal->buf_delta_state[la_idx] offset:0 atIndex:0];
                    [enc setBuffer:g_metal->buf_conv_output
                             offset:0 atIndex:1]; // Q
                    [enc setBuffer:g_metal->buf_conv_output
                             offset:(NSUInteger)LIN_TOTAL_KEY * sizeof(float) atIndex:2]; // K
                    [enc setBuffer:g_metal->buf_conv_output
                             offset:(NSUInteger)2 * LIN_TOTAL_KEY * sizeof(float) atIndex:3]; // V
                    [enc setBuffer:g_metal->buf_delta_g_decay offset:0 atIndex:4];
                    [enc setBuffer:g_metal->buf_delta_beta    offset:0 atIndex:5];
                    [enc setBuffer:g_metal->buf_delta_output  offset:0 atIndex:6];
                    [enc setBytes:&khpv length:sizeof(khpv) atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake(LIN_NUM_V_HEADS,1,1)
                        threadsPerThreadgroup:MTLSizeMake(128,1,1)];
                    [enc endEncoding];
                }
                // L5: gated_rms_norm → batch_out[SLOT_ATTN_OUT] (input for o_proj)
                {
                    NSUInteger nw_off = (NSUInteger)((const char *)lc->inner_norm_w -
                                                     (const char *)[g_metal->wf_buf contents]);
                    uint32_t vdim = LIN_VALUE_DIM;
                    float eps = RMS_EPS;
                    id<MTLComputeCommandEncoder> enc = [cmd1 computeCommandEncoder];
                    [enc setComputePipelineState:g_metal->gated_rms_norm];
                    [enc setBuffer:g_metal->buf_delta_output        offset:0     atIndex:0];
                    [enc setBuffer:g_metal->batch_out[SLOT_K_PROJ]  offset:0     atIndex:1]; // z
                    [enc setBuffer:g_metal->wf_buf                  offset:nw_off atIndex:2];
                    [enc setBuffer:g_metal->batch_out[SLOT_ATTN_OUT] offset:0    atIndex:3];
                    [enc setBytes:&vdim length:4 atIndex:4];
                    [enc setBytes:&eps  length:4 atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(LIN_NUM_V_HEADS,1,1)
                        threadsPerThreadgroup:MTLSizeMake(LIN_VALUE_DIM,1,1)];
                    [enc endEncoding];
                }
                gpu_linear = 1;
            }
        }
    }
    [cmd1 commit]; [cmd1 waitUntilCompleted];

    // ---- 3. CPU/GPU attention compute ----
    // After CMD1: projection results are in batch_out[] buffers.
    // For full-attn: build attn_out in batch_out[SLOT_ATTN_OUT]
    // For linear: if gpu_linear=1, result already in batch_out[SLOT_ATTN_OUT]
    //             if gpu_linear=0, o_proj input is zero (degenerate fallback)

    int gpu_attn = 0;  // 1 if GPU handles attention in CMD2

    if (is_full && lc->q_w) {
        // Read back projections
        static float q_proj[Q_PROJ_DIM];  // q+q_gate interleaved per head
        static float k_raw[KV_DIM];
        static float v_raw[KV_DIM];
        memcpy(q_proj, [g_metal->batch_out[SLOT_Q_PROJ] contents], Q_PROJ_DIM * sizeof(float));
        memcpy(k_raw,  [g_metal->batch_out[SLOT_K_PROJ] contents], KV_DIM     * sizeof(float));
        memcpy(v_raw,  [g_metal->batch_out[SLOT_V_PROJ] contents], KV_DIM     * sizeof(float));

        // Deinterleave q and q_gate: q_proj = [q_h0 q_gate_h0 q_h1 q_gate_h1 ...]
        static float q[Q_DIM], q_gate[Q_DIM];
        for (int h = 0; h < NUM_ATTN_HEADS; h++) {
            float *src = q_proj + h * (2 * HEAD_DIM);
            memcpy(q      + h * HEAD_DIM, src,           HEAD_DIM * sizeof(float));
            memcpy(q_gate + h * HEAD_DIM, src + HEAD_DIM, HEAD_DIM * sizeof(float));
        }

        // QK RMSNorm
        if (lc->q_norm_w) {
            for (int h = 0; h < NUM_ATTN_HEADS; h++) {
                float *qh = q + h * HEAD_DIM;
                float ss = 0.0f;
                for (int d = 0; d < HEAD_DIM; d++) ss += qh[d]*qh[d];
                float inv = 1.0f / sqrtf(ss / HEAD_DIM + RMS_EPS);
                for (int d = 0; d < HEAD_DIM; d++) qh[d] = qh[d]*inv*bf16_to_f32(lc->q_norm_w[d]);
            }
        }
        if (lc->k_norm_w) {
            for (int h = 0; h < NUM_KV_HEADS; h++) {
                float *kh = k_raw + h * HEAD_DIM;
                float ss = 0.0f;
                for (int d = 0; d < HEAD_DIM; d++) ss += kh[d]*kh[d];
                float inv = 1.0f / sqrtf(ss / HEAD_DIM + RMS_EPS);
                for (int d = 0; d < HEAD_DIM; d++) kh[d] = kh[d]*inv*bf16_to_f32(lc->k_norm_w[d]);
            }
        }

        // RoPE (partial — only first ROTARY_DIM dims per head)
        apply_rope(q, k_raw, pos, NUM_ATTN_HEADS, NUM_KV_HEADS, HEAD_DIM, ROTARY_DIM);

        // Update KV cache + GPU mirror
        KVCache *kv = g_kv[layer];
        if (!kv) { g_kv[layer] = kv = new_kv_cache(); }
        int cp = kv->len;
        memcpy(kv->k_cache + cp * KV_DIM, k_raw, KV_DIM * sizeof(float));
        memcpy(kv->v_cache + cp * KV_DIM, v_raw, KV_DIM * sizeof(float));
        if (fa_idx >= 0 && fa_idx < NUM_FULL_LAYERS) {
            memcpy((float *)[g_metal->buf_kv_k[fa_idx] contents] + cp * KV_DIM,
                   k_raw, KV_DIM * sizeof(float));
            memcpy((float *)[g_metal->buf_kv_v[fa_idx] contents] + cp * KV_DIM,
                   v_raw, KV_DIM * sizeof(float));
        }
        kv->len++;

        int seq_len = kv->len;
        int hpkv = NUM_ATTN_HEADS / NUM_KV_HEADS;
        float scale = 1.0f / sqrtf((float)HEAD_DIM);

        // Use GPU attention for seq_len >= 32
        if (seq_len >= 32 && seq_len < GPU_KV_SEQ &&
            g_metal->attn_scores && fa_idx >= 0 && fa_idx < NUM_FULL_LAYERS)
        {
            // Upload Q and gate for GPU attention in CMD2
            memcpy([g_metal->buf_attn_q    contents], q,      Q_DIM * sizeof(float));
            memcpy([g_metal->buf_attn_gate contents], q_gate, Q_DIM * sizeof(float));
            gpu_attn = 1;
        } else {
            // CPU scaled dot-product attention (GQA)
            static float attn_out[Q_DIM];
            memset(attn_out, 0, Q_DIM * sizeof(float));
            for (int h = 0; h < NUM_ATTN_HEADS; h++) {
                int kvh = h / hpkv;
                float *qh = q + h * HEAD_DIM;
                float scores[GPU_KV_SEQ];
                for (int p = 0; p < seq_len; p++) {
                    float *kp = kv->k_cache + p * KV_DIM + kvh * HEAD_DIM;
                    float d = 0.0f;
                    for (int dd = 0; dd < HEAD_DIM; dd++) d += qh[dd] * kp[dd];
                    scores[p] = d * scale;
                }
                cpu_softmax(scores, seq_len);
                float *oh = attn_out + h * HEAD_DIM;
                for (int p = 0; p < seq_len; p++) {
                    float *vp = kv->v_cache + p * KV_DIM + kvh * HEAD_DIM;
                    for (int dd = 0; dd < HEAD_DIM; dd++) oh[dd] += scores[p] * vp[dd];
                }
            }
            // Apply sigmoid gate
            for (int i = 0; i < Q_DIM; i++) {
                float g_ = 1.0f / (1.0f + expf(-q_gate[i]));
                attn_out[i] *= g_;
            }
            memcpy([g_metal->batch_out[SLOT_ATTN_OUT] contents], attn_out, Q_DIM * sizeof(float));
        }
    }
    // else: linear layer — batch_out[SLOT_ATTN_OUT] already populated by CMD1 (gpu_linear=1)
    // or left as zero if projections missing

    // ---- 4. CMD2: fused o_proj + residual + norm + FFN + residual2 ----
    // Determine o_proj dimensions
    uint32_t oproj_in  = is_full ? (uint32_t)Q_DIM : (uint32_t)LIN_TOTAL_VALUE;  // 4096 both
    uint32_t oproj_out = (uint32_t)HIDDEN_DIM;  // 4096

    void *oproj_w = is_full ? (void*)lc->o_w  : (void*)lc->out_w;
    void *oproj_s = is_full ? (void*)lc->o_s  : (void*)lc->out_s;
    void *oproj_b = is_full ? (void*)lc->o_b  : (void*)lc->out_b;

    if (!oproj_w || !lc->gate_w || !lc->up_w || !lc->down_w) {
        // Fallback: just copy residual to hidden
        memcpy(hidden, residual, HIDDEN_DIM * sizeof(float));
        return;
    }

    // Upload residual for GPU residual_add
    memcpy([g_metal->buf_residual contents], residual, HIDDEN_DIM * sizeof(float));

    id<MTLCommandBuffer> cmd2 = [g_metal->queue commandBufferWithUnretainedReferences];

    // Optional GPU attention (full-attn, seq >= 32)
    if (gpu_attn) {
        int seq_len = g_kv[layer]->len;
        uint32_t hd = HEAD_DIM, kvd = KV_DIM, sl = seq_len;
        uint32_t seq_stride = GPU_KV_SEQ;
        uint32_t hpkv = NUM_ATTN_HEADS / NUM_KV_HEADS;
        float scale = 1.0f / sqrtf((float)HEAD_DIM);
        // A1: attn_scores_batched
        {
            id<MTLComputeCommandEncoder> enc = [cmd2 computeCommandEncoder];
            [enc setComputePipelineState:g_metal->attn_scores];
            [enc setBuffer:g_metal->buf_attn_q       offset:0 atIndex:0];
            [enc setBuffer:g_metal->buf_kv_k[fa_idx] offset:0 atIndex:1];
            [enc setBuffer:g_metal->buf_attn_scores  offset:0 atIndex:2];
            [enc setBytes:&hd         length:4 atIndex:3];
            [enc setBytes:&kvd        length:4 atIndex:4];
            [enc setBytes:&sl         length:4 atIndex:5];
            [enc setBytes:&seq_stride length:4 atIndex:6];
            [enc setBytes:&scale      length:4 atIndex:7];
            [enc setBytes:&hpkv       length:4 atIndex:8];
            [enc setBytes:&sl         length:4 atIndex:9];
            uint32_t total_tgs = sl * NUM_ATTN_HEADS;
            [enc dispatchThreadgroups:MTLSizeMake(total_tgs,1,1)
                threadsPerThreadgroup:MTLSizeMake(256,1,1)];
            [enc endEncoding];
        }
        // A2: attn_softmax_batched
        {
            id<MTLComputeCommandEncoder> enc = [cmd2 computeCommandEncoder];
            [enc setComputePipelineState:g_metal->attn_softmax];
            [enc setBuffer:g_metal->buf_attn_scores offset:0 atIndex:0];
            [enc setBytes:&sl          length:4 atIndex:1];
            [enc setBytes:&seq_stride  length:4 atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(NUM_ATTN_HEADS,1,1)
                threadsPerThreadgroup:MTLSizeMake(256,1,1)];
            [enc endEncoding];
        }
        // A3: attn_values_batched
        {
            id<MTLComputeCommandEncoder> enc = [cmd2 computeCommandEncoder];
            [enc setComputePipelineState:g_metal->attn_values];
            [enc setBuffer:g_metal->buf_attn_scores  offset:0 atIndex:0];
            [enc setBuffer:g_metal->buf_kv_v[fa_idx] offset:0 atIndex:1];
            [enc setBuffer:g_metal->buf_attn_out     offset:0 atIndex:2];
            [enc setBytes:&hd         length:4 atIndex:3];
            [enc setBytes:&kvd        length:4 atIndex:4];
            [enc setBytes:&sl         length:4 atIndex:5];
            [enc setBytes:&seq_stride length:4 atIndex:6];
            [enc setBytes:&hpkv       length:4 atIndex:7];
            uint32_t tt = HEAD_DIM * NUM_ATTN_HEADS;
            [enc dispatchThreadgroups:MTLSizeMake((tt+255)/256,1,1)
                threadsPerThreadgroup:MTLSizeMake(256,1,1)];
            [enc endEncoding];
        }
        // A4: sigmoid_gate
        {
            uint32_t qdim = Q_DIM;
            id<MTLComputeCommandEncoder> enc = [cmd2 computeCommandEncoder];
            [enc setComputePipelineState:g_metal->sigmoid_gate];
            [enc setBuffer:g_metal->buf_attn_out  offset:0 atIndex:0];
            [enc setBuffer:g_metal->buf_attn_gate offset:0 atIndex:1];
            [enc setBytes:&qdim length:4 atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake((qdim+255)/256,1,1)
                threadsPerThreadgroup:MTLSizeMake(256,1,1)];
            [enc endEncoding];
        }
    }

    // E1: o_proj: (buf_attn_out [GPU attn] or batch_out[SLOT_ATTN_OUT]) → buf_output
    {
        id<MTLBuffer> in_buf = gpu_attn ? g_metal->buf_attn_out
                                        : g_metal->batch_out[SLOT_ATTN_OUT];
        gpu_encode_matvec(g_metal, cmd2, oproj_w, oproj_s, oproj_b,
                          in_buf, g_metal->buf_output,
                          oproj_out, oproj_in, GROUP_SIZE);
    }
    // E2: residual_add (buf_residual + buf_output → buf_h_mid)
    {
        uint32_t dim = HIDDEN_DIM;
        id<MTLComputeCommandEncoder> enc = [cmd2 computeCommandEncoder];
        [enc setComputePipelineState:g_metal->residual_add];
        [enc setBuffer:g_metal->buf_residual offset:0 atIndex:0];
        [enc setBuffer:g_metal->buf_output   offset:0 atIndex:1];
        [enc setBuffer:g_metal->buf_h_mid    offset:0 atIndex:2];
        [enc setBytes:&dim length:4 atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((dim+255)/256,1,1)
            threadsPerThreadgroup:MTLSizeMake(256,1,1)];
        [enc endEncoding];
    }
    // E3+E4: rms_norm (buf_h_mid → buf_input via post_attn_norm_w)
    {
        uint32_t dim = HIDDEN_DIM; float eps = RMS_EPS;
        // E3: sum-of-squares reduction
        id<MTLComputeCommandEncoder> enc3 = [cmd2 computeCommandEncoder];
        [enc3 setComputePipelineState:g_metal->rms_norm_sum];
        [enc3 setBuffer:g_metal->buf_h_mid  offset:0 atIndex:0];
        [enc3 setBuffer:g_metal->buf_sum_sq offset:0 atIndex:1];
        [enc3 setBytes:&dim length:4 atIndex:2];
        [enc3 dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
        [enc3 endEncoding];
        // E4: apply norm + bf16 weights → buf_input
        NSUInteger nw_off = (NSUInteger)((const char *)lc->post_attn_norm_w -
                                         (const char *)[g_metal->wf_buf contents]);
        id<MTLComputeCommandEncoder> enc4 = [cmd2 computeCommandEncoder];
        [enc4 setComputePipelineState:g_metal->rms_norm_apply];
        [enc4 setBuffer:g_metal->buf_h_mid  offset:0      atIndex:0];
        [enc4 setBuffer:g_metal->wf_buf     offset:nw_off atIndex:1];
        [enc4 setBuffer:g_metal->buf_sum_sq offset:0      atIndex:2];
        [enc4 setBuffer:g_metal->buf_input  offset:0      atIndex:3];
        [enc4 setBytes:&dim length:4 atIndex:4];
        [enc4 setBytes:&eps length:4 atIndex:5];
        [enc4 dispatchThreadgroups:MTLSizeMake((dim+255)/256,1,1)
             threadsPerThreadgroup:MTLSizeMake(256,1,1)];
        [enc4 endEncoding];
    }
    // E5+E6: FFN gate_proj + up_proj (both read from buf_input, written to SLOT_GATE / SLOT_UP)
    gpu_encode_matvec(g_metal, cmd2, lc->gate_w, lc->gate_s, lc->gate_b,
                      g_metal->buf_input, g_metal->batch_out[SLOT_GATE],
                      INTERMEDIATE, HIDDEN_DIM, GROUP_SIZE);
    gpu_encode_matvec(g_metal, cmd2, lc->up_w, lc->up_s, lc->up_b,
                      g_metal->buf_input, g_metal->batch_out[SLOT_UP],
                      INTERMEDIATE, HIDDEN_DIM, GROUP_SIZE);
    // E7: swiglu (batch_out[SLOT_GATE] + batch_out[SLOT_UP] → buf_ffn_act = SLOT_GATE)
    // Note: buf_ffn_act == batch_out[SLOT_GATE]; we use SLOT_UP as input and SLOT_GATE as both
    // input and output. Metal serial encoders guarantee gate matvec is done before swiglu reads it.
    {
        uint32_t dim = INTERMEDIATE;
        id<MTLComputeCommandEncoder> enc = [cmd2 computeCommandEncoder];
        [enc setComputePipelineState:g_metal->swiglu];
        [enc setBuffer:g_metal->batch_out[SLOT_GATE] offset:0 atIndex:0]; // gate (silu input)
        [enc setBuffer:g_metal->batch_out[SLOT_UP]   offset:0 atIndex:1]; // up
        [enc setBuffer:g_metal->buf_ffn_act          offset:0 atIndex:2]; // output (same as SLOT_GATE)
        [enc setBytes:&dim length:4 atIndex:3];
        uint32_t tgs = (dim + 255) / 256;
        [enc dispatchThreadgroups:MTLSizeMake(tgs,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
        [enc endEncoding];
    }
    // E8: down_proj (buf_ffn_act → buf_output)
    gpu_encode_matvec(g_metal, cmd2, lc->down_w, lc->down_s, lc->down_b,
                      g_metal->buf_ffn_act, g_metal->buf_output,
                      HIDDEN_DIM, INTERMEDIATE, GROUP_SIZE);
    // E9: residual_add2 (buf_h_mid + buf_output → buf_input as new hidden)
    {
        uint32_t dim = HIDDEN_DIM;
        id<MTLComputeCommandEncoder> enc = [cmd2 computeCommandEncoder];
        [enc setComputePipelineState:g_metal->residual_add];
        [enc setBuffer:g_metal->buf_h_mid  offset:0 atIndex:0];
        [enc setBuffer:g_metal->buf_output offset:0 atIndex:1];
        [enc setBuffer:g_metal->buf_input  offset:0 atIndex:2];
        [enc setBytes:&dim length:4 atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((dim+255)/256,1,1)
            threadsPerThreadgroup:MTLSizeMake(256,1,1)];
        [enc endEncoding];
    }
    [cmd2 commit]; [cmd2 waitUntilCompleted];

    // ---- 5. Read result back to CPU ----
    memcpy(hidden, [g_metal->buf_input contents], HIDDEN_DIM * sizeof(float));
}

// ============================================================
// model_forward_9b — run all 32 layers on a single token position
// ============================================================
static void model_forward(float *hidden, int pos) {
    for (int l = 0; l < NUM_LAYERS; l++)
        layer_forward_9b(l, hidden, pos);
}

// ============================================================
// Vocabulary (token-id → string), loaded from vocab.bin
// ============================================================
typedef struct {
    char **tokens;
    int   *lengths;
    int    num_tokens;
} Vocabulary;

// GPT-2 BPE byte decoder (same as 35B engine)
static int bpe_decode_inplace(char *s, int len) {
    int out = 0, i = 0;
    while (i < len) {
        unsigned char c = (unsigned char)s[i];
        if (c < 0x80)                       { s[out++] = s[i++]; }
        else if ((c & 0xE0)==0xC0 && i+1<len) {
            unsigned int cp = ((c & 0x1F)<<6) | ((unsigned char)s[i+1] & 0x3F);
            if (cp >= 0x100 && cp <= 0x1FF) { s[out++] = (char)(cp - 0x100); }
            else                            { s[out++] = s[i]; s[out++] = s[i+1]; }
            i += 2;
        } else if ((c & 0xF0)==0xE0 && i+2<len) { s[out++]=s[i]; s[out++]=s[i+1]; s[out++]=s[i+2]; i+=3; }
        else if ((c & 0xF8)==0xF0 && i+3<len) { s[out++]=s[i]; s[out++]=s[i+1]; s[out++]=s[i+2]; s[out++]=s[i+3]; i+=4; }
        else { s[out++] = s[i++]; }
    }
    s[out] = '\0'; return out;
}

static Vocabulary *g_vocab = NULL;

static Vocabulary *load_vocab(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "[vocab] Cannot open %s\n", path); return NULL; }
    uint32_t num, maxid;
    fread(&num, 4, 1, f); fread(&maxid, 4, 1, f);
    Vocabulary *v = calloc(1, sizeof(Vocabulary));
    v->num_tokens = num;
    v->tokens  = calloc(num, sizeof(char *));
    v->lengths = calloc(num, sizeof(int));
    for (uint32_t i = 0; i < num; i++) {
        uint16_t blen; fread(&blen, 2, 1, f);
        if (blen > 0) {
            v->tokens[i] = malloc(blen + 1);
            fread(v->tokens[i], 1, blen, f);
            v->tokens[i][blen] = '\0';
            v->lengths[i] = bpe_decode_inplace(v->tokens[i], blen);
        }
    }
    fclose(f);
    fprintf(stderr, "[vocab] Loaded %u tokens\n", num);
    return v;
}

static const char *decode_token(int tok) {
    if (!g_vocab || tok < 0 || tok >= g_vocab->num_tokens) return "";
    return g_vocab->tokens[tok] ? g_vocab->tokens[tok] : "";
}

// ============================================================
// Tokenizer (BPE encode)
// ============================================================
static bpe_tokenizer g_bpe;
static int g_bpe_loaded = 0;

static void init_tokenizer(const char *path) {
    if (g_bpe_loaded) return;
    if (bpe_load(&g_bpe, path) == 0) { g_bpe_loaded = 1; }
    else fprintf(stderr, "[tokenizer] Failed to load %s\n", path);
}

typedef struct { uint32_t *ids; int count; } TokenList;

static TokenList tokenize_str(const char *text) {
    TokenList tl = {NULL, 0};
    if (!g_bpe_loaded || !text) return tl;
    uint32_t *out = malloc(65536 * sizeof(uint32_t));
    int n = bpe_encode(&g_bpe, text, out, 65536);
    tl.ids = out; tl.count = n;
    return tl;
}

// ============================================================
// System prompt + chat template helpers
// ============================================================
// Qwen3 chat template: <|im_start|>system\n...<|im_end|>\n<|im_start|>user\n...<|im_end|>\n<|im_start|>assistant\n
static const char *SYSTEM_PROMPT =
    "You are Qwen, created by Alibaba Cloud. You are a helpful assistant.";

static TokenList tokenize_chat(const char *user_content) {
    char buf[65536];
    snprintf(buf, sizeof(buf),
        "<|im_start|>system\n%s<|im_end|>\n"
        "<|im_start|>user\n%s<|im_end|>\n"
        "<|im_start|>assistant\n",
        SYSTEM_PROMPT, user_content);
    return tokenize_str(buf);
}

static TokenList tokenize_continuation(const char *user_content) {
    // After prior assistant turn, add im_end + new user turn
    char buf[65536];
    snprintf(buf, sizeof(buf),
        "<|im_end|>\n<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n",
        user_content);
    return tokenize_str(buf);
}

// Token IDs (resolved once after tokenizer loaded)
static int TOK_EOS       = -1;
static int TOK_THINK_S   = -1;  // <think>
static int TOK_THINK_E   = -1;  // </think>
static int TOK_IM_END    = -1;  // <|im_end|>

static void resolve_special_tokens(void) {
    if (!g_bpe_loaded) return;
    uint32_t tmp[8];
    if (bpe_encode(&g_bpe, "<|endoftext|>", tmp, 8) > 0) TOK_EOS    = (int)tmp[0];
    if (bpe_encode(&g_bpe, "<|im_end|>",    tmp, 8) > 0) TOK_IM_END = (int)tmp[0];
    if (bpe_encode(&g_bpe, "<think>",       tmp, 8) > 0) TOK_THINK_S = (int)tmp[0];
    if (bpe_encode(&g_bpe, "</think>",      tmp, 8) > 0) TOK_THINK_E = (int)tmp[0];
    fprintf(stderr, "[tokenizer] eos=%d im_end=%d think_s=%d think_e=%d\n",
            TOK_EOS, TOK_IM_END, TOK_THINK_S, TOK_THINK_E);
}

// ============================================================
// HTTP helpers (minimal, same pattern as 35B engine)
// ============================================================
static int http_write(int fd, const char *s, int len) {
    while (len > 0) {
        int n = (int)write(fd, s, len);
        if (n <= 0) return -1;
        s += n; len -= n;
    }
    return 0;
}
static int http_writes(int fd, const char *s) { return http_write(fd, s, (int)strlen(s)); }

// Read HTTP request until \r\n\r\n (or buffer full)
static int read_http_req(int fd, char *buf, int cap) {
    int total = 0;
    while (total < cap - 1) {
        int n = (int)read(fd, buf + total, cap - 1 - total);
        if (n <= 0) break;
        total += n;
        buf[total] = 0;
        if (strstr(buf, "\r\n\r\n")) break;
    }
    return total;
}

// SSE helpers
static int sse_send(int fd, const char *request_id, const char *delta) {
    // Escape newlines in delta for SSE
    char escaped[8192]; int ei = 0;
    for (int i = 0; delta[i] && ei < (int)sizeof(escaped)-8; i++) {
        if (delta[i] == '\n') { escaped[ei++]='\\'; escaped[ei++]='n'; }
        else if (delta[i] == '"') { escaped[ei++]='\\'; escaped[ei++]='"'; }
        else if (delta[i] == '\\') { escaped[ei++]='\\'; escaped[ei++]='\\'; }
        else escaped[ei++] = delta[i];
    }
    escaped[ei] = 0;

    char line[8448];
    int len = snprintf(line, sizeof(line),
        "data: {\"id\":\"%s\",\"object\":\"chat.completion.chunk\","
        "\"choices\":[{\"index\":0,\"delta\":{\"content\":\"%s\"},\"finish_reason\":null}]}\n\n",
        request_id, escaped);
    return http_write(fd, line, len);
}
static void sse_done(int fd, const char *request_id) {
    char line[256];
    int len = snprintf(line, sizeof(line),
        "data: {\"id\":\"%s\",\"object\":\"chat.completion.chunk\","
        "\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n"
        "data: [DONE]\n\n", request_id);
    http_write(fd, line, len);
}

// Simple JSON field extractors
static int extract_stream(const char *body) {
    const char *p = strstr(body, "\"stream\"");
    if (!p) return 1;
    p += 8; while (*p==' '||*p==':') p++;
    return strncmp(p, "true", 4) == 0;
}
static int extract_max_tokens(const char *body, int def) {
    const char *p = strstr(body, "\"max_tokens\"");
    if (!p) p = strstr(body, "\"max_completion_tokens\"");
    if (!p) return def;
    while (*p && *p != ':') p++;
    return *p ? (int)strtol(p+1, NULL, 10) : def;
}
// Extract last user message content
static char *extract_content(const char *body) {
    static char content[65536];
    // Find last "role":"user" followed by "content":"..."
    const char *best = NULL, *p = body;
    while ((p = strstr(p, "\"role\"")) != NULL) {
        if (strstr(p, "\"user\"")) best = p;
        p++;
    }
    if (!best) { content[0]=0; return content; }
    const char *cp = strstr(best, "\"content\"");
    if (!cp) { content[0]=0; return content; }
    cp = strchr(cp+9, '"');
    if (!cp) { content[0]=0; return content; }
    cp++;
    int i = 0;
    while (*cp && *cp != '"' && i < (int)sizeof(content)-2) {
        if (cp[0]=='\\' && cp[1]=='n') { content[i++]='\n'; cp+=2; }
        else if (cp[0]=='\\' && cp[1]=='"') { content[i++]='"'; cp+=2; }
        else if (cp[0]=='\\' && cp[1]=='\\') { content[i++]='\\'; cp+=2; }
        else content[i++] = *cp++;
    }
    content[i] = 0;
    return content;
}
static int extract_session(const char *body, char *out, int cap) {
    const char *p = strstr(body, "\"session_id\"");
    if (!p) return 0;
    p = strchr(p+12, '"'); if (!p) return 0;
    p++; int i=0;
    while (*p && *p!='"' && i<cap-1) out[i++]=*p++;
    out[i]=0;
    return i > 0;
}

// ============================================================
// Inference server
// ============================================================
static void run_server(int port) {
    signal(SIGPIPE, SIG_IGN);

    int srv = socket(AF_INET, SOCK_STREAM, 0);
    int opt = 1;
    setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
    struct sockaddr_in addr = {0};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    addr.sin_addr.s_addr = INADDR_ANY;
    bind(srv, (struct sockaddr *)&addr, sizeof(addr));
    listen(srv, 8);
    printf("[serve] Listening on http://127.0.0.1:%d\n", port);
    printf("[serve] POST /v1/chat/completions  GET /health\n");
    fflush(stdout);

    // Logits buffer (allocated once)
    float *logits = malloc(VOCAB_SIZE * sizeof(float));
    float *hidden  = malloc(HIDDEN_DIM  * sizeof(float));

    // Session state
    static char active_session[64] = {0};
    static int  session_pos = 0;

    // System-prompt snapshot state (KV + linear attention state)
    static float *kv_k_snap[NUM_LAYERS] = {0};
    static float *kv_v_snap[NUM_LAYERS] = {0};
    static int    kv_len_snap[NUM_LAYERS] = {0};
    // (Linear attention GPU state is kept in Metal buffers; we snapshot the CPU representations
    //  which happen to be maintained by the GPU path already.)

    // Pre-run system prompt once
    {
        TokenList sys = tokenize_chat("");  // system prompt only (empty user)
        fprintf(stderr, "[serve] Prefilling system prompt (%d tokens)...\n", sys.count);
        session_pos = 0;
        for (int i = 0; i < sys.count; i++) {
            embed_lookup((int)sys.ids[i], hidden);
            model_forward(hidden, session_pos++);
        }
        // Apply final norm + sample (discarded — just warm up KV caches)
        // Save KV snapshots
        for (int l = 0; l < NUM_LAYERS; l++) {
            if (!g_is_full[l] || !g_kv[l]) continue;
            int len = g_kv[l]->len;
            kv_len_snap[l] = len;
            size_t sz = len * KV_DIM * sizeof(float);
            free(kv_k_snap[l]); kv_k_snap[l] = malloc(sz);
            free(kv_v_snap[l]); kv_v_snap[l] = malloc(sz);
            memcpy(kv_k_snap[l], g_kv[l]->k_cache, sz);
            memcpy(kv_v_snap[l], g_kv[l]->v_cache, sz);
        }
        free(sys.ids);
        fprintf(stderr, "[serve] System prompt cached (pos=%d)\n", session_pos);
    }
    int sys_pos = session_pos;

    uint64_t req_cnt = 0;

    for (;;) {
        int cli = accept(srv, NULL, NULL);
        if (cli < 0) continue;

        char *reqbuf = malloc(1024*1024);
        int rlen = read_http_req(cli, reqbuf, 1024*1024);
        if (rlen <= 0) { free(reqbuf); close(cli); continue; }

        char method[16]={0}, path[256]={0};
        sscanf(reqbuf, "%15s %255s", method, path);

        if (strcmp(method, "OPTIONS") == 0) {
            http_writes(cli,
                "HTTP/1.1 200 OK\r\nAccess-Control-Allow-Origin: *\r\n"
                "Access-Control-Allow-Headers: *\r\nAccess-Control-Allow-Methods: *\r\n"
                "Connection: close\r\n\r\n");
            free(reqbuf); close(cli); continue;
        }
        if (strcmp(path, "/health") == 0) {
            http_writes(cli,
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
                "Access-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n"
                "{\"status\":\"ok\",\"model\":\"qwen3.5-9b\"}\n");
            free(reqbuf); close(cli); continue;
        }
        if (strcmp(path, "/v1/models") == 0) {
            http_writes(cli,
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
                "Access-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n"
                "{\"object\":\"list\",\"data\":[{\"id\":\"qwen3.5-9b\","
                "\"object\":\"model\",\"owned_by\":\"local\"}]}\n");
            free(reqbuf); close(cli); continue;
        }

        if (strcmp(method, "POST") != 0 || strcmp(path, "/v1/chat/completions") != 0) {
            http_writes(cli, "HTTP/1.1 404 Not Found\r\nConnection: close\r\n\r\n");
            free(reqbuf); close(cli); continue;
        }

        // ---- Parse POST body ----
        char *body = strstr(reqbuf, "\r\n\r\n");
        if (!body) { free(reqbuf); close(cli); continue; }
        body += 4;

        int stream   = extract_stream(body);
        int max_gen  = extract_max_tokens(body, 4096);
        if (max_gen > 16384) max_gen = 16384;
        char *content = extract_content(body);
        char req_session[64] = {0};
        int has_session = extract_session(body, req_session, sizeof(req_session));

        char req_id[64];
        snprintf(req_id, sizeof(req_id), "chatcmpl-%llu", ++req_cnt);

        int is_cont = (has_session && active_session[0] &&
                       strcmp(req_session, active_session) == 0);
        fprintf(stderr, "[serve] %s %s %s max=%d stream=%d\n",
                req_id, is_cont ? "CONT" : "NEW", content, max_gen, stream);

        // ---- Restore session state ----
        int pos;
        if (is_cont) {
            pos = session_pos;
        } else {
            // Restore to post-system-prompt snapshot
            for (int l = 0; l < NUM_LAYERS; l++) {
                if (!g_is_full[l] || !g_kv[l]) continue;
                int slen = kv_len_snap[l];
                g_kv[l]->len = slen;
                if (slen > 0 && kv_k_snap[l]) {
                    size_t sz = slen * KV_DIM * sizeof(float);
                    memcpy(g_kv[l]->k_cache, kv_k_snap[l], sz);
                    memcpy(g_kv[l]->v_cache, kv_v_snap[l], sz);
                    // Also restore GPU KV mirror
                    if (g_full_idx[l] >= 0) {
                        memcpy([g_metal->buf_kv_k[g_full_idx[l]] contents], kv_k_snap[l], sz);
                        memcpy([g_metal->buf_kv_v[g_full_idx[l]] contents], kv_v_snap[l], sz);
                    }
                }
            }
            pos = sys_pos;
        }

        // ---- Tokenize user turn ----
        TokenList pt = is_cont ? tokenize_continuation(content) : tokenize_chat(content);
        // For continuation we only append the new user turn (not system prompt again)
        // But for a new session the full template is in pt already with sys prompt baked in
        // Overwrite: for new session skip re-encoding sys prompt (already in KV cache)
        TokenList user_pt;
        if (!is_cont) {
            // Only the user+assistant turn suffix (sys prompt already prefilled)
            char uat[65536];
            snprintf(uat, sizeof(uat),
                "<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n", content);
            user_pt = tokenize_str(uat);
            free(pt.ids);
        } else {
            user_pt = pt;
        }

        // ---- Send SSE headers ----
        if (stream)
            http_writes(cli,
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
                "Access-Control-Allow-Origin: *\r\nCache-Control: no-cache\r\n"
                "Connection: close\r\n\r\n");

        // ---- Prefill user prompt ----
        double t0 = now_ms();
        for (int i = 0; i < user_pt.count; i++) {
            embed_lookup((int)user_pt.ids[i], hidden);
            model_forward(hidden, pos++);
        }
        // Run final norm + first logit
        static float final_normed[HIDDEN_DIM];
        uint16_t *fnw = get_tensor_ptr(g_wf, "model.norm.weight");
        if (fnw) cpu_rms_norm(hidden, fnw, final_normed, HIDDEN_DIM, RMS_EPS);
        else memcpy(final_normed, hidden, HIDDEN_DIM * sizeof(float));
        lm_head_forward(final_normed, logits);
        int next_tok = cpu_argmax(logits, VOCAB_SIZE);
        double ttft = now_ms() - t0;
        fprintf(stderr, "[serve] %s TTFT=%.0fms\n", req_id, ttft);

        // ---- Generation loop ----
        int gen_count = 0;
        int in_think  = 0, think_tokens = 0;
        int cli_alive = 1;

        // Response accumulator (for session persistence)
        static char gen_resp[256*1024]; int gen_resp_len = 0;
        gen_resp[0] = 0; gen_resp_len = 0;

        double t_gen = now_ms();
        while (gen_count < max_gen && cli_alive) {
            // Think budget enforcement
            if (next_tok == TOK_THINK_S) in_think = 1;
            if (next_tok == TOK_THINK_E) in_think = 0;
            if (in_think) {
                think_tokens++;
                if (g_think_budget > 0 && think_tokens >= g_think_budget)
                    next_tok = TOK_THINK_E;
            }

            // Stop conditions
            if (next_tok == TOK_EOS || next_tok == TOK_IM_END) break;

            const char *tok_str = decode_token(next_tok);

            // Stream non-think tokens
            if (tok_str && tok_str[0]) {
                if (!in_think || g_show_think) {
                    if (stream) {
                        if (sse_send(cli, req_id, tok_str) < 0) cli_alive = 0;
                    }
                }
                // Accumulate response (non-think)
                if (!in_think && tok_str) {
                    int tl = (int)strlen(tok_str);
                    if (gen_resp_len + tl < (int)sizeof(gen_resp)-2) {
                        memcpy(gen_resp + gen_resp_len, tok_str, tl);
                        gen_resp_len += tl; gen_resp[gen_resp_len] = 0;
                    }
                }
            }
            gen_count++;

            // Embed + forward
            embed_lookup((int)next_tok, hidden);
            model_forward(hidden, pos++);
            if (fnw) cpu_rms_norm(hidden, fnw, final_normed, HIDDEN_DIM, RMS_EPS);
            else memcpy(final_normed, hidden, HIDDEN_DIM * sizeof(float));
            lm_head_forward(final_normed, logits);
            next_tok = cpu_argmax(logits, VOCAB_SIZE);
        }

        double gen_ms = now_ms() - t_gen;
        fprintf(stderr, "[serve] %s generated=%d in %.0fms (%.2f tok/s)\n",
                req_id, gen_count, gen_ms,
                gen_count > 0 ? gen_count * 1000.0 / gen_ms : 0.0);

        if (stream) {
            if (cli_alive) sse_done(cli, req_id);
        } else {
            // Non-streaming JSON response
            char rbody[512*1024];
            int blen = snprintf(rbody, sizeof(rbody),
                "{\"id\":\"%s\",\"object\":\"chat.completion\","
                "\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\","
                "\"content\":\"%s\"},\"finish_reason\":\"stop\"}],"
                "\"model\":\"qwen3.5-9b\"}",
                req_id, gen_resp);
            char header[256];
            int hlen = snprintf(header, sizeof(header),
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
                "Access-Control-Allow-Origin: *\r\nConnection: close\r\n"
                "Content-Length: %d\r\n\r\n", blen);
            http_write(cli, header, hlen);
            http_write(cli, rbody, blen);
        }

        // Save session
        session_pos = pos;
        if (!is_cont) snprintf(active_session, sizeof(active_session), "%s", req_id);
        free(user_pt.ids);
        free(reqbuf);
        close(cli);
    }
}

// ============================================================
// main
// ============================================================
int main(int argc, char **argv) {
    const char *weights_path   = "out_9b/model_weights_9b.bin";
    const char *manifest_path  = "out_9b/model_weights_9b.json";
    const char *tokenizer_path = "tokenizer.bin";
    const char *vocab_path     = "vocab.bin";
    const char *shader_path    = "shaders.metal";
    int port       = 8000;
    int max_tokens = 200;
    const char *prompt = NULL;
    int serve = 0;

    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i],"--weights")   && i+1<argc) weights_path   = argv[++i];
        else if (!strcmp(argv[i],"--manifest")  && i+1<argc) manifest_path  = argv[++i];
        else if (!strcmp(argv[i],"--tokenizer") && i+1<argc) tokenizer_path = argv[++i];
        else if (!strcmp(argv[i],"--vocab")     && i+1<argc) vocab_path     = argv[++i];
        else if (!strcmp(argv[i],"--shaders")   && i+1<argc) shader_path    = argv[++i];
        else if (!strcmp(argv[i],"--port")      && i+1<argc) port = atoi(argv[++i]);
        else if (!strcmp(argv[i],"--tokens")    && i+1<argc) max_tokens = atoi(argv[++i]);
        else if (!strcmp(argv[i],"--prompt")    && i+1<argc) prompt = argv[++i];
        else if (!strcmp(argv[i],"--serve"))  serve = 1;
        else if (!strcmp(argv[i],"--think-budget") && i+1<argc) g_think_budget = atoi(argv[++i]);
        else if (!strcmp(argv[i],"--show-think")) g_show_think = 1;
        else if (!strcmp(argv[i],"--help")) {
            printf("Usage: infer_9b [options]\n");
            printf("  --weights PATH    model_weights_9b.bin  (default: out_9b/model_weights_9b.bin)\n");
            printf("  --manifest PATH   model_weights_9b.json (default: out_9b/model_weights_9b.json)\n");
            printf("  --tokenizer PATH  tokenizer.bin         (default: tokenizer.bin)\n");
            printf("  --vocab PATH      vocab.bin             (default: vocab.bin)\n");
            printf("  --prompt TEXT     run single prompt (non-serve mode)\n");
            printf("  --tokens N        max tokens to generate (default: 200)\n");
            printf("  --serve           run HTTP server on --port\n");
            printf("  --port N          HTTP port (default: 8000)\n");
            printf("  --think-budget N  cap thinking tokens (0=unlimited)\n");
            printf("  --show-think      include <think> tokens in output\n");
            return 0;
        }
    }

    // Load manifest
    fprintf(stderr, "[init] Loading manifest: %s\n", manifest_path);
    if (!load_manifest(manifest_path)) return 1;
    fprintf(stderr, "[init] %d tensors loaded\n", g_num_tensors);

    // Memory-map weights
    g_wf = open_weights(weights_path);
    if (!g_wf) return 1;

    // Build layer helpers
    build_layer_maps();
    memset(g_kv, 0, sizeof(g_kv));  // KV caches allocated lazily

    // Init Metal
    g_metal = init_metal(g_wf, shader_path);
    if (!g_metal) { fprintf(stderr, "Metal init failed\n"); return 1; }

    // Init tokenizer (encode) + vocabulary (decode)
    init_tokenizer(tokenizer_path);
    g_vocab = load_vocab(vocab_path);
    if (!g_vocab) { fprintf(stderr, "WARNING: vocab.bin not found, decode will return empty strings\n"); }
    resolve_special_tokens();

    if (serve) {
        run_server(port);
        return 0;
    }

    // ---- Single-prompt mode ----
    if (!prompt) prompt = "Hello, how are you?";
    fprintf(stderr, "[infer] Prompt: %s\n", prompt);

    char buf[65536];
    snprintf(buf, sizeof(buf),
        "<|im_start|>system\n%s<|im_end|>\n"
        "<|im_start|>user\n%s<|im_end|>\n"
        "<|im_start|>assistant\n",
        SYSTEM_PROMPT, prompt);

    TokenList pt = tokenize_str(buf);
    fprintf(stderr, "[infer] %d prompt tokens\n", pt.count);

    float *hidden = malloc(HIDDEN_DIM * sizeof(float));
    float *logits = malloc(VOCAB_SIZE * sizeof(float));
    uint16_t *fnw = get_tensor_ptr(g_wf, "model.norm.weight");

    // Prefill
    double t0 = now_ms();
    int pos = 0;
    for (int i = 0; i < pt.count; i++) {
        embed_lookup((int)pt.ids[i], hidden);
        model_forward(hidden, pos++);
    }
    static float normed[HIDDEN_DIM];
    if (fnw) cpu_rms_norm(hidden, fnw, normed, HIDDEN_DIM, RMS_EPS);
    else memcpy(normed, hidden, HIDDEN_DIM * sizeof(float));
    lm_head_forward(normed, logits);
    int next_tok = cpu_argmax(logits, VOCAB_SIZE);
    fprintf(stderr, "TTFT: %.0fms\n>> ", now_ms() - t0);
    fflush(stderr);

    // Generate
    double t_gen = now_ms();
    int gen = 0, in_think = 0, think_tok = 0;
    while (gen < max_tokens) {
        if (next_tok == TOK_THINK_S) in_think = 1;
        if (next_tok == TOK_THINK_E) in_think = 0;
        if (in_think) {
            think_tok++;
            if (g_think_budget > 0 && think_tok >= g_think_budget)
                next_tok = TOK_THINK_E;
        }
        if (next_tok == TOK_EOS || next_tok == TOK_IM_END) break;

        const char *ts = decode_token(next_tok);
        if (ts && ts[0] && (!in_think || g_show_think)) {
            printf("%s", ts); fflush(stdout);
        }
        gen++;

        embed_lookup((int)next_tok, hidden);
        model_forward(hidden, pos++);
        if (fnw) cpu_rms_norm(hidden, fnw, normed, HIDDEN_DIM, RMS_EPS);
        else memcpy(normed, hidden, HIDDEN_DIM * sizeof(float));
        lm_head_forward(normed, logits);
        next_tok = cpu_argmax(logits, VOCAB_SIZE);
    }
    printf("\n");
    double gen_ms = now_ms() - t_gen;
    fprintf(stderr, "\n%d tokens, %.2f tok/s\n", gen, gen > 0 ? gen * 1000.0 / gen_ms : 0.0);

    free(pt.ids); free(hidden); free(logits);
    return 0;
}
