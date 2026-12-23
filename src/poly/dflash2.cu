// src/poly/dflash2.cu - Meta's DFlash 2 block drafter for Muse-Glimmer 1.5 30B: the GGUF weights, the
// context rings and the block forward, on the engine's stream, with the products through the fork's
// native_mmvq / Mmq kernels (the official ggml-org drafter is Q4_0).  The math follows Meta's release
// and Basalt's museglimmer drafter (src/models/museglimmer/drafter.hpp, spec/dflash2_block.hpp).
#include "dflash2.hpp"

#include "mmq.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/poly/kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace strata::poly {
namespace {

constexpr int kTopK = 16;
constexpr int kMaxBlock = 16;
constexpr int kContextChunk = 64;

static const bool g_mmvq_il_ = [] {
    const char* v = std::getenv("STRATA_MMVQ_IL");
    return v == nullptr || v[0] != '0';
}();

// ---- device kernels ----

// The two-tap dynamic convolution before a sublayer's projections: xc[b, c] = (base[c] + dyn[b, c/group]) * x[b, c]
// + (b ? (base[n_embd + c] + dyn[b, n_groups + c/group]) * x[b-1, c] : 0).  dyn: [rows][dyn_stride], base: [2][n_embd].
__global__ void df2_conv_prepare_kernel(const float* __restrict__ x, const float* __restrict__ dyn, int dyn_stride,
                                        const float* __restrict__ base, float* __restrict__ out, int n_embd, int group,
                                        int rows) {
    const int c = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x), b = int(blockIdx.y);
    if (c >= n_embd || b >= rows) return;
    const int groups = n_embd / group, g = c / group;
    const float k0 = base[c] + dyn[(size_t) b * dyn_stride + g];
    float acc = k0 * x[(size_t) b * n_embd + c];
    if (b >= 1) {
        const float k1 = base[n_embd + c] + dyn[(size_t) b * dyn_stride + groups + g];
        acc = fmaf(k1, x[(size_t) (b - 1) * n_embd + c], acc);
    }
    out[(size_t) b * n_embd + c] = acc;
}

// The convolution after a sublayer's output, added into the residual: r[b, c] += base[c] + dyn[b, off + c/group] ...
// r: [rows][n_embd] in place.  base: the side's [2][n_embd] pointer, dyn_off: the side's start in the row.
__global__ void df2_conv_finish_add_kernel(const float* __restrict__ sub, const float* __restrict__ dyn, int dyn_stride,
                                           int dyn_off, const float* __restrict__ base, float* __restrict__ r, int n_embd,
                                           int group, int rows) {
    const int c = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x), b = int(blockIdx.y);
    if (c >= n_embd || b >= rows) return;
    const int groups = n_embd / group, g = c / group;
    const float k0 = base[c] + dyn[(size_t) b * dyn_stride + dyn_off + g];
    float acc = k0 * sub[(size_t) b * n_embd + c];
    if (b >= 1) {
        const float k1 = base[n_embd + c] + dyn[(size_t) b * dyn_stride + dyn_off + groups + g];
        acc = fmaf(k1, sub[(size_t) (b - 1) * n_embd + c], acc);
    }
    r[(size_t) b * n_embd + c] += acc;
}

// One row's top-k (16) logits: each thread keeps its slice's top-16, the block takes the 16 largest of them.
__global__ void df2_topk_kernel(const float* __restrict__ logits, int ld, int n_vocab, float* __restrict__ out_val,
                                int32_t* __restrict__ out_idx) {
    const int row = int(blockIdx.x), tid = int(threadIdx.x);
    const float* lr = logits + (size_t) row * ld;
    __shared__ float sv[256];
    __shared__ int si[256];
    __shared__ float bval[kTopK];
    __shared__ int bidx[kTopK];
    __shared__ int who;
    float lv[kTopK];
    int li[kTopK];
#pragma unroll
    for (int j = 0; j < kTopK; ++j) {
        lv[j] = -INFINITY;
        li[j] = INT_MAX;
    }
    for (int i = tid; i < n_vocab; i += int(blockDim.x)) {
        const float v = lr[i];
        if (!(v > lv[kTopK - 1])) continue;
        int j = kTopK - 1;
        while (j > 0 && v > lv[j - 1]) {
            lv[j] = lv[j - 1];
            li[j] = li[j - 1];
            --j;
        }
        lv[j] = v;
        li[j] = i;
    }
    int ptr = 0;
#pragma unroll
    for (int j = 0; j < kTopK; ++j) {
        sv[tid] = ptr < kTopK ? lv[ptr] : -INFINITY;
        si[tid] = ptr < kTopK ? li[ptr] : INT_MAX;
        __syncthreads();
        if (tid == 0) {
            float bv = -INFINITY;
            int bi = INT_MAX, bw = -1;
            for (int t = 0; t < 256; ++t)
                if (bw < 0 || sv[t] > bv || (sv[t] == bv && si[t] < bi)) {
                    bv = sv[t];
                    bi = si[t];
                    bw = t;
                }
            bval[j] = bv;
            bidx[j] = bw < 0 || bv == -INFINITY ? -1 : bi;
            who = bw;
        }
        __syncthreads();
        if (tid == who && ptr < kTopK) ++ptr;
        __syncthreads();
    }
    if (tid < kTopK) {
        out_val[row * kTopK + tid] = bval[tid];
        out_idx[row * kTopK + tid] = bidx[tid];
    }
}

// ---- host helpers ----

float half_to_float(uint16_t h) {
    const uint32_t s = uint32_t(h & 0x8000u) << 16;
    const uint32_t e = (h >> 10) & 0x1Fu;
    const uint32_t m = h & 0x3FFu;
    if (e == 0) {
        float v = std::ldexp(float(m), -24);
        return h & 0x8000u ? -v : v;
    }
    uint32_t bits = e == 31 ? (s | 0x7F800000u | (m << 13)) : (s | ((e + 112u) << 23) | (m << 13));
    float f;
    std::memcpy(&f, &bits, sizeof f);
    return f;
}

// One value of a GGML Q4_0 row: a block of 32 values is an fp16 scale and 16 bytes of two 4-bit codes each.
inline float q4_at(const uint8_t* row, int i) {
    const uint8_t* blk = row + (size_t) (i >> 5) * 18;
    const float d = half_to_float(uint16_t(blk[0]) | (uint16_t(blk[1]) << 8));
    const int j = i & 31;
    const uint8_t b = blk[2 + (j & 15)];
    const int q = j < 16 ? (b & 15) : (b >> 4);
    return float(q - 8) * d;
}

void q4_row_f32(const uint8_t* row, int rank, float* out) {
    for (int i = 0; i < rank; ++i) out[i] = q4_at(row, i);
}

}  // namespace

DFlash2::DFlash2() = default;

DFlash2::~DFlash2() { release(); }

void DFlash2::release() {
    delete mmq_;
    mmq_ = nullptr;
    for (void* p : allocs_)
        if (p) cudaFree(p);
    allocs_.clear();
    dg_ = nullptr;
    head_ = {};
    fc_ = {};
    sel_h_ = {};
    hidden_norm_ = final_norm_ = nullptr;
    pred_cb_ = succ_cb_ = nullptr;
    cb_row_bytes_ = 0;
    layers_.clear();
    x_ = xn_ = conv_ = tmp_ = fn_ = dyn_ = nullptr;
    qraw_ = qn_ = kraw_ = kn_ = v_ = ao_ = nullptr;
    gate_ = up_ = swi_ = score_ = nullptr;
    logits_ = hp_ = top_val_ = nullptr;
    top_idx_ = nullptr;
    q8x_ = nullptr;
    xil_ = nullptr;
    q8x_bytes_ = 0;
    vram_bytes_ = 0;
    n_slots_ = 1;
    caches_.clear();
}

void* DFlash2::dev_alloc(size_t bytes, const char* what) {
    void* p = nullptr;
    const size_t ask = std::max<size_t>(bytes, 256);
    const cudaError_t e = cudaMalloc(&p, ask);
    if (e != cudaSuccess) {
        cudaGetLastError();
        throw std::runtime_error(std::string("dflash2: no VRAM for ") + what + " (" + std::to_string(bytes) + " bytes): " +
                                 cudaGetErrorString(e));
    }
    allocs_.push_back(p);
    vram_bytes_ += ask;
    return p;
}

void DFlash2::load(Shards& dg, const void* head_w_dev, uint32_t head_type, int head_n_in, int head_n_out,
                   const float* mask_emb_host, int n_vocab, int n_slots, void* stream) {
    release();
    dg_ = &dg;
    n_slots_ = std::max(n_slots, 1);
    caches_.assign((size_t) n_slots_, DraftCache{});
    const auto get_i = [&](const char* k) -> int64_t {
        const MetaValue* v = dg.get(k);
        if (!v || !v->is_num()) throw std::runtime_error(std::string("dflash2: the drafter GGUF has no ") + k);
        return (int64_t) v->u;
    };
    const auto get_f = [&](const char* k) -> float {
        const MetaValue* v = dg.get(k);
        if (!v || !v->is_num()) throw std::runtime_error(std::string("dflash2: the drafter GGUF has no ") + k);
        return (float) v->num();
    };
    const MetaValue* arch = dg.get("general.architecture");
    if (!arch || arch->type != MetaType::STRING || arch->s != "dflash")
        throw std::runtime_error("dflash2: the file is not a dflash drafter (general.architecture is not 'dflash')");
    n_layer_ = (int) get_i("dflash.block_count");
    block_ = (int) get_i("dflash.block_size");
    N_ = (int) get_i("dflash.embedding_length");
    n_ff_ = (int) get_i("dflash.feed_forward_length");
    n_head_ = (int) get_i("dflash.attention.head_count");
    n_kv_ = (int) get_i("dflash.attention.head_count_kv");
    hd_ = (int) get_i("dflash.attention.key_length");
    const int vlen = (int) get_i("dflash.attention.value_length");
    group_ = (int) get_i("dflash.conv_group_size");
    const int conv_k = (int) get_i("dflash.conv_kernel_size");
    rank_ = (int) get_i("dflash.selector_rank");
    top_k_ = (int) get_i("dflash.selector_top_k");
    window_ = dg.get("dflash.attention.sliding_window") ? (int) get_i("dflash.attention.sliding_window") : 2048;
    const float theta = get_f("dflash.rope.freq_base");
    eps_ = get_f("dflash.attention.layer_norm_rms_epsilon");
    mask_token_ = (int) get_i("tokenizer.ggml.mask_token_id");
    if (n_layer_ < 1 || n_layer_ > 8 || block_ < 2 || block_ > kMaxBlock || N_ <= 0 || N_ % 32 != 0 ||
        n_ff_ <= 0 || n_ff_ % 32 != 0 || hd_ != 128 || vlen != 128 || n_head_ <= 0 || n_kv_ <= 0 ||
        n_head_ % n_kv_ != 0 || (n_head_ / n_kv_) % 4 != 0 || conv_k != 2 || group_ <= 0 || N_ % group_ != 0 ||
        rank_ != 256 || top_k_ != kTopK || window_ <= 0 || mask_token_ < 0)
        throw std::runtime_error("dflash2: unsupported drafter geometry (Muse-Glimmer 1.5 expects 5 layers of 6656, "
                                 "block 16, 32/8 heads of 128, conv 2/16, selector 256/16)");
    groups_ = N_ / group_;
    dyn_dim_ = 4 * groups_;
    if (dyn_dim_ % 32 != 0) throw std::runtime_error("dflash2: the dynamic convolution width is not a multiple of 32");
    cap_ = window_ + block_;
    theta_scale_ = std::pow(theta, -2.f / float(hd_));
    n_vocab_ = n_vocab;
    head_out_ = head_n_out;
    if (head_n_in != N_ || head_n_out < n_vocab || !head_w_dev)
        throw std::runtime_error("dflash2: the target head's shape does not match the drafter");
    if (head_type != kTypeF32 && head_type != kTypeBF16 && !kernels::native_mmvq_supported((int) head_type))
        throw std::runtime_error("dflash2: the target output head has an unsupported matrix type " +
                                 std::to_string(head_type));
    if (mask_token_ >= n_vocab) throw std::runtime_error("dflash2: the mask token is outside the vocabulary");
    if (!mask_emb_host) throw std::runtime_error("dflash2: no mask token embedding");

    const MetaValue* tl = dg.get("dflash.target_layers");
    if (!tl || tl->type != MetaType::ARRAY || tl->items.empty())
        throw std::runtime_error("dflash2: the drafter GGUF has no dflash.target_layers");
    taps_ = (int) tl->items.size();
    tap_layers_.clear();
    for (const MetaValue& v : tl->items) {
        if (!v.is_num()) throw std::runtime_error("dflash2: bad dflash.target_layers");
        const int one_based = (int) v.u;
        if (one_based < 1) throw std::runtime_error("dflash2: dflash.target_layers is not 1-based");
        tap_layers_.push_back(one_based - 1);
    }

    head_ = {head_w_dev, head_type, head_n_in, head_n_out};
    mask_emb_.assign(mask_emb_host, mask_emb_host + N_);
    emb_host_.resize((size_t) block_ * N_);

    const auto tensor = [&](const char* name) -> const TensorInfo& {
        const TensorInfo* t = dg.find(name);
        if (!t) throw std::runtime_error(std::string("dflash2: the drafter GGUF has no tensor ") + name);
        return *t;
    };
    const auto mat = [&](const char* name, int n_in, int n_out) -> Mat {
        const TensorInfo& t = tensor(name);
        if (t.shape.size() < 2 || (int) t.shape[0] != n_in || (int) t.shape[1] != n_out)
            throw std::runtime_error(std::string("dflash2: ") + name + " is " + shape_of(t) + ", expected [" +
                                     std::to_string(n_in) + ", " + std::to_string(n_out) + "]");
        if (t.type != kTypeF32 && t.type != kTypeBF16 && !kernels::native_mmvq_supported((int) t.type))
            throw std::runtime_error(std::string("dflash2: ") + name + " has unsupported type " + t.type_name());
        const size_t bytes = dg.payload(t);
        void* p = dev_alloc(bytes + kTail, name);
        ck(cudaMemcpyAsync(p, dg.data(t), bytes, cudaMemcpyHostToDevice, cs(stream)), "dflash2 weight");
        ck(cudaMemsetAsync((uint8_t*) p + bytes, 0, kTail, cs(stream)), "dflash2 weight tail");
        return {p, t.type, n_in, n_out};
    };
    const auto fvec = [&](const char* name, size_t n) -> const float* {
        const TensorInfo& t = tensor(name);
        if (t.type != kTypeF32 || t.elements() != n)
            throw std::runtime_error(std::string("dflash2: ") + name + " is not F32 with " + std::to_string(n) + " values");
        float* p = (float*) dev_alloc(n * sizeof(float) + kTail, name);
        ck(cudaMemcpyAsync(p, dg.data(t), n * sizeof(float), cudaMemcpyHostToDevice, cs(stream)), "dflash2 vector");
        ck(cudaMemsetAsync((uint8_t*) p + n * sizeof(float), 0, kTail, cs(stream)), "dflash2 vector tail");
        return p;
    };
    const auto codebook = [&](const char* name) -> const uint8_t* {
        const TensorInfo& t = tensor(name);
        if (t.type != 2 || t.shape.size() < 2 || (int) t.shape[0] != rank_ || (int) t.shape[1] < n_vocab_)
            throw std::runtime_error(std::string("dflash2: ") + name + " must be Q4_0 [" + std::to_string(rank_) + ", " +
                                     std::to_string(n_vocab_) + "+], it is " + shape_of(t));
        return dg.data(t);
    };

    hidden_norm_ = fvec("enc.output_norm.weight", (size_t) N_);
    final_norm_ = fvec("output_norm.weight", (size_t) N_);
    fc_ = mat("fc.weight", taps_ * N_, N_);
    sel_h_ = mat("selector_hidden.weight", N_, rank_);
    pred_cb_ = codebook("selector_predecessor.weight");
    succ_cb_ = codebook("selector_successor.weight");
    cb_row_bytes_ = (size_t) rank_ / 32 * 18;

    layers_.assign((size_t) n_layer_, Layer{});
    const size_t kd = (size_t) n_kv_ * hd_;
    for (int l = 0; l < n_layer_; ++l) {
        Layer& L = layers_[(size_t) l];
        const std::string b = "blk." + std::to_string(l) + ".";
        const auto nm = [&](const char* s) { return b + s; };
        L.attn_norm = fvec(nm("attn_norm.weight").c_str(), (size_t) N_);
        L.ffn_norm = fvec(nm("ffn_norm.weight").c_str(), (size_t) N_);
        L.q_norm = fvec(nm("attn_q_norm.weight").c_str(), (size_t) hd_);
        L.k_norm = fvec(nm("attn_k_norm.weight").c_str(), (size_t) hd_);
        L.attn_base = fvec(nm("attn_conv_base").c_str(), 4 * (size_t) N_);
        L.ffn_base = fvec(nm("ffn_conv_base").c_str(), 4 * (size_t) N_);
        L.wq = mat(nm("attn_q.weight").c_str(), N_, n_head_ * hd_);
        L.wk = mat(nm("attn_k.weight").c_str(), N_, n_kv_ * hd_);
        L.wv = mat(nm("attn_v.weight").c_str(), N_, n_kv_ * hd_);
        L.wo = mat(nm("attn_output.weight").c_str(), n_head_ * hd_, N_);
        L.gate = mat(nm("ffn_gate.weight").c_str(), N_, n_ff_);
        L.up = mat(nm("ffn_up.weight").c_str(), N_, n_ff_);
        L.down = mat(nm("ffn_down.weight").c_str(), n_ff_, N_);
        L.attn_conv_proj = mat(nm("attn_conv_proj.weight").c_str(), N_, dyn_dim_);
        L.ffn_conv_proj = mat(nm("ffn_conv_proj.weight").c_str(), N_, dyn_dim_);
        L.k_ring.resize((size_t) n_slots_);
        L.v_ring.resize((size_t) n_slots_);
        for (int s = 0; s < n_slots_; ++s) {
            L.k_ring[(size_t) s] = (uint16_t*) dev_alloc((size_t) cap_ * kd * sizeof(uint16_t), "dflash2 k ring");
            L.v_ring[(size_t) s] = (uint16_t*) dev_alloc((size_t) cap_ * kd * sizeof(uint16_t), "dflash2 v ring");
            ck(cudaMemsetAsync(L.k_ring[(size_t) s], 0, (size_t) cap_ * kd * sizeof(uint16_t), cs(stream)),
               "dflash2 k ring");
            ck(cudaMemsetAsync(L.v_ring[(size_t) s], 0, (size_t) cap_ * kd * sizeof(uint16_t), cs(stream)),
               "dflash2 v ring");
        }
    }

    const int R = std::max(kContextChunk, block_);
    const auto fbuf = [&](size_t n, const char* what) { return (float*) dev_alloc(n * sizeof(float), what); };
    x_ = fbuf((size_t) R * N_, "dflash2 x");
    xn_ = fbuf((size_t) R * N_, "dflash2 xn");
    conv_ = fbuf((size_t) R * N_, "dflash2 conv");
    tmp_ = fbuf((size_t) R * N_, "dflash2 tmp");
    fn_ = fbuf((size_t) block_ * N_, "dflash2 fn");
    dyn_ = fbuf((size_t) block_ * dyn_dim_, "dflash2 dyn");
    qraw_ = fbuf((size_t) block_ * n_head_ * hd_, "dflash2 qraw");
    qn_ = fbuf((size_t) block_ * n_head_ * hd_, "dflash2 qn");
    ao_ = fbuf((size_t) block_ * n_head_ * hd_, "dflash2 ao");
    kraw_ = fbuf((size_t) R * n_kv_ * hd_, "dflash2 kraw");
    kn_ = fbuf((size_t) R * n_kv_ * hd_, "dflash2 kn");
    v_ = fbuf((size_t) R * n_kv_ * hd_, "dflash2 v");
    gate_ = fbuf((size_t) block_ * n_ff_, "dflash2 gate");
    up_ = fbuf((size_t) block_ * n_ff_, "dflash2 up");
    swi_ = fbuf((size_t) block_ * n_ff_, "dflash2 swiglu");
    score_ = fbuf((size_t) block_ * n_head_ * cap_, "dflash2 attention score");
    logits_ = fbuf((size_t) (block_ - 1) * head_out_, "dflash2 logits");
    hp_ = fbuf((size_t) (block_ - 1) * rank_, "dflash2 selector hidden");
    top_val_ = fbuf((size_t) (block_ - 1) * top_k_, "dflash2 top values");
    top_idx_ = (int32_t*) dev_alloc((size_t) (block_ - 1) * top_k_ * sizeof(int32_t), "dflash2 top ids");
    const size_t q8_need = std::max<size_t>({8 * kernels::native_q8_1_bytes(taps_ * N_),
                                             8 * kernels::native_q8_1_bytes(N_),
                                             8 * kernels::native_q8_1_bytes(n_ff_)});
    const size_t mmq_need = Mmq::q8_bytes(kContextChunk, taps_ * N_);
    q8x_bytes_ = std::max(q8_need, mmq_need);
    q8x_ = dev_alloc(q8x_bytes_, "dflash2 quant scratch");
    // the interleaved copy the head's 1-8 rows take through native_mmvq_il
    xil_ = dev_alloc(kernels::native_q8_1_il_bytes((N_ + 255) / 256 * 256, 8), "dflash2 il scratch");
    mmq_ = new Mmq();

    ck(cudaStreamSynchronize(cs(stream)), "dflash2 load");
    std::fprintf(stderr, "strata-poly: the DFlash-2 drafter loaded (%d layers, block %d, %d taps, %d slots, %.2f GiB)\n",
                 n_layer_, block_, taps_, n_slots_, (double) vram_bytes_ / (1024.0 * 1024.0 * 1024.0));
}

void DFlash2::reset() {
    cudaDeviceSynchronize();   // the engine's stream is not the legacy one: let the queued launches finish first
    const size_t bytes = (size_t) cap_ * n_kv_ * hd_ * sizeof(uint16_t);
    for (const Layer& L : layers_) {
        for (uint16_t* p : L.k_ring)
            if (p) cudaMemset(p, 0, bytes);
        for (uint16_t* p : L.v_ring)
            if (p) cudaMemset(p, 0, bytes);
    }
    caches_.assign((size_t) std::max(n_slots_, 1), DraftCache{});
}

void DFlash2::reset_slot(int slot, void* stream) {
    if (slot < 0 || slot >= n_slots_) throw std::logic_error("dflash2: reset_slot: no such sequence");
    const size_t bytes = (size_t) cap_ * n_kv_ * hd_ * sizeof(uint16_t);
    for (const Layer& L : layers_) {
        if (L.k_ring[(size_t) slot])
            ck(cudaMemsetAsync(L.k_ring[(size_t) slot], 0, bytes, cs(stream)), "dflash2 reset k ring");
        if (L.v_ring[(size_t) slot])
            ck(cudaMemsetAsync(L.v_ring[(size_t) slot], 0, bytes, cs(stream)), "dflash2 reset v ring");
    }
    caches_[(size_t) slot] = DraftCache{};
}

void DFlash2::copy_slot(int from, int to, void* stream) {
    if (from < 0 || from >= n_slots_ || to < 0 || to >= n_slots_)
        throw std::logic_error("dflash2: copy_slot: no such sequence");
    if (from == to) return;
    const size_t bytes = (size_t) cap_ * n_kv_ * hd_ * sizeof(uint16_t);
    for (const Layer& L : layers_) {
        ck(cudaMemcpyAsync(L.k_ring[(size_t) to], L.k_ring[(size_t) from], bytes, cudaMemcpyDeviceToDevice,
                           cs(stream)),
           "dflash2 copy k ring");
        ck(cudaMemcpyAsync(L.v_ring[(size_t) to], L.v_ring[(size_t) from], bytes, cudaMemcpyDeviceToDevice,
                           cs(stream)),
           "dflash2 copy v ring");
    }
    caches_[(size_t) to] = DraftCache{};
}

void DFlash2::linear(const Mat& w, const float* x, float* y, int rows, void* stream) {
    if (rows <= 0 || !w.p) return;
    if (w.type == kTypeF32) {
        gemv_f32((const float*) w.p, x, y, w.n_in, w.n_out, w.n_out, rows, stream);
        return;
    }
    if (w.type == kTypeBF16) {
        gemv_bf16((const uint16_t*) w.p, x, y, w.n_in, w.n_out, w.n_out, rows, stream);
        return;
    }
    // a block has 16 rows: Mmq's tensor cores read a Q4_0 matrix once there, while native_mmvq takes two
    // launches of 8 columns (the context's chunks use Mmq as well; the head's few rows stay on native_mmvq)
    if (mmq_ && rows >= 16 && Mmq::fits((int) w.type, w.n_out, w.n_in)) {
        Mmq::quantize(x, nullptr, q8x_, (int) w.type, w.n_in, w.n_in, rows, stream);
        mmq_->mul(w.p, (int) w.type, w.n_out, w.n_in, 0, 1, q8x_, nullptr, nullptr, rows, rows, y, w.n_out, stream);
        return;
    }
    // the few head rows: the interleaved small-batch kernels, bitwise the same output as native_mmvq
    if (g_mmvq_il_ && xil_ && rows >= 1 && rows <= 8 && w.n_in % 256 == 0 &&
        kernels::native_mmvq_il_supported((int) w.type, rows, w.n_out)) {
        if (rows >= 2)
            kernels::native_quantize_q8_1_il(x, q8x_, xil_, w.n_in, rows, stream);
        else
            kernels::native_quantize_q8_1(x, q8x_, w.n_in, 1, stream);
        kernels::native_mmvq_il((int) w.type, w.p, q8x_, xil_, y, w.n_in, w.n_out, rows, stream);
        return;
    }
    const size_t per = kernels::native_q8_1_bytes(w.n_in);
    for (int at = 0; at < rows; at += 8) {
        const int c = std::min(8, rows - at);
        kernels::native_quantize_q8_1(x + (size_t) at * w.n_in, q8x_, w.n_in, c, stream);
        kernels::native_mmvq((int) w.type, w.p, q8x_, y + (size_t) at * w.n_out, w.n_in, w.n_out, c, stream);
    }
}

void DFlash2::ring_store(const float* x, uint16_t* ring, int width, int64_t pos, int n, void* stream) {
    int left = n;
    const float* src = x;
    int64_t p = pos;
    while (left > 0) {
        const int at = (int) (p % cap_);
        const int m = std::min(left, cap_ - at);
        store_f16(src, ring, width, at, m, stream);
        src += (size_t) m * width;
        p += m;
        left -= m;
    }
}

void DFlash2::context(int slot, const float* taps_dev, int n, int64_t pos0, void* stream) {
    if (!fc_.p) throw std::runtime_error("dflash2: context before load");
    if (slot < 0 || slot >= n_slots_) throw std::logic_error("dflash2: context: no such sequence");
    if (n <= 0) return;
    if (n_vocab_ <= 0 || cap_ <= 0) throw std::runtime_error("dflash2: context before load");
    const int tap_n = taps_ * N_;
    const size_t kd = (size_t) n_kv_ * hd_;
    for (int at = 0; at < n; at += kContextChunk) {
        const int m = std::min(kContextChunk, n - at);
        const float* taps = taps_dev + (size_t) at * tap_n;
        const int64_t p0 = pos0 + at;
        linear(fc_, taps, x_, m, stream);
        rms_norm(x_, hidden_norm_, xn_, N_, m, eps_, stream);
        for (Layer& L : layers_) {
            linear(L.wk, xn_, kraw_, m, stream);
            linear(L.wv, xn_, v_, m, stream);
            head_norm_rope(kraw_, hd_, L.k_norm, kn_, hd_, n_kv_, hd_, theta_scale_, p0, m, eps_, stream);
            ring_store(kn_, L.k_ring[(size_t) slot], (int) kd, p0, m, stream);
            ring_store(v_, L.v_ring[(size_t) slot], (int) kd, p0, m, stream);
        }
    }
}

void DFlash2::select_path(int slot, int d, int32_t anchor, const float* hp, const float* topv, const int32_t* topi) {
    DraftCache& c = caches_[(size_t) slot];
    std::vector<float> pred_row((size_t) rank_);
    std::vector<float> scores((size_t) top_k_);
    int32_t prev = anchor;
    for (int p = 0; p < d; ++p) {
        const float* hpr = hp + (size_t) p * rank_;
        const uint8_t* pred = pred_cb_ + (size_t) prev * cb_row_bytes_;
        q4_row_f32(pred, rank_, pred_row.data());
        int best = -1;
        float best_s = -INFINITY;
        int32_t best_id = 0;
        for (int k = 0; k < top_k_; ++k) {
            const int32_t cand = topi[(size_t) p * top_k_ + k];
            if (cand < 0 || cand >= n_vocab_) {
                scores[(size_t) k] = -INFINITY;
                continue;
            }
            const uint8_t* succ = succ_cb_ + (size_t) cand * cb_row_bytes_;
            float dot = 0.f;
            for (int r = 0; r < rank_; ++r) dot = fmaf(hpr[r] * pred_row[(size_t) r], q4_at(succ, r), dot);
            const float sc = topv[(size_t) p * top_k_ + k] + dot;
            scores[(size_t) k] = sc;
            if (best < 0 || sc > best_s || (sc == best_s && cand < best_id)) {
                best = k;
                best_s = sc;
                best_id = cand;
            }
        }
        if (best < 0) {
            c.ids[(size_t) p] = 0;
            c.probs[(size_t) p] = 0.f;
            prev = 0;
            continue;
        }
        double z = 0.0;
        for (int k = 0; k < top_k_; ++k)
            if (scores[(size_t) k] > -INFINITY) z += std::exp(double(scores[(size_t) k] - best_s));
        c.ids[(size_t) p] = best_id;
        c.probs[(size_t) p] = z > 0.0 ? float(1.0 / z) : 0.f;
        prev = best_id;
    }
}

int32_t DFlash2::draft(int slot, int32_t anchor, const float* anchor_emb_host, int64_t pos, int i, int max_drafts,
                       float* prob, void* stream) {
    if (!fc_.p) throw std::runtime_error("dflash2: draft before load");
    if (slot < 0 || slot >= n_slots_) throw std::logic_error("dflash2: draft: no such sequence");
    DraftCache& c = caches_[(size_t) slot];
    if (i == 0) {
        const int d = std::clamp(max_drafts, 1, block_ - 1);
        if (!anchor_emb_host) throw std::runtime_error("dflash2: no anchor embedding");
        std::memcpy(emb_host_.data(), anchor_emb_host, (size_t) N_ * sizeof(float));
        for (int r = 1; r < block_; ++r)
            std::memcpy(emb_host_.data() + (size_t) r * N_, mask_emb_.data(), (size_t) N_ * sizeof(float));
        ck(cudaMemcpyAsync(x_, emb_host_.data(), (size_t) block_ * N_ * sizeof(float), cudaMemcpyHostToDevice,
                           cs(stream)),
           "dflash2 embedding");

        const int B = block_;
        const size_t kd = (size_t) n_kv_ * hd_;
        const float scale = 1.f / std::sqrt(float(hd_));
        const int64_t s = pos;
        for (Layer& L : layers_) {
            rms_norm(x_, L.attn_norm, xn_, N_, B, eps_, stream);
            linear(L.attn_conv_proj, xn_, dyn_, B, stream);
            df2_conv_prepare_kernel<<<dim3((N_ + 255) / 256, B), 256, 0, cs(stream)>>>(
                xn_, dyn_, dyn_dim_, L.attn_base, conv_, N_, group_, B);
            linear(L.wq, conv_, qraw_, B, stream);
            linear(L.wk, conv_, kraw_, B, stream);
            linear(L.wv, conv_, v_, B, stream);
            head_norm_rope(qraw_, hd_, L.q_norm, qn_, hd_, n_head_, hd_, theta_scale_, s, B, eps_, stream);
            head_norm_rope(kraw_, hd_, L.k_norm, kn_, hd_, n_kv_, hd_, theta_scale_, s, B, eps_, stream);
            ring_store(kn_, L.k_ring[(size_t) slot], (int) kd, s, B, stream);
            ring_store(v_, L.v_ring[(size_t) slot], (int) kd, s, B, stream);
            attend(qn_, L.k_ring[(size_t) slot], L.v_ring[(size_t) slot], s, B, score_, B, ao_, hd_, n_head_, n_kv_,
                   scale, stream, window_, cap_, true);
            linear(L.wo, ao_, tmp_, B, stream);
            df2_conv_finish_add_kernel<<<dim3((N_ + 255) / 256, B), 256, 0, cs(stream)>>>(
                tmp_, dyn_, dyn_dim_, 2 * groups_, L.attn_base + 2 * (size_t) N_, x_, N_, group_, B);

            rms_norm(x_, L.ffn_norm, xn_, N_, B, eps_, stream);
            linear(L.ffn_conv_proj, xn_, dyn_, B, stream);
            df2_conv_prepare_kernel<<<dim3((N_ + 255) / 256, B), 256, 0, cs(stream)>>>(
                xn_, dyn_, dyn_dim_, L.ffn_base, conv_, N_, group_, B);
            linear(L.gate, conv_, gate_, B, stream);
            linear(L.up, conv_, up_, B, stream);
            swiglu_clamp(gate_, up_, swi_, (int) ((size_t) B * n_ff_), INFINITY, stream);
            linear(L.down, swi_, tmp_, B, stream);
            df2_conv_finish_add_kernel<<<dim3((N_ + 255) / 256, B), 256, 0, cs(stream)>>>(
                tmp_, dyn_, dyn_dim_, 2 * groups_, L.ffn_base + 2 * (size_t) N_, x_, N_, group_, B);
        }
        rms_norm(x_, final_norm_, fn_, N_, B, eps_, stream);
        linear(head_, fn_ + N_, logits_, d, stream);
        df2_topk_kernel<<<d, 256, 0, cs(stream)>>>(logits_, head_out_, n_vocab_, top_val_, top_idx_);
        linear(sel_h_, fn_ + N_, hp_, d, stream);
        ck(cudaStreamSynchronize(cs(stream)), "dflash2 draft");

        std::vector<float> hp_h((size_t) d * rank_), tv_h((size_t) d * top_k_);
        std::vector<int32_t> ti_h((size_t) d * top_k_);
        ck(cudaMemcpy(hp_h.data(), hp_, hp_h.size() * sizeof(float), cudaMemcpyDeviceToHost), "dflash2 hp");
        ck(cudaMemcpy(tv_h.data(), top_val_, tv_h.size() * sizeof(float), cudaMemcpyDeviceToHost), "dflash2 top");
        ck(cudaMemcpy(ti_h.data(), top_idx_, ti_h.size() * sizeof(int32_t), cudaMemcpyDeviceToHost), "dflash2 ids");
        c.ids.assign((size_t) d, 0);
        c.probs.assign((size_t) d, 0.f);
        select_path(slot, d, anchor, hp_h.data(), tv_h.data(), ti_h.data());
        c.d = d;
        c.pos = pos;
        c.anchor = anchor;
    }
    if (i < 0 || i >= c.d) {
        if (prob) *prob = 0.f;
        return 0;
    }
    if (prob) *prob = c.probs[(size_t) i];
    return c.ids[(size_t) i];
}

int DFlash2::draft_all(int slot, int32_t anchor, const float* anchor_emb_host, int64_t pos, int max_drafts,
                       int32_t* ids, float* probs, void* stream) {
    if (slot < 0 || slot >= n_slots_) throw std::logic_error("dflash2: draft_all: no such sequence");
    const int want = std::clamp(max_drafts, 1, block_ - 1);
    draft(slot, anchor, anchor_emb_host, pos, 0, want, nullptr, stream);
    const DraftCache& c = caches_[(size_t) slot];
    const int n = std::min(want, c.d);
    for (int i = 0; i < n; ++i) {
        if (ids) ids[i] = c.ids[(size_t) i];
        if (probs) probs[i] = c.probs[(size_t) i];
    }
    return n;
}

}  // namespace strata::poly
