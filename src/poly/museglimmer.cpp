// src/poly/museglimmer.cpp - the layers of Muse-Glimmer 1.5 30B.  The reference for the math is llama.cpp's
// muse-glimmer graph (src/models/muse-glimmer.cpp).
#include "museglimmer.hpp"

#include "mmq.hpp"
#include "runtime.hpp"
#include "strata/poly/kernels.hpp"
#include "strata/kernels/cvec.hpp"
#include "strata/kernels/native_mmvq.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace strata::poly {
namespace {

// llama.cpp's post_norm_eps: the post-attention and post-FFN norms use it, not the model's RMS epsilon.
constexpr float kPostNormEps = 1e-8f;
constexpr size_t kScoreFloats = size_t(16) << 20;   // the attention's scores of the tokens it takes at a time
constexpr size_t kQ8WorkRows = 2048;                // a q8 prompt batch's K/V rows dequantized at a time

}  // namespace

void MuseGlimmer::begin_pass() {
    blocks_.assign(layers_.size(), Block{});
}

void MuseGlimmer::load_geometry() {
    load_shape();
    auto find = [&](const char* key) { return meta_in(*gg_, key); };
    auto need = [](bool ok, const char* what) {
        if (!ok) throw std::runtime_error(std::string("unsupported model: ") + what);
    };
    auto must = [&](const char* key) -> const MetaValue& {
        const MetaValue* v = find(key);
        need(v != nullptr, key);
        return *v;
    };
    gelu_ = false;   // the FFN is SwiGLU: silu(gate) * up
    if (const char* v = std::getenv("STRATA_POLY_MMQ_ROWS"); v && *v)
        mmq_rows_ = std::max(2, std::atoi(v));   // a window's few rows through Mmq (unrecorded launches)
    n_head_ = shape_i("attention.head_count");
    n_kv_ = shape_i("attention.head_count_kv");
    head_dim_ = shape_i("attention.key_length");
    need(shape_i("attention.value_length") == head_dim_, "the attention's keys and values differ in length");
    need(n_head_ > 0 && n_head_ <= 256 && n_kv_ > 0 && n_head_ % n_kv_ == 0,
         "bad attention.head_count or head_count_kv");
    need(head_dim_ > 0 && head_dim_ % 2 == 0 && head_dim_ <= 256, "bad attention.key_length");
    need(opt_.kv_format != KvFmt::kQ8_0 || (n_kv_ * head_dim_) % 32 == 0,
         "--kv q8_0 needs n_kv*head_dim to be a multiple of 32 (ggml QK8_0)");
    n_rot_ = head_dim_;
    window_ = shape_i("attention.sliding_window");
    need(window_ > 0, "bad attention.sliding_window");
    base_full_ = shape_f("rope.freq_base");
    const MetaValue* base_swa = find("rope.freq_base_swa");
    base_swa_ = base_swa ? (float) base_swa->f : base_full_;
    const MetaValue* cap = find("final_logit_softcapping");
    softcap_ = cap ? (float) cap->f : 0.f;
    const MetaValue* ls = find("logit_scale");
    logit_scale_ = ls ? (float) ls->f : 1.f;

    // the sliding-window pattern: a value a layer (1: the layer attends a window), or a period repeated with the
    // last layer of each period the full one (llama.cpp's set_swa_pattern)
    const MetaValue& pattern = must("attention.sliding_window_pattern");
    swa_.assign((size_t) n_layer_, 0);
    if (pattern.type == MetaType::ARRAY) {
        need(pattern.items.size() >= (size_t) n_layer_,
             "attention.sliding_window_pattern has no value for every layer");
        for (int il = 0; il < n_layer_; ++il) swa_[(size_t) il] = pattern.items[(size_t) il].u != 0;
    } else {
        const int period = (int) pattern.u;
        need(period > 0, "bad attention.sliding_window_pattern");
        for (int il = 0; il < n_layer_; ++il) swa_[(size_t) il] = (il + 1) % period != 0;
    }

    n_ff_ = shape_i("feed_forward_length");
    need(n_ff_ > 0 && n_ff_ % 32 == 0, "bad feed_forward_length");

    // SwiGLU has no limits to clamp to
    clamp_exp_.assign((size_t) n_layer_, INFINITY);
    clamp_shexp_ = clamp_exp_;
}

void MuseGlimmer::load_layer(int il) {
    Layer& L = layers_[(size_t) il];
    Block& B = blocks_[(size_t) il];
    auto f32 = [&](const char* n, int64_t a, int64_t b = 1) { return upload(tensor(il, n), blk(il, n), a, b, kF32); };
    auto mat = [&](const char* n, int64_t a, int64_t b) { return upload(tensor(il, n), blk(il, n), a, b, kAnyMat); };
    B.swa = swa_[(size_t) il] != 0;
    B.theta_scale = std::pow(B.swa ? base_swa_ : base_full_, -2.f / (float) n_rot_);
    L.fixed = true;   // the attention's launches read the position on the card when they are recorded

    L.attn_norm = f32("attn_norm.weight", n_embd_);
    B.wq = mat("attn_q.weight", n_embd_, (int64_t) n_head_ * head_dim_);
    B.wk = mat("attn_k.weight", n_embd_, (int64_t) n_kv_ * head_dim_);
    B.wv = mat("attn_v.weight", n_embd_, (int64_t) n_kv_ * head_dim_);
    B.wo = mat("attn_output.weight", (int64_t) n_head_ * head_dim_, n_embd_);
    attach_lora(B.wo, il, "attn_output.weight");
    B.q_norm = f32("attn_q_norm.weight", head_dim_);
    B.k_norm = f32("attn_k_norm.weight", head_dim_);
    B.gate = mat("attn_gate.weight", n_embd_, (int64_t) n_head_ * head_dim_);
    B.post_attn = f32("post_attention_norm.weight", n_embd_);

    L.ffn_norm = f32("ffn_norm.weight", n_embd_);
    B.ffn_gate = mat("ffn_gate.weight", n_embd_, n_ff_);
    B.ffn_up = mat("ffn_up.weight", n_embd_, n_ff_);
    B.ffn_down = mat("ffn_down.weight", n_ff_, n_embd_);
    attach_lora(B.ffn_down, il, "ffn_down.weight");
    B.post_ffn = f32("post_ffw_norm.weight", n_embd_);
}

int MuseGlimmer::widest() const { return std::max(n_embd_, n_ff_); }

// The caches: a full layer keeps a row a position, a window layer a ring of the rows a call can read.
void MuseGlimmer::alloc_caches() {
    ring_ = std::min(opt_.max_context, window_ + rows_);
    keep_ = std::min(window_, ring_);
    const bool q8 = opt_.kv_format == KvFmt::kQ8_0;
    const size_t crow = (size_t) n_kv_ * head_dim_, srow = (size_t) n_kv_ * (head_dim_ / 32) * sizeof(uint16_t);
    if (q8) {
        size_t rings = 0;   // a window layer's rows are a ring, whatever the sequence's length
        for (const Block& B : blocks_)
            if (B.swa) rings += 2 * (size_t) ring_ * (crow + srow);
        uint8_t* p = rings ? (uint8_t*) seq_alloc(rings, "the attention cache") : nullptr;
        for (int il = 0; il < (int) blocks_.size(); ++il) {
            Block& B = blocks_[(size_t) il];
            if (!runs(il)) continue;
            if (B.swa) {
                B.k_codes = (int8_t*) p; p += (size_t) ring_ * crow;
                B.k_scales = (uint16_t*) p; p += (size_t) ring_ * srow;
                B.v_codes = (int8_t*) p; p += (size_t) ring_ * crow;
                B.v_scales = (uint16_t*) p; p += (size_t) ring_ * srow;
            } else {
                B.k_codes = (int8_t*) kv_alloc(crow, 1);
                B.k_scales = (uint16_t*) kv_alloc(srow, 1);
                B.v_codes = (int8_t*) kv_alloc(crow, 1);
                B.v_scales = (uint16_t*) kv_alloc(srow, 1);
            }
        }
        chunk_ = (int) std::clamp<size_t>(kScoreFloats / ((size_t) n_head_ * opt_.max_context), 1, (size_t) rows_);
        return;
    }
    size_t rings = 0;   // a window layer's rows are a ring, whatever the sequence's length
    for (const Block& B : blocks_)
        if (B.swa) rings += 2 * (size_t) ring_ * (size_t) n_kv_ * head_dim_;
    uint16_t* kv = rings ? (uint16_t*) seq_alloc(rings * sizeof(uint16_t), "the attention cache") : nullptr;
    for (int il = 0; il < (int) blocks_.size(); ++il) {
        Block& B = blocks_[(size_t) il];
        if (!runs(il)) continue;
        const size_t row = (size_t) n_kv_ * head_dim_;
        if (B.swa) {
            B.keys = kv;
            kv += (size_t) ring_ * row;
            B.vals = kv;
            kv += (size_t) ring_ * row;
        } else {
            B.keys = (uint16_t*) kv_alloc(row * sizeof(uint16_t), 1);
            B.vals = (uint16_t*) kv_alloc(row * sizeof(uint16_t), 1);
        }
    }
    chunk_ = (int) std::clamp<size_t>(kScoreFloats / ((size_t) n_head_ * opt_.max_context), 1, (size_t) rows_);
}

// Per-token buffers hold rows_ tokens, row after row.
void MuseGlimmer::assign_scratch() {
    const size_t n = (size_t) rows_, hq = n * (size_t) n_head_ * head_dim_, kv = n * (size_t) n_kv_ * head_dim_;
    qraw_ = fbuf(hq);
    q_ = fbuf(hq);
    kraw_ = fbuf(kv);
    k_ = fbuf(kv);
    v_ = fbuf(kv);
    att_ = fbuf(hq);
    score_ = fbuf((size_t) chunk_ * n_head_ * opt_.max_context);
    if (rows_ >= kStageRows) awork_ = fbuf(hq + hq / 2 + 1 + 3 * n * n_head_);   // a prompt batch's attention
    if (rows_ >= kStageRows && opt_.kv_format == KvFmt::kQ8_0) {
        // a q8 prompt batch's K and V blocks dequantized to fp16, side by side (kwork | vwork)
        work_halves_ = kQ8WorkRows * (size_t) n_kv_ * head_dim_;
        q8w_ = fbuf((2 * work_halves_ + 1) / 2);
    }
}

// The last keep_ positions before `pos` as runs of a ring's rows: f(the run's place among the keep_, its first
// ring row, its rows).  A position before the sequence's start has no run.
template <class F>
void MuseGlimmer::window_runs(int64_t pos, F&& f) const {
    for (int64_t p = std::max<int64_t>(0, pos - keep_); p < pos;) {
        const int64_t at = p % ring_, m = std::min<int64_t>(pos - p, ring_ - at);
        f((size_t) (p - (pos - keep_)), (size_t) at, (size_t) m);
        p += m;
    }
}

// What a window layer has of the sequence: the rows the next token attends.
size_t MuseGlimmer::extra_bytes() const {
    const bool q8 = opt_.kv_format == KvFmt::kQ8_0;
    const size_t crow = (size_t) n_kv_ * head_dim_, srow = (size_t) n_kv_ * (head_dim_ / 32) * sizeof(uint16_t);
    size_t b = 0;
    for (const Block& B : blocks_)
        if (B.swa) b += q8 ? 2 * (size_t) keep_ * (crow + srow) : 2 * (size_t) keep_ * (size_t) n_kv_ * head_dim_ * sizeof(uint16_t);
    return b;
}

// A window layer's rows, behind the recurrent state (which this architecture has none of) and the window layers
// before it.
void MuseGlimmer::save_layer(int il, int64_t pos, uint8_t* dst) {
    const Block& B = blocks_[(size_t) il];
    if (!B.swa) return;
    const bool q8 = opt_.kv_format == KvFmt::kQ8_0;
    const size_t crow = (size_t) n_kv_ * head_dim_, srow = (size_t) n_kv_ * (head_dim_ / 32) * sizeof(uint16_t);
    const size_t per = q8 ? 2 * (crow + srow) : 2 * (size_t) n_kv_ * head_dim_ * sizeof(uint16_t);
    dst += state_n_ * sizeof(float);
    for (int j = 0; j < il; ++j)
        if (blocks_[(size_t) j].swa) dst += (size_t) keep_ * per;
    const auto save_part = [&](const void* cache, size_t row) {
        std::memset(dst, 0, (size_t) keep_ * row);   // the places of positions before the sequence's start
        window_runs(pos, [&](size_t slot, size_t at, size_t m) {
            ck(cudaMemcpy(dst + slot * row, (const uint8_t*) cache + at * row, m * row, cudaMemcpyDeviceToHost),
               "save state");
        });
        dst += (size_t) keep_ * row;
    };
    if (q8) {
        save_part(B.k_codes, crow);
        save_part(B.k_scales, srow);
        save_part(B.v_codes, crow);
        save_part(B.v_scales, srow);
    } else {
        const size_t row = (size_t) n_kv_ * head_dim_ * sizeof(uint16_t);
        save_part(B.keys, row);
        save_part(B.vals, row);
    }
}

void MuseGlimmer::load_extra(const uint8_t* src, int64_t pos) {
    const bool q8 = opt_.kv_format == KvFmt::kQ8_0;
    const size_t crow = (size_t) n_kv_ * head_dim_, srow = (size_t) n_kv_ * (head_dim_ / 32) * sizeof(uint16_t);
    const auto load_part = [&](void* cache, size_t row) {
        window_runs(pos, [&](size_t slot, size_t at, size_t m) {
            ck(cudaMemcpy((uint8_t*) cache + at * row, src + slot * row, m * row, cudaMemcpyHostToDevice),
               "load state");
        });
        src += (size_t) keep_ * row;
    };
    for (const Block& B : blocks_) {
        if (!B.swa) continue;
        if (q8) {
            load_part(B.k_codes, crow);
            load_part(B.k_scales, srow);
            load_part(B.v_codes, crow);
            load_part(B.v_scales, srow);
        } else {
            const size_t row = (size_t) n_kv_ * head_dim_ * sizeof(uint16_t);
            load_part(B.keys, row);
            load_part(B.vals, row);
        }
    }
}

// The recordings of a full layer's head are numbered by the rows they are sized for; a window layer's never
// reads more than its window.
int MuseGlimmer::head_key(int il, int n) const { return swa_[(size_t) il] ? 0 : room_key(n); }

// A sequence's rows are the full layers': a window layer's are part of its state (save_layer()).
size_t MuseGlimmer::card_row_bytes() const {
    const bool q8 = opt_.kv_format == KvFmt::kQ8_0;
    const size_t crow = (size_t) n_kv_ * head_dim_, srow = (size_t) n_kv_ * (head_dim_ / 32) * sizeof(uint16_t);
    size_t b = 0;
    for (const Block& B : blocks_)
        if (!B.swa) b += q8 ? 2 * (crow + srow) : 2 * (size_t) n_kv_ * head_dim_ * sizeof(uint16_t);
    return b;
}

void MuseGlimmer::save_card_rows(int64_t first, int64_t n, uint8_t* dst) {
    if (first < 0 || n < 0 || first + n > opt_.max_context)
        throw std::logic_error("save_rows: the rows are outside the context");
    ck(cudaStreamSynchronize(cs(st_)), "save rows");
    const bool q8 = opt_.kv_format == KvFmt::kQ8_0;
    if (q8) {
        const size_t crow = (size_t) n_kv_ * head_dim_, srow = (size_t) n_kv_ * (head_dim_ / 32) * sizeof(uint16_t);
        const size_t nc = (size_t) n * crow, ns = (size_t) n * srow;
        if (nc == 0) return;
        for (const Block& B : blocks_) {
            if (B.swa || !B.k_codes) continue;
            const auto take = [&](const void* p, size_t bytes) {
                ck(cudaMemcpy(dst, p, bytes, cudaMemcpyDeviceToHost), "save rows");
                dst += bytes;
            };
            take(B.k_codes + (size_t) first * crow, nc);
            take(B.k_scales + (size_t) first * (srow / sizeof(uint16_t)), ns);
            take(B.v_codes + (size_t) first * crow, nc);
            take(B.v_scales + (size_t) first * (srow / sizeof(uint16_t)), ns);
        }
        return;
    }
    const size_t row = (size_t) n_kv_ * head_dim_ * sizeof(uint16_t), bytes = (size_t) n * row;
    for (const Block& B : blocks_) {
        if (B.swa || bytes == 0) continue;
        for (const uint16_t* cache : {B.keys, B.vals}) {
            ck(cudaMemcpy(dst, (const uint8_t*) cache + (size_t) first * row, bytes, cudaMemcpyDeviceToHost),
               "save rows");
            dst += bytes;
        }
    }
}

void MuseGlimmer::load_card_rows(const uint8_t* src, int64_t from, int64_t count, int64_t first, int64_t n) {
    if (from < 0 || first < from || n < 0 || first + n > from + count || first + n > opt_.max_context)
        throw std::logic_error("load_rows: the rows are outside what was saved");
    cover(first + n);
    ck(cudaStreamSynchronize(cs(st_)), "load rows");
    const bool q8 = opt_.kv_format == KvFmt::kQ8_0;
    if (q8) {
        const size_t crow = (size_t) n_kv_ * head_dim_, srow = (size_t) n_kv_ * (head_dim_ / 32) * sizeof(uint16_t);
        const size_t skc = (size_t) (first - from) * crow, n_c = (size_t) n * crow, all_c = (size_t) count * crow;
        const size_t sks = (size_t) (first - from) * srow, n_s = (size_t) n * srow, all_s = (size_t) count * srow;
        if (n_c == 0) return;
        const size_t at_c = (size_t) first * crow, at_s = (size_t) first * srow;
        for (const Block& B : blocks_) {
            if (B.swa || !B.k_codes) continue;
            const auto put = [&](void* p, size_t skip, size_t bytes, size_t all) {
                ck(cudaMemcpy(p, src + skip, bytes, cudaMemcpyHostToDevice), "load rows");
                src += all;
            };
            put(B.k_codes + at_c, skc, n_c, all_c);
            put(B.k_scales + at_s / sizeof(uint16_t), sks, n_s, all_s);
            put(B.v_codes + at_c, skc, n_c, all_c);
            put(B.v_scales + at_s / sizeof(uint16_t), sks, n_s, all_s);
        }
        return;
    }
    const size_t row = (size_t) n_kv_ * head_dim_ * sizeof(uint16_t), bytes = (size_t) n * row;
    for (const Block& B : blocks_) {
        if (B.swa || bytes == 0) continue;
        for (uint16_t* cache : {B.keys, B.vals}) {
            ck(cudaMemcpy((uint8_t*) cache + (size_t) first * row, src + (size_t) (first - from) * row, bytes,
                          cudaMemcpyHostToDevice),
               "load rows");
            src += (size_t) count * row;
        }
    }
}

// n tokens' rows from position `pos` into a layer's cache.  A ring's rows may end and go on from its start.  A
// recorded launch stores them from the position at_ holds when it runs.
void MuseGlimmer::store(const float* x, uint16_t* cache, int8_t* codes, uint16_t* scales, const Block& B, int64_t pos,
                        int n) {
    const int width = n_kv_ * head_dim_;
    if (opt_.kv_format == KvFmt::kQ8_0) {
        if (recording_) return store_q8_at(x, codes, scales, width, at_, n, B.swa ? ring_ : 0, st_);
        if (!B.swa) return store_q8(x, codes, scales, width, pos, n, st_);
        const int at = (int) (pos % ring_), head = std::min(n, ring_ - at);
        store_q8(x, codes, scales, width, at, head, st_);
        if (head < n) store_q8(x + (size_t) head * width, codes, scales, width, 0, n - head, st_);
        return;
    }
    if (recording_) return store_f16_at(x, cache, width, at_, n, B.swa ? ring_ : 0, st_);
    if (!B.swa) return store_f16(x, cache, width, pos, n, st_);
    const int at = (int) (pos % ring_), head = std::min(n, ring_ - at);
    store_f16(x, cache, width, at, head, st_);
    if (head < n) store_f16(x + (size_t) head * width, cache, width, 0, n - head, st_);
}

// Queries and keys are normed a head; the sliding-window layers turn them by the position in the
// consecutive-pair layout, the full layers do not turn them at all (llama.cpp: rope_pattern = is_swa_impl, so
// has_rope() is false there and build_rope() returns the normed tensor as it is; the model's config says the
// same with layer_rope_theta = 0 for the full layers).  The values are stored as they are.  The attention
// output is multiplied by sigmoid(attn_gate . attn_in) before the output projection.
void MuseGlimmer::attn(Block& B, int64_t pos, int n) {
    if (rows_of_) return attn_rows(B, n);
    const long long* at = recording_ ? at_ : nullptr;   // a recorded launch: the tokens from what at_ holds
    const int rot = B.swa ? n_rot_ : 0;                 // the full layers: norm only, no rotary
    lin(B.wq, xn_, qraw_, n, xq_);
    head_norm_rope_pairs(qraw_, head_dim_, fp(B.q_norm), q_, head_dim_, n_head_, rot, B.theta_scale, pos, n,
                         rms_eps_, st_, at);
    lin(B.wk, xn_, kraw_, n, xq_);
    head_norm_rope_pairs(kraw_, head_dim_, fp(B.k_norm), k_, head_dim_, n_kv_, rot, B.theta_scale, pos, n,
                         rms_eps_, st_, at);
    lin(B.wv, xn_, v_, n, xq_);
    lin(B.gate, xn_, g_, n, xq_);   // the gate reads the pre-attention normed input
    store(k_, B.keys, B.k_codes, B.k_scales, B, pos, n);
    store(v_, B.vals, B.v_codes, B.v_scales, B, pos, n);
    const float scale = 1.f / std::sqrt((float) head_dim_);
    const int window = B.swa ? window_ : 0, ring = B.swa ? ring_ : 0;
    const bool q8 = opt_.kv_format == KvFmt::kQ8_0;
    // a prompt batch through cuBLAS; a few tokens with the kernels that give a token the same bits in any company
    if (n >= kStageRows) {
        uint16_t* kw = q8 ? (uint16_t*) q8w_ : nullptr;
        uint16_t* vw = q8 ? kw + work_halves_ : nullptr;
        attend_batch(blas_, q_, q8 ? nullptr : B.keys, q8 ? nullptr : B.vals, pos, n, score_,
                     (size_t) chunk_ * n_head_ * opt_.max_context, awork_, att_, head_dim_, n_head_, n_kv_, scale, st_,
                     window, ring, false, q8 ? Kvq8{B.k_codes, B.k_scales} : Kvq8{},
                     q8 ? Kvq8{B.v_codes, B.v_scales} : Kvq8{}, kw, vw, q8 ? work_halves_ : 0);
    } else {
        attend(q_, q8 ? nullptr : B.keys, q8 ? nullptr : B.vals, pos, n, score_, chunk_, att_, head_dim_, n_head_, n_kv_,
               scale, st_, window, ring, false, at,
               !at ? 0 : B.swa ? std::min(window_ + n - 1, opt_.max_context) : room(n), 0,
               q8 ? Kvq8{B.k_codes, B.k_scales} : Kvq8{}, q8 ? Kvq8{B.v_codes, B.v_scales} : Kvq8{});
    }
    mul_sigmoid(att_, g_, n_head_ * head_dim_, n, n_head_ * head_dim_, false, st_);
    lin(B.wo, att_, ao_, n);
}

// step()'s rows, each of its own sequence: the products for all of them at once, and a row at a time the turn (it
// takes one position and counts on from it), the stored keys and values and the attention, in the row's sequence.
void MuseGlimmer::attn_rows(Block& B, int n) {
    lin(B.wq, xn_, qraw_, n, xq_);
    lin(B.wk, xn_, kraw_, n, xq_);
    lin(B.wv, xn_, v_, n, xq_);
    lin(B.gate, xn_, g_, n, xq_);
    const float scale = 1.f / std::sqrt((float) head_dim_);
    const size_t hq = (size_t) n_head_ * head_dim_, kv = (size_t) n_kv_ * head_dim_;
    const int window = B.swa ? window_ : 0, ring = B.swa ? ring_ : 0;
    const int rot = B.swa ? n_rot_ : 0;   // the full layers: norm only, no rotary
    const bool q8 = opt_.kv_format == KvFmt::kQ8_0;
    // A speculative batch feeds each sequence several consecutive rows through one step: norm, store and attend
    // take the whole run at once, as a window does, instead of one row's kernels after another.
    for (int i = 0; i < n;) {
        const Row& r = rows_of_[i];
        int gn = 1;
        if (!recording_) {
            while (i + gn < n && rows_of_[i + gn].seq == r.seq && rows_of_[i + gn].pos == r.pos + gn) ++gn;
        }
        const long long* ai = at_ + 2 * i;
        const long long* aip = recording_ ? ai : nullptr;
        head_norm_rope_pairs(qraw_ + i * hq, head_dim_, fp(B.q_norm), q_ + i * hq, head_dim_, n_head_, rot,
                             B.theta_scale, r.pos, gn, rms_eps_, st_, aip);
        head_norm_rope_pairs(kraw_ + i * kv, head_dim_, fp(B.k_norm), k_ + i * kv, head_dim_, n_kv_, rot,
                             B.theta_scale, r.pos, gn, rms_eps_, st_, aip);
        Kvq8 kq{}, vq{};
        uint16_t* kc = nullptr;
        uint16_t* vc = nullptr;
        if (q8) {
            kq = { (const int8_t*) seq_buf(r.seq, B.k_codes), (const uint16_t*) seq_buf(r.seq, B.k_scales) };
            vq = { (const int8_t*) seq_buf(r.seq, B.v_codes), (const uint16_t*) seq_buf(r.seq, B.v_scales) };
            if (recording_) {
                store_q8_at(k_ + i * kv, const_cast<int8_t*>(kq.codes), const_cast<uint16_t*>(kq.scales), (int) kv,
                            ai, gn, ring, st_);
                store_q8_at(v_ + i * kv, const_cast<int8_t*>(vq.codes), const_cast<uint16_t*>(vq.scales), (int) kv,
                            ai, gn, ring, st_);
            } else {
                store(k_ + i * kv, nullptr, const_cast<int8_t*>(kq.codes), const_cast<uint16_t*>(kq.scales),
                      B, r.pos, gn);
                store(v_ + i * kv, nullptr, const_cast<int8_t*>(vq.codes), const_cast<uint16_t*>(vq.scales),
                      B, r.pos, gn);
            }
        } else {
            kc = (uint16_t*) seq_buf(r.seq, B.keys);
            vc = (uint16_t*) seq_buf(r.seq, B.vals);
            if (recording_) {
                store_f16_at(k_ + i * kv, kc, (int) kv, ai, gn, ring, st_);
                store_f16_at(v_ + i * kv, vc, (int) kv, ai, gn, ring, st_);
            } else {
                store(k_ + i * kv, kc, nullptr, nullptr, B, r.pos, gn);
                store(v_ + i * kv, vc, nullptr, nullptr, B, r.pos, gn);
            }
        }
        int sized = 0;
        if (recording_) {
            const int64_t keep = pos_;
            pos_ = r.pos;
            sized = B.swa ? std::min(window_, opt_.max_context) : room(gn);
            pos_ = keep;
        }
        attend(q_ + i * hq, kc, vc, r.pos, gn, score_, chunk_, att_ + i * hq, head_dim_, n_head_, n_kv_, scale, st_,
               window, ring, false, aip, sized, 0, kq, vq);
        i += gn;
    }
    mul_sigmoid(att_, g_, (int) hq, n, (int) hq, false, st_);
    lin(B.wo, att_, ao_, n);
}

// A layer from its input to its end: the pre-attention norm and attention, the post-attention norm and residual
// sum, the pre-FFN norm and dense SwiGLU FFN, the post-FFN norm and residual sum.  The model's layers have no
// routed experts, so layer_tail() has nothing left to do.
void MuseGlimmer::layer_head(Layer& L, int il, int n) {
    Block& B = blocks_[(size_t) il];
    const int all = n * n_embd_;
    const bool fused = n_embd_ % 32 == 0;   // native_add_rms_norm_q8_1's shapes
    const int threads = sum_threads(n_embd_);
    if (il == 0) {
        // llama.cpp normalizes the token embeddings (RMS, no weight) before the first layer
        rms_norm(r_, nullptr, cur_, n_embd_, n, rms_eps_, st_);
        axpy(cur_, 1.f, r_, all, false, st_);
    }
    if (fused)
        kernels::native_add_rms_norm_q8_1(r_, nullptr, fp(L.attn_norm), xn_, xq_, n_embd_, n, rms_eps_, threads, st_);
    else {
        rms_norm(r_, fp(L.attn_norm), xn_, n_embd_, n, rms_eps_, st_);
        kernels::native_quantize_q8_1(xn_, xq_, all, 1, st_);
    }
    dbg("attn_in", il, xn_, n_embd_);
    attn(B, pos_, n);
    rms_norm(ao_, fp(B.post_attn), cur_, n_embd_, n, kPostNormEps, st_);
    dbg("attn", il, cur_, n_embd_);
    // the residual sum and the pre-FFN norm in one launch: r_ += cur_, then xn_ = rms(r_) * ffn_norm and its Q8_1
    if (fused)
        kernels::native_add_rms_norm_q8_1(r_, cur_, fp(L.ffn_norm), xn_, xq_, n_embd_, n, rms_eps_, threads, st_);
    else {
        axpy(cur_, 1.f, r_, all, true, st_);
        rms_norm(r_, fp(L.ffn_norm), xn_, n_embd_, n, rms_eps_, st_);
        kernels::native_quantize_q8_1(xn_, xq_, all, 1, st_);
    }
    dbg("ffn_in", il, xn_, n_embd_);
    lin(B.ffn_gate, xn_, g_, n, xq_);
    lin(B.ffn_up, xn_, u_, n, xq_);
    const bool down_mmq = mmq_ && n >= mmq_rows_ && Mmq::fits((int) B.ffn_down.type, B.ffn_down.n_out, B.ffn_down.n_in);
    if (n < kStageRows && !down_mmq && B.ffn_down.type != kTypeF32 && B.ffn_down.type != kTypeBF16 &&
        B.ffn_down.lora < 0) {
        // a few tokens: the SwiGLU and its Q8_1 in one launch a chunk of at most 8 rows (native_mmvq's columns),
        // feeding the down projection directly (q8_ is sized for the widest input the model's lin() gets)
        // (a LoRA on ffn_down needs the float h_ too, so it uses the unfused path below)
        const size_t token = kernels::native_q8_1_bytes(n_ff_);
        for (int at = 0; at < n; at += 8)
            kernels::native_swiglu_quantize_q8_1(g_ + (size_t) at * n_ff_, u_ + (size_t) at * n_ff_,
                                                 (uint8_t*) q8_ + (size_t) at * token, n_ff_, std::min(8, n - at),
                                                 st_);
        lin(B.ffn_down, h_, fo_, n, q8_);
    } else {
        swiglu_clamp(g_, u_, h_, n * n_ff_, INFINITY, st_);
        lin(B.ffn_down, h_, fo_, n);
    }
    rms_norm(fo_, fp(B.post_ffn), cur_, n_embd_, n, kPostNormEps, st_);
    dbg("ffn", il, cur_, n_embd_);
    axpy(cur_, 1.f, r_, all, true, st_);
    if (strata::kernels::cvec().covers(il))
        strata::kernels::cvec_apply(r_, il, n, (int64_t) streams() * n_embd_, nullptr, 0, nullptr, 0, false, st_);
}

void MuseGlimmer::layer_tail(Layer&, int, int) {}

void MuseGlimmer::output_rows(int first, int rows, float* h) {
    rms_norm(r_ + (size_t) first * n_embd_, fp(out_norm_), h, n_embd_, rows, rms_eps_, st_);
}

// The output multiplier, then the tanh soft cap of the logits (llama.cpp: scale, then softcap).
void MuseGlimmer::finish_logits(float* logits, int rows) {
    const size_t n = (size_t) rows * n_vocab_;
    if (logit_scale_ != 1.f) axpy(logits, logit_scale_, logits, (int) n, false, st_);
    if (softcap_ > 0.f) softcap(logits, n, softcap_, st_);
}

// A dense model: no routed experts, so the router hooks are never called.
void MuseGlimmer::route(int, const float*, int32_t, int*, float*, float*) const {
    throw std::logic_error("muse-glimmer has no routed experts");
}

void MuseGlimmer::moe_shared(const Layer&, int, int) {}

}  // namespace strata::poly
