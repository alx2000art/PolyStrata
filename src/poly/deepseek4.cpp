// src/poly/deepseek4.cpp - DeepSeek V4's layers.  The reference for the math is llama.cpp's deepseek4 graph
// (src/models/deepseek4.cpp) and its compressed caches (src/llama-kv-cache-dsv4.cpp).
#include "deepseek4.hpp"

#include "runtime.hpp"
#include "strata/kernels/native_mmvq.hpp"

#include "ggml.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace strata::poly {
namespace {

// STRATA_POLY_TOPK_STATS=1: under --resident-topk, route() accumulates how much of a token's routed weight
// the kept prefixes carry and prints the running shares every 2,048 capped tokens.
const bool g_topk_stats = std::getenv("STRATA_POLY_TOPK_STATS") != nullptr;

// STRATA_POLY_STAGE2_DEBUG=1: a prefill call's attention phase prints [att] il=.. n=.. pos=.. prep+idx .. ms,
// attend .. ms - the GPU time from the phase's first launch to the attend's, and from it to out_proj's end
// (CUDA events, one sync a call; the phase's own cost plus the queue it waits behind).
const bool g_att_dbg = std::getenv("STRATA_POLY_STAGE2_DEBUG") != nullptr;
std::atomic<uint64_t> g_topk_tokens{0};
std::atomic<double> g_topk_share[16] = {};

constexpr int kHc = 4;   // what kernels.cu is written for; checked at load
constexpr size_t kScoreBytesDefault = size_t(128) << 20;   // a prompt batch's indexer scores at most
size_t score_bytes() {   // STRATA_POLY_SCORE_MIB: more MiB - bigger the batch of tokens the indexer scores
    const char* v = std::getenv("STRATA_POLY_SCORE_MIB");                  // in one launch (fewer launches,
    return v && *v ? (size_t) std::max(0, std::atoi(v)) << 20 : kScoreBytesDefault;   // a steadier read)
}
constexpr float kMinWeightSum = 6.103515625e-5f;   // the floor ggml's MoE graph puts under the gate sum
constexpr uint32_t kTypeI32 = 26;
constexpr float kPi = 3.14159265358979323846f;

// ggml_rope_ext's arguments as the deepseek4 graph gives them, and ggml_rope_yarn_corr_dims().
Rope make_rope(float base, int n_rot, float freq_scale, float ext_factor, int n_ctx_orig, float beta_fast,
               float beta_slow) {
    Rope r;
    r.theta_scale = powf(base, -2.0f / (float) n_rot);
    r.freq_scale = freq_scale;
    r.ext_factor = ext_factor;
    r.attn_factor = ext_factor == 0.0f ? 1.0f : 1.0f / (1.0f + 0.1f * logf(1.0f / freq_scale));
    const auto corr = [&](float rot) {
        return (float) n_rot * logf((float) n_ctx_orig / (rot * 2 * kPi)) / (2 * logf(base));
    };
    r.corr0 = std::max(0.0f, floorf(corr(beta_fast)));
    r.corr1 = std::min((float) (n_rot - 1), ceilf(corr(beta_slow)));
    return r;
}

// The positions [pos - keep, pos) as runs of a ring's rows: f(the run's first slot among the keep, its first ring
// row, its rows).  A position before the sequence's start has no run.
template <class F>
void ring_runs(int64_t pos, int keep, int ring, F&& f) {
    for (int64_t p = std::max<int64_t>(0, pos - keep); p < pos;) {
        const int64_t at = p % ring, m = std::min<int64_t>(pos - p, ring - at);
        f((size_t) (p - (pos - keep)), (size_t) at, (size_t) m);
        p += m;
    }
}

}  // namespace

void DeepSeek4::begin_pass() {
    blocks_.assign(layers_.size(), Block{});
    // the output head's mix weights stay loaded: a pass's tap layers (1, 20, 39) run before the last
    // layer loads them, and the drafter's taps are built with them
}

int DeepSeek4::streams() const { return kHc; }

// The layer's state the way the model itself presents a hidden state: the streams through the output
// head's mix (the file's global output_hc_* weights - the same mix the final logits' rows read), no
// norm: out_norm belongs to the model's last output alone.
// The output head's stream-mix weights (a few tens of KB): their own device buffers.  upload() writes
// into the dense arena, which is already spent when the drafter's taps are first built.
void DeepSeek4::load_head_mix() {
    if (hc_head_fn_.p) return;
    // the load's print names WHEN the weights arrive: the setup's eager call prints at startup, a lazy
    // first use inside a captured decode tail is the one the CUDA graph rules reject
    std::fprintf(stderr, "strata-poly: the head's stream-mix weights load now (first use)\n");
    const auto one = [&](const char* nm, int64_t cnt, int n_in, int n_out) {
        const TensorInfo* t = gg_->find(nm);
        if (!t) throw std::runtime_error(std::string("the model has no ") + nm);
        // the file keeps them in its own type (BF16 in this model): convert the way the loader does
        std::vector<float> f((size_t) cnt);
        const ggml_to_float_t to_float = ggml_get_type_traits((ggml_type) t->type)->to_float;
        const void* src = home(*t).data(*t);
        if (to_float) to_float(src, f.data(), cnt);
        else std::memcpy(f.data(), src, (size_t) cnt * sizeof(float));
        float* p = (float*) dmalloc(size_t(cnt) * sizeof(float), nm);
        ck(cudaMemcpy(p, f.data(), (size_t) cnt * sizeof(float), cudaMemcpyHostToDevice), nm);
        return Dev{p, kTypeF32, n_in, n_out};
    };
    hc_head_fn_ = one("output_hc_fn.weight", (int64_t) kHc * n_embd_ * kHc, kHc * n_embd_, kHc);
    hc_head_scale_ = one("output_hc_scale.weight", 1, 1, 1);
    hc_head_base_ = one("output_hc_base.weight", kHc, 1, kHc);
}

void DeepSeek4::tap_state_mix(int il, int n, float* dst, int64_t dst_stride) {
    load_head_mix();
    // STRATA_EAGLE_TAPS=mix carries 5; "ffn"/"attn" run hc_pre with the block's weights; "layerffn" and
    // "layerattn" run the SAME hc_head formula with the LAYER's own hc weights instead of the global
    // output_hc_* (every block carries hc_attn_* and hc_ffn_* of its own)
    static const int mode = [] {
        const char* v = std::getenv("STRATA_EAGLE_TAPS");
        if (v && !strcmp(v, "ffn")) return 6;
        if (v && !strcmp(v, "attn")) return 7;
        if (v && !strcmp(v, "layerffn")) return 8;
        if (v && !strcmp(v, "layerattn")) return 9;
        return 5;
    }();
    if (mode == 8 || mode == 9) {
        Block& B = blocks_[(size_t) il];
        const Dev fn = mode == 8 ? B.hc_ffn_fn : B.hc_attn_fn;
        const Dev sc = mode == 8 ? B.hc_ffn_scale : B.hc_attn_scale;
        const Dev bs = mode == 8 ? B.hc_ffn_base : B.hc_attn_base;
        hc_mix(r_, fp(fn), mix_, n_embd_, n, kHc, st_);
        hc_head(r_, fp(fn), fp(sc), fp(bs), mix_, cur_, n_embd_, n, rms_eps_, hc_eps_, st_);
        ck(cudaMemcpy2DAsync(dst, (size_t) dst_stride * 4, cur_, (size_t) n_embd_ * 4, (size_t) n_embd_ * 4, n,
                             cudaMemcpyDeviceToDevice, cs(st_)),
           "the tap layer mix");
        return;
    }
    if (mode == 6 || mode == 7) {
        // the layer's own collapse: hc_pre with the block's weights - the state as the block itself
        // reads it (6: the FFN's weights, the end of the block; 7: the attention's)
        Block& B = blocks_[(size_t) il];
        if (mode == 6)
            hc_pre(r_, fp(B.hc_ffn_fn), fp(B.hc_ffn_scale), fp(B.hc_ffn_base), mix_, hcw_, cur_, n_embd_, n,
                   rms_eps_, hc_eps_, sinkhorn_, st_);
        else
            hc_pre(r_, fp(B.hc_attn_fn), fp(B.hc_attn_scale), fp(B.hc_attn_base), mix_, hcw_, cur_, n_embd_, n,
                   rms_eps_, hc_eps_, sinkhorn_, st_);
    } else {
        // hc_head reads each stream's score out of mix_: hc_mix fills them for these rows first (the final
        // output's own mix_ comes from the last layer's hc_pre, which these layers have not run)
        hc_mix(r_, fp(hc_head_fn_), mix_, n_embd_, n, kHc, st_);
        hc_head(r_, fp(hc_head_fn_), fp(hc_head_scale_), fp(hc_head_base_), mix_, cur_, n_embd_, n, rms_eps_,
                hc_eps_, st_);
    }
    ck(cudaMemcpy2DAsync(dst, (size_t) dst_stride * 4, cur_, (size_t) n_embd_ * 4, (size_t) n_embd_ * 4, n,
                         cudaMemcpyDeviceToDevice, cs(st_)),
       "the tap mix");
    // DBG(eagle3) STRATA_EAGLE_DUMP_R=<file>: the tap layer's last row of streams (kHc * n_embd floats), so every
    // collapse the formula allows can be tried offline against one fc output
    static const char* rpath = std::getenv("STRATA_EAGLE_DUMP_R");
    if (rpath && tap_rows_ < 3) {   // the three tap layers of the first call
        ck(cudaStreamSynchronize(cs(st_)), "tap dump sync");
        FILE* f = std::fopen(rpath, tap_rows_ == 0 ? "wb" : "ab");   // one block a tap layer, in order
        ++tap_rows_;
        if (f) {
            std::vector<float> rs((size_t) kHc * n_embd_);
            ck(cudaMemcpy(rs.data(), r_ + size_t(n - 1) * kHc * n_embd_, rs.size() * sizeof(float),
                          cudaMemcpyDeviceToHost), "tap dump r");
            std::fwrite(rs.data(), sizeof(float), rs.size(), f);
            std::fclose(f);
            std::fprintf(stderr, "[eagle] dumped the tap layer's %d streams to %s\n", kHc, rpath);
        }
    }
}

// The routed experts' sum goes back into the residual streams.
void DeepSeek4::layer_tail(Layer&, int, int n) { hc_post(fo_, hcw_, r_, n_embd_, n, st_); }

// The weights a layer's head mixes the streams with are the ones its tail puts the experts' sum back with.
void DeepSeek4::shift_rows(ptrdiff_t by) {
    Engine::shift_rows(by);
    hcw_ += by * (kHc + kHc * kHc);
}

// The model's output for `rows` tokens from row `first` of the call: the streams mixed by their own weights, normed.
// With the draft block running, the mixed row before the norm goes to hn_raw_ too - the MTP's hnorm reads the raw
// hidden (the reference's 74%), and the normed row is only the logits' input.
void DeepSeek4::output_rows(int first, int rows, float* h) {
    load_head_mix();
    hc_head(r_ + (size_t) first * kHc * n_embd_, fp(hc_head_fn_), fp(hc_head_scale_), fp(hc_head_base_), mix_, cur_,
            n_embd_, rows, rms_eps_, hc_eps_, st_);
    if (hn_raw_)   // the draft's h: the raw hc-state itself, one row block past the previous call's last (the
                   // same +1 offset hn_ keeps: token t's pair takes the output for the token before it)
        copy2(r_ + (size_t) first * kHc * n_embd_, hn_raw_ + (size_t) (first + 1) * kHc * n_embd_,
              rows * kHc * n_embd_, nullptr, nullptr, 0, st_);
    rms_norm(cur_, fp(out_norm_), h, n_embd_, rows, rms_eps_, st_);
}

void DeepSeek4::load_geometry() {
    load_shape();
    auto find = [&](const char* key) { return meta_in(*gg_, key); };
    auto need = [](bool ok, const char* what) {
        if (!ok) throw std::runtime_error(std::string("unsupported model: ") + what);
    };
    n_head_ = shape_i("attention.head_count");
    head_dim_ = shape_i("attention.key_length");
    n_rot_ = shape_i("rope.dimension_count");
    window_ = shape_i("attention.sliding_window");
    q_rank_ = shape_i("attention.q_lora_rank");
    o_groups_ = shape_i("attention.output_group_count");
    o_rank_ = shape_i("attention.output_lora_rank");
    idx_heads_ = shape_i("attention.indexer.head_count");
    idx_dim_ = shape_i("attention.indexer.key_length");
    idx_top_k_ = shape_i("attention.indexer.top_k");
    sinkhorn_ = shape_i("hyper_connection.sinkhorn_iterations");
    hc_eps_ = shape_f("hyper_connection.epsilon");
    hash_layers_ = shape_i("hash_layer_count");
    w_scale_ = shape_f("expert_weights_scale");
    w_norm_ = shape_i("expert_weights_norm") != 0;
    need(shape_i("hyper_connection.count") == kHc, "hyper_connection.count is not 4");
    need(shape_i("attention.head_count_kv") == 1, "more than one key head");
    need(shape_i("attention.value_length") == head_dim_, "the values are not as long as the keys");
    need(shape_i("expert_gating_func") == 4, "the expert gate is not sqrt(softplus)");
    need(shape_i("expert_shared_count") == 1, "expert_shared_count is not 1");
    need(head_dim_ % 2 == 0 && head_dim_ <= 2048 && n_rot_ % 2 == 0 && n_rot_ <= head_dim_ && n_rot_ <= idx_dim_,
         "bad attention.key_length or rope.dimension_count");
    need(idx_dim_ == 128 && idx_heads_ > 0 && idx_top_k_ > 0, "the indexer's keys are not 128 values");
    std::fprintf(stderr, "strata-poly: the indexer: %d heads of %d values, top %d rows, the scores start at "
                         "position %d\n", idx_heads_, idx_dim_, idx_top_k_, idx_top_k_ * 4);
    need(o_groups_ > 0 && n_head_ % o_groups_ == 0 && window_ > 0, "bad attention.output_group_count or window");

    const MetaValue* ratios = find("attention.compress_ratios");
    need(ratios && ratios->type == MetaType::ARRAY && (int) ratios->items.size() >= n_layer_,
         "attention.compress_ratios has no value for every layer");
    ratio_.assign((size_t) n_layer_, 0);
    for (int il = 0; il < n_layer_; ++il) {
        const int r = (int) ratios->items[(size_t) il].u;
        need(r == 0 || r == 4 || r == 128, "a compress ratio other than 0, 4 and 128");
        ratio_[(size_t) il] = r;
    }

    // The window layers turn by rope.freq_base alone.  The compressed ones, their compressed rows and the indexer
    // turn by the compressor's base with the file's YaRN scaling.
    rope_raw_ = make_rope(shape_f("rope.freq_base"), n_rot_, 1.0f, 0.0f, 0, 0.0f, 0.0f);
    const MetaValue* kind = find("rope.scaling.type");
    const MetaValue* factor = find("rope.scaling.factor");
    const MetaValue* orig = find("rope.scaling.original_context_length");
    const MetaValue* fast = find("rope.scaling.yarn_beta_fast");
    const MetaValue* slow = find("rope.scaling.yarn_beta_slow");
    const bool yarn_on = kind && kind->s == "yarn";
    const float freq_scale = factor && factor->f > 0 ? (float) (1.0 / factor->f) : 1.0f;
    rope_comp_ = make_rope(shape_f("attention.compress_rope_freq_base"), n_rot_, freq_scale, yarn_on ? 1.0f : 0.0f,
                           orig ? (int) orig->u : 0, fast ? (float) fast->f : 32.0f, slow ? (float) slow->f : 1.0f);

    clamp_exp_ = clamp_limits(find("swiglu_clamp_exp"), n_layer_);
    clamp_shexp_ = find("swiglu_clamp_shexp") ? clamp_limits(find("swiglu_clamp_shexp"), n_layer_) : clamp_exp_;

    // the output head's stream mix is loaded on first use (tap_state_mix): the drafter's tap layers
    // (1, 20, 39) are read before the last layer would load it, and the taps are its output
}

void DeepSeek4::load_layer(int il) {
    Layer& L = layers_[(size_t) il];
    Block& B = blocks_[(size_t) il];
    auto f32 = [&](const char* n, int64_t a, int64_t b = 1) { return upload(tensor(il, n), blk(il, n), a, b, kF32); };
    auto mat = [&](const char* n, int64_t a, int64_t b) { return upload(tensor(il, n), blk(il, n), a, b, kAnyMat); };
    const int n_mix = kHc * (2 + kHc);

    // The draft block after the model's layers (il == n_layer_, the nextn file) has no entry in
    // attention.compress_ratios: the MTP block carries no compressors (the DSPARK blocks' ratios are [0,0,0]
    // the same way), and reading past the array read a nonzero neighbour - the load then went looking for
    // blk.43.attn_compressor_kv.weight that the MTP-only file does not have.
    B.ratio = il < (int) ratio_.size() ? ratio_[(size_t) il] : 0;
    B.rope = B.ratio ? rope_comp_ : rope_raw_;
    L.fixed = true;   // the launches read the position on the card when recorded; head_key() numbers their sizes
    L.attn_norm = f32("attn_norm.weight", n_embd_);
    L.ffn_norm = f32("ffn_norm.weight", n_embd_);
    B.hc_attn_fn = f32("hc_attn_fn.weight", kHc * n_embd_, n_mix);
    B.hc_attn_scale = f32("hc_attn_scale.weight", 3);
    B.hc_attn_base = f32("hc_attn_base.weight", n_mix);
    B.hc_ffn_fn = f32("hc_ffn_fn.weight", kHc * n_embd_, n_mix);
    B.hc_ffn_scale = f32("hc_ffn_scale.weight", 3);
    B.hc_ffn_base = f32("hc_ffn_base.weight", n_mix);

    B.q_a = mat("attn_q_a.weight", n_embd_, q_rank_);
    B.q_a_norm = f32("attn_q_a_norm.weight", q_rank_);
    B.q_b = mat("attn_q_b.weight", q_rank_, (int64_t) n_head_ * head_dim_);
    B.wkv = mat("attn_kv.weight", n_embd_, head_dim_);
    B.kv_norm = f32("attn_kv_a_norm.weight", head_dim_);
    B.wo_a = mat("attn_output_a.weight", (int64_t) n_head_ * head_dim_ / o_groups_, (int64_t) o_groups_ * o_rank_);
    B.wo_b = mat("attn_output_b.weight", (int64_t) o_groups_ * o_rank_, n_embd_);
    B.sinks = f32("attn_sinks.weight", n_head_);
    auto squeeze_of = [&](Squeeze& S, const char* kv, const char* gate, const char* ape, const char* norm, int dim) {
        S.dim = dim;
        S.width = B.ratio == 4 ? 2 * dim : dim;   // the 4-to-1 compressors overlap the block before
        S.wkv = mat(kv, n_embd_, S.width);
        S.wgate = mat(gate, n_embd_, S.width);
        S.ape = f32(ape, S.width, B.ratio);
        S.norm = f32(norm, dim);
    };
    if (B.ratio)
        squeeze_of(B.comp, "attn_compressor_kv.weight", "attn_compressor_gate.weight", "attn_compressor_ape.weight",
                   "attn_compressor_norm.weight", head_dim_);
    if (B.ratio == 4) {
        squeeze_of(B.idx, "indexer_compressor_kv.weight", "indexer_compressor_gate.weight",
                   "indexer_compressor_ape.weight", "indexer_compressor_norm.weight", idx_dim_);
        B.idx_q_b = mat("indexer.attn_q_b.weight", q_rank_, (int64_t) idx_heads_ * idx_dim_);
        B.idx_proj = mat("indexer.proj.weight", n_embd_, idx_heads_);
    }

    load_moe(il);
    B.probs_b.assign((size_t) n_expert_, 0.f);
    if (const TensorInfo* b = tensor(il, "exp_probs_b.bias")) {
        if (b->type != kTypeF32 || (int64_t) b->elements() != n_expert_)
            throw std::runtime_error(b->name + " is " + shape_of(*b) + ", expected F32 [" +
                                     std::to_string(n_expert_) + "]");
        home(*b).payload(*b);
        std::memcpy(B.probs_b.data(), home(*b).data(*b), (size_t) n_expert_ * sizeof(float));
        B.probs_b_dev = upload(b, blk(il, "exp_probs_b.bias"), n_expert_, 1, kF32);
    }
    if (il < hash_layers_) {
        const TensorInfo* t = tensor(il, "ffn_gate_tid2eid.weight");
        const int64_t main_rows = main_vocab_ ? main_vocab_ : n_vocab_;   // vocab-ext's rows are the engine's
        if (!t || t->type != kTypeI32 || t->shape.size() != 2 || (int64_t) t->shape[0] != n_used_ ||
            (int64_t) t->shape[1] < main_rows)
            throw std::runtime_error(blk(il, "ffn_gate_tid2eid.weight") + " is " + (t ? shape_of(*t) : "missing") +
                                     ", expected I32 [" + std::to_string(n_used_) + ", " + std::to_string(main_rows) +
                                     "+]");
        // the file's table covers the main vocab (vocab-ext grows n_vocab_ beyond it): the main
        // rows come from the file, the extended vocab's tokens have no per-token hints yet -
        // expert 0 (valid, reachable only with the extended tokenizer)
        const size_t main_cnt = (size_t) n_used_ * main_rows;
        B.by_token.resize((size_t) n_used_ * n_vocab_);
        std::memcpy(B.by_token.data(), home(*t).data(*t), main_cnt * sizeof(int32_t));
        for (size_t i = main_cnt; i < B.by_token.size(); ++i) B.by_token[i] = 0;
        for (int32_t e : B.by_token)
            if (e < 0 || e >= n_expert_) throw std::runtime_error(t->name + " names an expert the layer has not");
    }

    // The output head's stream-mix weights are loaded by load_geometry, not here: the drafter's tap
    // layers (1, 20, 39) run before the last one, and their taps are built with this mix.
}

int DeepSeek4::widest() const {
    return std::max({q_rank_, o_groups_ * o_rank_, n_head_ * head_dim_ / o_groups_});
}

// A window ring for every layer, two rings for each compressor, and the compressed rows, which grow with the
// sequence: a row for each block of ratio positions.
void DeepSeek4::alloc_caches() {
    raw_ring_ = std::min(opt_.max_context, window_ + rows_);
    for (int il = 0; il < (int) blocks_.size(); ++il) {
        Block& B = blocks_[(size_t) il];
        if (!runs(il)) continue;
        if (opt_.kv_format == KvFmt::kQ8_0) {
            const size_t codes_row = (size_t) head_dim_;                            // int8
            const size_t scales_row = (size_t) (head_dim_ / 32) * sizeof(uint16_t);  // fp16
            B.k_codes = (int8_t*) seq_alloc((size_t) raw_ring_ * codes_row, "the attention cache");
            B.k_scales = (uint16_t*) seq_alloc((size_t) raw_ring_ * scales_row, "the attention cache");
        } else {
            B.raw = (uint16_t*) seq_alloc((size_t) raw_ring_ * head_dim_ * sizeof(uint16_t), "the attention cache");
        }
        if (!B.ratio) continue;
        // a call's rows and the ones before it that its first block reads: the block's own, and with the overlap
        // the block before
        B.ring = rows_ + (B.ratio == 4 ? 2 : 1) * B.ratio;
        for (Squeeze* S : {&B.comp, &B.idx}) {
            if (!S->dim) continue;
            S->kv = (float*) seq_alloc((size_t) B.ring * S->width * sizeof(float), "the compressor's rows");
            S->score = (float*) seq_alloc((size_t) B.ring * S->width * sizeof(float), "the compressor's rows");
        }
        B.rows = (uint16_t*) kv_alloc((size_t) head_dim_ * sizeof(uint16_t), B.ratio);
        if (B.ratio == 4) B.keys = (uint16_t*) kv_alloc((size_t) idx_dim_ * sizeof(uint16_t), 4);
    }
    score_stride_ = opt_.max_context / 4 + 1;
    // STRATA_POLY_SCORE_CONTEXT=<N>: the score stride covers N/4+1 entries instead of max_context/4+1.
    // A 26k-token prompt needs stride 6501, not 33193 - the score tensor's HBM traffic drops proportionally
    // (each row the score kernel writes and the select kernel reads is 5x shorter).  The buffer was allocated
    // for the max stride, so a smaller one just wastes less of it per row and fits more tokens per batch.
    if (const char* v = std::getenv("STRATA_POLY_SCORE_CONTEXT"); v && *v) {
        const long long ctx = std::atoll(v);
        if (ctx > 0 && ctx <= opt_.max_context) score_stride_ = (int) (ctx / 4 + 1);
    }
    score_rows_ = (int) std::clamp<size_t>(score_bytes() / (score_stride_ * sizeof(float)), 1, (size_t) rows_);
    if (!sel_) sel_ = (int32_t*) dmalloc((size_t) rows_ * idx_top_k_ * sizeof(int32_t), "scratch");
}

// Per-token buffers hold rows_ tokens, row after row.
void DeepSeek4::assign_scratch() {
    const size_t n = (size_t) rows_, heads = n * n_head_ * head_dim_;
    mix_ = fbuf(n * (kHc * (2 + kHc) + 1));
    hcw_ = fbuf(n * (kHc + kHc * kHc));
    if (block_layer_) draft_r4_ = fbuf((size_t) kHc * n_embd_);   // the draft block's four streams
    t1_ = fbuf(n * q_rank_);
    qr_ = fbuf(n * q_rank_);
    q_ = fbuf(heads);   // the queries, and after the attention its output in groups (out_proj())
    kv_ = fbuf(n * head_dim_);
    att_ = fbuf(heads);
    oa_ = fbuf(n * o_groups_ * o_rank_);
    ob_ = fbuf(n * o_groups_ * o_rank_);
    ckv_ = fbuf(n * 2 * head_dim_);
    cscore_ = fbuf(n * 2 * head_dim_);
    iq_ = fbuf(n * idx_heads_ * idx_dim_);
    iw_ = fbuf(n * idx_heads_);
    score_ = fbuf((size_t) score_rows_ * score_stride_);
    // the indexer's second stream: score(batch k+1) on idx_st_ runs beside select(batch k) on st_ - the
    // score kernel is memory-bound (reads the compressed rows from HBM), the select is compute-light, so
    // they share the GPU without starving each other.  Without the second stream they serialize.
    if (!idx_st_) {
        cudaStream_t s = nullptr;
        ck(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking), "cudaStreamCreate idx");
        idx_st_ = s;
        cudaEvent_t e = nullptr;
        ck(cudaEventCreateWithFlags(&e, cudaEventDisableTiming), "cudaEventCreate idx");
        idx_ev_ = e;
    }
}

// A compressor's rows for n tokens from position `pos`, and the compressed row of each block they finish: normed,
// turned by the block's first position and stored as fp16.  xn_ and xq_ hold the layer's input.
void DeepSeek4::squeeze(Block& B, Squeeze& S, int64_t pos, int n) {
    const long long* at = recording_ ? at_ : nullptr;
    pair(S.wkv, S.wgate, ckv_, cscore_, n);
    dsv4_state(ckv_, cscore_, fp(S.ape), S.kv, S.score, B.ring, S.width, B.ratio, pos, n, st_, at);
    dsv4_squeeze(S.kv, S.score, B.ring, S.dim, B.ratio, S.width != S.dim, fp(S.norm), rms_eps_, rope_comp_, n_rot_,
                 pos, n, &S == &B.comp ? B.rows : B.keys, st_, at);
}

// A layer with compressed rows reads more of them as the sequence grows: its recordings are numbered by the rows
// they are sized for.
int DeepSeek4::head_key(int il, int n) const { return blocks_[(size_t) il].ratio ? room_key(n) : 0; }

// The layers above the last compressed one attend their window (128 rows) alone: a prompt row further than
// that from the answer is never attended there, so its deep states need not be computed at all
// (STRATA_POLY_PROMPT_SKIP, Basalt's default).  Every layer compressed: n_layer_, and nothing is skipped.
int DeepSeek4::window_only_from() const {
    int last = -1;
    for (int il = 0; il < (int) blocks_.size() && il < n_layer_; ++il)
        if (blocks_[(size_t) il].ratio) last = il;
    return last + 1;
}

// The output projection: the heads in groups, each group through its own low-rank matrix, then all of them through
// one.  A group of a token is n_head / groups heads that lie together.
void DeepSeek4::out_proj(Block& B, int n) {
    const int in = n_head_ * head_dim_ / o_groups_;
    const size_t row = ggml_row_size((ggml_type) B.wo_a.type, in);
    if (n == 1 && o_groups_ <= 8 && kernels::native_mmvq_supported((int) B.wo_a.type)) {
        // a token's groups lie one behind the other: quantized as one vector, then every group in one launch
        kernels::native_quantize_q8_1(att_, q8_, n_head_ * head_dim_, 1, st_);
        kernels::MmvqSlots slots{};
        const size_t xrow = kernels::native_q8_1_bytes(in);
        for (int g = 0; g < o_groups_; ++g) {
            slots.w[g] = (const uint8_t*) B.wo_a.p + (size_t) g * o_rank_ * row;
            slots.x[g] = (const uint8_t*) q8_ + (size_t) g * xrow;
            slots.y[g] = oa_ + (size_t) g * o_rank_;
        }
        if (kernels::native_mmvq_slots((int) B.wo_a.type, slots, o_groups_, in, o_rank_, st_))
            return lin(B.wo_b, oa_, ao_, 1);
    }
    const float* x = att_;
    if (n > 1) {   // a group's tokens together, for its matrix
        permute_groups(att_, q_, in, o_groups_, n, false, st_);
        x = q_;
    }
    for (int g = 0; g < o_groups_; ++g) {
        Dev w = B.wo_a;
        w.p = (uint8_t*) B.wo_a.p + (size_t) g * o_rank_ * row;
        w.n_out = o_rank_;
        lin(w, x + (size_t) g * n * in, oa_ + (size_t) g * n * o_rank_, n);
    }
    const float* y = oa_;
    if (n > 1) {
        permute_groups(oa_, ob_, o_rank_, o_groups_, n, true, st_);
        y = ob_;
    }
    lin(B.wo_b, y, ao_, n);
}

// Two matrices of the layer's input (xq_): for a token alone in one launch when they are of a shape and a format
// (native_mmvq_slots), and for a window of 2 to 8 tokens when they are Q8_0 of one shape (native_mmvq_pair, each
// product the bits of its own launch; upstream 8580f4a3a's pair launch).
void DeepSeek4::pair(const Dev& a, const Dev& b, float* ya, float* yb, int n) {
    if (a.type == b.type && a.n_in == b.n_in && a.n_out == b.n_out &&
        kernels::native_mmvq_supported((int) a.type)) {
        if (n == 1) {
            kernels::MmvqSlots slots{};
            slots.w[0] = a.p, slots.w[1] = b.p;
            slots.x[0] = slots.x[1] = xq_;
            slots.y[0] = ya, slots.y[1] = yb;
            if (kernels::native_mmvq_slots((int) a.type, slots, 2, a.n_in, a.n_out, st_)) return;
        } else if (n >= 2 && n <= 8 &&
                   kernels::native_mmvq_pair((int) a.type, a.p, b.p, xq_, ya, yb, a.n_in, a.n_out, n, st_)) {
            return;
        }
    }
    lin(a, xn_, ya, n, xq_);
    lin(b, xn_, yb, n, xq_);
}

// The queries, and the key the token leaves in the window ring, are turned on their last n_rot values; the queries
// are normed a head without weights first.  The heads' output is turned back by the query's position.
void DeepSeek4::attention(Block& B, int il, int64_t pos, int n) {
    if (rows_of_) {
        // step(): a row at a time, the whole attention, with the row's sequence's window ring, compressed rows,
        // indexer keys and compressors, at the row's buffers, position and recorded position
        const Row* rows = std::exchange(rows_of_, nullptr);
        float *const xn = xn_, *const ao = ao_;
        void* const xq = xq_;
        long long* const at = at_;
        const int64_t keep = pos_;
        const size_t q8 = kernels::native_q8_1_bytes(n_embd_);
        const bool trace = std::exchange(att_trace_, false);   // the per-row calls stay untimed
        for (int i = 0; i < n; ++i) {
            const int s = rows[i].seq;
            Block one = B;
            if (opt_.kv_format == KvFmt::kQ8_0) {
                one.k_codes = (int8_t*) seq_buf(s, B.k_codes);
                one.k_scales = (uint16_t*) seq_buf(s, B.k_scales);
            } else {
                one.raw = (uint16_t*) seq_buf(s, B.raw);
            }
            if (B.rows) one.rows = (uint16_t*) seq_buf(s, B.rows);
            if (B.keys) one.keys = (uint16_t*) seq_buf(s, B.keys);
            for (Squeeze* S : {&one.comp, &one.idx})
                if (S->dim) {
                    S->kv = (float*) seq_buf(s, S->kv);
                    S->score = (float*) seq_buf(s, S->score);
                }
            xn_ = xn + (size_t) i * n_embd_;
            xq_ = (uint8_t*) xq + (size_t) i * q8;
            ao_ = ao + (size_t) i * n_embd_;
            at_ = at + 2 * i;
            pos_ = rows[i].pos;
            attention(one, il, rows[i].pos, 1);
        }
        att_trace_ = trace;
        xn_ = xn;
        xq_ = xq;
        ao_ = ao;
        at_ = at;
        pos_ = keep;
        rows_of_ = rows;
        return;
    }
    // the timing events do not go into a recorded launch (a sync inside a capture is an error, and an event node
    // a replay re-fires tells nothing) and not into the decode windows: a sync a layer would pace the decode to
    // the host.  The timing is for the prompt batches, where the phase's cost is worth a sync a call.
    const bool dbg = g_att_dbg && att_trace_ && !recording_ && n > 16;
    if (dbg) {
        if (!att_ev_[0])
            for (void*& e : att_ev_) {
                cudaEvent_t ev = nullptr;
                ck(cudaEventCreate(&ev), "att event");
                e = ev;
            }
        ck(cudaEventRecord((cudaEvent_t) att_ev_[0], cs(st_)), "att ev0");
    }
    const int dim = head_dim_, off = dim - n_rot_;
    const long long* at = recording_ ? at_ : nullptr;   // a recorded launch: the tokens from what at_ holds
    const int sized = at ? room(n) : 0;
    lin(B.q_a, xn_, t1_, n, xq_);
    rms_norm(t1_, fp(B.q_a_norm), qr_, q_rank_, n, rms_eps_, st_);
    lin(B.q_b, qr_, q_, n);
    dsv4_rope(q_, q_, dim, n_head_, off, n_rot_, B.rope, pos, 1, n, true, rms_eps_, false, st_, at);
    lin(B.wkv, xn_, kv_, n, xq_);
    rms_norm(kv_, fp(B.kv_norm), kv_, dim, n, rms_eps_, st_);
    dsv4_rope(kv_, kv_, dim, 1, off, n_rot_, B.rope, pos, 1, n, false, 0.f, false, st_, at);
    if (at) {
        if (opt_.kv_format == KvFmt::kQ8_0) {
            store_q8_at(kv_, B.k_codes, B.k_scales, dim, at, n, raw_ring_, st_);
        } else {
            store_f16_at(kv_, B.raw, dim, at, n, raw_ring_, st_);
        }
    } else {
        if (opt_.kv_format == KvFmt::kQ8_0) {
            const int row = (int) (pos % raw_ring_), head = std::min(n, raw_ring_ - row);
            store_q8(kv_, B.k_codes, B.k_scales, dim, row, head, st_);
            if (head < n) store_q8(kv_ + (size_t) head * dim, B.k_codes, B.k_scales, dim, 0, n - head, st_);
        } else {
            const int row = (int) (pos % raw_ring_), head = std::min(n, raw_ring_ - row);
            store_f16(kv_, B.raw, dim, row, head, st_);
            if (head < n) store_f16(kv_ + (size_t) head * dim, B.raw, dim, 0, n - head, st_);
        }
    }

    // The compressed rows the tokens finish are there before they attend: a token reads its own block's.
    if (dbg) ck(cudaEventRecord((cudaEvent_t) att_ev_[3], cs(st_)), "att ev3");
    if (B.ratio) squeeze(B, B.comp, pos, n);
    if (dbg) ck(cudaEventRecord((cudaEvent_t) att_ev_[4], cs(st_)), "att ev4");
    const float scale = 1.f / std::sqrt((float) dim);
    if (B.ratio == 4) {
        squeeze(B, B.idx, pos, n);
        // qr_ was quantized into q8_ for the query projection above, and nothing since has touched q8_: the
        // index query's matrix has the same n_in, so the same blocks serve it (one quantize + one launch less)
        lin(B.idx_q_b, qr_, iq_, n, q8_);
        dsv4_rope(iq_, iq_, idx_dim_, idx_heads_, idx_dim_ - n_rot_, n_rot_, rope_comp_, pos, 1, n, false, 0.f, false,
                  st_, at);
        // xn_ is already in xq_ (layer_head quantized it once for q_a and wkv) - the index projection reuses it
        lin(B.idx_proj, xn_, iw_, n, xq_);
        const float iscale = 1.f / std::sqrt((float) (idx_dim_ * idx_heads_));
        // 1: the tensor cores at the decode windows' shapes only (the prompt batches win with the scalar
        // kernel); 2: always, the prompt batches too - their score kernel is the phase's biggest cost and the
        // mma's is to be measured against it ([att] score+sel); 3: the upstream batch kernel (64 heads, a prompt
        // batch, the queries split into hi/lo halves) behind the same call - an A/B against ours, which stays
        // the default.
        const int mma = opt_.idx_mma == 3 ? 2 : (opt_.idx_mma == 2 || (opt_.idx_mma == 1 && n <= 16) ? 1 : 0);
        if (dbg) ck(cudaEventRecord((cudaEvent_t) att_ev_[5], cs(st_)), "att ev5");
        // score_ has room for some of a batch's tokens at a long context; they take turns.  A token that sees
        // top_k compressed rows or fewer takes them all and needs no scores; a recorded launch cannot tell.
        //
        // --idx-fused: the scores and the select in one kernel, the scores held in shared memory - no score
        // tensor crosses HBM, and no batching: one launch for the whole call.  A block a token, so the call
        // needs enough tokens to fill the card (256; the decode windows keep the tuned paths below), and a
        // token past position 32k's scores would not fit the card's shared memory - such a call keeps the
        // two-kernel path below, whose score(batch k+1) on idx_st_ runs beside select(batch k) on st_ - the
        // score kernel is memory-bound (reads compressed rows from HBM), the select is compute-light, so they
        // share the GPU.  Each select waits its batch's score via the event; the attend below waits for all
        // selects on st_ (they are st_-ordered).
        if (opt_.idx_fused && n >= 256 && (at ? sized : pos + n) / 4 <= kIdxFusedRows) {
            dsv4_idx_fused(iq_, iw_, B.keys, sel_, idx_top_k_, idx_top_k_, idx_heads_, 4, pos, n, iscale, st_, at,
                           sized);
        } else {
            const int n_batches = (n + score_rows_ - 1) / score_rows_;
            if (n_batches <= 1 || !idx_st_) {
                for (int t = 0, c = 0; t < n; t += c) {
                    c = std::min(score_rows_, n - t);
                    const long long* at_t = at ? at + 2 * t : nullptr;
                    if (at || (pos + t + c) / 4 > idx_top_k_)
                        dsv4_idx_score(iq_ + (size_t) t * idx_heads_ * idx_dim_, iw_ + (size_t) t * idx_heads_, B.keys,
                                       score_, score_stride_, idx_dim_, idx_heads_, 4, pos + t, c, iscale, st_, at_t,
                                       sized, mma);
                    dsv4_select(score_, score_stride_, sel_ + (size_t) t * idx_top_k_, idx_top_k_, idx_top_k_, 4,
                                pos + t, c, st_, at_t);
                }
            } else {
                int prev_t = 0, prev_c = 0;
                for (int t = 0, c = 0; t < n; t += c) {
                    c = std::min(score_rows_, n - t);
                    const long long* at_t = at ? at + 2 * t : nullptr;
                    if (at || (pos + t + c) / 4 > idx_top_k_)
                        dsv4_idx_score(iq_ + (size_t) t * idx_heads_ * idx_dim_, iw_ + (size_t) t * idx_heads_, B.keys,
                                       score_, score_stride_, idx_dim_, idx_heads_, 4, pos + t, c, iscale,
                                       cs(idx_st_), at_t, sized, mma);
                    ck(cudaEventRecord((cudaEvent_t) idx_ev_, cs(idx_st_)), "idx score event");
                    if (t > 0) {
                        ck(cudaStreamWaitEvent(cs(st_), (cudaEvent_t) idx_ev_, 0), "idx score wait");
                        const long long* at_p = at ? at + 2 * prev_t : nullptr;
                        dsv4_select(score_, score_stride_, sel_ + (size_t) prev_t * idx_top_k_, idx_top_k_,
                                    idx_top_k_, 4, pos + prev_t, prev_c, st_, at_p);
                    }
                    prev_t = t, prev_c = c;
                }
                // the last batch's select: its score is done on idx_st_
                ck(cudaStreamWaitEvent(cs(st_), (cudaEvent_t) idx_ev_, 0), "idx score wait");
                const long long* at_p = at ? at + 2 * prev_t : nullptr;
                dsv4_select(score_, score_stride_, sel_ + (size_t) prev_t * idx_top_k_, idx_top_k_, idx_top_k_, 4,
                            pos + prev_t, prev_c, st_, at_p);
            }
        }
        if (dbg) ck(cudaEventRecord((cudaEvent_t) att_ev_[1], cs(st_)), "att ev1");
        dsv4_attend(q_, B.raw, raw_ring_, window_, B.rows, 4, sel_, idx_top_k_, idx_top_k_, fp(B.sinks), att_, dim,
                    n_head_, scale, pos, n, st_, at, sized,
                    opt_.kv_format == KvFmt::kQ8_0 ? Kvq8{B.k_codes, B.k_scales} : Kvq8{},
                    opt_.attend_batch, opt_.group_heads, opt_.q8_dequant, opt_.attend_chunks);
    } else {
        if (dbg) ck(cudaEventRecord((cudaEvent_t) att_ev_[5], cs(st_)), "att ev5");
        if (dbg) ck(cudaEventRecord((cudaEvent_t) att_ev_[1], cs(st_)), "att ev1");
        dsv4_attend(q_, B.raw, raw_ring_, window_, B.ratio ? B.rows : nullptr, std::max(B.ratio, 1), nullptr, 0, 0,
                    fp(B.sinks), att_, dim, n_head_, scale, pos, n, st_, at, sized,
                    opt_.kv_format == KvFmt::kQ8_0 ? Kvq8{B.k_codes, B.k_scales} : Kvq8{},
                    opt_.attend_batch, opt_.group_heads, opt_.q8_dequant, opt_.attend_chunks);
    }
    dsv4_rope(att_, att_, dim, n_head_, off, n_rot_, B.rope, pos, 1, n, false, 0.f, true, st_, at);
    out_proj(B, n);
    if (dbg) {
        ck(cudaEventRecord((cudaEvent_t) att_ev_[2], cs(st_)), "att ev2");
        ck(cudaEventSynchronize((cudaEvent_t) att_ev_[2]), "att ev sync");
        float qkv = 0.f, squeeze = 0.f, idxp = 0.f, sc = 0.f, attend = 0.f;
        ck(cudaEventElapsedTime(&qkv, (cudaEvent_t) att_ev_[0], (cudaEvent_t) att_ev_[3]), "att qkv elapsed");
        ck(cudaEventElapsedTime(&squeeze, (cudaEvent_t) att_ev_[3], (cudaEvent_t) att_ev_[4]), "att squeeze elapsed");
        ck(cudaEventElapsedTime(&idxp, (cudaEvent_t) att_ev_[4], (cudaEvent_t) att_ev_[5]), "att idx elapsed");
        ck(cudaEventElapsedTime(&sc, (cudaEvent_t) att_ev_[5], (cudaEvent_t) att_ev_[1]), "att score elapsed");
        ck(cudaEventElapsedTime(&attend, (cudaEvent_t) att_ev_[1], (cudaEvent_t) att_ev_[2]), "att attend elapsed");
        std::fprintf(stderr,
                     "[att] il=%d n=%d pos=%lld qkv %.1f, squeeze %.1f, idx %.1f, score+sel %.1f, attend %.1f ms\n",
                     il, n, (long long) pos, qkv, squeeze, idxp, sc, attend);
    }
}

// What ggml's MoE graph does for this model: sqrt(softplus) of the router's scores; the n_used largest of those
// plus the layer's bias, or in the first layers the token's own experts; their weights summed to one and scaled.
void DeepSeek4::route(int il, const float* logits, int32_t token, int* ids, float* w, float* probs) const {
    const Block& B = blocks_[(size_t) il];
    for (int e = 0; e < n_expert_; ++e) {
        const float x = logits[e];
        probs[e] = std::sqrt(x > 20.0f ? x : std::log(1.0f + std::exp(x)));
    }
    // --resident-topk: the window computes route_used_ experts (its K heaviest, the top-1 among them); the
    // tail of the row is dropped (-1, weight 0) and the model's own normalisation renormalises the kept ones.
    const int used = std::min(route_used_, n_used_);
    float sum = 0.f;
    if (!B.by_token.empty() && token >= 0 && token < n_vocab_) {
        for (int k = 0; k < n_used_; ++k) {
            ids[k] = B.by_token[(size_t) token * n_used_ + k];
            w[k] = probs[ids[k]];
            sum += w[k];
        }
    } else {
        float* pick = probs + n_expert_;
        for (int e = 0; e < n_expert_; ++e) pick[e] = probs[e] + B.probs_b[(size_t) e];
        for (int k = 0; k < n_used_; ++k) {
            int best = 0;
            for (int e = 1; e < n_expert_; ++e)
                if (pick[e] > pick[best]) best = e;
            pick[best] = -INFINITY;
            ids[k] = best;
            w[k] = probs[best];
            sum += w[k];
        }
    }
    // the cap trims the full pick: the kept ones' sum feeds the model's normalisation, and under
    // STRATA_POLY_TOPK_STATS the run accumulates how much of the routed weight the kept prefixes carry
    if (used < n_used_) {
        float full = 0.f, kept = 0.f;
        for (int k = 0; k < n_used_; ++k) full += w[k];
        for (int k = 0; k < used; ++k) kept += w[k];
        if (g_topk_stats && full > 0.f) {
            const uint64_t t = g_topk_tokens.fetch_add(1) + 1;
            float pre = 0.f;
            for (int k = 0; k < used; ++k) g_topk_share[(size_t) k].fetch_add((pre += w[k]) / full);
            if (t % 2048 == 0) {
                std::fprintf(stderr, "strata-poly: topk kept %d of %d over %llu tokens, weight share:",
                             used, n_used_, (unsigned long long) t);
                for (int k = 0; k < used; ++k)
                    std::fprintf(stderr, " %d: %.1f%%", k + 1, 100.0 * g_topk_share[(size_t) k].load() / (double) t);
                std::fprintf(stderr, "\n");
            }
        }
        for (int k = used; k < n_used_; ++k) ids[k] = -1, w[k] = 0.f;
        sum = kept;
    }
    const float denom = w_norm_ ? std::max(sum, kMinWeightSum) : 1.f;
    for (int k = 0; k < n_used_; ++k) {
        w[k] /= denom;
        if (w_scale_ != 0.f) w[k] *= w_scale_;
    }
}

bool DeepSeek4::route_token_card(int il, int32_t token, int32_t* ids_scratch, int32_t* ids_dev, float* w_dev,
                                 void* stream) {
    const Block& B = blocks_[(size_t) il];
    if (B.by_token.empty() || token < 0 || token >= n_vocab_) return false;
    for (int k = 0; k < n_used_; ++k) ids_scratch[k] = B.by_token[(size_t) token * n_used_ + k];
    ck(cudaMemcpyAsync(ids_dev, ids_scratch, (size_t) n_used_ * sizeof(int32_t), cudaMemcpyHostToDevice, cs(stream)),
       "the doorbell ids");
    route_weights_from_ids(rl_, ids_dev, n_used_, w_norm_, w_scale_, w_dev, stream);
    return true;
}

bool DeepSeek4::route_card(int il, int n, int32_t* ids, float* w) {
    const Block& B = blocks_[(size_t) il];
    if (!B.by_token.empty()) return false;
    if (route_used_ < n_used_) return false;   // the cap lives in route(); the card's rows know one width
    route_rows(rl_, n_expert_, n_used_, n, 2, 1.f, fp(B.probs_b_dev), nullptr, w_norm_, w_scale_, ids, w, st_);
    return true;
}

// The shared expert.  It runs on the GPU while the host routes.
void DeepSeek4::moe_shared(const Layer& L, int il, int n) {
    // gate and up share the layer's input (xq_) and a shape, so a token alone takes them in one launch
    pair(L.sh_gate, L.sh_up, g_, u_, n);
    swiglu_clamp(g_, u_, h_, n * n_ff_shexp_, clamp_shexp_[(size_t) il], st_);
    lin(L.sh_down, h_, fo_, n);
}

// The draft block's attention.  The block (layer n_layer_, --draft-model) is a DSV4 layer with ratio 0: the
// raw window's rows, no compressor, no indexer - the same attention() the model's layers run, on the block's own
// Block (its KV ring was allocated for it and its weights loaded from the draft file).  Before this, the base
// class's hooks did nothing: draft_step added the ao_ of whatever attention ran last (the model's own output at
// the previous token), and the drafts collapsed to a copy of that row - 6 of 108 accepted where the same file
// measures 74%.  block_rows() only has to leave the rows; it runs the same call, whose attended output is
// dropped by the caller.
void DeepSeek4::block_attend(int64_t pos, int n) {
    if (!block_layer_) return;
    attention(blocks_[(size_t) n_layer_], n_layer_, pos, n);
}

void DeepSeek4::block_rows(int64_t pos, int n) {
    if (!block_layer_) return;
    attention(blocks_[(size_t) n_layer_], n_layer_, pos, n);
}

// One token's draft input, as the reference builds it (mainline llama.cpp's deepseek4 draft-mtp, ik PR 2216):
// for every one of the four streams, concat(enorm(emb), hnorm(h_s)) - hnorm is applied to each stream's row with
// the same 4096 weights - and eh_proj [2*n_embd -> n_embd] maps the pair to that stream of the block.  Leaves the
// block's attention input normed in xn_ and quantized in xq_; the four streams stay in draft_r4_.
void DeepSeek4::draft_prep(int32_t token, int64_t pos, const float* h_streams) {
    Layer& L = layers_[(size_t) n_layer_];
    Block& B = blocks_[(size_t) n_layer_];
    const size_t e = (size_t) n_embd_;
    // a draft turn runs one token after another without waiting for the card: the copy of the token before may
    // still be reading h_r_, so the host waits for it before writing this one's rows
    if (!ev_hr_) {
        cudaEvent_t ev = nullptr;
        ck(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), "cudaEventCreate");
        ev_hr_ = ev;
    } else {
        ck(cudaEventSynchronize((cudaEvent_t) ev_hr_), "embed");
    }
    input(token, pos, h_r_);
    copy2(h_r_, cur_, n_embd_, nullptr, nullptr, 0, st_);
    ck(cudaEventRecord((cudaEvent_t) ev_hr_, cs(st_)), "embed");
    rms_norm(cur_, fp(d_enorm_), xn_, n_embd_, 1, rms_eps_, st_);
    for (int s = 0; s < kHc; ++s) {
        copy2(xn_, r_ + (size_t) s * 2 * e, n_embd_, nullptr, nullptr, 0, st_);   // e_norm of the pair
        rms_norm(h_streams + (size_t) s * e, fp(d_hnorm_), r_ + (size_t) s * 2 * e + e, n_embd_, 1, rms_eps_, st_);
    }
    lin(d_proj_, r_, draft_r4_, kHc);   // the four pairs -> the block's four streams
    hc_pre(draft_r4_, fp(B.hc_attn_fn), fp(B.hc_attn_scale), fp(B.hc_attn_base), mix_, hcw_, cur_, n_embd_, 1,
           rms_eps_, hc_eps_, sinkhorn_, st_);
    rms_norm(cur_, fp(L.attn_norm), xn_, n_embd_, 1, rms_eps_, st_);
    kernels::native_quantize_q8_1(xn_, xq_, n_embd_, 1, st_);
}

// One token through the draft block with this architecture's own chain: the per-stream input pair, then
// layer_head/layer_tail's math (hc_pre -> attention -> hc_post -> hc_pre -> MoE -> hc_post) and the model's head
// read.  The h is the target's RAW hc-state: the last call's last token for the first guess (hn_raw_), the
// previous guess's own streams after it.
void DeepSeek4::draft_step(int32_t token, int i) {
    Layer& L = layers_[(size_t) n_layer_];
    Block& B = blocks_[(size_t) n_layer_];
    float* own = hn_ + n_embd_;   // the block's output, which stands in for the model's from the second guess on
    // row 0 of hn_raw_ is the last call's last output (draft_rows shifts it there): the first pair's h
    const float* h = i == 0 ? hn_raw_ : draft_r4_;
    draft_prep(token, pos_ + i, h);
    block_attend(pos_ + i, 1);
    hc_post(ao_, hcw_, draft_r4_, n_embd_, 1, st_);
    hc_pre(draft_r4_, fp(B.hc_ffn_fn), fp(B.hc_ffn_scale), fp(B.hc_ffn_base), mix_, hcw_, cur_, n_embd_, 1,
           rms_eps_, hc_eps_, sinkhorn_, st_);
    rms_norm(cur_, fp(L.ffn_norm), xn_, n_embd_, 1, rms_eps_, st_);
    kernels::native_quantize_q8_1(xn_, xq_, n_embd_, 1, st_);
    moe_router(L, 1);
    ck(cudaEventRecord((cudaEvent_t) ev_, cs(st_)), "router");
    moe_shared(L, n_layer_, 1);
    tok_ = nullptr;   // a guess's row has no token of the sequence
    if (moe(L, n_layer_, 1)) moe_add(1);
    hc_post(fo_, hcw_, draft_r4_, n_embd_, 1, st_);
    load_head_mix();
    hc_head(draft_r4_, fp(hc_head_fn_), fp(hc_head_scale_), fp(hc_head_base_), mix_, cur_, n_embd_, 1, rms_eps_,
            hc_eps_, st_);
    rms_norm(cur_, fp(d_head_), own, n_embd_, 1, rms_eps_, st_);
    Dev head = output_;   // the matrix's first rows are the common tokens'
    head.n_out = draft_rows();
    lin(head, own, logits_, 1);
    finish_logits(logits_, 1);
}

// The block's KV rows for a call's tokens, built with the per-stream input the target's raw hc-state needs.
// The block's attention reads only the last window of rows, so the rows older than it - overwritten in the
// ring by whatever comes next - are not built.
void DeepSeek4::draft_block_rows(const int32_t* tokens, int first, int n) {
    const size_t e = (size_t) n_embd_;
    const int from = std::max(first, n - window_);
    for (int t = from; t < n; ++t) {
        draft_prep(tokens[t], pos_ + t, hn_raw_ + (size_t) t * kHc * e);
        block_rows(pos_ + t, 1);
    }
}

// A layer from its input to its router's copy.  A prompt batch's MoE (moe_rows) does its own routing.
void DeepSeek4::layer_head(Layer& L, int il, int n) {
    Block& B = blocks_[(size_t) il];
    hc_pre(r_, fp(B.hc_attn_fn), fp(B.hc_attn_scale), fp(B.hc_attn_base), mix_, hcw_, cur_, n_embd_, n, rms_eps_,
           hc_eps_, sinkhorn_, st_);
    rms_norm(cur_, fp(L.attn_norm), xn_, n_embd_, n, rms_eps_, st_);
    kernels::native_quantize_q8_1(xn_, xq_, n_embd_ * n, 1, st_);
    dbg("attn_in", il, xn_, n_embd_);
    attention(B, il, pos_, n);
    dbg("attn", il, ao_, n_embd_);
    hc_post(ao_, hcw_, r_, n_embd_, n, st_);

    hc_pre(r_, fp(B.hc_ffn_fn), fp(B.hc_ffn_scale), fp(B.hc_ffn_base), mix_, hcw_, cur_, n_embd_, n, rms_eps_,
           hc_eps_, sinkhorn_, st_);
    rms_norm(cur_, fp(L.ffn_norm), xn_, n_embd_, n, rms_eps_, st_);
    kernels::native_quantize_q8_1(xn_, xq_, n_embd_ * n, 1, st_);
    dbg("ffn_in", il, xn_, n_embd_);
    if (!batched(L, n)) moe_router(L, n);
}

// The positions before the next one whose compressor rows a block still needs: its own, and with the overlap the
// block before.
int DeepSeek4::keep_rows(const Block& B) const { return B.ratio == 4 ? 2 * B.ratio - 1 : B.ratio - 1; }

// A layer's part of a state: the window's rows, and its compressors' rows of the blocks not done yet.
size_t DeepSeek4::layer_extra(const Block& B) const {
    if (!B.raw && !B.k_codes) return 0;   // another card's layer
    size_t b = (opt_.kv_format == KvFmt::kQ8_0)
                   ? (size_t) window_ * ((size_t) head_dim_ + (size_t) (head_dim_ / 32) * sizeof(uint16_t))
                   : (size_t) window_ * head_dim_ * sizeof(uint16_t);
    for (const Squeeze* S : {&B.comp, &B.idx})
        if (S->dim) b += (size_t) keep_rows(B) * S->width * 2 * sizeof(float);
    return b;
}

size_t DeepSeek4::extra_bytes() const {
    size_t b = 0;
    for (const Block& B : blocks_) b += layer_extra(B);
    return b;
}

// A layer's part, behind the recurrent state (which this architecture has none of) and the layers before it.  A
// position before the sequence's start leaves zeros.
void DeepSeek4::save_layer(int il, int64_t pos, uint8_t* dst) {
    save_layer_async_impl(il, pos, dst, false);
}

void DeepSeek4::save_layer_async(int il, int64_t pos, uint8_t* dst) {
    save_layer_async_impl(il, pos, dst, true);
}

// `async`: the copies go on the card's stream and return at once - the destination is a pinned staging buffer
// (stage_marks()), and the read keeps issuing launches while the state leaves.  The default stream's order makes
// the copies land behind the layer's work and ahead of the next turn's, as the checkpoints' own synchronous ones
// did behind a full drain of the stream.  The zeroing stays a host std::memset in both modes: the destination is
// HOST memory either way (the checkpoint's own state or the pinned staging), and a cudaMemset on a host pointer
// answers "invalid argument".
void DeepSeek4::save_layer_async_impl(int il, int64_t pos, uint8_t* dst, bool async) {
    dst += state_n_ * sizeof(float);
    for (int j = 0; j < il; ++j) dst += layer_extra(blocks_[(size_t) j]);
    const Block& B = blocks_[(size_t) il];
    if (!B.raw && !B.k_codes) return;
    std::memset(dst, 0, layer_extra(B));
    if (opt_.kv_format == KvFmt::kQ8_0) {
        const size_t crow = (size_t) head_dim_;
        const size_t srow = (size_t) (head_dim_ / 32) * sizeof(uint16_t);
        ring_runs(pos, window_, raw_ring_, [&](size_t slot, size_t at, size_t m) {
            async ? ck(cudaMemcpyAsync(dst + slot * crow, (const uint8_t*) B.k_codes + at * crow, m * crow,
                                       cudaMemcpyDeviceToHost, cs(st_)),
                       "save state")
                  : ck(cudaMemcpy(dst + slot * crow, (const uint8_t*) B.k_codes + at * crow, m * crow,
                                  cudaMemcpyDeviceToHost),
                       "save state");
        });
        dst += (size_t) window_ * crow;
        ring_runs(pos, window_, raw_ring_, [&](size_t slot, size_t at, size_t m) {
            async ? ck(cudaMemcpyAsync(dst + slot * srow, (const uint8_t*) B.k_scales + at * srow, m * srow,
                                       cudaMemcpyDeviceToHost, cs(st_)),
                       "save state")
                  : ck(cudaMemcpy(dst + slot * srow, (const uint8_t*) B.k_scales + at * srow, m * srow,
                                  cudaMemcpyDeviceToHost),
                       "save state");
        });
        dst += (size_t) window_ * srow;
    } else {
        const size_t raw_row = (size_t) head_dim_ * sizeof(uint16_t);
        ring_runs(pos, window_, raw_ring_, [&](size_t slot, size_t at, size_t m) {
            async ? ck(cudaMemcpyAsync(dst + slot * raw_row, (const uint8_t*) B.raw + at * raw_row, m * raw_row,
                                       cudaMemcpyDeviceToHost, cs(st_)),
                       "save state")
                  : ck(cudaMemcpy(dst + slot * raw_row, (const uint8_t*) B.raw + at * raw_row, m * raw_row,
                                  cudaMemcpyDeviceToHost),
                       "save state");
        });
        dst += (size_t) window_ * raw_row;
    }
    for (const Squeeze* S : {&B.comp, &B.idx}) {
        if (!S->dim) continue;
        const size_t row = (size_t) S->width * sizeof(float);
        for (const float* ring : {S->kv, S->score}) {
            ring_runs(pos, keep_rows(B), B.ring, [&](size_t slot, size_t at, size_t m) {
                async ? ck(cudaMemcpyAsync(dst + slot * row, (const uint8_t*) ring + at * row, m * row,
                                           cudaMemcpyDeviceToHost, cs(st_)),
                           "save state")
                      : ck(cudaMemcpy(dst + slot * row, (const uint8_t*) ring + at * row, m * row,
                                      cudaMemcpyDeviceToHost),
                           "save state");
            });
            dst += (size_t) keep_rows(B) * row;
        }
    }
}

void DeepSeek4::load_extra(const uint8_t* src, int64_t pos) {
    for (const Block& B : blocks_) {
        if (!B.raw && !B.k_codes) continue;
        if (opt_.kv_format == KvFmt::kQ8_0) {
            const size_t crow = (size_t) head_dim_;
            const size_t srow = (size_t) (head_dim_ / 32) * sizeof(uint16_t);
            ring_runs(pos, window_, raw_ring_, [&](size_t slot, size_t at, size_t m) {
                ck(cudaMemcpy((uint8_t*) B.k_codes + at * crow, src + slot * crow, m * crow, cudaMemcpyHostToDevice),
                   "load state");
            });
            src += (size_t) window_ * crow;
            ring_runs(pos, window_, raw_ring_, [&](size_t slot, size_t at, size_t m) {
                ck(cudaMemcpy((uint8_t*) B.k_scales + at * srow, src + slot * srow, m * srow, cudaMemcpyHostToDevice),
                   "load state");
            });
            src += (size_t) window_ * srow;
        } else {
            const size_t raw_row = (size_t) head_dim_ * sizeof(uint16_t);
            ring_runs(pos, window_, raw_ring_, [&](size_t slot, size_t at, size_t m) {
                ck(cudaMemcpy((uint8_t*) B.raw + at * raw_row, src + slot * raw_row, m * raw_row, cudaMemcpyHostToDevice),
                   "load state");
            });
            src += (size_t) window_ * raw_row;
        }
        for (const Squeeze* S : {&B.comp, &B.idx}) {
            if (!S->dim) continue;
            const size_t row = (size_t) S->width * sizeof(float);
            for (float* ring : {S->kv, S->score}) {
                ring_runs(pos, keep_rows(B), B.ring, [&](size_t slot, size_t at, size_t m) {
                    ck(cudaMemcpy((uint8_t*) ring + at * row, src + slot * row, m * row, cudaMemcpyHostToDevice),
                       "load state");
                });
                src += (size_t) keep_rows(B) * row;
            }
        }
    }
}

// A row: the compressed rows of the blocks it ends, which the row that ends a block has and the others have room
// for.  The window's rows are part of the state (save_layer()).
size_t DeepSeek4::card_row_bytes() const {
    size_t b = 0;
    for (const Block& B : blocks_) {
        if (!B.raw && !B.k_codes) continue;   // another card's layer
        if (!B.ratio) continue;
        b += (size_t) head_dim_ * sizeof(uint16_t);
        if (B.ratio == 4) b += (size_t) idx_dim_ * sizeof(uint16_t);
    }
    return b;
}

void DeepSeek4::save_card_rows(int64_t first, int64_t n, uint8_t* dst) {
    if (first < 0 || n < 0 || first + n > opt_.max_context)
        throw std::logic_error("save_rows: the rows are outside the context");
    ck(cudaStreamSynchronize(cs(st_)), "save rows");
    for (const Block& B : blocks_) {
        if ((!B.raw && !B.k_codes) || !B.ratio || n == 0) continue;
        const int64_t r = B.ratio, b0 = (first + r) / r - 1, b1 = (first + n) / r;   // the blocks these rows end
        for (const auto& [cache, width] :
             {std::pair{(const uint16_t*) B.rows, head_dim_}, std::pair{(const uint16_t*) B.keys, idx_dim_}}) {
            if (!cache) continue;
            const size_t key = (size_t) width * sizeof(uint16_t);
            std::memset(dst, 0, (size_t) n * key);
            if (b1 > b0)
                ck(cudaMemcpy2D(dst + (size_t) (b0 * r + r - 1 - first) * key, (size_t) r * key,
                                (const uint8_t*) cache + (size_t) b0 * key, key, key, (size_t) (b1 - b0),
                                cudaMemcpyDeviceToHost),
                   "save rows");
            dst += (size_t) n * key;
        }
    }
}

void DeepSeek4::load_card_rows(const uint8_t* src, int64_t from, int64_t count, int64_t first, int64_t n) {
    if (from < 0 || first < from || n < 0 || first + n > from + count || first + n > opt_.max_context)
        throw std::logic_error("load_rows: the rows are outside what was saved");
    cover(first + n);
    ck(cudaStreamSynchronize(cs(st_)), "load rows");
    for (const Block& B : blocks_) {
        if ((!B.raw && !B.k_codes) || !B.ratio) continue;
        const int64_t r = B.ratio, b0 = (first + r) / r - 1, b1 = (first + n) / r;
        for (const auto& [cache, width] : {std::pair{B.rows, head_dim_}, std::pair{B.keys, idx_dim_}}) {
            if (!cache) continue;
            const size_t key = (size_t) width * sizeof(uint16_t);
            if (b1 > b0)
                ck(cudaMemcpy2D((uint8_t*) cache + (size_t) b0 * key, key, src + (size_t) (b0 * r + r - 1 - from) * key,
                                (size_t) r * key, key, (size_t) (b1 - b0), cudaMemcpyHostToDevice),
                   "load rows");
            src += (size_t) count * key;
        }
    }
}

}  // namespace strata::poly
