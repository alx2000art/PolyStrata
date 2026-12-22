// src/poly/museglimmer.hpp - Muse-Glimmer 1.5 30B (llama.cpp architecture "muse-glimmer").
//
// A dense model: 52 layers, no routed experts.  Attention is GQA (32 query heads, 2 key/value heads, head dim 128)
// with per-head RMS norms on queries and keys; the sliding-window layers turn queries and keys by the position with
// rotary embeddings on all 128 values in the consecutive-pair (NORM) layout, and the full layers do not turn them
// (llama.cpp's rope_pattern = is_swa_impl: has_rope() is false on the full layers; the config's
// layer_rope_theta is 0 there).  An output gate: sigmoid(wqkv_gate . attn_in) multiplies the attention output
// before the output projection.  Every layer is pre- and post-normed: the attention's and the FFN's outputs go
// through an RMS norm (eps 1e-8) before they are added to the residual.  Three layers in four attend a sliding
// window of 2048 tokens and keep their caches in a ring; every fourth layer attends every token so far.  The FFN
// is a dense SwiGLU MLP.  The token embeddings are RMS-normed without weights before the first layer, and the
// logits are scaled by logit_scale and capped by a tanh (final_logit_softcapping).
#pragma once

#include "engine.hpp"

namespace strata::poly {

class MuseGlimmer final : public Engine {
public:
    bool sees() const override { return true; }
    size_t card_row_bytes() const override;
    void save_card_rows(int64_t first, int64_t n, uint8_t* dst) override;
    void load_card_rows(const uint8_t* src, int64_t from, int64_t count, int64_t first, int64_t n) override;

protected:
    void load_geometry() override;
    void load_layer(int il) override;
    void begin_pass() override;
    size_t recurrent_floats() const override { return 0; }
    void alloc_caches() override;
    void assign_scratch() override;
    int widest() const override;
    int streams() const override { return 1; }
    void layer_head(Layer& L, int il, int n) override;
    void layer_tail(Layer& L, int il, int n) override;
    void output_rows(int first, int rows, float* h) override;
    void route(int il, const float* logits, int32_t token, int* ids, float* w, float* tmp) const override;
    void moe_shared(const Layer& L, int il, int n) override;
    void finish_logits(float* logits, int rows) override;
    size_t extra_bytes() const override;
    void save_layer(int il, int64_t pos, uint8_t* dst) override;
    void load_extra(const uint8_t* src, int64_t pos) override;
    int head_key(int il, int n) const override;
    bool batch_heads() const override { return true; }

private:
    /// A layer's weights beside the ones every architecture has (Layer), and its caches.
    struct Block {
        bool swa = false;      ///< attends a sliding window; its caches are rings
        float theta_scale = 0;   ///< a rotary pair turns by position * theta_scale^pair
        Dev wq, wk, wv, wo;
        Dev gate;              ///< attn_gate (wqkv_gate): the attention output's sigmoid gate, [n_embd, n_head * head_dim]
        Dev q_norm, k_norm;
        Dev post_attn;         ///< post_attention_norm
        Dev ffn_gate, ffn_up, ffn_down;
        Dev post_ffn;          ///< post_ffw_norm
        uint16_t* keys = nullptr;   ///< rows of n_kv * head_dim, fp16: max_context of them, or ring_ in a window layer
        uint16_t* vals = nullptr;
        // q8_0 cache (opt-in): n_kv * head_dim int8 codes a row and n_kv * (head_dim / 32) fp16 scales a row
        int8_t*   k_codes  = nullptr;
        uint16_t* k_scales = nullptr;
        int8_t*   v_codes  = nullptr;
        uint16_t* v_scales = nullptr;
    };

    void attn(Block& B, int64_t pos, int n);
    void attn_rows(Block& B, int n);
    void store(const float* x, uint16_t* cache, int8_t* codes, uint16_t* scales, const Block& B, int64_t pos, int n);
    template <class F>
    void window_runs(int64_t pos, F&& f) const;

    std::vector<Block> blocks_;   ///< one a layer of layers_
    std::vector<uint8_t> swa_;    ///< per layer: a window layer
    int n_head_ = 0, n_kv_ = 0, head_dim_ = 0, n_rot_ = 0;
    float base_full_ = 0, base_swa_ = 0;
    int window_ = 0;   ///< the tokens a window layer attends, the token itself among them
    int ring_ = 0;     ///< rows of a window layer's caches: the window and a call's tokens
    int keep_ = 0;     ///< rows of a window layer a sequence's state keeps
    float softcap_ = 0, logit_scale_ = 1;
    int chunk_ = 1;    ///< tokens the attention takes at a time

    // device scratch
    float *qraw_ = nullptr, *q_ = nullptr, *kraw_ = nullptr, *k_ = nullptr, *v_ = nullptr, *att_ = nullptr,
          *score_ = nullptr;
    float* awork_ = nullptr;   ///< a prompt batch's attention (attend_batch)
    float* q8w_ = nullptr;     ///< a q8 prompt batch's K and V blocks, dequantized to fp16 (kwork | vwork)
    size_t work_halves_ = 0;   ///< halves each of q8w_'s two halves
};

}  // namespace strata::poly
