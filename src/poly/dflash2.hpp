// src/poly/dflash2.hpp - Meta's DFlash 2 block drafter for Muse-Glimmer 1.5 30B, read from the GGUF conversion
// (`dflash-Muse-Glimmer-1.5-30B-*.gguf`, general.architecture "dflash").  The drafter consumes the target model's
// residuals after five layers (fc: [taps * n_embd] -> n_embd), normed (hidden_norm) and keys/values per drafter
// layer in a sliding-window ring; a draft block is the anchor token plus mask tokens, walked through the five
// layers (two-tap dynamic convolutions around attention and the MLP), and its rows 1 .. block_size-1 predict the
// tokens after the anchor, ranked by the target output head and the selector's codebooks.
//
// This class holds the weights and the ring on the device, and runs on the target engine's stream; the Engine
// captures the target's residuals, feeds context() and calls draft() in its draft() loop.
#pragma once

#include "runtime.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace strata::poly {

class Shards;
class Mmq;

class DFlash2 {
public:
    DFlash2();
    ~DFlash2();
    DFlash2(const DFlash2&) = delete;
    DFlash2& operator=(const DFlash2&) = delete;

    /// Load the weights from the drafter GGUF, bind the target's output head (device weights, GGML type, input and
    /// output sizes) and the mask token's raw embedding row (n_embd floats on the host).  Throws on mismatch.
    void load(Shards& dg, const void* head_w_dev, uint32_t head_type, int head_n_in, int head_n_out,
              const float* mask_emb_host, int n_vocab, int n_slots, void* stream);
    /// The 0-based target layers whose residuals (after the layer) are the fc taps.
    const std::vector<int>& tap_layers() const { return tap_layers_; }
    int mask_token() const { return mask_token_; }
    int block_size() const { return block_; }

    /// Ingest context rows of sequence `slot`: taps_dev is [n][taps * n_embd] (row-major) at positions
    /// [pos0, pos0 + n).
    void context(int slot, const float* taps_dev, int n, int64_t pos0, void* stream);
    /// A draft round for sequence `slot`: the anchor token at `pos` (its raw embedding row on the host), returns
    /// draft i (0 = the token after the anchor) and the selector's chance of it.  The block and selector run once,
    /// at i == 0.
    int32_t draft(int slot, int32_t anchor, const float* anchor_emb_host, int64_t pos, int i, int max_drafts,
                  float* prob, void* stream);
    /// Run the block once for sequence `slot` and write up to max_drafts guesses into ids/probs (either may be
    /// null).  Returns how many were written.
    int draft_all(int slot, int32_t anchor, const float* anchor_emb_host, int64_t pos, int max_drafts, int32_t* ids,
                  float* probs, void* stream);
    /// Drop the rings and cached draft block for one sequence (after a state is loaded, or a sequence is reset).
    void reset_slot(int slot, void* stream);
    /// Drop every sequence's rings and cached blocks.
    void reset();
    /// Sequence `to` gets sequence `from`'s rings; its cached draft block is dropped.
    void copy_slot(int from, int to, void* stream);

private:
    struct Mat {
        const void* p = nullptr;
        uint32_t type = 0;
        int n_in = 0, n_out = 0;
    };
    struct Layer {
        Mat wq, wk, wv, wo, gate, up, down, attn_conv_proj, ffn_conv_proj;
        const float *attn_norm = nullptr, *ffn_norm = nullptr, *q_norm = nullptr, *k_norm = nullptr;
        const float *attn_base = nullptr, *ffn_base = nullptr;   ///< [2 sides][2 taps][n_embd]
        std::vector<uint16_t*> k_ring, v_ring;                   ///< one ring per sequence: [cap][n_kv * head_dim] fp16
    };

    void release();
    void* dev_alloc(size_t bytes, const char* what);
    void linear(const Mat& w, const float* x, float* y, int rows, void* stream);
    void ring_store(const float* x, uint16_t* ring, int width, int64_t pos, int n, void* stream);
    void select_path(int slot, int d, int32_t anchor, const float* hp, const float* topv, const int32_t* topi);

    Shards* dg_ = nullptr;
    Mmq* mmq_ = nullptr;
    Mat head_;
    Mat fc_, sel_h_;
    const float *hidden_norm_ = nullptr, *final_norm_ = nullptr;
    const uint8_t *pred_cb_ = nullptr, *succ_cb_ = nullptr;   ///< Q4_0 codebooks [vocab][rank], host mapped
    size_t cb_row_bytes_ = 0;
    int N_ = 0, n_head_ = 0, n_kv_ = 0, hd_ = 0, n_ff_ = 0, n_layer_ = 0, block_ = 0, taps_ = 0;
    int window_ = 0, cap_ = 0, group_ = 0, groups_ = 0, dyn_dim_ = 0, rank_ = 0, top_k_ = 0;
    int mask_token_ = 0, n_vocab_ = 0, head_out_ = 0;
    float theta_scale_ = 0.f, eps_ = 0.f;
    std::vector<int> tap_layers_;
    std::vector<Layer> layers_;
    std::vector<void*> allocs_;

    // device scratch (row counts: context rows up to 64, a block Block)
    float *x_ = nullptr, *xn_ = nullptr, *conv_ = nullptr, *tmp_ = nullptr, *fn_ = nullptr, *dyn_ = nullptr;
    float *qraw_ = nullptr, *qn_ = nullptr, *kraw_ = nullptr, *kn_ = nullptr, *v_ = nullptr, *ao_ = nullptr;
    float *gate_ = nullptr, *up_ = nullptr, *swi_ = nullptr, *score_ = nullptr;
    float *logits_ = nullptr, *hp_ = nullptr, *top_val_ = nullptr;
    int32_t* top_idx_ = nullptr;
    void* q8x_ = nullptr;
    void* xil_ = nullptr;   ///< the interleaved q8_1 copy for the few head rows
    size_t q8x_bytes_ = 0;
    size_t vram_bytes_ = 0;

    // host side
    std::vector<float> mask_emb_, emb_host_;
    struct DraftCache {
        std::vector<int32_t> ids;
        std::vector<float> probs;
        int d = 0;
        int64_t pos = -1;
        int32_t anchor = -1;
    };
    int n_slots_ = 1;
    std::vector<DraftCache> caches_;
};

}  // namespace strata::poly
