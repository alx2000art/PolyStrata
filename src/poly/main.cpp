// src/poly/main.cpp - strata-poly: GLM 5.3 Flash from its GGUF.
//
//   strata-poly --model M.gguf --tokens 1,2,3 [--max-new N]   one prompt; prints the generated ids
//   strata-poly --model M.gguf --serve                        the line protocol serve/server.py speaks
//
// The protocol is the one `strata --serve` speaks (src/program/generate.cpp): GEN, GENI for a prompt with pictures,
// STOP and QUIT in, and RESUME, PP, T, DONE and ERR out.
#include "conversations.hpp"
#include "engine.hpp"
#include "guesses.hpp"
#include "strata/core/conversation_memory.hpp"
#include "strata/spec/draft_policy.hpp"
#include "strata/spec/suffix_drafter.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <iostream>
#include <mutex>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#undef far   // a word of this file's
#endif

#ifndef STRATA_VERSION
#define STRATA_VERSION "dev"
#endif

namespace {

using strata::poly::CacheOptions;
using strata::poly::Conversations;
using strata::poly::Engine;
using strata::poly::Guesses;
using strata::poly::KvFmt;
using strata::poly::Options;
using Clock = std::chrono::steady_clock;

double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

// DBG(eagle3) STRATA_EAGLE_STATS=1: the drafter.s first guess is compared with the token the model itself picked,
// so the head's own top-1 accuracy is measured without the window or the policy in the way.
const bool eagle_stats = [] {
    const char* v = std::getenv("STRATA_EAGLE_STATS");
    return v != nullptr && v[0] == '1';
}();

// serve() saves the experts' use after its first answer and then after an answer when the last save is this long
// ago, and not only when it is told to quit: a server that is ended on Windows takes its engine with it at once.
// A save is a file of some 40 KB and a rename.
constexpr double kProfileSaveMs = 10000.0;

// A window longer than the block's (Engine::block_window) is for a copy: a repeat of the conversation whose
// match is this many tokens or more.  A repeat of a few tokens is in any text, and what followed it there is
// seldom what follows here for long.
constexpr int kCopyMatch = 8;

// With batch slots a prompt is read in pieces: between two, a BYIELD can stop the read and the slots write for half
// the time the piece took.  A piece is a call (max_rows()) while slots write, so that they are not held up long,
// and this many calls while none does, as Strata's engine reads its chunks.
constexpr int kPiece = 8;

struct Sampling {
    float temperature = 0.f;   // 0: the most likely token
    float top_p = 1.f, min_p = 0.f;
    int top_k = 20;            // 0: no limit
    int penalty_last_n = 0;
    float penalty_repeat = 1.f, penalty_freq = 0.f, penalty_present = 0.f;
    unsigned long long seed = 0;
};

void print_top(const float* logits, int n_vocab, int n);   // below once(): the loop watch's dumps use it

// llama.cpp's sampler chain in its default order: penalties, top-k, top-p, min-p, temperature, then the draw.
class Sampler {
public:
    int pick(const float* logits, int n_vocab, const Sampling& s, const std::vector<int32_t>& history,
             std::mt19937_64& rng) {
        struct Timing {
            Sampler& self;
            const Clock::time_point t0;
            ~Timing() {
                self.ms_ += ms_since(t0);
                ++self.calls_;
            }
        } timing{*this, Clock::now()};
        // The logits are the engine's pinned row for this step, refilled before the next one: the penalties go on
        // them where they lie (517 KB less copied a token) and are taken back after the draw, so a second pick of
        // the same row starts from the raw values.
        struct Undo {
            Sampler& self;
            float* l;
            ~Undo() {
                if (l) self.unpenalize(l);
            }
        } undo{*this, nullptr};
        if (penalizes(s)) {
            float* l = const_cast<float*>(logits);
            penalize(s, history, l);
            undo.l = l;
            logits = l;
        }
        if (s.temperature <= 0.f) return strata::poly::most_likely(logits, n_vocab);

        // The k best, the best first and of equals the lower id.  A token is a candidate only when it beats the
        // worst of the k so far, which is the heap's first; most of a vocabulary never does.
        auto by_logit = [](const Cand& a, const Cand& b) { return a.logit != b.logit ? a.logit > b.logit : a.id < b.id; };
        const size_t k = s.top_k > 0 ? std::min((size_t) s.top_k, (size_t) n_vocab) : (size_t) n_vocab;
        cand_.clear();
        for (int i = 0; i < n_vocab; ++i) {
            if (cand_.size() == k) {
                if (!(logits[i] > cand_.front().logit)) continue;   // an equal with a higher id is no better
                std::pop_heap(cand_.begin(), cand_.end(), by_logit);
                cand_.back() = {logits[i], i};
            } else {
                cand_.push_back({logits[i], i});
            }
            std::push_heap(cand_.begin(), cand_.end(), by_logit);
        }
        std::sort_heap(cand_.begin(), cand_.end(), by_logit);

        if (s.top_p < 1.f) {
            softmax();
            double cum = 0.0;
            size_t keep = cand_.size();
            for (size_t i = 0; i < cand_.size(); ++i) {
                cum += p_[i];
                if (cum >= s.top_p) {
                    keep = i + 1;
                    break;
                }
            }
            cand_.resize(keep);
        }
        if (s.min_p > 0.f) {
            const float floor = cand_[0].logit + std::log(s.min_p);
            size_t keep = 1;
            while (keep < cand_.size() && cand_[keep].logit >= floor) ++keep;
            cand_.resize(keep);
        }
        for (Cand& c : cand_) c.logit /= s.temperature;
        softmax();
        return cand_[std::discrete_distribution<size_t>(p_.begin(), p_.end())(rng)].id;
    }

    // STRATA_POLY_SAMPLE_DEBUG=1: the sampler's own cost, a line a request (the host's share of a token)
    void report(const char* tag) {
        static const bool on = std::getenv("STRATA_POLY_SAMPLE_DEBUG") != nullptr;
        if (!on || calls_ == 0) return;
        std::fprintf(stderr, "[sample] %s: %lld picks, %.3f ms each\n", tag, (long long) calls_,
                     ms_ / (double) calls_);
        ms_ = 0;
        calls_ = 0;
    }

private:
    struct Cand {
        float logit;
        int id;
    };

    static bool penalizes(const Sampling& s) {
        return s.penalty_last_n != 0 &&
               (s.penalty_repeat != 1.f || s.penalty_freq != 0.f || s.penalty_present != 0.f);
    }

    // On the logits themselves (see pick()): what each touched id held before, so unpenalize() puts it back
    void penalize(const Sampling& s, const std::vector<int32_t>& history, float* l) {
        const size_t n = s.penalty_last_n < 0 ? history.size() : std::min(history.size(), (size_t) s.penalty_last_n);
        seen_.clear();
        for (size_t i = history.size() - n; i < history.size(); ++i) ++seen_[history[i]];
        undo_.clear();
        undo_.reserve(seen_.size());
        for (const auto& [id, count] : seen_) {
            float& v = l[(size_t) id];
            undo_.push_back({(size_t) id, v});
            v = v <= 0.f ? v * s.penalty_repeat : v / s.penalty_repeat;
            v -= (float) count * s.penalty_freq + s.penalty_present;
        }
    }

    void unpenalize(float* l) {
        for (const auto& [id, was] : undo_) l[id] = was;
        undo_.clear();
    }

    void softmax() {
        p_.resize(cand_.size());
        float mx = cand_[0].logit;
        for (const Cand& c : cand_) mx = std::max(mx, c.logit);
        double sum = 0.0;
        for (size_t i = 0; i < cand_.size(); ++i) sum += p_[i] = std::exp((double) (cand_[i].logit - mx));
        for (double& p : p_) p /= sum;
    }

    std::vector<Cand> cand_;
    std::vector<std::pair<size_t, float>> undo_;   ///< what penalize() changed, for unpenalize()
    std::vector<double> p_;
    std::unordered_map<int32_t, int> seen_;
    double ms_ = 0.0;          ///< pick()'s own time and calls, for report()
    long long calls_ = 0;
};

bool parse_ids(const char* s, std::vector<int32_t>& out) {
    out.clear();
    while (*s == ' ') ++s;
    while (*s != '\0') {
        char* end = nullptr;
        const long long v = std::strtoll(s, &end, 10);
        if (end == s || v < 0 || v > INT32_MAX) return false;
        out.push_back((int32_t) v);
        s = end;
        while (*s == ' ') ++s;
        if (*s == ',') ++s;
        else if (*s != '\0') return false;
    }
    return !out.empty();
}

uint64_t fnv1a(const void* p, size_t n, uint64_t h = 1469598103934665603ull) {
    const uint8_t* b = (const uint8_t*) p;
    for (size_t i = 0; i < n; ++i) h = (h ^ b[i]) * 1099511628211ull;
    return h;
}

// A request's pictures: strata-vision's records (tools/vision/strata_vision.cpp), one after the other in the
// order of the prompt.
struct Pictures {
    std::vector<float> rows;
    std::vector<strata::poly::Image> at;
};

// Reads a request's pictures and finds their places: each takes the next run of `pad` in ids, a token a row.
// Those ids then become numbers below zero made from the picture, so that the conversation cache tells a picture
// from another one of the same size.  Returns what is wrong, or nothing.
std::string take_pictures(const std::string& path, int32_t pad, int n_embd, std::vector<int32_t>& ids, Pictures& out) {
    struct Record {
        int n, nx;
        size_t off;
    };
    std::vector<Record> records;
    out = Pictures{};
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return "cannot open " + path;
    std::string err;
    for (;;) {
        int32_t hdr[5];   // 'SVE1', rows, rows of a line, lines, a row's floats
        const size_t got = std::fread(hdr, sizeof(int32_t), 5, f);
        if (got == 0) break;
        if (got != 5 || hdr[0] != 0x31455653 || hdr[1] < 1 || hdr[1] > 1 << 20 || hdr[2] < 1 || hdr[3] < 1 ||
            (int64_t) hdr[2] * hdr[3] != hdr[1] || hdr[4] != n_embd) {
            err = "bad embeddings file (expected strata-vision records of width " + std::to_string(n_embd) + ")";
            break;
        }
        const size_t off = out.rows.size(), count = (size_t) hdr[1] * (size_t) n_embd;
        out.rows.resize(off + count);
        if (std::fread(out.rows.data() + off, sizeof(float), count, f) != count) {
            err = "short embeddings file";
            break;
        }
        records.push_back({hdr[1], hdr[2], off});
    }
    std::fclose(f);
    if (!err.empty()) return err;

    size_t i = 0;
    for (size_t k = 0; k < records.size(); ++k) {
        const Record& r = records[k];
        while (i < ids.size() && ids[i] != pad) ++i;
        for (int j = 0; j < r.n; ++j)
            if (i + (size_t) j >= ids.size() || ids[i + (size_t) j] != pad)
                return "picture " + std::to_string(k + 1) + " has " + std::to_string(r.n) +
                       " rows and the prompt fewer places for it";
        const float* rows = out.rows.data() + r.off;
        const int32_t grid[2] = {r.n, r.nx};
        const uint64_t h = fnv1a(rows, (size_t) r.n * (size_t) n_embd * sizeof(float), fnv1a(grid, sizeof grid));
        for (int j = 0; j < r.n; ++j)
            ids[i + (size_t) j] = -1 - (int32_t) ((h + (uint64_t) j * 0x9E3779B97F4A7C15ull) >> 33);
        out.at.push_back({(int64_t) i, r.n, r.nx, rows});
        i += (size_t) r.n;
    }
    if (std::find(ids.begin() + (std::ptrdiff_t) i, ids.end(), pad) != ids.end())
        return "the prompt has more pictures than the embeddings file";
    if (!ids.empty() && ids.back() < 0) return "a prompt cannot end in a picture";
    return {};
}

// stdin on its own thread, so a STOP is seen while a request runs
class Lines {
public:
    Lines() : th_([this] { read(); }) { th_.detach(); }

    std::string pop() {
        std::unique_lock<std::mutex> l(m_);
        cv_.wait(l, [this] { return !q_.empty(); });
        std::string s = std::move(q_.front());
        q_.pop_front();
        return s;
    }
    /// The next line when there is one.
    bool try_pop(std::string& s) {
        std::lock_guard<std::mutex> l(m_);
        if (q_.empty()) return false;
        s = std::move(q_.front());
        q_.pop_front();
        return true;
    }
    /// The lines waiting that start with `head`, out of the queue, the others left in their order.
    std::vector<std::string> take(const char* head) {
        std::lock_guard<std::mutex> l(m_);
        std::vector<std::string> out;
        for (auto it = q_.begin(); it != q_.end();) {
            if (it->rfind(head, 0) == 0) {
                out.push_back(std::move(*it));
                it = q_.erase(it);
            } else {
                ++it;
            }
        }
        return out;
    }

    std::atomic<bool> stop{false};

private:
    void read() {
        std::string l;
        while (std::getline(std::cin, l)) {
            if (!l.empty() && l.back() == '\r') l.pop_back();
            if (l == "STOP") stop.store(true);
            else push(l);
        }
        push("QUIT");
    }
    void push(std::string s) {
        { std::lock_guard<std::mutex> l(m_); q_.push_back(std::move(s)); }
        cv_.notify_one();
    }

    std::mutex m_;
    std::condition_variable cv_;
    std::deque<std::string> q_;
    std::thread th_;
};

// What the conversation cache is told on the command line.
struct CacheFlags {
    CacheOptions o;
    long long min_free_mib = 2560;   // parking leaves this much physical RAM free
    bool park_auto = false;          // --conversation-cache-mib auto: park_mib from the RAM free once loaded
};

struct Session {
    Engine& engine;
    std::vector<int32_t> eos;
    CacheFlags flags;
    Conversations<Engine> kept;   // the conversation in the engine, and the parked ones
    Sampler sampler;
    std::mt19937_64 rng{std::random_device{}()};
    const std::vector<int32_t>* follow = nullptr;   // --follow: the answer's tokens, taken in place of the picks
    const float* picked_from = nullptr;             // the logits of the last token picked
    long long asked = 0, reused = 0;   // prompt tokens of every request, and those of them not read again
    // Guesses at the tokens to come, checked a window at a time (Engine::window).  They come from the block some
    // files carry for it (Engine::draft), and from the conversation: when the last tokens repeat an earlier stretch
    // of it, what followed there is the guess.  The policy learns from the windows so far, their hits and their
    // time, which of the two pays.  It and the repeats are the other engine's (strata/spec).
    int most;                             // the tokens of a window at most; 1: no guesses
    bool look;                            // guess from repeats
    strata::spec::SuffixDrafter repeats;
    strata::spec::DraftPolicy policy;
    Guesses guesses;                      // whether the block is asked in a round, and for how many (guesses.hpp)
    int piece_calls = kPiece;             // generate()'s pieces when it is given `between`

    Session(Engine& e, std::vector<int32_t> eos_ids, const CacheFlags& f, int lookup)
        : engine(e), eos(std::move(eos_ids)), flags(f), kept(e, with_floor(f, e)),
          most(lookup > 0 || e.drafts() ? std::min<int>(e.max_window(), strata::spec::DraftPolicy::kMaxT) : 1),
          look(lookup > 0 && most > 1),
          repeats(std::max(lookup, 3), 64, (size_t) e.max_context() + 4096), policy(most) {}

    // A session file holds raw state and rows, which mean nothing to another engine: the numbers they are laid out
    // by, and the model's own size (two models of one shape differ there first), are the whole check.  Every number
    // here is the same on every run of the same files - nothing of how much VRAM was free at the start.
    static uint64_t fingerprint(const Engine& e) {
        uint64_t h = 1469598103934665603ull;   // FNV-1a over the numbers a session file is laid out by
        const auto mix = [&h](uint64_t v) {
            for (int i = 0; i < 8; ++i) h = (h ^ ((v >> (8 * i)) & 0xff)) * 1099511628211ull;
        };
        mix((uint64_t) e.n_embd());
        mix((uint64_t) e.n_vocab());
        mix((uint64_t) e.state_bytes());
        mix((uint64_t) e.row_bytes());
        mix((uint64_t) e.max_window());
        mix((uint64_t) e.model_expert_bytes());
        return h;
    }

    static CacheOptions with_floor(const CacheFlags& f, const Engine& e) {
        CacheOptions o = f.o;
        o.log = stderr;
        o.fingerprint = fingerprint(e);
        o.admit = [floor = (uint64_t) f.min_free_mib << 20](size_t bytes) {
            return strata::core::conversation_memory_admit(strata::core::available_host_bytes(), bytes, floor);
        };
        return o;
    }

    bool is_eos(int32_t t) const { return std::find(eos.begin(), eos.end(), t) != eos.end(); }

    struct Result {
        int64_t produced = 0, resume = 0, read = 0;
        int64_t gave_way = -1;   // where `between` stopped the read
        int64_t guessed = 0, guessed_right = 0;
        long long eagle_hit = 0, eagle_tot = 0;   // DBG(eagle3) STRATA_EAGLE_STATS: the first draft against the model's pick
        long long eagle_seed_hit = 0, eagle_seed_tot = 0;   // DBG(eagle3) the x_n-seeded draft against x_{n+1}
        double prompt_ms = 0, decode_ms = 0;
        const char* finish = "length";
    };

    // Reads the prompt and generates.  on_token gets every token, the end-of-sequence one included.  The rows of
    // the prompt's pictures have ids below zero (take_pictures()); `pad` is the token they stand in for.
    // `checkpoints` are the places the prompt's turns begin, which the server reads from its template: a checkpoint
    // goes at each, so a client that edits or regenerates a turn is taken up where that turn begins.
    // `between`, when given, reads the prompt in pieces of piece_calls calls and is asked after each but the last
    // one, with where the read is: false stops it there, as a cancel does, and the conversation holds what was read.
    template<class OnToken, class OnProgress>
    Result generate(const std::vector<int32_t>& ids, const Pictures& pictures, int32_t pad,
                    std::vector<int64_t> checkpoints, int64_t max_new, const Sampling& s,
                    const std::atomic<bool>& stop, OnToken on_token, OnProgress on_progress,
                    const std::function<bool(int64_t)>* between = nullptr) {
        Result r;
        const int64_t n = (int64_t) ids.size();
        Clock::time_point t0 = Clock::now(), shown = t0;   // bringing a parked conversation back is prompt time
        engine.images(pictures.at.data(), (int) pictures.at.size());
        r.resume = kept.resume(ids);
        if (const size_t freed = engine.trim_kv(n)) {
            const int had = engine.cached_experts();
            engine.mind_vram();
            std::fprintf(stderr, "strata-poly: the attention caches gave back %.2f GiB that this request and the one "
                                 "before do not reach; the expert cache %d -> %d experts\n",
                         double(freed) / double(1ull << 30), had, engine.cached_experts());
        }
        kept.checkpoints_at(std::move(checkpoints));
        asked += n;
        reused += r.resume;
        on_progress(r.resume, n, 0.0, true);
        if (s.seed != 0) rng.seed(s.seed);

        // The last token goes in alone, for the logits that come with it.  The tokens before it go in as many at
        // a time as the engine takes.  A prompt without pictures goes in several calls' worth at once, which the
        // engine reads faster than the calls (read()), and the checkpoints due inside are the engine's to write.
        // One with pictures goes in a call at a time up to the next checkpoint, a picture whole.
        const bool text = pictures.at.empty();
        std::vector<std::pair<int64_t, uint8_t*>> due;
        std::vector<Engine::Mark> marks;
        for (int64_t i = r.resume; i < n;) {
            if (stop.load()) {
                r.finish = "cancel";
                break;
            }
            const bool last = i == n - 1;
            const int64_t most = between ? (int64_t) piece_calls * engine.max_rows() : INT64_MAX;
            const int64_t room = std::min<int64_t>({n - 1 - i, text ? engine.max_read() : engine.max_rows(), most});
            const int64_t m = last ? 1 : text ? room : engine.whole(i, kept.until_checkpoint(i, room));
            kept.before(i, last);
            if (text && !last) {
                kept.inside(i, m, due);
                marks.clear();
                for (const auto& d : due) marks.push_back({(int) d.first, d.second});
                // A long prompt is one read.  Between its layers the read says how far it is, and a request that
                // was stopped gives it up there: the conversation is then at its last checkpoint.
                const std::function<bool(int, int)> turn = [&](int done, int of) {
                    if (stop.load()) return false;
                    if (ms_since(shown) >= 500.0) {
                        on_progress(i + m * done / of, n, ms_since(t0), false);
                        shown = Clock::now();
                    }
                    return true;
                };
                if (!engine.read(ids.data() + i, (int) m, marks.data(), (int) marks.size(), &turn)) {
                    kept.rewind();
                    r.finish = "cancel";
                    break;
                }
            } else {
                if (last) engine.end_read();   // the last token, as the answer's, with the whole expert cache
                engine.eval(ids.data() + i, (int) m, last);
            }
            kept.read(ids.data() + i, m);
            i += m;
            r.read += m;
            if (ms_since(shown) >= 500.0 || last) {
                on_progress(i, n, ms_since(t0), false);
                shown = Clock::now();
            }
            if (between && i < n - 1 && !(*between)(i)) {
                r.gave_way = i;
                r.finish = "cancel";
                break;
            }
        }
        engine.end_read();
        kept.prompt_was(n);
        r.prompt_ms = ms_since(t0);
        if (std::strcmp(r.finish, "cancel") == 0) return r;

        t0 = Clock::now();
        std::vector<int32_t> history = kept.seq();
        std::replace_if(history.begin(), history.end(), [](int32_t t) { return t < 0; }, pad);
        if (look) {
            repeats.reset();
            repeats.append(history.data(), history.size());
        }
        // STRATA_POLY_LOOP_WATCH=1: a run of one token 32 long prints the top logits of the run's steps -
        // the '#606' loop's live state, caught while it still is one.  The logits identical step to step say
        // the decode's state stopped moving (a per-step write the replay misses); logits that change under a
        // stuck argmax say the sampler or the caches; how they change is which of those to hunt.  The same
        // window of tokens coming round a third time is the loop the answers showed instead (a paragraph
        // that repeats, no 32 tokens alike): the window and its ids print with the logits behind it.
        const bool loop_watch = std::getenv("STRATA_POLY_LOOP_WATCH") != nullptr;
        int32_t watch_tok = 0;
        int watch_run = 0, watch_left = 0;
        static constexpr size_t kWin = 48;   // tokens of the window the loop repeats
        std::vector<int32_t> win;
        std::unordered_map<uint64_t, int> win_seen;
        const auto pick = [&](const float* logits) {
            picked_from = logits;
            if (follow && r.produced < (int64_t) follow->size()) return (*follow)[(size_t) r.produced];
            return (int32_t) sampler.pick(logits, engine.n_vocab(), s, history, rng);
        };
        // Shows a token.  False when the answer ends with it.
        const auto show = [&](int32_t t) {
            if (loop_watch) {
                if (t == watch_tok) ++watch_run; else { watch_tok = t; watch_run = 1; }
                if (watch_run >= 32 && watch_left <= 0) watch_left = 12;
                // the same kWin tokens again: the paragraph loop the answers showed
                win.push_back(t);
                if (win.size() > kWin) win.erase(win.begin());
                if (win.size() == kWin) {
                    uint64_t h = 1469598103934665603ull;
                    for (int32_t v : win) h = (h ^ (uint32_t) v) * 1099511628211ull;
                    const int seen = ++win_seen[h];
                    if (seen == 3) {
                        watch_left = 12;
                        std::fprintf(stderr, "[loop606] window of %zu tokens, 3rd time, pos %lld, ids:",
                                     kWin, (long long) history.size());
                        for (int32_t v : win) std::fprintf(stderr, " %d", (int) v);
                        std::fprintf(stderr, "\n");
                    }
                }
                if (watch_left > 0) {
                    --watch_left;
                    std::fprintf(stderr, "[loop606] step %d of %dx %d, pos %lld: ", watch_run, watch_run,
                                 watch_tok, (long long) history.size());
                    print_top(picked_from, engine.n_vocab(), 8);
                }
            }
            on_token(t);
            ++r.produced;
            history.push_back(t);
            if (look) repeats.append(t);
            if (is_eos(t)) r.finish = "stop";
            else if (stop.load()) r.finish = "cancel";
            else return r.produced < max_new;
            return false;
        };
        if (max_new > 0) {
            int32_t w[strata::spec::DraftPolicy::kMaxT], d[strata::spec::DraftPolicy::kMaxT];
            int32_t t = pick(engine.logits());   // picked, and not shown yet
            int dbg_round = 0;   // DBG(eagle3): the first rounds of THIS generate (a phase or a prompt)
            while (show(t)) {
                // t goes into the model now, and with it guesses at what follows when there are any that pay
                const Clock::time_point round = Clock::now();
                const bool room = engine.pos() + most <= engine.max_context();
                const int offered = look && room ? repeats.propose(most - 1, w + 1) : 0;
                const int match = repeats.last_match();
                const int block_window = engine.block_window();
                const int widest = match >= kCopyMatch ? most : std::min(most, block_window);   // this round's window
                const int k = std::min(offered, widest - 1);
                // A repeat that fills the window, from a match of a length that has been right nine times in ten,
                // is taken as it is: the block would mostly say the same, and asking it takes time.  Otherwise the
                // block guesses, each guess from the one before, while a guess more pays (Guesses).
                // taps-only: снимаем состояния, но догадок не спрашиваем - офлайн-метки должны быть
                // выбором модели, а не предложением головы
                const bool blocks = engine.drafts() && !Engine::eagle_taps_only() && room &&
                                    !(k == widest - 1 && policy.lookup_rate(match) >= 0.9);
                const int64_t round_swaps0 = engine.stats().swapped_experts;
                const bool ask = guesses.begin(blocks, policy);
                // the round's time, as the policy counts it: a window of `in` tokens wrote n of them.  A round that
                // swapped cold experts into VRAM (warm-up churn) is not measured: the swap's cost would pollute
                // ms_[t] and the gate as if it were the window's (upstream 9da6ae978).
                const auto count = [&](int in, int n) {
                    const bool warmup = engine.stats().swapped_experts > round_swaps0;
                    return guesses.end(in, n, ms_since(round), engine.took_record(), warmup);
                };
                strata::spec::DraftPolicy::Pick use = policy.choose(1, k, match);
                if (ask) {
                    // DBG(eagle3) STRATA_EAGLE_DRAFT_PREV=1 seeds the first draft with the token just
                    // written (x_n) instead of the next one (x_{n+1}): the pair (embedding of x_n, h_n)
                    // is what EAGLE is trained on, and the draft should then be x_{n+1} itself, which
                    // the round already knows - a high hit rate names the scheme
                    static const bool draft_prev = [] {
                        const char* v = std::getenv("STRATA_EAGLE_DRAFT_PREV");
                        return v != nullptr && v[0] == '1';
                    }();
                    int n_d = 0;
                    const bool batch = engine.draft_batch();   // DFlash-2: one block pass gives every draft
                    for (int32_t from = (draft_prev && !history.empty()) ? history.back() : t;
                         n_d < std::min(most, block_window) - 1 && (batch || guesses.wants(n_d)); from = d[n_d++]) {
                        float p = 0.f;
                        const Clock::time_point asked_at = Clock::now();
                        d[n_d] = engine.draft(from, n_d, &p);
                        if (draft_prev && n_d == 0) {
                            ++r.eagle_seed_tot;
                            if (d[0] == t) ++r.eagle_seed_hit;
                        }
                        if (!guesses.takes(n_d, p, ms_since(asked_at), batch)) break;
                    }
                    use = policy.choose(1 + n_d, k, match);
                }
                if (use.t == 1) {
                    engine.eval(&t, 1, true);
                    kept.read(&t, 1);
                    t = pick(engine.logits());
                    policy.observe(false, 1, 0, 0, count(1, 1));
                    continue;
                }
                w[0] = t;
                if (!use.lookup) std::copy(d, d + use.t - 1, w + 1);
                engine.window(w, use.t);
                // logits_of(i) is what follows w[i].  A guess that is what was picked has been through the model
                // already; the token an answer ends with is shown and never fed, as without guesses.
                int right = 0;
                bool more = true;
                t = pick(engine.logits_of(0));
                // STRATA_EAGLE_STATS=1: how often the FIRST draft is what the model itself picked after the
                // round's known token - the head's own top-1 accuracy, with no policy in the way
                if (eagle_stats && use.t > 1) {
                    ++r.eagle_tot;
                    if (t == w[1]) ++r.eagle_hit;
                }
                if (eagle_stats && dbg_round < 12) {   // DBG(eagle3): the round's guesses against the model's
                    ++dbg_round;                        // own pick - the phase's shape, round by round
                    std::fprintf(stderr,
                                 "[eagle] round %d pos %lld: w0=%d g0=%d g1=%d g2=%d model=%d hit=%d use.t=%d\n",
                                 dbg_round, (long long) engine.pos(), (int) w[0], (int) d[0],
                                 (int) (use.t > 2 ? d[1] : -1), (int) (use.t > 3 ? d[2] : -1), (int) t,
                                 (int) (use.t > 1 && t == w[1]), (int) use.t);
                }
                while (right < use.t - 1 && t == w[right + 1] && (more = show(t))) t = pick(engine.logits_of(++right));
                engine.keep(right + 1);
                kept.read(w, right + 1);
                r.guessed += use.t - 1;
                r.guessed_right += right + (more ? 0 : 1);
                policy.observe(use.lookup, use.t, right, match, count(use.t, right + 1));
                if (!more) break;
            }
        }
        r.decode_ms = ms_since(t0);
        if (eagle_stats) guesses.dump();   // the rounds' measured shape: the window per size against a token alone
        if (eagle_stats && r.eagle_seed_tot > 0)
            std::fprintf(stderr, "[eagle] the x_n-seeded draft was x_{n+1} %lld of %lld (%.1f%%)\n",
                         r.eagle_seed_hit, r.eagle_seed_tot,
                         100.0 * double(r.eagle_seed_hit) / double(r.eagle_seed_tot));
        if (eagle_stats && r.eagle_tot > 0)
            std::fprintf(stderr, "[eagle] the drafter's first guess was the model's pick %lld of %lld (%.1f%%)\n",
                         r.eagle_hit, r.eagle_tot, 100.0 * double(r.eagle_hit) / double(r.eagle_tot));
        sampler.report("answer");
        return r;
    }
};

// GEN <max_new> [key=value ...] <id,id,...>, or GENI with the file of the prompt's pictures ahead of the ids and
// the key image_pad, the token whose runs in the ids are the pictures' places.  `checkpoints` are the places in the
// ids where the prompt's turns begin (the server knows the template's turn tokens), comma-separated; a single
// `turn_at` is the older spelling of one of them.  A checkpoint goes at each.
bool parse_gen(const std::string& line, long long& max_new, Sampling& s, int32_t& pad,
               std::vector<int64_t>& checkpoints, std::string& pictures, std::vector<int32_t>& ids) {
    const bool geni = line.rfind("GENI ", 0) == 0;
    char* p = nullptr;
    max_new = std::strtoll(line.c_str() + (geni ? 5 : 4), &p, 10);
    if (max_new < 1) return false;
    pad = -1;
    checkpoints.clear();
    for (;;) {   // key=value tokens, then the file and the ids
        while (*p == ' ') ++p;
        const char* start = p;
        while (*p != '\0' && *p != ' ') ++p;
        const std::string tok(start, (size_t) (p - start));
        const size_t eq = tok.find('=');
        if (eq == std::string::npos) {
            p = const_cast<char*>(start);
            break;
        }
        const std::string key = tok.substr(0, eq);
        const char* v = tok.c_str() + eq + 1;
        if (key == "temperature") s.temperature = std::strtof(v, nullptr);
        else if (key == "top_p") s.top_p = std::strtof(v, nullptr);
        else if (key == "top_k") s.top_k = std::atoi(v);
        else if (key == "min_p") s.min_p = std::strtof(v, nullptr);
        else if (key == "penalty_last_n") s.penalty_last_n = std::atoi(v);
        else if (key == "penalty_repeat") s.penalty_repeat = std::strtof(v, nullptr);
        else if (key == "penalty_freq") s.penalty_freq = std::strtof(v, nullptr);
        else if (key == "penalty_present") s.penalty_present = std::strtof(v, nullptr);
        else if (key == "seed") s.seed = std::strtoull(v, nullptr, 10);
        else if (key == "image_pad") pad = (int32_t) std::atoi(v);
        else if (key == "turn_at") {
            const long long at = std::strtoll(v, nullptr, 10);
            if (at > 0) checkpoints.push_back(at);
        } else if (key == "checkpoints") {
            const char* q = v;
            while (*q != '\0') {
                char* end = nullptr;
                const long long at = std::strtoll(q, &end, 10);
                if (end == q || at < 0) return false;
                if (at > 0) checkpoints.push_back(at);
                if (*end == '\0') break;
                if (*end != ',') return false;
                q = end + 1;
            }
        }
        // other keys belong to the other engine and are skipped
    }
    pictures.clear();
    if (geni) {
        const char* end = std::strchr(p, ' ');
        if (!end || end == p || pad < 0) return false;
        pictures.assign(p, (size_t) (end - p));
        p = const_cast<char*>(end);
    }
    return parse_ids(p, ids);
}

// A batch slot (--batch): a request that goes on in a sequence of its own, slot b in sequence b + 1, written with
// the others a token each at a time (Engine::step()), or, when the model has a DFlash-2 drafter, with a verified
// window of guesses per slot (Engine::step_spec(), one block per active slot).  Its prompt is read in sequence 0,
// which the conversation cache knows, and copied over.
struct Slot {
    bool active = false, stop = false;
    int32_t next = 0;               // picked and not fed yet
    long long produced = 0, max_new = 0;
    long long offered = 0, accepted = 0;   // DFlash drafts put through the window, and accepted
    Sampling s;
    std::mt19937_64 rng{std::random_device{}()};
    std::vector<int32_t> held;      // what its sequence has read: the prompt and the tokens fed since
    Clock::time_point t0;
};

int serve(Session& ss) {
    Engine& engine = ss.engine;
    std::vector<Slot> slots((size_t) engine.sequences() - 1);
    std::printf("INFO context=%d expert_slots=%d expert_cache_mib=%lld pool_workers=%d conversation_cache_mib=%lld "
                "conversation_cache_slots=%d conversation_cache_min_free_mib=%lld vram_free_mib=%lld vram_elastic=1 "
                "batch_slots=%d engine=" STRATA_VERSION "\n",
                engine.max_context(), engine.cached_experts(), (long long) (engine.cached_gib() * 1024.0),
                engine.threads(), (long long) ss.flags.o.park_mib, ss.flags.o.park_slots, ss.flags.min_free_mib,
                (long long) engine.vram_free_mib(), (int) slots.size());
    std::printf("READY %d stop\n", engine.max_context());
    if (engine.draft_batch() && !slots.empty())
        std::fprintf(stderr, "strata-poly: batch slots use DFlash-2 speculation (up to %d rows per active slot, "
                             "within %d-row steps)\n", engine.block_window(), engine.max_step_rows());
    std::fflush(stdout);

    static Lines lines;   // its thread may still be in a read when this function returns
    Pictures pictures;    // the engine reads the last request's until the next one's are set
    // the experts' use (--expert-profile): as if it was last saved long ago, so that the first answer saves it
    Clock::time_point saved = Clock::now() - std::chrono::milliseconds((long long) kProfileSaveMs);
    const auto writing = [&] {
        return std::any_of(slots.begin(), slots.end(), [](const Slot& sl) { return sl.active; });
    };
    // A token for every slot that writes: BT <slot> <token> each, and BDONE <slot> <produced> <finish> <ms> for a
    // slot that ends with it.  False when the engine failed, which leaves it in no known state.
    Sampler slot_sampler;
    std::vector<int> seqs;
    std::vector<int32_t> feed;
    std::vector<size_t> which;
    std::vector<int> active_slots, row_first, row_rows, keep_counts;
    const auto step = [&] {
        if (engine.draft_batch()) {
            active_slots.clear();
            row_first.assign(slots.size(), -1);
            row_rows.assign(slots.size(), 0);
            for (size_t b = 0; b < slots.size(); ++b)
                if (slots[b].active) active_slots.push_back((int) b);
            const int S = (int) active_slots.size();
            if (S == 0) return true;
            // One DFlash block per slot: 1+got rows share the target's batch window (the solo model uses four rows).
            const int max_total = std::min(engine.max_step_rows(), engine.max_rows());
            const int per_slot = std::max(1, std::min(engine.block_window(),
                                                      std::max(1, max_total / S)));
            seqs.clear();
            feed.clear();
            try {
                for (int ai = 0; ai < S; ++ai) {
                    const int b = active_slots[(size_t) ai];
                    Slot& sl = slots[(size_t) b];
                    const int64_t pos = (int64_t) sl.held.size();
                    const long long remaining = sl.max_new - sl.produced;
                    const long long room = (long long) engine.max_context() - pos;
                    int want = per_slot - 1;
                    want = (int) std::min<long long>(want, std::max<long long>(0, remaining - 1));
                    want = (int) std::min<long long>(want, std::max<long long>(0, room - 1));
                    if (sl.stop) want = 0;
                    int32_t ids[8] = {};
                    int got = 0;
                    if (want > 0) got = engine.draft_dflash(b + 1, sl.next, pos, want, ids, nullptr);
                    got = std::min(got, want);
                    row_first[(size_t) b] = (int) seqs.size();
                    row_rows[(size_t) b] = 1 + got;
                    seqs.push_back(b + 1);
                    feed.push_back(sl.next);
                    for (int j = 0; j < got; ++j) {
                        seqs.push_back(b + 1);
                        feed.push_back(ids[j]);
                    }
                }
                engine.step_spec(seqs.data(), feed.data(), (int) seqs.size());
            } catch (const std::exception& e) {
                std::fprintf(stderr, "strata-poly: batch: %s\n", e.what());
                std::printf("ERR %s\n", e.what());
                std::fflush(stdout);
                return false;
            }
            keep_counts.assign((size_t) S, 1);
            for (int ai = 0; ai < S; ++ai) {
                const int b = active_slots[(size_t) ai];
                Slot& sl = slots[(size_t) b];
                const int first = row_first[(size_t) b], rows = row_rows[(size_t) b];
                int processed = 0;
                bool finished = false;
                int32_t last_y = 0;
                for (int j = 0; j < rows; ++j) {
                    sl.held.push_back(feed[(size_t) first + (size_t) j]);
                    const int32_t y = (int32_t) slot_sampler.pick(engine.logits_of(first + j), engine.n_vocab(), sl.s,
                                                                  sl.held, sl.rng);
                    ++sl.produced;
                    ++processed;
                    last_y = y;
                    std::printf("BT %d %d\n", b, (int) y);
                    const char* fin = ss.is_eos(y) ? "stop" : sl.stop ? "cancel" : sl.produced >= sl.max_new ? "length"
                                    : (long long) sl.held.size() + 2 > engine.max_context() ? "length" : nullptr;
                    if (fin) {
                        std::printf("BDONE %d %lld %s %.1f\n", b, sl.produced, fin, ms_since(sl.t0));
                        sl.active = false;
                        finished = true;
                        break;
                    }
                    if (j + 1 < rows && y == feed[(size_t) first + (size_t) j + 1]) continue;
                    break;
                }
                keep_counts[(size_t) ai] = processed;
                sl.next = last_y;
                sl.offered += rows - 1;
                sl.accepted += std::max(0, processed - 1);
                if (finished && sl.offered > 0)
                    std::fprintf(stderr, "strata batch: slot %d: %lld of %lld DFlash drafts accepted\n", b,
                                 sl.accepted, sl.offered);
            }
            try {
                engine.commit_spec(keep_counts.data(), S);
            } catch (const std::exception& e) {
                std::fprintf(stderr, "strata-poly: batch: %s\n", e.what());
                std::printf("ERR %s\n", e.what());
                std::fflush(stdout);
                return false;
            }
            std::fflush(stdout);
            return true;
        }
        seqs.clear();
        feed.clear();
        which.clear();
        for (size_t b = 0; b < slots.size(); ++b)
            if (slots[b].active) {
                seqs.push_back((int) b + 1);
                feed.push_back(slots[b].next);
                which.push_back(b);
            }
        try {
            engine.step(seqs.data(), feed.data(), (int) seqs.size());
        } catch (const std::exception& e) {
            std::fprintf(stderr, "strata-poly: batch: %s\n", e.what());
            std::printf("ERR %s\n", e.what());
            std::fflush(stdout);
            return false;
        }
        for (size_t i = 0; i < which.size(); ++i) {
            Slot& sl = slots[which[i]];
            sl.held.push_back(feed[i]);
            const int32_t t = (int32_t) slot_sampler.pick(engine.logits_of((int) i), engine.n_vocab(), sl.s, sl.held, sl.rng);
            ++sl.produced;
            std::printf("BT %zu %d\n", which[i], (int) t);
            const char* fin = ss.is_eos(t) ? "stop" : sl.stop ? "cancel" : sl.produced >= sl.max_new ? "length"
                            : (long long) sl.held.size() + 2 > engine.max_context() ? "length" : nullptr;
            if (fin) {
                std::printf("BDONE %zu %lld %s %.1f\n", which[i], sl.produced, fin, ms_since(sl.t0));
                sl.active = false;
            }
            sl.next = t;
        }
        std::fflush(stdout);
        return true;
    };
    // A prompt that goes on from what a slot's sequence holds, further than from what sequence 0 holds, starts
    // from a copy of that: a request that left its slot to write alone again (with guesses), or the next turn of
    // a conversation a slot answered.
    const auto from_slot = [&](const std::vector<int32_t>& ids) {
        const auto common = [&](const std::vector<int32_t>& a) {
            size_t n = 0;
            while (n < a.size() && n < ids.size() && a[n] == ids[n]) ++n;
            return n;
        };
        size_t best = slots.size(), most = common(ss.kept.seq());
        for (size_t b = 0; b < slots.size(); ++b) {
            const std::vector<int32_t>& h = slots[b].held;
            if (!h.empty() && h.size() < ids.size() && common(h) == h.size() && h.size() > most) best = b, most = h.size();
        }
        if (best == slots.size()) return;
        engine.bind(0);
        ss.kept.leave();
        engine.copy_seq((int) best + 1, 0);
        ss.kept.adopt(slots[best].held);
    };
    // Between two pieces of a prompt read (Session::generate()): BSTOPs that came meanwhile, a BYIELD <slot> that
    // stops the read there to wait in that slot (YIELDED <slot> <tokens read>), and the slots' tokens for half the
    // time the piece took.  A read gives way only to a slot that does not write, with text alone, and with more than
    // a piece left: the rest is read the same way after it.
    int admit = -1, gives_to = -1;
    long long ids_n = 0;
    bool text = true, failed = false;
    Clock::time_point piece_t0;
    const std::function<bool(int64_t)> between = [&](int64_t at) {
        for (const std::string& l : lines.take("BSTOP ")) {
            const int b = std::atoi(l.c_str() + 6);
            if (b >= 0 && b < (int) slots.size()) slots[(size_t) b].stop = true;
        }
        int to = -1;
        for (const std::string& l : lines.take("BYIELD")) to = l.size() > 7 ? std::atoi(l.c_str() + 7) : -1;
        if (to >= 0 && to < (int) slots.size() && !slots[(size_t) to].active && (admit < 0 || to == admit) && text &&
            ids_n - at > (long long) engine.max_rows()) {
            gives_to = to;
            return false;
        }
        const double piece_ms = ms_since(piece_t0);
        const Clock::time_point t0 = Clock::now();
        while (writing() && ms_since(t0) < 0.5 * piece_ms)
            if (!step()) {
                failed = true;
                throw std::runtime_error("a batch step failed");
            }
        ss.piece_calls = writing() ? 1 : kPiece;
        piece_t0 = Clock::now();
        return true;
    };
    for (;;) {
        std::string line;
        if (!writing()) {
            line = lines.pop();
        } else if (!lines.try_pop(line)) {
            if (!step()) return 1;
            continue;
        }
        if (line == "QUIT") break;
        if (line.empty()) continue;
        // BSTOP <slot>: the slot ends with its next token.  BYIELD: a long read gives way to a shorter one in the
        // other engine only; this one reads it to its end.
        if (line.rfind("BSTOP ", 0) == 0) {
            const int b = std::atoi(line.c_str() + 6);
            if (b >= 0 && b < (int) slots.size()) slots[(size_t) b].stop = true;
            continue;
        }
        if (line.rfind("BYIELD", 0) == 0) continue;
        lines.stop.store(false);   // a STOP that came between requests is stale
        // BGEN <slot> <max_new> ... reads the prompt and picks its first token as GEN 1 does, then the request goes
        // on in that slot (BADM <slot> 1), or ends there (BADM <slot> 0)
        admit = -1;
        gives_to = -1;
        long long admit_max = 0;
        if (line.rfind("BGEN ", 0) == 0 || line.rfind("BGENI ", 0) == 0) {
            const bool img = line[4] == 'I';
            char* e1 = nullptr;
            const long b = std::strtol(line.c_str() + (img ? 6 : 5), &e1, 10);
            char* e2 = nullptr;
            const long long mn = std::strtoll(e1, &e2, 10);
            if (b < 0 || b >= (long) slots.size() || mn < 1 || e2 == e1) {
                std::printf("ERR BGEN: no such free slot (--batch %d) or a bad max_new (slot %ld, max_new %lld)\n",
                            (int) slots.size(), b, mn);
                std::fflush(stdout);
                continue;
            }
            if (slots[(size_t) b].active) {
                const Slot& busy = slots[(size_t) b];
                std::printf("ERR BGEN: no such free slot (--batch %d): slot %ld is active (produced %lld, max_new "
                            "%lld, stop %d)\n", (int) slots.size(), b, busy.produced, busy.max_new, (int) busy.stop);
                std::fflush(stdout);
                continue;
            }
            admit = (int) b;
            admit_max = mn;
            line = std::string(img ? "GENI 1" : "GEN 1") + e2;
        }
        long long max_new = 0;
        Sampling s;
        std::vector<int32_t> ids;
        int32_t pad = -1;
        std::vector<int64_t> checkpoints;
        std::string file;
        // VRAM [reserve_mib], the server's POST /v1/vram: the expert cache sized again between requests, to leave
        // that much VRAM to other programs; alone, back to what the engine started with
        if (line.rfind("VRAM", 0) == 0 && (line.size() == 4 || line[4] == ' ')) {
            if (writing()) {
                std::printf("ERR VRAM: not while batch slots are writing\n");
                std::fflush(stdout);
                continue;
            }
            char* end = nullptr;
            const bool bare = line.find_first_not_of(' ', 4) == std::string::npos;
            const long long reserve = bare ? -1 : std::strtoll(line.c_str() + 4, &end, 10);
            if (!bare && (end == line.c_str() + 4 || reserve < 0 || reserve > (1LL << 24))) {
                std::printf("ERR expected: VRAM [reserve_mib]\n");
                std::fflush(stdout);
                continue;
            }
            try {
                const Clock::time_point t0 = Clock::now();
                const int before = engine.cached_experts();
                // The operator's resize is the one thing a freeze gives way to (STRATA_FREEZE_EXPERTS):
                // the cache it leaves is what every request after reads, and stays frozen again.
                engine.unfreeze_experts();
                engine.resize_cache((int) reserve);
                engine.refreeze_experts();
                const long long free_mib = (long long) engine.vram_free_mib();
                std::fprintf(stderr, "strata-poly: VRAM %d MiB kept free: the expert cache %d -> %d of %d experts "
                                     "(%.2f of %.2f GiB), %lld MiB free now, in %.0f ms\n",
                             engine.reserve_mib(), before, engine.cached_experts(), engine.full_experts(),
                             engine.cached_gib(), engine.full_gib(), free_mib, ms_since(t0));
                std::printf("VRAM reserve_mib=%d expert_slots=%d expert_slots_full=%d expert_cache_mib=%lld "
                            "expert_cache_full_mib=%lld vram_free_mib=%lld prompt_chunk=%d\n",
                            engine.reserve_mib(), engine.cached_experts(), engine.full_experts(),
                            (long long) (engine.cached_gib() * 1024.0), (long long) (engine.full_gib() * 1024.0),
                            free_mib, engine.max_rows());
            } catch (const std::exception& e) {
                std::printf("ERR VRAM: %s\n", e.what());
            }
            std::fflush(stdout);
            continue;
        }
        // SAVE <path> / RESTORE <path>: the conversation the engine holds, whole, to or from a file between requests
        // (the server's /slots/0?action=save|restore).  The file holds the checkpoints, the rows and the state at
        // the end, so a restored conversation goes on from where it was found, its next turn reading none of it.
        // Answers as the core's server: SAVED / RESTORED <tokens> <bytes> <ms>; SERR <kind> 0 <reason> for a
        // refusal that leaves the engine in step; FATAL for a restore that failed after the device was written.
        if (line.rfind("SAVE ", 0) == 0 || line.rfind("RESTORE ", 0) == 0) {
            const bool save = line[0] == 'S';
            const std::string path = line.substr(save ? 5 : 8);
            if (writing()) {
                std::printf("SERR invalid 0 not while batch slots are writing\n");
                std::fflush(stdout);
                continue;
            }
            try {
                engine.bind(0);   // a session is sequence 0's; a batch slot may have been the bound one
            } catch (const std::exception& e) {
                std::printf("SERR invalid 0 %s\n", e.what());
                std::fflush(stdout);
                continue;
            }
            const Clock::time_point t0 = Clock::now();
            std::string why;
            try {
                if (save ? ss.kept.save_file(path, why) : ss.kept.load_file(path, why))
                    std::printf("%s %zu %zu %.1f\n", save ? "SAVED" : "RESTORED", ss.kept.seq().size(),
                                ss.kept.last_file_bytes(), ms_since(t0));
                else
                    std::printf("SERR %s 0 %s\n", ss.kept.last_file_error(), why.c_str());
            } catch (const std::bad_alloc&) {
                // host memory ran out while the file was being read or written, before the device was touched
                std::printf("SERR memory 0 not enough RAM for the session file\n");
            } catch (const std::exception& e) {
                if (save) {
                    std::printf("SERR io 0 %s\n", e.what());
                } else {
                    // load_file() read and checked the whole file before it touched the device: a throw is a device
                    // write that failed part way, and only a fresh engine can be trusted after that
                    std::printf("FATAL restoring the session file failed after the device state was changed: %s\n",
                                e.what());
                    std::fflush(stdout);
                    return 1;
                }
            }
            std::fflush(stdout);
            continue;
        }
        // LOGP <id,id,...>: teacher-forced scoring for the tokenizer gate.  Each id is fed on its own with
        // want_logits, and the log-probability of the NEXT id is written as `LP <pos> <id> <logp>`.  One id per
        // eval, so no prompt batching: the batched read keeps only the last position's logits.
        if (line.rfind("LOGP ", 0) == 0) {
            std::vector<int32_t> score_ids;
            if (!parse_ids(line.c_str() + 5, score_ids) || score_ids.size() < 2) {
                std::printf("ERR LOGP needs at least two ids\n");
                std::fflush(stdout);
                continue;
            }
            const int nv = engine.n_vocab();
            static const bool logp_dbg = std::getenv("STRATA_LOGP_DEBUG") != nullptr;
            bool outside = false;
            for (int32_t t : score_ids)
                outside = outside || t < 0 || t >= nv;
            if (outside) {
                std::printf("ERR a token id is outside the vocabulary\n");
                std::fflush(stdout);
                continue;
            }
            try {
                engine.bind(0);
                engine.reset();
                for (size_t i = 0; i + 1 < score_ids.size(); ++i) {
                    engine.eval(&score_ids[i], 1, true);
                    const float* lg = engine.logits();
                    if (logp_dbg && i == 0) {
                        const int mb = engine.main_vocab();
                        float mxb = lg[0], mxe = -1e30f;
                        for (int v = 1; v < mb; ++v) mxb = std::max(mxb, lg[v]);
                        for (int v = mb; v < nv; ++v) mxe = std::max(mxe, lg[v]);
                        std::fprintf(stderr, "[logp] nv=%d main=%d base_max=%.3f ext_max=%.3f ext:",
                                     nv, mb, mxb, mxe);
                        for (int v = mb; v < mb + 8 && v < nv; ++v) std::fprintf(stderr, " %.2f", lg[v]);
                        std::fprintf(stderr, "\n");
                        std::fflush(stderr);
                    }
                    float mx = lg[0];
                    for (int v = 1; v < nv; ++v) mx = std::max(mx, lg[v]);
                    double sum = 0.0;
                    for (int v = 0; v < nv; ++v) sum += std::exp((double) lg[v] - (double) mx);
                    const double lp = (double) lg[score_ids[i + 1]] - ((double) mx + std::log(sum));
                    std::printf("LP %zu %d %.9f\n", i, (int) score_ids[i + 1], lp);
                }
                std::printf("LPDONE %zu\n", score_ids.size() - 1);
            } catch (const std::exception& e) {
                std::printf("ERR %s\n", e.what());
            }
            std::fflush(stdout);
            continue;
        }
        if (line.rfind("GEN ", 0) != 0 && line.rfind("GENI ", 0) != 0) {
            std::printf("ERR expected: GEN <max_new> <id,id,...> or GENI <max_new> image_pad=<id> <file> <id,id,...>\n");
            std::fflush(stdout);
            continue;
        }
        if (!parse_gen(line, max_new, s, pad, checkpoints, file, ids)) {
            std::printf("ERR bad request\n");
            std::fflush(stdout);
            continue;
        }
        const long long n = (long long) ids.size();
        if (n + max_new > engine.max_context()) {
            std::printf("ERR prompt (%lld tokens) + max_new (%lld) exceeds the context (%d)\n", n, max_new,
                        engine.max_context());
            std::fflush(stdout);
            continue;
        }
        if (std::any_of(ids.begin(), ids.end(), [&](int32_t t) { return t >= engine.n_vocab(); })) {
            std::printf("ERR a token id is outside the vocabulary\n");
            std::fflush(stdout);
            continue;
        }
        std::string wrong;
        if (file.empty()) pictures = Pictures{};
        else if (!engine.sees()) wrong = "this model does not read pictures";
        else wrong = take_pictures(file, pad, engine.n_embd(), ids, pictures);
        if (!wrong.empty()) {
            std::printf("ERR %s\n", wrong.c_str());
            std::fflush(stdout);
            continue;
        }

        const strata::poly::Stats before = engine.stats();
        int64_t resume = 0;
        Session::Result r;
        int32_t first = -1;   // the token BGEN's read picks
        try {
            engine.bind(0);
            from_slot(ids);
            ids_n = n;
            text = pictures.at.empty();
            ss.piece_calls = writing() ? 1 : kPiece;
            piece_t0 = Clock::now();
            const int had = engine.cached_experts();
            if (engine.mind_vram())
                std::fprintf(stderr, "strata-poly: the expert cache %d -> %d experts (%.2f GiB) for the VRAM free "
                                     "now, %lld MiB left\n",
                             had, engine.cached_experts(), engine.cached_gib(), (long long) engine.vram_free_mib());
            r = ss.generate(
                ids, pictures, pad, checkpoints, max_new, s, lines.stop,
                [&](int32_t t) {
                    first = t;
                    std::printf("T %d\n", (int) t);
                    std::fflush(stdout);
                },
                [&](int64_t at, int64_t total, double ms, bool first) {
                    if (first) {
                        resume = at;
                        std::printf("RESUME %lld\n", (long long) at);
                    } else {
                        std::printf("PP %lld %lld %.0f %.1f\n", (long long) at, (long long) total, ms,
                                    ms > 0.0 ? 1000.0 * (double) (at - resume) / ms : 0.0);
                    }
                    std::fflush(stdout);
                },
                slots.empty() ? nullptr : &between);
            if (r.gave_way >= 0) {
                engine.copy_seq(0, gives_to + 1);
                slots[(size_t) gives_to] = Slot{};
                slots[(size_t) gives_to].held = ss.kept.seq();
                std::printf("YIELDED %d %lld\n", gives_to, (long long) r.gave_way);
            }
        } catch (const std::exception& e) {
            if (failed) return 1;   // step() said ERR: the slots' sequences are in no known state
            // the engine's state is unknown now: the conversation it was reading is lost
            ss.kept.drop();
            try { engine.reset(); } catch (const std::exception&) {}
            // The server reads ERR on stdout and consumes it; without this line the engine log (where
            // the diagnostics live) never says why a request failed - a graph that cannot instantiate, say.
            std::fprintf(stderr, "strata-poly: the request failed: %s\n", e.what());
            std::printf("ERR %s\n", e.what());
            std::fflush(stdout);
            continue;
        }
        // DONE <generated> <prompt> <prompt ms> <decode ms> <finish> <drafts accepted> <drafts offered> <reused>
        //      <experts from VRAM> <experts> <RAM blobs> <file blobs> <file MB> <prompt tokens read> <offloaded>
        const strata::poly::Stats& now = engine.stats();
        // the cache's share of the experts looked up while answering: a prompt batch's go through VRAM either way
        const long long hits = now.gpu_experts - before.gpu_experts;
        const long long misses = now.cpu_experts - before.cpu_experts;
        std::printf("DONE %lld %lld %.1f %.1f %s %lld %lld %lld %lld %lld 0 0 0.0 %lld 0 pool_hits=%lld "
                    "pool_misses=%lld\n",
                    (long long) r.produced, n, r.prompt_ms, r.decode_ms, r.finish, (long long) r.guessed_right,
                    (long long) r.guessed, (long long) r.resume, hits, hits + misses, (long long) r.read,
                    (long long) engine.pool_hits(), (long long) engine.pool_misses());
        std::fflush(stdout);
        if (admit >= 0) {
            Slot& sl = slots[(size_t) admit];
            const bool goes_on = std::strcmp(r.finish, "length") == 0 && first >= 0 && admit_max > 1 &&
                                 n + 2 <= engine.max_context();
            sl = Slot{};
            try {
                engine.copy_seq(0, admit + 1);
                sl.held = ss.kept.seq();
            } catch (const std::exception& e) {
                std::fprintf(stderr, "strata-poly: batch: %s\n", e.what());
                std::printf("ERR %s\n", e.what());
                std::fflush(stdout);
                return 1;
            }
            if (goes_on) {
                sl.active = true;
                sl.next = first;
                sl.produced = 1;
                sl.max_new = admit_max;
                sl.s = s;
                if (s.seed != 0) sl.rng.seed(s.seed + 1);
                sl.t0 = Clock::now();
            }
            std::printf("BADM %d %d\n", admit, goes_on ? 1 : 0);
            std::fflush(stdout);
        }
        if (ms_since(saved) >= kProfileSaveMs) {
            try {
                engine.save_profile();
            } catch (const std::exception& e) {   // the next start's cache is the worse for it, this run is not
                std::fprintf(stderr, "strata-poly: %s\n", e.what());
            }
            saved = Clock::now();
        }
    }
    std::fprintf(stderr, "strata-poly: %lld of %lld prompt tokens were not read again (%.1f%%); %zu conversations "
                         "parked in %zu MiB, %zu pushed out; %lld MiB of VRAM free at the end\n",
                 ss.reused, ss.asked, ss.asked > 0 ? 100.0 * (double) ss.reused / (double) ss.asked : 0.0,
                 ss.kept.parked(), ss.kept.parked_bytes() >> 20, ss.kept.evictions(), (long long) engine.vram_free_mib());
    return 0;
}

// The n most likely next tokens with their probabilities, to hold against another engine's on the same prompt.
void print_top(const float* logits, int n_vocab, int n) {
    std::vector<int> order((size_t) n_vocab);
    for (int i = 0; i < n_vocab; ++i) order[(size_t) i] = i;
    n = std::min(n, n_vocab);
    std::partial_sort(order.begin(), order.begin() + n, order.end(),
                      [logits](int a, int b) { return logits[a] > logits[b]; });
    const float top = logits[order[0]];
    double sum = 0.0;
    for (int i = 0; i < n_vocab; ++i) sum += std::exp((double) (logits[i] - top));
    std::fprintf(stderr, "top");
    for (int i = 0; i < n; ++i)
        std::fprintf(stderr, " %d:%.6g", order[(size_t) i], std::exp((double) (logits[order[(size_t) i]] - top)) / sum);
    std::fprintf(stderr, "\n");
}

int once(Session& ss, const std::vector<int32_t>& ids, const Pictures& pictures, int32_t pad, long long max_new,
         const Sampling& s, int top_probs) {
    std::atomic<bool> stop{false};
    std::string out;
    const Session::Result r = ss.generate(
        ids, pictures, pad, std::vector<int64_t>{}, max_new, s, stop,
        [&](int32_t t) {
            if (top_probs > 0) print_top(ss.picked_from, ss.engine.n_vocab(), top_probs);
            out += (out.empty() ? "" : ",") + std::to_string(t);
        },
        [](int64_t, int64_t, double, bool) {});
    std::printf("%s\n", out.c_str());
    const strata::poly::Stats& st = ss.engine.stats();
    const double experts = (double) std::max<int64_t>(st.gpu_experts + st.cpu_experts, 1);
    std::fprintf(stderr,
                 "prompt %lld tokens %.1f tok/s, generated %lld tokens %.2f tok/s (%s); experts from VRAM %.1f%%, "
                 "CPU experts %.1f ms/token, router wait %.1f ms/token, %lld experts swapped into VRAM, "
                 "%lld left out, %lld of %lld guessed tokens right\n",
                 (long long) r.read, r.prompt_ms > 0 ? 1000.0 * (double) r.read / r.prompt_ms : 0.0,
                 (long long) r.produced, r.decode_ms > 0 ? 1000.0 * (double) (r.produced - 1) / r.decode_ms : 0.0,
                 r.finish, 100.0 * (double) st.gpu_experts / experts, st.cpu_ms / (double) std::max<int64_t>(st.tokens, 1),
                 st.route_wait_ms / (double) std::max<int64_t>(st.tokens, 1), (long long) st.swapped_experts,
                 (long long) st.tail_experts, (long long) r.guessed_right, (long long) r.guessed);
    return 0;
}

// --check-batch K: K prompts, the --tokens one without its first 0, 1, ... K-1 tokens, each answered greedily on
// its own and then all of them together in their own sequences (Engine::step()).  Returns 1 when a token differs.
int check_batch(Engine& engine, const std::vector<int32_t>& ids, int k, long long max_new) {
    const auto read = [&](const std::vector<int32_t>& p) {
        engine.reset();
        for (size_t i = 0; i < p.size(); i += (size_t) engine.max_rows()) {
            const int m = (int) std::min(p.size() - i, (size_t) engine.max_rows());
            engine.eval(p.data() + i, m, i + (size_t) m == p.size());
        }
        return (int32_t) strata::poly::most_likely(engine.logits(), engine.n_vocab());
    };
    std::vector<std::vector<int32_t>> want((size_t) k), got((size_t) k);
    std::vector<int> seqs((size_t) k);
    std::vector<int32_t> next((size_t) k);
    for (int j = 0; j < k; ++j) {
        const std::vector<int32_t> p(ids.begin() + j, ids.end());
        engine.bind(0);
        int32_t t = read(p);
        for (long long n = 0; n < max_new; ++n) {
            want[(size_t) j].push_back(t);
            engine.eval(&t, 1, true);
            t = (int32_t) strata::poly::most_likely(engine.logits(), engine.n_vocab());
        }
    }
    const Clock::time_point t0 = Clock::now();
    for (int j = 0; j < k; ++j) {
        seqs[(size_t) j] = j + 1;
        engine.bind(j + 1);
        next[(size_t) j] = read(std::vector<int32_t>(ids.begin() + j, ids.end()));
    }
    engine.bind(0);
    const double read_ms = ms_since(t0);
    const Clock::time_point t1 = Clock::now();
    for (long long n = 0; n < max_new; ++n) {
        for (int j = 0; j < k; ++j) got[(size_t) j].push_back(next[(size_t) j]);
        engine.step(seqs.data(), next.data(), k);
        for (int j = 0; j < k; ++j)
            next[(size_t) j] = (int32_t) strata::poly::most_likely(engine.logits_of(j), engine.n_vocab());
    }
    const double step_ms = ms_since(t1);
    int rc = 0;
    for (int j = 0; j < k; ++j) {
        size_t same = 0;
        while (same < want[(size_t) j].size() && want[(size_t) j][same] == got[(size_t) j][same]) ++same;
        std::fprintf(stderr, "check-batch: sequence %d: the first %zu of %lld tokens as on its own\n", j + 1, same,
                     max_new);
        if (same < want[(size_t) j].size()) rc = 1;
    }
    std::fprintf(stderr, "check-batch: %d prompts read in %.0f ms, %lld steps of %d tokens in %.0f ms (%.1f tok/s "
                         "together)\n",
                 k, read_ms, max_new, k, step_ms, step_ms > 0 ? 1000.0 * (double) (max_new * k) / step_ms : 0.0);
    return rc;
}

void usage() {
    std::fprintf(stderr,
                 "usage: strata-poly --model FILE.gguf (--serve | --tokens ID,ID,... [--max-new N])\n"
                 "  --max-context N|auto   tokens the attention caches hold (default 8192); auto: the largest\n"
                 "                         that fits the free VRAM, ctx-kv-share of it budgeted for K/V (needs\n"
                 "                         --vram-pool)\n"
                 "  --ctx-cap N            the advertised ceiling auto will not pass (default 132768)\n"
                 "  --ctx-kv-share F       the share of the free VRAM the K/V budget may take (default 0.5)\n"
                 "  --threads N            CPU threads for the experts that are not in VRAM (default: all usable)\n"
                 "  --vram-reserve-mib N   VRAM left free beside the expert cache, 256 at least (default: a\n"
                 "                         thirty-second of the card, 256 to 768, or a sixteenth, 512 to 1024,\n"
                 "                         when the PC's free RAM is within 4 GiB of the model's files, and then\n"
                 "                         kept whole; else half of it after the first request)\n"
                 "  --vram-pool            claim the card's VRAM once at load (what is free but for the reserve above,\n"
                 "                         which is then the margin left outside), keep it for the whole run and move\n"
                 "                         it between the expert cache and the attention caches as the context grows\n"
                 "                         and shrinks, in 2 MiB pieces; nothing is given back to the card (needs VMM)\n"
                 "  --layer-split S        the model's layers across the CUDA devices this process sees, in their\n"
                 "                         order: S is auto (by each card's free VRAM) or the first layer of each\n"
                 "                         later card, as 20 or 20,30 (default: the first card alone)\n"
                 "  --expert-profile FILE  expert use counts: read to choose the cached experts, written back on\n"
                 "                         exit and by --serve after an answer, every 10 s at most\n"
                 "  --no-gpu-experts       keep every routed expert on the CPU\n"
                 "  --any-node             on a PC with several NUMA nodes, let the CPU threads run on any of them\n"
                 "                         (default: on the node whose memory holds most of the experts)\n"
                 "  --window N             the most tokens that go through the model at once while an answer is\n"
                 "                         written: the one that is known and guesses at the ones after it, which\n"
                 "                         count when they turn out right (1 = no guesses; default 8, of which\n"
                 "                         the block guesses 3, and 4 for GLM 5.3 Flash)\n"
                 "  --lookup N             guess what followed an earlier repeat of the last N or more tokens\n"
                 "                         (default 3, 0 = never)\n"
                 "  --no-draft             do not run the block that guesses ahead\n"
                 "  --draft-model FILE     a file of the same model to take that block from, when --model has none;\n"
                 "                         for Gemma 4, its draft model (a gemma4-assistant file)\n"
                 "  --draft-vocab N        the block guesses among the vocabulary's first N tokens (default:\n"
                 "                         131072 for Qwen3.6, Ornith and Tiel, all of it for the others; 0 = all)\n"
                 "  --no-graphs            launch a token's kernels one by one (default: a layer's are recorded once\n"
                 "                         as a CUDA graph and replayed)\n"
                 "  --kv-whole             give the attention caches VRAM for the whole context at load (default: as\n"
                 "                         the conversation grows, the expert cache having the rest until then)\n"
                 "  --kv fmt               the K and V attention caches' format: fp16 (default, unchanged) or q8_0\n"
                 "                         (ggml Q8_0 blocks: half the KV VRAM, slightly different answers); opt-in\n"
                 "  --expert-swaps N       while an answer is written, up to N experts it keeps using are on their way\n"
                 "                         into VRAM, in place of cached ones it uses less (default 64, 0 = the cache\n"
                 "                         stays as it was loaded)\n"
                 "  --prompt-batch N       prompt tokens read at a time (default 1024); about 1.4 MiB of VRAM each\n"
                 "  --stage-mib N          VRAM the experts outside the cache pass through in a prompt batch (default\n"
                 "                         2048, or what a layer's experts take when that is less); with less, more\n"
                 "                         of them are copied after the layer has routed\n"
                 "  --stage-ahead N        from N tokens, a batch copies those experts before it routes (default 1024,\n"
                 "                         0 = never)\n"
                 "  --stage-read-mib N     a prompt read of several batches grows the staging buffer to N MiB (at\n"
                 "                         most a layer's experts) with VRAM the expert cache lends it until the\n"
                 "                         answer starts (default 0 = never)\n"
                 "  --stage2-mib N         a second staging buffer: a batch's rounds go through two buffers in\n"
                 "                         turn, so a round's copy runs beside the multiplication of the round\n"
                 "                         before it instead of after it (default 0 = one buffer, the rounds in\n"
                 "                         line)\n"
                 "  --read-overlap N       1: the next chunk of a long prompt's read overlaps the last layers of the\n"
                 "                         chunk before, its uploads waiting by an event and not the card draining\n"
                 "                         (default 1; 0 = the card drains between the chunks)\n"
                 "  --file-reads N         1: routed experts are read from their file by position into the pinned\n"
                 "                         buffers, and not copied through the mapped file, whose missing pages\n"
                 "                         arrive a fault at a time when RAM is tight for the model (default 1;\n"
                 "                         0 = copies through the mapping)\n"
                 "  --read-heat N          1: what a prompt routes to warms the expert cache: the staging buffer\n"
                 "                         holds what this prompt reads most, and after the read the cache takes\n"
                 "                         its busiest experts in (default 1; 0 = reads change nothing)\n"
                 "  --attend-batch N       1: DeepSeek V4's attention takes two tokens a block, their raw windows'\n"
                 "                         union staged once (default 1; 0 = a token a block; 2 = the upstream\n"
                 "                         tensor-core batch kernel: 32 heads a block, no q8 cache, an A/B)\n"
                 "  --group-heads N        the heads an attention block takes: 16 (default) or 8, as the kernel\n"
                 "                         first was\n"
                 "  --q8-dequant N         with --kv q8_0: 1 = the packed dequant of a staged key row, 0 = a\n"
                 "                         value at a time\n"
                 "  --attend-chunks N      1: a batch above 65535 rows is attended in launches of that many\n"
                 "                         (default 1; 0 = one launch, which that many rows fail)\n"
                 "  --idx-mma N            the indexer's scores on the tensor cores where the card has them:\n"
                 "                         2 = everywhere (default), 1 = at the decode windows' shapes only, 0 = the\n"
                 "                         scalar kernel, 3 = the upstream batch kernel (64 heads, A/B)\n"
                 "  --expert-mma N         1: the experts' Q3_K products on this fork's own tensor-core kernel\n"
                 "                         (prefill; the rows to a plain per-32 int8, the codes in f16 mma\n"
                 "                         fragments); 0 = llama.cpp's generic mmq (default 0).  Needs sm_80+\n"
                 "  --ram-experts-mib N    a RAM pool of this many MiB keeping the most used experts outside\n"
                 "                         VRAM whole in the process's own memory: their reads stop touching\n"
                 "                         the page cache, which holds the model's files only while nothing\n"
                 "                         else wants the RAM (default 0 = through the page cache, as before)\n"
                 "  --prefetch-k N         read ahead N of each token's likeliest experts of the next MoE layer,\n"
                 "                         guessed on this layer's input while the card takes the next one's\n"
                 "                         attention; the misses go into --ram-experts-mib's pool.  Decode and\n"
                 "                         verify windows only (16 tokens at most); needs --ram-experts-mib\n"
                 "                         (default 0 = never)\n"
                 "  --resident-topk N      a decode window computes only the N heaviest of each token's routed\n"
                 "                         experts, wherever they live, the top-1 always kept and the kept\n"
                 "                         weights renormalised the model's way; prefill stays exact.  Changes\n"
                 "                         the answers (Maya's Turbo's cap; DSv4 routes 6) (default 0 = all)\n"
                 "  --cpu-tiled N          1: the CPU experts' gate/up through the tiled K-quant kernels\n"                 "                         (default 1; 0 = the per-row vec_dot path)\n"                 "  --cpu-share F          under that, the share of those experts the CPU computes meanwhile, the\n"
                 "                         ones the fewest tokens chose (default: as the times say; 0 = none)\n"
                 "  --prompt-cache N       checkpoints kept of a conversation (default 6; 0 = a prompt is read\n"
                 "                         from its start unless it goes on from the last token).  One goes at the\n"
                 "                         start of every turn the server names (checkpoints= in GEN) and one before\n"
                 "                         the prompt's last token; here a state is a few MB, not the core engine's\n"
                 "  --prompt-cache-every N besides those, a checkpoint every N prompt tokens (default 0 = only at\n"
                 "                         the turns' starts; a prompt without them gets the one at its end)\n"
                 "  --conversation-cache-mib N   RAM for parked conversations, so that several can take turns\n"
                 "                         without being read again (default 0 = off; auto: 40%% of the RAM free\n"
                 "                         once loaded, above the floor below, at most 8192)\n"
                 "  --conversation-cache-slots N        parked conversations at most (default 4)\n"
                 "  --conversation-cache-min-tokens N   a conversation shorter than this is not parked (default 1024)\n"
                 "  --conversation-cache-min-free-mib N park only while this much physical RAM stays free (default\n"
                 "                         2560)\n"
                 "  --batch N              N answers written together, each in a sequence of its own with its own\n"
                 "                         state and attention rows (default 0 = one at a time; at most 8);\n"
                 "                         --slots N is the same\n"
                 "  --check-batch K        with --tokens and --batch K or more: K prompts answered on their own and\n"
                 "                         then together, compared token by token (takes --kv-whole, so the expert\n"
                 "                         cache stays as it is)\n"
                 "  --eos-ids ID,ID,...    tokens that end a reply (default: the GGUF's eos, eot and eom)\n"
                 "  --temperature F --top-k N --top-p F --min-p F --seed N   sampling for --tokens (default greedy)\n"
                 "  --images FILE          with --tokens: the prompt's pictures, as strata-vision writes them\n"
                 "  --image-pad ID         the token whose runs in --tokens are the pictures' places, a token a row\n"
                 "  --dump-layers          print a checksum of every layer's stages to stderr\n"
                 "  --top-probs N          with --tokens: print the N most likely ids of every step to stderr\n"
                 "  --follow ID,ID,...     with --tokens: write these tokens in place of the ones picked, for\n"
                 "                         --top-probs of the same answer under other settings\n"
                 "  --tail-skip N          an expert outside VRAM that every token of a window ranks at place N+1\n"
                 "                         or later among its experts is left out: faster, and the answers move a\n"
                 "                         little (default 0 = none is; setup gives Qwen3.6 6)\n"
                 "  --skip-weight F        in place of --tail-skip: an expert outside VRAM that every token of a\n"
                 "                         window weighs under F of its experts' weight is left out (default 0 = off)\n"
                 "  --control-vector FILE  a llama.cpp control vector GGUF (direction.<layer> F32 tensors) applied\n"
                 "                         after each layer's FFN write (Muse-Glimmer; scale 1)\n"
                 "  --control-vector-scaled FILE:SCALE[,FILE:SCALE...]\n"
                 "                         the same, each file summed at its scale\n"
                 "  --cvec-mode project|add   project: h -= s (h.v) v; add: h += d (default project)\n"
                 "  --cvec-dir per-layer|single:L   directions per layer, or one layer's for every steered layer\n"
                 "  --control-vector-layer-range A B   first and last steered layer, inclusive (default 1..last)\n"
                 "  --lora FILE            a llama.cpp LoRA adapter GGUF (Muse-Glimmer rank-1 F32; attn_output,\n"
                 "                         ffn_down, token_embd; scale 1; do not combine with a model that has the\n"
                 "                         edit already baked in)\n"
                 "  --lora-scaled FILE:SCALE   the same, with the adapter scale multiplied by SCALE\n"
                 "environment: STRATA_POLY_CVEC=0  ignore the control vector flags (an A/B)\n"
                 "environment: STRATA_POLY_LORA=0  ignore the LoRA adapter flags (an A/B)\n"
                 "environment: STRATA_ROUTE_TAIL_SKIP=N  in place of --tail-skip (0 turns it off)\n"
                 "environment: STRATA_FREEZE_EXPERTS=1  hold the split of the routed experts between the card\n"
                 "                         and the CPU still, so the same request gives the same greedy answer\n"
                 "                         bit for bit; with guesses on, add --window 1 for a repeat everywhere\n");
}

}  // namespace

// Windows holds the threads of a process it takes for background work to the efficiency cores (power throttling):
// on a laptop with both kinds an answer after a long prompt came at 39 tokens/s where 58.  serve/winjob.py takes the
// engines the server starts out of it; this does the same for an engine anything else starts.
void no_power_throttling() {
#ifdef _WIN32
    for (const ULONG speed_and_timer : {0x1ul | 0x4ul, 0x1ul}) {   // Windows 10 knows the first bit only
        PROCESS_POWER_THROTTLING_STATE off{PROCESS_POWER_THROTTLING_CURRENT_VERSION, speed_and_timer, 0};
        if (SetProcessInformation(GetCurrentProcess(), ProcessPowerThrottling, &off, sizeof(off))) return;
    }
#endif
}

// Our own debug knobs (the EAGLE-3 port and the poly bring-up) must not reach a production run.
// Unless STRATA_EAGLE_DEBUG=1, they are cleared here before anything reads them, so a leftover in
// the config's env block or in the shell cannot change the engine.  Everything that is a real
// production setting (PIN_EXPERTS, STAGED_TILES, STAGE_SPEC, STREAM_STAGE, ROUTE_TAIL_SKIP,
// FREEZE_EXPERTS, POLY_CARDS, pool tuning) is not on this list and is left alone.
static void scrub_debug_envs() {
    if (std::getenv("STRATA_EAGLE_DEBUG") != nullptr) return;
    static const char* kNames[] = {
        "STRATA_EAGLE_STATS", "STRATA_EAGLE_ROUND_AB", "STRATA_EAGLE_DUMP_TAPS", "STRATA_EAGLE_DUMP_ATT",
        "STRATA_EAGLE_DUMP", "STRATA_EAGLE_CAT", "STRATA_EAGLE_DRAFT_PREV", "STRATA_EAGLE_ONE_DRAFT",
        "STRATA_EAGLE_FORCE_GUESSES", "STRATA_EAGLE_TAPS_ONLY", "STRATA_EAGLE_TOP5",
        "STRATA_EAGLE_TEACH_PERM", "STRATA_EAGLE_TEACH", "STRATA_EAGLE_TAPS", "STRATA_EAGLE_STALE_FC",
        "STRATA_EAGLE_ROUND_REWIND", "STRATA_EAGLE_DUMP_ROUND_N", "STRATA_EAGLE_DUMP_ROUND_I",
        "STRATA_EAGLE_DUMP_ROUND", "STRATA_EAGLE_DUMP_DECODE", "STRATA_EAGLE_DUMP_CTX_LOGITS",
        "STRATA_EAGLE_DUMP_CTX_KV", "STRATA_EAGLE_LM_Q8", "STRATA_EAGLE_ROPE_SCALE",
        "STRATA_EAGLE_ROPE_NEOX", "STRATA_EAGLE_DUMP_WEIGHTS", "STRATA_EAGLE_DUMP_STAGE",
        "STRATA_EAGLE_DUMP_SCORES", "STRATA_EAGLE_DUMP_ROW0", "STRATA_EAGLE_DUMP_ROW",
        "STRATA_EAGLE_DUMP_ATT_POS", "STRATA_EAGLE_CHECK_SCORES", "STRATA_EAGLE_DUMP_R",
        "STRATA_EAGLE_TAP_SHIFT", "STRATA_EAGLE_DUMP_WEIGHTS_POS", "STRATA_EAGLE_DUMP_STAGE_POS",
        "STRATA_EAGLE_DUMP_SCORES_POS",
        "STRATA_POLY_LOOP_WATCH", "STRATA_POLY_STAGE2_DEBUG", "STRATA_POLY_STAGE2_SERIAL",
        "STRATA_POLY_MMQ_DEBUG", "STRATA_POLY_MMQ_TYPES", "STRATA_POLY_ROUTE_DUMP",
        "STRATA_POLY_TOPK_STATS", "STRATA_POLY_POOL_SELFTEST", "STRATA_FATTN", "STRATA_FDEC",
        "STRATA_NO_MMVQ_ROWS2", "STRATA_POLY_SCORE_CONTEXT", "STRATA_POLY_SCORE_MIB",
        "STRATA_VMM_RELEASE_WITH_ADDRESSES", "STRATA_LOGP_DEBUG",
        nullptr};
    int n = 0;
    for (int i = 0; kNames[i] != nullptr; ++i)
        if (std::getenv(kNames[i]) != nullptr) {
            unsetenv(kNames[i]);
            ++n;
        }
    if (n > 0)
        std::fprintf(stderr, "strata: %d debug env var(s) ignored for this run (STRATA_EAGLE_DEBUG=1 keeps them)\n", n);
}

int main(int argc, char** argv) {
    scrub_debug_envs();
    no_power_throttling();
    Options o;
    CacheFlags cache;
    Sampling s;
    bool want_serve = false;
    long long max_new = 32;
    int top_probs = 0, lookup = 3, image_pad = -1, check = 0;
    std::string images;
    std::vector<int32_t> ids, eos, follow;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto val = [&]() -> const char* {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "strata-poly: %s needs a value\n", a.c_str());
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "--model") o.model = val();
        else if (a == "--serve") want_serve = true;
        else if (a == "--max-context") {
            const std::string v = val();
            if (v == "auto") {
                o.ctx_auto = true;
                o.max_context = 0;   // resolved by Engine::plan_context() from the KV geometry and free VRAM
            } else {
                o.max_context = std::atoi(v.c_str());
            }
        }
        else if (a == "--ctx-cap") o.ctx_cap = std::atoi(val());
        else if (a == "--ctx-kv-share") o.ctx_kv_share = (float) std::atof(val());
        else if (a == "--threads") o.threads = std::atoi(val());
        else if (a == "--vram-reserve-mib") o.vram_reserve_mib = std::atoi(val());
        else if (a == "--vram-pool") o.vram_pool = true;
        else if (a == "--expert-profile") o.profile = val();
        else if (a == "--no-gpu-experts") o.gpu_experts = false;
        else if (a == "--any-node") o.stay_near = false;
        else if (a == "--no-graphs") o.graphs = false;
        else if (a == "--kv-whole") o.kv_grow = false;
        else if (a == "--kv") {
            const std::string fmt = val();
            if (fmt == "fp16") o.kv_format = KvFmt::kFp16;
            else if (fmt == "q8_0") o.kv_format = KvFmt::kQ8_0;
            else {
                std::fprintf(stderr, "strata-poly: --kv %s: unknown format (use fp16 or q8_0)\n", fmt.c_str());
                std::exit(2);
            }
        }
        else if (a == "--window") o.window = std::atoi(val());
        else if (a == "--lookup") lookup = std::atoi(val());
        else if (a == "--no-draft") o.draft = false;
        else if (a == "--draft-model") o.draft_model = val();
        else if (a == "--vocab-ext") o.vocab_ext = val();
        else if (a == "--expert-swaps") o.expert_swaps = std::atoi(val());
        else if (a == "--tail-skip") o.tail_skip = std::atoi(val());
        else if (a == "--skip-weight") o.skip_weight = (float) std::atof(val());
        else if (a == "--control-vector") o.cvec_files.push_back({val(), 1.0f});
        else if (a == "--control-vector-scaled") {
            std::stringstream list(val());
            std::string item;
            while (std::getline(list, item, ',')) {
                const size_t colon = item.rfind(':');
                char* end = nullptr;
                const float sc = colon == std::string::npos ? 0.f : std::strtof(item.c_str() + colon + 1, &end);
                if (colon == std::string::npos || colon == 0 || end == item.c_str() + colon + 1 || *end != '\0') {
                    std::fprintf(stderr, "strata-poly: --control-vector-scaled: expected FILE:SCALE, got '%s'\n",
                                 item.c_str());
                    return 2;
                }
                o.cvec_files.push_back({item.substr(0, colon), sc});
            }
        }
        else if (a == "--lora") o.lora_files.push_back({val(), 1.0f});
        else if (a == "--lora-scaled") {
            const std::string item = val();
            const size_t colon = item.rfind(':');
            char* end = nullptr;
            const float sc = colon == std::string::npos ? 0.f : std::strtof(item.c_str() + colon + 1, &end);
            if (colon == std::string::npos || colon == 0 || end == item.c_str() + colon + 1 || *end != '\0') {
                std::fprintf(stderr, "strata-poly: --lora-scaled: expected FILE:SCALE, got '%s'\n", item.c_str());
                return 2;
            }
            o.lora_files.push_back({item.substr(0, colon), sc});
        }
        else if (a == "--control-vector-layer-range") {
            o.cvec_first = std::atoi(val());
            o.cvec_last = std::atoi(val());
        }
        else if (a == "--cvec-mode") {
            const std::string m = val();
            if (m == "project") o.cvec_mode = 0;
            else if (m == "add") o.cvec_mode = 1;
            else {
                std::fprintf(stderr, "strata-poly: --cvec-mode takes project or add, got '%s'\n", m.c_str());
                return 2;
            }
        }
        else if (a == "--cvec-dir") {
            const std::string d = val();
            if (d == "per-layer") o.cvec_single = -1;
            else if (d.rfind("single:", 0) == 0) o.cvec_single = std::atoi(d.c_str() + 7);
            else {
                std::fprintf(stderr, "strata-poly: --cvec-dir takes per-layer or single:L, got '%s'\n", d.c_str());
                return 2;
            }
        }
        else if (a == "--layer-split") o.layer_split = val();
        else if (a == "--batch" || a == "--slots") o.batch = std::atoi(val());
        else if (a == "--check-batch") check = std::atoi(val());
        else if (a == "--draft-vocab") o.draft_vocab = std::atoi(val());
        else if (a == "--prompt-batch") o.prompt_batch = std::atoi(val());
        else if (a == "--stage-mib") o.stage_mib = std::atoi(val());
        else if (a == "--stage-ahead") o.stage_ahead = std::atoi(val());
        else if (a == "--stage-read-mib") o.stage_read_mib = std::atoi(val());
        else if (a == "--stage2-mib") o.stage2_mib = std::atoi(val());
        else if (a == "--read-overlap") o.read_overlap = std::atoi(val());
        else if (a == "--file-reads") o.file_reads = std::atoi(val()) != 0;
        else if (a == "--read-heat") o.read_heat = std::atoi(val());
        else if (a == "--attend-batch") o.attend_batch = std::atoi(val());
        else if (a == "--group-heads") o.group_heads = std::atoi(val());
        else if (a == "--q8-dequant") o.q8_dequant = std::atoi(val());
        else if (a == "--attend-chunks") o.attend_chunks = std::atoi(val());
        else if (a == "--idx-mma") o.idx_mma = std::atoi(val());
        else if (a == "--idx-fused") o.idx_fused = std::atoi(val());
        else if (a == "--expert-mma") o.expert_mma = std::atoi(val());
        else if (a == "--ram-experts-mib") o.ram_experts_mib = std::atoi(val());
        else if (a == "--prefetch-k") o.prefetch_k = std::atoi(val());
        else if (a == "--resident-topk") o.resident_topk = std::atoi(val());
        else if (a == "--cpu-tiled") o.cpu_tiled = std::atoi(val());
        else if (a == "--cpu-share") o.cpu_share = (float) std::atof(val());
        else if (a == "--prompt-cache") cache.o.checkpoints = std::atoi(val());
        else if (a == "--prompt-cache-every") cache.o.every = std::atoll(val());
        else if (a == "--conversation-cache-mib") {
            const std::string v = val();
            cache.park_auto = v == "auto";
            cache.o.park_mib = cache.park_auto ? 0 : std::atoll(v.c_str());
        }
        else if (a == "--conversation-cache-slots") cache.o.park_slots = std::atoi(val());
        else if (a == "--conversation-cache-min-tokens") cache.o.park_min = std::atoll(val());
        else if (a == "--conversation-cache-min-free-mib") cache.min_free_mib = std::atoll(val());
        else if (a == "--dump-layers") o.dump = true;
        else if (a == "--images") images = val();
        else if (a == "--image-pad") image_pad = std::atoi(val());
        else if (a == "--top-probs") top_probs = std::atoi(val());
        else if (a == "--max-new") max_new = std::atoll(val());
        else if (a == "--temperature") s.temperature = std::strtof(val(), nullptr);
        else if (a == "--top-k") s.top_k = std::atoi(val());
        else if (a == "--top-p") s.top_p = std::strtof(val(), nullptr);
        else if (a == "--min-p") s.min_p = std::strtof(val(), nullptr);
        else if (a == "--seed") s.seed = std::strtoull(val(), nullptr, 10);
        else if (a == "--tokens" || a == "--eos-ids" || a == "--follow") {
            if (!parse_ids(val(), a == "--tokens" ? ids : a == "--eos-ids" ? eos : follow)) {
                std::fprintf(stderr, "strata-poly: %s takes token ids separated by commas\n", a.c_str());
                return 2;
            }
        } else {
            if (a != "--help" && a != "-h") std::fprintf(stderr, "strata-poly: unknown option %s\n", a.c_str());
            usage();
            return 2;
        }
    }
    if (o.model.empty() || (!want_serve && ids.empty()) || max_new < 1) {
        usage();
        return 2;
    }
    if (o.batch < 0 || o.batch > 8 || check < 0 || check > o.batch || (check > 0 && (int) ids.size() <= check)) {
        std::fprintf(stderr, "strata-poly: --batch takes 0 to 8, and --check-batch at most --batch prompts, each "
                             "with tokens left of --tokens\n");
        return 2;
    }
    // --cpu-share: -1 auto, 0 none, and a share below 1.  At 1 every expert outside VRAM is the CPU's, the
    // staging has no expert left to copy and a round of it divides by an empty set (--cpu-share 1 took the
    // engine down).
    if (o.cpu_share >= 1.f || o.cpu_share < -1.f) {
        std::fprintf(stderr, "strata-poly: --cpu-share takes -1 (measured), 0 (none) or a share below 1; "
                             "%g is not one of them\n", (double) o.cpu_share);
        return 2;
    }
    // --check-batch: K sequences growing together would take VRAM from the expert cache that the single runs had,
    // and an expert moved to the CPU rounds differently (issue 55).  Their attention rows get VRAM at load instead.
    if (check > 0) o.kv_grow = false;
    // over --tail-skip, as Strata's engine reads it: =0 turns a model's default off
    if (const char* v = std::getenv("STRATA_ROUTE_TAIL_SKIP")) o.tail_skip = std::atoi(v);
    // STRATA_POLY_TAIL_SKIP_ALL=1: the drop by the router's place alone, not only for the experts outside VRAM
    if (const char* v = std::getenv("STRATA_POLY_TAIL_SKIP_ALL")) o.tail_skip_all = std::atoi(v) != 0;
    // STRATA_POLY_VRAM_RESERVE=<MiB>: the reserve over --vram-reserve-mib, for a sweep's own hand on it
    if (const char* v = std::getenv("STRATA_POLY_VRAM_RESERVE")) o.vram_reserve_mib = std::atoi(v);
    const long long most = 1LL << 24;   // MiB: 16 TiB
    if (cache.o.checkpoints < 0 || cache.o.every < 0 || cache.o.park_mib < 0 || cache.o.park_mib > most ||
        cache.o.park_slots < 0 || cache.o.park_slots > 1024 || cache.o.park_min < 0 || cache.min_free_mib < 0 ||
        cache.min_free_mib > most) {
        std::fprintf(stderr, "strata-poly: a cache option is negative or too large\n");
        return 2;
    }

    std::unique_ptr<Engine> loaded;
    try {
        const Clock::time_point t0 = Clock::now();
        loaded = Engine::open(o);
        Engine& engine = *loaded;
        std::fprintf(stderr, "strata-poly: loaded in %.1f s; %d of %d routed experts in VRAM (%.1f GiB), %d CPU threads\n",
                     ms_since(t0) / 1000.0, engine.cached_experts(), engine.total_experts(), engine.cached_gib(),
                     engine.threads());
        // A window of guesses goes through the batched expert path: for n > 1 the rows are grouped by expert,
        // some go to the CPU and the others are staged (issue 55 - the two ways round a sum differently), the
        // halves/whole way is chosen from measured times, and --tail-skip drops by the whole window.  So the
        // round's tokens are the model's own picks along a route it would not take a token at a time: with
        // --lookup 3 the answers differ from --lookup 0, and on a small quant they come out worse.  Said once.
        if (lookup > 0 && !engine.every_expert_cached())
            std::fprintf(stderr, "strata-poly: --lookup %d: a guessed window takes the batched expert path, which "
                                 "rounds differently from a token a step (issue 55), and --tail-skip drops by the "
                                 "window: the answers will differ from --lookup 0 and on a small quant worse.  "
                                 "Guesses pay only where the cache holds every expert\n",
                         lookup);
        if (engine.prompt_skip_rows() > 0)
            std::fprintf(stderr, "strata-poly: prompt skip: rows further than %d from the read's end stop at layer %d\n",
                         engine.prompt_skip_rows(), engine.prompt_skip_layer());
        if (o.skip_weight > 0)
            std::fprintf(stderr, "strata-poly: skip weight %.3f: an expert outside VRAM that every token of a window "
                                 "weighs under %.1f%% of its experts' weight is left out (in place of --tail-skip)\n",
                         o.skip_weight, 100.0 * o.skip_weight);
        else if (o.tail_skip > 0)
            std::fprintf(stderr, "strata-poly: tail skip %d: an expert outside VRAM that every token of a window ranks "
                                 "at place %d or later among its experts is left out; STRATA_ROUTE_TAIL_SKIP=0 turns "
                                 "it off\n",
                         o.tail_skip, o.tail_skip + 1);
        if (o.tail_skip_all && o.tail_skip > 0)
            std::fprintf(stderr, "strata-poly: tail skip %d by rank (STRATA_POLY_TAIL_SKIP_ALL): a place the router "
                                 "put that far down is left out wherever the expert lives, so the same tokens lose "
                                 "the same experts whatever the cache holds\n",
                         o.tail_skip);
        // Pages on another node than the threads are read at about two thirds of the speed.  The file cache puts a
        // page on the node of whatever read it first, so a file read back by something else lands on any.
        const bool far = engine.numa_share() > 0.0 && engine.numa_share() < 0.95;
        if (engine.numa_node() >= 0)
            std::fprintf(stderr, "strata-poly: the CPU threads stay on NUMA node %d, which has %.0f%% of the experts' "
                                 "pages%s\n", engine.numa_node(), 100.0 * engine.numa_share(),
                         far ? "; the rest is read from another node, more slowly" : "");
        else if (far)
            std::fprintf(stderr, "strata-poly: the experts' pages are on several NUMA nodes, %.0f%% on the fullest; "
                                 "the CPU reads the ones far from it more slowly\n", 100.0 * engine.numa_share());
        if (eos.empty())
            for (const char* key : {"tokenizer.ggml.eos_token_id", "tokenizer.ggml.eot_token_id",
                                    "tokenizer.ggml.eom_token_id"}) {
                const int64_t id = engine.meta_u(key, -1);
                if (id >= 0 && std::find(eos.begin(), eos.end(), (int32_t) id) == eos.end()) eos.push_back((int32_t) id);
            }
        // A fixed 8 GiB on a PC whose RAM the model's file already fills pushed that file out of the file cache.
        // Sized as Strata's engine sizes it (#3493); admit() still keeps min_free_mib free at every park.
        if (cache.park_auto && want_serve && cache.o.checkpoints > 0 && cache.o.park_slots > 0) {
            cache.o.park_mib = strata::core::auto_conversation_cache_mib(strata::core::available_host_bytes(),
                                                                        cache.min_free_mib);
            if (cache.o.park_mib > 0)
                std::fprintf(stderr, "strata-poly: conversation cache sized from the free RAM: %lld MiB for up to %d "
                                     "parked conversations (--conversation-cache-mib N sets it, 0 turns it off)\n",
                             (long long) cache.o.park_mib, cache.o.park_slots);
            else
                std::fprintf(stderr, "strata-poly: conversation cache off: not enough free RAM to park conversations "
                                     "(--conversation-cache-mib N asks for one anyway)\n");
        }
        Session ss(engine, eos, cache, lookup);
        int rc = 0;
        if (want_serve) {
            rc = serve(ss);
        } else if ((long long) ids.size() + max_new > engine.max_context()) {
            throw std::runtime_error("the prompt and --max-new together exceed --max-context");
        } else if (check > 0) {
            rc = check_batch(engine, ids, check, max_new);
        } else {
            Pictures pictures;
            if (!images.empty()) {
                if (!engine.sees()) throw std::runtime_error("this model does not read pictures");
                if (image_pad < 0) throw std::runtime_error("--images needs --image-pad");
                const std::string wrong = take_pictures(images, image_pad, engine.n_embd(), ids, pictures);
                if (!wrong.empty()) throw std::runtime_error(wrong);
            }
            if (!follow.empty()) ss.follow = &follow;
            rc = once(ss, ids, pictures, image_pad, max_new, s, top_probs);
        }
        engine.save_profile();
        return rc;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "strata-poly: %s\n", e.what());
        if (want_serve) {
            std::printf("ERR %s\n", e.what());
            std::fflush(stdout);
        }
        return 1;
    }
}
