// src/poly/engine.cpp - see the header.  What every architecture shares: the files, the weights' way to VRAM, the
// routed experts (the cache, the CPU, a prompt batch), the sequence's state, and the calls that feed tokens.
#include "engine.hpp"
#include "stage_copy.hpp"

#include "deepseek4.hpp"
#include "gemma4.hpp"
#include "glm5next.hpp"
#include "lfm2moe.hpp"
#include "museglimmer.hpp"
#include "expert_mma.hpp"
#include "mmq.hpp"
#include "ram_pool.hpp"

// The pool's two paths, each switchable for the bisect of a live misbehaviour: STRATA_POLY_POOL_STAGE=0
// keeps the staging reads off the pool, STRATA_POLY_POOL_SWAP=0 the decode swaps.
static const bool g_pool_stage_ = [] {
    const char* v = std::getenv("STRATA_POLY_POOL_STAGE");
    return !v || std::strcmp(v, "0") != 0;
}();
static const bool g_pool_swap_ = [] {
    const char* v = std::getenv("STRATA_POLY_POOL_SWAP");
    return !v || std::strcmp(v, "0") != 0;
}();
// STRATA_POLY_MMQ_GRAPH=1: record Mmq's few-row window products in the layer graphs too (the stack pool has
// room from a prompt's larger product; without one the capture would allocate and fail).
static const bool g_mmq_graph_ = [] {
    const char* v = std::getenv("STRATA_POLY_MMQ_GRAPH");
    return v && v[0] == '1';
}();
// STRATA_MMVQ_IL=0: keep lin()'s 1-4 column products on the plain native_mmvq kernels.  The interleaved small-batch
// kernels give bitwise the same output (docs/MMVQ_IL_TABLE.md); this only turns them off for an A/B.
static const bool g_mmvq_il_ = [] {
    const char* v = std::getenv("STRATA_MMVQ_IL");
    return v == nullptr || v[0] != '0';
}();
#include "qwen35.hpp"
#include "eagle3.hpp"
#include "dflash2.hpp"
#include "runtime.hpp"
#include "strata/poly/kernels.hpp"
#include <immintrin.h>
#include "strata/kernels/cvec.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/platform/memory.hpp"

#include "ggml.h"

#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <exception>
#include <filesystem>
#include <new>
#include <numeric>
#include <stdexcept>
#include <thread>
#include <unordered_map>

#ifdef __linux__
#include <sched.h>
#include <unistd.h>
#endif

namespace strata::poly {
namespace {

// A launch's tiles are as wide as the most rows one of its matrices has, up to 128, and every matrix in it
// computes whole tiles.  So a prompt batch's cached experts go by how many rows they have (moe_rows()): a launch
// for the experts of up to 32 rows, one for those of up to 128, and one for the experts with more.  Narrower
// widths saved less work than their launches cost.
constexpr int kTile[] = {32, 128};
constexpr int kClasses = (int) (sizeof(kTile) / sizeof(kTile[0])) + 1;
constexpr int kMaxStagedTiles = 8;   // the most size classes STRATA_POLY_STAGED_TILES makes of the staged experts

int tile_class(int rows) {
    int c = 0;
    while (c < kClasses - 1 && rows > kTile[c]) ++c;
    return c;
}

// A container's CPU quota is not in the affinity mask: a 25-CPU pod on a 208-thread host shows 208.
int usable_cpus() {
    long long n = (long long) std::thread::hardware_concurrency();
#ifdef __linux__
    cpu_set_t set;
    if (sched_getaffinity(0, sizeof(set), &set) == 0) n = CPU_COUNT(&set);
    long long quota = -1, period = 0;
    if (FILE* f = std::fopen("/sys/fs/cgroup/cpu.max", "r")) {   // "max 100000" when there is no quota
        if (std::fscanf(f, "%lld %lld", &quota, &period) != 2) quota = -1;
        std::fclose(f);
    } else if (FILE* q = std::fopen("/sys/fs/cgroup/cpu/cpu.cfs_quota_us", "r")) {
        if (std::fscanf(q, "%lld", &quota) != 1) quota = -1;
        std::fclose(q);
        if (FILE* p = std::fopen("/sys/fs/cgroup/cpu/cpu.cfs_period_us", "r")) {
            if (std::fscanf(p, "%lld", &period) != 1) period = 0;
            std::fclose(p);
        }
    }
    if (quota > 0 && period > 0) n = std::min(n, std::max(1LL, quota / period));
#endif
    return (int) std::max(n, 1LL);
}

// On a machine with several NUMA nodes the file cache's pages are on the node whose CPU read them first, and the
// CPU reads the experts at the speed of memory: from the other node that is slower (29.4 against 22.5 ms of CPU
// experts a token on a two-socket Xeon).  `spans` are the experts in the mapped files.  When most of their pages
// are on one node, and the process may use `threads` CPUs of it, this thread is kept on that node's CPUs, and so
// are the threads it starts from then on.  Returns the node, or -1 when nothing was changed.
int stay_near(const std::vector<std::pair<const uint8_t*, size_t>>& spans, const std::vector<std::string>& files,
              int threads, double& share) {
#ifdef __linux__
    if (access("/sys/devices/system/node/node1", F_OK) != 0) return -1;   // one node
    // A page shows in numa_maps once it is mapped: touch a few thousand, spread over the experts.
    size_t total = 0;
    for (const auto& s : spans) total += s.second;
    const size_t step = std::max<size_t>(total / 4096, 4096);
    volatile uint8_t seen = 0;
    for (const auto& s : spans)
        for (size_t at = 0; at < s.second; at += step) seen = (uint8_t) (seen + s.first[at]);

    std::vector<std::string> real;
    for (const std::string& f : files)
        if (char* r = realpath(f.c_str(), nullptr)) {
            real.emplace_back(r);
            std::free(r);
        }
    std::vector<long long> pages;   // per node, of the model's files
    if (FILE* f = std::fopen("/proc/self/numa_maps", "r")) {
        char* line = nullptr;
        size_t cap = 0;
        while (getline(&line, &cap, f) > 0) {
            const char* file = std::strstr(line, " file=");
            if (!file) continue;
            file += 6;
            const size_t len = std::strcspn(file, " \n");
            bool ours = false;
            for (const std::string& r : real) ours = ours || (r.size() == len && r.compare(0, len, file, len) == 0);
            for (const char* p = file + len; ours && (p = std::strstr(p, " N")) != nullptr; ++p) {
                int node = 0;
                long long n = 0;
                if (std::sscanf(p, " N%d=%lld", &node, &n) != 2 || node < 0 || node > 1023) continue;
                if ((size_t) node >= pages.size()) pages.resize((size_t) node + 1, 0);
                pages[(size_t) node] += n;
            }
        }
        std::free(line);
        std::fclose(f);
    }
    long long all = 0;
    for (long long n : pages) all += n;
    if (all == 0) return -1;
    const int best = (int) (std::max_element(pages.begin(), pages.end()) - pages.begin());
    share = (double) pages[(size_t) best] / (double) all;
    if (share < 0.6) return -1;   // split between the nodes: one is as good as another

    cpu_set_t may, node;
    CPU_ZERO(&node);
    const std::string list = "/sys/devices/system/node/node" + std::to_string(best) + "/cpulist";
    if (FILE* f = std::fopen(list.c_str(), "r")) {   // "52-103,156-207"
        int a = 0, b = 0;
        while (std::fscanf(f, "%d", &a) == 1) {
            b = a;
            int c = std::fgetc(f);
            if (c == '-' && std::fscanf(f, "%d", &b) == 1) c = std::fgetc(f);
            for (int i = a; i <= b && i < CPU_SETSIZE; ++i) CPU_SET(i, &node);
            if (c != ',') break;
        }
        std::fclose(f);
    }
    if (sched_getaffinity(0, sizeof(may), &may) != 0) return -1;
    CPU_AND(&node, &node, &may);
    if (CPU_COUNT(&node) < threads || sched_setaffinity(0, sizeof(node), &node) != 0) return -1;
    return best;
#else
    (void) spans, (void) files, (void) threads, (void) share;
    return -1;
#endif
}

// The mapped file's pages come into this process's page table as they are first read, a fault every few pages,
// and an expert read through those faults arrives at half the speed: 21.0 against 11.0 ms a token for GLM 5.3
// Flash's CPU experts on the two-socket Xeon, while every expert a token meets is new to the process.  So one
// thread reads a byte of every page of the experts, once, beside whatever the engine is doing: the 100 GiB of a
// model that the file cache holds take it 4 s.  What the cache does not hold is read from the disk here, not
// while a token waits.
void map_pages(const std::vector<std::pair<const uint8_t*, size_t>>& spans, const std::atomic<bool>& quit) {
    constexpr size_t kPage = 4096, kLook = size_t(1) << 24;   // `quit` is looked at every 16 MiB
    volatile uint8_t seen = 0;
    for (const auto& s : spans) {
        for (size_t at = 0; at < s.second; at += kPage) {
            if (at % kLook == 0 && quit.load(std::memory_order_relaxed)) return;
            seen = (uint8_t) (seen + s.first[at]);
        }
        if (s.second > 0) seen = (uint8_t) (seen + s.first[s.second - 1]);   // its last page, when it starts in one
    }
}

// Lines of "layer expert count".  A missing file is not an error: the first run writes it.
void read_profile(const std::string& path, int n_layer, int n_expert, std::vector<int64_t>& out) {
    FILE* f = std::fopen(path.c_str(), "r");
    if (!f) return;
    out.assign((size_t) n_layer * n_expert, 0);
    int il = 0, e = 0;
    long long n = 0;
    while (std::fscanf(f, "%d %d %lld", &il, &e, &n) == 3)
        if (il >= 0 && il < n_layer && e >= 0 && e < n_expert && n > 0) out[(size_t) il * n_expert + e] = n;
    std::fclose(f);
}

void cu_ck(CUresult r, const char* what) {
    if (r == CUDA_SUCCESS) return;
    const char* s = nullptr;
    cuGetErrorString(r, &s);
    throw std::runtime_error(std::string(what) + ": " + (s ? s : "a CUDA driver error"));
}

size_t up_to(size_t n, size_t grain) { return (n + grain - 1) / grain * grain; }

// The largest of n values, as eight maxima side by side: one best-so-far is a chain every compare waits on, and
// a vocabulary is 150,000 values.
constexpr int kLanes = 8;
float largest(const float* x, int n) {
    float mx[kLanes];
    std::fill(mx, mx + kLanes, -INFINITY);
    int i = 0;
    for (; i + kLanes <= n; i += kLanes)
        for (int j = 0; j < kLanes; ++j) mx[j] = std::max(mx[j], x[i + j]);
    float best = -INFINITY;
    for (int j = 0; j < kLanes; ++j) best = std::max(best, mx[j]);
    for (; i < n; ++i) best = std::max(best, x[i]);
    return best;
}

// The CUDA calls of a card's engine go to its card: a split's engines share the caller's thread (but in read()),
// and the card is the thread's.  Back to the caller's card at the end.  One engine alone changes nothing.
class OnCard {
public:
    OnCard(int device, bool split) : split_(split) {
        if (!split_) return;
        cudaGetDevice(&was_);
        cudaSetDevice(device);   // a failure shows in the calls that follow
    }
    ~OnCard() {
        if (split_) cudaSetDevice(was_);
    }
    OnCard(const OnCard&) = delete;
    OnCard& operator=(const OnCard&) = delete;

private:
    bool split_;
    int was_ = 0;
};

// Work on a thread of its own, whose exception wait() throws.  Going out of scope it waits and drops the exception.
class Behind {
public:
    Behind() = default;
    Behind(const Behind&) = delete;
    Behind& operator=(const Behind&) = delete;
    ~Behind() {
        if (th_.joinable()) th_.join();
    }
    void go(std::function<void()> work) {
        th_ = std::thread([this, work = std::move(work)] {
            try {
                work();
            } catch (...) {
                err_ = std::current_exception();
            }
        });
    }
    void wait() {
        if (th_.joinable()) th_.join();
        if (err_) std::rethrow_exception(std::exchange(err_, nullptr));
    }

private:
    std::thread th_;
    std::exception_ptr err_;
};

// The first layer of each card's share of n_layer layers, for Options::layer_split on `cards` cards; empty: no
// split.  "auto" shares the layers' bytes out by each card's free VRAM, less what every card's engine takes beside
// its layers and, on the last card, the output and the draft block.  Then every card caches about the same share
// of its layers' experts, which is where a byte of VRAM on one is worth as much as on another.
std::vector<int> layer_starts(const std::string& split, const Shards& file, int n_layer, int cards) {
    if (split.empty() || cards < 2) return {};
    std::vector<int> starts{0};
    if (split != "auto") {
        for (size_t at = 0; at < split.size();) {
            const size_t comma = std::min(split.find(',', at), split.size());
            const std::string s = split.substr(at, comma - at);
            char* end = nullptr;
            const long v = std::strtol(s.c_str(), &end, 10);
            // the last card keeps two layers at least: Gemma 4's draft model reads the last two layers' caches
            if (s.empty() || *end || v <= starts.back() || v > n_layer - 2)
                throw std::runtime_error("--layer-split " + split + ": the first layer of each later card, rising, "
                                         "between 1 and " + std::to_string(n_layer - 2) + " (\"auto\" shares them "
                                         "out by each card's free VRAM)");
            starts.push_back((int) v);
            at = comma + 1;
        }
        if ((int) starts.size() > cards)
            throw std::runtime_error("--layer-split " + split + " is for " + std::to_string(starts.size()) +
                                     " cards; this process sees " + std::to_string(cards));
        return starts;
    }
    if (n_layer < 2 * cards) throw std::runtime_error("the model has too few layers to split them on " + std::to_string(cards) + " cards");
    std::vector<double> before((size_t) n_layer + 1, 0.0);   // the bytes of the layers before each one
    double head = 0;
    file.each([&](const TensorInfo& t) {
        int il = -1;
        if (std::sscanf(t.name.c_str(), "blk.%d.", &il) == 1 && il >= 0 && il < n_layer)
            before[(size_t) il + 1] += (double) file.payload(t);
        else if (il >= n_layer || t.name == "output.weight")   // the draft block, the output
            head += (double) file.payload(t);
    });
    if (!file.find("output.weight") && file.find("token_embd.weight"))   // the output is the token table
        head += (double) file.payload(*file.find("token_embd.weight"));
    for (int il = 0; il < n_layer; ++il) before[(size_t) il + 1] += before[(size_t) il];
    constexpr double kBeside = 1.5 * double(1ull << 30);   // scratch, the staging buffer and the reserve, about
    std::vector<double> room((size_t) cards);
    double all_room = 0;
    for (int d = 0; d < cards; ++d) {
        size_t free_b = 0, total_b = 0;
        ck(cudaSetDevice(d), "cudaSetDevice");
        ck(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo");
        room[(size_t) d] = std::max((double) free_b - kBeside - (d == cards - 1 ? head : 0.0), double(1ull << 28));
        all_room += room[(size_t) d];
    }
    double share = 0;
    for (int d = 1; d < cards; ++d) {
        share += room[(size_t) d - 1] / all_room;
        int il = starts.back() + 1;   // card d starts where the layers before it pass the cards before it's share
        while (il < n_layer - 2 * (cards - d) && before[(size_t) il] < share * before[(size_t) n_layer]) ++il;
        starts.push_back(il);
    }
    return starts;
}

// The reserve when none is asked for: a thirty-second of the card, 256 to 768 MiB.  When the machine's RAM is
// tight for the model, a sixteenth, 512 to 1,024: on an 8 GB laptop with 32 GB, Ornith's APEX-I-Quality (23 GB)
// read a 24,000-token prompt at 1,392 and 1,138 tokens/s with 256 MiB kept free and at 1,532 and 1,451 with 512,
// in turns with the build that kept 512 (1,496 and 1,311); the smaller files read as fast either way.  Under
// Windows what the card is short of moves to the system's RAM, which the file then has less of.
int default_reserve_mib(size_t total_b, bool ram_tight) {
    if (ram_tight) return (int) std::clamp<size_t>(total_b >> 24, 512, 1024);
    return (int) std::clamp<size_t>(total_b >> 25, 256, 768);
}

// The RAM the machine has free for the model's file, or 0 when it cannot tell.
size_t ram_available() {
#ifdef _WIN32
    MEMORYSTATUSEX st{};
    st.dwLength = sizeof(st);
    return GlobalMemoryStatusEx(&st) ? (size_t) st.ullAvailPhys : 0;
#else
    size_t kb = 0;
    if (FILE* f = std::fopen("/proc/meminfo", "r")) {
        char line[128];
        while (std::fgets(line, sizeof(line), f))
            if (std::sscanf(line, "MemAvailable: %zu kB", &kb) == 1) break;
        std::fclose(f);
    }
    return kb << 10;
#endif
}

}  // namespace

// One expert on its way into the cache.  The engine's thread asks, the follower copies and sends, and the engine's
// thread gives it the slot once the upload has arrived.
struct Engine::Swap {
    enum { kFree, kAsked, kSent };
    std::atomic<int> at{kFree};
    int il = 0, e = 0;
    uint8_t* slot = nullptr;       // where it goes in VRAM: the slot of the expert it replaces
    uint8_t* pinned = nullptr;
    cudaEvent_t done = nullptr;    // marks its upload
};

Engine::Engine() = default;

int Engine::block_window() const {
    if (!dflash2_) return 4;
    // DFlash-2's block yields up to 15 drafts, but the target's 1-4 column products take the interleaved kernels
    // (native_mmvq_il) and the 5-8 column ones read the same weights again on the plain path: four tokens is the
    // window whose rounds pay.  STRATA_POLY_DFLASH_WINDOW=2..8 overrides it for an A/B.
    static const int want = [] {
        const char* v = std::getenv("STRATA_POLY_DFLASH_WINDOW");
        return v && *v ? std::clamp(std::atoi(v), 2, 8) : 4;
    }();
    return std::min(opt_.window, want);
}

Engine::~Engine() {
    next_.reset();
    if (route_dump_) {
        if (!route_buf_.empty())
            std::fwrite(route_buf_.data(), 2, route_buf_.size(), (std::FILE*) route_dump_);
        std::fclose((std::FILE*) route_dump_);
        route_dump_ = nullptr;
    }
    OnCard here(device_, split_);
    map_quit_.store(true);
    if (mapper_.joinable()) mapper_.join();
    if (follower_.joinable()) {
        {
            std::lock_guard<std::mutex> l(swap_m_);
            swap_quit_ = true;
        }
        swap_cv_.notify_all();
        follower_.join();
    }
    if (pf_thread_.joinable()) {
        {
            std::lock_guard<std::mutex> l(pf_m_);
            pf_quit_ = true;
        }
        pf_cv_.notify_all();
        pf_thread_.join();
    }
    if (spec_thread_.joinable()) {
        {
            std::lock_guard<std::mutex> l(spec_mx_);
            spec_quit_ = true;
        }
        spec_cv_.notify_all();
        spec_thread_.join();
    }
    if (swap_st_) cudaStreamSynchronize(cs(swap_st_));
    if (up_) cudaStreamSynchronize(cs(up_));
    if (rs_) cudaStreamSynchronize(cs(rs_));
    if (st_) cudaStreamSynchronize(cs(st_));
    for (void* p : host_registered_) cudaHostUnregister(p);
    workers_.reset();
    mmq_.reset();
    delete dflash2_;
    dflash2_ = nullptr;
    for (void* p : dev_allocs_) cudaFree(p);
    for (Kv& k : kv_) vmm_free(k);
    for (Seq& q : seqs_)
        for (Kv& k : q.kv) vmm_free(k);
    vmm_free(arena_);
    vmm_free(stage_map_);
    for (unsigned long long h : vpool_) cuMemRelease(h);   // the pool goes back to the card with the engine
    vpool_.clear();
    for (void* p : host_allocs_) cudaFreeHost(p);
    for (void* e : {ev_stage_[0], ev_stage_[1], ev_ahead_, ev_free_, ev_ahead2_, ev_free2_, ev_in_[0], ev_in_[1],
                    ev_out_[0], ev_out_[1], ev_tail_, ev_hr_, ev_bell_})
        if (e) cudaEventDestroy((cudaEvent_t) e);
    for (void* e : ev_row_)
        if (e) cudaEventDestroy((cudaEvent_t) e);
    for (int j = 0; j < n_swap_; ++j)
        if (swap_[(size_t) j].done) cudaEventDestroy(swap_[(size_t) j].done);
    for (void* g : graphs_) cudaGraphExecDestroy((cudaGraphExec_t) g);
    blas_destroy(blas_);
    if (swap_st_) cudaStreamDestroy(cs(swap_st_));
    if (up_) cudaStreamDestroy(cs(up_));
    if (rs_) cudaStreamDestroy(cs(rs_));
    if (st_) cudaStreamDestroy(cs(st_));
}

void* Engine::dmalloc(size_t bytes, const char* what) {
    void* p = nullptr;
    // A capture that allocates dies on the card ("operation not permitted when stream is capturing"), and an
    // engine restarted after that dies the same way on its next request - the head-mix weights were such a case,
    // loaded eagerly now.  Say it in words before the driver's message can be taken for anything else: the
    // buffer belongs before the first decode, not in the middle of a recorded layer.
    if (recording_)
        throw std::runtime_error("strata-poly: " + std::string(what) +
                                 " is allocated while a CUDA graph is being captured: it must be made before the "
                                 "first decode (a captured launch cannot allocate)");
    const cudaError_t e = cudaMalloc(&p, std::max<size_t>(bytes, 256));
    if (e != cudaSuccess) {
        cudaGetLastError();   // as ck() does
        throw std::runtime_error("no VRAM for " + std::string(what) + " (" + std::to_string(bytes >> 20) +
                                 " MiB): " + cudaGetErrorString(e));
    }
    dev_allocs_.push_back(p);
    return p;
}

void* Engine::hmalloc(size_t bytes, const char* what) {
    void* p = nullptr;
    const std::string why = std::string(what) + " (" + std::to_string(bytes) + " bytes)";
    // A container at its memory limit refused pinned memory with "invalid argument" five times in five minutes
    // while a download filled its page cache; a moment later the kernel has reclaimed some.
    cudaError_t e = cudaSuccess;
    for (int tries = 0; tries < 4; ++tries) {
        e = cudaMallocHost(&p, std::max<size_t>(bytes, 256));
        if (e == cudaSuccess) break;
        cudaGetLastError();
        std::fprintf(stderr, "strata-poly: %s: %s, trying again\n", why.c_str(), cudaGetErrorString(e));
        std::this_thread::sleep_for(std::chrono::milliseconds(250));
    }
    ck(e, why.c_str());
    host_allocs_.push_back(p);
    return p;
}

// A write into VRAM and a run of zeros in it, both on st_.
//
// They used to be plain cudaMemcpy()/cudaMemset(), which run on the implicit (legacy) stream.  That stream is
// NOT ordered against this engine's - every one of them is created with cudaStreamNonBlocking - so none of the
// cudaStreamSynchronize(cs(st_)) that guard VRAM waits for those copies.  The load fills the expert cache with
// them, and the first request whose prompt is longer than kKvGrow reaches cover() with rows to map: cover()
// asks shrink_cache() for the VRAM, and shrink_cache() gives pieces back (vmm_unmap, "the card must be done
// with them") while the load's last copies are still writing them.  The card then says
// "rms_norm: an illegal memory access" at the first token of the prompt - for any prompt over kKvGrow tokens, on
// any architecture (LFM2.5 and Qwen3.6 alike), and never for a shorter one, whose cover() has nothing to map
// and so never gives VRAM back.  On st_ the same copies are behind the syncs that were already there.
void Engine::h2d(void* dst, const void* src, size_t bytes) {
    ck(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, cs(st_)), "a copy into VRAM");
}

void Engine::zero_vram(void* dst, size_t bytes) {
    ck(cudaMemsetAsync(dst, 0, bytes, cs(st_)), "zeroing VRAM");
}

// A container whose memory is not much more than the model's files.  The file cache cannot hold them beside
// the engine, so an answer reads experts from the disk: on a pod with 80 GiB and two RTX 3080s, GLM REAP50's
// 79 GB file wrote at 6 tokens/s where 20.  And the pod ended the engine with SIGKILL in half of its long reads,
// within 2% of the limit, with no OOM kill counted by the kernel.  Said once at load; the remedy is RAM.
void Engine::mind_memory() {
#ifdef __linux__
    if (split_ && lo_ > 0) return;   // the first card's engine says it for all of them
    static const char* const files[] = {"/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"};
    unsigned long long limit = 0;
    for (const char* path : files) {
        FILE* f = std::fopen(path, "r");
        if (!f) continue;
        if (std::fscanf(f, "%llu", &limit) != 1) limit = 0;   // "max" when there is none
        std::fclose(f);
        break;
    }
    if (limit == 0 || limit >= (1ULL << 50)) return;   // none, or one beyond any machine's RAM
    const uint64_t file = gg_->bytes() + (dg_ ? dg_->bytes() : 0);
    if (file + (8ULL << 30) <= limit) return;   // the engine and the rest of the container take a few GiB
    std::fprintf(stderr, "strata-poly: the model's files are %.1f GiB and the container has %.1f GiB: the file "
                         "cache cannot hold them beside the engine, so answers will read experts from the disk, "
                         "and the container may end the engine\n",
                 (double) file / (1 << 30), (double) limit / (1 << 30));
#endif
}

void Engine::vmm_reserve(Mapped& m, size_t bytes) {
    CUdeviceptr p = 0;
    m.reserved = up_to(std::max<size_t>(bytes, 1), pool_on_ ? pg_ : grain_);   // a whole number of pool handles
    cu_ck(cuMemAddressReserve(&p, m.reserved, 0, 0, 0), "reserving addresses for VRAM");
    m.base = p;
}

// The pool: `bytes` of VRAM as handles of pg_ bytes, kept until the engine ends.  Creating a handle takes its VRAM
// (measured on Windows HIP: the card's free figure drops at the create, before anything is mapped), so what is
// claimed here is the engine's from now on.  The card may have less: the pool is what it could give.
void Engine::vpool_claim(size_t bytes) {
    CUmemAllocationProp prop = {};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = device_;
    vpool_.reserve(vpool_.size() + bytes / pg_ + 1);
    const size_t before = vpool_.size();
    for (size_t got = 0; got + pg_ <= bytes; got += pg_) {
        CUmemGenericAllocationHandle h = 0;
        if (cuMemCreate(&h, pg_, &prop, 0) != CUDA_SUCCESS) {
            (void) cudaGetLastError();
            break;
        }
        vpool_.push_back(h);
    }
    pool_owned_ += (vpool_.size() - before) * pg_;
}

// The pool is claimed once, in fill_expert_cache(), with what the card had free then.  What the load itself frees
// after that (its staging and uploads) and what the driver hands back sits free for the run otherwise: the loads'
// buffers are gone and nothing else on this card asks for it.  Claimed here, the experts the cache lacks take it
// (mind_card_vram() grows the cache by what the pool holds unmapped).  The reserve stays free, and what the pool
// may not hold (its limit) is left where it is.  STRATA_POLY_POOL_TOPUP=0 turns it off.
void Engine::claim_free_into_pool() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_POLY_POOL_TOPUP");
        return !v || std::atoi(v) != 0;
    }();
    if (!on || !pool_on_ || !pool_claimed_ || pool_limit_ == 0 || pg_ == 0) return;
    if (pool_owned_ + pg_ > pool_limit_) return;
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
        (void) cudaGetLastError();
        return;
    }
    const size_t keep = size_t(std::max(reserve_mib_, 0)) << 20;
    if (free_b <= keep + (16u << 20)) return;
    const size_t want = std::min(free_b - keep, pool_limit_ - pool_owned_);
    const size_t had = vpool_bytes();
    vpool_claim(want);
    if (vpool_bytes() > had)
        std::fprintf(stderr, "strata-poly: the pool took %zu MiB more that the card had free (%zu MiB kept for "
                             "the reserve); the expert cache takes it\n",
                     (vpool_bytes() - had) >> 20, keep >> 20);
}

// The pool sized by what the OS lets this process have, where the OS says (Windows: the video memory budget).  The
// budget is not a constant: it fell from 7,383 to 6,975 MiB on an 8 GB card while this engine claimed 3.6 GiB, and a
// process that is over it has memory moved out to system RAM (150 MiB over: 2.4 GB moved, decode at 6 tokens/s).  So
// handles are created a step at a time and the budget and the usage are read again before each step, until what is
// left under the budget is `margin`: the room for what the engine allocates after the pool (recorded launches, library
// work space) and the desktop's growth.  False when there is no budget to read (elsewhere than Windows): the caller
// sizes the pool from the card's free VRAM.
bool Engine::vpool_claim_to_budget(size_t margin, size_t limit, size_t& claimed) {
    claimed = 0;
    cudaDeviceProp p{};
    uint64_t budget = 0, usage = 0;
    std::string why;
    if (cudaGetDeviceProperties(&p, device_) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    if (!strata::platform::gpu_local_memory_budget(p.luid, budget, usage, why)) return false;
    const size_t step = size_t(256) << 20;
    for (;;) {
        if (!strata::platform::gpu_local_memory_budget(p.luid, budget, usage, why)) break;
        const uint64_t keep = (uint64_t) margin + pg_;
        if (budget <= usage + keep || vpool_bytes() + pg_ > limit) break;   // at the budget, or all the model can use
        const size_t room = std::min<uint64_t>({budget - usage - margin, step, limit - vpool_bytes()});
        const size_t before = vpool_.size();
        vpool_claim(room);
        claimed += (vpool_.size() - before) * pg_;
        if (vpool_.size() - before < room / pg_) break;   // the card had no more
    }
    return true;
}

// What the attention caches take for one step of their growth (cover() maps kKvGrow rows at a time, in handles of the
// pool's size): the room the pool keeps for the next one.
size_t Engine::kv_step_bytes() const {
    size_t b = 0;
    for (const Kv& k : kv_) b += up_to((size_t) ((kKvGrow + k.per - 1) / k.per) * k.bytes, pg_);
    return b;
}

// VRAM for the first `bytes` of m, in pieces of at most `piece` bytes.  Throws std::runtime_error.
void Engine::vmm_map(Mapped& m, size_t bytes, size_t piece, const char* what) {
    // With the pool a piece is one of its handles and comes from it, never from the card; a map it cannot serve
    // throws as a card that has no more VRAM does
    if (pool_on_) piece = pg_;
    bytes = std::min(up_to(bytes, pool_on_ ? pg_ : grain_), m.reserved);
    CUmemAllocationProp prop = {};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = device_;
    CUmemAccessDesc access = {};
    access.location = prop.location;
    access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    piece = std::max(grain_, piece / grain_ * grain_);
    while (m.mapped < bytes) {
        const size_t n = std::min(bytes - m.mapped, piece);
        CUmemGenericAllocationHandle h = 0;
        // A handle of the pool when it has one.  Before fill_expert_cache() claims the pool, or in a model that has no
        // expert cache to claim it, a map with the pool empty still creates its handle, of the pool's size, and the
        // handle joins the pool when it is unmapped; once the pool is claimed an empty one means the card has no more.
        if (pool_on_ && !vpool_.empty()) {
            h = vpool_.back();
            vpool_.pop_back();
        } else if (pool_on_ && pool_claimed_) {
            throw std::runtime_error("no VRAM for " + std::string(what) + " (" + std::to_string(n >> 20) +
                                     " MiB more)");
        } else if (cuMemCreate(&h, n, &prop, 0) != CUDA_SUCCESS) {
            throw std::runtime_error("no VRAM for " + std::string(what) + " (" + std::to_string(n >> 20) +
                                     " MiB more)");
        }
        const CUdeviceptr at = m.base + m.mapped;
        const CUresult mapped = cuMemMap(at, n, 0, h, 0);
        if (mapped != CUDA_SUCCESS) {
            if (pool_on_) vpool_.push_back(h);
            else cuMemRelease(h);
        }
        cu_ck(mapped, "mapping VRAM");
        m.pieces.emplace_back(h, n);
        m.mapped += n;
        const CUresult acc = cuMemSetAccess(at, n, &access, 1);
        if (acc != CUDA_SUCCESS) {   // HIP hands out the physical pages here, not at create: the card may not have
            cuMemUnmap(at, n);       // them even though the addresses do.  Leave m as it was and say no.
            if (pool_on_) vpool_.push_back(h);
            else cuMemRelease(h);
            m.pieces.pop_back();
            m.mapped -= n;
            (void) cudaGetLastError();   // HIP's failed SetAccess leaves a sticky error: do not let it escape with the throw
            throw std::runtime_error("no VRAM for " + std::string(what) + " (" + std::to_string(n >> 20) +
                                     " MiB more)");
        }
        // A handle the pool kept holds what its last map left in it, expert bytes or old rows, where a created one
        // comes zeroed from the system.  Rows nothing has written yet are read by the kernels' tiles (the causal mask
        // does not stop a NaN from them), so a piece is zeroed as it is mapped.  Not the staging buffer: its uploads
        // run on another stream, and everything it holds is written before it is read.
        if (pool_on_ && &m != &stage_map_) zero_vram((void*) at, n);
    }
}

// Gives back the pieces of m that lie past its first `bytes`.  The card must be done with them.
void Engine::vmm_unmap(Mapped& m, size_t bytes) {
    const size_t had = m.mapped;
    while (!m.pieces.empty() && m.mapped - m.pieces.back().second >= bytes) {
        const auto [h, n] = m.pieces.back();
        m.mapped -= n;
        m.pieces.pop_back();
        cu_ck(cuMemUnmap(m.base + m.mapped, n), "unmapping VRAM");
        if (pool_on_) vpool_.push_back(h);   // kept: the next map of any region takes it
        else cu_ck(cuMemRelease(h), "unmapping VRAM");
    }
    if (pool_on_) return;   // nothing went back to the card, so there are no addresses to free for it either
#ifdef STRATA_VMM_RELEASE_WITH_ADDRESSES
    // On ROCm the released pieces stay the process's while their addresses are reserved (an RX 9070 XT: 320 MiB
    // unmapped and released, 32 MiB more free; the addresses freed, all of it).  The kept pieces leave their
    // addresses, which are freed and reserved again where they were, and come back with their bytes.  Once the first
    // has left, the slots, the recorded launches and m point at VRAM that is not there: a step that fails from
    // there on ends the engine (the server starts it again for the next request) rather than reading that VRAM.
    if (m.mapped == had || !m.base) return;
    const auto must = [](CUresult r, const char* what) {
        if (r == CUDA_SUCCESS) return;
        const char* s = nullptr;
        (void) cuGetErrorString(r, &s);
        std::fprintf(stderr, "strata-poly: %s while giving VRAM back: %s; the caches are no longer mapped, so the "
                             "engine stops\n", what, s ? s : "unknown error");
        std::abort();
    };
    for (size_t at = m.mapped, i = m.pieces.size(); i > 0; --i) {
        at -= m.pieces[i - 1].second;
        must(cuMemUnmap(m.base + at, m.pieces[i - 1].second), "unmapping the kept VRAM");
    }
    size_t free_b = 0, total_b = 0;
    (void) cudaMemGetInfo(&free_b, &total_b);
    const CUdeviceptr was = m.base;
    must(cuMemAddressFree(m.base, m.reserved), "freeing the addresses");
    CUdeviceptr p = 0;
    must(cuMemAddressReserve(&p, m.reserved, 0, was, 0), "reserving the addresses again");
    if (p != was) {   // the slots and the recorded launches point into the old addresses
        std::fprintf(stderr, "strata-poly: the VRAM addresses could not be reserved again where they were, so the "
                             "engine stops\n");
        std::abort();
    }
    CUmemAccessDesc access = {};
    access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    access.location.id = device_;
    access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    size_t at = 0;
    for (const auto& [h, n] : m.pieces) {
        must(cuMemMap(m.base + at, n, 0, h, 0), "mapping VRAM again");
        must(cuMemSetAccess(m.base + at, n, &access, 1), "mapping VRAM again");
        at += n;
    }
    // amdgpu counts the VRAM as free 2 to 5 ms later: a reading before that (mind_vram()'s log line, cover()) is
    // short by what was given back.  At most 100 ms, as another program may take VRAM meanwhile.
    const size_t back = (had - m.mapped) / 8 * 7, want = free_b + back;
    for (int i = 0; i < 100 && free_b < want; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
        (void) cudaMemGetInfo(&free_b, &total_b);
    }
#else
    (void) had;
#endif
}

// For the destructor: what is left of m, and its addresses, without throwing.
void Engine::vmm_free(Mapped& m) {
    for (; !m.pieces.empty(); m.pieces.pop_back()) {
        m.mapped -= m.pieces.back().second;
        cuMemUnmap(m.base + m.mapped, m.pieces.back().second);
        cuMemRelease(m.pieces.back().first);
    }
    if (m.base) cuMemAddressFree(m.base, m.reserved);
    m.base = 0;
}

void* Engine::kv_alloc(size_t bytes, int per) {
    if (again_ != SIZE_MAX) return bufs_.at(again_++).p;
    const size_t all = (size_t) ((opt_.max_context + per - 1) / per) * bytes;
    void* p = nullptr;
    if (!vmm_ || !opt_.kv_grow) {
        p = dmalloc(all, "the attention cache");
    } else {
        Kv k;
        k.bytes = bytes;
        k.per = per;
        vmm_reserve(k, all);
        kv_.push_back(std::move(k));
        p = (void*) kv_.back().base;
    }
    bufs_.push_back({p, bytes, per});
    return p;
}

void* Engine::seq_alloc(size_t bytes, const char* what) {
    if (again_ != SIZE_MAX) return bufs_.at(again_++).p;
    void* p = dmalloc(bytes, what);
    bufs_.push_back({p, bytes, 0});
    return p;
}

// The bound sequence's members to its place in seqs_, and the layers' launches recorded with its buffers.
void Engine::park_bound() {
    Seq& q = seqs_[(size_t) bound_];
    q.pos = pos_;
    q.kv_rows = kv_rows_;
    q.kv_reach = kv_reach_;
    q.ahead_pos = ahead_pos_;
    q.ahead_tok = ahead_tok_;
    q.state = state_;
    q.kv = std::exchange(kv_, {});
    q.bufs = std::exchange(bufs_, {});
    q.images = std::exchange(images_, {});
    // every map of recorded launches a layer holds: each bakes the pointers of this sequence's buffers
    const size_t nl = layers_.size();
    q.heads.resize(nl);
    q.shared.resize(nl);
    q.shared_run.resize(nl);
    q.tail.resize(nl);
    q.merged.resize(nl);
    q.card_moe.resize(nl);
    q.rows_heads.resize(nl);
    for (size_t il = 0; il < nl; ++il) {
        Layer& L = layers_[il];
        q.heads[il] = std::exchange(L.heads, {});
        q.shared[il] = std::exchange(L.shared, {});
        q.shared_run[il] = std::exchange(L.shared_run, {});
        q.tail[il] = std::exchange(L.tail, {});
        q.merged[il] = std::exchange(L.merged, {});
        q.card_moe[il] = std::exchange(L.card_moe, {});
        q.rows_heads[il] = std::exchange(L.rows_heads, {});
    }
    q.passes = std::exchange(passes_, {});
    q.tail_launches = std::exchange(tail_, nullptr);
}

// Sequence s's members in place of the ones park_bound() put away, and the architecture's pointers into its
// buffers: alloc_caches() again, handed the buffers it was given for s in the order it asked for them.
void Engine::take_bound(int s) {
    Seq& q = seqs_[(size_t) s];
    pos_ = q.pos;
    kv_rows_ = q.kv_rows;
    kv_reach_ = q.kv_reach;
    ahead_pos_ = q.ahead_pos;
    ahead_tok_ = q.ahead_tok;
    state_ = q.state;
    if (draft_) hn_ = state_ + rec_n_, hn_raw_ = draft_hidden_rows() > 0 ? hn_ + n_embd_ + (size_t) rows_ * n_embd_ : nullptr;
    kv_ = std::exchange(q.kv, {});
    bufs_ = std::exchange(q.bufs, {});
    images_ = std::exchange(q.images, {});
    ++images_set_;
    for (size_t il = 0; il < layers_.size() && il < q.heads.size(); ++il) {
        Layer& L = layers_[il];
        L.heads = std::exchange(q.heads[il], {});
        L.shared = std::exchange(q.shared[il], {});
        L.shared_run = std::exchange(q.shared_run[il], {});
        L.tail = std::exchange(q.tail[il], {});
        L.merged = std::exchange(q.merged[il], {});
        L.card_moe = std::exchange(q.card_moe[il], {});
        L.rows_heads = std::exchange(q.rows_heads[il], {});
    }
    passes_ = std::exchange(q.passes, {});
    tail_ = std::exchange(q.tail_launches, nullptr);
    bound_ = s;
    again_ = 0;
    alloc_caches();
    again_ = SIZE_MAX;
    // A recorded launch bakes the pointers it was handed, and some of them point into this sequence's buffers.
    // Every map travels with its sequence now, but one pointer missed is enough for a replay to reach another
    // conversation's memory - the second window that answered with the first one's text.  So the bound
    // sequence's recordings are dropped and made again: a switch costs a few dozen captures, and no replay can
    // cross to another conversation whatever the maps do.
    forget_graphs();
}

// Every recorded launch, let go: the maps of every sequence emptied and the execs destroyed.  A parked sequence's
// maps hold the same exec handles, so they must go with them (clearing only the bound sequence left dangling
// handles in the others, and cudaGraphLaunch said "invalid argument" on the next switch back).
void Engine::forget_graphs() {
    const bool had = !graphs_.empty() || !passes_.empty() || !tail_;
    if (had) ck(cudaStreamSynchronize(cs(st_)), "the recorded launches");
    for (void* g : graphs_) cudaGraphExecDestroy((cudaGraphExec_t) g);
    graphs_.clear();
    passes_.clear();
    tail_ = nullptr;
    for (Layer& L : layers_) {
        L.heads.clear();
        L.shared.clear();
        L.shared_run.clear();
        L.tail.clear();
        L.merged.clear();
        L.card_moe.clear();
        L.rows_heads.clear();
    }
    for (Seq& q : seqs_) {
        q.heads.clear();
        q.shared.clear();
        q.shared_run.clear();
        q.tail.clear();
        q.merged.clear();
        q.card_moe.clear();
        q.rows_heads.clear();
        q.passes.clear();
        q.tail_launches = nullptr;
    }
    graph_n_ = 0;
    graph_bytes_ = 0;
    graph_bucket_ = -1;
}

void Engine::hold(int s) {
    if (s == bound_) return;
    park_bound();
    take_bound(s);
}

void Engine::bind(int s) {
    if (s < 0 || s >= (int) seqs_.size()) throw std::logic_error("bind: no such sequence");
    if (win_ > 0) throw std::logic_error("bind: a window's tokens are not kept yet");
    hold(s);
    if (next_) next_->bind(s);
}

// The buffers of the two sequences were asked for in the same order with the same sizes.  Of a growing one the rows
// before the position are copied, of another one all of it.
void Engine::copy_seq(int from, int to) {
    if (from < 0 || from >= sequences() || to < 0 || to >= sequences()) throw std::logic_error("copy_seq: no such sequence");
    if (win_ > 0) throw std::logic_error("copy_seq: a window's tokens are not kept yet");
    if (from != to) {
        OnCard here(device_, split_);
        const int home = bound_;
        hold(from);
        const int64_t pos = pos_;
        const std::vector<Buf> src = bufs_;
        const float* state = state_;
        const std::vector<Image> images = images_;
        hold(to);
        if (pos > 0) cover(pos);
        for (size_t i = 0; i < bufs_.size(); ++i) {
            const Buf& b = src[i];
            const size_t bytes = b.per ? (size_t) ((pos + b.per - 1) / b.per) * b.bytes : b.bytes;
            if (bytes) ck(cudaMemcpyAsync(bufs_[i].p, b.p, bytes, cudaMemcpyDeviceToDevice, cs(st_)), "copy_seq");
        }
        ck(cudaMemcpyAsync(state_, state, state_n_ * sizeof(float), cudaMemcpyDeviceToDevice, cs(st_)), "copy_seq");
        if (dflash2_) dflash2_->copy_slot(from, to, st_);
        ck(cudaStreamSynchronize(cs(st_)), "copy_seq");
        pos_ = pos;
        images_ = images;
        ++images_set_;
        ahead_pos_ = -1;
        hold(home);
    }
    if (next_) next_->copy_seq(from, to);
}

// The attention caches' VRAM for the rows below `end`: rows kKvGrow at a time, kKvAhead more for the answer to go
// on.  The expert cache gives it up (shrink_cache()), as if the rows had been there when it was filled: the
// reserve stays for what is recorded later.  A quarter of the reserve stays free whatever else took VRAM since
// (mind_vram()).
void Engine::cover(int64_t end) {
    kv_reach_ = std::max(kv_reach_, end);
    if (kv_.empty() || end <= kv_rows_) return;
    const int64_t rows = kv_rows_for(end);
    const auto size = [rows](const Kv& k) { return (size_t) ((rows + k.per - 1) / k.per) * k.bytes; };
    size_t more = 0, held = arena_.mapped + other_rows();
    for (const Kv& k : kv_) {
        const size_t want = std::min(up_to(size(k), pool_on_ ? pg_ : grain_), k.reserved);
        if (want > k.mapped) more += want - k.mapped;   // trim_card_kv() leaves a piece it cuts through
        held += k.mapped;
    }
    if (exp_ && pool_on_) {
        // What the rows need beyond what the pool holds comes out of the expert cache, which gives its pieces to the
        // pool (shrink_cache()); nothing is asked of the card.  With the cache gone and the pool still short, the
        // maps below throw: the context does not fit the VRAM this engine has.
        if (more > vpool_bytes()) {
            if (freeze_experts_ && more > vpool_bytes())
                std::fprintf(stderr, "strata-poly: the attention cache needs %zu MiB more than the pool keeps for "
                                     "it, and STRATA_FREEZE_EXPERTS leaves the expert cache frozen (shrink_cache() "
                                     "is a no-op): the rows cannot be mapped.  Take the freeze out of the "
                                     "environment, or leave the rows their room at load (they get it now under a "
                                     "freeze)\n",
                             (more - vpool_bytes()) >> 20);
            shrink_cache(more - vpool_bytes());
        }
    } else if (exp_) {
        size_t free_b = 0, total_b = 0;
        ck(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo");
        const size_t quarter = (size_t(std::max(reserve_mib_, 0)) << 20) / 4;
        size_t cut = held + more > budget_ ? held + more - budget_ : 0;
        if (free_b < more + quarter) cut = std::max(cut, more + quarter - free_b);
        if (cut) shrink_cache(cut);
    }
    // in pieces of kKvGrow rows, so that trim_card_kv() can give back what a long read mapped in one go
    for (Kv& k : kv_)
        vmm_map(k, size(k), (size_t) ((kKvGrow + k.per - 1) / k.per) * k.bytes, "the attention cache");
    kv_rows_ = rows;
}

int64_t Engine::kv_rows_for(int64_t end) const {
    return std::min<int64_t>(opt_.max_context, (end + kKvAhead + kKvGrow - 1) / kKvGrow * kKvGrow);
}

size_t Engine::trim_kv(int64_t end) {
    size_t freed = 0;
    for (Engine* e = this; e; e = e->next_.get()) freed += e->trim_card_kv(end);
    return freed;
}

// A card that holds every expert keeps the whole context's rows (load()): nothing would take what they give back.
size_t Engine::trim_card_kv(int64_t end) {
    const int64_t before = kv_reach_;
    kv_reach_ = end;
    if (kv_.empty() || !exp_ || all_cached()) return 0;
    const int64_t rows = kv_rows_for(std::max(end, before));
    if (rows >= kv_rows_) return 0;
    OnCard here(device_, split_);
    ck(cudaDeviceSynchronize(), "the attention cache");
    size_t freed = 0;
    for (Kv& k : kv_) {
        const size_t had = k.mapped;
        vmm_unmap(k, (size_t) ((rows + k.per - 1) / k.per) * k.bytes);
        freed += had - k.mapped;
    }
    kv_rows_ = rows;
    return freed;
}

// Every expert on its way into the cache arrives and takes its slot.
void Engine::settle_swaps() {
    if (n_swap_ == 0) return;
    const auto failed = [&] {
        std::lock_guard<std::mutex> l(swap_m_);
        return !swap_error_.empty();
    };
    for (int j = 0; j < n_swap_; ++j)
        while (swap_[(size_t) j].at.load() == Swap::kAsked && !failed()) std::this_thread::yield();
    if (failed()) throw std::runtime_error("expert upload: " + swap_error_);
    // STRATA_POLY_SWAP_SYNC=0: no full swap-stream sync at the token's start.  follow() below still takes every
    // upload that has landed (per-swap cudaEventQuery) and a slot stays reserved from trade_experts() until its
    // event is seen, so nothing can be handed on early - the only difference is that an upload which landed
    // mid-token becomes visible one token later instead of stalling the host here.
    static const bool swap_sync = [] {
        const char* v = std::getenv("STRATA_POLY_SWAP_SYNC");
        return !v || *v != '0';
    }();
    if (swap_sync) ck(cudaStreamSynchronize(cs(swap_st_)), "expert upload");
    follow(0);
}

// The expert cache gives up `bytes` or a little more from its end, and loads nothing again: the experts whose
// slots lie there and that were used more than cached ones before the cut take those ones' slots, as follow()
// ranks them, and the others leave the cache.
void Engine::shrink_cache(size_t bytes) {
    // STRATA_FREEZE_EXPERTS: a frozen answer reads a cache that never changes.  shrink_cache() would move
    // experts between slots mid-answer (cover() calls it when the attention caches grow, and mind_vram() when
    // another program takes VRAM), which is exactly the change the freeze is there to keep out.  A frozen
    // answer's cache is the one its first token saw; the request after it may size it again.
    if (freeze_experts_ || read_fill_hold_) return;
    size_t cut = arena_.mapped;
    for (size_t i = arena_.pieces.size(); i > 0 && arena_.mapped - cut < bytes; --i) cut -= arena_.pieces[i - 1].second;
    settle_swaps();
    ck(cudaStreamSynchronize(cs(st_)), "the expert cache");
    const size_t ne = (size_t) n_expert_, end = cut > kTail ? cut - kTail : 0;   // kTail stays past the last slot
    struct Held {
        float recent;
        int64_t prior;
        int il, e;
    };
    const auto held = [&](int il, int e) {
        const size_t i = (size_t) il * ne + (size_t) e;
        return Held{recent_.empty() ? 0.f : recent_[i], (prior_.empty() ? 0 : prior_[i]) + use_[i], il, e};
    };
    const auto more = [](const Held& a, const Held& b) {
        return a.recent != b.recent ? a.recent > b.recent : a.prior > b.prior;
    };
    std::vector<Held> past;
    std::vector<std::vector<Held>> low((size_t) n_trade_);   // the cached ones before the cut, by slot size
    for (int il = 0; il < (int) layers_.size(); ++il) {
        const Layer& L = layers_[(size_t) il];
        if (L.trade < 0) continue;
        for (int e = 0; e < n_expert_; ++e) {
            const uint8_t* s = L.slot[(size_t) e];
            if (!s) continue;
            if ((size_t) (s - exp_) + L.slot_bytes > end) past.push_back(held(il, e));
            else low[(size_t) L.trade].push_back(held(il, e));
        }
    }
    std::sort(past.begin(), past.end(), more);
    for (std::vector<Held>& l : low) std::sort(l.begin(), l.end(), [&](const Held& a, const Held& b) { return more(b, a); });
    std::vector<size_t> next((size_t) n_trade_, 0);
    for (const Held& x : past) {
        const Layer& L = layers_[(size_t) x.il];
        uint8_t*& from = layers_[(size_t) x.il].slot[(size_t) x.e];
        const std::vector<Held>& l = low[(size_t) L.trade];
        size_t& k = next[(size_t) L.trade];
        if (k < l.size() && more(x, l[k])) {
            uint8_t*& to = layers_[(size_t) l[k].il].slot[(size_t) l[k].e];
            ck(cudaMemcpyAsync(to, from, L.slot_bytes, cudaMemcpyDeviceToDevice, cs(st_)), "the expert cache");
            from = to;
            to = nullptr;
            ++k;
        } else {
            from = nullptr;
        }
        --cached_;
    }
    ck(cudaStreamSynchronize(cs(st_)), "the expert cache");
    vmm_unmap(arena_, cut);
    if (cut > kTail) zero_vram(exp_ + end, kTail);
    exp_at_ = std::min(exp_at_, end);
    staged_il_ = -1;
}

float* Engine::fbuf(size_t n) {
    float* p = scratch_ ? scratch_ + scratch_at_ : nullptr;
    scratch_at_ += (n + 63) & ~size_t(63);
    return p;
}

int64_t Engine::meta_u(const char* key, int64_t fallback) const {
    const MetaValue* v = gg_ ? gg_->get(key) : nullptr;
    return v && v->is_num() ? (int64_t) v->u : fallback;
}

// A layer's tensor, under any of its names.  The draft block's are in the file it comes from.
const TensorInfo* Engine::tensor(int il, const char* name) const {
    const Shards& g = block_ && il >= n_layer_ ? *block_ : *gg_;
    if (const TensorInfo* t = g.find(blk(il, name))) return t;
    if (const Names* n = tensor_alias(name))
        for (const char* other : n->other)
            if (const TensorInfo* t = other ? g.find(blk(il, other)) : nullptr) return t;
    return nullptr;
}

// A value of the metadata of the model that `g` is a file of, under any of the names converters give it.
const MetaValue* Engine::meta_in(const Shards& g, const char* key) const {
    const MetaValue* arch = g.get("general.architecture");
    if (!arch) return nullptr;
    const std::string pre = arch->s + ".";
    if (const MetaValue* v = g.get(pre + key)) return v;
    if (const Names* n = meta_alias(key))
        for (const char* other : n->other)
            if (const MetaValue* v = other ? g.get(pre + other) : nullptr) return v;
    return nullptr;
}

int Engine::shape_i(const char* key) const {
    const MetaValue* v = meta_in(*gg_, key);
    if (!v) throw std::runtime_error("the GGUF has no " + gg_->get("general.architecture")->s + "." + key);
    return (int) v->u;
}

float Engine::shape_f(const char* key) const {
    const MetaValue* v = meta_in(*gg_, key);
    if (!v) throw std::runtime_error("the GGUF has no " + gg_->get("general.architecture")->s + "." + key);
    return (float) v->f;
}

// What every architecture's file says of the model: its layers, its width, its vocabulary and its experts.
//
// The block that guesses a second token after the model's own is one more block after the model's.  It is the
// model's and not a file's: a file that leaves it out can take it from another file of the model (draft_model).
// One converter gives the block a token table or an output matrix of its own, which this engine does not run.
void Engine::load_shape() {
    const MetaValue* nextn = meta_in(*gg_, "nextn_predict_layers");
    n_layer_ = shape_i("block_count") - (nextn ? (int) nextn->u : 0);
    if (opt_.draft && opt_.window != 1) {
        const std::string probe = blk(n_layer_, "nextn.eh_proj.weight");
        // the EAGLE-3 head: its own architecture (eagle3 in the draft file), no nextn block - the
        // drafter is the Engine's Eagle3 class, and the nextn probe does not apply to it
        const MetaValue* darch = dg_ ? dg_->get("general.architecture") : nullptr;
        const bool draft_eagle3 = darch && darch->type == MetaType::STRING && darch->s == "eagle3";
        const bool draft_dflash2 = darch && darch->type == MetaType::STRING && darch->s == "dflash";
        if (nextn && nextn->u == 1 && gg_->find(probe)) block_ = gg_.get();
        else if (dg_ && dg_->find(probe)) block_ = dg_.get();
        else if (dg_ && draft_eagle3) block_ = nullptr;   // the Eagle3 drafter, no nextn block
        else if (dg_ && draft_dflash2) { block_ = nullptr; draft_is_dflash2_ = true; }
        else if (dg_)
            throw std::runtime_error(opt_.draft_model + " has no block that guesses ahead for this model: no tensor " +
                                     probe);
    }
    draft_ = block_ && !tensor(n_layer_, "nextn.embed_tokens.weight") &&
             !tensor(n_layer_, "nextn.shared_head_head.weight");
    if (!draft_) block_ = nullptr;
    std::fprintf(stderr, "strata-poly: the draft block %s\n",
                 draft_ ? "runs: the decode guesses in windows" : "does not run: the decode goes a token a step");
    block_layer_ = draft_;
    n_embd_ = shape_i("embedding_length");
    // a file without the key has as many tokens as its token table
    const MetaValue* vocab = meta_in(*gg_, "vocab_size");
    const TensorInfo* te = gg_->find("token_embd.weight");
    n_vocab_ = vocab ? (int) vocab->u : te && te->shape.size() == 2 ? (int) te->shape[1] : 0;
    rms_eps_ = shape_f("attention.layer_norm_rms_epsilon");
    // A dense model (muse-glimmer) has no routed experts: its file carries none of the expert keys, and the
    // counts stay zero.  A MoE architecture still needs them, and its load_moe() / geometry says so.
    const MetaValue* experts = meta_in(*gg_, "expert_count");
    n_expert_ = experts ? (int) experts->u : 0;
    n_used_ = experts ? shape_i("expert_used_count") : 0;
    n_ff_exp_ = experts ? shape_i("expert_feed_forward_length") : 0;
    const MetaValue* shexp = meta_in(*gg_, "expert_shared_feed_forward_length");
    n_ff_shexp_ = shexp ? (int) shexp->u : n_ff_exp_;

    auto need = [](bool ok, const char* what) {
        if (!ok) throw std::runtime_error(std::string("unsupported model: ") + what);
    };
    need(n_layer_ > 0 && n_embd_ > 0 && n_embd_ % 32 == 0 && n_vocab_ > 0, "bad block_count or embedding_length");
    if (experts) need(n_used_ >= 1 && n_used_ <= kMaxUsed && n_used_ <= n_expert_, "bad expert_used_count");

    // --vocab-ext=<gguf>: the extended tokenizer's new tokens live in a sidecar - extra rows of
    // token_embd and output in the same types as the main file's tables.  n_vocab_ grows by the
    // sidecar's rows here (every buffer sized after this sees the full vocabulary), the token
    // table reads the main mmap below main_vocab_ and the sidecar beyond it, and the output
    // matrix is uploaded as main + ext in one piece.
    if (!opt_.vocab_ext.empty()) {
        vx_ = std::make_unique<Shards>(opt_.vocab_ext);
        const TensorInfo* et = vx_->find("token_embd_ext.weight");
        const TensorInfo* eo = vx_->find("output_ext.weight");
        need(et && et->shape.size() == 2 && (int64_t) et->shape[0] == n_embd_,
             "the sidecar has no token_embd_ext.weight of [embedding_length, rows]");
        need(eo && eo->shape.size() == 2 && (int64_t) eo->shape[0] == n_embd_,
             "the sidecar has no output_ext.weight of [embedding_length, rows]");
        need((int64_t) et->shape[1] == (int64_t) eo->shape[1] && (int64_t) et->shape[1] > 0,
             "the sidecar's tables disagree in length");
        main_vocab_ = n_vocab_;
        vx_n_ = (int) et->shape[1];
        n_vocab_ += vx_n_;
        std::fprintf(stderr, "strata-poly: vocab-ext: %d rows over the main %d (vocab %d), sidecar %s\n",
                     vx_n_, main_vocab_, n_vocab_, opt_.vocab_ext.c_str());
    }

    // a block from another file must be this model's: a pruned model's has fewer experts to choose among
    if (block_ && block_ != gg_.get()) {
        const TensorInfo* gate = tensor(n_layer_, "ffn_gate_inp.weight");
        if (!gate || gate->shape.size() != 2 || (int64_t) gate->shape[0] != n_embd_ ||
            (int64_t) gate->shape[1] != n_expert_)
            throw std::runtime_error(opt_.draft_model + " is not a file of this model: its block's router is " +
                                     (gate ? shape_of(*gate) : std::string("missing")) + ", the model's layers have [" +
                                     std::to_string(n_embd_) + ", " + std::to_string(n_expert_) + "]");
    }
}

// A MoE layer: its router and shared expert to VRAM, and its routed experts' places in the file, where they
// stay; fill_expert_cache() copies the ones VRAM has room for.  A file may keep an expert's gate and up in one
// tensor, the gate's rows first.
void Engine::load_moe(int il, bool shared) {
    Layer& L = layers_[(size_t) il];
    auto mat = [&](const char* n, int64_t a, int64_t b) { return upload(tensor(il, n), blk(il, n), a, b, kAnyMat); };
    L.moe = true;
    L.gate_inp = mat("ffn_gate_inp.weight", n_embd_, n_expert_);
    if (shared) {
        L.sh_gate = mat("ffn_gate_shexp.weight", n_embd_, n_ff_shexp_);
        L.sh_up = mat("ffn_up_shexp.weight", n_embd_, n_ff_shexp_);
        L.sh_down = mat("ffn_down_shexp.weight", n_ff_shexp_, n_embd_);
    }

    auto exps = [&](const char* n, int64_t n_in, int64_t rows) -> const TensorInfo& {
        const TensorInfo* t = tensor(il, n);
        if (!t) throw std::runtime_error("the GGUF has no tensor " + blk(il, n));
        if (t->shape.size() != 3 || (int64_t) t->shape[0] != n_in || (int64_t) t->shape[1] != rows ||
            (int64_t) t->shape[2] != n_expert_)
            throw std::runtime_error(t->name + " is " + shape_of(*t) + ", expected [" + std::to_string(n_in) + ", " +
                                     std::to_string(rows) + ", " + std::to_string(n_expert_) + "]");
        return *t;
    };
    const TensorInfo& td = exps("ffn_down_exps.weight", n_ff_exp_, n_embd_);
    L.d_type = td.type;
    L.d_bytes = home(td).payload(td) / (size_t) n_expert_;
    L.exp_down = home(td).data(td);
    {
        const GgufFile& df = home(td).file_of(td);
        L.d_file = &df;
        L.d_at = df.tensor_at(td);
    }
    if (L.d_type == GGML_TYPE_MXFP4) mxfp4_to_q5_0(il);
    if (tensor(il, "ffn_gate_up_exps.weight")) {
        const TensorInfo& gu = exps("ffn_gate_up_exps.weight", n_embd_, 2 * n_ff_exp_);
        L.gu_type = gu.type;
        L.gu_stride = home(gu).payload(gu) / (size_t) n_expert_;
        L.gu_bytes = L.gu_stride / 2;
        L.exp_gate = home(gu).data(gu);
        L.exp_up = L.exp_gate + L.gu_bytes;
        const GgufFile& gf = home(gu).file_of(gu);
        L.gu_file = L.up_file = &gf;
        L.gu_at = gf.tensor_at(gu);
        L.up_at = L.gu_at + L.gu_bytes;
    } else {
        const TensorInfo& tg = exps("ffn_gate_exps.weight", n_embd_, n_ff_exp_);
        const TensorInfo& tu = exps("ffn_up_exps.weight", n_embd_, n_ff_exp_);
        if (tg.type != tu.type)
            throw std::runtime_error(tg.name + " and " + tu.name +
                                     " have different types, which this engine does not run");
        L.gu_type = tg.type;
        L.gu_stride = L.gu_bytes = home(tg).payload(tg) / (size_t) n_expert_;
        home(tu).payload(tu);
        L.exp_gate = home(tg).data(tg);
        L.exp_up = home(tu).data(tu);
        const GgufFile& gf = home(tg).file_of(tg), &uf = home(tu).file_of(tu);
        L.gu_file = &gf;
        L.up_file = &uf;
        L.gu_at = gf.tensor_at(tg);
        L.up_at = uf.tensor_at(tu);
    }
    std::string err;
    if (!cpu_expert_types_ok((int) L.gu_type, (int) L.d_type, n_embd_, n_ff_exp_, err))
        throw std::runtime_error(blk(il, "ffn_*_exps.weight: ") + err);
    L.slot.assign((size_t) n_expert_, nullptr);
    ++n_moe_;
}

constexpr size_t kMxfp4Block = 17, kQ5_0Block = 22;   // the bytes of a block of 32 values: block_mxfp4, block_q5_0

// No kernel here multiplies MXFP4 on the card, by matvec or MMQ, so a layer whose down experts are MXFP4 ran them on
// the CPU, a prompt batch's too: DeepSeek V4 Flash UD-IQ2_XXS has two such layers, and they took 10.7 s of a
// 10,398-token read whose other 41 layers' experts took 4.9.  An MXFP4 value is 0, 1, 2, 3, 4, 6, 8 or 12, with a
// sign, times the block's power of two halved, which Q5_0 holds exactly while that power fits a half.  So the experts
// are converted once, into RAM of the engine's own, 22 bytes a block of 32 instead of 17.  On the CPU both types meet
// the activations as Q8_0, and the dot products differ only in the order of their sums.  A layer with a power out of
// range stays MXFP4.  The loader goes through the layers twice; a layer is converted, or left, once.
void Engine::mxfp4_to_q5_0(int il) {
    Layer& L = layers_[(size_t) il];
    const size_t blocks = L.d_bytes * (size_t) n_expert_ / kMxfp4Block;
    auto it = converted_.find(il);
    if (it == converted_.end()) it = converted_.emplace(il, q5_0_copy(il, L.exp_down, blocks)).first;
    if (!it->second) return;
    L.exp_down = it->second.get();
    L.d_type = GGML_TYPE_Q5_0;
    L.d_bytes = blocks / (size_t) n_expert_ * kQ5_0Block;
}

// Layer il's `blocks` MXFP4 blocks at `src` as Q5_0, or null when they stay MXFP4.
std::unique_ptr<uint8_t[]> Engine::q5_0_copy(int il, const uint8_t* src, size_t blocks) {
    std::unique_ptr<uint8_t[]> out;
    try {
        out.reset(new uint8_t[blocks * kQ5_0Block]);
    } catch (const std::bad_alloc&) {
        return nullptr;
    }
    std::atomic<bool> bad{false};
    auto convert = [&](size_t lo, size_t hi) {
        for (size_t b = lo; b < hi && !bad.load(std::memory_order_relaxed); ++b)
            if (!mxfp4_block_to_q5_0(src + b * kMxfp4Block, out.get() + b * kQ5_0Block)) bad.store(true);
    };
    const size_t n = (size_t) std::clamp(usable_cpus(), 1, 32), step = (blocks + n - 1) / n;
    std::vector<std::thread> th;
    for (size_t i = 1; i < n; ++i) th.emplace_back(convert, std::min(blocks, i * step), std::min(blocks, (i + 1) * step));
    convert(0, std::min(blocks, step));
    for (std::thread& t : th) t.join();
    if (bad) return nullptr;
    std::fprintf(stderr, "strata-poly: layer %d's down experts converted from MXFP4 to Q5_0, %.2f GiB of RAM\n", il,
                 (double) (blocks * kQ5_0Block) / (1 << 30));
    return out;
}

// The engine for a model file: its general.architecture says which.
std::unique_ptr<Engine> Engine::open(const Options& o) {
    const Shards file(o.model);
    const MetaValue* arch = file.get("general.architecture");
    const std::string name = arch ? arch->s : std::string();
    if (o.kv_format == KvFmt::kQ8_0 && name != "qwen35moe" && name != "deepseek4" && name != "muse-glimmer" &&
        name != "muse_glimmer" && name != "gemma4")
        throw std::runtime_error("--kv q8_0 is only supported for qwen35moe, deepseek4, muse-glimmer and gemma4 "
                                 "models in v1; this is a '" + name + "' model");
    const auto make = [&]() -> std::unique_ptr<Engine> {
        if (name == "glm5-next" || name == "glm5next") return std::make_unique<Glm5Next>();   // Unsloth: no hyphen
        if (name == "qwen35moe") return std::make_unique<Qwen35>();
        if (name == "gemma4") return std::make_unique<Gemma4>();
        if (name == "deepseek4") return std::make_unique<DeepSeek4>();
        if (name == "lfm2moe") return std::make_unique<Lfm2Moe>();
        if (name == "muse-glimmer" || name == "muse_glimmer") return std::make_unique<MuseGlimmer>();
        throw std::runtime_error(o.model + " is a '" + name + "' model, which this engine does not run");
    };
    int cards = 1, devices = 1;
    if (!o.layer_split.empty()) ck(cudaGetDeviceCount(&devices), "cudaGetDeviceCount");
    cards = devices;
    // STRATA_POLY_CARDS=N: a split's N parts on the devices there are, in turn, so that a split is tried on one card
    if (const char* v = std::getenv("STRATA_POLY_CARDS"); v && !o.layer_split.empty()) cards = std::max(1, std::atoi(v));
    std::vector<int> starts;
    if (cards > 1) {
        const MetaValue* blocks = file.get(name + ".block_count");
        const MetaValue* nextn = file.get(name + ".nextn_predict_layers");
        if (!blocks) throw std::runtime_error("the GGUF has no " + name + ".block_count");
        int was = 0;
        ck(cudaGetDevice(&was), "cudaGetDevice");
        starts = layer_starts(o.layer_split, file, (int) blocks->u - (nextn ? (int) nextn->u : 0), cards);
        ck(cudaSetDevice(was), "cudaSetDevice");
    }
    if (starts.empty()) {
        std::unique_ptr<Engine> engine = make();
        engine->load(o);
        return engine;
    }

    // a card after another, each with the next run of layers; the last one has the output and the draft block
    std::unique_ptr<Engine> first;
    Engine* prev = nullptr;
    for (size_t k = 0; k < starts.size(); ++k) {
        std::unique_ptr<Engine> e = make();
        const bool last = k + 1 == starts.size();
        Options so = o;
        if (!last) {
            so.draft = false;
            so.draft_model.clear();
        }
        if (first) {
            so.window = first->opt_.window;   // every card's windows are the first one's
            e->workers_ = first->workers_;
        }
        e->lo_ = starts[k];
        e->end_ = last ? -1 : starts[k + 1];
        e->split_ = true;
        ck(cudaSetDevice((int) k % devices), "cudaSetDevice");
        try {
            e->load(so);
        } catch (const std::runtime_error& err) {
            throw std::runtime_error("card " + std::to_string(k) + ": " + err.what());
        }
        Engine* at = e.get();
        if (prev) prev->next_ = std::move(e);
        else first = std::move(e);
        prev = at;
    }
    ck(cudaSetDevice(0), "cudaSetDevice");
    int k = 0;
    for (const Engine* e = first.get(); e; e = e->next_.get(), ++k)
        std::fprintf(stderr, "strata-poly: layers %d to %d on card %d: %d of %d routed experts in VRAM (%.1f GiB)\n",
                     e->lo_, e->hi_ - 1, k, e->cached_, e->n_moe_ * e->n_expert_, double(e->exp_at_) / double(1ull << 30));
    return first;
}

// The file a tensor is in.
const Shards& Engine::home(const TensorInfo& t) const {
    return block_ && gg_->find(t.name) != &t ? *block_ : *gg_;
}

// A tensor to VRAM.  It goes as the file has it when the kernels compute with that type.  Otherwise it is
// converted on the way: to F32 where a kernel reads floats, to BF16 for a matrix.  `fix` is applied to every
// value, which also takes the float path.  While dense_ is null the call only adds up the arena (load() runs the
// model's tensors through twice).
Dev Engine::upload(const TensorInfo* t, const std::string& name, int64_t n_in, int64_t n_out, Want want,
                   float (*fix)(float)) {
    if (!t) throw std::runtime_error("the GGUF has no tensor " + name);
    const uint64_t rest = t->elements() / std::max<uint64_t>(t->shape[0], 1);
    if ((int64_t) t->shape[0] != n_in || (int64_t) rest != n_out)
        throw std::runtime_error(t->name + " is " + shape_of(*t) + ", expected [" + std::to_string(n_in) + ", " +
                                 std::to_string(n_out) + "]");
    const size_t bytes = home(*t).payload(*t), count = (size_t) t->elements();
    if (want == kGuessMat && !fix && n_in % ggml_blck_size(GGML_TYPE_Q4_0) == 0 &&
        ggml_get_type_traits((ggml_type) t->type)->to_float) {
        const size_t row = ggml_row_size(GGML_TYPE_Q4_0, n_in), out = row * (size_t) n_out;
        const Dev d{dense_ ? dense_ + dense_at_ : nullptr, (uint32_t) GGML_TYPE_Q4_0, (int) n_in, (int) n_out};
        dense_at_ += pad(out) + kTail;
        if (!dense_) return d;
        if (dense_at_ > dense_bytes_) throw std::logic_error("the dense arena is too small for " + t->name);
        // a few thousand rows at a time, to floats and to Q4_0, on threads of their own: the engine's are not
        // started yet
        const size_t in_row = bytes / (size_t) n_out, rows = 4096;
        std::vector<uint8_t> q(out);
        std::vector<float> f(rows * (size_t) n_in);
        const ggml_to_float_t to_float = ggml_get_type_traits((ggml_type) t->type)->to_float;
        const uint8_t* src = (const uint8_t*) home(*t).data(*t);
        Workers pool(std::max(1u, std::thread::hardware_concurrency() / 2));
        for (size_t r0 = 0; r0 < (size_t) n_out; r0 += rows) {
            const size_t m = std::min(rows, (size_t) n_out - r0);
            pool.run((int) ((m + 255) / 256), [&](int k) {
                const size_t a = (size_t) k * 256, b = std::min(m, a + 256);
                to_float(src + (r0 + a) * in_row, f.data() + a * n_in, (int64_t) ((b - a) * n_in));
                ggml_quantize_chunk(GGML_TYPE_Q4_0, f.data() + a * n_in, q.data() + (r0 + a) * row, 0,
                                    (int64_t) (b - a), n_in, nullptr);
            });
        }
        h2d(d.p, q.data(), out);
        return d;
    }
    const bool as_is = !fix && (t->type == kTypeF32 || (want != kF32 && t->type == kTypeBF16) ||
                                (want == kAnyMat && kernels::native_mmvq_supported((int) t->type)));
    const uint32_t type = as_is ? t->type : want == kF32 ? kTypeF32 : kTypeBF16;
    const size_t out = as_is ? bytes : count * (type == kTypeF32 ? sizeof(float) : sizeof(uint16_t));
    if (type == kTypeBF16) bf16_max_ = std::max(bf16_max_, count);
    const Dev d{dense_ ? dense_ + dense_at_ : nullptr, type, (int) n_in, (int) n_out};
    dense_at_ += pad(out) + kTail;
    if (!dense_) return d;
    if (dense_at_ > dense_bytes_) throw std::logic_error("the dense arena is too small for " + t->name);
    if (as_is) {
        h2d(d.p, home(*t).data(*t), bytes);
        return d;
    }

    std::vector<float> f(count);
    const ggml_type_traits* traits = ggml_get_type_traits((ggml_type) t->type);
    if (t->type == kTypeF32) std::memcpy(f.data(), home(*t).data(*t), bytes);
    else if (traits && traits->to_float) traits->to_float(home(*t).data(*t), f.data(), (int64_t) count);
    else throw std::runtime_error(t->name + " is " + shape_of(*t) + ", a type this engine cannot read");
    if (fix)
        for (float& v : f) v = fix(v);
    if (type == kTypeF32) {
        h2d(d.p, f.data(), out);
        return d;
    }
    std::vector<ggml_bf16_t> h(count);
    ggml_fp32_to_bf16_row(f.data(), h.data(), (int64_t) count);
    h2d(d.p, h.data(), out);
    return d;
}

// The extended vocab's output matrix: the main file's rows and the sidecar's rows, of the same
// quant type, in one VRAM matrix - the matmuls and the logits just see n_vocab rows.  Only the
// as-is path (the quantized types the matmul kernels read directly) is supported: the sidecar's
// rows are copied after the main's unchanged.
Dev Engine::upload_ext_mat(const TensorInfo* t, const TensorInfo* e, const std::string& name,
                           int64_t n_in, int64_t n_out, Want want) {
    const bool as_is = t->type == kTypeF32 || (want != kF32 && t->type == kTypeBF16) ||
                       (want == kAnyMat && kernels::native_mmvq_supported((int) t->type));
    if (!as_is)
        throw std::runtime_error("vocab-ext: " + name + "'s type (" + std::to_string(t->type) +
                                 ") is not an as-is matmul type, the sidecar cannot ride it");
    if (e->type != t->type)
        throw std::runtime_error("vocab-ext: the sidecar's output_ext type differs from the main's");
    const size_t bytes = home(*t).payload(*t), ebytes = vx_->payload(*e);
    const Dev d{dense_ ? dense_ + dense_at_ : nullptr, (uint32_t) t->type, (int) n_in, (int) n_out};
    dense_at_ += pad(bytes + ebytes) + kTail;
    if (!dense_) return d;
    if (dense_at_ > dense_bytes_) throw std::logic_error("the dense arena is too small for " + name);
    h2d(d.p, home(*t).data(*t), bytes);
    h2d(static_cast<uint8_t*>(d.p) + bytes, vx_->data(*e), ebytes);
    return d;
}

int64_t Engine::vram_free_mib() const {
    OnCard here(device_, split_);
    size_t free_b = 0, total_b = 0;
    ck(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo");
    const int64_t mib = (int64_t) (free_b >> 20);
    return next_ ? std::min(mib, next_->vram_free_mib()) : mib;
}

// Experts go to VRAM by use per byte when there are counts, the profile's and this run's, and otherwise the same
// number from every layer.
//
// The cache takes what is free but for a reserve.  What the engine allocates after it comes out of the reserve:
// the recorded launches and a library's work space took 180 MiB of an 8 GB card in the first request.  Unless the
// caller names it, the reserve is a thirty-second of the card, between 256 and 768 MiB (mind_vram() keeps what is
// free near half of it later), or a sixteenth when the machine's RAM is within 4 GiB of the model's files
// (default_reserve_mib()).  Under Windows a card that is asked for more than it has does not refuse: memory
// moves to the system's, and an answer came at 13 tokens/s where it comes at 30.
// The context the memory can actually hold (Options::ctx_auto), and the numbers either way.  The architecture's
// buffers are made by now; the context-linear ones are the kv_alloc() rows (bytes per `per` tokens), while the
// fixed seq_alloc() ones (the raw window, the compressors' rings) are sized by prompt_batch and stay out of it.
// The expert cache has not claimed the pool yet, so free VRAM is the whole budget; Options::ctx_kv_share of it
// may go to the rows, the rest is the experts'.
void Engine::plan_context() {
    size_t per_tok = 0;
    for (const Buf& b : bufs_)
        if (b.per > 0) per_tok += b.bytes / (size_t) b.per;
    if (per_tok == 0) return;
    size_t free_b = 0, total_b = 0;
    ck(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo");
    const size_t reserve = size_t(std::max(opt_.vram_reserve_mib >= 0 ? opt_.vram_reserve_mib : 512, 256)) << 20;
    const size_t stage = size_t(std::max(opt_.stage_mib, 0) + std::max(opt_.stage2_mib, 0)) << 20;
    const size_t overhead = reserve + stage + (size_t(256) << 20);
    const size_t avail = free_b > overhead ? free_b - overhead : 0;
    if (opt_.ctx_auto) {
        const double share = (opt_.ctx_kv_share > 0.f && opt_.ctx_kv_share <= 1.f) ? opt_.ctx_kv_share : 0.5;
        int64_t fit = (int64_t) ((double) avail * share / (double) per_tok);
        fit = fit / 128 * 128;
        if (fit < 2048) fit = 2048;
        if (fit > opt_.max_context) fit = opt_.max_context;
        opt_.max_context = (int) fit;
    }
    const double mib = 1048576.0;
    const size_t full = per_tok * (size_t) opt_.max_context;
    std::fprintf(stderr,
                 "strata-poly: context %d tokens%s: KV %.2f KiB/token = %.0f MiB full, step %lld rows = %.0f MiB; "
                 "free VRAM %.0f MiB (reserve %.0f, stage %.0f) -> the expert cache gets the rest\n",
                 opt_.max_context, opt_.ctx_auto ? " (auto)" : "", (double) per_tok / 1024.0,
                 (double) full / mib, (long long) kKvGrow, (double) per_tok * (double) kKvGrow / mib,
                 (double) free_b / mib, (double) reserve / mib, (double) stage / mib);
    if (full > avail)
        std::fprintf(stderr,
                     "strata-poly: warning: the full window needs %.0f MiB of KV, %.0f MiB is free after the "
                     "reserve and the staging - the expert cache will be emptied first, and a prompt past what "
                     "then fits is refused\n",
                     (double) full / mib, (double) avail / mib);
}

void Engine::fill_expert_cache() {
    if (!opt_.gpu_experts || n_moe_ == 0) return;
    size_t free_b = 0, total_b = 0;
    ck(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo");
    const size_t ram = ram_available(), files = gg_->bytes() + (dg_ ? dg_->bytes() : 0);
    ram_tight_ = ram > 0 && files + (4ULL << 30) > ram;
    // 256 MiB at least, whatever was asked: the launches recorded later take theirs out of the reserve (mind_vram())
    reserve_mib_ = opt_.vram_reserve_mib >= 0 ? std::max(opt_.vram_reserve_mib, 256)
                                             : default_reserve_mib(total_b, ram_tight_);
    size_t reserve = size_t(reserve_mib_) << 20;
    // The first time the pool claims what the card has but the margin (the reserve), for the whole run, and no more
    // than the model can use (below, where the experts' bytes are known): from then on the cache and the rows share it.
    // A later call (resize_cache()) divides what the pool holds again.
    const bool claim_later = pool_on_ && !pool_claimed_;
    // the staging buffer is mapped later in load(), from the pool: its narrow size stays out of the cache
    const size_t stage_slack = (size_t(opt_.stage_mib > 0 ? opt_.stage_mib : 128) + 8) << 20;
    if (pool_on_ && !claim_later) {
        free_b = vpool_bytes();
        reserve = stage_map_.base ? 0 : stage_slack;
    }
    if (!claim_later && free_b <= reserve) return;

    struct Cand {
        int il, e;
        size_t bytes;
        double value;
    };
    std::vector<Cand> cands;
    std::vector<size_t> sizes;   // the slot sizes there are; a layer's place among them is its trade number
    size_t all = 0;
    for (int il = 0; il < (int) layers_.size(); ++il) {
        Layer& L = layers_[(size_t) il];
        if (!L.moe || !kernels::native_mmvq_supported((int) L.gu_type) ||
            !kernels::native_mmvq_supported((int) L.d_type))
            continue;
        // A slot is a whole number of blocks of both of the experts' types, so the slots of a layer that lie one
        // behind the other are the matrices of one launch (moe_rows()), and of 8 bytes, which keeps every block
        // where its type may be read.
        const size_t unit = std::lcm(std::lcm(ggml_type_size((ggml_type) L.gu_type),
                                              ggml_type_size((ggml_type) L.d_type)),
                                     size_t(8));
        const size_t bytes = (2 * L.gu_bytes + L.d_bytes + kTail + unit - 1) / unit * unit;
        L.slot_bytes = bytes;
        if (std::find(sizes.begin(), sizes.end(), bytes) == sizes.end()) sizes.push_back(bytes);
        L.trade = (int) (std::find(sizes.begin(), sizes.end(), bytes) - sizes.begin());
        slot_max_ = std::max(slot_max_, bytes);
        for (int e = 0; e < n_expert_; ++e) {
            const size_t i = (size_t) il * n_expert_ + e;
            const double used = (double) ((prior_.empty() ? 0 : prior_[i]) + use_[i]);
            cands.push_back({il, e, bytes, used / (double) bytes});
            all += bytes;
        }
    }
    model_bytes_ = all;   // the files' own measure of the model (model_expert_bytes()): a session file's fingerprint
    std::stable_sort(cands.begin(), cands.end(),
                     [](const Cand& a, const Cand& b) { return a.value != b.value ? a.value > b.value : a.e < b.e; });

    n_trade_ = (int) sizes.size();
    // The rows' whole address range: under STRATA_FREEZE_EXPERTS shrink_cache() does nothing, so a read that
    // outgrows the room the pool keeps for the rows cannot take it from the cache later - it is left for them
    // from the start, the whole of what max_context can reach.
    size_t kv_total = 0;
    for (const Kv& k : kv_) kv_total += k.reserved;
    for (const Seq& q : seqs_)
        for (const Kv& k : q.kv) kv_total += k.reserved;
    if (freeze_experts_ && !pool_on_) reserve += kv_total;
    if (claim_later) {
        // What the engine can use is every expert's slot, the attention caches' whole address range and 512 MiB for the
        // staging buffer and the rounding: a card that holds more than that keeps the rest for its other programs.
        const size_t limit = all + 256 + kv_total + (size_t(512) << 20);
        pool_limit_ = limit;
        size_t by_budget = 0;
        const bool budgeted = vpool_claim_to_budget(reserve, limit, by_budget);
        if (!budgeted) vpool_claim(std::min(free_b > reserve ? free_b - reserve : (size_t) 0, limit));
        pool_claimed_ = vpool_bytes() > 0;   // a card with nothing to spare keeps the maps that create their handles
        std::fprintf(stderr, "strata-poly: VRAM pool: %zu MiB claimed for the run (the card had %zu MiB free; margin left "
                             "outside it %d MiB, %s; the most the model can use: %zu MiB)\n",
                     vpool_bytes() >> 20, free_b >> 20, reserve_mib_,
                     budgeted ? "under the OS's budget for this process" : "of the card's free VRAM", limit >> 20);
        free_b = vpool_bytes();
        reserve = stage_map_.base ? 0 : stage_slack;
        if (free_b <= reserve) return;
    }
    // sized again (resize_cache()), it is no larger than load() made it, or than its addresses with VMM
    const size_t most = vmm_ ? std::min(all, total_b) : full_bytes_ > 0 ? full_bytes_ : all;
    size_t arena = std::min({all, free_b - reserve, arena_.base ? arena_.reserved - 256 : most});
    if (freeze_experts_ && pool_on_) {
        // The rows cannot take their handles back from the cache under a frozen answer (shrink_cache() is a no-op
        // there), so the pool keeps them unmapped: the whole of max_context, and the staging buffer beside them.
        const size_t keep = kv_total + (stage_map_.base ? 0 : stage_slack);
        arena = free_b > keep ? std::min(arena, free_b - keep) : 0;
    }
    if (arena == 0) return;
    if (vmm_) {   // in pieces, so that it can give some up to the attention caches (shrink_cache()) and grow
        if (!arena_.base) vmm_reserve(arena_, most + 256);   // addresses only: grow_cache() maps more of them
        try {
            vmm_map(arena_, arena + 256, kArenaPiece, "the expert cache");
        } catch (const std::runtime_error&) {   // the card may not have it all (grow_cache() is just as tolerant)
            arena = arena_.mapped > 256 ? arena_.mapped - 256 : 0;
            if (arena == 0) return;
        }
        exp_ = (uint8_t*) arena_.base;
        budget_ = free_b - reserve + other_rows();   // when it holds every expert, the rest goes to the rows first
        for (const Kv& k : kv_) budget_ += k.mapped;
    } else {
        exp_ = (uint8_t*) dmalloc(arena + 256, "the expert cache");
    }
    zero_vram(exp_, arena + 256);   // the slots' tails stay zero (kTail)
    // Which experts is by value; where they go is by layer, a layer's side by side in the experts' order.
    std::vector<Cand> taken;
    size_t room = arena;
    for (const Cand& c : cands) {
        if (c.bytes > room) continue;   // a smaller expert of another layer may still fit
        room -= c.bytes;
        taken.push_back(c);
    }
    std::sort(taken.begin(), taken.end(),
              [](const Cand& a, const Cand& b) { return a.il != b.il ? a.il < b.il : a.e < b.e; });
    for (const Cand& c : taken) {
        Layer& L = layers_[(size_t) c.il];
        uint8_t* s = exp_ + exp_at_;
        exp_at_ += c.bytes;
        const size_t e = (size_t) c.e;
        h2d(s, L.exp_gate + e * L.gu_stride, L.gu_bytes);
        h2d(s + L.gu_bytes, L.exp_up + e * L.gu_stride, L.gu_bytes);
        h2d(s + 2 * L.gu_bytes, L.exp_down + e * L.d_bytes, L.d_bytes);
        L.slot[e] = s;
        ++cached_;
    }
    if (full_bytes_ == 0) {
        full_bytes_ = arena;
        full_cached_ = cached_;
    }
}

// STRATA_POLY_PIN_EXPERTS=<MiB> (opt-in): the mapped experts of the MoE layers registered with the driver, layer by
// layer in order, up to that many MiB (0: as many as it takes) and as long as the system lets it lock them.  A
// registered layer's experts go from the file cache to the card in one copy: a prompt's staging (stage()) skips the
// workers' copy into the pinned buffers, and a swap (follow_loop()) skips its copy into a slot's pinned buffer.  The
// pages stay locked in RAM, so the budget is RAM the system cannot page out.
void Engine::pin_experts() {
    pinned_layer_.assign(layers_.size(), 0);
    const char* env = std::getenv("STRATA_POLY_PIN_EXPERTS");
    if (!env || all_cached()) return;
    const Clock::time_point t0 = Clock::now();
    const size_t budget = (size_t) std::max(0LL, std::atoll(env)) << 20;
    size_t done = 0;
    int n_pinned = 0;
    const auto reg = [&](const uint8_t* p, size_t n) -> void* {
        const uintptr_t lo = (uintptr_t) p & ~uintptr_t(4095), hi = ((uintptr_t) p + n + 4095) & ~uintptr_t(4095);
        if (cudaHostRegister((void*) lo, hi - lo, cudaHostRegisterReadOnly) != cudaSuccess) {
            cudaGetLastError();
            return nullptr;
        }
        done += hi - lo;
        return (void*) lo;
    };
    for (size_t il = 0; il < layers_.size(); ++il) {
        const Layer& L = layers_[il];
        if (!L.moe) continue;
        const bool fused = L.gu_stride != L.gu_bytes;   // gate and up of an expert side by side, as one array
        const size_t need = (size_t) n_expert_ * ((fused ? L.gu_stride : 2 * L.gu_bytes) + L.d_bytes);
        if (budget && done + need > budget) break;
        void* a = reg(L.exp_gate, (size_t) n_expert_ * L.gu_stride);
        void* b = a && !fused ? reg(L.exp_up, (size_t) n_expert_ * L.gu_bytes) : a;
        void* d = b ? reg(L.exp_down, (size_t) n_expert_ * L.d_bytes) : nullptr;
        if (!d) {   // this layer's are given back, and no later layer is tried
            if (b && b != a) cudaHostUnregister(b);
            if (a) cudaHostUnregister(a);
            break;
        }
        host_registered_.push_back(a);
        if (b != a) host_registered_.push_back(b);
        host_registered_.push_back(d);
        pinned_layer_[il] = 1;
        ++n_pinned;
    }
    std::fprintf(stderr, "strata-poly: the experts of %d layers pinned (%zu MiB) in %.1f s (STRATA_POLY_PIN_EXPERTS)\n",
                 n_pinned, done >> 20, ms_since(t0) / 1000.0);
}

// The thread and the stream that bring experts into the cache while an answer is written (follow()).
void Engine::start_swaps() {
    if (swap_ || cached_ == 0 || opt_.expert_swaps == 0) return;
    swap_ = std::make_unique<Swap[]>((size_t) opt_.expert_swaps);
    cudaStream_t up = nullptr;
    ck(cudaStreamCreateWithFlags(&up, cudaStreamNonBlocking), "cudaStreamCreate");
    swap_st_ = up;
    for (; n_swap_ < opt_.expert_swaps; ++n_swap_) {
        Swap& s = swap_[(size_t) n_swap_];
        s.pinned = (uint8_t*) hmalloc(slot_max_, "pinned memory");
        ck(cudaEventCreateWithFlags(&s.done, cudaEventDisableTiming), "cudaEventCreate");
    }
    recent_.assign(use_.size(), 0.f);
    coming_.assign(use_.size(), 0);
    follower_ = std::thread([this] { follow_loop(); });
}

// The cache gives up what it has and is filled again for another reserve.  The experts on their way into it
// arrive first: their slots are about to go.
void Engine::resize_cache(int mib) {
    for (Engine* e = this; e; e = e->next_.get()) e->resize_card_cache(mib);
}

void Engine::resize_card_cache(int mib) {
    if (!opt_.gpu_experts || n_moe_ == 0) return;
    // As shrink_cache(): a frozen answer's cache does not change under it (the vram API resizes between
    // requests; unfreeze_experts() ends the freeze before one begins).
    if (freeze_experts_ || read_fill_hold_) return;
    OnCard here(device_, split_);
    ck(cudaStreamSynchronize(cs(st_)), "resize");
    const auto failed = [&] {
        std::lock_guard<std::mutex> l(swap_m_);
        return !swap_error_.empty();
    };
    for (int j = 0; j < n_swap_; ++j)   // one that is asked for is the follower's, now or in a moment
        while (swap_[(size_t) j].at.load() == Swap::kAsked && !failed()) std::this_thread::yield();
    if (failed()) throw std::runtime_error("expert upload: " + swap_error_);
    if (swap_st_) ck(cudaStreamSynchronize(cs(swap_st_)), "resize");
    for (int j = 0; j < n_swap_; ++j) swap_[(size_t) j].at.store(Swap::kFree);
    std::fill(coming_.begin(), coming_.end(), (uint8_t) 0);
    for (Layer& L : layers_) std::fill(L.slot.begin(), L.slot.end(), nullptr);
    staged_il_ = -1;
    cached_ = 0;
    exp_at_ = 0;
    if (exp_ && vmm_) {
        vmm_unmap(arena_, 0);
        exp_ = nullptr;
    } else if (exp_) {
        dev_allocs_.erase(std::find(dev_allocs_.begin(), dev_allocs_.end(), (void*) exp_));
        ck(cudaFree(exp_), "resize");
        exp_ = nullptr;
    }
    opt_.vram_reserve_mib = mib < 0 ? asked_reserve_mib_ : mib;
    fill_expert_cache();
    start_swaps();
}

// The launches the engine records as it runs take VRAM after the cache was sized: 180 to 200 MiB of an 8 GB card,
// most of it in the first request.  That is what the reserve is for.  From the second request on the cache keeps
// `keep` free: the reserve the caller named, else half the one it was filled for and 128 MiB at least, or the
// whole of it when the PC's RAM is tight for the model (default_reserve_mib(): with the reserve named, the laptop
// read as the release did; with half of it kept, 7% to 14% slower).  It gives back what another program took, its
// least used experts, and takes VRAM that came free again for the most used experts it lacks.  Filled again
// whole it went down with every program that held VRAM a moment, and never came back up.
bool Engine::mind_vram() {
    bool changed = false;
    for (Engine* e = this; e; e = e->next_.get()) changed = e->mind_card_vram() || changed;
    return changed;
}

bool Engine::mind_card_vram() {
    if (!exp_ || reserve_mib_ <= 0) return false;
    // As shrink_cache(): a frozen answer's cache is the one its first token saw.
    if (freeze_experts_) return false;
    OnCard here(device_, split_);
    if (pool_on_) {
        // The pool is the cache's and the rows': what the rows gave back (trim_kv()) goes to the experts the cache
        // lacks that are used most.  Nothing outside the pool is looked at: the margin stays where it was left.
        if (minds_++ == 0) return false;   // nothing is recorded before the first request
        // VRAM the load freed after the claim (its staging and uploads) is no one's: the pool takes it, the cache
        // below maps it into slots.  The margin, the reserve, stays free as it was.
        claim_free_into_pool();
        // Two steps of the rows' growth stay in it (kv_step_bytes()), so that an answer that goes on does not take
        // experts out again
        const size_t have = vpool_bytes(), slack = 2 * kv_step_bytes();
        return have >= slack + (16u << 20) && grow_cache(have - slack) > 0;
    }
    size_t free_b = 0, total_b = 0;
    ck(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo");
    const int64_t free = (int64_t) (free_b >> 20);   // this card's
    if (!vmm_) {   // a cache in one allocation is filled again
        if (free >= reserve_mib_ / 4) return false;
        resize_card_cache(opt_.vram_reserve_mib);
        return true;
    }
    if (minds_++ == 0) return false;   // nothing is recorded before the first request
    const int64_t keep = opt_.vram_reserve_mib >= 0 || ram_tight_ ? reserve_mib_ : std::max(reserve_mib_ / 2, 128);
    if (free < keep / 2) {
        shrink_cache(size_t(keep - free) << 20);
        held_is_budget();
        return true;
    }
    if (free < keep + (int64_t) (kArenaPiece >> 20)) return false;
    if (grow_cache(size_t(free - keep) << 20) > 0) return true;
    // Said once: VRAM the reserve leaves free and no expert takes is either every missing one already coming, or
    // the cache's addresses are used up (grow_cache() maps no further) - it says which.
    static bool said = false;
    if (!said) {
        said = true;
        std::fprintf(stderr, "strata-poly: %lld MiB free beside the %lld MiB reserve and the expert cache took none "
                             "of it (slots by addresses: %zu of %zu MiB mapped)\n",
                     (long long) (free - keep), (long long) keep, arena_.mapped >> 20, arena_.reserved >> 20);
    }
    return false;
}

// A read of several calls copies each layer's experts that are not cached through the staging buffer, a round
// at a time, and again for each call: at 1 GiB, a layer of GLM 5.3 Flash Q2_K (about 2.4 GiB) went through in
// three rounds a call.  For the read the buffer grows to stage_wide_, which holds the layer, with VRAM the
// expert cache gives up (its least used experts) when the card has not that much free; narrow_stage() gives it
// back.  VRAM the card does not give leaves the buffer as it was.
void Engine::widen_stage() {
    if (stage_lent_ || stage_wide_ <= stage_narrow_) return;
    if (up_) ck(cudaStreamSynchronize(cs(up_)), "the expert staging buffer");
    ck(cudaStreamSynchronize(cs(st_)), "the expert staging buffer");
    const size_t want = up_to(stage_wide_ + 256 + kTail, pool_on_ ? pg_ : grain_) - stage_map_.mapped;
    size_t free_b = 0, total_b = 0;
    ck(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo");
    if (pool_on_) free_b = vpool_bytes();   // what the card has is the pool's
    const size_t quarter = pool_on_ ? 0 : (size_t(std::max(reserve_mib_, 0)) << 20) / 4;
    stage_cut_ = 0;
    if (exp_ && free_b < want + quarter) {
        const size_t had = arena_.mapped;
        shrink_cache(want + quarter - free_b);
        held_is_budget();
        stage_cut_ = had - arena_.mapped;
    }
    stage_lent_ = true;   // narrow_stage() gives back what was cut even if the map below fails
    try {
        vmm_map(stage_map_, stage_wide_ + 256 + kTail, SIZE_MAX, "the expert staging buffer");
    } catch (const std::runtime_error&) {
        narrow_stage();
        return;
    }
    stage_bytes_ = stage_wide_;
    staged_il_ = -1;
}

// The read is done: the staging buffer goes back to stage_narrow_, and the expert cache takes back what it gave
// up for it, the most used experts it lacks.
void Engine::narrow_stage() {
    if (!stage_lent_) return;
    if (up_) ck(cudaStreamSynchronize(cs(up_)), "the expert staging buffer");
    ck(cudaStreamSynchronize(cs(st_)), "the expert staging buffer");
    vmm_unmap(stage_map_, stage_narrow_ + 256 + kTail);
    stage_bytes_ = stage_narrow_;
    staged_il_ = -1;
    stage_lent_ = false;
    if (exp_ && stage_cut_ > 0) grow_cache(stage_cut_);
    stage_cut_ = 0;
}

// The cache's VRAM and the attention caches' as they are now become the budget cover() keeps them to.
void Engine::held_is_budget() {
    budget_ = arena_.mapped + other_rows();
    for (const Kv& k : kv_) budget_ += k.mapped;
}

float* Engine::seq_state(int s, const float* p) const {
    const float* base = s == bound_ ? state_ : seqs_[(size_t) s].state;
    return const_cast<float*>(base) + (p - state_);
}

// The buffers of every sequence were asked for in the same order with the same sizes (kv_alloc(), seq_alloc()).
void* Engine::seq_buf(int s, const void* p) const {
    const std::vector<Buf>& to = s == bound_ ? bufs_ : seqs_[(size_t) s].bufs;
    const auto* q = (const uint8_t*) p;
    for (size_t i = 0; i < bufs_.size(); ++i) {
        const Buf& b = bufs_[i];
        const size_t all = b.per ? (size_t) ((opt_.max_context + b.per - 1) / b.per) * b.bytes : b.bytes;
        const auto* at = (const uint8_t*) b.p;
        if (q >= at && q < at + all) return (uint8_t*) to[i].p + (q - at);
    }
    throw std::logic_error("seq_buf: not in a buffer of the sequence");
}

// The VRAM the attention caches of the sequences that are not bound hold.
size_t Engine::other_rows() const {
    size_t b = 0;
    for (const Seq& q : seqs_)
        for (const Kv& k : q.kv) b += k.mapped;
    return b;
}

// `bytes` more VRAM at the cache's end, for the experts it lacks that are used most (use per byte, as
// fill_expert_cache() chooses), side by side by layer.  VRAM the card does not give is not an error: the cache
// keeps what was mapped.  Returns the experts it took.
int Engine::grow_cache(size_t bytes) {
    if (!vmm_ || !exp_) return 0;
    // As shrink_cache(): a frozen answer's cache does not change under it.
    if (freeze_experts_) return 0;
    settle_swaps();
    ck(cudaStreamSynchronize(cs(st_)), "the expert cache");
    if (swap_st_) ck(cudaStreamSynchronize(cs(swap_st_)), "the expert cache");
    struct Cand {
        int il, e;
        double value;
    };
    std::vector<Cand> cands;
    for (int il = 0; il < (int) layers_.size(); ++il) {
        const Layer& L = layers_[(size_t) il];
        if (L.trade < 0) continue;
        for (int e = 0; e < n_expert_; ++e) {
            const size_t i = (size_t) il * n_expert_ + e;
            if (L.slot[(size_t) e] || (!coming_.empty() && coming_[i])) continue;
            const double used = (double) ((prior_.empty() ? 0 : prior_[i]) + use_[i]);
            cands.push_back({il, e, used / (double) L.slot_bytes});
        }
    }
    if (cands.empty()) return 0;
    try {
        vmm_map(arena_, std::min(arena_.mapped + bytes, arena_.reserved), kArenaPiece, "the expert cache");
    } catch (const std::runtime_error&) {
    }
    if (arena_.mapped < exp_at_ + kTail) return 0;
    zero_vram(exp_ + exp_at_, arena_.mapped - exp_at_);   // the new slots' tails
    std::stable_sort(cands.begin(), cands.end(),
                     [](const Cand& a, const Cand& b) { return a.value != b.value ? a.value > b.value : a.e < b.e; });
    std::vector<Cand> taken;
    size_t room = arena_.mapped - kTail - exp_at_;
    for (const Cand& c : cands) {
        const size_t n = layers_[(size_t) c.il].slot_bytes;
        if (n > room) continue;
        room -= n;
        taken.push_back(c);
    }
    std::sort(taken.begin(), taken.end(),
              [](const Cand& a, const Cand& b) { return a.il != b.il ? a.il < b.il : a.e < b.e; });
    for (const Cand& c : taken) {
        Layer& L = layers_[(size_t) c.il];
        uint8_t* s = exp_ + exp_at_;
        exp_at_ += L.slot_bytes;
        const size_t e = (size_t) c.e;
        h2d(s, L.exp_gate + e * L.gu_stride, L.gu_bytes);
        h2d(s + L.gu_bytes, L.exp_up + e * L.gu_stride, L.gu_bytes);
        h2d(s + 2 * L.gu_bytes, L.exp_down + e * L.d_bytes, L.d_bytes);
        L.slot[e] = s;
        ++cached_;
    }
    staged_il_ = -1;
    held_is_budget();
    return (int) taken.size();
}

// What a layer copies to the staging buffer ahead of its routing: the experts outside the cache, the most used
// first, as many as the buffer holds.  Worked out when the layer runs: the cache changes (follow()).
void Engine::plan_ahead(Layer& L, int il) {
    L.ahead.clear();
    // --cpu-share 1: the CPU computes every expert outside VRAM, so staging one ahead would copy its
    // weights for the card to multiply into a zero weight (the whole gap to a stock CPU-expert prefill).
    if (opt_.cpu_share >= 1.f) return;
    for (int e = 0; e < n_expert_; ++e)
        if (!L.slot[(size_t) e]) L.ahead.push_back(e);
    if (!prior_.empty() || !heat_.empty()) {
        // the profile's counts and this read's own (moe_rows counts heat_ as the read routes): the buffer holds
        // what this prompt reads most, not only what the model read most on average
        const int64_t* used = prior_.data() + (size_t) il * n_expert_;
        const int64_t* hot = heat_.data() + (size_t) il * n_expert_;
        std::stable_sort(L.ahead.begin(), L.ahead.end(),
                         [&](int32_t a, int32_t b) { return used[a] + hot[a] > used[b] + hot[b]; });
    }
    L.ahead.resize(std::min(L.ahead.size(), stage_bytes_ / (2 * L.gu_bytes + L.d_bytes)));
}

// The follower: an asked-for expert goes from the mapped file to its pinned buffer, and from there to its slot.
// The file may have to be read for it, which is why this is not the engine's thread.
void Engine::follow_loop() {
    cudaSetDevice(device_);   // a thread starts on card 0
    std::unique_lock<std::mutex> lk(swap_m_);
    for (;;) {
        Swap* s = nullptr;
        swap_cv_.wait(lk, [&] {
            for (int j = 0; j < n_swap_ && !s; ++j)
                if (swap_[(size_t) j].at.load() == Swap::kAsked) s = &swap_[(size_t) j];
            return swap_quit_ || s;
        });
        if (swap_quit_) return;
        lk.unlock();
        const Layer& L = layers_[(size_t) s->il];
        const size_t e = (size_t) s->e, gu = L.gu_bytes;
        const cudaStream_t ss = cs(swap_st_);
        cudaError_t err = cudaSuccess;
        if ((size_t) s->il < pinned_layer_.size() && pinned_layer_[(size_t) s->il]) {
            // straight from the registered file view: the expert crosses RAM once, not three times (read, written to
            // the pinned buffer, read again), which the CPU's experts beside it feel (GLM 5.3 Flash: ~4 swaps a token)
            if (L.exp_up == L.exp_gate + gu && L.gu_stride == 2 * gu) {
                err = cudaMemcpyAsync(s->slot, L.exp_gate + e * L.gu_stride, 2 * gu, cudaMemcpyHostToDevice, ss);
            } else {
                err = cudaMemcpyAsync(s->slot, L.exp_gate + e * L.gu_stride, gu, cudaMemcpyHostToDevice, ss);
                if (err == cudaSuccess)
                    err = cudaMemcpyAsync(s->slot + gu, L.exp_up + e * L.gu_stride, gu, cudaMemcpyHostToDevice, ss);
            }
            if (err == cudaSuccess)
                err = cudaMemcpyAsync(s->slot + 2 * gu, L.exp_down + e * L.d_bytes, L.d_bytes, cudaMemcpyHostToDevice, ss);
        } else {
            // Out of the file by position where that is asked, in place of a copy through the mapping: a page the
            // cache lacks then arrives as one read of the expert's whole row, not a fault every few pages.  The
            // reads are positioned, so the follower reads beside the stagers and the workers in the one file.  A
            // read that fails ends the follower as an upload that fails does: the error goes to the engine's thread
            // in swap_error_, which follow() throws.
            try {
                // --ram-experts-mib: the pool is the rung between the file and the cache.  A hit promotes
                // out of RAM at memcpy speed, no file touch; a miss reads as it did and settles into the
                // pool, so the next ask for it climbs the ladder instead of the file again.
                const bool pool_here = ram_pool_ && g_pool_swap_;
                if (pool_here && ram_pool_->copy_out(s->il, (int) e, s->pinned, s->pinned + 2 * gu, 2 * gu,
                                                     L.d_bytes)) {
                    pool_hits_.fetch_add(1, std::memory_order_relaxed);
                } else if (opt_.file_reads) {
                    L.gu_file->read(L.gu_at + e * L.gu_stride, s->pinned, gu);
                    L.up_file->read(L.up_at + e * L.gu_stride, s->pinned + gu, gu);
                    L.d_file->read(L.d_at + e * L.d_bytes, s->pinned + 2 * gu, L.d_bytes);
                    if (pool_here) {
                        ram_pool_->fill(s->il, (int) e, s->pinned, s->pinned + 2 * gu, 2 * gu, L.d_bytes);
                        pool_misses_.fetch_add(1, std::memory_order_relaxed);
                    }
                } else {
                    std::memcpy(s->pinned, L.exp_gate + e * L.gu_stride, gu);
                    std::memcpy(s->pinned + gu, L.exp_up + e * L.gu_stride, gu);
                    std::memcpy(s->pinned + 2 * gu, L.exp_down + e * L.d_bytes, L.d_bytes);
                    if (pool_here) {
                        ram_pool_->fill(s->il, (int) e, s->pinned, s->pinned + 2 * gu, 2 * gu, L.d_bytes);
                        pool_misses_.fetch_add(1, std::memory_order_relaxed);
                    }
                }
            } catch (const std::runtime_error& read_err) {
                lk.lock();
                swap_error_ = read_err.what();
                return;
            }
            err = cudaMemcpyAsync(s->slot, s->pinned, 2 * gu + L.d_bytes, cudaMemcpyHostToDevice, ss);
        }
        if (err == cudaSuccess) err = cudaEventRecord(s->done, ss);
        lk.lock();
        if (err != cudaSuccess) {
            swap_error_ = cudaGetErrorString(err);
            return;
        }
        s->at.store(Swap::kSent);
    }
}

// STRATA_POLY_ROUTE_DUMP: one uint16 code per routed expert, flushed in chunks of 256k (512 KB on disk), so a
// hard stop loses at most the last chunk.
void Engine::route_dump_put(int il, int e) {
    route_buf_.push_back((uint16_t) ((size_t) il * (size_t) n_expert_ + (size_t) e));
    if (route_buf_.size() >= (size_t) 1 << 18) {
        std::fwrite(route_buf_.data(), 2, route_buf_.size(), (std::FILE*) route_dump_);
        std::fflush((std::FILE*) route_dump_);
        route_buf_.clear();
    }
}

// The cache follows what is written.  Called at the start of an eval, where nothing queued reads the cache, with
// the number of tokens the eval writes (0 for a prompt batch).  The experts whose upload has arrived get their
// slots.  Then, for written tokens, the experts used lately that the cache lacks start on their way, each to the
// slot of the cached expert of its size that was used least (among equals, the one the profile ranks last).
//
// A prompt batch neither counts nor moves anything.  What a prompt routes to says no more about the answer than
// the profile does, and moving the cache while the prompt was read cost 3% of the reading speed (measured).
void Engine::follow(int written) {
    {
        std::lock_guard<std::mutex> l(swap_m_);
        if (!swap_error_.empty()) throw std::runtime_error("expert upload: " + swap_error_);
    }
    // STRATA_FREEZE_EXPERTS: the split between the card's experts and the CPU's is the request's first token's
    // for the whole answer, so an arrival claims no slot and no trade is asked while one is being written.  A
    // frozen answer sees a cache that never changes, which makes it a function of the request alone.  The
    // uploads themselves go on: the followers fill their slots, and unfreeze_experts() lets the next request's
    // first token claim them.
    // The doorbell's picks (count_picks on the card, STRATA_POLY_BELL=1): the host never routed them, so the
    // profile and the trades' recency take them from the device counter here, as moe() would have counted them.
    if (d_use_) {
        const size_t count = layers_.size() * (size_t) n_expert_;
        h_use_.resize(count);
        ck(cudaMemcpy(h_use_.data(), d_use_, count * sizeof(int32_t), cudaMemcpyDeviceToHost), "expert uses");
        ck(cudaMemset(d_use_, 0, count * sizeof(int32_t)), "expert uses");
        for (size_t i = 0; i < count; ++i)
            if (h_use_[(size_t) i]) {
                use_[(size_t) i] += h_use_[(size_t) i];
                if (n_swap_ > 0) recent_[i] += (float) std::min<int64_t>(h_use_[(size_t) i], kSwapHeat);
            }
    }
    if (freeze_experts_ || read_fill_hold_) return;
    const size_t ne = (size_t) n_expert_;
    for (int j = 0; j < n_swap_; ++j) {
        Swap& s = swap_[(size_t) j];
        if (s.at.load() == Swap::kSent) {
            const cudaError_t arrived = cudaEventQuery(s.done);
            if (arrived == cudaErrorNotReady) continue;
            ck(arrived, "expert upload");
            layers_[(size_t) s.il].slot[(size_t) s.e] = s.slot;
            coming_[(size_t) s.il * ne + (size_t) s.e] = 0;
            s.at.store(Swap::kFree);
            ++stats_.swapped_experts;
            staged_il_ = -1;   // the staging buffer holds what was not cached
        }
    }
    if (read_fill_hold_) return;   // the read's fill set this answer's cache: it does not move under it
    if (written <= 0) return;
    const float keep = std::exp2(-(float) written / (float) kSwapHalf);
    for (float& r : recent_) r *= keep;
    trade_experts();
}

// follow()'s trades, without its decay: one pass over the experts lists, for each slot size, the ones that may
// come in, the most used first, and the cached ones that may go, the least used first: as many of each as
// uploads are free, which is all the pairs below can take.  A pass for every upload was 0.6 ms of a window of
// GLM 5.3 Flash's.  The warm fold at a read's end calls it too, before the answer's first window waits on its
// experts (the uploads run on the swap stream while the first windows compute).
int Engine::trade_experts() {
    const size_t ne = (size_t) n_expert_;
    int n_free = 0;
    for (int j = 0; j < n_swap_; ++j) n_free += swap_[(size_t) j].at.load() == Swap::kFree;
    if (n_free == 0) return 0;

    const size_t most = (size_t) n_free;
    in_.assign((size_t) n_trade_ * most, Pick{});
    out_.assign((size_t) n_trade_ * most, Pick{});
    // p to its place in a list, whose last one drops out; equals stay in the order they came
    const auto put = [most](Pick* list, const Pick& p, bool (*before)(const Pick&, const Pick&)) {
        if (list[most - 1].il >= 0 && !before(p, list[most - 1])) return;
        size_t at = most - 1;
        for (; at > 0 && (list[at - 1].il < 0 || before(p, list[at - 1])); --at) list[at] = list[at - 1];
        list[at] = p;
    };
    const auto more = [](const Pick& a, const Pick& b) {
        return a.recent != b.recent ? a.recent > b.recent : a.prior > b.prior;
    };
    const auto less = [](const Pick& a, const Pick& b) {
        return a.recent != b.recent ? a.recent < b.recent : a.prior < b.prior;
    };
    for (int il = 0; il < (int) layers_.size(); ++il) {
        const Layer& L = layers_[(size_t) il];
        if (L.trade < 0) continue;
        Pick* in = in_.data() + (size_t) L.trade * most;
        Pick* out = out_.data() + (size_t) L.trade * most;
        for (int e = 0; e < n_expert_; ++e) {
            const size_t i = (size_t) il * ne + (size_t) e;
            const float r = recent_[i];
            const int64_t p = prior_.empty() ? 0 : prior_[i];
            if (L.slot[(size_t) e]) put(out, {il, e, r, p}, less);
            else if (r >= kSwapMin && !coming_[i]) put(in, {il, e, r, p}, more);
        }
    }

    // An upload goes to the size whose next pair gains most.  A cached expert that has given its slot is no
    // candidate to come in: it was used no more than the cached ones left.
    trade_at_.assign((size_t) n_trade_, 0);
    int asked_n = 0;
    for (; n_free > 0; --n_free) {
        int best = -1;
        float gain = 0.f;
        for (int c = 0; c < n_trade_; ++c) {
            const size_t k = (size_t) c * most + trade_at_[(size_t) c];
            const Pick& in = in_[k];
            const Pick& out = out_[k];
            if (in.il < 0 || out.il < 0 || in.recent < 2.f * out.recent + kSwapMin) continue;
            if (best < 0 || in.recent - out.recent > gain) {
                best = c;
                gain = in.recent - out.recent;
            }
        }
        if (best < 0) break;

        const size_t k = (size_t) best * most + trade_at_[(size_t) best]++;
        const Pick in = in_[k], out = out_[k];
        Swap* s = nullptr;
        for (int j = 0; j < n_swap_ && !s; ++j)
            if (swap_[(size_t) j].at.load() == Swap::kFree) s = &swap_[(size_t) j];
        uint8_t*& given = layers_[(size_t) out.il].slot[(size_t) out.e];
        s->il = in.il;
        s->e = in.e;
        s->slot = given;
        given = nullptr;
        staged_il_ = -1;
        coming_[(size_t) in.il * ne + (size_t) in.e] = 1;
        s->at.store(Swap::kAsked);
        ++asked_n;
    }
    if (asked_n) {
        { std::lock_guard<std::mutex> l(swap_m_); }
        swap_cv_.notify_one();
    }
    return asked_n;
}

// --control-vector / --control-vector-scaled: llama.cpp's control vector on the residual stream.  `direction.<l>`
// tensors of F32 n_embd values from every file, times its scale, summed; project mode turns each into the unit
// direction v = d / |d| with s = |d| (h -= s (h.v) v), add mode keeps d with s = 1 (h += d).  The core stores one
// vector per process; a layer split's later cards replicate the same tables on their own device.  Muse-Glimmer's
// residual is one stream and layer_head() applies it after each steered layer's FFN write.
void Engine::load_cvec() {
    if (opt_.cvec_files.empty()) return;
    if (const char* v = std::getenv("STRATA_POLY_CVEC"); v && v[0] == '0') return;
    if (!dynamic_cast<MuseGlimmer*>(this))
        throw std::runtime_error("control vectors are supported for muse-glimmer models only");
    const int64_t N = n_embd_;
    const int L = n_layer_;
    const int hc = streams();
    if (split_ && lo_ > 0 && strata::kernels::cvec().loaded()) {
        const auto& c = strata::kernels::cvec();
        if (c.n_embd != N || c.hc != hc || c.mode != opt_.cvec_mode)
            throw std::runtime_error("control vector tables differ between the model's cards");
        std::string err;
        if (!strata::kernels::cvec_replicate(err)) throw std::runtime_error("control vector: " + err);
        return;
    }
    std::vector<float> data((size_t) L * (size_t) N, 0.0f);
    std::vector<bool> have((size_t) L, false);
    for (const auto& cf : opt_.cvec_files) {
        try {
            Shards f(cf.path);
            const MetaValue* arch = f.get("general.architecture");
            if (!arch || arch->type != MetaType::STRING || arch->s != "controlvector")
                throw std::runtime_error(cf.path + ": not a control vector GGUF (general.architecture is not "
                                                       "'controlvector')");
            if (const MetaValue* hint = f.get("controlvector.model_hint");
                hint && hint->type == MetaType::STRING && hint->s != "muse-glimmer")
                std::fprintf(stderr, "strata-poly: warning: %s was made for '%s', not muse-glimmer\n", cf.path.c_str(),
                             hint->s.c_str());
            int found = 0;
            f.each([&](const TensorInfo& t) {
                if (t.name.rfind("direction.", 0) != 0) return;
                const char* num = t.name.c_str() + 10;
                char* end = nullptr;
                const long l = std::strtol(num, &end, 10);
                if (end == num || *end != '\0')
                    throw std::runtime_error(cf.path + ": bad tensor name " + t.name);
                if (l < 1 || l >= L) return;   // layer 0 has no direction; past the model is ignored
                if (t.type != kTypeF32 || t.elements() != (uint64_t) N)
                    throw std::runtime_error(cf.path + ": " + t.name + " must be " + std::to_string(N) +
                                             " f32, it is " + shape_of(t));
                const float* src = reinterpret_cast<const float*>(f.data(t));
                float* dst = data.data() + (size_t) l * (size_t) N;
                for (int64_t j = 0; j < N; ++j) dst[j] += cf.scale * src[j];
                have[(size_t) l] = true;
                ++found;
            });
            if (!found) throw std::runtime_error(cf.path + ": no direction.<layer> tensors");
        } catch (const std::exception& e) {
            throw std::runtime_error(std::string("control vector: ") + e.what());
        }
    }
    const int first = opt_.cvec_first <= 0 ? 1 : opt_.cvec_first;
    const int last = (opt_.cvec_last <= 0 || opt_.cvec_last >= L) ? L - 1 : opt_.cvec_last;
    const int single = opt_.cvec_single;
    if (single >= 0 && (single >= L || !have[(size_t) single]))
        throw std::runtime_error("control vector: --cvec-dir single:" + std::to_string(single) +
                                 ": the vector has no direction for that layer");
    std::vector<float> dir((size_t) L * (size_t) N, 0.0f), s((size_t) L, 0.0f);
    int steered = 0;
    for (int l = first; l <= last; ++l) {
        const int src = single >= 0 ? single : l;
        if (src < 0 || src >= L || !have[(size_t) src]) continue;
        const float* d = data.data() + (size_t) src * (size_t) N;
        if (opt_.cvec_mode == 0) {
            double nrm = 0.0;
            for (int64_t j = 0; j < N; ++j) nrm += (double) d[j] * (double) d[j];
            nrm = std::sqrt(nrm);
            if (nrm <= 0.0) continue;
            s[(size_t) l] = (float) nrm;
            float* dv = dir.data() + (size_t) l * (size_t) N;
            for (int64_t j = 0; j < N; ++j) dv[j] = (float) (d[j] / nrm);
        } else {
            s[(size_t) l] = 1.0f;
            std::copy(d, d + N, dir.begin() + (size_t) l * (size_t) N);
        }
        ++steered;
    }
    if (steered == 0)
        throw std::runtime_error("control vector: no direction in layers " + std::to_string(first) + ".." +
                                 std::to_string(last));
    std::string err;
    if (!strata::kernels::cvec_upload(dir, s, opt_.cvec_mode, first, last, N, hc, err))
        throw std::runtime_error("control vector: " + err);
    std::fprintf(stderr, "strata-poly: control vector mode = %s, dir = %s, layers %d..%d (%d steered)\n",
                 opt_.cvec_mode == 0 ? "project" : "add", single >= 0 ? "single" : "per-layer", first, last, steered);
}

void Engine::load_lora() {
    if (opt_.lora_files.empty()) return;
    if (const char* v = std::getenv("STRATA_POLY_LORA"); v && v[0] == '0') return;
    if (!dynamic_cast<MuseGlimmer*>(this))
        throw std::runtime_error("LoRA adapters are supported for muse-glimmer models only");
    if (opt_.lora_files.size() != 1)
        throw std::runtime_error("one LoRA adapter is supported (--lora)");
    const auto& lf = opt_.lora_files[0];
    struct Pending {
        std::string key;
        int n_in = 0, n_out = 0;
        float scale = 1.f;
        std::vector<float> a, b;
    };
    std::vector<Pending> pending;
    try {
        Shards f(lf.path);
        const MetaValue* gt = f.get("general.type");
        if (!gt || gt->type != MetaType::STRING || gt->s != "adapter")
            throw std::runtime_error("general.type is not 'adapter'");
        const MetaValue* at = f.get("adapter.type");
        if (!at || at->type != MetaType::STRING || at->s != "lora")
            throw std::runtime_error("adapter.type is not 'lora'");
        const MetaValue* arch = f.get("general.architecture");
        if (!arch || arch->type != MetaType::STRING || arch->s != "muse-glimmer")
            throw std::runtime_error("the adapter is not for muse-glimmer");
        float alpha = 1.f;
        if (const MetaValue* a = f.get("adapter.lora_alpha")) {
            if (!a->is_num()) throw std::runtime_error("adapter.lora_alpha is not a number");
            alpha = (float) a->num();
        }
        const float scale = lf.scale * (alpha > 0.f ? alpha : 1.f);
        std::map<std::string, std::pair<const TensorInfo*, const TensorInfo*>> ab;
        f.each([&](const TensorInfo& t) {
            const bool is_a = t.name.size() > 7 && t.name.compare(t.name.size() - 7, 7, ".lora_a") == 0;
            const bool is_b = t.name.size() > 7 && t.name.compare(t.name.size() - 7, 7, ".lora_b") == 0;
            if (!is_a && !is_b)
                throw std::runtime_error("unexpected tensor '" + t.name + "' in the adapter");
            const std::string base = t.name.substr(0, t.name.size() - 7);
            auto& p = ab[base];
            if (is_a) {
                if (p.first) throw std::runtime_error("duplicate lora_a for '" + base + "'");
                p.first = &t;
            } else {
                if (p.second) throw std::runtime_error("duplicate lora_b for '" + base + "'");
                p.second = &t;
            }
        });
        for (const auto& kv : ab) {
            const std::string& base = kv.first;
            const TensorInfo* ta = kv.second.first;
            const TensorInfo* tb = kv.second.second;
            if (!ta || !tb)
                throw std::runtime_error("tensor pair '" + base + "' is missing lora_a or lora_b");
            if (ta->type != kTypeF32 || tb->type != kTypeF32)
                throw std::runtime_error("tensor '" + base + "': LoRA weights must be F32");
            const TensorInfo* bt = gg_->find(base);
            if (!bt || bt->shape.size() != 2)
                throw std::runtime_error("LoRA tensor '" + base + "' has no 2-D base matrix in the model");
            if (base == "token_embd.weight") {
                if (ta->shape.size() != 2 || tb->shape.size() != 2 || ta->shape[0] != 1 || tb->shape[0] != 1 ||
                    ta->shape[1] != bt->shape[1] || tb->shape[1] != bt->shape[0])
                    throw std::runtime_error("token_embd LoRA shapes are " + shape_of(*ta) + " / " + shape_of(*tb) +
                                             ", expected [1, " + std::to_string(bt->shape[1]) + "] / [1, " +
                                             std::to_string(bt->shape[0]) + "]");
                const size_t na = (size_t) ta->elements(), nb = (size_t) tb->elements();
                if (f.payload(*ta) != na * sizeof(float) || f.payload(*tb) != nb * sizeof(float))
                    throw std::runtime_error("token_embd LoRA payload is short");
                lora_tok_a_.assign(na, 0.f);
                lora_tok_b_.assign(nb, 0.f);
                std::memcpy(lora_tok_a_.data(), f.data(*ta), na * sizeof(float));
                std::memcpy(lora_tok_b_.data(), f.data(*tb), nb * sizeof(float));
                lora_tok_scale_ = scale;
                lora_tok_ = true;
                continue;
            }
            int il = -1;
            char rest[64] = {};
            if (std::sscanf(base.c_str(), "blk.%d.%63s", &il, rest) != 2 || il < 0 || il >= n_layer_ ||
                (std::strcmp(rest, "attn_output.weight") != 0 && std::strcmp(rest, "ffn_down.weight") != 0))
                throw std::runtime_error("unsupported LoRA target '" + base + "' (only attn_output, ffn_down and "
                                         "token_embd are supported)");
            if (ta->shape.size() != 2 || tb->shape.size() != 2 || ta->shape[0] != bt->shape[0] ||
                ta->shape[1] != 1 || tb->shape[0] != 1 || tb->shape[1] != bt->shape[1])
                throw std::runtime_error("LoRA shapes for '" + base + "' are " + shape_of(*ta) + " / " +
                                         shape_of(*tb) + ", expected rank-1 pair for " + shape_of(*bt));
            const size_t na = (size_t) ta->elements(), nb = (size_t) tb->elements();
            if (f.payload(*ta) != na * sizeof(float) || f.payload(*tb) != nb * sizeof(float))
                throw std::runtime_error("LoRA payload for '" + base + "' is short");
            Pending p;
            p.key = base;
            p.n_in = (int) na;
            p.n_out = (int) nb;
            p.scale = scale;
            p.a.resize(na);
            p.b.resize(nb);
            std::memcpy(p.a.data(), f.data(*ta), na * sizeof(float));
            std::memcpy(p.b.data(), f.data(*tb), nb * sizeof(float));
            pending.push_back(std::move(p));
        }
    } catch (const std::exception& e) {
        throw std::runtime_error(std::string("LoRA: ") + e.what());
    }
    if (pending.empty() && !lora_tok_)
        throw std::runtime_error("LoRA: no supported tensors in " + lf.path);
    size_t total = 0;
    for (const Pending& p : pending) total += p.a.size() + p.b.size();
    if (total > 0) {
        std::vector<float> host(total);
        size_t at = 0;
        for (const Pending& p : pending) {
            std::copy(p.a.begin(), p.a.end(), host.begin() + std::ptrdiff_t(at));
            at += p.a.size();
            std::copy(p.b.begin(), p.b.end(), host.begin() + std::ptrdiff_t(at));
            at += p.b.size();
        }
        float* dev = (float*) dmalloc(total * sizeof(float), "the LoRA adapter");
        ck(cudaMemcpy(dev, host.data(), total * sizeof(float), cudaMemcpyHostToDevice), "the LoRA adapter");
        at = 0;
        lora_.resize(pending.size());
        for (size_t i = 0; i < pending.size(); ++i) {
            LoraTarget& t = lora_[i];
            t.n_in = pending[i].n_in;
            t.n_out = pending[i].n_out;
            t.scale = pending[i].scale;
            t.a = dev + at;
            at += (size_t) t.n_in;
            t.b = dev + at;
            at += (size_t) t.n_out;
            lora_ids_[pending[i].key] = (int) i;
        }
    }
    std::fprintf(stderr, "strata-poly: LoRA adapter: %zu rank-1 matrices%s, scale %.3g\n", pending.size(),
                 lora_tok_ ? " + token_embd" : "", pending.empty() ? (lora_tok_ ? lora_tok_scale_ : 1.f) :
                                                                      pending[0].scale);
}

void Engine::attach_lora(Dev& w, int il, const char* name) {
    if (lora_ids_.empty()) return;
    const std::string key = "blk." + std::to_string(il) + "." + name;
    const auto it = lora_ids_.find(key);
    if (it == lora_ids_.end()) return;
    const LoraTarget& t = lora_[(size_t) it->second];
    if (w.n_in != t.n_in || w.n_out != t.n_out)
        throw std::runtime_error("LoRA " + key + ": matrix is [" + std::to_string(w.n_in) + ", " +
                                 std::to_string(w.n_out) + "], the adapter has [" + std::to_string(t.n_in) + ", " +
                                 std::to_string(t.n_out) + "]");
    w.lora = it->second;
}

void Engine::load(const Options& o) {
    opt_ = o;
    asked_reserve_mib_ = o.vram_reserve_mib;
    if (opt_.ctx_auto) {
        // The fit needs the architecture's KV geometry, which is made during this load; the address space is
        // reserved for the cap and plan_context() lowers the window before alloc().  Without VMM the attention
        // caches would be allocated whole for the cap first, so auto is not offered there.
        if (!opt_.vram_pool)
            throw std::runtime_error("--max-context auto needs --vram-pool: without VMM the attention caches are "
                                     "allocated whole before the fit is known");
        opt_.max_context = opt_.ctx_cap > 0 ? opt_.ctx_cap : 132768;
    }
    if (opt_.max_context < 16) throw std::runtime_error("the context must be at least 16 tokens");
    if (opt_.prompt_batch < 1 || opt_.prompt_batch > 4096)
        throw std::runtime_error("a prompt batch is 1 to 4096 tokens");
    if (opt_.stage_mib < 1) throw std::runtime_error("the staging buffer must be at least 1 MiB");
    if (opt_.stage_ahead < 0) throw std::runtime_error("the batch size to stage ahead from cannot be negative");
    if (opt_.expert_swaps < 0 || opt_.expert_swaps > 64)
        throw std::runtime_error("0 to 64 experts can be on their way into the cache at a time");
    if (opt_.window < 0 || opt_.window > 8)
        throw std::runtime_error("a window is 1 to 8 tokens, or 0 for the model's own");
    if (opt_.tail_skip < 0) throw std::runtime_error("--tail-skip (STRATA_ROUTE_TAIL_SKIP) cannot be negative");
    if (!(opt_.skip_weight >= 0.f && opt_.skip_weight < 1.f))
        throw std::runtime_error("--skip-weight is a share of a token's experts' weight: 0 (off) up to below 1");
    if (opt_.dump || std::min(opt_.prompt_batch, opt_.max_context) == 1) opt_.window = 1;
    const char* stream_stage = std::getenv("STRATA_POLY_STREAM_STAGE");
    const bool requested_stream_stage = stream_stage && std::atoi(stream_stage) == 1;
    stream_stage_ = requested_stream_stage && stage_copy_streaming_available();
    if (requested_stream_stage)
        std::fprintf(stderr, "strata-poly: STRATA_POLY_STREAM_STAGE: %s\n",
                     stream_stage_ ? "streaming CPU stores for expert staging" : "unsupported CPU build; stock copies");
    gg_ = std::make_unique<Shards>(opt_.model);
    if (!opt_.draft_model.empty() && opt_.draft && opt_.window != 1) dg_ = std::make_unique<Shards>(opt_.draft_model);
    load_geometry();
    load_cvec();
    load_lora();
    // DSpark/EAGLE: the tap layers.  A dflash draft file carries its own (eagle3.tap_layers - the
    // EAGLE-3 heads' low/mid/high spread); the main model's dspark_target_layer_ids serve the dspark
    // drafter.  The capture only runs when a draft file is there to consume the taps.  The draft
    // file's keys are read RAW (get, not meta_in): meta_in searches under the file's architecture
    // prefix, and this converter writes its keys unprefixed.
    if (dg_ && opt_.draft && opt_.window != 1) {
        if (const MetaValue* a = dg_->get("general.architecture");
            a && a->type == MetaType::STRING && a->s == "eagle3")
            draft_is_eagle3_ = true;
        if (const MetaValue* t = dg_->get("eagle3.tap_layers");
            t && t->type == MetaType::ARRAY && t->items.size() == 3) {
            // the ids are layer numbers as they are: SGLang's EAGLE3 capture takes the state before
            // layer id+1, which is layer id's output (sglang PR #33344: [val + 1 for val in ids])
            int shift = 0;
            if (const char* v = std::getenv("STRATA_EAGLE_TAP_SHIFT")) shift = std::max(0, std::atoi(v));
            for (int i = 0; i < 3; ++i)
                dspark_tap_layers_[(size_t) i] = std::max(0, (int) t->items[(size_t) i].u - shift);
            dspark_taps_n_ = 3;
        }
    }
    if (const MetaValue* taps = meta_in(*gg_, "dspark_target_layer_ids"))
        if (taps->type == MetaType::ARRAY && taps->items.size() == 3 && !opt_.draft_model.empty() &&
            opt_.draft && (opt_.window != 1 || eagle_taps_only()) && dspark_taps_n_ == 0) {
            for (int i = 0; i < 3; ++i) dspark_tap_layers_[(size_t) i] = (int) taps->items[(size_t) i].u;
            dspark_taps_n_ = 3;
        }
    // a dflash draft file is not the nextn block the probe looks for, but the Eagle3 drafter still
    // reads it - the file stays loaded for it
    if (draft_is_eagle3_) {
        eagle3_ = new Eagle3();
        eagle3_->load(*dg_);
    }
    // the model's own output collapse (the hc weights) loads here, not lazily: its first use lands in a
    // captured decode tail or a recorded layer graph, where the pool's cudaMalloc is rejected with
    // "operation not permitted when stream is capturing", and every request after it dies the same death.
    // The eagle gate above must not cover this: with --window 1 the eagle is absent and the weights are
    // still the model's own.
    eager_head_mix();
    if (block_ != dg_.get() && !draft_is_eagle3_ && !draft_is_dflash2_) dg_.reset();
    hi_ = end_ < 0 ? n_layer_ : end_;

    // STRATA_POLY_STAGED_TILES=8,16,32: a prompt batch's staged experts go to llama.cpp's MMQ in size classes, the
    // experts of up to 8 rows in one launch, up to 16 in the next, up to 32 in the next, the rest in the last.  One
    // launch takes its tile width from its largest expert, and a tile computes that many columns whatever rows
    // are in them: with the median staged expert at 15 rows, a 64-column tile is 43% full.  The numbers are
    // ascending row counts.  The results are one launch's to the bit, except where llama.cpp's MMQ uses stream-k
    // (Mmq::split_exact()), which adds a row's partial sums in an order set by the launch's tile count.
    if (const char* v = std::getenv("STRATA_POLY_STAGED_TILES"); v && *v) {
        std::vector<int> t;
        bool ok = true;
        for (const char* p = v; *p && ok;) {
            char* end = nullptr;
            const long x = std::strtol(p, &end, 10);
            ok = end != p && x > 0 && x < 100000 && (t.empty() || x > t.back()) && (*end == ',' || !*end) &&
                 (int) t.size() < kMaxStagedTiles - 1;
            t.push_back((int) x);
            p = *end ? end + 1 : end;
        }
        if (ok) {
            staged_tiles_ = t;
        } else {
            std::fprintf(stderr, "strata-poly: STRATA_POLY_STAGED_TILES=%s is not ascending row counts a comma apart: "
                                 "ignored\n", v);
        }
    }

    // STRATA_FREEZE_EXPERTS=1: an answer's experts are the cache's as it was at the request's first token.  The
    // split between the card's experts and the CPU's (moe()) decides a layer's sums to the last bit - the two
    // paths add in different orders - so a greedy answer is a function of the request alone only while the split
    // is.  A freeze holds it still from the request's first token to its last: the followers' uploads are still
    // made and still arrive, but their slots are claimed only between requests, where nothing reads the cache.
    // What it costs: an expert the answer keeps using but that arrived after its first token is computed on the
    // CPU instead (the cache holds it, but the split is the first token's).  What it buys: greedy answers that
    // repeat bit for bit, which is what a test, a benchmark of quality or a comparison with another engine needs.
    // STRATA_POLY_READ_FILL: the cache is filled from the prompt's own routing at the read's end and holds
    // while the answer is written - a deterministic warm start (the same prompt fills the same cache), where
    // follow() trades by the machine's pace.  The env only: an A/B knob, not an option yet.
    read_fill_ = std::getenv("STRATA_POLY_READ_FILL") != nullptr;
    if (read_fill_)
        std::fprintf(stderr, "strata-poly: the expert cache is filled from each request's own routing at its "
                             "read's end (STRATA_POLY_READ_FILL), and holds while the answer is written\n");
    // STRATA_POLY_PCIE_FRAC: the share of the experts the CPU would compute that the card copies over PCIe instead
    // and runs beside the CPU - the bus is idle during the CPU's phase (Basalt's pcie_frac).  Env only, 0 = off.
    if (const char* v = std::getenv("STRATA_POLY_PROMPT_SKIP")) skip_rows_ = std::atoi(v);
    if (const char* v = std::getenv("STRATA_POLY_PCIE_FRAC")) pcie_frac_ = (float) std::atof(v);
    if (pcie_frac_ > 0.f)
        std::fprintf(stderr, "strata-poly: %.0f%% of the CPU's experts go to the card over PCIe (STRATA_POLY_PCIE_FRAC)\n",
                     100.0 * (double) pcie_frac_);
    freeze_experts_ = freeze_experts_asked_ = std::getenv("STRATA_FREEZE_EXPERTS") != nullptr;
    if (freeze_experts_)
        std::fprintf(stderr, "strata-poly: the experts' split is frozen for the engine's whole run "
                             "(STRATA_FREEZE_EXPERTS): greedy answers are a function of the request alone, "
                             "and the only cache change after load is the serve VRAM resize\n");
    cudaStream_t st = nullptr;
    ck(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking), "cudaStreamCreate");
    st_ = st;
    for (void*& row : ev_row_) {
        cudaEvent_t ev = nullptr;
        ck(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), "cudaEventCreate");
        row = ev;
    }
    ev_ = ev_row_[0];
    {
        cudaEvent_t ev = nullptr;
        ck(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), "cudaEventCreate");   // STRATA_POLY_PCIE_FRAC
        ev_pcie_ = ev;
        cudaEvent_t free_ev = nullptr;
        ck(cudaEventCreateWithFlags(&free_ev, cudaEventDisableTiming), "cudaEventCreate");
        ev_pcie_free_ = free_ev;
        ck(cudaEventRecord(free_ev, cs(st_)), "pcie stage free");   // nothing holds the buffer yet
    }
    blas_ = blas_create(st_);
    // The card maps VRAM onto reserved addresses a piece at a time: the attention caches grow with the sequence,
    // and the expert cache has what a short one leaves (cover()).  With --kv-whole the attention caches are one
    // allocation each (kv_alloc()) and the expert cache still gives VRAM to other programs and takes it back
    // (mind_vram()): refilled in one allocation instead, it only ever got smaller.
    ck(cudaGetDevice(&device_), "cudaGetDevice");
    CUdevice dev = 0;
    int vmm = 0;
    if (cuDeviceGet(&dev, device_) == CUDA_SUCCESS &&
        cuDeviceGetAttribute(&vmm, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, dev) == CUDA_SUCCESS && vmm) {
        CUmemAllocationProp prop = {};
        prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        prop.location.id = device_;
        vmm_ = cuMemGetAllocationGranularity(&grain_, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM) == CUDA_SUCCESS &&
               grain_ > 0;
    }
    pool_on_ = opt_.vram_pool && vmm_ && opt_.kv_grow && !split_;
    if (opt_.vram_pool && !pool_on_)
        std::fprintf(stderr, "strata-poly: --vram-pool needs VMM, growing attention caches and one card: off\n");
    if (pool_on_) pg_ = up_to(size_t(2) << 20, grain_);

    // the token table stays in the file, a row a token, and embed() reads a row in whatever type it has
    const TensorInfo* te = gg_->find("token_embd.weight");
    const int64_t main_rows = vx_ ? main_vocab_ : n_vocab_;   // the sidecar's rows are not in this file
    const ggml_type_traits* tt = te ? ggml_get_type_traits((ggml_type) te->type) : nullptr;
    if (!te || te->shape.size() != 2 || (int64_t) te->shape[0] != n_embd_ || (int64_t) te->shape[1] != main_rows ||
        !tt || tt->blck_size <= 0 || n_embd_ % tt->blck_size != 0 || (te->type != kTypeF32 && !tt->to_float))
        throw std::runtime_error("token_embd.weight must be [" + std::to_string(n_embd_) + ", " +
                                 std::to_string(main_rows) + "] in a type ggml converts to floats, it is " +
                                 (te ? shape_of(*te) : "missing"));
    tok_row_ = gg_->payload(*te) / (size_t) main_rows;
    tok_type_ = te->type;
    tok_embd_ = gg_->data(*te);

    // the sidecar's rows must be the same types as the main tables': the token rows go through
    // embed()'s one dequant path, the output rows ride in the same VRAM matrix as the main's
    if (vx_) {
        const TensorInfo* et = vx_->find("token_embd_ext.weight");
        const TensorInfo* eo = vx_->find("output_ext.weight");
        if (et->type != tok_type_)
            throw std::runtime_error("the sidecar's token_embd_ext type differs from the main table's");
        if (!ggml_get_type_traits((ggml_type) eo->type)->to_float)
            throw std::runtime_error("the sidecar's output_ext type is not readable");
        vx_tok_row_ = vx_->payload(*et) / (size_t) vx_n_;
        vx_tok_ = vx_->data(*et);
        vx_out_row_ = vx_->payload(*eo) / (size_t) vx_n_;
        vx_out_ = vx_->data(*eo);
    }

    // twice: the first pass adds up the arena, the second fills it
    for (int pass = 0; pass < 2; ++pass) {
        const int n_all = n_layer_ + (block_layer_ ? 1 : 0);
        layers_.assign((size_t) n_all, Layer{});
        n_moe_ = 0;
        dense_at_ = 0;
        begin_pass();
        for (int il = 0; il < n_all; ++il)
            if (runs(il)) load_layer(il);
        if (hi_ == n_layer_) {
            const TensorInfo* norm = gg_->find("output_norm.weight");
            if (const Names* a = norm ? nullptr : tensor_alias("output_norm.weight"))
                for (const char* other : a->other)
                    if (other && !norm) norm = gg_->find(other);
            out_norm_ = upload(norm, "output_norm.weight", n_embd_, 1, kF32);
            // a file without an output matrix ties the output to the token table
            const TensorInfo* head = gg_->find("output.weight");
            if (vx_ && !head)
                throw std::runtime_error("vocab-ext needs an untied output.weight in the main file");
            output_ = vx_ ? upload_ext_mat(head, vx_->find("output_ext.weight"), "output.weight",
                                           n_embd_, n_vocab_, kAnyMat)
                          : upload(head ? head : gg_->find("token_embd.weight"), "output.weight", n_embd_, n_vocab_,
                                   kAnyMat);
        }
        if (draft_) load_drafter();
        if (pass == 0) {
            dense_bytes_ = dense_at_;
            dense_ = (uint8_t*) dmalloc(dense_bytes_ + 256, "the dense weights");
            zero_vram(dense_, dense_bytes_ + 256);   // between the tensors: kTail
        }
    }

    // Meta's DFlash-2 drafter for Muse-Glimmer: its own file, weights and rings beside the dense model.  Its
    // taps are the residual after five target layers, captured through dense_tap() and fed through context().
    if (draft_is_dflash2_) {
        if (!dynamic_cast<MuseGlimmer*>(this))
            throw std::runtime_error("the DFlash-2 drafter is supported for muse-glimmer models only");
        if (!opt_.layer_split.empty())
            throw std::runtime_error("the DFlash-2 drafter needs one card (no --layer-split)");
        const MetaValue* m = dg_ ? dg_->get("tokenizer.ggml.mask_token_id") : nullptr;
        if (!m || !m->is_num() || (int) m->u < 0 || (int) m->u >= n_vocab_)
            throw std::runtime_error("the DFlash-2 drafter's mask token is outside the vocabulary");
        std::vector<float> mask((size_t) n_embd_);
        embed((int32_t) m->u, mask.data());
        if (!output_.p) throw std::runtime_error("the DFlash-2 drafter needs the output head on this card");
        try {
            dflash2_ = new DFlash2();
            dflash2_->load(*dg_, output_.p, output_.type, output_.n_in, output_.n_out, mask.data(), n_vocab_,
                           opt_.batch + 1, st_);
        } catch (...) {
            delete dflash2_;
            dflash2_ = nullptr;
            throw;
        }
        const std::vector<int>& tl = dflash2_->tap_layers();
        if (tl.size() > 8) throw std::runtime_error("the DFlash-2 drafter has too many tap layers");
        for (int t : tl)
            if (t < 0 || t >= n_layer_)
                throw std::runtime_error("the DFlash-2 drafter taps a layer this model has not");
        dspark_taps_n_ = (int) tl.size();
        for (size_t i = 0; i < tl.size(); ++i) dspark_tap_layers_[i] = tl[i];
    }

    // A guess needs the recurrent layers' state as it was before it.  Where that is a copy in VRAM for every
    // guess of a window, a window is four tokens: the copies come out of what the experts would have.  A model
    // without such layers pays nothing for a longer one, and one whose layers leave the state after a few of a
    // window's tokens (snaps_spread()) no more than for four.  A repeat of the conversation can fill a window
    // of eight.  The layers are counted by now.
    if (opt_.window == 0) opt_.window = recurrent_floats() == 0 || snaps_spread() ? 8 : 4;
    opt_.window = std::min({opt_.window, opt_.prompt_batch, opt_.max_context});
    max_step_rows_ = std::max({opt_.window, opt_.batch + 1, opt_.batch >= 2 ? 2 * opt_.window : 0});
    alloc();
    if (!opt_.profile.empty()) read_profile(opt_.profile, (int) layers_.size(), n_expert_, prior_);
    fill_expert_cache();
    // The weights and the expert cache are written on st_ now (h2d(), zero_vram()): the load is not over until
    // those are done, so that everything after it - a read of what the cache holds, the first request's cover()
    // mapping the attention caches - finds what it expects.
    ck(cudaStreamSynchronize(cs(st_)), "the load");
    // A card of a split that has less free beside its layers than the reserve it keeps by default runs out of VRAM
    // in a later request, where one card alone can do nothing else.  It may be that another program held VRAM when
    // the split was made.  A larger reserve asked for (--vram-reserve-mib) only leaves the card without experts.
    if (split_ && !exp_) {
        size_t free_b = 0, total_b = 0;
        ck(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo");
        const int need = default_reserve_mib(total_b, ram_tight_);
        if (free_b <= (size_t(need) << 20))
            throw std::runtime_error("layers " + std::to_string(lo_) + " to " + std::to_string(hi_ - 1) + " leave " +
                                     std::to_string(free_b >> 20) + " MiB of VRAM free, less than the " +
                                     std::to_string(need) + " MiB the card needs beside them: give it fewer layers "
                                     "(--layer-split), or free VRAM another program holds");
    }
    // A card that holds every expert has VRAM to spare, and the attention caches take the whole context's rows
    // there now when they fit: VRAM left free is what another program takes, and the caches would then grow out of
    // the expert cache (cover()), which does not get it back when that program ends.  A piece of the expert cache
    // (kArenaPiece) is the margin, so that cover() cuts nothing.
    if (!kv_.empty() && all_cached()) {
        size_t more = 0;
        for (const Kv& k : kv_) more += k.reserved - k.mapped;
        for (const Seq& q : seqs_)
            for (const Kv& k : q.kv) more += k.reserved - k.mapped;
        if ((int64_t) ((more + kArenaPiece) >> 20) + reserve_mib_ <= vram_free_mib()) {
            for (int s = sequences() - 1; s >= 0; --s) {   // ends with the first one bound
                if (s != bound_) {
                    park_bound();
                    take_bound(s);
                }
                cover(opt_.max_context);
            }
        }
    }
    const int threads = opt_.threads > 0 ? opt_.threads : usable_cpus();
    mind_memory();
    std::vector<std::pair<const uint8_t*, size_t>> spans;   // the routed experts in the mapped files
    for (const Layer& L : layers_) {
        if (!L.moe) continue;
        spans.emplace_back(L.exp_gate, (size_t) n_expert_ * L.gu_stride);
        if (L.gu_stride == L.gu_bytes) spans.emplace_back(L.exp_up, (size_t) n_expert_ * L.gu_bytes);
        spans.emplace_back(L.exp_down, (size_t) n_expert_ * L.d_bytes);
    }
    if (!workers_) {   // a later card's engine has the first one's
        if (opt_.stay_near) {   // before any thread that reads the experts is started
            std::vector<std::string> files = gg_->paths();
            if (dg_) files.insert(files.end(), dg_->paths().begin(), dg_->paths().end());
            node_ = stay_near(spans, files, threads, node_share_);
        }
        workers_ = std::make_shared<Workers>(threads);
    }
    route_tmp_.assign((size_t) workers_->threads() * 2 * n_expert_, 0.f);
    start_swaps();
    reset();
    pin_experts();
    // nothing is read from the files when every expert is in VRAM.  The staging's guess-reader reads the next
    // layer by position, which warms the page cache for the CPU's experts beside settling the pool - the mapper's
    // whole-file pass would only fight it for the disk and wash itself out of a cache a third the file's size.
    if (!all_cached() && !spec_on_)
        mapper_ = std::thread([this, spans = std::move(spans)] { map_pages(spans, map_quit_); });
    else if (spec_on_)
        std::fprintf(stderr, "strata-poly: the mapping's warmer stays off: the staging's guess-reader warms the "
                             "page cache ahead of the layers the read routes to (STRATA_POLY_STAGE_SPEC)\n");
}

void Engine::load_drafter() {
    check_draft_block();
    auto part = [&](const char* n, int64_t a, int64_t b, Want w) {
        return upload(tensor(n_layer_, n), blk(n_layer_, n), a, b, w);
    };
    d_proj_ = part("nextn.eh_proj.weight", 2 * n_embd_, n_embd_, kAnyMat);
    d_enorm_ = part("nextn.enorm.weight", n_embd_, 1, kF32);
    d_hnorm_ = part("nextn.hnorm.weight", n_embd_, 1, kF32);
    // without a norm of its own, the block's output goes through the model's
    d_head_ = tensor(n_layer_, "nextn.shared_head_norm.weight")
                  ? part("nextn.shared_head_norm.weight", n_embd_, 1, kF32)
                  : out_norm_;
}

// Per-token buffers hold rows_ tokens, row after row.
void Engine::shared_scratch() {
    const size_t n = (size_t) rows_, e = n * n_embd_;
    const size_t ff = n * std::max({n_ff_, n_ff_shexp_, 2 * n_ff_exp_});
    // the draft block works in it too (draft_input()); read() keeps two calls' rows in it
    r_ = fbuf(std::max(streams(), draft_ ? 3 : 1) * (size_t) (read_rows_ > rows_ ? 2 : 1) * rows_ * n_embd_);
    cur_ = fbuf(e);
    xn_ = fbuf(e);
    ao_ = fbuf(e);
    fo_ = fbuf(e);
    g_ = fbuf(ff);   // a routed expert's gate and up rows come out of one launch, back to back
    u_ = fbuf(ff);
    h_ = fbuf(ff);
    d_ = fbuf((size_t) kSumRows * n_embd_);   // the routed experts of a few tokens, until they are added up
    rl_ = fbuf(n * n_expert_);
    logits_ = fbuf((size_t) n_vocab_);
    if (rows_ >= kStageRows && bf16_max_ > 0) wf_ = fbuf(bf16_max_);   // a BF16 matrix as floats, for lin()
    if (mmq_ && n_used_ > 0) {   // the routed experts' rows; a dense model's mmq_ has none
        const size_t rr = n * n_used_;
        gu_ = fbuf(rr * 2 * n_ff_exp_);
        hx_ = fbuf(rr * n_ff_exp_);
        dx_ = fbuf(rr * n_embd_);
    }
}

// The sequence's state, the caches and every buffer, once the weights are known.
void Engine::alloc() {
    // --dump-layers prints one token's stages
    rows_ = opt_.dump ? 1 : std::min(opt_.prompt_batch, opt_.max_context);
    const size_t most = std::min<size_t>(kReadBytes / ((size_t) streams() * n_embd_ * sizeof(float)), opt_.max_context);
    read_rows_ = rows_ < kStageRows ? rows_ : std::max(rows_, (int) most / rows_ * rows_);
    rec_n_ = recurrent_floats();
    state_n_ = rec_n_ + (draft_ ? (size_t) n_embd_ : 0);
    const size_t state_floats =
        state_n_ +
        (draft_ ? (size_t) rows_ * n_embd_ +
                      (size_t) (rows_ + 1) * n_embd_ * (size_t) std::max(0, draft_hidden_rows())
                : 0);
    state_ = (float*) dmalloc(state_floats * sizeof(float), "the recurrent state");
    if (draft_ || eagle3_) {
        hn_ = state_ + rec_n_;
        // the raw area exists only when the draft block does: the EAGLE-3 drafter is its own class and must
        // never be handed a pointer past an unallocated area (a write there corrupts the heap)
        hn_raw_ = draft_ && draft_hidden_rows() > 0 ? hn_ + n_embd_ + (size_t) rows_ * n_embd_ : nullptr;
        h_guess_ = (Likeliest*) hmalloc(sizeof(Likeliest), "pinned memory");   // likeliest() writes it
    }
    // window(): the state after tokens of it, for keep(), and every token's logits
    snap_places_ = snaps_spread() ? std::min(opt_.window - 1, kSnapPlaces) : opt_.window - 1;
    if (snap_places_ > 0)
        snap_ = (float*) dmalloc(size_t(snap_places_) * rec_n_ * sizeof(float), "the recurrent state");
    const size_t logit_rows = (size_t) max_step_rows_;   // window()'s, step()'s, step_spec()'s
    wlogits_ = (float*) dmalloc(logit_rows * n_vocab_ * sizeof(float), "scratch");
    h_wlogits_ = (float*) hmalloc(logit_rows * n_vocab_ * sizeof(float), "pinned memory");
    alloc_caches();
    cover(1);   // a short conversation's rows, before the expert cache is sized
    // --batch: the other sequences, each with a state and caches of its own (bind())
    seqs_.resize((size_t) opt_.batch + 1);
    for (int s = 1; s <= opt_.batch; ++s) {
        park_bound();
        bound_ = s;
        pos_ = kv_rows_ = kv_reach_ = 0;
        ahead_pos_ = -1;
        state_ = (float*) dmalloc(state_floats * sizeof(float), "the recurrent state");
        ck(cudaMemset(state_, 0, state_n_ * sizeof(float)), "the recurrent state");
        if (draft_) hn_ = state_ + rec_n_, hn_raw_ = draft_hidden_rows() > 0 ? hn_ + n_embd_ + (size_t) rows_ * n_embd_ : nullptr;
        alloc_caches();
        cover(1);
    }
    if (bound_ != 0) {
        park_bound();
        take_bound(0);
    }
    // The KV buffers exist now (alloc_caches() above, for every sequence), the weights and the scratch are
    // charged against the card: fit the window (Options::ctx_auto) and report the split before
    // fill_expert_cache() sizes the experts out of what is left.
    plan_context();

    // A prompt batch runs a layer's routed experts through MMQ when the card has a tile for each of their types
    // (batched()).  The model's layers: the draft block's experts never run a batch at a time.
    const size_t n = (size_t) rows_;
    bool tiles = false;
    size_t one_expert = 0;
    for (int il = 0; il < n_layer_; ++il) {
        Layer& L = layers_[(size_t) il];
        if (!L.moe) continue;
        L.mmq = opt_.gpu_experts && rows_ >= kStageRows && Mmq::fits((int) L.gu_type, 2 * n_ff_exp_, n_embd_) &&
                Mmq::fits((int) L.d_type, n_embd_, n_ff_exp_);
        tiles = tiles || L.mmq;
        one_expert = std::max(one_expert, 2 * L.gu_bytes + L.d_bytes);
    }
    if (tiles) mmq_ = std::make_unique<Mmq>();

    shared_scratch();   // the first pass only counts
    assign_scratch();
    scratch_ = (float*) dmalloc(scratch_at_ * sizeof(float), "scratch");
    scratch_at_ = 0;
    shared_scratch();
    assign_scratch();

    const int q_max = std::max({n_embd_, n_ff_, n_ff_exp_, n_ff_shexp_, widest(), 256});
    xq_ = dmalloc(n * kernels::native_q8_1_bytes(n_embd_), "scratch");
    q8_ = dmalloc(n * kernels::native_q8_1_bytes((q_max + 255) / 256 * 256), "scratch");
    // the interleaved copy of up to 8 columns' q8_1 for lin()'s small-batch kernels
    xil_ = dmalloc(kernels::native_q8_1_il_bytes((q_max + 255) / 256 * 256, 8), "scratch");
    // A dense model (no routed experts) has no expert tiles to make mmq_ for, but its prompt batch's dense
    // matrices take the same MMQ products a MoE model's dense matrices already do (lin() asks Mmq::fits for
    // each): the instance and the quantized rows' buffer (mqx_) are all it needs; the experts' buffers stay
    // unallocated.  Without it the whole prompt ran on native_mmvq's dp4a cores (a 30B dense model's prompt at
    // ~145 tokens/s on an RTX 4080 SUPER).
    if (!mmq_ && n_moe_ == 0 && rows_ >= kStageRows) {
        mmq_ = std::make_unique<Mmq>();
        mqx_ = dmalloc(Mmq::q8_bytes(rows_, q_max), "scratch");
        // A speculative batch step carries two DFlash windows (16 rows at --window 8): tensor-core MMQ reads
        // the dense weights once for them, where two native_mmvq passes of eight would read them twice.
        mmq_rows_ = 16;
    }

    h_r_ = (float*) hmalloc(n * streams() * n_embd_ * sizeof(float), "pinned memory");
    const size_t at_rows = (size_t) max_step_rows_;   // window()'s tokens, step()'s, step_spec()'s
    at_ = (long long*) dmalloc(at_rows * 2 * sizeof(long long), "scratch");
    h_at_ = (long long*) hmalloc(at_rows * 2 * sizeof(long long), "pinned memory");
    h_rl_ = (float*) hmalloc(n * n_expert_ * sizeof(float), "pinned memory");
    h_x_ = (float*) hmalloc(n * n_embd_ * sizeof(float), "pinned memory");
    h_cpu_ = (float*) hmalloc(n * n_embd_ * sizeof(float), "pinned memory");
    h_logits_ = (float*) hmalloc((size_t) n_vocab_ * sizeof(float), "pinned memory");

    // The RAM pool of the experts outside VRAM (--ram-experts-mib): a slot holds one expert whole, as wide
    // as the widest MoE layer's.  The host threads copy out of it in place of the mapping, whose pages the
    // page cache keeps only while nothing else wants the RAM.
    if (opt_.ram_experts_mib > 0) {
        size_t slot = 0;
        int moe = 0;
        for (const Layer& L : layers_)
            if (L.exp_gate && L.gu_bytes) {
                slot = std::max(slot, 2 * L.gu_bytes + L.d_bytes);
                ++moe;
            }
        if (slot > 0) {
            // the key space covers the draft block too: it is layers_[n_layer_], and its swaps climb the
            // same pool - a pool keyed by n_layer_ alone gave its index past the keys and served garbage.
            ram_pool_ = std::make_unique<RamPool>((size_t) opt_.ram_experts_mib << 20, slot, (int) layers_.size(),
                                                  n_expert_);
            std::fprintf(stderr, "strata-poly: the RAM expert pool holds %d experts of %.1f MiB (%d MoE layers)\n",
                         ram_pool_->slots(), (double) slot / (1024 * 1024), moe);
        }
        // STRATA_POLY_POOL_SELFTEST=1: every MoE layer, a sampled expert each - the mapping's bytes into the
        // pool, out again, byte compared.  The keys, the offsets and the sizes against the real model.
        if (std::getenv("STRATA_POLY_POOL_SELFTEST") && ram_pool_) {
            const size_t sb = ram_pool_->slot_bytes();
            uint8_t* ref = (uint8_t*) std::malloc(sb);
            uint8_t* got = (uint8_t*) std::malloc(sb);
            int checked = 0, bad = 0;
            if (ref && got)
                for (int il = 0; il < (int) layers_.size(); ++il) {
                    const Layer& L = layers_[(size_t) il];
                    if (!L.exp_gate || !L.gu_bytes) continue;
                    for (int e = 0; e < n_expert_; e += 29) {
                        std::memcpy(ref, L.exp_gate + (size_t) e * L.gu_stride, L.gu_bytes);
                        std::memcpy(ref + L.gu_bytes, L.exp_up + (size_t) e * L.gu_stride, L.gu_bytes);
                        std::memcpy(ref + 2 * L.gu_bytes, L.exp_down + (size_t) e * L.d_bytes, L.d_bytes);
                        ram_pool_->fill(il, e, ref, ref + 2 * L.gu_bytes, 2 * L.gu_bytes, L.d_bytes);
                        std::memset(got, 0xEE, sb);
                        if (!ram_pool_->copy_out(il, e, got, got + 2 * L.gu_bytes, 2 * L.gu_bytes, L.d_bytes,
                                                 "selftest"))
                            ++bad;
                        else if (std::memcmp(ref, got, 2 * L.gu_bytes + L.d_bytes) != 0)
                            ++bad;
                        ++checked;
                    }
                }
            std::fprintf(stderr, "strata-poly: pool selftest: %d experts checked, %d mismatches\n", checked, bad);
            std::free(ref), std::free(got);
        }
    }
    // The read-ahead of the next MoE layer's likeliest experts (--prefetch-k): it reads the guesses into the
    // pool, so it is nothing without one.
    if (opt_.prefetch_k > 0 && ram_pool_) {
        d_pf_ = dmalloc((size_t) 16 * n_expert_ * sizeof(float), "scratch");
        h_pf_ = (float*) hmalloc((size_t) 16 * n_expert_ * sizeof(float), "pinned memory");
        cudaEvent_t ev = nullptr;
        ck(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), "read ahead");
        ev_pf_ = ev;
        pf_scratch_ = std::malloc(ram_pool_->slot_bytes());
        if (pf_scratch_) pf_thread_ = std::thread([this] { pf_read(); });
    } else if (opt_.prefetch_k > 0) {
        std::fprintf(stderr, "strata-poly: --prefetch-k needs --ram-experts-mib; the read-ahead stays off\n");
    }
    start_spec();
    if (opt_.expert_mma) {
        const bool gu_ok = ExpertMma::fits(11, n_embd_), down_ok = ExpertMma::fits(11, n_ff_exp_);
        std::fprintf(stderr, "strata-poly: --expert-mma on (the card's tensor cores take the Q3_K products: "
                             "gate/up %s, down %s)\n",
                     gu_ok ? "yes" : "no", down_ok ? "yes" : "no");
    }
    route_used_ = n_used_;
    // The routed experts' buffers: none for a dense model, whose mmq_ (above) has only mqx_.
    if (mmq_ && n_moe_ > 0) {
        const size_t rr = n * n_used_,
                     tab = (3 * rr + 3 * (size_t) n_expert_ + 3 + kClasses * ((size_t) n_expert_ + 1) +
                            2 * kMaxStagedTiles * (2 * (size_t) n_expert_ + 2)) * sizeof(int32_t);
        mq_ = dmalloc(Mmq::q8_bytes((int64_t) rr, n_embd_), "scratch");
        mq2_ = dmalloc(Mmq::q8_bytes((int64_t) rr, n_ff_exp_), "scratch");
        mqx_ = dmalloc(Mmq::q8_bytes(rows_, q_max), "scratch");
        d_ids_ = (int32_t*) dmalloc(rr * sizeof(int32_t), "scratch");
        d_wts_ = (float*) dmalloc(rr * sizeof(float), "scratch");
        h_ids_ = (int32_t*) hmalloc(rr * sizeof(int32_t), "pinned memory");
        d_slots_ = (void**) dmalloc((size_t) n_layer_ * n_expert_ * sizeof(void*), "scratch");
        // The doorbell (STRATA_POLY_BELL=1, bells() architectures, one card): every MoE layer's experts must have
        // pick kernels on the card; STRATA_POLY_BELL=1 turns it on, anything else (and the default) leaves it off.
        {
            const char* bell_env = std::getenv("STRATA_POLY_BELL");
            bool bell = bells() && !split_ && bell_env && bell_env[0] == '1';
            size_t most = 0;
            for (int il = 0; il < n_layer_ && bell; ++il) {
                const Layer& L = layers_[(size_t) il];
                if (!L.moe) continue;
                bell = kernels::native_mmvq_ids_supported((int) L.gu_type) &&
                       kernels::native_mmvq_ids_supported((int) L.d_type);
                most = std::max(most, 2 * L.gu_bytes + L.d_bytes);
            }
            if (bell && most > 0) {
                h_bell_ = (ExpertBell*) hmalloc(sizeof(ExpertBell), "pinned memory");
                std::memset((void*) h_bell_, 0, sizeof(ExpertBell));
                d_bell_seq_ = (uint32_t*) dmalloc(2 * sizeof(uint32_t), "scratch");
                ck(cudaMemset(d_bell_seq_, 0, 2 * sizeof(uint32_t)), "the doorbell");
                h_bell_out_[0] = (float*) hmalloc((size_t) kBellRows * n_embd_ * sizeof(float), "pinned memory");
                h_bell_out_[1] = (float*) hmalloc((size_t) kBellRows * n_embd_ * sizeof(float), "pinned memory");
                for (int w = 0; w < kBellW; ++w) {
                    cudaEvent_t ev = nullptr;
                    ck(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), "cudaEventCreate");
                    ev_bw_[w] = ev;
                }
                d_zslots_ = (void**) dmalloc((size_t) n_layer_ * n_expert_ * sizeof(void*), "scratch");
                d_use_ = (int32_t*) dmalloc(layers_.size() * (size_t) n_expert_ * sizeof(int32_t), "scratch");
                h_ids_pick_ = (int32_t*) hmalloc((size_t) n_used_ * sizeof(int32_t), "pinned memory");
                ck(cudaMemset(d_use_, 0, layers_.size() * (size_t) n_expert_ * sizeof(int32_t)), "expert uses");
                most = (most + kTail + 4096) / 256 * 256;   // past an expert's bytes, as far as a slot's padding goes
                zero_slot_ = (uint8_t*) dmalloc(most, "scratch");
                ck(cudaMemset(zero_slot_, 0, most), "the doorbell");
                cudaEvent_t ev = nullptr;
                ck(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), "cudaEventCreate");
                ev_bell_ = ev;
                std::fprintf(stderr,
                             "strata-poly: the doorbell is on: a token's misses ring the host's workers\n");
            }
        }
        tab_ = (int32_t*) dmalloc(tab, "scratch");
        h_tab_ = (int32_t*) hmalloc(tab, "pinned memory");
        // The mmq launches cover row tiles padded to the round's widest expert, and the kernels read ids[i]
        // for the padding rows too: the table carries a tile of zeros past the ramp so those reads stay inside
        // the allocation (compute-sanitizer flagged them here; a padding row's product is dropped by its
        // expert's row count, so the zeros never reach dst).
        constexpr size_t kIotaPad = 256;
        iota_ = (int32_t*) dmalloc((rr + kIotaPad) * sizeof(int32_t), "scratch");
        std::vector<int32_t> ramp(rr + kIotaPad, 0);
        std::iota(ramp.begin(), ramp.begin() + rr, 0);
        ck(cudaMemcpy(iota_, ramp.data(), (rr + kIotaPad) * sizeof(int32_t), cudaMemcpyHostToDevice), "scratch");

        // One layer's experts pass through it at a time, so it never holds more than a layer has.  A model of
        // small experts has a few hundred MiB a layer, and the rest of the default would be VRAM that the
        // expert cache of a small card does without.
        stage_bytes_ = std::max(std::min((size_t) opt_.stage_mib << 20, (size_t) n_expert_ * one_expert), one_expert);
        chunk_bytes_ = std::max(kChunkBytes, one_expert);
        // With stage_read_mib the buffer's addresses are reserved for the larger size, and a read maps the rest.
        stage_narrow_ = stage_wide_ = stage_bytes_;
        if (vmm_ && !split_ && opt_.stage_read_mib > 0)
            stage_wide_ = std::max(stage_bytes_, std::min((size_t) opt_.stage_read_mib << 20,
                                                          (size_t) n_expert_ * one_expert));
        if (stage_wide_ > stage_narrow_) {
            vmm_reserve(stage_map_, stage_wide_ + 256 + kTail);
            // with the pool the buffer comes out of it, and out of the expert cache when the pool lacks the room
            if (pool_on_ && pool_claimed_ && exp_) {
                const size_t need = up_to(stage_narrow_ + 256 + kTail, pg_);
                if (need > vpool_bytes()) shrink_cache(need - vpool_bytes());
            }
            vmm_map(stage_map_, stage_narrow_ + 256 + kTail, SIZE_MAX, "the expert staging buffer");
            stage_ = (uint8_t*) stage_map_.base;
        } else {
            stage_ = (uint8_t*) dmalloc(stage_bytes_ + 256 + kTail, "the expert staging buffer");
        }
        // The second staging buffer takes its VRAM before the expert cache is sized, which does without it.  It
        // never grows: a round that is its turn is sized to the narrow staging, however wide a read has lent the
        // first one.
        if (opt_.stage2_mib > 0) {
            stage2_bytes_ = std::max((size_t) opt_.stage2_mib << 20, one_expert);
            stage2_ = (uint8_t*) dmalloc(stage2_bytes_ + 256 + kTail, "the second staging buffer");
        }
        for (int b = 0; b < 2; ++b) h_stage_[b] = (uint8_t*) hmalloc(chunk_bytes_, "pinned memory");
        for (void** e : {&ev_stage_[0], &ev_stage_[1], &ev_ahead_, &ev_free_, &ev_ahead2_, &ev_free2_}) {
            cudaEvent_t ev = nullptr;
            ck(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), "cudaEventCreate");
            *e = ev;
        }
        cudaStream_t up = nullptr;
        ck(cudaStreamCreateWithFlags(&up, cudaStreamNonBlocking), "cudaStreamCreate");
        up_ = up;
        ids_.resize(rr);
        first_.resize((size_t) n_expert_);

        for (void** e : {&ev_in_[0], &ev_in_[1], &ev_out_[0], &ev_out_[1], &ev_tail_}) {   // read()
            cudaEvent_t ev = nullptr;
            ck(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), "cudaEventCreate");
            *e = ev;
        }
        cudaStream_t rs = nullptr;
        ck(cudaStreamCreateWithFlags(&rs, cudaStreamNonBlocking), "cudaStreamCreate");
        rs_ = rs;
    }
    use_.assign(layers_.size() * n_expert_, 0);
    heat_.assign(layers_.size() * n_expert_, 0);
    warm_heat_.assign(layers_.size() * n_expert_, 0);
    tail_rank_.assign((size_t) n_expert_, 1 << 20);   // STRATA_POLY_TAIL_SKIP_ALL: the best place of each expert
    if (dspark_taps_n_) dspark_taps_ = (float*) dmalloc(rows_ * size_t(dspark_taps_n_) * n_embd_ * sizeof(float),
                                                        "the dspark taps");
    if (eagle3_) {
        eagle3_->begin(rows_, opt_.max_context, blas_);
        eagle_emb_ = (float*) hmalloc(n_embd_ * sizeof(float), "the eagle emb");
    }
    if (dflash2_) df2_emb_ = (float*) hmalloc(n_embd_ * sizeof(float), "the dflash2 emb");
    // STRATA_POLY_ROUTE_DUMP=<file>: moe()'s (layer, expert) stream goes there, uint16 codes behind an 8-byte
    // header, for pool_tune.py to replay the expert ladder over other pool sizes without the runs.  Here,
    // where layers_ and n_expert_ are final (alloc() runs after load_geometry()).
    if (const char* p = std::getenv("STRATA_POLY_ROUTE_DUMP"); p && *p) {
        if (std::FILE* f = std::fopen(p, "wb")) {
            route_dump_ = f;
            std::fwrite("PRTD", 1, 4, f);
            const uint16_t dims[2] = {(uint16_t) layers_.size(), (uint16_t) n_expert_};
            std::fwrite(dims, 2, 2, f);
            std::fflush(f);   // a hard stop must still leave a readable (chunk-truncated) dump
            std::fprintf(stderr, "strata-poly: STRATA_POLY_ROUTE_DUMP: moe()'s routing goes to %s\n", p);
        } else {
            std::fprintf(stderr, "strata-poly: STRATA_POLY_ROUTE_DUMP: cannot open %s\n", p);
        }
    }
}

void Engine::save_profile() const {
    if (opt_.profile.empty()) return;
    const std::string tmp = opt_.profile + ".tmp";
    // every card's engine counts its own layers' experts, and the last one's profile has the draft block's too
    const Engine* last = this;
    while (last->next_) last = last->next_.get();
    std::vector<int64_t> all = last->prior_;
    for (const Engine* e = this; e; e = e->next_.get()) {
        if (all.size() < e->use_.size()) all.resize(e->use_.size(), 0);
        for (size_t i = 0; i < e->use_.size(); ++i) all[i] += e->use_[i];
    }
    FILE* f = std::fopen(tmp.c_str(), "w");
    if (!f) throw std::runtime_error("cannot write " + tmp);
    for (size_t i = 0; i < all.size(); ++i) {
        const int64_t n = all[i];
        if (n > 0)
            std::fprintf(f, "%d %d %lld\n", (int) (i / (size_t) n_expert_), (int) (i % (size_t) n_expert_),
                         (long long) n);
    }
    const bool written = std::fclose(f) == 0;
    std::error_code ec;
    if (written) std::filesystem::rename(tmp, opt_.profile, ec);   // std::rename replaces no file on Windows
    if (!written || ec) throw std::runtime_error("cannot write " + opt_.profile);
}

void Engine::reset() {
    OnCard here(device_, split_);
    ck(cudaMemsetAsync(state_, 0, state_n_ * sizeof(float), cs(st_)), "reset");
    if (dflash2_) dflash2_->reset_slot(bound_, st_);
    pos_ = 0;
    ahead_pos_ = -1;
    if (next_) next_->reset();
}

// STRATA_FREEZE_EXPERTS: the freeze is for the engine's whole run, not one request — a greedy answer
// has to be a function of the request alone, and with a cache that changes between requests it is
// not.  The followers' uploads pile up in their slots (kSent) and are claimed by the one call below,
// which the operator's VRAM resize makes between requests; after it, unfreeze stays off and the
// cache is as the resize left it for every request after.
void Engine::unfreeze_experts() {
    freeze_experts_ = false;
    if (next_) next_->unfreeze_experts();
}

void Engine::refreeze_experts() {
    if (!freeze_experts_asked_) return;
    freeze_experts_ = true;
    if (next_) next_->refreeze_experts();
}

size_t Engine::card_state_bytes_all() const {
    return card_state_bytes() + (eagle3_ ? eagle3_->state_bytes() : 0);
}

size_t Engine::card_row_bytes_all() const {
    return card_row_bytes() + (eagle3_ ? eagle3_->row_bytes() : 0);
}

void Engine::save_state(uint8_t* dst) {
    OnCard here(device_, split_);
    ck(cudaStreamSynchronize(cs(st_)), "save state");
    for (int il = 0; il < (int) layers_.size(); ++il)
        if (runs(il)) save_layer(il, pos_, dst);
    save_last(dst);
    if (eagle3_) eagle3_->save_state(dst + card_state_bytes());     // the drafter rides with the sequence
    if (next_) next_->save_state(dst + card_state_bytes_all());
}

// What the state has that is no layer's: the model's output for the last token, which the draft block pairs the
// next one with.  It lies behind the layers' state.
void Engine::save_last(uint8_t* dst, bool async) {
    if (!draft_) return;
    if (async) {
        ck(cudaMemcpyAsync(dst + rec_n_ * sizeof(float), hn_, (size_t) n_embd_ * sizeof(float),
                           cudaMemcpyDeviceToHost, cs(st_)),
           "save state");
        return;
    }
    ck(cudaMemcpy(dst + rec_n_ * sizeof(float), hn_, (size_t) n_embd_ * sizeof(float), cudaMemcpyDeviceToHost),
       "save state");
}

// Pinned buffers for the states of a read's checkpoints, where the layers' copies go in the stream
// (save_layer_async()).  A copy into pageable memory returns only once the card has done the work queued before
// it - ours stopped at each layer of each checkpoint behind a stream sync outright - so the card waited at every
// checkpoint of every read.  The buffers are made between reads, as many as a read has had checkpoints:
// cudaMallocHost() of a few hundred MiB holds the card's calls up for hundreds of ms, and on a thread of its own
// it held the read's CUDA calls up as long.  They stay pinned, so one is made only while the RAM free holds the
// ones still to make, the checkpoints' own (pageable) states the next read fills, and two states more.
void Engine::mark_buffers() {
    const size_t bytes = card_state_bytes();
    if (h_mark_bytes_ < bytes) {   // the states grew: the buffers made for the smaller ones go
        for (uint8_t* p : h_marks_) {
            host_allocs_.erase(std::find(host_allocs_.begin(), host_allocs_.end(), (void*) p));
            ck(cudaFreeHost(p), "freeing a checkpoint's pinned buffer");
        }
        h_marks_.clear();
        h_mark_bytes_ = bytes;
    }
    if (h_marks_.size() >= marks_wanted_) return;
    OnCard here(device_, split_);
    while (h_marks_.size() < marks_wanted_ && ram_available() >= (2 * (marks_wanted_ - h_marks_.size()) + 2) * bytes) {
        void* p = nullptr;
        if (cudaMallocHost(&p, bytes) != cudaSuccess) {
            cudaGetLastError();
            break;
        }
        host_allocs_.push_back(p);
        h_marks_.push_back((uint8_t*) p);
    }
}

// Each checkpoint with a state gets a pinned buffer of stage_marks()'s, or null: it goes straight to its
// (pageable) state, as before the staging.  The most checkpoints one read has had since the load is what
// mark_buffers() makes buffers for.
std::vector<uint8_t*> Engine::stage_marks(const Mark* marks, int n_marks) {
    std::vector<uint8_t*> staged((size_t) n_marks, nullptr);
    const size_t bytes = card_state_bytes();
    if (h_mark_bytes_ < bytes) return staged;   // no buffers of this size yet
    size_t k = 0, with_state = 0;
    for (int m = 0; m < n_marks; ++m) {
        if (!marks[m].state) continue;
        ++with_state;
        if (k < h_marks_.size()) staged[(size_t) m] = h_marks_[k++];
    }
    if (k) {
        static bool said = false;
        if (!said) {
            said = true;
            std::fprintf(stderr, "strata-poly: a read's checkpoints stage through pinned buffers (%.0f MiB each; "
                                 "%zu of %zu this read)\n",
                         (double) bytes / (1 << 20), k, with_state);
        }
    }
    marks_wanted_ = std::max(marks_wanted_, with_state);
    return staged;
}

void Engine::load_state(const uint8_t* src, int64_t pos) {
    if (pos < 0 || pos > opt_.max_context) throw std::logic_error("load_state: the position is outside the context");
    OnCard here(device_, split_);
    ck(cudaStreamSynchronize(cs(st_)), "load state");
    ck(cudaMemcpy(state_, src, state_n_ * sizeof(float), cudaMemcpyHostToDevice), "load state");
    load_extra(src + state_n_ * sizeof(float), pos);
    if (eagle3_) eagle3_->load_state(src + card_state_bytes(), pos);
    if (dflash2_) dflash2_->reset_slot(bound_, st_);   // the rings are not part of the saved state: rebuild them from new context
    pos_ = pos;
    ahead_pos_ = -1;
    if (next_) next_->load_state(src + card_state_bytes_all(), pos);
}

void Engine::save_rows(int64_t first, int64_t n, uint8_t* dst) {
    OnCard here(device_, split_);
    save_card_rows(first, n, dst);
    if (eagle3_) eagle3_->save_rows(first, n, dst + (size_t) n * card_row_bytes());
    if (next_) next_->save_rows(first, n, dst + (size_t) n * card_row_bytes_all());
}

void Engine::load_rows(const uint8_t* src, int64_t from, int64_t count, int64_t first, int64_t n) {
    OnCard here(device_, split_);
    load_card_rows(src, from, count, first, n);
    if (eagle3_) eagle3_->load_rows(src + (size_t) count * card_row_bytes(), from, count, first, n);
    if (next_) next_->load_rows(src + (size_t) count * card_row_bytes_all(), from, count, first, n);
}

const Stats& Engine::stats() const {
    if (!next_) return stats_;
    all_stats_ = stats_;   // the tokens are counted once
    for (const Engine* e = next_.get(); e; e = e->next_.get()) {
        const Stats& s = e->stats_;
        all_stats_.gpu_experts += s.gpu_experts;
        all_stats_.cpu_experts += s.cpu_experts;
        all_stats_.batch_cached += s.batch_cached;
        all_stats_.batch_staged += s.batch_staged;
        all_stats_.swapped_experts += s.swapped_experts;
        all_stats_.tail_experts += s.tail_experts;
        all_stats_.cpu_ms += s.cpu_ms;
        all_stats_.route_wait_ms += s.route_wait_ms;
    }
    return all_stats_;
}

void Engine::embed(int32_t token, float* dst) const {
    // the tokens beyond main_vocab_ live in the sidecar, whose rows are the same type and length
    const bool ext = token >= main_vocab_ && vx_tok_;
    const uint8_t* base = ext ? vx_tok_ : tok_embd_;
    const size_t row = ext ? vx_tok_row_ : tok_row_;
    const int32_t id = ext ? (int32_t) (token - main_vocab_) : token;
    const uint8_t* r = base + (size_t) id * row;
    if (tok_type_ == kTypeF32) std::memcpy(dst, r, (size_t) n_embd_ * sizeof(float));
    else ggml_get_type_traits((ggml_type) tok_type_)->to_float(r, dst, n_embd_);
    if (lora_tok_ && token >= 0 && (size_t) token < lora_tok_a_.size()) {
        const float s = lora_tok_scale_ * lora_tok_a_[(size_t) token];
        const float* b = lora_tok_b_.data();
        for (int64_t j = 0; j < n_embd_; ++j) dst[j] += s * b[j];
    }
}

void Engine::images(const Image* im, int n) {
    for (int i = 0; i < n; ++i) {
        const Image& a = im[i];
        if (a.n < 1 || a.nx < 1 || a.n % a.nx != 0 || !a.rows || a.at < (i ? im[i - 1].at + im[i - 1].n : 0))
            throw std::logic_error("images: a picture's rows are not a grid, or the pictures are out of order");
    }
    images_.assign(im, im + n);
    ++images_set_;
    if (next_) next_->images(im, n);   // positions and masks depend on where the pictures are
}

const Image* Engine::image_at(int64_t row) const {
    for (const Image& im : images_)
        if (row >= im.at && row < im.at + im.n) return &im;
    return nullptr;
}

// What the model reads at a row of the sequence: a picture's row there, else the token's embedding.  True for a
// picture's row, which goes in as the encoder made it (llama.cpp scales token embeddings only).
bool Engine::input(int32_t token, int64_t row, float* dst) const {
    if (const Image* im = image_at(row)) {
        std::memcpy(dst, im->rows + (size_t) (row - im->at) * n_embd_, (size_t) n_embd_ * sizeof(float));
        return true;
    }
    if (token < 0 || token >= n_vocab_) throw std::runtime_error("a token id is outside the vocabulary");
    embed(token, dst);
    return false;
}

void Engine::dbg(const char* name, int il, const float* dev, int n) {
    if (!opt_.dump) return;
    std::vector<float> h((size_t) n);
    ck(cudaStreamSynchronize(cs(st_)), "dump");
    ck(cudaMemcpy(h.data(), dev, (size_t) n * sizeof(float), cudaMemcpyDeviceToHost), "dump");
    double sum = 0, abs = 0;
    for (float v : h) {
        sum += v;
        abs += std::fabs(v);
    }
    std::fprintf(stderr, "dump pos=%lld blk=%d %-8s n=%d sum=%.6f abs=%.6f first=%.6f %.6f %.6f\n", (long long) pos_,
                 il, name, n, sum, abs, h[0], h[1], h[2]);
}

// STRATA_POLY_LOGITS_TOP=<k>: the logits of the first k calls that want them print their top five, with the
// position and the sum.  The same request under two settings (a graph replayed, the launches direct) tells at
// which step the two part and by how much: a top id that differs with a hair between the values is a near tie,
// one that differs by a lot is another computation.
void Engine::logit_probe(int n) {
    static const int k = [] {
        const char* v = std::getenv("STRATA_POLY_LOGITS_TOP");
        return v ? std::atoi(v) : 0;
    }();
    static int calls = 0;
    if (k <= 0 || calls >= k || !h_logits_) return;
    ++calls;
    int best[5] = {-1, -1, -1, -1, -1};
    float bv[5] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY};
    double sum = 0;
    for (int i = 0; i < n_vocab_; ++i) {
        const float v = h_logits_[(size_t) i];
        sum += v;
        for (int j = 0; j < 5; ++j)
            if (v > bv[j]) {
                for (int t = 4; t > j; --t) bv[t] = bv[t - 1], best[t] = best[t - 1];
                bv[j] = v, best[j] = i;
                break;
            }
    }
    std::fprintf(stderr, "[logits] pos=%lld n=%d sum=%.6g", (long long) (pos_ + n - 1), n, sum);
    for (int j = 0; j < 5 && best[j] >= 0; ++j) std::fprintf(stderr, " | %d %.6g", best[j], bv[j]);
    std::fprintf(stderr, "\n");
}

void Engine::lin(const Dev& w, const float* x, float* y, int n, const void* xq, int rows_per_x) {
    lin_base(w, x, y, n, xq, rows_per_x);
    if (w.lora >= 0) apply_lora(w, x, y, n);
}

void Engine::apply_lora(const Dev& w, const float* x, float* y, int n) {
    if (w.lora < 0) return;
    const LoraTarget& t = lora_[(size_t) w.lora];
    lora_rank1_apply(x, t.a, t.b, y, n, w.n_in, w.n_out, t.scale, st_);
}

// y = w x for n tokens.  xq is x already in Q8_1, when the caller has it.  rows_per_x below n_out gives each group
// of rows its own input (see gemv_f32); only the float types take it.
void Engine::lin_base(const Dev& w, const float* x, float* y, int n, const void* xq, int rows_per_x) {
    if (w.type == kTypeF32 || w.type == kTypeBF16) {
        const int per = rows_per_x ? rows_per_x : w.n_out;
        const size_t count = (size_t) w.n_in * w.n_out;
        // A prompt batch: one matrix product.  The kernel below has a block for every output of every token,
        // and GLM 5.3 Flash's per-head projections are 32,768 outputs a token.
        if (n >= kStageRows && (w.type == kTypeF32 || (wf_ && count <= bf16_max_))) {
            const float* wf = fp(w);
            if (w.type == kTypeBF16) {
                bf16_to_f32((const uint16_t*) w.p, wf_, count, st_);
                wf = wf_;
            }
            return gemm_f32(blas_, wf, x, y, w.n_in, w.n_out, per, n);
        }
        if (w.type == kTypeF32) return gemv_f32(fp(w), x, y, w.n_in, w.n_out, per, n, st_);
        return gemv_bf16((const uint16_t*) w.p, x, y, w.n_in, w.n_out, per, n, st_);
    }
    // 1-8 tokens: native_mmvq_il's interleaved small-batch kernels, bitwise equal to native_mmvq's but hoisting
    // the weight dequantization over the columns (docs/MMVQ_IL_TABLE.md; 5-8 columns need STRATA_MMVQ_IL_WIDE=1).
    // xil_ is the one scratch copy the interleaved layout needs; each call rewrites it because xq may have been
    // rewritten since the last one.
    if (g_mmvq_il_ && n >= 1 && n <= 8 && xil_ && w.n_in % 256 == 0 &&
        kernels::native_mmvq_il_supported((int) w.type, n, w.n_out)) {
        if (!xq) {
            if (n >= 2) {
                kernels::native_quantize_q8_1_il(x, q8_, xil_, w.n_in, n, st_);
            } else {
                kernels::native_quantize_q8_1(x, q8_, w.n_in, 1, st_);
            }
            xq = q8_;
        } else if (n >= 2) {
            kernels::native_q8_1_interleave(xq, xil_, w.n_in, n, st_);
        }
        kernels::native_mmvq_il((int) w.type, w.p, xq, xil_, y, w.n_in, w.n_out, n, st_);
        return;
    }
    // a prompt batch: llama.cpp's matrix-matrix kernels read the weights once for all the tokens
    if (mmq_ && n >= mmq_rows_ && Mmq::fits((int) w.type, w.n_out, w.n_in)) {
        Mmq::quantize(x, nullptr, mqx_, (int) w.type, w.n_in, w.n_in, n, st_);
        return mmq_->mul(w.p, (int) w.type, w.n_out, w.n_in, 0, 1, mqx_, nullptr, nullptr, n, n, y, w.n_out, st_);
    }
    if (!xq) {
        // the tokens' blocks are back to back, so they quantize as one long vector
        kernels::native_quantize_q8_1(x, q8_, w.n_in * n, 1, st_);
        xq = q8_;
    }
    // a launch takes up to 8 tokens, and each comes out as it would alone
    const size_t token = kernels::native_q8_1_bytes(w.n_in);
    for (int at = 0; at < n; at += 8)
        kernels::native_mmvq((int) w.type, w.p, (const uint8_t*) xq + (size_t) at * token,
                             y + (size_t) at * w.n_out, w.n_in, w.n_out, std::min(8, n - at), st_);
}

void Engine::router_scores(const Layer& L, int n) { lin(L.gate_inp, xn_, rl_, n, xq_); }

bool Engine::batched(const Layer& L, int n) const { return mmq_ && L.mmq && n >= kStageRows; }

// The router's scores, and the copies of them and of the experts' input to the host.
void Engine::moe_router(const Layer& L, int n) {
    router_scores(L, n);
    copy2(rl_, h_rl_, n * n_expert_, xn_, h_x_, n * n_embd_, st_);
}

// The routed experts of tokens that come a few at a time.  moe_router() is on its way, with ev_ behind it.  True
// when experts were computed on the CPU: their sum waits in h_cpu_ for moe_add().  `first` is run once, by the
// thread that hands the cached experts to the card and ahead of them.
bool Engine::moe(Layer& L, int il, int n, const std::function<void()>* first) {
    // --resident-topk's cap lives in route(), and moe_rows may not run at all during an answer: moe() sets
    // the width itself.
    route_used_ = opt_.resident_topk > 0 && n <= 16 ? std::min(opt_.resident_topk, n_used_) : n_used_;
    const size_t e_row = (size_t) n_embd_;
    // The profile ([moe] with STRATA_POLY_STAGE2_DEBUG): this is the answer's path, one line per layer per
    // token.  moe_rows (a prompt batch) prints its own with card/copies; the fields here are wait (the router's
    // copy), host (the routing and the lists), cpu (the experts the CPU took), total (this call's wall time).
    static const bool dbg_ = std::getenv("STRATA_POLY_STAGE2_DEBUG") != nullptr;
    const Clock::time_point t_enter = Clock::now();
    Clock::time_point t0 = Clock::now();
    if (bell_) {   // the card may be stalled at an earlier layer's bell_add: its ring is answered from here, or
        for (;;) {   // this wait never ends (the end drain sits behind the layers this loop is inside of)
            const cudaError_t q = cudaEventQuery((cudaEvent_t) ev_);
            if (q == cudaSuccess) break;
            if (q != cudaErrorNotReady) ck(q, "router sync");
            bell_pump();
            _mm_pause();
        }
    } else {
        ck(cudaEventSynchronize((cudaEvent_t) ev_), "router sync");
    }
    const Clock::time_point t_wait_end = Clock::now();
    stats_.route_wait_ms += ms_since(t0);
    double route_host_ms = 0, cpu_ms = 0;
    int cached_all = 0, host_all = 0;

    const float limit = clamp_exp_[(size_t) il];
    const size_t xq_row = kernels::native_q8_1_bytes(n_embd_);
    bool any_host = false;
    // A window's tokens together: the CPU reads an expert that several of them chose once.
    for (int at = 0; at < n; at += kCpuRows) {
        const int m = std::min(kCpuRows, n - at);
        struct Cached {
            const uint8_t* slot;
            float w;
            int row;
            int32_t e;   ///< its expert: the rank-only tail skip decides on it, whichever list it is in
        };
        CpuExpert host[kCpuRows * kMaxUsed];
        Cached cached[kCpuRows * kMaxUsed];
        int32_t host_e[kCpuRows * kMaxUsed], host_k[kCpuRows * kMaxUsed];   // a host entry's expert and its place
        float host_rel[kCpuRows * kMaxUsed];   // and its weight's share of its token's experts' weight
        int n_host = 0, n_cached = 0;
        if (opt_.tail_skip_all && opt_.tail_skip > 0 && opt_.skip_weight <= 0.f)
            std::fill(tail_rank_.begin(), tail_rank_.end(), 1 << 20);   // the best place of each expert
        const Clock::time_point t_rt = Clock::now();
        for (int t = 0; t < m; ++t) {
            int ids[kMaxUsed];
            float w[kMaxUsed];
            route(il, h_rl_ + (size_t) (at + t) * n_expert_, tok_ ? tok_[at + t] : -1, ids, w, route_tmp_.data());
            float w_all = 0.f;
            for (int k = 0; k < n_used_; ++k) w_all += w[k];
            for (int k = 0; k < n_used_; ++k) {
                if (ids[k] < 0) continue;   // --resident-topk dropped this place of the token
                host_rel[n_host] = w_all > 0.f ? w[k] / w_all : 1.f;
                if (route_dump_) route_dump_put(il, ids[k]);
                const size_t e = (size_t) ids[k];
                if (opt_.tail_skip_all && e < tail_rank_.size() && (int32_t) k < tail_rank_[e]) tail_rank_[e] = k;
                ++use_[(size_t) il * n_expert_ + e];
                if (n_swap_ > 0) recent_[(size_t) il * n_expert_ + e] += 1.f;
                if (const uint8_t* s = L.slot[e]) {
                    cached[n_cached++] = {s, w[k], at + t, (int32_t) e};
                    continue;
                }
                host_e[n_host] = (int32_t) e;
                host_k[n_host] = k;
                host[n_host++] = {L.exp_gate + e * L.gu_stride, L.exp_up + e * L.gu_stride,
                                  L.exp_down + e * L.d_bytes, w[k], t};
            }
        }
        route_host_ms += ms_since(t_rt);
        // Strata's STRATA_ROUTE_TAIL_SKIP: an expert outside VRAM that every token here ranks at tail_skip or later
        // adds little to any of them, so it is not computed.  The others keep the weights the router gave them.
        // Options::skip_weight in place of the places: one whose weight is under that share of its token's experts'
        // weight, for every token here.  It keeps an expert the router weighs high at any place, and leaves out one it
        // weighs low at any place, so for the same change of the answers it leaves out more (docs/BACKENDS.md).
        if (opt_.tail_skip_all && opt_.tail_skip > 0 && opt_.skip_weight <= 0.f) {
            // Rank only (STRATA_POLY_TAIL_SKIP_ALL): a place the router put this far down is left out wherever
            // the expert lives.  Whether it is in VRAM decides the speed and not the answer - the same tokens lose
            // the same experts from run to run, and a cache that happened to hold one changes nothing.
            int kept = 0;
            for (int i = 0; i < n_host; ++i) {
                if (tail_rank_[(size_t) host_e[i]] >= opt_.tail_skip) {
                    ++stats_.tail_experts;
                    continue;
                }
                host_e[kept] = host_e[i];
                host_k[kept] = host_k[i];
                host_rel[kept] = host_rel[i];
                host[kept++] = host[i];
            }
            n_host = kept;
            kept = 0;
            for (int i = 0; i < n_cached; ++i) {
                if (tail_rank_[(size_t) cached[i].e] >= opt_.tail_skip) {
                    ++stats_.tail_experts;
                    continue;
                }
                cached[kept++] = cached[i];
            }
            n_cached = kept;
        } else if (opt_.skip_weight > 0.f) {
            int kept = 0;
            for (int i = 0; i < n_host; ++i) {
                bool low = true;
                for (int j = 0; j < n_host && low; ++j) low = host_e[j] != host_e[i] || host_rel[j] < opt_.skip_weight;
                if (low) {
                    ++stats_.tail_experts;
                    continue;
                }
                host_e[kept] = host_e[i];
                host_k[kept] = host_k[i];
                host_rel[kept] = host_rel[i];
                host[kept++] = host[i];
            }
            n_host = kept;
        } else if (opt_.tail_skip > 0) {
            int kept = 0;
            for (int i = 0; i < n_host; ++i) {
                bool low = true;
                for (int j = 0; j < n_host && low; ++j) low = host_e[j] != host_e[i] || host_k[j] >= opt_.tail_skip;
                if (low) {
                    ++stats_.tail_experts;
                    continue;
                }
                host_e[kept] = host_e[i];
                host_k[kept] = host_k[i];
                host_rel[kept] = host_rel[i];
                host[kept++] = host[i];
            }
            n_host = kept;
        }
        // STRATA_POLY_PCIE_FRAC: the first n_stage of the CPU's experts are copied into the staging buffer over
        // PCIe, and the card runs them while the CPU works on the rest - the bus is idle during that phase, and
        // the copy reads the same RAM the CPU would, so the two run at once (Basalt's pcie_frac).  A pinned layer
        // only: its experts are copied straight from the file view (a plain H2D), where an unpinned one would be
        // read on this thread and the copy would stop overlapping the CPU.
        int n_stage = 0;
        float stage_w[64] = {};
        if (pcie_frac_ > 0.f && n == 1 && n_host > 0) {
            const bool own = !layers_.empty() && layers_.data() <= &L && &L < layers_.data() + layers_.size();
            const bool pinned =
                own && pinned_layer_.size() == layers_.size() && pinned_layer_[(size_t) (&L - layers_.data())];
            if (pinned) {
                const int cap = (int) (stage_bytes_ / (2 * L.gu_bytes + L.d_bytes));
                n_stage = std::min({n_host, cap, 64, (int) std::lround(pcie_frac_ * (float) n_host)});
            }
            if (n_stage > 0) {
                int32_t sids[64];
                for (int i = 0; i < n_stage; ++i) {
                    sids[i] = host_e[i];
                    stage_w[i] = host[i].weight;
                }
                // The previous layer's card work may still read the buffer: its "done" rides on st_.
                ck(cudaStreamWaitEvent(cs(up_), (cudaEvent_t) ev_pcie_free_, 0), "pcie stage free");
                stage(L, sids, n_stage, up_, false, stage_);
                ck(cudaEventRecord((cudaEvent_t) ev_pcie_, cs(up_)), "pcie stage");
                for (int i = n_stage; i < n_host; ++i) host[i - n_stage] = host[i];
                n_host -= n_stage;
            }
        }
        stats_.gpu_experts += n_cached + n_stage;
        stats_.cpu_experts += n_host;
        // The launches cost this thread more than they cost the card, so each one less counts.  The cached experts
        // go kSlots at a time, a launch a stage for all of them: gate and up, the activation, its quantization,
        // down.  Then one launch adds up to kSumRows of them into their tokens' rows, in the order they came.  A
        // format without a kernel for several matrices gets the four launches an expert.
        // Nothing else goes to the stream until the CPU experts are done, so one of their threads hands these to
        // the card meanwhile: on this thread they held the CPU experts up.
        const std::function<void()> launch = [&] {
            if (split_) cudaSetDevice(device_);   // one of the experts' threads, which every card's engine shares
            if (first && at == 0) (*first)();
            const size_t ff = (size_t) n_ff_exp_, q8_row = kernels::native_q8_1_bytes(n_ff_exp_);
            // The PCIe share (STRATA_POLY_PCIE_FRAC): its bytes have to land before the card reads them.  One
            // expert at a time through row 0, the cached group's loops below reuse the same rows afterwards.
            if (n_stage > 0) {
                ck(cudaStreamWaitEvent(cs(st_), (cudaEvent_t) ev_pcie_, 0), "pcie stage");
                const size_t gu2 = 2 * L.gu_bytes, down_at = pad((size_t) n_stage * gu2);
                ScaledRows ss{};
                for (int j = 0; j < n_stage; ++j) {
                    kernels::native_mmvq((int) L.gu_type, stage_ + (size_t) j * gu2, (const uint8_t*) xq_, g_,
                                         n_embd_, 2 * n_ff_exp_, 1, st_);
                    if (gelu_) geglu_rows(g_, h_, n_ff_exp_, 1, st_);
                    else swiglu_clamp_rows(g_, h_, n_ff_exp_, 1, limit, st_);
                    kernels::native_quantize_q8_1(h_, q8_, n_ff_exp_, 1, st_);
                    kernels::native_mmvq((int) L.d_type, stage_ + down_at + (size_t) j * L.d_bytes,
                                         (const uint8_t*) q8_, d_, n_ff_exp_, n_embd_, 1, st_);
                    ss.x[0] = d_;
                    ss.acc[0] = fo_;
                    ss.w[0] = stage_w[j];
                    add_scaled(ss, 1, n_embd_, st_);
                }
                ck(cudaEventRecord((cudaEvent_t) ev_pcie_free_, cs(st_)), "pcie stage free");
            }
            const int per = rows_ >= kSlots ? kSlots : 1;   // the scratch holds rows_ experts' values
            ScaledRows sum{};
            for (int i0 = 0; i0 < n_cached; i0 += per) {
                const int m = std::min(per, n_cached - i0);
                kernels::MmvqSlots gate_up{}, down{};
                for (int j = 0; j < m; ++j) {
                    const Cached& c = cached[i0 + j];
                    gate_up.w[j] = c.slot;
                    gate_up.x[j] = (const uint8_t*) xq_ + (size_t) c.row * xq_row;
                    gate_up.y[j] = g_ + (size_t) j * 2 * ff;
                    down.w[j] = c.slot + 2 * L.gu_bytes;
                    down.x[j] = (const uint8_t*) q8_ + (size_t) j * q8_row;
                    down.y[j] = d_ + (size_t) ((i0 + j) % kSumRows) * e_row;
                }
                const bool one = m > 1 && kernels::native_mmvq_slots((int) L.gu_type, gate_up, m, n_embd_,
                                                                      2 * n_ff_exp_, st_);
                for (int j = 0; j < m && !one; ++j)
                    kernels::native_mmvq((int) L.gu_type, gate_up.w[j], gate_up.x[j], gate_up.y[j], n_embd_,
                                         2 * n_ff_exp_, 1, st_);
                if (gelu_) geglu_rows(g_, h_, n_ff_exp_, m, st_);
                else swiglu_clamp_rows(g_, h_, n_ff_exp_, m, limit, st_);
                kernels::native_quantize_q8_1(h_, q8_, n_ff_exp_, m, st_);
                if (!(m > 1 && kernels::native_mmvq_slots((int) L.d_type, down, m, n_ff_exp_, n_embd_, st_)))
                    for (int j = 0; j < m; ++j)
                        kernels::native_mmvq((int) L.d_type, down.w[j], down.x[j], down.y[j], n_ff_exp_, n_embd_, 1,
                                             st_);
                for (int j = 0; j < m; ++j) {
                    const Cached& c = cached[i0 + j];
                    const int k = (i0 + j) % kSumRows;
                    sum.x[k] = down.y[j];
                    sum.acc[k] = fo_ + (size_t) c.row * e_row;
                    sum.w[k] = c.w;
                    if (k == kSumRows - 1 || i0 + j == n_cached - 1) add_scaled(sum, k + 1, n_embd_, st_);
                }
            }
        };

        // The next layer's router wait is what makes h_cpu_ free to write again.
        float* cpu = h_cpu_ + (size_t) at * e_row;
        cached_all += n_cached;
        host_all += n_host;
        if (n_host == 0) {
            launch();
            std::fill(cpu, cpu + (size_t) m * e_row, 0.f);
            continue;
        }
        any_host = true;
        t0 = Clock::now();
        cpu_experts(*workers_, host, n_host, m, (int) L.gu_type, (int) L.d_type, n_embd_, n_ff_exp_,
                    h_x_ + (size_t) at * e_row, limit, gelu_, cpu, opt_.cpu_tiled != 0,
                    n_cached > 0 || (first && at == 0) ? &launch : nullptr);
        const double cm = ms_since(t0);
        cpu_ms += cm;
        stats_.cpu_ms += cm;
    }
    if (dbg_) {
        const double wait = std::chrono::duration<double, std::milli>(t_wait_end - t_enter).count();
        // Two decimals: a layer's numbers are often under a millisecond, and %.0f quantized every line to 0 or 1,
        // which made a 43-line sum meaningless (the first profile's 36.9 ms/token was such an artefact).
        std::fprintf(stderr,
                     "[moe] il=%d n=%d route %.2f ms (wait %.2f, host %.2f), cpu %.2f ms, total %.2f ms, "
                     "cached %d, host_experts %d\n",
                     il, n, wait + route_host_ms, wait, route_host_ms, cpu_ms, ms_since(t_enter), cached_all,
                     host_all);
    }
    return any_host;
}

// The CPU's experts of n tokens into the routed experts' sum.
void Engine::moe_add(int n) { axpy(h_cpu_, 1.f, fo_, n * n_embd_, true, st_); }

// With every routed expert in VRAM, a few tokens' experts are routed on the card and found there by its picks
// (moe_card()), so a layer never waits for the host.  The cache's slots go to the card again when they changed.
bool Engine::card_moe(int n) {
    if (!(all_cached() || bell_) || !d_slots_ || n * n_used_ > kSumRows || opt_.dump) {
        if (bell_) {   // the doorbell was armed but the card path declined: say which gate, once.  The call the
            static bool said = false;   // live run hits first is a window's, not a token's - n == 1 kept it silent
            if (!said) {
                said = true;
                std::fprintf(stderr,
                             "strata-poly: the doorbell: card_moe declined (all_cached %d, d_slots_ %p, rows %d of "
                             "kSumRows %d, dump %d)\n",
                             (int) all_cached(), (void*) d_slots_, n * n_used_, kSumRows, (int) opt_.dump);
            }
        }
        return false;
    }
    bool same = !h_slots_.empty();
    for (int il = lo_; il < hi_ && same; ++il) {
        const Layer& L = layers_[(size_t) il];
        for (int e = 0; e < n_expert_ && same && L.moe; ++e)
            same = h_slots_[(size_t) il * n_expert_ + e] == L.slot[(size_t) e];
    }
    if (!same) {
        h_slots_.assign((size_t) n_layer_ * n_expert_, nullptr);
        for (int il = lo_; il < hi_; ++il)
            if (layers_[(size_t) il].moe)
                std::copy(layers_[(size_t) il].slot.begin(), layers_[(size_t) il].slot.end(),
                          h_slots_.begin() + (ptrdiff_t) il * n_expert_);
        ck(cudaMemcpy(d_slots_, h_slots_.data(), h_slots_.size() * sizeof(void*), cudaMemcpyHostToDevice),
           "expert slots");
        if (d_zslots_) {   // the doorbell's table: a miss reads the expert of zeros
            std::vector<void*> z(h_slots_);
            for (void*& p : z)
                if (!p) p = zero_slot_;
            ck(cudaMemcpy(d_zslots_, z.data(), z.size() * sizeof(void*), cudaMemcpyHostToDevice), "expert slots");
        }
    }
    return true;
}

// moe()'s launches for a few tokens whose experts are all in VRAM, with the card's picks for the host's: routed on
// the card, an expert's slot read from d_slots_ by its pick.  False, with nothing launched: this layer is routed
// on the host, or its formats have no kernel for picks on the card.
bool Engine::moe_card(Layer& L, int il, int n) {
    if (L.card == 0) return false;
    const auto refused = [&](const char* what) {   // the doorbell's first ring refused: say why, once
        if (bell_ && n == 1) {
            static bool said = false;
            if (!said) {
                said = true;
                std::fprintf(stderr,
                             "strata-poly: the doorbell: %s refused at layer %d (gu %d d %d supported %d/%d)\n",
                             what, il, (int) L.gu_type, (int) L.d_type,
                             (int) kernels::native_mmvq_ids_supported((int) L.gu_type),
                             (int) kernels::native_mmvq_ids_supported((int) L.d_type));
            }
        }
    };
    if (!kernels::native_mmvq_ids_supported((int) L.gu_type) || !kernels::native_mmvq_ids_supported((int) L.d_type)) {
        refused("pick kernels");
        L.card = 0;
        return false;
    }
    L.card = 1;
    const int rr = n * n_used_;
    const void* const* table = d_slots_ + (size_t) il * n_expert_;
    const bool rings = bell_;
    if (rings) {   // the doorbell: the call's misses to the host, a pick's place under --tail-skip's
        // The routing: a hash layer's ids come from the file's by-token tables (the tokens are on the host: no
        // router wait, the weights are gathered on the card), the others route on the card from the scores.
        if (!route_token_card(il, tok_ ? tok_[0] : -1, h_ids_pick_, d_ids_, d_wts_, st_) &&
            !route_card(il, n, d_ids_, d_wts_)) {
            refused("route_card");
            L.card = 0;
            return false;
        }
        count_picks(d_ids_, rr, n_expert_, d_use_ + (size_t) il * n_expert_, st_);
        bell_ring(table, d_ids_, d_wts_, n_expert_, n_used_, opt_.tail_skip > 0 ? opt_.tail_skip : n_used_, il, xn_,
                  h_x_, n_embd_ * n, h_bell_, d_bell_seq_, st_);
        table = d_zslots_ + (size_t) il * n_expert_;
    } else if (!route_card(il, n, d_ids_, d_wts_)) {   // the non-bell path routes as it did
        refused("route_card");
        L.card = 0;
        return false;
    }
    const kernels::MmvqIds gate_up{table, d_ids_, 0, xq_, kernels::native_q8_1_bytes(n_embd_), n_used_, g_,
                                   2 * (size_t) n_ff_exp_};
    kernels::native_mmvq_ids((int) L.gu_type, gate_up, rr, n_embd_, 2 * n_ff_exp_, st_);
    if (gelu_) geglu_rows(g_, h_, n_ff_exp_, rr, st_);
    else swiglu_clamp_rows(g_, h_, n_ff_exp_, rr, clamp_exp_[(size_t) il], st_);
    kernels::native_quantize_q8_1(h_, q8_, n_ff_exp_ * rr, 1, st_);   // the rows back to back, as one vector
    const kernels::MmvqIds down{table, d_ids_, 2 * L.gu_bytes, q8_, kernels::native_q8_1_bytes(n_ff_exp_), 1, d_,
                                (size_t) n_embd_};
    kernels::native_mmvq_ids((int) L.d_type, down, rr, n_ff_exp_, n_embd_, st_);
    moe_sum(d_, d_wts_, fo_, n_embd_, n_used_, n, st_);
    if (rings) bell_add(h_bell_, d_bell_seq_, h_cpu_, fo_, n_embd_, st_);
    return true;
}

bool Engine::bell_on(int n) const {
    return n >= 1 && n <= 16 && h_bell_ && !all_cached() && !split_ && !opt_.dump && !opt_.tail_skip_all;
}

// The doorbell's host side, after a call's launches: each ring is a layer's experts that the card lacks, computed by
// the workers as moe() computes its CPU experts (the call's input in h_x_, their sum into one of the two bell
// buffers) and answered, until the card is past the call's last launch.  The recorded path serves here once, the
// card and the host running the token together; a graph-less run's layer sites take bell_pump() instead.
void Engine::bell_serve() {
    ck(cudaEventRecord((cudaEvent_t) ev_bell_, cs(st_)), "the doorbell");
    Clock::time_point moved = Clock::now();
    for (unsigned spins = 0;; ++spins) {
        const uint32_t r = h_bell_->ring;
        if (r != bell_seen_) {
            std::atomic_thread_fence(std::memory_order_acquire);
            bell_seen_ = r;
            const Clock::time_point t_job = Clock::now();
            try {
                bell_job(r);
            } catch (...) {
                bell_unwind();   // the card's waits end; what it adds is spoiled, and the call throws
                throw;
            }
            bell_ms_ += ms_since(t_job);
            std::atomic_thread_fence(std::memory_order_release);
            h_bell_->ack = r;
            moved = Clock::now();
            continue;
        }
        const cudaError_t q = cudaEventQuery((cudaEvent_t) ev_bell_);
        if (q == cudaSuccess) return;
        if (q != cudaErrorNotReady) ck(q, "the doorbell");
        if (spins % 4096 == 0 && Clock::now() - moved > std::chrono::seconds(60)) {
            bell_unwind();
            throw std::runtime_error("the doorbell: no ring and no end from the card in 60 s");
        }
        _mm_pause();
    }
}

// The card's waits on the bell end at once (abort): what it adds is spoiled.  Then the bell as the card left it.
void Engine::bell_unwind() {
    h_bell_->abort = 1;
    cudaStreamSynchronize(cs(st_));
    h_bell_->abort = 0;
    bell_seen_ = h_bell_->ring;
}

// The pump: every ring that is pending, answered, and back - no wait for the card, so the layer loop runs ahead and
// queues the next layers while the card's waits are answered from further along (a ring this call never sees is the
// end drain's: bell_serve() after the layers).  A ring's data stays the host's until the card's next bell_ring():
// the stream runs in order, so bell_add(ring) finishes before ring+1 exists, and one buffer each of two is enough.
void Engine::bell_pump() {
    for (;;) {
        const uint32_t r = h_bell_->ring;
        if (r == bell_seen_) return;
        std::atomic_thread_fence(std::memory_order_acquire);
        bell_seen_ = r;
        const Clock::time_point t_job = Clock::now();
        try {
            bell_job(r);
        } catch (...) {
            bell_unwind();
            throw;
        }
        bell_ms_ += ms_since(t_job);
        std::atomic_thread_fence(std::memory_order_release);
        h_bell_->ack = r;
    }
}

// The run-ahead's bound.  The host queues layer `il` only once the card is past layer `il` - kBellW (its mark's
// event fired), pumping while it waits: a ring the layer's own pump missed (the card had not posted it yet) is
// answered here, within kBellW layers, and the launch queue never fills behind a spinning bell_add.  The mark of
// layer `il` - kBellW sits in the slot layer `il` records into, and the wait runs before that record.
void Engine::bell_watermark(int il) {
    const int slot = ((il - kBellW) % kBellW + kBellW) % kBellW;
    for (;;) {
        const cudaError_t q = cudaEventQuery((cudaEvent_t) ev_bw_[slot]);
        if (q == cudaSuccess) return;   // an event never recorded is complete: the first kBellW layers pass free
        if (q != cudaErrorNotReady) ck(q, "the doorbell's watermark");
        bell_pump();
        _mm_pause();
    }
}

// One ring: a call's misses, computed as moe() computes its CPU experts (the call's rows in h_x_, their sums into
// this ring's bell buffer at each pick's row), the weights the card routed with.
void Engine::bell_job(uint32_t seq) {
    const int il = h_bell_->layer, n = std::min<int>(h_bell_->n, kBellJobs);
    const Layer& L = layers_[(size_t) il];
    CpuExpert host[kBellJobs];
    int rows = 0;
    for (int j = 0; j < n; ++j) {
        const size_t e = (size_t) h_bell_->e[j];
        const int row = h_bell_->row[j];
        rows = std::max(rows, row + 1);
        host[j] = {L.exp_gate + e * L.gu_stride, L.exp_up + e * L.gu_stride, L.exp_down + e * L.d_bytes,
                   h_bell_->w[j], row};
    }
    float* out = h_bell_out_[seq & 1];   // the card's block reads the buffer bell->buf names after the ack
    h_bell_->rows = rows;                // bell_add adds these rows only; the rest of the call has no misses
    h_bell_->buf = (uint32_t) (seq & 1);
    cpu_experts(*workers_, host, n, rows, (int) L.gu_type, (int) L.d_type, n_embd_, n_ff_exp_, h_x_,
                clamp_exp_[(size_t) il], gelu_, out, opt_.cpu_tiled != 0, nullptr);
    stats_.cpu_experts += n;
    stats_.gpu_experts -= n;   // the caller counted every pick of the call as the card's
}

// m experts into the staging buffer: gate and up of each back to back from the start, the downs after them.
// They come out of the file by position (a read of each whole region) where that is asked, and through the
// mapped file besides.  The two pinned buffers take turns, so the workers fill one while the other uploads.
// `alone`: stagers_ fill them, while the workers compute experts.
void Engine::stage(const Layer& L, const int32_t* experts, int m, void* stream, bool alone, uint8_t* buf) {
    staged_il_ = -1;   // whatever the buffer held
    if (!buf) buf = stage_;
    const size_t gu2 = 2 * L.gu_bytes, down_at = pad((size_t) m * gu2);
    // a layer of layers_ (not a draft block's) whose experts are registered: straight from the file view, a run of
    // experts in a row as one copy, and no pinned buffer between
    const bool own = !layers_.empty() && std::less_equal<const Layer*>()(layers_.data(), &L) &&
                     std::less<const Layer*>()(&L, layers_.data() + layers_.size());
    if (own && pinned_layer_.size() == layers_.size() && pinned_layer_[(size_t) (&L - layers_.data())]) {
        const cudaStream_t s = cs(stream);
        const bool fused = L.exp_up == L.exp_gate + L.gu_bytes && L.gu_stride == gu2;
        for (int j = 0; j < m;) {
            int k = j + 1;
            while (k < m && experts[k] == experts[k - 1] + 1) ++k;
            const size_t e = (size_t) experts[j], n = (size_t) (k - j);
            if (fused) {
                ck(cudaMemcpyAsync(buf + (size_t) j * gu2, L.exp_gate + e * L.gu_stride, n * gu2,
                                   cudaMemcpyHostToDevice, s), "expert staging");
            } else {
                for (size_t q = 0; q < n; ++q) {
                    ck(cudaMemcpyAsync(buf + (size_t) (j + q) * gu2, L.exp_gate + (e + q) * L.gu_stride,
                                       L.gu_bytes, cudaMemcpyHostToDevice, s), "expert staging");
                    ck(cudaMemcpyAsync(buf + (size_t) (j + q) * gu2 + L.gu_bytes, L.exp_up + (e + q) * L.gu_stride,
                                       L.gu_bytes, cudaMemcpyHostToDevice, s), "expert staging");
                }
            }
            ck(cudaMemcpyAsync(buf + down_at + (size_t) j * L.d_bytes, L.exp_down + e * L.d_bytes, n * L.d_bytes,
                               cudaMemcpyHostToDevice, s), "expert staging");
            j = k;
        }
        ck(cudaMemsetAsync(buf + down_at + (size_t) m * L.d_bytes, 0, kTail, s), "expert staging");
        (void) alone;
        return;
    }
    const int per = (int) (chunk_bytes_ / (gu2 + L.d_bytes));
    // --ram-experts-mib: the pool serves the staging (a hit's two copies and a miss's fill never race each
    // other: a task takes an expert whole).  A miss reads by position (pread) instead of memcpy through the
    // mapping - a steady channel the page cache's state does not bend (the saw-tooth the dmon kept showing).
    // The spec-reader pre-settles the next layer's experts into the pool, so most reads are pool hits.
    const bool pooled = ram_pool_ && own && g_pool_stage_;
    const bool by_file = L.gu_file != nullptr;   // positioned reads for pool misses (and the no-pool path)
    const int pool_il = own ? (int) (&L - layers_.data()) : -1;
    // A task of the pool must not throw - a worker takes no exception out of it - so the first read that fails
    // is kept and thrown on the engine's thread, where the batch's caller sees it, once every task is done.
    std::exception_ptr read_err = nullptr;
    std::atomic<bool> err_taken{false};
    for (int j0 = 0; j0 < m; j0 += per) {
        const size_t c = (size_t) std::min(per, m - j0);
        stage_turn_ ^= 1;
        uint8_t* h = h_stage_[stage_turn_];
        const cudaEvent_t left = (cudaEvent_t) ev_stage_[stage_turn_];
        ck(cudaEventSynchronize(left), "expert staging");
        const auto put = [&](void* dst, const void* src, size_t bytes) {
            if (stream_stage_) stage_copy_streaming(dst, src, bytes);
            else std::memcpy(dst, src, bytes);
        };
        const auto copy = [&](int i) {
            const size_t j = (size_t) i / 3, e = (size_t) experts[(size_t) j0 + j];
            try {
                if (i % 3 == 0) {
                    if (by_file) L.gu_file->read(L.gu_at + e * L.gu_stride, h + j * gu2, L.gu_bytes);
                    else put(h + j * gu2, L.exp_gate + e * L.gu_stride, L.gu_bytes);
                } else if (i % 3 == 1) {
                    if (by_file) L.up_file->read(L.up_at + e * L.gu_stride, h + j * gu2 + L.gu_bytes, L.gu_bytes);
                    else put(h + j * gu2 + L.gu_bytes, L.exp_up + e * L.gu_stride, L.gu_bytes);
                } else {
                    if (by_file) L.d_file->read(L.d_at + e * L.d_bytes, h + c * gu2 + j * L.d_bytes, L.d_bytes);
                    else put(h + c * gu2 + j * L.d_bytes, L.exp_down + e * L.d_bytes, L.d_bytes);
                }
            } catch (...) {
                if (!err_taken.exchange(true)) read_err = std::current_exception();
            }
        };
        const auto copy_pooled = [&](int i) {
            const size_t j = (size_t) i, e = (size_t) experts[(size_t) j0 + j];
            try {
                uint8_t* gu_dst = h + j * gu2, * d_dst = h + c * gu2 + j * L.d_bytes;
                if (ram_pool_->copy_out(pool_il, (int) e, gu_dst, d_dst, gu2, L.d_bytes)) return;
                // pool miss: positioned reads (a steady channel) instead of memcpy through the mapping's
                // faults; the read warms the page cache for the CPU's experts that read beside it
                if (by_file) {
                    L.gu_file->read(L.gu_at + e * L.gu_stride, gu_dst, L.gu_bytes);
                    L.up_file->read(L.up_at + e * L.gu_stride, gu_dst + L.gu_bytes, L.gu_bytes);
                    L.d_file->read(L.d_at + e * L.d_bytes, d_dst, L.d_bytes);
                } else {
                    std::memcpy(gu_dst, L.exp_gate + e * L.gu_stride, L.gu_bytes);
                    std::memcpy(gu_dst + L.gu_bytes, L.exp_up + e * L.gu_stride, L.gu_bytes);
                    std::memcpy(d_dst, L.exp_down + e * L.d_bytes, L.d_bytes);
                }
                ram_pool_->fill(pool_il, (int) e, gu_dst, d_dst, gu2, L.d_bytes);
            } catch (...) {
                if (!err_taken.exchange(true)) read_err = std::current_exception();
            }
        };
        if (pooled) (alone ? *stagers_ : *workers_).run((int) c, copy_pooled);
        else (alone ? *stagers_ : *workers_).run((int) (3 * c), copy);
        if (read_err) std::rethrow_exception(read_err);
        ck(cudaMemcpyAsync(buf + (size_t) j0 * gu2, h, c * gu2, cudaMemcpyHostToDevice, cs(stream)),
           "expert staging");
        ck(cudaMemcpyAsync(buf + down_at + (size_t) j0 * L.d_bytes, h + c * gu2, c * L.d_bytes,
                           cudaMemcpyHostToDevice, cs(stream)),
           "expert staging");
        ck(cudaEventRecord(left, cs(stream)), "expert staging");
    }
    ck(cudaMemsetAsync(buf + down_at + (size_t) m * L.d_bytes, 0, kTail, cs(stream)), "expert staging");
}

// The guess-reader's loop (--prefetch-k): the engine guesses the next MoE layer's routing at the end of the
// layer before it - the lin and the copy run on the card's stream, under the next layer's attention - and this
// thread waits for the guess to land, then reads the likeliest experts the VRAM cache and the pool do not hold
// from the mapping into the pool.  Reading the mapping is the point: its pages fault in now, beside the card's
// work, instead of a round later inside the staging.
void Engine::pf_read() {
    cudaSetDevice(device_);
    const size_t ne = (size_t) n_expert_;
    std::unique_lock<std::mutex> lk(pf_m_);
    for (;;) {
        pf_cv_.wait(lk, [&] { return pf_req_ || pf_quit_; });
        if (pf_quit_) return;
        const int j = pf_j_, n = std::min(pf_n_, 16);
        pf_req_ = false;
        pf_busy_ = true;
        lk.unlock();
        // a throw out of a std::thread ends the process: the sync's error leaves this round's guess unread
        try {
            const Layer& L = layers_[(size_t) j];
            const int k = std::min(opt_.prefetch_k, 16);
            int32_t top[16][16];
            int have[16];
            for (int r = 0; r < n; ++r) {
                const float* g = (const float*) h_pf_ + (size_t) r * ne;
                int got = 0;
                float best[16];
                for (int e = 0; e < n_expert_; ++e) {
                    const float s = g[e];
                    if (got == k && s <= best[k - 1]) continue;
                    int at = got < k ? got++ : k - 1;
                    for (; at > 0 && best[at - 1] < s; --at) best[at] = best[at - 1], top[r][at] = top[r][at - 1];
                    best[at] = s;
                    top[r][at] = e;
                }
                have[r] = got;
            }
            uint8_t* gu = (uint8_t*) pf_scratch_, * down = gu + 2 * L.gu_bytes;
            for (int q = 0; q < k; ++q)
                for (int r = 0; r < n; ++r) {
                    if (q >= have[r]) continue;
                    const size_t e = (size_t) top[r][q];
                    if (L.slot[e] || ram_pool_->holds(j, (int) e)) continue;
                    std::memcpy(gu, L.exp_gate + e * L.gu_stride, L.gu_bytes);
                    std::memcpy(gu + L.gu_bytes, L.exp_up + e * L.gu_stride, L.gu_bytes);
                    std::memcpy(down, L.exp_down + e * L.d_bytes, L.d_bytes);
                    ram_pool_->fill(j, (int) e, gu, down, 2 * L.gu_bytes, L.d_bytes);
                }
        } catch (const std::exception&) {
        }
        lk.lock();
        pf_busy_ = false;
    }
}

// The staging's own guess-reader: a prompt batch's layer hands this thread the
// experts it routed to, the most used first, and the thread settles the ones the cache and the pool lack into
// the pool while the card takes the layer's batches.  The next layer's staging then reads its experts out of
// RAM at memcpy speed instead of faulting them in beside the card's work - the load's bursts and holes
// straighten, the reads' disk bytes move off the card's critical path.
// On whenever --ram-experts-mib is on (the pool is the carrier); STRATA_POLY_STAGE_SPEC=<M> overrides the
// candidate count (default 256).
void Engine::start_spec() {
    if (!ram_pool_) return;
    // 64 and not the whole layer: the settles take 17-51 experts a layer, and every candidate above what the
    // pool keeps is a pread whose page-cache churn evicts what the routed reads were going to take - the A/B
    // gave 64 the prefill 10 s faster and 32 GiB of the SSD less than 256.
    spec_m_ = 64;
    if (const char* v = std::getenv("STRATA_POLY_STAGE_SPEC"); v && *v) {
        const int m = std::atoi(v);
        if (m >= 0 && m <= n_expert_) spec_m_ = m;
    }
    spec_on_ = true;
    if (spec_m_ <= 0) return;   // STRATA_POLY_STAGE_SPEC=0: the guess-reader off - no thread, no scratch, and the
                               // next staging reads its own experts as without the pool
    spec_scratch_ = std::malloc(ram_pool_->slot_bytes());
    if (!spec_scratch_) return;
    spec_thread_ = std::thread([this] { spec_loop(); });
    std::fprintf(stderr, "strata-poly: the staging's guess-reader: a layer's top %d routed experts settle into "
                         "the pool while the card takes its batches\n", spec_m_);
}

// The hand-off: the NEXT MoE layer's whole non-cached set, settled under that layer's own keys while the card
// takes the current one's batches - the pool holds two layers at once, so the next staging reads its experts
// out of RAM at memcpy speed instead of faulting them in.  (The first cut filled this layer's keys, which the
// staging had already settled reactively: settled 0 of 220 said it clearly.)  A cap below the layer's expert
// count keeps only the current routing's most used - the neighbours' experts correlate.
void Engine::stage_spec(int il) {
    if (!spec_on_ || spec_m_ <= 0) return;   // spec_m_ <= 0: the guess-reader is off (STRATA_POLY_STAGE_SPEC=0)
    int next = il + 1;
    while (next < (int) layers_.size() && !layers_[(size_t) next].moe) ++next;
    if (next >= (int) layers_.size()) return;   // nothing follows
    if (all_cached()) return;
    if (pinned_layer_.size() == layers_.size() && pinned_layer_[(size_t) next]) return;   // registered RAM: the
    const Layer& Ln = layers_[(size_t) next];                                            // staging takes no pool
    spec_cand_.clear();
    for (int e = 0; e < n_expert_; ++e)
        if (!Ln.slot[(size_t) e]) spec_cand_.push_back(e);
    std::stable_sort(spec_cand_.begin(), spec_cand_.end(), [&](int32_t a, int32_t b) {
        return count_[(size_t) a] > count_[(size_t) b];
    });
    if ((int) spec_cand_.size() > spec_m_) spec_cand_.resize((size_t) spec_m_);
    if (spec_cand_.empty()) return;
    {
        std::lock_guard<std::mutex> l(spec_mx_);
        spec_il_ = next;
        spec_experts_ = spec_cand_;
        spec_req_ = true;
    }
    spec_cv_.notify_one();
}

// The thread's loop: one hand-off a layer, the pool's LRU takes what the cache misses, the mapping's pages
// fault in beside the card's batches instead of inside the next staging's round.
void Engine::spec_loop() {
    cudaSetDevice(device_);
    static const bool debug = std::getenv("STRATA_POLY_STAGE2_DEBUG") != nullptr;
    std::unique_lock<std::mutex> lk(spec_mx_);
    for (;;) {
        spec_cv_.wait(lk, [&] { return spec_quit_ || spec_req_; });
        if (spec_quit_) return;
        spec_req_ = false;
        const int il = spec_il_;
        const int asked = (int) spec_experts_.size();
        std::vector<int32_t> list;
        list.swap(spec_experts_);
        lk.unlock();
        const Layer& L = layers_[(size_t) il];
        const size_t gu2 = 2 * L.gu_bytes;
        const bool by_file = L.gu_file != nullptr;   // positioned reads, ~10x the mapping's fault rate: the
        int64_t filled = 0, held = 0;                // guess's bytes must land before the next layer stages
        for (int32_t e : list) {
            if (L.slot[(size_t) e] || ram_pool_->holds(il, e)) {
                ++held;
                continue;
            }
            uint8_t* gu = (uint8_t*) spec_scratch_, * down = gu + gu2;
            try {
                if (by_file) {
                    L.gu_file->read(L.gu_at + (size_t) e * L.gu_stride, gu, L.gu_bytes);
                    L.up_file->read(L.up_at + (size_t) e * L.gu_stride, gu + L.gu_bytes, L.gu_bytes);
                    L.d_file->read(L.d_at + (size_t) e * L.d_bytes, down, L.d_bytes);
                } else {
                    std::memcpy(gu, L.exp_gate + (size_t) e * L.gu_stride, L.gu_bytes);
                    std::memcpy(gu + L.gu_bytes, L.exp_up + (size_t) e * L.gu_stride, L.gu_bytes);
                    std::memcpy(down, L.exp_down + (size_t) e * L.d_bytes, L.d_bytes);
                }
            } catch (const std::exception&) {
                continue;   // a read that fails loses this expert, not the engine
            }
            ram_pool_->fill(il, e, gu, down, gu2, L.d_bytes);
            ++filled;
        }
        spec_filled_.fetch_add(filled, std::memory_order_relaxed);
        if (debug)
            std::fprintf(stderr, "[stage-spec] layer %d: settled %lld of %d candidates (held %lld)\n", il,
                         (long long) filled, asked, (long long) held);
        lk.lock();
    }
}

// of the experts it routes to.  The rows are sorted by expert, the experts of the VRAM cache first; the other
// experts pass through the staging buffer, as many at a time as it holds.  A full batch starts the copy of
// L.ahead before it knows the routing, on a stream of its own, so the upload runs under the layer's attention.
// A call that copies only the experts it routes to leaves a share of them to the CPU, which computes them while
// the others are copied: the share that had the two take about as long (Options::cpu_share).
// A MoE layer for a prompt batch: the experts on the GPU, by llama.cpp's MMQ.  A row is a token and one
// of the experts it routes to.  The rows are sorted by expert, the experts of the VRAM cache first; the other
// experts pass through the staging buffer, as many at a time as it holds.  A full batch starts the copy of
// L.ahead before it knows the routing, on a stream of its own, so the upload runs under the layer's attention.
// A call that copies only the experts it routes to leaves a share of them to the CPU, which computes them while
// the others are copied: the share that had the two take about as long (Options::cpu_share).
void Engine::moe_rows(Layer& L, int il, int n) {
    // debug/bisect knobs for the second staging buffer: SERIAL waits both buffers' last read before an
    // upload (the overlap off, the rotation on), DEBUG prints every round's upload/read to stderr
    static const bool s2_serial_ = std::getenv("STRATA_POLY_STAGE2_SERIAL") != nullptr;
    static const bool s2_debug_ = std::getenv("STRATA_POLY_STAGE2_DEBUG") != nullptr;
    const int rr = n * n_used_;
    const size_t cap = (size_t) rows_ * n_used_;
    const bool ahead = opt_.stage_ahead > 0 && (n >= opt_.stage_ahead || shared_ahead_);
    // A prompt batch takes no expert for the CPU.  Its copies are prefetched a layer ahead, so a share would
    // compete with them for the bus and the cache rather than overlap them, and the batched CPU path itself is
    // unsafe on many rows: forced to 8% of the experts on a 4096-row call it cut an illegal memory access in
    // read(), and where it did run the prefill was 3% slower.  Decode keeps its share: there the CPU has the
    // copy to work beside.
    const bool spare = !ahead && opt_.cpu_share != 0 && !all_cached();
    // The layer's tables.  tok and place: a row's token, and its place among that token's experts.  bounds: each
    // expert's first row.  rel: the same for the experts of a staging round, counted from the round's first row.
    // w: the weight of each place.
    int32_t* tok = h_tab_;
    int32_t* place = tok + cap;
    int32_t* bounds = place + cap;
    int32_t* rel = bounds + n_expert_ + 1;
    float* w = (float*) (rel + 2 * n_expert_ + 2);
    int32_t* cb = (int32_t*) (w + cap);   // per class: the cached experts' first rows, in the order of the slots
    // STRATA_POLY_STAGED_TILES: per size class and round, the staged experts' first rows (tb), and the same counted
    // from the round's first row (tb + n_tile * tile_row)
    int32_t* tb = cb + kClasses * ((size_t) n_expert_ + 1);
    router_scores(L, n);
    // Routed on the card, a batch hands the host its picks: the host took longer to route a batch of 1,024 tokens
    // than the card took for its experts.
    const bool on_card = route_card(il, n, d_ids_, d_wts_);
    if (on_card) {
        copy2(d_ids_, h_ids_, rr, d_wts_, w, rr, st_);
        if (spare) copy2(xn_, h_x_, n * n_embd_, nullptr, nullptr, 0, st_);
    } else if (spare) {
        copy2(rl_, h_rl_, n * n_expert_, xn_, h_x_, n * n_embd_, st_);
    } else {
        ck(cudaMemcpyAsync(h_rl_, rl_, (size_t) n * n_expert_ * sizeof(float), cudaMemcpyDeviceToHost, cs(st_)),
           "router");
    }
    ck(cudaEventRecord((cudaEvent_t) ev_, cs(st_)), "router");

    moe_shared(L, il, n);

    // read() takes a layer's calls one after the other, so the buffer may hold this layer's experts from the
    // call before (staged_).  The ones copied ahead do not depend on the routing and are this call's too.  A
    // later round is this call's only if it routes to the same experts, and waiting to see means nothing is
    // copied ahead meanwhile.  That pays when the card gets to the routing in under half the time the copy
    // ahead takes: most of that copy then holds the card up.
    //
    // A small call on its own copies only the experts it routes to.  With another launch's experts the batched
    // kernels would split its sums another way, so it cannot take what a call before it left.  In a read of
    // several calls it copies ahead as the others do, and the copy is theirs too.
    if (ahead) plan_ahead(L, il);
    const int n_ahead = ahead ? (int) L.ahead.size() : 0;
    // Under a freeze the staging decisions are the measured times', and those are the machine's, not the
    // request's: a frozen answer takes the staging as it finds it, which is what the first token saw.
    const bool mine = ahead && staged_il_ == il &&
                      (staged_ == L.ahead || (freeze_experts_ ? true : 2 * route_ms_ < ahead_ms_));
    const bool early = n_ahead > 0 && !mine;
    if (early) {
        const Clock::time_point t = Clock::now();
        // the buffer is free once the layer before has read it
        ck(cudaStreamWaitEvent(cs(up_), (cudaEvent_t) ev_free_, 0), "expert staging");
        stage(L, L.ahead.data(), n_ahead, up_);
        ck(cudaEventRecord((cudaEvent_t) ev_ahead_, cs(up_)), "expert staging");
        if (!freeze_experts_) {   // the measured times are the machine's, not the request's: keep them out of a freeze
            ahead_ms_ = ms_since(t);
            // out already: how long before is not known until a call waits for it
            route_ms_ = cudaEventQuery((cudaEvent_t) ev_) == cudaSuccess ? 0 : ahead_ms_;
        }
    }

    const Clock::time_point t0 = Clock::now();
    ck(cudaEventSynchronize((cudaEvent_t) ev_), "router sync");
    // The audit ([moe] with STRATA_POLY_STAGE2_DEBUG): how much of `route` a call spends waiting for the
    // router's copy and how much is the host's own bookkeeping (counts, the spare and slot lists, the bounds).
    const Clock::time_point t_after_wait = Clock::now();
    if (ahead && !early && !freeze_experts_) route_ms_ = ms_since(t0);
    stats_.route_wait_ms += ms_since(t0);

    const size_t cb_row = (size_t) n_expert_ + 1;
    const int32_t* d_tok = tab_;
    const int32_t* d_place = d_tok + cap;
    const int32_t* d_bounds = d_place + cap;
    const int32_t* d_rel = d_bounds + n_expert_ + 1;
    const float* d_w = (const float*) (d_rel + 2 * n_expert_ + 2);
    const int32_t* d_cb = (const int32_t*) (d_w + cap);
    const int32_t* d_tb = d_cb + kClasses * cb_row;

    // A token's routing is a softmax over every expert and a search for the largest few.  On one thread it was
    // 0.9 s of the 2.4 s a 7,709-token prompt took with 40 layers of 256 experts, so the host's threads take a
    // stretch of tokens each.
    const int parts = on_card ? 0 : std::min(workers_->threads(), (n + kStageRows - 1) / kStageRows);
    if (on_card) std::copy(h_ids_, h_ids_ + rr, ids_.begin());
    if (parts > 0) workers_->run(parts, [&](int p) {
        float* tmp = route_tmp_.data() + (size_t) p * 2 * n_expert_;
        const int end = (int) ((int64_t) n * (p + 1) / parts);
        for (int t = (int) ((int64_t) n * p / parts); t < end; ++t)
            route(il, h_rl_ + (size_t) t * n_expert_, tok_ ? tok_[t] : -1, ids_.data() + (size_t) t * n_used_,
                  w + (size_t) t * n_used_, tmp);
    });
    const Clock::time_point t_route_end = Clock::now();
    count_.assign((size_t) n_expert_, 0);
    for (int i = 0; i < rr; ++i) {
        // the route dump rides here: both of moe_rows' routing branches (the card's picks and the host's) have
        // their picks in ids_ by now, and moe()'s hook covers the decode calls its own way
        if (route_dump_) route_dump_put(il, ids_[(size_t) i]);
        ++count_[(size_t) ids_[(size_t) i]];
        ++use_[(size_t) il * n_expert_ + (size_t) ids_[(size_t) i]];
        // a read's routing also counts as heat (no decay: a prompt is finite), for the staging's order while it
        // runs (plan_ahead) and for the cache at its end (Engine::read folds it into recent_)
        if (in_read_ && (opt_.read_heat != 0 || read_fill_) && !heat_.empty())
            ++heat_[(size_t) il * n_expert_ + (size_t) ids_[(size_t) i]];
        // the answer's first windows route like the read's tail: the accumulator keeps the current call's
        // routes alone, the layer index dropping (the read's next call began) clearing it
        if (in_read_ && !warm_heat_.empty()) {
            if (il < warm_last_il_) std::fill(warm_heat_.begin(), warm_heat_.end(), 0);
            warm_last_il_ = il;
            ++warm_heat_[(size_t) il * n_expert_ + (size_t) ids_[(size_t) i]];
        }
    }
    // STRATA_POLY_STAGE_SPEC: this layer's routing is the next one's likeliest (the neighbours' experts
    // correlate), and the pool is filled with it while the card takes this layer's batches.
    stage_spec(il);
    // The CPU computes some of the routed experts outside VRAM while the others are copied: the ones the fewest
    // tokens chose, whose copy costs as much as any other's and which cost the CPU about as much as their tokens.
    int n_spare = 0, n_cpu = 0;
    const int size = std::clamp((int) std::bit_width((unsigned) n) - 6, 0, 4);   // which of share_
    on_cpu_.assign((size_t) n_expert_, 0);
    if (spare) {
        spare_.clear();
        for (int e = 0; e < n_expert_; ++e)
            if (count_[(size_t) e] > 0 && !L.slot[(size_t) e]) spare_.push_back(e);
        std::stable_sort(spare_.begin(), spare_.end(),
                         [&](int32_t a, int32_t b) { return count_[(size_t) a] < count_[(size_t) b]; });
        n_spare = (int) spare_.size();
        // below 1: at 1 the staging has no expert to copy and its rounds come out empty (main.cpp refuses it too,
        // a defensive clamp keeps a config that slipped through from taking the engine down)
        const double s = opt_.cpu_share > 0 ? std::min(opt_.cpu_share, 0.95f) : share_[size];
        n_cpu = (int) std::lround(s * n_spare);
        for (int j = 0; j < n_cpu; ++j) on_cpu_[(size_t) spare_[(size_t) j]] = 1;
    }
    // The cached experts that have rows, class after class and a class's in the order of the slots (chan_ has
    // every cached expert in that order); the experts already on their way; then the others that have rows.
    chan_.clear();
    for (int e = 0; e < n_expert_; ++e)
        if (L.slot[(size_t) e]) chan_.push_back(e);
    std::sort(chan_.begin(), chan_.end(),
              [&](int32_t a, int32_t b) { return L.slot[(size_t) a] < L.slot[(size_t) b]; });
    const int n_chan = (int) chan_.size();
    group_.clear();
    for (int c = 0; c < kClasses; ++c)
        for (const int32_t e : chan_)
            if (count_[(size_t) e] > 0 && tile_class(count_[(size_t) e]) == c) group_.push_back(e);
    const int n_cached = (int) group_.size();
    group_.insert(group_.end(), L.ahead.begin(), L.ahead.begin() + n_ahead);
    sent_.assign((size_t) n_expert_, 0);
    for (int j = 0; j < n_ahead; ++j) sent_[(size_t) L.ahead[(size_t) j]] = 1;
    for (int e = 0; e < n_expert_; ++e)
        if (count_[(size_t) e] > 0 && !L.slot[(size_t) e] && !sent_[(size_t) e] && !on_cpu_[(size_t) e])
            group_.push_back(e);
    const int n_group = (int) group_.size();
    auto rows_of = [&](int g) { return count_[(size_t) group_[(size_t) g]]; };

    // a round is what the staging buffer holds at a time; round_ has the first group of each, and the end.  The
    // rounds go to two buffers by their number's parity (the round r to the buffer r & 1), so a round of an odd
    // number is sized to the second buffer, which stays narrow however wide a read has lent the first one.
    const size_t gu2 = 2 * L.gu_bytes;
    const int per_round = (int) (stage_bytes_ / (gu2 + L.d_bytes));
    const int per_round2 = stage2_ ? (int) (stage2_bytes_ / (gu2 + L.d_bytes)) : 0;
    round_.assign(1, n_cached);
    if (n_ahead > 0) round_.push_back(n_cached + n_ahead);
    while (round_.back() < n_group) {
        const int r = (int) round_.size() - 1;   // the round being sized
        const int per = (r & 1) && per_round2 > 0 ? per_round2 : per_round;
        round_.push_back(std::min(round_.back() + per, n_group));
    }
    const int n_round = (int) round_.size() - 1;
    // STRATA_POLY_STAGED_TILES: the size classes of a round's experts
    const int n_tile = (int) staged_tiles_.size() + 1;
    const size_t tile_row = (size_t) 2 * n_expert_ + 2;
    const auto tile_of = [&](int rows) {
        int t = 0;
        while (t < n_tile - 1 && rows > staged_tiles_[(size_t) t]) ++t;
        return t;
    };

    int at = 0;
    for (int g = 0; g < n_cached; ++g) {
        bounds[g] = at;
        first_[(size_t) group_[(size_t) g]] = at;
        at += rows_of(g);
    }
    bounds[n_cached] = at;
    round_row_.assign((size_t) n_round + 1, 0);
    if (n_tile == 1) {
        for (int g = n_cached; g < n_group; ++g) {
            bounds[g] = at;
            first_[(size_t) group_[(size_t) g]] = at;
            at += rows_of(g);
        }
        bounds[n_group] = at;
        for (int r = 0; r <= n_round; ++r) round_row_[(size_t) r] = bounds[round_[(size_t) r]];
    } else {
        // A round's rows lie class after class, and a class has bounds in which the other classes' experts have none
        // (as the cached experts' cb below), so that a launch's tile is as wide as its class's largest expert needs.
        // A row's product does not depend on the tile it is in, so the results are one launch's (within rounding
        // where MMQ uses stream-k).
        for (int r = 0; r < n_round; ++r) {
            const int g0 = round_[(size_t) r], m = round_[(size_t) r + 1] - g0;
            round_row_[(size_t) r] = at;
            for (int k = 0; k < n_tile; ++k) {
                int32_t* ta = tb + (size_t) k * tile_row + (size_t) (g0 - n_cached + r);
                int32_t* tr = ta + (size_t) n_tile * tile_row;
                for (int j = 0; j < m; ++j) {
                    ta[j] = at;
                    tr[j] = at - round_row_[(size_t) r];
                    if (tile_of(rows_of(g0 + j)) == k) {
                        first_[(size_t) group_[(size_t) (g0 + j)]] = at;
                        at += rows_of(g0 + j);
                    }
                }
                ta[m] = at;
                tr[m] = at - round_row_[(size_t) r];
            }
        }
        round_row_[(size_t) n_round] = at;
        bounds[n_group] = at;
    }
    const int rg = at;   // the card's rows
    host_.clear();
    for (int i = 0; i < rr; ++i) {
        const size_t e = (size_t) ids_[(size_t) i];
        if (on_cpu_[e]) {   // by token, as cpu_experts() takes them, and nothing of it in the card's sum
            host_.push_back({L.exp_gate + e * L.gu_stride, L.exp_up + e * L.gu_stride, L.exp_down + e * L.d_bytes,
                             w[i], i / n_used_});
            w[i] = 0.f;
            continue;
        }
        const int row = first_[e]++;
        tok[row] = i / n_used_;
        place[row] = i;
    }
    // STRATA_POLY_STAGED_TILES: the per-round relative bounds (rel) only in the single-class layout; the class
    // layout's down bounds come from the tb tables' second half.
    for (int r = 0; n_tile == 1 && r < n_round; ++r)
        for (int g = round_[(size_t) r]; g <= round_[(size_t) r + 1]; ++g)
            rel[g - n_cached + r] = bounds[g] - bounds[round_[(size_t) r]];
    // A class's launch runs over every cached expert of a run of slots, and the others must have no rows in it:
    // cb has, for each class, where an expert's rows start when only that class's experts have any.
    for (int c = 0, at = 0; c < kClasses; ++c) {
        int32_t* b = cb + (size_t) c * cb_row;
        for (int j = 0; j < n_chan; ++j) {
            b[j] = at;
            const int rows = count_[(size_t) chan_[(size_t) j]];
            if (rows > 0 && tile_class(rows) == c) at += rows;
        }
        b[n_chan] = at;
    }
    ck(cudaMemcpyAsync(tab_, h_tab_,
                       (3 * cap + 3 * (size_t) n_expert_ + 3 + kClasses * cb_row +
                        2 * n_tile * tile_row * (n_tile > 1)) * sizeof(int32_t),
                       cudaMemcpyHostToDevice, cs(st_)),
       "expert rows");

    const int rc = bounds[n_cached];   // the rows of the cached experts
    stats_.batch_cached += rc;
    stats_.batch_staged += rg - rc;

    const float limit = clamp_exp_[(size_t) il];
    const int gt = (int) L.gu_type, dt = (int) L.d_type;
    const int64_t ff = n_ff_exp_, ff2 = 2 * ff;
    // --expert-mma: the products of the Q3_K weights on the fork's own tensor-core kernel.  The buffers are
    // taken on the first call that needs them: the types are the GGUF's, the same every call.
    const bool xm = opt_.expert_mma != 0 && ExpertMma::fits(gt, n_embd_);
    const bool xm2 = xm && ExpertMma::fits(dt, n_ff_exp_);
    if (xm && !mqm_) {
        mqm_ = dmalloc(ExpertMma::x8_bytes((int64_t) rows_ * n_used_, n_embd_), "scratch");
        if (xm2) mqm2_ = dmalloc(ExpertMma::x8_bytes((int64_t) rows_ * n_used_, n_ff_exp_), "scratch");
    }
    int holds = -1;   // the round in the buffer when this call is done
    bool held_in2 = staged_in2_;   // and the buffer it sits in, until an upload of this call moves it
    // The card's part.  With the CPU's beside it, the rows of its experts' places are left at nothing.
    const auto card = [&] {
        const Clock::time_point t_card = Clock::now();
        double copies = 0;   // the staging rounds' fault-copying, the saw-tooth's prime suspect
        if (n_cpu > 0) ck(cudaMemsetAsync(dx_, 0, (size_t) rr * n_embd_ * sizeof(float), cs(st_)), "expert rows");
        if (rg > 0) {
            if (xm) ExpertMma::quantize(xn_, d_tok, mqm_, n_embd_, n_embd_, rg, st_);
            else Mmq::quantize(xn_, d_tok, mq_, gt, n_embd_, n_embd_, rg, st_);
        }

        // The cached experts whose slots lie one behind the other are the matrices of one launch, as the experts of
        // a staging round are; a launch for each class that has rows among them.  The cache is filled a layer's
        // experts side by side, so that is the whole layer until experts trade slots (follow()).  A launch for each
        // expert was a sixth of a long prompt's time in a model with 256 experts a layer.
        auto slot_of = [&](int j) { return L.slot[(size_t) chan_[(size_t) j]]; };
        runs_.clear();
        for (int j = 0; j < n_chan;) {
            int m = 1, most[kClasses] = {};
            while (j + m < n_chan && slot_of(j + m) == slot_of(j + m - 1) + L.slot_bytes) ++m;
            for (int i = j; i < j + m; ++i) {
                const int rows = count_[(size_t) chan_[(size_t) i]];
                if (rows > 0) most[tile_class(rows)] = std::max(most[tile_class(rows)], rows);
            }
            for (int c = 0; c < kClasses; ++c)
                if (most[c] > 0) runs_.push_back({c, j, m, most[c]});
            j += m;
        }
        for (const Run& r : runs_)
            mmq_->mul(slot_of(r.j), gt, ff2, n_embd_, L.slot_bytes, r.m, mq_, d_cb + (size_t) r.c * cb_row + r.j, iota_,
                      rg, r.most, gu_, ff2, st_);
        if (rc > 0) {
            if (gelu_) geglu_rows(gu_, hx_, n_ff_exp_, rc, st_);
            else swiglu_clamp_rows(gu_, hx_, n_ff_exp_, rc, limit, st_);
            Mmq::quantize(hx_, nullptr, mq2_, dt, ff, ff, rc, st_);
        }
        for (const Run& r : runs_)
            mmq_->mul(slot_of(r.j) + gu2, dt, n_embd_, ff, L.slot_bytes, r.m, mq2_, d_cb + (size_t) r.c * cb_row + r.j,
                      d_place, rc, r.most, dx_, n_embd_, st_);

        // The round the buffer holds goes first and is not copied.  If it holds none of this call's, the experts
        // that go ahead are copied last, so the next call finds them.  The order does not change a round's launches.
        int kept = -1;
        for (int r = 0; r < n_round && mine && kept < 0; ++r) {
            const auto first = group_.begin() + round_[(size_t) r], last = group_.begin() + round_[(size_t) r + 1];
            if ((size_t) (last - first) == staged_.size() && std::equal(first, last, staged_.begin())) kept = r;
        }
        const int from = mine && kept < 0 ? 1 : 0;
        holds = early ? 0 : kept;
        held_in2 = !early && held_in2;   // an ahead copy goes to stage_, a held one keeps its buffer
        for (int turn = 0; turn < n_round; ++turn) {
            const int r = kept < 0 ? (turn + from) % n_round : turn == 0 ? kept : turn - (turn <= kept ? 1 : 0);
            const int g0 = round_[(size_t) r], m = round_[(size_t) r + 1] - g0;
            const size_t down_at = pad((size_t) m * gu2);
            // STRATA_POLY_STAGED_TILES: the round's rows lie class after class, the round's span is round_row_'s
            const int r0 = round_row_[(size_t) r], rows = round_row_[(size_t) r + 1] - r0;
            // A round's copy goes on the upload stream and waits only its buffer's last reader, which is the
            // round before the one beside it: a round's copy runs beside the multiplication of the round before
            // it.  With one buffer the copy waits the last read of the buffer, as it did.  A held round (kept)
            // reads the buffer its data was uploaded to, not the one this call's index points at: the rounds are
            // counted anew every call, and the same expert list can sit at an odd index of this call having been
            // uploaded to the first buffer at an even index of the one before — reading by parity gave the card
            // the previous call's weights (the T1 gate's coherent answers to another question).
            const bool second = r == kept ? staged_in2_ : (r & 1) != 0 && stage2_ != nullptr;
            uint8_t* buf = stage_;
            void* rdy = ev_ahead_, * fre = ev_free_;
            if (second) {
                buf = stage2_;
                rdy = ev_ahead2_;
                fre = ev_free2_;
            }
            if (r != kept && !(r == 0 && early) && rows > 0) {
                if (s2_serial_) {   // STRATA_POLY_STAGE2_SERIAL: an upload waits BOTH buffers' last reads, the
                                    // overlap off with the rotation on — bisects an ordering race from a data one
                    ck(cudaStreamWaitEvent(cs(up_), (cudaEvent_t) ev_free_, 0), "expert staging");
                    ck(cudaStreamWaitEvent(cs(up_), (cudaEvent_t) ev_free2_, 0), "expert staging");
                } else {
                    ck(cudaStreamWaitEvent(cs(up_), (cudaEvent_t) fre, 0), "expert staging");
                }
                if (s2_debug_) std::fprintf(stderr,
                    "[stage2] il=%d upload r=%d/%d buf=%d kept=%d early=%d mine=%d g0=%d m=%d rows=%d\n",
                    il, r, n_round, (int) second, kept, (int) early, (int) mine, g0, m, rows);
                const Clock::time_point t_cp = Clock::now();
                stage(L, group_.data() + g0, m, up_, n_cpu > 0, buf);
                const double cp = std::chrono::duration<double, std::milli>(Clock::now() - t_cp).count();
                copies += cp;
                if (s2_debug_) std::fprintf(stderr, "[stage2] il=%d copy r=%d took %.0f ms\n", il, r, cp);
                ck(cudaEventRecord((cudaEvent_t) rdy, cs(up_)), "expert staging");
                holds = r;
                held_in2 = second;
            }
            if (rows == 0) continue;   // nothing routed to the experts that go ahead
            if (s2_debug_) std::fprintf(stderr,
                "[stage2] il=%d read   r=%d/%d buf=%d r0=%d rows=%d\n", il, r, n_round, (int) second, r0, rows);
            ck(cudaStreamWaitEvent(cs(st_), (cudaEvent_t) rdy, 0), "expert staging");
            // with size classes, a launch for each class that has rows in the round, as wide a tile as its
            // experts need; the bounds' empty ranges cover the round's other experts
            int most = 0;
            for (int g = g0; g < g0 + m; ++g) most = std::max(most, rows_of(g));
            const auto each_class = [&](auto&& launch) {
                if (n_tile == 1) return launch(0, most);
                for (int k = 0; k < n_tile; ++k) {
                    int top = 0;
                    for (int g = g0; g < g0 + m; ++g)
                        if (tile_of(rows_of(g)) == k) top = std::max(top, rows_of(g));
                    if (top > 0) launch(k, top);
                }
            };
            each_class([&](int k, int top) {
                const int32_t* b = n_tile == 1 ? d_bounds + g0 : d_tb + (size_t) k * tile_row + (size_t) (g0 - n_cached + r);
                if (xm) ExpertMma::mul(buf, ff2, n_embd_, gu2, m, mqm_, b, iota_, rg, top, gu_, ff2, st_);
                else mmq_->mul(buf, gt, ff2, n_embd_, gu2, m, mq_, b, iota_, rg, top, gu_, ff2, st_);
            });
            if (gelu_) geglu_rows(gu_ + (size_t) r0 * ff2, hx_ + (size_t) r0 * ff, n_ff_exp_, rows, st_);
            else swiglu_clamp_rows(gu_ + (size_t) r0 * ff2, hx_ + (size_t) r0 * ff, n_ff_exp_, rows, limit, st_);
            if (xm2) ExpertMma::quantize(hx_ + (size_t) r0 * ff, nullptr, mqm2_, ff, ff, rows, st_);
            else Mmq::quantize(hx_ + (size_t) r0 * ff, nullptr, mq2_, dt, ff, ff, rows, st_);
            each_class([&](int k, int top) {
                const int32_t* b = (n_tile == 1 ? d_rel + (g0 - n_cached + r)
                                                : d_tb + (size_t) (n_tile + k) * tile_row + (size_t) (g0 - n_cached + r));
                if (xm2)
                    ExpertMma::mul(buf + down_at, n_embd_, ff, L.d_bytes, m, mqm2_, b, d_place + r0, rows, top,
                                   dx_, n_embd_, st_);
                else
                    mmq_->mul(buf + down_at, dt, n_embd_, ff, L.d_bytes, m, mq2_, b, d_place + r0, rows, top,
                              dx_, n_embd_, st_);
            });
            ck(cudaEventRecord((cudaEvent_t) fre, cs(st_)), "expert staging");
        }
        ck(cudaEventRecord((cudaEvent_t) ev_free_, cs(st_)), "expert staging");
        if (s2_debug_) {
            const double card_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_card).count();
            const double route_ms = std::chrono::duration<double, std::milli>(t_route_end - t0).count();
            const double wait_ms = std::chrono::duration<double, std::milli>(t_after_wait - t0).count();
            std::fprintf(stderr, "[moe] il=%d n=%d route %.0f ms (wait %.0f, host %.0f), card %.0f ms, copies %.0f ms, "
                                 "rounds %d, cpu_rows %d\n", il, n, route_ms, wait_ms, route_ms - wait_ms, card_ms, copies,
                         n_round, n_cpu);
        }
    };
    if (n_cpu == 0) {
        card();
    } else {   // the card's part on a thread of its own, and the CPU's on the workers
        if (!stagers_) stagers_ = std::make_unique<Workers>(4);   // one thread copied slower than the bus
        Clock::time_point done;
        Behind behind;
        const Clock::time_point start = Clock::now();
        behind.go([&] {
            cudaSetDevice(device_);   // a thread starts on card 0
            card();
            ck(cudaStreamSynchronize(cs(st_)), "expert staging");
            done = Clock::now();
        });
        cpu_experts(*workers_, host_.data(), (int) host_.size(), n, gt, dt, n_embd_, n_ff_exp_, h_x_, limit, gelu_,
                    h_cpu_, opt_.cpu_tiled != 0, nullptr);
        const double cpu = ms_since(start);
        const Clock::time_point t_join = Clock::now();
        behind.wait();
        const double join = ms_since(t_join);   // the host waiting out the slower of the card and the CPU
        const double gpu = std::chrono::duration<double, std::milli>(done - start).count();
        if (s2_debug_)
            std::fprintf(stderr, "[moe] il=%d cpu %.2f ms / gpu %.2f ms (join %.2f, both in parallel)\n", il, cpu,
                         gpu, join);
        stats_.cpu_ms += cpu;
        stats_.cpu_experts += (int64_t) host_.size();
        // the share that would have had both done at once, if each one's time grows with its share
        if (opt_.cpu_share < 0 && n_cpu < n_spare && !freeze_experts_) {
            const double s = (double) n_cpu / n_spare, c = cpu / s, g = gpu / (1 - s);
            share_[size] = std::clamp(0.5 * share_[size] + 0.5 * g / (c + g), 0.05, 0.95);
        }
    }
    moe_sum(dx_, d_w, fo_, n_embd_, n_used_, n, st_);
    if (n_cpu > 0) moe_add(n);
    if (ahead && holds >= 0) {
        staged_.assign(group_.begin() + round_[(size_t) holds], group_.begin() + round_[(size_t) holds + 1]);
        staged_il_ = il;
        staged_in2_ = held_in2;
    }
    // --prefetch-k: the next MoE layer's routing, guessed on this layer's input.  The lin and the copy run on
    // the card's stream and land under the next layer's attention; the guess-reader then reads the likeliest
    // experts the VRAM cache and the pool do not hold into the pool.  A guess nobody uses only ages in it.
    if (opt_.prefetch_k > 0 && ram_pool_ && pf_scratch_ && n <= 16 && !layers_.empty() &&
        std::less_equal<const Layer*>()(layers_.data(), &L) && &L < layers_.data() + layers_.size()) {
        int j = (int) (&L - layers_.data()) + 1;
        while (j < n_layer_ && !layers_[(size_t) j].moe) ++j;
        if (j < n_layer_) {
            bool free = false;
            {
                std::lock_guard<std::mutex> lk(pf_m_);
                free = !pf_req_ && !pf_busy_;
                if (free) pf_j_ = j, pf_n_ = n;
            }
            if (free) {
                lin(layers_[(size_t) j].gate_inp, xn_, (float*) d_pf_, n);
                ck(cudaMemcpyAsync(h_pf_, d_pf_, (size_t) n * n_expert_ * sizeof(float), cudaMemcpyDeviceToHost,
                                   cs(st_)), "read ahead");
                ck(cudaEventRecord((cudaEvent_t) ev_pf_, cs(st_)), "read ahead");
                std::lock_guard<std::mutex> lk(pf_m_);
                pf_req_ = true;
                pf_cv_.notify_one();
            }
        }
    }
}

// The rows a recorded attention launch is sized for, for n tokens from pos(): the power of two from 1024 that
// holds their rows and the ones before them, or the context if that is less.  room_key() numbers the sizes.
int Engine::room(int n) const { return (int) std::min<int64_t>(int64_t(1024) << room_key(n), opt_.max_context); }

int Engine::room_key(int n) const {
    int key = 0;
    for (int64_t r = 1024; r < pos_ + n; r *= 2) ++key;
    return key;
}

// STRATA_GRAPH_PARTS=htscl: which recorded launches the answer's path uses (default every part).  For finding
// the one whose recording breaks the answers: h = a layer's head (attention and router), t = its tail,
// s = the shared expert, c = the all-cached experts' moe_card path, l = the logits.  Unset or "*" = all; ""
// = none (same as --no-graphs, one part at a time can be left out).
static bool graph_part(char part) {
    static const std::string all = [] {
        const char* v = std::getenv("STRATA_GRAPH_PARTS");
        return std::string(v ? v : "*");
    }();
    return all == "*" || all.find(part) != std::string::npos;
}

// Records what `work` hands to the stream, as a graph that is launched with one call from then on.
template <class F>
void* Engine::record(F&& work) {
    cudaGraph_t g = nullptr;
    ck(cudaStreamBeginCapture(cs(st_), cudaStreamCaptureModeThreadLocal), "cudaStreamBeginCapture");
    recording_ = recorded_ = true;
    try {
        work();
    } catch (...) {
        recording_ = false;
        if (cudaStreamEndCapture(cs(st_), &g) == cudaSuccess && g) cudaGraphDestroy(g);
        cudaGetLastError();   // a capture the failure broke does not end cleanly: the work's exception says why
        throw;
    }
    recording_ = false;
    ck(cudaStreamEndCapture(cs(st_), &g), "cudaStreamEndCapture");
    cudaGraphExec_t exec = nullptr;
    size_t free_before = 0, total_b = 0;
    (void) cudaMemGetInfo(&free_before, &total_b);
    const cudaError_t made = cudaGraphInstantiateWithFlags(&exec, g, 0);
    cudaGraphDestroy(g);
    ck(made, "cudaGraphInstantiate");
    // the exec's VRAM the card's free figure loses: the number a retirement of the steps a conversation has left
    // would give back (eval() prints the sum as the context's room grows)
    size_t free_after = 0;
    (void) cudaMemGetInfo(&free_after, &total_b);
    ++graph_n_;
    if (free_before > free_after) graph_bytes_ += free_before - free_after;
    graphs_.push_back(exec);
    return exec;
}

// n tokens from pos() through every layer.  The sequence is not longer for it: the caller says by how much.
void Engine::run(const int32_t* tokens, int n) {
    if (n < 1 || n > rows_) throw std::logic_error("eval takes 1 to max_rows() tokens");
    if (pos_ + n > opt_.max_context)
        throw std::runtime_error("the context is full (" + std::to_string(opt_.max_context) + " tokens)");
    cover(pos_ + n);

    // h_r_ and h_cpu_ may still be the source of the previous call's copies
    ck(cudaStreamSynchronize(cs(st_)), "eval");
    // Greedy answers have to be a function of the request alone: which experts take the GPU path and which the
    // CPU one decides a layer's sums to the last bit (the two paths add in different orders), so the cache's
    // state at the first layer may not depend on whether an upload happened to have finished.  Every expert on
    // its way arrives here, and the followers' arrivals are claimed, before the first token reads the cache.
    // The cost is the upload a window still waits for, a millisecond or so of a token: under 5% of one.
    // STRATA_FREEZE_EXPERTS holds the split still for the whole request instead: the request's first token
    // claims the arrivals and asks for the trades, and the tokens after it see the cache as it was then.
    // follow() above takes the arrivals it finds, so the freeze only has to keep the later ones from asking.
    if (n_swap_ > 0) {
        settle_swaps();
        follow(n < kStageRows ? n : 0);
    }
    tok_ = tokens;
    const size_t e_row = (size_t) n_embd_, r_row = (size_t) streams() * e_row;
    const float scale = embed_scale();
    if (pass_) {   // a later card: the card before it left the rows
        std::memcpy(h_r_, pass_ + (size_t) (pos_ - pass_at_) * r_row, (size_t) n * r_row * sizeof(float));
    } else {
        for (int t = 0; t < n; ++t) {
            float* r = h_r_ + (size_t) t * r_row;
            if (!input(tokens[t], pos_ + t, r) && scale != 1.f)
                for (size_t i = 0; i < e_row; ++i) r[i] *= scale;
            for (int h = 1; h < streams(); ++h) std::memcpy(r + (size_t) h * e_row, r, e_row * sizeof(float));
        }
    }
    if (n < kStageRows) copy2(h_r_, r_, n * (int) r_row, nullptr, nullptr, 0, st_);
    else ck(cudaMemcpyAsync(r_, h_r_, (size_t) n * r_row * sizeof(float), cudaMemcpyHostToDevice, cs(st_)), "embed");

    // A token alone, or a window of guessed ones, hands the card the same launches every time, some thirty a
    // layer up to the router, and they cost this thread more than the card.  They are recorded once, a graph a
    // layer and a number of tokens, and replayed with one call.  Only for the layers that can be (Layer::fixed).
    // What a launch needs of the position it reads at at_; an attention over the rows so far is recorded again
    // when the rows outgrow what it was sized for (head_key()).  A prompt's few tokens are not a window: they
    // leave no snapshots of the recurrent state, so their launches are others.
    bool replay = opt_.graphs && n <= opt_.window && (windowed_ || n == 1) && !opt_.dump &&
                  (!(mmq_ && n >= mmq_rows_) || g_mmq_graph_);   // Mmq's scratch is allocated per call
    for (int t = 0; t < n && replay; ++t) replay = !image_at(pos_ + t);
    const auto replayed = [&](std::vector<void*>& made, size_t key, auto&& work) {
        if (made.size() <= key) made.resize(key + 1, nullptr);
        if (!made[key]) made[key] = record(work);
        ck(cudaGraphLaunch((cudaGraphExec_t) made[key], cs(st_)), "layer graph");
    };
    if (replay) {   // a pair a token: a window's tokens may go one by one, each from its own
        for (int t = 0; t < n; ++t) {
            h_at_[2 * t] = pos_ + t;
            h_at_[2 * t + 1] = turn(pos_ + t);
        }
        copy2(h_at_, at_, n * 2 * (int) (sizeof(long long) / 4), nullptr, nullptr, 0, st_);
    }
    // A layer's launches around its routed experts.  up(): to its router's copy, with the shared expert behind it.
    // tail(): what the layer does with the experts' sum.  `rec` numbers the recording of m tokens' launches: a
    // call's tokens together are [0, window) by their number, and a half of a window comes after those, by the
    // window's tokens and which half it is.  Which tokens leave their state is the window's, so its halves' too.
    const size_t wn = (size_t) opt_.window, recs = 3 * wn + (size_t) opt_.batch + 1;   // step()'s rows after
    // up(): layer_head, the router's event, the shared expert.  Recorded, the head and the shared expert are
    // two graphs with the event recorded on the stream between them; STRATA_POLY_MERGE=1 records the pair
    // with the previous layer's tail (and keeps the event inside, which is why it stays opt-in).
    // Up to the router alone: the head's launches, whose last one is the router's copy to the host.
    const auto head_body = [&](int il, int m) { layer_head(layers_[(size_t) il], il, m); };
    const auto up_body = [&](int il, int m) {   // the unrecorded form: head, the router's event, the shared
        Layer& L = layers_[(size_t) il];
        layer_head(L, il, m);
        if (!L.moe || batched(L, m)) return;
        ck(cudaEventRecord((cudaEvent_t) ev_, cs(st_)), "router record");
        moe_shared(L, il, m);
    };
    const auto up = [&](int il, int m, size_t rec) {
        Layer& L = layers_[(size_t) il];
        const size_t head = (size_t) head_key(il, m) * recs + rec;
        if (!(replay && L.fixed && graph_part('h'))) {
            up_body(il, m);
            return;
        }
        // The head's graph, then the router's event recorded ON THE STREAM, then the shared expert's graph.
        // An event node inside the recording is not what cudaEventSynchronize waits on - with graphs on, the
        // decode failed at the router's event with "invalid argument" - and this is Basalt's split at the
        // router in effect: the CPU's experts start while the shared expert runs on the card.
        replayed(L.heads, head, [&] { head_body(il, m); });
        if (!L.moe || batched(L, m)) return;
        ck(cudaEventRecord((cudaEvent_t) ev_, cs(st_)), "router record");
        if (graph_part('s')) replayed(L.shared_run, head, [&] { moe_shared(L, il, m); });
        else moe_shared(L, il, m);
    };
    const auto tail = [&](int il, int m, size_t rec) {
        Layer& L = layers_[(size_t) il];
        dbg("ffn", il, fo_, n_embd_);
        if (replay && L.fixed && graph_part('t')) replayed(L.tail, rec, [&] { layer_tail(L, il, m); tap_capture(il, m); });
        else { layer_tail(L, il, m); tap_capture(il, m); }
    };

    // A window's tokens, with experts on the CPU, go through the layers together or in two halves, one behind
    // the other (halves_, which window() sets).  Together, the card's part of a layer and the CPU's take turns:
    // the card waits out the CPU's experts and the CPU the card's layer.  In halves each has work while the
    // other is busy: this thread does nothing but route a half and compute its experts, half after half, and
    // while it does, one of the experts' threads hands the card the other half: its experts' sum, the rest of
    // its layer and the next layer up to the router.  That half's scores are there when its turn comes again.
    //
    // The card's part of a layer takes about as long for two tokens as for one: it reads the layer's dense
    // weights once for all of them, and its launches are the same.  So a window is two halves and not a part a
    // token, which had the card read every layer once for each token.  Halves have the card read it twice where
    // the tokens together have it read once, and that is what the choice between the two turns on.
    //
    // A half's launches are the ones its tokens have in a call of their own, at their rows of the buffers
    // (shift_rows()), so each token comes out as it would alone.
    if (n > 1 && windowed_ && !all_cached() && halves_) {
        const int first[3] = {0, (n + 1) / 2, n};   // half k is the tokens [first[k], first[k + 1])
        const unsigned bits = snap_bits_;           // the window's tokens that leave the recurrent state
        int at = 0;
        // The buffers at half k's rows, and its share of the window's states.  Returns the half's tokens.
        const auto half = [&](int k) {
            shift_rows(first[k] - at);
            at = first[k];
            const int m = first[k + 1] - at;
            snap_bits_ = bits >> at & ((1u << m) - 1u);
            snap_at_ = snap_ + size_t(std::popcount(bits & ((1u << at) - 1u))) * rec_n_;
            ev_ = ev_row_[k];
            return m;
        };
        // Half k on from layer il, whose experts it has (-1: from its start), to the next router's copy.
        const auto go_on = [&](int k, int il, bool add) {
            const int m = half(k);
            const size_t rec = wn + 2 * (size_t) (n - 1) + (size_t) k;
            if (il >= 0) {
                if (add) moe_add(m);
                tail(il, m, rec);
            }
            for (int j = il < 0 ? lo_ : il + 1; j < hi_; ++j) {
                up(j, m, rec);
                if (layers_[(size_t) j].moe) break;
            }
        };
        const auto back = [&] {
            shift_rows(-at);
            at = 0;
            ev_ = ev_row_[0];
            snap_bits_ = bits;
            snap_at_ = snap_;
        };
        struct {
            int k = -1, il = -1;
            bool add = false;
        } late;   // the half whose experts are computed and that has not gone on
        std::exception_ptr failed;
        try {
            for (int k = 0; k < 2; ++k) go_on(k, -1, false);
            for (int il = lo_; il < hi_; ++il) {
                Layer& L = layers_[(size_t) il];
                if (!L.moe) continue;
                for (int k = 0; k < 2; ++k) {
                    // by another thread while this one computes: it must leave the rows as it found them
                    const std::function<void()> other = [&] {
                        try {
                            if (split_) cudaSetDevice(device_);
                            go_on(late.k, late.il, late.add);
                            half(k);
                        } catch (...) {
                            failed = std::current_exception();
                        }
                    };
                    const int m = half(k);
                    const bool add = moe(L, il, m, late.k >= 0 ? &other : nullptr);
                    if (failed) std::rethrow_exception(failed);
                    late = {k, il, add};
                }
            }
            if (late.k >= 0) go_on(late.k, late.il, late.add);
        } catch (...) {
            back();
            throw;
        }
        back();
        return;
    }
    // The routed experts on the card alone, when every one of them is in VRAM: recorded too, once a layer has
    // shown it routes there (Layer::card).  With the doorbell (bells(), STRATA_POLY_BELL=1) a token's misses go
    // to this thread's workers from inside the launches, which bell_serve() answers once they are all handed
    // over to the card.
    const uint32_t ring0 = h_bell_ ? h_bell_->ring : 0;   // the call's rings: the card's counter moves per ring
    bell_ms_ = 0;   // the trace's serve: every pump and the drain's jobs count themselves
    bell_ = bell_on(n);
    struct BellOff {
        bool& on;
        ~BellOff() { on = false; }
    } bell_off{bell_};
    const bool card = n < kStageRows && card_moe(n);
    const auto bell_say = [&]() {   // the decode's run() never goes through step(), whose trace never fired:
        if (!h_bell_) return;       // this one sits on this function's three exits
        static int said = 0, winsaid = 0;
        const uint32_t rings = h_bell_->ring - ring0;
        if (n == 1) {
            ++said;
            if (said <= 3 || said % 128 == 0) {   // the first steps, then every 128th: the cache's warming
                std::fprintf(                     // shows as the rings' and the serve's decline over a run
                    stderr,
                    "strata-poly: [bell] step %d: bell_ %d, card %d, rings %u of %d MoE, serve %.1f ms\n",
                    said, (int) bell_, (int) card, rings, n_moe_, bell_ms_);
            }
        } else if (winsaid < 2) {
            ++winsaid;
            std::fprintf(stderr,
                         "strata-poly: [bell] window: rows %d, bell_ %d, card %d, rings %u of %d MoE, "
                         "serve %.1f ms\n",
                         n, (int) bell_, (int) card, rings, n_moe_, bell_ms_);
        }
    };
    const auto on_card = [&](int il, int m, size_t rec) {
        Layer& L = layers_[(size_t) il];
        if (!card) return false;
        if (replay && L.card == 1 && graph_part('c')) replayed(L.card_moe, rec, [&] { moe_card(L, il, m); });
        else if (!moe_card(L, il, m)) return false;
        stats_.gpu_experts += m * n_used_;
        return true;
    };
    // Once every layer has shown that, a call's layers are one recording: on an RTX 5090 the card waited 2 to 4
    // microseconds from one layer's recording to the next, four of them a layer.
    bool whole = card && replay && graph_part('h') && graph_part('c');
    for (int il = lo_; il < hi_ && whole; ++il) {
        const Layer& L = layers_[(size_t) il];
        whole = L.fixed && (!L.moe || L.card == 1);
    }
    if (whole) {
        std::vector<int> key{n, bell_ ? 1 : 0};
        for (int il = lo_; il < hi_; ++il) key.push_back(head_key(il, n));
        void*& pass = passes_[key];
        if (!pass)
            pass = record([&] {
                for (int il = lo_; il < hi_; ++il) {
                    Layer& L = layers_[(size_t) il];
                    layer_head(L, il, n);
                    if (!L.moe) {
                        dense_tap(il, n);
                        continue;
                    }
                    moe_shared(L, il, n);
                    moe_card(L, il, n);
                    layer_tail(L, il, n);
                }
            });
        ck(cudaGraphLaunch((cudaGraphExec_t) pass, cs(st_)), "layer graph");
        for (int il = lo_; il < hi_; ++il) stats_.gpu_experts += layers_[(size_t) il].moe ? n * n_used_ : 0;
        if (bell_) bell_serve();
        bell_say();
        return;
    }
    // STRATA_POLY_MERGE=1: one recording for the previous layer's tail and this layer's head + shared expert.
    // They are adjacent in the launch stream (nothing runs between them), so a single cudaGraphLaunch replaces
    // two: 43 layers a token means 43 launches saved, which at a few microseconds of driver time each is a
    // visible share of a 36 ms token.  The router's event node sits inside the recording, so the host's
    // cudaEventSynchronize(ev_) after the launch still returns the moment the head is done, and the shared
    // expert still runs beside the host's route().  The first layer has no tail to merge and the last layer's
    // tail is followed by the output path, so both keep their own recording.
    static const bool merge_graphs = std::getenv("STRATA_POLY_MERGE") != nullptr;
    if (merge_graphs && !dflash2_) {
        up(lo_, n, (size_t) n - 1);
        for (int il = lo_; il < hi_; ++il) {
            Layer& L = layers_[(size_t) il];
            if (bell_ && card) bell_watermark(il);
            if (L.moe) {
                if (batched(L, n)) moe_rows(L, il, n);
                else if (!on_card(il, n, (size_t) n - 1)) {
                    if (moe(L, il, n)) moe_add(n);
                } else if (bell_) {
                    // The pump answers the rings that are pending and runs on: what this thread does next (a
                    // recording, a moe() that waits for the router) pumps the bell beside its wait, so the card's
                    // waits end while the layers keep queuing, not at each layer's serve.
                    bell_pump();
                }
            }
            if (il + 1 >= hi_) { tail(il, n, (size_t) n - 1); continue; }
            Layer& N = layers_[(size_t) (il + 1)];
            // Свой ключ, не пересекающийся с N.heads (head_key*recs+rec) и N.tail (rec): хвост принадлежит
            // предыдущему слою, поэтому рекорд хранится у СЛЕДУЮЩЕГО, а ключ расширен номером хвоста.
            const size_t key = (size_t) head_key(il + 1, n) * recs + (size_t) n - 1 + recs * (size_t) recs;
            if (replay && N.fixed && graph_part('h') && graph_part('t')) {
                auto& made = N.merged;
                if (made.size() <= key) made.resize(key + 1, nullptr);
                if (!made[key])
                    made[key] = record([&] {
                        layer_tail(L, il, n);
                        tap_capture(il, n);
                        up_body(il + 1, n);
                    });
                ck(cudaGraphLaunch((cudaGraphExec_t) made[key], cs(st_)), "layer pair graph");
            } else {
                tail(il, n, (size_t) n - 1);
                up_body(il + 1, n);
            }
            if (bell_ && card) ck(cudaEventRecord((cudaEvent_t) ev_bw_[il % kBellW], cs(st_)), "the doorbell's mark");
        }
        if (bell_) {   // the call's drain: the rings the pumps left pending, and the card past every bell_add
            bell_serve();
        }
        bell_say();
        return;
    }
    for (int il = lo_; il < hi_; ++il) {
        Layer& L = layers_[(size_t) il];
        if (bell_ && card) bell_watermark(il);
        up(il, n, (size_t) n - 1);
        if (!L.moe) {
            dense_tap(il, n);
            continue;
        }
        if (batched(L, n)) moe_rows(L, il, n);
        else if (!on_card(il, n, (size_t) n - 1)) {
            if (moe(L, il, n)) moe_add(n);
        } else if (bell_) {
            // The pump answers the rings that are pending and runs on: what this thread does next (a recording,
            // a moe() that waits for the router) pumps the bell beside its wait, so the card's waits end while
            // the layers keep queuing, not at each layer's serve.
            bell_pump();
        }
        tail(il, n, (size_t) n - 1);
        if (bell_ && card) ck(cudaEventRecord((cudaEvent_t) ev_bw_[il % kBellW], cs(st_)), "the doorbell's mark");
    }
    if (bell_) {   // the call's drain: the rings the pumps left pending, and the card past every bell_add
        bell_serve();
    }
    bell_say();
}

// A row a sequence.  A layer's head is the sequence's own: its row of the buffers (shift_rows()) with the sequence
// bound, recorded and replayed by sequence and row (the sequence's Layer::heads).  The router's copy, the experts
// and the layer's tail take the rows together, as a call of n tokens does: an expert two sequences route to is
// read once for both.  The draft block is not run: a sequence that guesses again later finds its block's rows of
// these tokens missing, which makes its guesses worse and its tokens no different.  On several cards each takes the
// rows from the one before it, a row a sequence in the same order (pass_ from its start), and the last one gives the
// logits.
void Engine::step(const int* seqs, const int32_t* tokens, int n) { step_impl(seqs, tokens, n, false); }
void Engine::step_spec(const int* seqs, const int32_t* tokens, int n) { step_impl(seqs, tokens, n, true); }

void Engine::step_impl(const int* seqs, const int32_t* tokens, int n, bool spec) {
    const int cap = max_step_rows_;
    if (n < 1 || n > rows_ || (spec ? n > cap : n > std::min(rows_, sequences())))
        throw std::logic_error(spec ? "step_spec takes 1 to the batch window's tokens"
                                    : "step takes 1 to sequences() tokens");
    if (spec && (!dflash2_ || !batch_heads() || recurrent_floats() != 0))
        throw std::logic_error("step_spec needs a DFlash-2 drafter on a one-card dense model");
    OnCard here(device_, split_);
    end_read();
    const int home = bound_;
    const auto use = [&](int s) { hold(s); };
    std::vector<int64_t> at((size_t) n);
    std::vector<SpecGroup> groups;
    std::vector<int> group_of(seqs_.size(), -1);
    for (int i = 0; i < n; ++i) {
        const int s = seqs[i];
        if (s < 0 || s >= sequences()) throw std::logic_error("step: no such sequence");
        if (!spec && std::count(seqs, seqs + i, s)) throw std::logic_error("step: no such sequence, or one twice");
        if (spec && i > 0 && s == seqs[i - 1]) {
            at[(size_t) i] = at[(size_t) i - 1] + 1;
            if (at[(size_t) i] + 1 > opt_.max_context)
                throw std::runtime_error("the context is full (" + std::to_string(opt_.max_context) + " tokens)");
            use(s);
            cover(at[(size_t) i] + 1);
            ++groups.back().rows;
            continue;
        }
        if (spec && group_of[(size_t) s] >= 0)
            throw std::logic_error("step_spec: rows of one sequence must be consecutive");
        use(s);
        if (pos_ + 1 > opt_.max_context)
            throw std::runtime_error("the context is full (" + std::to_string(opt_.max_context) + " tokens)");
        cover(pos_ + 1);
        at[(size_t) i] = pos_;
        groups.push_back({s, i, 1, pos_});
        if (spec) group_of[(size_t) s] = (int) groups.size() - 1;
    }

    ck(cudaStreamSynchronize(cs(st_)), "step");
    if (n_swap_ > 0) follow(n);
    tok_ = tokens;
    windowed_ = false;
    snap_bits_ = 0;
    const size_t e_row = (size_t) n_embd_, r_row = (size_t) streams() * e_row;
    const float scale = embed_scale();
    if (pass_) std::memcpy(h_r_, pass_, (size_t) n * r_row * sizeof(float));   // a later card
    for (int i = 0; i < n; ++i) {
        use(seqs[i]);
        float* r = h_r_ + (size_t) i * r_row;
        if (!pass_) {
            if (!input(tokens[i], at[(size_t) i], r) && scale != 1.f)
                for (size_t k = 0; k < e_row; ++k) r[k] *= scale;
            for (int h = 1; h < streams(); ++h) std::memcpy(r + (size_t) h * e_row, r, e_row * sizeof(float));
        }
        h_at_[2 * i] = at[(size_t) i];
        h_at_[2 * i + 1] = turn(at[(size_t) i]);
    }
    copy2(h_r_, r_, n * (int) r_row, nullptr, nullptr, 0, st_);
    copy2(h_at_, at_, n * 2 * (int) (sizeof(long long) / 4), nullptr, nullptr, 0, st_);

    const size_t wn = (size_t) opt_.window, recs = 3 * wn + (size_t) opt_.batch + 1, rec = (size_t) n - 1;
    // Speculative batch rows alternate their sequence sets and room buckets on every window; recording a layer
    // graph for each such key fills VRAM (cudaGraphInstantiate: out of memory) and a switch drops them anyway.
    // They go direct: one layer's launches for the window are cheap beside the weight products of its rows.
    const bool replay = !spec && opt_.graphs && !opt_.dump && (!(mmq_ && n >= mmq_rows_) || g_mmq_graph_);
    const auto replayed = [&](std::vector<void*>& made, size_t key, auto&& work) {
        if (made.size() <= key) made.resize(key + 1, nullptr);
        if (!made[key]) made[key] = record(work);
        ck(cudaGraphLaunch((cudaGraphExec_t) made[key], cs(st_)), "layer graph");
    };
    // A step of one row rings the doorbell as run() rings it for a token (the server's decode goes a row a
    // step): its misses go to this thread's workers from inside the launches, which bell_serve() answers once
    // they are handed to the card.  The card_moe recording is keyed by the bell too: its graph carries the
    // ring and the wait, and a step without the bell must not replay it.
    bell_ = bell_on(n);
    struct BellOff {
        bool& on;
        ~BellOff() { on = false; }
    } bell_off{bell_};
    const bool card = n < kStageRows && card_moe(n);
    // The bell's own trace: the first step's verdict on why the bell is off (the env asked for it, the
    // allocation is there, and still the layers go through moe()).
    const uint32_t ring0 = h_bell_ ? h_bell_->ring : 0;   // the step's rings: the card's counter moves per ring
    bell_ms_ = 0;   // the trace's serve: every pump and the drain's jobs count themselves
    if (h_bell_ && !bell_) {
        static bool said = false;
        if (!said) {
            said = true;
            std::fprintf(stderr,
                         "strata-poly: [bell] the bell is off this step (n %d, all_cached %d, dump %d, "
                         "tail_skip_all %d)\n",
                         n, (int) all_cached(), (int) opt_.dump, (int) opt_.tail_skip_all);
        }
    }
    // an architecture that takes the rows in one head: their sequences and positions while it does
    std::vector<Row> rows;
    if (batch_heads())
        for (int i = 0; i < n; ++i) rows.push_back({seqs[i], at[(size_t) i]});
    struct Clear {
        const Row*& p;
        ~Clear() { p = nullptr; }
    } clear{rows_of_};
    std::vector<int> key;
    for (int il = lo_; il < hi_; ++il) {
        Layer& L = layers_[(size_t) il];
        if (batch_heads()) {
            const int64_t keep = pos_;
            key.assign(1, n);
            for (int i = 0; i < n; ++i) {
                pos_ = at[(size_t) i];
                key.push_back(seqs[i]);
                key.push_back(head_key(il, 1));
            }
            pos_ = keep;
            rows_of_ = rows.data();
            n_rows_of_ = n;
            if (replay && L.fixed) {
                void*& made = L.rows_heads[key];
                if (!made) made = record([&] { layer_head(L, il, n); });
                ck(cudaGraphLaunch((cudaGraphExec_t) made, cs(st_)), "layer graph");
            } else {
                layer_head(L, il, n);
            }
            rows_of_ = nullptr;
        } else {
            for (int i = 0; i < n; ++i) {
                use(seqs[i]);
                shift_rows(i);
                pos_ = at[(size_t) i];
                const size_t head = (size_t) head_key(il, 1) * recs + 3 * wn + (size_t) i;
                if (replay && L.fixed && graph_part('h')) replayed(L.heads, head, [&] { layer_head(L, il, 1); });
                else layer_head(L, il, 1);
                shift_rows(-i);
                pos_ = at[(size_t) i];
            }
        }
        if (!L.moe) {
            dense_tap(il, n);
            continue;
        }
        // --resident-topk's cap lives in route(), while the card paths route inside their recorded graphs
        // with the full width: a capped window takes the moe() path, whose routing is the host's.
        const bool capped = opt_.resident_topk > 0 && n <= 16 && opt_.resident_topk < n_used_;
        if (batched(L, n)) {
            moe_rows(L, il, n);
        } else {
            if (bell_ && card) bell_watermark(il);
            ck(cudaEventRecord((cudaEvent_t) ev_, cs(st_)), "router");
            if (replay && graph_part('s')) replayed(L.shared, rec, [&] { moe_shared(L, il, n); });
            else moe_shared(L, il, n);
            if (!capped && card && L.card == 1 && replay && graph_part('c')) {
                replayed(L.card_moe, rec + (bell_ ? recs : 0), [&] { moe_card(L, il, n); });
                stats_.gpu_experts += n * n_used_;
                if (bell_) {
                    bell_pump();
                }
            } else if (!capped && card && moe_card(L, il, n)) {
                stats_.gpu_experts += n * n_used_;
                if (bell_) {   // what this thread does next (a recording, a moe() that waits for
                    bell_pump();   // the router) pumps beside its wait
                }
            } else if (moe(L, il, n)) {
                moe_add(n);
            }
        }
        if (replay && L.fixed && graph_part('t')) replayed(L.tail, rec, [&] { layer_tail(L, il, n); });
        else layer_tail(L, il, n);
        if (bell_ && card) ck(cudaEventRecord((cudaEvent_t) ev_bw_[il % kBellW], cs(st_)), "the doorbell's mark");
    }
    if (bell_) {   // the call's drain: the rings the pumps left pending, and the card past every bell_add
        bell_serve();
    }
    if (h_bell_) {   // the bell's trace: the first one-row steps, then the first windows.  The decode goes
        static int said = 0, winsaid = 0;   // windows of rows, and the token-only gate kept the live run silent
        const uint32_t rings = h_bell_->ring - ring0;   // the card rang this many times over the step
        if (n == 1) {
            if (said < 3) {
                ++said;
                std::fprintf(stderr,
                             "strata-poly: [bell] step: bell_ %d, card %d, rings %u of %d MoE, serve %.1f ms\n",
                             (int) bell_, (int) card, rings, n_moe_, bell_ms_);
            }
        } else if (winsaid < 2) {
            ++winsaid;
            std::fprintf(stderr,
                         "strata-poly: [bell] window: rows %d, bell_ %d, card %d, rings %u of %d MoE, "
                         "serve %.1f ms\n",
                         n, (int) bell_, (int) card, rings, n_moe_, bell_ms_);
        }
    }

    if (next_) {
        float* h = pass_rows(n);
        ck(cudaMemcpyAsync(h, r_, (size_t) n * r_row * sizeof(float), cudaMemcpyDeviceToHost, cs(st_)), "the next card");
        ck(cudaStreamSynchronize(cs(st_)), "the next card");
        next_->pass_ = h;
        next_->step(seqs, tokens, n);
    } else {
        output_rows(0, n, xn_);
        lin(output_, xn_, wlogits_, n);
        finish_logits(wlogits_, n);
        ck(cudaMemcpyAsync(h_wlogits_, wlogits_, (size_t) n * n_vocab_ * sizeof(float), cudaMemcpyDeviceToHost,
                           cs(st_)),
           "logits");
        ck(cudaStreamSynchronize(cs(st_)), "step");
    }
    if (dflash2_ && dspark_taps_n_ > 0) {
        for (const SpecGroup& g : groups)
            dflash2_->context(g.seq, dspark_taps_ + (size_t) g.first * dspark_taps_n_ * n_embd_, g.rows, g.at0, st_);
    }
    if (!spec) {
        for (const SpecGroup& g : groups) {
            const int64_t np = g.at0 + 1;
            if (g.seq == bound_) {
                pos_ = np;
                ahead_pos_ = -1;
            } else {
                Seq& q = seqs_[(size_t) g.seq];
                q.pos = np;
                q.ahead_pos = -1;
            }
        }
        stats_.tokens += n;
    } else {
        spec_groups_ = std::move(groups);
    }
    use(home);
}

void Engine::commit_spec(const int* keep, int n_sequences) {
    if (n_sequences != (int) spec_groups_.size() || (!keep && n_sequences > 0))
        throw std::logic_error("commit_spec: the keep counts do not match the last step_spec");
    for (int i = 0; i < n_sequences; ++i)
        if (keep[i] < 1 || keep[i] > spec_groups_[(size_t) i].rows)
            throw std::logic_error("commit_spec: keep is outside the rows fed");
    for (int i = 0; i < n_sequences; ++i) {
        const SpecGroup& g = spec_groups_[(size_t) i];
        const int64_t np = g.at0 + keep[i];
        if (g.seq == bound_) {
            pos_ = np;
            ahead_pos_ = -1;
        } else {
            Seq& q = seqs_[(size_t) g.seq];
            q.pos = np;
            q.ahead_pos = -1;
        }
        stats_.tokens += keep[i];
    }
    spec_groups_.clear();
}

void Engine::shift_rows(ptrdiff_t by) {
    const ptrdiff_t e = n_embd_;
    r_ += by * streams() * e;
    xn_ += by * e;
    fo_ += by * e;
    rl_ += by * n_expert_;
    xq_ = (uint8_t*) xq_ + by * (ptrdiff_t) kernels::native_q8_1_bytes(n_embd_);
    h_rl_ += by * n_expert_;
    h_x_ += by * e;
    h_cpu_ += by * e;
    at_ += by * 2;
    pos_ += by;
    if (tok_) tok_ += by;
}

// Pinned memory for n rows of the residual on their way to the next card.
float* Engine::pass_rows(int n) {
    if (h_pass_rows_ < n) {
        if (h_pass_) {
            host_allocs_.erase(std::find(host_allocs_.begin(), host_allocs_.end(), (void*) h_pass_));
            ck(cudaFreeHost(h_pass_), "freeing pinned memory");
            h_pass_ = nullptr;
        }
        h_pass_rows_ = std::max(n, rows_);
        h_pass_ = (float*) hmalloc((size_t) h_pass_rows_ * streams() * n_embd_ * sizeof(float), "pinned memory");
    }
    return h_pass_;
}

// The n rows of the residual a call from `pos` leaves in r_, to the next card, which reads them for its layers.
void Engine::hand_on(int64_t pos, int n, float* h) {
    ck(cudaMemcpyAsync(h, r_, (size_t) n * streams() * n_embd_ * sizeof(float), cudaMemcpyDeviceToHost, cs(st_)),
       "the next card");
    ck(cudaStreamSynchronize(cs(st_)), "the next card");
    next_->pass_ = h;
    next_->pass_at_ = pos;
}

// DBG(eagle3) STRATA_EAGLE_DUMP_DECODE=<dir>: the decode injects' rows as the trainer's v2 blocks
// (taps-decode-*.bin), PAIRED: a block holds two consecutive injects {pos0=P, n=2, tokens[P], tokens[P+1],
// rows P and P+1} - the trainer's label of row P is tokens[P+1], which only exists once the next inject
// happens.  The decode-time taps beside the read-time ones (the head was fine-tuned on the read's), so
// the offline eval names whether they differ.
void Engine::eagle_dump_decode_row(int64_t pos, int32_t token) {
    static FILE* dump = nullptr;
    static int64_t prev_pos = -1;
    static int32_t prev_token = 0;
    static std::vector<float> prev_row;             // [emb | taps] floats
    if (!dump) {
        const char* dd = std::getenv("STRATA_EAGLE_DUMP_DECODE");
        if (!dd || !*dd) return;
        char name[4096];
        const std::time_t now = std::time(nullptr);
        std::tm lt{};
#ifdef _WIN32
        localtime_s(&lt, &now);
#else
        localtime_r(&now, &lt);
#endif
        std::snprintf(name, sizeof name, "%s/taps-decode-%04d%02d%02d-%02d%02d%02d.bin", dd,
                      lt.tm_year + 1900, lt.tm_mon + 1, lt.tm_mday, lt.tm_hour, lt.tm_min, lt.tm_sec);
        dump = std::fopen(name, "wb");
        if (!dump) {
            std::fprintf(stderr, "strata-poly: the decode tap dump cannot be opened at %s\n", name);
            return;
        }
        const uint32_t hdr[5] = {0x50415445u /* "ETAP" */, 2u, (uint32_t) n_embd_,
                                 (uint32_t) dspark_taps_n_, 1u /* has_emb */};
        std::fwrite(hdr, sizeof hdr, 1, dump);
        std::fprintf(stderr, "strata-poly: the decode tap dump writes to %s\n", name);
    }
    ck(cudaStreamSynchronize(cs(st_)), "the decode dump sync");   // the taps are on st_
    std::vector<float> cur((size_t) (dspark_taps_n_ + 1) * n_embd_);
    for (int i = 0; i < n_embd_; ++i) cur[(size_t) i] = eagle_emb_[i];
    ck(cudaMemcpy(cur.data() + n_embd_, dspark_taps_, (size_t) dspark_taps_n_ * n_embd_ * sizeof(float),
                  cudaMemcpyDeviceToHost), "the decode dump taps");
    const auto bf16 = [](float f) {
        uint32_t u;
        std::memcpy(&u, &f, 4);
        u += 0x7FFFu + ((u >> 16) & 1u);   // round to nearest even
        return uint16_t(u >> 16);
    };
    if (prev_pos >= 0 && pos == prev_pos + 1) {
        // the pair (prev, this): the trainer's label of prev's row is this row's token
        const uint64_t pos0 = (uint64_t) prev_pos;
        const uint32_t rows = 2u;
        const int32_t toks[2] = {prev_token, token};
        std::fwrite(&pos0, sizeof pos0, 1, dump);
        std::fwrite(&rows, sizeof rows, 1, dump);
        std::fwrite(toks, sizeof(int32_t), 2, dump);
        for (const std::vector<float>* r : {&prev_row, &cur}) {
            std::vector<uint16_t> row(r->size());
            for (size_t i = 0; i < r->size(); ++i) row[i] = bf16((*r)[i]);
            std::fwrite(row.data(), sizeof(uint16_t), row.size(), dump);
        }
        std::fflush(dump);
    }
    prev_pos = pos;
    prev_token = token;
    prev_row = std::move(cur);
}

void Engine::eval(const int32_t* tokens, int n, bool want_logits) {
    OnCard here(device_, split_);
    // What the recorded launches hold so far, a line each time the context's room grows (room_key): the number
    // and the VRAM the instantiate left - the first number a retirement of the steps a conversation has left
    // would give back (STRATA_POLY_GRAPH_STATS=0 turns the line off).
    if (opt_.graphs && graph_n_ > 0 && room_key(n) != graph_bucket_) {
        static const bool on = [] {
            const char* v = std::getenv("STRATA_POLY_GRAPH_STATS");
            return !v || std::atoi(v) != 0;
        }();
        graph_bucket_ = room_key(n);
        if (on)
            std::fprintf(stderr, "[graphs] room %d (%d rows): %lld execs, %.1f MiB of VRAM\n", graph_bucket_,
                         room(n), graph_n_, (double) graph_bytes_ / 1048576.0);
    }
    run(tokens, n);
    // EAGLE-3: the drafter's cache follows the model's own steps - without these rows it would attend a
    // prompt with holes from the first generated token on.  Each row's state is staged where
    // keep_state(n) will read it (the per-row injects leave theirs in hidden_[0]).
    // The injects go BEFORE the rounds: a round's first step restores the fc(taps) of the row it starts
    // from, and that row is the one this call injects.  After the rounds it was the previous call's
    // row - one position behind - and every decode round named a degenerate token.
    // They also go BEFORE the next_ handoff: this card holds the head, and the handoff's early return
    // used to skip them - the decode injects never ran at all, and the round answered a frozen cache.
    { static int cond_dbg = 0;
      if (cond_dbg++ < 4)
        std::fprintf(stderr, "[eagle] run cond: eagle3 %d in_read %d taps_n %d (n %d)\n",
                     eagle3_ ? 1 : 0, in_read_ ? 1 : 0, dspark_taps_n_, n); }
    if (eagle3_ && !in_read_ && dspark_taps_n_ > 0) {
        for (int t = 0; t < n; ++t) {
            embed(tokens[t], eagle_emb_);
            ck(cudaMemcpyAsync(eagle3_->emb_dev(), eagle_emb_, (size_t) n_embd_ * sizeof(float),
                               cudaMemcpyHostToDevice, cs(st_)), "the eagle emb");
            ck(cudaStreamSynchronize(cs(st_)), "the eagle emb copy");   // the host row is reused below
            eagle3_->inject(dspark_taps_ + size_t(t) * dspark_taps_n_ * n_embd_, eagle3_->emb_dev(), pos_ + t, 1, st_);
            eagle3_->stage_state(t, st_);
            eagle_dump_decode_row(pos_ + t, tokens[t]);
        }
        dspark_last_n_ = n;
    }
    if (next_) {
        hand_on(pos_, n, pass_rows(n));
        next_->eval(tokens, n, want_logits);
        pos_ += n;
        stats_.tokens += n;
        return;
    }
    // The model's output: the last token's for the logits, and every token's for the draft block.
    if (want_logits || draft_) {
        const bool replay = opt_.graphs && n == 1 && want_logits && !opt_.dump && graph_part('l');
        const int m = draft_ ? n : 1;
        float* h = draft_ ? hn_ + n_embd_ : xn_;
        const auto tail = [&] {
            output_rows(n - m, m, h);
            dbg("out_norm", n_layer_, h, n_embd_);
            if (!want_logits) return;
            lin(output_, h + (size_t) (m - 1) * n_embd_, logits_, 1);
            finish_logits(logits_, 1);
            ck(cudaMemcpyAsync(h_logits_, logits_, (size_t) n_vocab_ * sizeof(float), cudaMemcpyDeviceToHost,
                               cs(st_)),
               "logits");
        };
        if (replay) {
            if (!tail_) tail_ = record(tail);
            ck(cudaGraphLaunch((cudaGraphExec_t) tail_, cs(st_)), "logits graph");
        } else {
            tail();
        }
        if (want_logits) ck(cudaStreamSynchronize(cs(st_)), "eval");
        if (want_logits) logit_probe(n);
    }
    // behind the logits: the caller has them while the card does this
    if (draft_) draft_rows(tokens, ahead_pos_ == pos_ && tokens[0] == ahead_tok_ ? 1 : 0, n);
    // the drafter's rings follow the tokens this call fed, after the head that needed no rows of them
    if (dflash2_ && !in_read_ && dspark_taps_n_ > 0) dflash2_->context(bound_, dspark_taps_, n, pos_, st_);
    pos_ += n;
    stats_.tokens += n;
}

// DSpark/EAGLE: after a tap layer's tail, the call's rows' streams collapse to one n_embd row a
// row (the drafter's fc reads a row's stack as one 3 * n_embd vector).  A read's last tap layer's
// rows ride to the host: the read goes through the layers call-major, so the device buffer holds
// one call's taps only, and the read's end injects them in batches from there.
void Engine::tap_capture(int il, int n) {
    if (!dspark_taps_) return;
    if (dflash2_) eagle_taps_ = 1;   // Muse-Glimmer's residual is one stream: its row itself
    // DBG(eagle3) STRATA_EAGLE_TAPS: which of the layer.s state the drafter's taps carry.  mix (the model's own
    // collapse of its streams, as its hidden states are made); mean (the streams averaged); s0..s3
    // (one stream as it lies).  A tap is n_embd values a row either way.
    if (eagle_taps_ < 0) {
        const char* v = std::getenv("STRATA_EAGLE_TAPS");
        // mix, the default: SGLang's EAGLE3 support for exactly this pair (deepseek-ai/DeepSeek-V4-Flash-
        // 0731 + this head, sgl-project/sglang PR #33344) appends
        // `self.hc_head(completed, self.hc_head_fn, self.hc_head_scale, self.hc_head_base)` where
        // completed = the layer's hc_post output - the hc_head of the completed state, not a mean.
        // (The target's own DSpark capture in inference/model.py is the different one: h.mean(dim=2);
        // SGLang asserts DSpark and EAGLE3 capture are never active together, and the head is EAGLE3.)
        eagle_taps_ = 5;
        if (v && (!strcmp(v, "mix") || !strcmp(v, "ffn") || !strcmp(v, "attn") ||
                  !strcmp(v, "layerffn") || !strcmp(v, "layerattn")))
            eagle_taps_ = 5;   // the architecture's own collapse (DeepSeek4 picks the weights by name)
        else if (v && !strcmp(v, "mean")) eagle_taps_ = 0;
        else if (v && v[0] == 's' && v[1] >= '0' && v[1] <= char('0' + streams() - 1)) eagle_taps_ = 1 + (v[1] - '0');
    }
    for (int i = 0; i < dspark_taps_n_; ++i)
        if (dspark_tap_layers_[i] == il) {
            if (eagle_taps_ == 5)
                tap_state_mix(il, n, dspark_taps_ + size_t(i) * n_embd_, dspark_taps_n_ * n_embd_);
            else if (eagle_taps_ == 0)
                hc_mean(r_, dspark_taps_ + size_t(i) * n_embd_, n_embd_, n, dspark_taps_n_ * n_embd_, st_);
            else   // the stream's own n_embd values, copied row by row out of the stacked streams
                ck(cudaMemcpy2DAsync(dspark_taps_ + size_t(i) * n_embd_, size_t(dspark_taps_n_) * n_embd_ * 4,
                                     r_ + size_t(eagle_taps_ - 1) * n_embd_, size_t(streams()) * n_embd_ * 4,
                                     size_t(n_embd_) * 4, n, cudaMemcpyDeviceToDevice, cs(st_)),
                   "a tap stream");
            // The read's calls may visit the layers call-major (the early path) or layer-major (the staged one):
            // the row's place in the read is its position from the read's start, which both orders give.
            if (in_read_ && taps_host_) {
                const int64_t off = pos_ - taps_pos0_;
                if (off >= 0 && off + n <= taps_rows_)
                    // the device buffer is [row][tap][n_embd]: tap i's rows sit a dspark_taps_n_ * n_embd
                    // stride apart - a contiguous copy here would sweep the neighbouring taps and rows into
                    // the plane (the read's calls are 2048 rows wide; the decode's 1-row calls never saw it)
                    ck(cudaMemcpy2DAsync(taps_host_ + (size_t(i) * taps_rows_ + (size_t) off) * n_embd_,
                                         size_t(n_embd_) * sizeof(float),
                                         dspark_taps_ + size_t(i) * n_embd_,
                                         size_t(dspark_taps_n_) * n_embd_ * sizeof(float),
                                         size_t(n_embd_) * sizeof(float), n, cudaMemcpyDeviceToHost, cs(st_)),
                       "the taps to the host");
            }
            break;
        }
}

// A dense architecture's layer end: its head left the layer's residual in r_, where the DFlash-2 taps read it.
void Engine::dense_tap(int il, int n) {
    if (dflash2_) tap_capture(il, n);
}

// A layer for n tokens, as run() hands it to the card when nothing is replayed or printed.
void Engine::layer(int il, int n) {
    Layer& L = layers_[(size_t) il];
    layer_head(L, il, n);
    if (!L.moe) {
        dense_tap(il, n);
        return;
    }
    if (batched(L, n)) {
        moe_rows(L, il, n);
    } else {
        ck(cudaEventRecord((cudaEvent_t) ev_, cs(st_)), "router");
        moe_shared(L, il, n);
        if (moe(L, il, n)) moe_add(n);
    }
    layer_tail(L, il, n);
    tap_capture(il, n);
}

// A prompt's tokens in the calls eval() would get, max_rows() at a time.  With experts outside the cache, each
// call copies every layer's through the staging buffer, which is most of what reading a prompt takes.  So the
// calls go through a layer one after the other before any goes on to the next, and the second one finds the
// layer's experts where the first one's copy left them (moe_rows()).  A call's tokens meet what they met in a
// call of their own, in the same order, so the result is eval()'s.  But a call under stage_ahead tokens takes
// those experts too, which on its own it would not, and its sums are split as a larger call's.  A read of fewer
// than stage_ahead tokens is the calls themselves: the copy of every layer's experts took a second, where its
// calls copy the experts they route to.
//
// All a call needs kept from one layer to the next is its rows of the residual.  r_ holds two calls' rows.  With
// more calls, a call's rows go to host memory when the card is done with them and come back before the call's
// turn at the next layer, in the half of r_ the call two before it has left: both copies are on a stream of
// their own, beside the card's work on the call between.
//
// A checkpoint inside the read (a mark) is taken a layer at a time: when a layer has run the tokens before it,
// the layer's state is what save_state() would find there, and it is copied before the next call changes it.
bool Engine::read(const int32_t* tokens, int n, const Mark* marks, int n_marks,
                  const std::function<bool(int, int)>* turn) {
    if (n < 1 || n > read_rows_) throw std::logic_error("read takes 1 to max_read() tokens");
    for (const Image& im : images_)
        if (im.at < pos_ + n && im.at + im.n > pos_)
            throw std::logic_error("read takes no rows of a picture: eval() does, a picture a call");
    for (int k = 0; k < n_marks; ++k)
        if (marks[k].at <= (k ? marks[k - 1].at : 0) || marks[k].at >= n)
            throw std::logic_error("read: the marks rise, above 0 and below the tokens read");

    // the calls: up to max_rows() tokens each, and none across a mark
    calls_.clear();
    for (int at = 0, k = 0; at < n;) {
        const int m = std::min(rows_, (k < n_marks ? marks[k].at : n) - at);
        const bool ends = k < n_marks && at + m == marks[k].at;
        calls_.push_back({at, m, ends ? k : -1});
        at += m;
        k += ends;
    }
    const int n_calls = (int) calls_.size();
    in_read_ = true;   // the batches below count their routing into heat_ (moe_rows), for the read's staging
    read_fill_hold_ = false;
    if (read_fill_ && !recent_.empty()) std::fill(recent_.begin(), recent_.end(), 0.f);   // the fill: this request only
                       // and for the cache at the read's end
    // DSpark/EAGLE: the read's taps ride to the host (the layer-major order rewrites the device
    // buffer per call); the read's end injects them in batches.  The buffer indexes READ-RELATIVE
    // rows: a prompt arrives in chunks, and pos_ inside the read is the chunk's absolute start.
    // DFlash-2's early (call-major) path feeds the drafter right after each call, from the device buffer:
    // a long prompt never needs the taps' host copy.
    const bool early = n_calls == 1 || !mmq_ || all_cached() || n < opt_.stage_ahead;
    if ((eagle3_ || (dflash2_ && !early)) && dspark_taps_n_) {
        taps_pos0_ = pos_;
        taps_rows_ = n;
        tap_row_ = 0;
        tap_row_slot_ = -1;
        taps_host_ = (float*) std::malloc(size_t(dspark_taps_n_) * size_t(n) * n_embd_ * sizeof(float));
        if (!taps_host_) throw std::runtime_error("the drafter's taps host buffer ran out of memory");
    }
    OnCard here(device_, split_);
    cover(pos_ + n);
    // On several cards, each reads through its own layers and hands the rows on, and `turn` hears of a card's
    // turns as its share of the model's layers: [lo_, to).
    const std::function<bool(int, int)>* asked = turn;
    std::function<bool(int, int)> share;
    const auto share_to = [&](int to) {
        if (!asked || (lo_ == 0 && to == n_layer_)) return asked;   // all of them
        share = [&, to](int done, int of) { return (*asked)(lo_ * of + done * (to - lo_), n_layer_ * of); };
        return (const std::function<bool(int, int)>*) &share;
    };
    if (early) {
        turn = share_to(n_layer_);   // eval() takes the calls through the cards after this one
        // On several cards the next one takes a call on a thread of its own, while this one runs the call after
        // it.  Each card runs the calls as eval() does, in the same order.
        Behind behind;
        for (int c = 0; c < n_calls; ++c) {
            const Call& call = calls_[(size_t) c];
            const int64_t call_pos = pos_;
            if (next_) {
                run(tokens + call.at, call.m);
                behind.wait();
                hand_on(pos_, call.m, pass_rows(call.m));
                behind.go([this, t = tokens + call.at, m = call.m] { next_->eval(t, m, false); });
                pos_ += call.m;
                stats_.tokens += call.m;
            } else {
                eval(tokens + call.at, call.m, false);
            }
            if (dflash2_ && !next_) dflash2_->context(bound_, dspark_taps_, call.m, call_pos, st_);
            if (call.mark >= 0 && marks[call.mark].state) {
                behind.wait();
                save_state(marks[call.mark].state);
            }
            if (turn && c + 1 < n_calls && !(*turn)(c + 1, n_calls)) {
                behind.wait();
                std::free(taps_host_);
                taps_host_ = nullptr;
                in_read_ = false;   // a bailed read ends here too: the decode evals must not be mistaken for reads
                return false;
            }
        }
        behind.wait();
        // the read's end is the read's end on this path too: the injection below used to live only on the
        // long read's path, and every prompt of one call's rows (and every read's last short chunk) left
        // the drafter's cache without its rows - the decode then attended rows that were never written
        eagle_read_tail(tokens, n);
        in_read_ = false;   // the early path's own end: without it the decode evals are mistaken for reads,
                            // the decode injects never ran, and every round answered a frozen cache
        return true;
    }
    widen_stage();
    turn = share_to(hi_);
    if (pos_ + n > opt_.max_context)
        throw std::runtime_error("the context is full (" + std::to_string(opt_.max_context) + " tokens)");

    // A long prompt is read a chunk at a time, and the chunk before may still be running its last layers.  The
    // card's own work needs no wait - it is ordered on st_ - and only this read's copies into r_ (rs_) must stay
    // behind that tail: the event it left says so without the host waiting for it, and the chunk's embeddings and
    // uploads overlap the tail instead of following it.  No event (the first read, or one that failed) or an
    // expert swap in flight (the cache cannot change under what still reads it) drains the stream as this always
    // did.
    bool tail = false;
    if (ev_tail_ && opt_.read_overlap > 0) {
        const cudaError_t asked = cudaEventQuery((cudaEvent_t) ev_tail_);
        if (asked != cudaSuccess && asked != cudaErrorNotReady) ck(asked, "read");
        tail = asked == cudaErrorNotReady;
        if (tail) ck(cudaStreamWaitEvent(cs(rs_), (cudaEvent_t) ev_tail_, 0), "read");
    }
    if (!tail || n_swap_ > 0) ck(cudaStreamSynchronize(cs(st_)), "read");
    if (n_swap_ > 0) follow(0);
    const size_t e_row = (size_t) n_embd_, r_row = (size_t) streams() * e_row, r_bytes = r_row * sizeof(float);
    const size_t part = (size_t) std::max(streams(), draft_ ? 3 : 1) * rows_ * e_row;   // a call's rows of r_
    const float scale = embed_scale();
    float* const r0 = r_;
    const int64_t pos0 = pos_;
    const bool host = n_calls > 2;
    if (host && h_res_rows_ < n) {   // for this read's tokens and some more, so that a longer one seldom asks again
        if (h_res_) {
            host_allocs_.erase(std::find(host_allocs_.begin(), host_allocs_.end(), (void*) h_res_));
            ck(cudaFreeHost(h_res_), "freeing pinned memory");
            h_res_ = nullptr;
        }
        h_res_rows_ = std::min(read_rows_, (n + 4095) / 4096 * 4096);
        h_res_ = (float*) hmalloc((size_t) h_res_rows_ * r_bytes, "pinned memory");
    }
    const auto home = [&](int c) { return h_res_ + (size_t) calls_[(size_t) c].at * r_row; };
    const auto half = [&](int c) { return r0 + (size_t) (host ? c % 2 : c) * part; };
    // call c's rows back into its half of r_, behind whatever the stream has there of the half's last call
    const auto fetch = [&](int c) {
        ck(cudaMemcpyAsync(half(c), home(c), (size_t) calls_[(size_t) c].m * r_bytes, cudaMemcpyHostToDevice,
                           cs(rs_)),
           "read");
        ck(cudaEventRecord((cudaEvent_t) ev_in_[c % 2], cs(rs_)), "read");
    };
    for (int c = 0; c < n_calls; ++c) {
        const Call& call = calls_[(size_t) c];
        float* rows = host ? home(c) : h_r_;
        if (pass_)
            std::memcpy(rows, pass_ + (size_t) (pos0 + call.at - pass_at_) * r_row, (size_t) call.m * r_bytes);
        for (int t = 0; t < call.m && !pass_; ++t) {
            float* r = rows + (size_t) t * r_row;
            if (!input(tokens[call.at + t], pos0 + call.at + t, r) && scale != 1.f)
                for (size_t i = 0; i < e_row; ++i) r[i] *= scale;
            for (int h = 1; h < streams(); ++h) std::memcpy(r + (size_t) h * e_row, r, e_row * sizeof(float));
        }
        if (host) continue;
        ck(cudaMemcpyAsync(half(c), h_r_, (size_t) call.m * r_bytes, cudaMemcpyHostToDevice, cs(st_)), "embed");
        ck(cudaStreamSynchronize(cs(st_)), "embed");   // h_r_ is filled again
    }
    if (host) {
        fetch(0);
        fetch(1);
    }
    // a turn for each layer, and one for the model's output, which the draft block keeps a row of
    const int turns = hi_ - lo_ + (draft_ ? 1 : 0);
    // A checkpoint's layers are copied in the stream, behind the call before it and ahead of the next one's turn
    // at the layer, so the card goes on.  They go to pinned memory, at the card's speed, and to their states
    // after the read; a checkpoint without a buffer goes straight to its state, behind a stream sync, as before.
    const std::vector<uint8_t*> staged = stage_marks(marks, n_marks);
    shared_ahead_ = true;
    try {
        for (int k = 0; k < turns; ++k) {
            const int il = lo_ + k;
            // Between two turns the caller may give the read up.  The layers so far have the read's tokens in
            // their state and the others have not: the sequence cannot go on from here, nor from where it was.
            if (turn && k > 0 && !(*turn)(k, turns)) {
                if (host) ck(cudaStreamSynchronize(cs(rs_)), "read");
                ck(cudaStreamSynchronize(cs(st_)), "read");
                if (ev_tail_) ck(cudaEventRecord((cudaEvent_t) ev_tail_, cs(st_)), "read");
                shared_ahead_ = false;
                r_ = r0;
                pos_ = pos0;
                std::free(taps_host_);
                taps_host_ = nullptr;
                return false;
            }
            for (int c = 0; c < n_calls; ++c) {
                const Call& call = calls_[(size_t) c];
                r_ = half(c);
                pos_ = pos0 + call.at;
                tok_ = tokens + call.at;
                if (host) ck(cudaStreamWaitEvent(cs(st_), (cudaEvent_t) ev_in_[c % 2], 0), "read");
                // Prompt skip (STRATA_POLY_PROMPT_SKIP): a call wholly further than skip_rows_ from the
                // read's end stops before the window-only layers - the answer never attends those rows there
                // (the window is shorter than the distance), so their deep states are never read.
                const bool skip = skip_rows_ > 0 && il < n_layer_ && il >= window_only_from() &&
                                  pos0 + call.at + call.m <= pos0 + n - skip_rows_;
                if (il < n_layer_) {
                    if (!skip) layer(il, call.m);
                } else {
                    output_rows(0, call.m, hn_ + n_embd_);
                    draft_rows(tokens + call.at, ahead_pos_ == pos_ && tokens[call.at] == ahead_tok_ ? 1 : 0, call.m);
                    ++read_draft_calls_;
                }
                if (uint8_t* state = call.mark >= 0 ? marks[call.mark].state : nullptr) {
                    uint8_t* const to = staged[(size_t) call.mark] ? staged[(size_t) call.mark] : state;
                    const bool in_stream = to != state;
                    if (!in_stream) ck(cudaStreamSynchronize(cs(st_)), "read");
                    const int64_t pos = pos_ + call.m;
                    if (il < n_layer_ && !skip) {
                        if (in_stream) save_layer_async(il, pos, to);
                        else save_layer(il, pos, to);
                    }
                    if (k == turns - 1) {   // what no turn is for: a layer behind the model's, the last output
                        for (int j = n_layer_; j < (int) layers_.size(); ++j) {
                            if (in_stream) save_layer_async(j, pos, to);
                            else save_layer(j, pos, to);
                        }
                        save_last(to, in_stream);
                    }
                }
                // The card's work on the next call starts now.  This call's rows leave beside it, unless this was
                // the last turn, and the half is the next call's that uses it: the one two on, or the one with
                // this half at the next turn.  After the last turn the next card reads them.
                const bool last = k == turns - 1, out = last && next_;
                if (!host || (last && c + 2 >= n_calls && !out)) continue;
                ck(cudaEventRecord((cudaEvent_t) ev_out_[c % 2], cs(st_)), "read");
                ck(cudaStreamWaitEvent(cs(rs_), (cudaEvent_t) ev_out_[c % 2], 0), "read");
                if (!last || out)
                    ck(cudaMemcpyAsync(home(c), half(c), (size_t) call.m * r_bytes, cudaMemcpyDeviceToHost,
                                       cs(rs_)),
                       "read");
                if (!last || c + 2 < n_calls) fetch(c + 2 < n_calls ? c + 2 : c % 2);
            }
        }
        if (host) ck(cudaStreamSynchronize(cs(rs_)), "read");
        if (next_ && !host) {   // the rows are in r_, a call's in each half
            float* h = pass_rows(n);
            for (int c = 0; c < n_calls; ++c)
                ck(cudaMemcpyAsync(h + (size_t) calls_[(size_t) c].at * r_row, half(c), calls_[(size_t) c].m * r_bytes,
                                   cudaMemcpyDeviceToHost, cs(st_)),
                   "the next card");
            ck(cudaStreamSynchronize(cs(st_)), "the next card");
        }
        // The staged checkpoints' copies are in the stream: wait for the read's own work and give each
        // checkpoint its bytes.  The turns loop wrote every layer's slice for every marked call, so a staged
        // buffer is whole; what the skip left out is rows no restore attends (the window is shorter than the
        // distance), as with the direct copies.
        bool staged_any = false;
        for (int m = 0; m < n_marks; ++m) staged_any = staged_any || staged[(size_t) m] != nullptr;
        if (staged_any) {
            ck(cudaStreamSynchronize(cs(st_)), "read");
            for (int m = 0; m < n_marks; ++m)
                if (staged[(size_t) m]) std::memcpy(marks[m].state, staged[(size_t) m], card_state_bytes());
        }
        // What the read leaves running on st_ is its tail: the event tells the next read's copies where to stop,
        // and is fresh even when nothing at all is behind it.
        if (ev_tail_) ck(cudaEventRecord((cudaEvent_t) ev_tail_, cs(st_)), "read");
    } catch (...) {
        if (host) cudaStreamSynchronize(cs(rs_));
        cudaStreamSynchronize(cs(st_));
        if (ev_tail_) ck(cudaEventRecord((cudaEvent_t) ev_tail_, cs(st_)), "read");
        shared_ahead_ = false;
        in_read_ = false;   // what the read counted stays counted: a read that comes again counts it anew
        r_ = r0;
        pos_ = pos0;
        throw;
    }
    shared_ahead_ = false;
    in_read_ = false;
    // What the read routed to warms the cache between requests - nothing moved while the prompt was read, the
    // measurement that kept reads from counting stands: the counts fold into recent_, and follow() brings the
    // prompt's busiest experts in over cached ones the answer uses less, at its own pace (its uploads, its
    // stream, its gain rule).  use_ counted the routing all along; the profile the run writes knows the prompt's
    // experts too.  --read-heat 0 leaves the counts out.
    if ((opt_.read_heat != 0 || read_fill_) && !heat_.empty() && !recent_.empty())
        for (size_t i = 0; i < heat_.size(); ++i) {
            if (heat_[i] > 0) recent_[i] += (float) std::min<int64_t>(heat_[i], kSwapHeat);
            heat_[i] = 0;
        }
    // The answer's first windows route like the read's tail: the last call's routes fold into recent_ whatever
    // --read-heat says (that switch governs the staging's order and the cache's take at the read's end; the
    // decode's trades need the signal even with it off - on a cold start recent_ has nothing else, and the
    // first windows wait on routes that have not happened yet), and one trade pass goes out now - its uploads
    // stream on the swap stream while the first windows compute.
    static const bool warm_dbg = std::getenv("STRATA_POLY_STAGE2_DEBUG") != nullptr;
    if (n_swap_ > 0 && !freeze_experts_ && !recent_.empty() && !warm_heat_.empty()) {
        int folded = 0;
        for (size_t i = 0; i < warm_heat_.size(); ++i) {
            if (warm_heat_[i] > 0) {
                recent_[i] += (float) std::min<int64_t>(warm_heat_[i], kSwapHeat);
                ++folded;
            }
            warm_heat_[i] = 0;
        }
        warm_last_il_ = -1;
        trade_experts();
        if (warm_dbg)
            std::fprintf(stderr, "[warm] the read's tail folded %d experts into recent_, the trades asked\n",
                         folded);
    }
    if (read_fill_ && n_swap_ > 0 && !freeze_experts_) {
        // The answer's cache, from the prompt's own routing, before the first answer token.  The read's
        // counts are the request's (the same prompt routes the same, and they started clean at the read),
        // so the answer is a function of the request; a pass fills every free upload slot and the next asks
        // the rest, and the read itself streamed those experts' bytes - the copies land from the page cache.
        // After it the cache holds: follow() neither trades nor decays while the answer is written.
        int moved = 0, passes = 0, asked = 0;
        for (; passes < 8; ++passes) {
            asked = trade_experts();
            if (asked == 0) break;
            settle_swaps();
            moved += asked;
        }
        read_fill_hold_ = true;
        if (warm_dbg)
            std::fprintf(stderr, "[warm] read-fill: %d experts into the cache in %d passes, it holds now\n",
                         moved, passes);
    }
    // DSpark/EAGLE: the read's rows' taps rode to the host (the layer-major order); the drafter's
    // cache rows fill in batches here - the decode's draft rounds then attend them.  Both read paths
    // (the staged one and the early return above) end in the same tail.
    eagle_read_tail(tokens, n);
    r_ = r0;
    pos_ = pos0;
    if (next_) {
        next_->pass_ = host ? h_res_ : h_pass_;
        next_->pass_at_ = pos0;
        std::vector<Mark> on(marks, marks + n_marks);   // the next card's part of each state is after this one's
        for (Mark& m : on)
            if (m.state) m.state += card_state_bytes();
        if (!next_->read(tokens, n, on.data(), n_marks, asked)) return false;
    }
    pos_ = pos0 + n;
    stats_.tokens += n;
    mark_buffers();   // between reads: the next read's checkpoints all go through pinned memory
    return true;
}

// The read's end, both paths': the taps rode to the host during the read (the layer-major order), and
// here they fill the drafter's cache in batches - the decode's draft rounds then attend them.  This used
// to live only at the staged read's tail, and the early path (a read of one call's rows: every short
// prompt, and every long read's last short chunk) returned before it - the cache kept only the chunks
// that filled whole calls, the decode attended rows that were never written, and the head's answers
// stopped depending on the context (the last chunk is the decode's nearest context, the very rows a
// draft round weighs most).
void Engine::eagle_read_tail(const int32_t* tokens, int n) {
    ++eagle_reads_;   // the draft probes count a fresh phase from here (a prompt read or a continuation)
    const bool dumping = std::getenv("STRATA_EAGLE_DUMP_TAPS") != nullptr;   // the row embeddings ride out
    std::vector<float> dump_emb;
    if (dumping) dump_emb.reserve((size_t) n * n_embd_);
    if (eagle3_ && taps_host_) {
        // the D2H rides at the tap layers are async: everything below reads the planes on the host
        // and the block is freed at the read's end - both need the copies landed.  A copy still in
        // flight into a freed block is heap corruption, the "double free or corruption" class (the
        // teach metric's own syncs masked this in the diag runs; the production, without them, hit it).
        ck(cudaStreamSynchronize(cs(st_)), "the taps' ride");
        float* emb_stage = (float*) std::malloc(size_t(rows_) * n_embd_ * sizeof(float));
        if (!emb_stage) throw std::runtime_error("the eagle3 injection's staging ran out of memory");
        std::vector<float> taps_stage(size_t(rows_) * dspark_taps_n_ * n_embd_);
        for (int64_t p = 0; p < n; p += rows_) {
            const int m = int(std::min<int64_t>(rows_, n - p));
            // the host planes are per tap; the fc reads a row's taps back to back
            for (int r = 0; r < m; ++r)
                for (int tp = 0; tp < dspark_taps_n_; ++tp)
                    std::memcpy(taps_stage.data() + (size_t(r) * dspark_taps_n_ + tp) * n_embd_,
                                taps_host_ + ((size_t) tp * taps_rows_ + (size_t) (p + r)) * n_embd_,
                                size_t(n_embd_) * sizeof(float));
            ck(cudaMemcpyAsync(dspark_taps_, taps_stage.data(), size_t(m) * dspark_taps_n_ * n_embd_ * sizeof(float),
                               cudaMemcpyHostToDevice, cs(st_)),
               "the taps back");
            for (int t = 0; t < m; ++t) embed(tokens[p + t], emb_stage + (size_t) t * n_embd_);
            if (dumping)   // the row embeddings for the tap dump (the head has no table of its own)
                dump_emb.insert(dump_emb.end(), emb_stage, emb_stage + (size_t) m * n_embd_);
            ck(cudaMemcpyAsync(eagle3_->emb_dev(), emb_stage, size_t(m) * n_embd_ * sizeof(float),
                               cudaMemcpyHostToDevice, cs(st_)), "the eagle embs");
            eagle3_->inject(dspark_taps_, eagle3_->emb_dev(), taps_pos0_ + p, m, st_);
        }
        std::free(emb_stage);
    }
    // DFlash-2: the read's rows, row-major [row][tap][n_embd], through the drafter's fc and each layer's k/v into
    // its rings at the read's positions.
    if (dflash2_ && taps_host_) {
        ck(cudaStreamSynchronize(cs(st_)), "the taps' ride");
        const int chunk = std::min(rows_, 64);
        std::vector<float> stage((size_t) chunk * dspark_taps_n_ * n_embd_);
        for (int64_t p = 0; p < n; p += chunk) {
            const int m = int(std::min<int64_t>(chunk, n - p));
            for (int r = 0; r < m; ++r)
                for (int tp = 0; tp < dspark_taps_n_; ++tp)
                    std::memcpy(stage.data() + ((size_t) r * dspark_taps_n_ + tp) * n_embd_,
                                taps_host_ + ((size_t) tp * taps_rows_ + (size_t) (p + r)) * n_embd_,
                                size_t(n_embd_) * sizeof(float));
            ck(cudaMemcpyAsync(dspark_taps_, stage.data(), size_t(m) * dspark_taps_n_ * n_embd_ * sizeof(float),
                               cudaMemcpyHostToDevice, cs(st_)),
               "the taps back");
            ck(cudaStreamSynchronize(cs(st_)), "the taps back");
            dflash2_->context(bound_, dspark_taps_, m, taps_pos0_ + p, st_);
        }
    }
    // STRATA_EAGLE_DUMP_TAPS=<dir>: this read's rows as one training block of the head's fine-tune -
    // {pos0, n, tokens[n], taps[n][3][n_embd] bf16}.  The taps ride in the host's [tap][row] planes;
    // the block writes them row-major ([row][tap][embd], the fc's own order).  The inject above synced
    // the stream, so the planes are settled.  The label of row r is tokens[r + 1]; a block's last row
    // has none (the trainer drops it).  ~24.6 KB a row: 1M tokens ~ 25 GB.
    if (const char* dd = std::getenv("STRATA_EAGLE_DUMP_TAPS"); dd && *dd && taps_host_ && n > 0) {
        static FILE* dump = nullptr;
        if (!dump) {
            char name[4096];
            const std::time_t now = std::time(nullptr);
            std::tm lt{};
#ifdef _WIN32
            localtime_s(&lt, &now);
#else
            localtime_r(&now, &lt);
#endif
            std::snprintf(name, sizeof name, "%s/taps-%04d%02d%02d-%02d%02d%02d.bin", dd, lt.tm_year + 1900,
                          lt.tm_mon + 1, lt.tm_mday, lt.tm_hour, lt.tm_min, lt.tm_sec);
            dump = std::fopen(name, "wb");
            if (!dump) {
                std::fprintf(stderr, "strata-poly: the tap dump cannot be opened at %s\n", name);
            } else {
                const uint32_t hdr[5] = {0x50415445u /* "ETAP" */, 2u, (uint32_t) n_embd_,
                                         (uint32_t) dspark_taps_n_, 1u /* has_emb */};
                std::fwrite(hdr, sizeof hdr, 1, dump);
                std::fprintf(stderr, "strata-poly: the tap dump writes to %s\n", name);
            }
        }
        if (dump) {
            static long long blocks = 0;
            const uint64_t pos0 = (uint64_t) taps_pos0_;
            const uint32_t rows = (uint32_t) n;
            std::fwrite(&pos0, sizeof pos0, 1, dump);
            std::fwrite(&rows, sizeof rows, 1, dump);
            std::fwrite(tokens, sizeof(int32_t), (size_t) n, dump);
            std::vector<uint16_t> row((size_t) (dspark_taps_n_ + 1) * n_embd_);   // [embs | taps] bf16
            const auto bf16 = [](float f) {
                uint32_t u;
                std::memcpy(&u, &f, 4);
                u += 0x7FFFu + ((u >> 16) & 1u);   // round to nearest even
                return uint16_t(u >> 16);
            };
            for (int r = 0; r < n; ++r) {
                if (dumping)
                    for (int i = 0; i < n_embd_; ++i)
                        row[(size_t) i] = bf16(dump_emb[(size_t) r * n_embd_ + i]);
                for (int tp = 0; tp < dspark_taps_n_; ++tp) {
                    const float* src = taps_host_ + ((size_t) tp * taps_rows_ + (size_t) r) * n_embd_;
                    for (int i = 0; i < n_embd_; ++i)
                        row[(size_t) (tp + 1) * n_embd_ + i] = bf16(src[i]);
                }
                std::fwrite(row.data(), sizeof(uint16_t), row.size(), dump);
            }
            std::fflush(dump);
            ++blocks;
            std::fprintf(stderr, "[eagle] tap dump: block %lld, %d rows at pos %lld\n", blocks, n,
                         (long long) taps_pos0_);
        }
    }
    // DBG(eagle3) STRATA_EAGLE_TEACH=<stride>: the head is asked on positions whose answer the prompt
    // already holds - state at p and the embedding of p+1 must name token p+2.  A real accuracy figure
    // for the head, with no generation and no policy in the way.
    if (const char* tv = std::getenv("STRATA_EAGLE_TEACH"); tv && eagle3_ && taps_host_) {
        const int stride = std::max(1, std::atoi(tv));
        const size_t e = (size_t) n_embd_;
        long long hit = 0, tot = 0, self_hit = 0, rec_hit = 0;
        // DBG(eagle3) STRATA_EAGLE_TEACH_PERM=1: the three taps in every order, on the same positions -
        // the only way to tell a wrong order from a wrong collapse (the fc self-check cannot)
        const bool perms = std::getenv("STRATA_EAGLE_TEACH_PERM") != nullptr;
        const int perms6[6][3] = {{0, 1, 2}, {0, 2, 1}, {1, 0, 2}, {1, 2, 0}, {2, 0, 1}, {2, 1, 0}};
        long long ph[6] = {0, 0, 0, 0, 0, 0};
        long long ptot = 0;
        for (int64_t p = stride; p + 2 < n; p += stride) {
            if (perms) {
                std::vector<float> one((size_t) 3 * e);
                for (int tp = 0; tp < dspark_taps_n_; ++tp)
                    std::memcpy(one.data() + (size_t) tp * e,
                                taps_host_ + ((size_t) tp * taps_rows_ + (size_t) p) * e, e * sizeof(float));
                for (int k = 0; k < 6; ++k) {
                    for (int tp = 0; tp < 3; ++tp)
                        ck(cudaMemcpyAsync(dspark_taps_ + (size_t) tp * e,
                                           one.data() + (size_t) perms6[k][tp] * e, e * sizeof(float),
                                           cudaMemcpyHostToDevice, cs(st_)),
                           "teach perm taps");
                    embed(tokens[p], eagle_emb_);
                    // the row sits at its ABSOLUTE position (taps_pos0_ + p): the draft cache holds the
                    // read's rows at their absolute positions, and a chunk-local p here put every chunk
                    // past the first one rope out of phase and clobbered a valid cache row
                    const float* lg = eagle3_->teacher_step(dspark_taps_, eagle_emb_, taps_pos0_ + p, st_);
                    likeliest(lg, eagle3_->dvocab(), h_guess_, st_);
                    ck(cudaStreamSynchronize(cs(st_)), "teach perm run");
                    if (eagle3_->d2t(h_guess_->token) == tokens[p + 1]) ++ph[k];
                }
                ++ptot;
                continue;
            }
            for (int tp = 0; tp < dspark_taps_n_; ++tp)
                ck(cudaMemcpyAsync(dspark_taps_ + (size_t) tp * e,
                                   taps_host_ + ((size_t) tp * taps_rows_ + (size_t) p) * e, e * sizeof(float),
                                   cudaMemcpyHostToDevice, cs(st_)),
                   "teach taps");
            // what EAGLE is trained on: the state at p with the embedding of the SAME token, naming p+1
            embed(tokens[p], eagle_emb_);
            const float* lg_s = eagle3_->teacher_step(dspark_taps_, eagle_emb_, taps_pos0_ + p, st_);
            likeliest(lg_s, eagle3_->dvocab(), h_guess_, st_);
            ck(cudaStreamSynchronize(cs(st_)), "teach self");
            ++tot;
            if (eagle3_->d2t(h_guess_->token) == tokens[p + 1]) ++self_hit;
            // and the draft's OWN recursion, the chain the decode rounds run: the self-pair's residual
            // (hidden_, left by its teacher_step) feeds the row (emb tokens[p+1], h_draft) at p+1, which
            // must name p+2 - the second pair below uses the TARGET's state instead of h_draft, so the
            // two numbers name whether the recursion itself carries the signal
            eagle3_->rewind(taps_pos0_ + p + 1);
            const float* lg_r = eagle3_->draft_logits(tokens[p + 1], eagle_emb_, st_);
            likeliest(lg_r, eagle3_->dvocab(), h_guess_, st_);
            ck(cudaStreamSynchronize(cs(st_)), "teach recursion");
            if (eagle3_->d2t(h_guess_->token) == tokens[p + 2]) ++rec_hit;
            // and the pair the draft rounds build now: the state at p with the NEXT token's embedding -
            // the row sits at p + 1 (absolute), where the round's own row would sit
            embed(tokens[p + 1], eagle_emb_);
            const float* lg = eagle3_->teacher_step(dspark_taps_, eagle_emb_, taps_pos0_ + p + 1, st_);
            likeliest(lg, eagle3_->dvocab(), h_guess_, st_);
            ck(cudaStreamSynchronize(cs(st_)), "teach");
            if (eagle3_->d2t(h_guess_->token) == tokens[p + 2]) ++hit;
        }
        if (perms) {
            std::fprintf(stderr, "[eagle] TEACH PERM over %lld positions:", ptot);
            for (int k = 0; k < 6; ++k)
                std::fprintf(stderr, " %d%d%d=%.0f%%", perms6[k][0], perms6[k][1], perms6[k][2],
                             ptot ? 100.0 * double(ph[k]) / double(ptot) : 0.0);
            std::fprintf(stderr, "\n");
        }
        std::fprintf(stderr, "[eagle] TEACH: (emb p, h p) -> p+1 %lld of %lld (%.1f%%); (emb p+1, h p) -> p+2 "
                             "%lld of %lld (%.1f%%); the draft's own recursion -> p+2 %lld of %lld (%.1f%%)\n",
                     self_hit, tot, tot ? 100.0 * double(self_hit) / double(tot) : 0.0, hit, tot,
                     tot ? 100.0 * double(hit) / double(tot) : 0.0, rec_hit, tot,
                     tot ? 100.0 * double(rec_hit) / double(tot) : 0.0);
    }
    std::free(taps_host_);
    taps_host_ = nullptr;
}

// The tokens of a window of t that leave the recurrent state as it is after them: each but the last when there
// is a place for each, else as many as there are places, the first token among them and the others spread over
// the window.
unsigned Engine::snap_tokens(int t) const {
    const int most = t - 1;
    if (most <= snap_places_) return (1u << most) - 1u;
    unsigned bits = 0;
    for (int i = 0; i < snap_places_; ++i) bits |= 1u << (i * most / snap_places_);
    return bits;
}

// The recurrent layers are the only ones a wrong guess would spoil: every other layer's row of a position is
// written again when the position gets its real token.  So they leave the state as it was after tokens of the
// window (snap_, snap_tokens()), and keep() puts back the one after the last token that was right.
void Engine::window(const int32_t* tokens, int t) {
    if (t < 1 || t > opt_.window) throw std::logic_error("a window takes 1 to max_window() tokens");
    OnCard here(device_, split_);
    end_read();
    // the two ways are a choice only with experts on the CPU; a call that records launches says nothing of them
    const bool timed = t > 1 && !all_cached();
    const bool recorded = std::exchange(recorded_, false);
    // Under a freeze the way is the measured times', not the request's: a frozen answer's sums are the ones its
    // first token's way gives, whichever way that was.
    if (timed && !freeze_experts_) halves_ = pick_way(t);
    const Clock::time_point t0 = Clock::now();
    windowed_ = true;
    snap_bits_ = snap_tokens(t);
    snap_at_ = snap_;
    try {
        run(tokens, t);
    } catch (...) {
        windowed_ = false;
        snap_bits_ = 0;
        recorded_ = recorded_ || recorded;
        throw;
    }
    windowed_ = false;
    snap_bits_ = 0;
    // the drafter's cache rows for the window's tokens: the next round drafts from them - a window
    // that leaves them un-injected lets the cache go stale past the last single-token eval, and the
    // head's answers stop depending on the context (the rounds answered one and the same guess).
    // The per-row injects each leave their state in hidden_[0]; stage each row's where keep_state(n)
    // will read it - otherwise hidden_[1..] kept the read's last batch's prompt rows, and every round
    // that accepted two or more drafts started from a state thousands of positions back.
    if (eagle3_ && !in_read_ && dspark_taps_n_ > 0) {
        for (int j = 0; j < t; ++j) {
            embed(tokens[j], eagle_emb_);
            ck(cudaMemcpyAsync(eagle3_->emb_dev(), eagle_emb_, (size_t) n_embd_ * sizeof(float),
                               cudaMemcpyHostToDevice, cs(st_)), "the eagle emb");
            ck(cudaStreamSynchronize(cs(st_)), "the eagle emb copy");   // the host row is reused below
            { static long long inj_calls = 0; if (++inj_calls == 1 || inj_calls % 100 == 0)
                std::fprintf(stderr, "[eagle] decode injects run: call %lld at pos %lld\n", inj_calls, (long long) pos_); }
            eagle3_->inject(dspark_taps_ + size_t(j) * dspark_taps_n_ * n_embd_, eagle3_->emb_dev(),
                            pos_ + j, 1, st_);
            eagle3_->stage_state(j, st_);
            eagle_dump_decode_row(pos_ + j, tokens[j]);
        }
        dspark_last_n_ = t;
    }
    std::copy(tokens, tokens + t, win_tok_);
    if (next_) {   // a card's way is timed by its own layers
        hand_on(pos_, t, pass_rows(t));
        if (timed && !recorded_ && !freeze_experts_) took_way(t, ms_since(t0));
        recorded_ = recorded_ || recorded;
        win_ = t;
        next_->window(tokens, t);
        return;
    }
    float* h = draft_ ? hn_ + n_embd_ : xn_;
    output_rows(0, t, h);
    lin(output_, h, wlogits_, t);
    finish_logits(wlogits_, t);
    ck(cudaMemcpyAsync(h_wlogits_, wlogits_, (size_t) t * n_vocab_ * sizeof(float), cudaMemcpyDeviceToHost, cs(st_)),
       "logits");
    ck(cudaStreamSynchronize(cs(st_)), "window");
    if (timed && !recorded_ && !freeze_experts_) took_way(t, ms_since(t0));
    recorded_ = recorded_ || recorded;
    if (dflash2_ && !in_read_ && dspark_taps_n_ > 0) dflash2_->context(bound_, dspark_taps_, t, pos_, st_);
    win_ = t;
}

// How a window of t tokens goes through the layers: in halves, or its tokens together.  Each way is timed a few
// times, then the one that took less is taken.  The other still gets a window now and then: what each takes
// moves with the experts the cache holds and with what else the machine is doing.
bool Engine::pick_way(int t) {
    const Way& whole = way_[0][t];
    const Way& split = way_[1][t];
    if (split.n < kWayFirst || whole.n < kWayFirst) return split.n < whole.n;   // in turn, the whole way first
    const bool halves = split.ms < whole.ms;
    if (++way_calls_[t] < std::min(kWayAgain << way_backoff_[t], kWayAgainMost)) return halves;
    way_calls_[t] = 0;
    if ((kWayAgain << way_backoff_[t]) < kWayAgainMost) ++way_backoff_[t];
    return !halves;
}

void Engine::took_way(int t, double ms) {
    Way& w = way_[halves_ ? 1 : 0][t];
    const Way& other = way_[halves_ ? 0 : 1][t];
    const bool behind = other.n >= kWayFirst && w.ms > other.ms;
    w.ms = w.n < kWayFirst ? (w.ms * w.n + ms) / (w.n + 1) : w.ms + (behind ? kWayBehind : kWayWeight) * (ms - w.ms);
    ++w.n;
    if (behind && w.ms < other.ms) way_calls_[t] = way_backoff_[t] = 0;   // the other way is behind now
}

void Engine::keep(int n) {
    if (n < 1 || n > win_) throw std::logic_error("keep takes 1 to the window's tokens");
    OnCard here(device_, split_);
    // The next card reads the window's rows again for the tokens it puts through its layers again: a right token's
    // row is the same, whatever came after it.
    if (n < win_) {
        // The state after the last right token, when that token left it.  Else the one of the last token before
        // it that did, and the right tokens after that one go through the layers again: they come out as they
        // did, and the state with them.
        const unsigned left = snap_tokens(win_) & ((1u << n) - 1u);   // the right tokens that left their state
        const int from = (int) std::bit_width(left);                  // the tokens the state at hand is after
        ck(cudaMemcpyAsync(state_, snap_ + size_t(std::popcount(left) - 1) * rec_n_, rec_n_ * sizeof(float),
                           cudaMemcpyDeviceToDevice, cs(st_)),
           "keep");
        if (from < n) {
            pos_ += from;
            try {
                run(win_tok_ + from, n - from);
            } catch (...) {
                pos_ -= from;
                throw;
            }
            pos_ -= from;
        }
    }
    if (draft_) draft_rows(win_tok_, ahead_pos_ == pos_ && win_tok_[0] == ahead_tok_ ? 1 : 0, n);
    // the drafter's recursion state for the next round: the LAST KEPT row's draft state, not the last
    // injected one (a rejected guess's) - the window's injection left hidden_ at its last row
    if (eagle3_) eagle3_->keep_state(n, st_);
    if (next_) next_->keep(n);
    pos_ += n;
    stats_.tokens += n;
    win_ = 0;
}

// The draft block's input for n tokens: each token's embedding and the model's output for the token before it
// (h, a row a token), each normed, the two side by side through the block's projection.  Returns the block's
// residual, and leaves its normed attention input in xn_ and xq_.  r_ is free between the model's calls, and the
// block works in it: n rows of the two halves, then the residual.
//
// h_r_ is written once the card has read the last copy out of it (ev_hr_): read()'s draft turn calls this for one
// call after another without waiting for the card in between.
float* Engine::draft_input(const int32_t* tokens, int64_t row, const float* h, int n, bool norm_in) {
    const size_t e = (size_t) n_embd_, rows = (size_t) n;
    // read()'s draft turn calls this for one call after another without waiting for the card: the copy of the call
    // before may still be reading h_r_, so the host waits for it before writing the next call's rows
    if (!ev_hr_) {
        cudaEvent_t ev = nullptr;
        ck(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), "cudaEventCreate");
        ev_hr_ = ev;
    } else {
        ck(cudaEventSynchronize((cudaEvent_t) ev_hr_), "embed");
    }
    for (int t = 0; t < n; ++t) input(tokens[t], row + t, h_r_ + (size_t) t * e);
    if (n < kStageRows) copy2(h_r_, cur_, n * n_embd_, nullptr, nullptr, 0, st_);
    else ck(cudaMemcpyAsync(cur_, h_r_, rows * e * sizeof(float), cudaMemcpyHostToDevice, cs(st_)), "embed");
    ck(cudaEventRecord((cudaEvent_t) ev_hr_, cs(st_)), "embed");
    rms_norm(cur_, fp(d_enorm_), r_, n_embd_, n, rms_eps_, st_, 2 * n_embd_);
    rms_norm(h, fp(d_hnorm_), r_ + e, n_embd_, n, rms_eps_, st_, 2 * n_embd_);
    float* x = r_ + 2 * rows * e;
    lin(d_proj_, r_, x, n);
    if (norm_in) {   // a hyper-connection layer norms its own mixed input instead (draft_step's override)
        rms_norm(x, fp(layers_[(size_t) n_layer_].attn_norm), xn_, n_embd_, n, rms_eps_, st_);
        kernels::native_quantize_q8_1(xn_, xq_, n_embd_ * n, 1, st_);
    }
    return x;
}

// The rows the draft block's attention keeps for tokens [first, n) of a call that has run: token i is at pos() + i,
// and hn_raw_'s row i is the model's pre-head output for the token before it - the MTP's hnorm reads the raw
// hidden, not the logits' normed row.  A row is all a later guess reads of a token, so the rest of the block is
// not computed for it.  Then the call's last raw row is the one the next token pairs with.
// The shared form of the draft block's rows: one input pair a token (the architectures whose h is a single row).
void Engine::draft_block_rows(const int32_t* tokens, int first, int n) {
    const size_t e = (size_t) n_embd_;
    draft_input(tokens + first, pos_ + first,
                hn_raw_ ? hn_raw_ + (size_t) first * e : hn_ + (size_t) first * e, n - first);
    block_rows(pos_ + first, n - first);
}

void Engine::draft_rows(const int32_t* tokens, int first, int n) {
    const size_t e = (size_t) n_embd_, hr = (size_t) std::max(0, draft_hidden_rows());
    if (block_layer_ && first < n) draft_block_rows(tokens, first, n);
    // the last output's row block becomes row 0: the next call's first token pairs with it (hn_'s own shift,
    // one row at a time; the streams' state is hr rows a token, and its row 0 keeps the same "+1" meaning)
    if (hn_raw_ && hr) copy2(hn_raw_ + (size_t) n * hr * e, hn_raw_, (int) (hr * e), nullptr, nullptr, 0, st_);
    else if (draft_) copy2(hn_ + (size_t) n * e, hn_, n_embd_, nullptr, nullptr, 0, st_);
    ahead_pos_ = -1;
}

// One token through the draft block, at pos() + i.  The first token's row is then what draft_rows() would leave
// for it, and eval() and keep() skip it; the rows of the guesses after it are written again when the positions get
// their real tokens.
void Engine::draft_step(int32_t token, int i) {
    Layer& L = layers_[(size_t) n_layer_];
    float* own = hn_ + n_embd_;   // the block's output, which stands in for the model's from the second guess on
    float* x = draft_input(&token, pos_ + i, i == 0 ? hn_ : own, 1);
    block_attend(pos_ + i, 1);
    axpy(ao_, 1.f, x, n_embd_, true, st_);
    rms_norm(x, fp(L.ffn_norm), xn_, n_embd_, 1, rms_eps_, st_);
    kernels::native_quantize_q8_1(xn_, xq_, n_embd_, 1, st_);
    moe_router(L, 1);
    ck(cudaEventRecord((cudaEvent_t) ev_, cs(st_)), "router");
    moe_shared(L, n_layer_, 1);
    tok_ = nullptr;   // a guess's row has no token of the sequence
    if (moe(L, n_layer_, 1)) moe_add(1);
    axpy(fo_, 1.f, x, n_embd_, true, st_);
    rms_norm(x, fp(d_head_), own, n_embd_, 1, rms_eps_, st_);
    Dev head = output_;   // the matrix's first rows are the common tokens'
    head.n_out = draft_rows();
    lin(head, own, logits_, 1);
    finish_logits(logits_, 1);
}

int Engine::draft_dflash(int seq, int32_t token, int64_t pos, int max_drafts, int32_t* ids, float* probs) {
    if (!dflash2_) throw std::logic_error("draft_dflash: no DFlash-2 drafter");
    if (seq < 0 || seq >= sequences()) throw std::logic_error("draft_dflash: no such sequence");
    if (token < 0 || token >= n_vocab_) throw std::runtime_error("a token id is outside the vocabulary");
    if (pos < 0 || pos >= opt_.max_context)
        throw std::logic_error("draft_dflash: the position is outside the context");
    if (max_drafts < 1) return 0;
    OnCard here(device_, split_);
    embed(token, df2_emb_);
    return dflash2_->draft_all(seq, token, df2_emb_, pos, max_drafts, ids, probs, st_);
}

int32_t Engine::draft(int32_t token, int i, float* prob) {
    if (next_) return next_->draft(token, i, prob);   // the last card has the draft block
    if (dflash2_) {
        OnCard here(device_, split_);
        if (token < 0 || token >= n_vocab_) throw std::runtime_error("a token id is outside the vocabulary");
        if (i == 0) embed(token, df2_emb_);   // the anchor's raw embedding row (the block's row 0)
        const int max_d = std::max(1, std::min(block_window() - 1, dflash2_->block_size() - 1));
        return dflash2_->draft(bound_, token, df2_emb_, pos_, i, max_d, prob, st_);
    }
    if (eagle3_) {
        // the EAGLE-3 drafter: its own one-layer forward and its own linear cache - the position
        // bookkeeping lives in the class, the embed and the likeliest here
        OnCard here(device_, split_);
        if (token < 0 || token >= n_vocab_) throw std::runtime_error("a token id is outside the vocabulary");
        // a round's first draft step starts where the model is: a rejected guess's rows stay in the
        // cache but are written over, and the next round does not walk further into the context.
        // The recursion input (hidden_) is the last KEPT row's draft state - keep() points it there.
        // DBG(eagle3): the per-phase probes (STRATA_EAGLE_TOP5) reset on every read (eagle_reads_), so a
        // continuation's rounds get their own six; the anchor is read BEFORE the step overwrites it
        static const bool top5_on = std::getenv("STRATA_EAGLE_TOP5") != nullptr;
        static int64_t seen_reads = -1;
        static int probes = 0;
        if (seen_reads != eagle_reads_) {
            seen_reads = eagle_reads_;
            probes = 0;
        }
        const bool probe = top5_on && i == 0 && probes < 6;
        float hh0[4] = {};
        if (probe) {   // the anchor must be settled before the blocking read (the staging rode on st_)
            ck(cudaStreamSynchronize(cs(st_)), "eagle probe anchor sync");
            ck(cudaMemcpyAsync(hh0, eagle3_->hidden_dev(), sizeof hh0, cudaMemcpyDeviceToHost, cs(st_)),
               "eagle probe anchor");
            ck(cudaStreamSynchronize(cs(st_)), "eagle probe anchor");
        }
        // DBG(eagle3) STRATA_EAGLE_STALE_FC=1: the OLD first-step state - rewind(pos_-1) + the PURE
        // fc(taps) overwriting the inject's accumulated hidden - kept for the A/B.  That pair is
        // (emb x_{n+1}, fc(taps x_n)) - the head never trained on it (TEACH leg2: 0.1% at read) and
        // the rounds' first guess was 0 of 51 with the degenerate token-1/copy attractors.
        static const bool stale_fc = [&] {
            const char* v = std::getenv("STRATA_EAGLE_STALE_FC");
            return v && v[0] == '1';
        }();
        if (i == 0 && stale_fc) {
            eagle3_->rewind(pos_ - 1);
            // the round's first step's state: fc(taps) of the LAST row of the last eval's taps -
            // the row this round starts from.  The decode runs in windowed bursts, so the row is
            // dspark_taps_'s last one, not its first (the first was the burst's earliest token).
            if (dspark_last_n_ > 0)
                eagle3_->fc_into(eagle3_->hidden_dev(),
                                 dspark_taps_ + size_t(dspark_last_n_ - 1) * dspark_taps_n_ * n_embd_, st_);
            else
                eagle3_->restore_fc(st_);
        }
        // The normal path needs nothing here: the eval's own inject already ran the chain's root row
        // (emb x_n, fc(taps x_n)) at x_n's row and left hidden_ as the root's accumulated state,
        // keep_state points it at the last kept row's state, and cache_pos_ stands at the child's
        // row - so the first draft_logits below runs the chain's CHILD (emb of the fresh pick, the
        // root's state) at its own position, the pair the TEACH recursion measures (6.5% at read,
        // the chain the rounds are supposed to ride).
        // DBG(eagle3) STRATA_EAGLE_ROUND_REWIND=1: the round starts its draft steps at the MODEL's
        // position.  The class comment (eagle3.hpp:41-43) says that is already so, but the normal
        // decode path never calls rewind(): a previous round's rejected guesses left their rows in
        // the head's cache past pos_, and cache_pos_ only comes back to the model's position at the
        // next window()/eval() inject - AFTER the drafts.  So a round can attend rows the model
        // never saw.  Off by default (it changes behaviour), on for the A/B.
        static const bool round_rewind = std::getenv("STRATA_EAGLE_ROUND_REWIND") != nullptr;
        if (round_rewind && i == 0) eagle3_->rewind(pos_);
        // DBG(eagle3) STRATA_EAGLE_DUMP_ROUND=<file>: the first round's EXACT input - the whole
        // hidden_ vector, the embedding it is paired with, the token and pos - so the trainer's
        // head can be replayed on the engine's own state and the two argmaxes compared.
        static const char* g_round_path = std::getenv("STRATA_EAGLE_DUMP_ROUND");
        // DBG(eagle3) STRATA_EAGLE_DUMP_ROUND_I=<i>: which chain DEPTH to dump (default 0).  The first
        // draft of a round is what TEACH measures; the recursion (depth 1, 2, ...) was never dumped,
        // and it is where the live rounds collapse (TEACH p+1 42%, the draft's own recursion 3%).
        // The depth-i state pair is exactly what the trainer's --replay-round takes, so the two
        // argmaxes say whether the head or the cache feeding it is at fault.  A depth > 0 dump gets
        // a .i<N> suffix so a depth-0 file is not clobbered.
        // STRATA_EAGLE_DUMP_ROUND_N=<n>: which ROUND of the request to dump (default 0: the first
        // round of the DECODE, the one whose guesses the run measures).  Rounds are counted only in
        // the decode: TEACH asks the head three times at the read's tail (draft 1/3..3/3), and a
        // counter that took those for rounds put the dump on a read state instead of a live round.
        static const int g_round_idx = [] {
            const char* v = std::getenv("STRATA_EAGLE_DUMP_ROUND_I");
            return v ? std::atoi(v) : 0;
        }();
        static const long long g_round_want = [] {
            const char* v = std::getenv("STRATA_EAGLE_DUMP_ROUND_N");
            return v ? std::atoll(v) : 0;
        }();
        static long long g_round_no = -1;
        if (i == 0 && !in_read_) ++g_round_no;
        char dump_path[4096];
        if (g_round_idx > 0)
            std::snprintf(dump_path, sizeof dump_path, "%s.i%d", g_round_path ? g_round_path : "", g_round_idx);
        else
            std::snprintf(dump_path, sizeof dump_path, "%s", g_round_path ? g_round_path : "");
        static bool g_round_done = false;
        if (i == g_round_idx && g_round_no == g_round_want && g_round_path && !g_round_done) {
            g_round_done = true;
            {
                embed(token, eagle_emb_);
                ck(cudaStreamSynchronize(cs(st_)), "round dump sync");
                std::vector<float> hv((size_t) n_embd_), ev((size_t) n_embd_);
                ck(cudaMemcpy(hv.data(), eagle3_->hidden_dev(), hv.size() * sizeof(float), cudaMemcpyDeviceToHost),
                   "round dump h");
                std::memcpy(ev.data(), eagle_emb_, ev.size() * sizeof(float));
                FILE* f = std::fopen(dump_path, "wb");
                if (f) {
                    const int32_t hdr[2] = {n_embd_, token};
                    const int64_t posr = eagle3_->cache_pos();   // the row the child's midlayer will take
                    std::fwrite(hdr, sizeof hdr, 1, f);
                    std::fwrite(&posr, sizeof posr, 1, f);
                    std::fwrite(hv.data(), sizeof(float), hv.size(), f);
                    std::fwrite(ev.data(), sizeof(float), ev.size(), f);
                    // DBG(eagle3) STRATA_EAGLE_DUMP_CTX_KV=1: the head's OWN KV cache of the whole
                    // context, appended after the emb.  Without the cache a replay asks the head with
                    // no attention history (step_hidden), which is not the function the engine runs
                    // (midlayer attends [0, cache_pos]) - and that gap is the one the offline numbers
                    // and the live acceptance disagree on.  A row is 2048 B (k then v, 8 kv heads x
                    // 64 dims, fp16): 2.2 MB at pos 1089, so this is cheap enough to keep on.
                    static const bool dump_kv = std::getenv("STRATA_EAGLE_DUMP_CTX_KV") != nullptr;
                    if (dump_kv) {
                        const int64_t rows = posr;          // rows [0, posr) are the context
                        std::vector<uint8_t> kv((size_t) rows * eagle3_->row_bytes());
                        eagle3_->save_rows(0, rows, kv.data());
                        std::fwrite(&rows, sizeof rows, 1, f);
                        std::fwrite(kv.data(), 1, kv.size(), f);
                        std::fprintf(stderr, "[eagle] round dump: +kv rows %lld, %zu bytes\n",
                                     (long long) rows, kv.size());
                    }
                    std::fclose(f);
                    std::fprintf(stderr, "[eagle] round dump i=%d round=%lld: token %d pos %lld -> %s\n",
                                 g_round_idx, g_round_no, (int) token, (long long) posr, dump_path);
                }
            }
        }
        // DBG(eagle3) STRATA_EAGLE_ROUND_AB=1: is the restored fc_state_ the fc of THIS row?
        // (the earlier teacher_step A/B crashed inside its attend: cuBLAS 14 at m=26k; this check
        // needs no attention at all)
        static const bool round_ab = std::getenv("STRATA_EAGLE_ROUND_AB") != nullptr;
        if (round_ab && i == 0) {
            eagle3_->fc_into(eagle3_->att_dump_dev(), dspark_taps_, st_);
            ck(cudaStreamSynchronize(cs(st_)), "ab fc sync");   // both D2H reads must see the stream's writes
            ck(cudaStreamSynchronize(cs(st_)), "ab fc sync2");
            static std::vector<float> a, b;
            if (a.empty()) { a.resize((size_t) n_embd_); b.resize((size_t) n_embd_); }
            ck(cudaMemcpy(a.data(), eagle3_->att_dump_dev(), n_embd_ * sizeof(float), cudaMemcpyDeviceToHost),
               "ab fc a");
            ck(cudaMemcpy(b.data(), eagle3_->fc_state_dev(), n_embd_ * sizeof(float), cudaMemcpyDeviceToHost),
               "ab fc b");
            double dot = 0, na = 0, nb = 0, md = 0;
            for (size_t j = 0; j < (size_t) n_embd_; ++j) {
                dot += (double) a[j] * b[j];
                na += (double) a[j] * a[j];
                nb += (double) b[j] * b[j];
                md = std::max(md, (double) std::fabs(a[j] - b[j]));
            }
            std::fprintf(stderr, "[eagle] AB fc: cos=%+.4f |a|=%.3g |b|=%.3g maxdiff=%.3g (pos %lld)\n",
                         (na * nb) > 0 ? dot / std::sqrt(na * nb) : 0.0, std::sqrt(na), std::sqrt(nb), md, (long long) pos_);
        }
        // DBG(eagle3) STRATA_EAGLE_ROUND_AB=2: the round's row through BOTH paths - the teacher_step
        // (TEACH's own call, 41% at the read's tail) and the draft_logits below - the two argmaxes name
        // whether the functions or the surroundings differ.  The round's h is saved and restored, so the
        // normal path proceeds unchanged.
        static const bool round_ab2 = [&] {
            const char* v = std::getenv("STRATA_EAGLE_ROUND_AB");
            return v && v[0] == '2';
        }();
        if (round_ab2 && i == 0) {
            static std::vector<float> ab_taps, ab_h;
            if (ab_taps.empty()) { ab_taps.resize((size_t) dspark_taps_n_ * n_embd_);
                                   ab_h.resize((size_t) n_embd_); }
            ck(cudaMemcpy(ab_taps.data(), dspark_taps_ + size_t(dspark_last_n_ - 1) * dspark_taps_n_ * n_embd_,
                          ab_taps.size() * sizeof(float), cudaMemcpyDeviceToHost), "ab taps");
            ck(cudaMemcpy(ab_h.data(), eagle3_->hidden_dev(), ab_h.size() * sizeof(float), cudaMemcpyDeviceToHost),
               "ab h");
            embed(token, eagle_emb_);
            const float* lg_t = eagle3_->teacher_step(ab_taps.data(), eagle_emb_, pos_ - 1, st_);
            likeliest(lg_t, eagle3_->dvocab(), h_guess_, st_);
            ck(cudaStreamSynchronize(cs(st_)), "ab teacher sync");
            std::fprintf(stderr, "[eagle] AB teacher pos %lld: p=%.4f draft_id=%d -> target=%d\n",
                         (long long) (pos_ - 1), (double) h_guess_->prob, (int) h_guess_->token,
                         (int) eagle3_->d2t(h_guess_->token));
            ck(cudaMemcpy(eagle3_->hidden_dev(), ab_h.data(), ab_h.size() * sizeof(float), cudaMemcpyHostToDevice),
               "ab h back");
        }
        embed(token, eagle_emb_);
        ck(cudaStreamSynchronize(cs(st_)), "draft after embed");
        const float* logits = eagle3_->draft_logits(token, eagle_emb_, st_);
        ck(cudaStreamSynchronize(cs(st_)), "draft after draft_logits");
        if (probe) {   // DBG(eagle3): the head's top-5 for the first rounds of EACH phase - the model's pick
            // (the round trace) shows whether the signal is absent or just mis-ranked, and pos/cache/
            // anchor tell a stale state from hard content
            ++probes;
            std::vector<float> lg((size_t) eagle3_->dvocab());
            ck(cudaMemcpy(lg.data(), logits, lg.size() * sizeof(float), cudaMemcpyDeviceToHost),
               "eagle top5");
            std::vector<int> idx(lg.size());
            for (size_t j = 0; j < idx.size(); ++j) idx[j] = (int) j;
            std::partial_sort(idx.begin(), idx.begin() + 5, idx.end(),
                              [&](int a, int b) { return lg[(size_t) a] > lg[(size_t) b]; });
            std::fprintf(stderr, "[eagle] top5 pos=%lld cache=%lld tok=%d anchor %.3f %.3f %.3f:",
                         (long long) pos_, (long long) eagle3_->cache_pos(), (int) token, (double) hh0[0],
                         (double) hh0[1], (double) hh0[2]);
            for (int j = 0; j < 5; ++j)
                std::fprintf(stderr, " %d/%.2f", (int) eagle3_->d2t(idx[(size_t) j]),
                             lg[(size_t) idx[(size_t) j]]);
            std::fprintf(stderr, "\n");
        }
        likeliest(logits, eagle3_->dvocab(), h_guess_, st_);
        ck(cudaStreamSynchronize(cs(st_)), "draft after likeliest");
        ck(cudaStreamSynchronize(cs(st_)), "draft");
        *prob = h_guess_->prob;
        // DBG(eagle3) STRATA_EAGLE_DUMP_CTX_LOGITS=<file>: the step's raw logits beside the state.
        // The argmax is useless as a gate when the head is unsure - at p ~0.01 it flips on any
        // numeric hair - while the DISTRIBUTION is not: a cosine of 1.000 and the engine's id at
        // rank 0 inside the trainer's own order say the two implementations agree; anything else
        // says where they do not.
        static const char* g_logits_path = std::getenv("STRATA_EAGLE_DUMP_CTX_LOGITS");
        if (g_logits_path && i == g_round_idx && g_round_no == g_round_want) {
            static bool lg_done = false;
            if (!lg_done) {
                lg_done = true;
                std::vector<float> lgv((size_t) eagle3_->dvocab());
                ck(cudaMemcpy(lgv.data(), logits, lgv.size() * sizeof(float), cudaMemcpyDeviceToHost),
                   "ctx logits");
                if (FILE* lf = std::fopen(g_logits_path, "wb")) {
                    const int32_t n = eagle3_->dvocab();
                    std::fwrite(&n, sizeof n, 1, lf);
                    std::fwrite(lgv.data(), sizeof(float), lgv.size(), lf);
                    std::fclose(lf);
                    std::fprintf(stderr, "[eagle] ctx logits: %d -> %s\n", (int) n, g_logits_path);
                }
            }
        }
        // DBG(eagle3) A drafter that answers with the token it was handed is predicting the NEXT token one step
        // early: its input pair is (embedding of t, the hidden before t) instead of (t's own hidden).
        {
            static long long eq = 0, tot = 0;
            ++tot;
            if (eagle3_->d2t(h_guess_->token) == token) ++eq;
            if (tot % 128 == 0)
                std::fprintf(stderr, "[eagle] probe: the draft equals its own input token %lld of %lld (%.0f%%)\n",
                             eq, tot, 100.0 * double(eq) / double(tot));
        }
        if (eagle_dbg_ < 3) {   // DBG(eagle3) the head.s first verdicts: a p stuck near 0 names the logits, not the window
            ++eagle_dbg_;
            std::fprintf(stderr, "[eagle] draft %d/3: p=%.4f draft_id=%d -> target_id=%d (dvocab %d)\n",
                         eagle_dbg_, *prob, (int) h_guess_->token, (int) eagle3_->d2t(h_guess_->token),
                         eagle3_->dvocab());
        }
        // the guess rides into the model's window: an id outside the vocabulary would have the model's
        // embed read past its table and the window's logits come out nan - the #879 guard's "!!!" - so
        // the range is checked here, where the offending draft id is still named
        const int32_t target = eagle3_->d2t(h_guess_->token);
        if (target < 0 || target >= n_vocab_)
            throw std::runtime_error("the eagle3 drafter named the token " + std::to_string(target) +
                                     " (draft id " + std::to_string(h_guess_->token) + ", the table's offset " +
                                     std::to_string(eagle3_->d2t_off(h_guess_->token)) + ", the model's vocabulary " +
                                     std::to_string(n_vocab_) + ")");
        return target;
    }
    OnCard here(device_, split_);
    if (!draft_) throw std::logic_error("draft: this model has no block that guesses ahead");
    if (token < 0 || token >= n_vocab_) throw std::runtime_error("a token id is outside the vocabulary");
    if (i < 0 || pos_ + i >= opt_.max_context) throw std::logic_error("draft: the position is outside the context");
    cover(pos_ + i + 1);
    ck(cudaStreamSynchronize(cs(st_)), "draft");
    draft_step(token, i);
    // The guess and its probability are found on the card.  On the host a vocabulary's softmax takes up to 2 ms
    // where the block is unsure, four times what the block takes.
    likeliest(logits_, draft_rows(), h_guess_, st_);
    ck(cudaStreamSynchronize(cs(st_)), "draft");
    if (i == 0) {
        ahead_pos_ = pos_;
        ahead_tok_ = token;
    }
    *prob = h_guess_->prob;
    return h_guess_->token;
}

int most_likely(const float* logits, int n) {
    const float* at = std::find(logits, logits + n, largest(logits, n));
    return at == logits + n ? 0 : (int) (at - logits);
}

}  // namespace strata::poly
