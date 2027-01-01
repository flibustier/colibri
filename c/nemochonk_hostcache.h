/* nemochonk_hostcache.h: the routed experts' own cache in RAM (NC_HOST_GB), in place of the file mapping's page cache.
 *
 * On a machine whose RAM does not hold the experts, the page cache keeps a second copy of what the card already holds,
 * reads a missing expert a fault at a time, and forgets by its own rules. Here:
 *   - an expert is read whole, O_DIRECT, its parts by several threads at once (from two drives with NC_MIRROR_FILE);
 *   - the RAM and the card hold different experts: one put out of the card goes back to RAM (device to host), one the
 *     card holds is the first out of RAM;
 *   - who stays is decided by one score for both, the uses decayed with a half-life of NC_HOST_HALF tokens (35).
 * Expert pointers (Block.ex) follow the copy in RAM, so the CPU's products and the staging read it as they are. */
#pragma once
#include <pthread.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <atomic>
#include <deque>
static double hc_now() { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
#include <execinfo.h>
#include <signal.h>
static void hc_segv(int sig, siginfo_t *si, void *) { void *b[40]; const int n = backtrace(b, 40); fprintf(stderr, "nemochonk hostcache: signal %d at %p\n", sig, si->si_addr); backtrace_symbols_fd(b, n, 2); _exit(139); }
static struct {
    int parts, mir;   /* an expert's pieces, a read each; the ones from mir on are read from the second drive, when there is one */
    int on, n, npin, nkey, nexp, nmoe; size_t run, stride, part; uint8_t *mem;
    int *of, *key; long long *hold, op; std::atomic<int> *left, *todo;
    double *score, inc, grow;
    const uint8_t **orig; Expert *ox; int *kf; int64_t *ko; int fd[64], fdm; int64_t mstride;
    pthread_mutex_t mu; pthread_cond_t cv; std::deque<int> hi, mid, lo;   /* the pieces to read: wanted now, guessed for the next block (NC_AHEAD), behind the requests */
    long long guess, gused; uint8_t *gmark;
    std::atomic<long long> rbytes, rmir; long long ram, ssd, wb, scr, prom; double twait;
    std::vector<std::pair<int, int>> wbq;   /* the write-backs (RAM slot, card slot) the next staging issues */
    double tr, tw, tc, ts, t0; long long nw;   /* seconds: the card's picks, the SSD, the CPU's products, the staging */
    struct { std::vector<std::pair<double, int>> v; size_t i; long long at; } low[3];   /* the next to go: RAM, its pinned part, the card */
    long long ntick;
    int scan;   /* a long prompt's block (-1 none): the experts of the ones after it stay until it has passed them */
    int nscr, mscr, first; bool dry;   /* (nc_cuda_state 5) the load's warm-up: what is on the drive left out, not read */
    bool check; long long nchk, nbad;
    NcModel *m;
} HC;
static inline uint8_t *hc_data(int s) { return HC.mem + (size_t)s * HC.stride + (HC.ko[HC.key[s]] & 4095); }
static void hc_point(int k, const uint8_t *b) {
    const NcModel *m = HC.m; Expert *X = &m->b[k / HC.nexp].ex[k % HC.nexp];
    const size_t s1o = (size_t)m->einter * (m->lat / 2), w2o = s1o + (size_t)m->einter * (m->lat / 32), s2o = w2o + (size_t)m->lat * (m->einter / 2);
    X->w1 = b; X->s1 = b + s1o; X->w2 = b + w2o; X->s2 = b + s2o;
}
static void hc_part(int s, int p) {
    const int k = HC.key[s]; const int64_t o0 = HC.ko[k] & ~(int64_t)4095, end = HC.ko[k] + (int64_t)HC.run;
    const int64_t a = o0 + (int64_t)p * HC.part; int64_t z = p == HC.parts - 1 ? (end + 4095) & ~(int64_t)4095 : a + (int64_t)HC.part;
    uint8_t *dst = HC.mem + (size_t)s * HC.stride + (a - o0);
    const bool mir = HC.fdm >= 0 && p >= HC.mir;
    const int64_t src = mir ? (int64_t)k * HC.mstride + (int64_t)(p - HC.mir) * HC.part : a;
    int64_t got = 0; const int64_t need = std::min(z, end) - a;
    while (got < need) { const ssize_t r = pread(mir ? HC.fdm : HC.fd[HC.kf[k]], dst + got, (size_t)(z - a - got), src + got); if (r <= 0) break; got += r; }
    if (got < need) { static int said; if (!said++) fprintf(stderr, "nemochonk hostcache: a direct read failed, the mapping's bytes instead\n");
        const int64_t lo = std::max(a, HC.ko[k]); memcpy(dst + (lo - a), HC.orig[k] + (lo - HC.ko[k]), (size_t)(std::min(z, end) - lo)); }
    HC.rbytes += z - a; if (mir) HC.rmir += z - a;
    HC.left[s].fetch_sub(1, std::memory_order_release);
}
static void *hc_io(void *) {
    for (;;) {
        pthread_mutex_lock(&HC.mu);
        while (HC.hi.empty() && HC.mid.empty() && HC.lo.empty()) pthread_cond_wait(&HC.cv, &HC.mu);
        std::deque<int> &q = !HC.hi.empty() ? HC.hi : !HC.mid.empty() ? HC.mid : HC.lo; const int it = q.front(); q.pop_front();
        pthread_mutex_unlock(&HC.mu);
        const int s = it / HC.parts, bit = 1 << (it % HC.parts);
        if (HC.todo[s].fetch_and(~bit) & bit) hc_part(s, it % HC.parts);
    }
    return nullptr;
}
static inline bool hc_on_card(int k) { return D.b[k / HC.nexp].slot_of[k % HC.nexp] >= 0; }
/* what a RAM slot is worth: nothing when empty, next to nothing when the card holds the same expert, else its score */
static inline double hc_worth(int s) { const int k = HC.key[s]; return k < 0 ? 0 : HC.scan >= 0 && k / HC.nexp > HC.scan ? 1e290 : hc_on_card(k) ? HC.score[k] * 1e-9 : HC.score[k]; }
static void hc_lowest(int w, int n) {   /* the 128 lowest of the RAM's slots (w 0; 1 its pinned part) or the card's (2) */
    auto &L = HC.low[w]; L.v.clear(); L.i = 0; L.at = HC.ntick;
    if (w == 2) { for (int s = 0; s < n; s++) if (D.slot_claim[s] != D.clock) L.v.push_back({D.slot_layer[s] < 0 ? 0 : HC.score[D.slot_layer[s] * HC.nexp + D.slot_exp[s]], s}); }
    else for (int s = 0; s < n; s++) if (HC.hold[s] < HC.op && HC.left[s].load(std::memory_order_relaxed) == 0) L.v.push_back({hc_worth(s), s});
    const size_t k = std::min(L.v.size(), (size_t)128);
    if (k < L.v.size()) std::nth_element(L.v.begin(), L.v.begin() + k, L.v.end());
    L.v.resize(k); std::sort(L.v.begin(), L.v.end());
}
/* the RAM slot to reuse: an empty one, else one whose expert the card holds too, else the lowest score; none held or loading */
static int hc_victim(bool pinned, double below = 1e300) {
    auto &L = HC.low[pinned];
    for (int tries = 0; tries < 2; tries++) {
        if (tries || L.i >= L.v.size() || L.at != HC.ntick) hc_lowest(pinned, pinned ? HC.npin : HC.n);
        for (; L.i < L.v.size(); L.i++) {
            const int s = L.v[L.i].second;
            if (HC.hold[s] >= HC.op || HC.left[s].load(std::memory_order_relaxed) > 0) continue;
            const double v = hc_worth(s); if (v > L.v[L.i].first * 1.0001 + 1e-300) continue;   /* used since */
            if (v >= below) return -1;
            L.i++; return s;
        }
    }
    return -1;
}
/* no slot to reuse: the warm start fills the whole RAM behind the requests, and a slot waiting for its read cannot be taken. One
 * whose read has not begun gives its place to an expert wanted now, the lowest score first; its pieces still in the queue find
 * nothing to do. Without it the expert was read through the file's mapping, a page at a time (0.1 GB/s from two drives) */
static long long HC_ncut, HC_nmap;
static int hc_cut() {
    const int all = (1 << HC.parts) - 1;
    for (;;) {
        int b = -1; for (int s = 0; s < HC.n; s++) if (HC.key[s] >= 0 && HC.hold[s] < HC.op && HC.todo[s].load(std::memory_order_relaxed) == all && (b < 0 || HC.score[HC.key[s]] < HC.score[HC.key[b]])) b = s;
        if (b < 0) return -1;
        int w = all; if (HC.todo[b].compare_exchange_strong(w, 0)) { HC.left[b] = 0; HC_ncut++; return b; }
    }
}
static void hc_take(int s, int k) {
    if (HC.key[s] >= 0) { HC.of[HC.key[s]] = -1; HC.m->b[HC.key[s] / HC.nexp].ex[HC.key[s] % HC.nexp] = HC.ox[HC.key[s]]; }   /* (an expert across two files: its pieces apart) */
    HC.key[s] = k; HC.of[k] = s; hc_point(k, hc_data(s));
}
/* experts wanted in RAM: reads started for those that are not; held to operation `until` */
static void hc_fetch(const int *ks, int n, long long until, bool bg = false, bool guess = false) {
    bool any = false;
    for (int i = 0; i < n; i++) {
        const int k = ks[i]; int s = HC.of[k];
        if (HC.kf[k] < 0) continue;
        if (s >= 0) {
            HC.hold[s] = std::max(HC.hold[s], until);
            if (bg || guess || HC.todo[s].load() == 0) continue;   /* else queued behind the warm start: ahead of it now */
        } else {
            s = hc_victim(false); if (s < 0 && !bg && !guess) s = hc_cut();
            if (s < 0) continue;
            if (guess) { HC.guess++; HC.gmark[k] = 1; }
            hc_take(s, k); HC.hold[s] = until; HC.left[s] = HC.parts; HC.todo[s] = (1 << HC.parts) - 1; HC.ssd++;
        }
        pthread_mutex_lock(&HC.mu); for (int p = 0; p < HC.parts; p++) (guess ? HC.mid : bg ? HC.lo : HC.hi).push_back(s * HC.parts + p); pthread_mutex_unlock(&HC.mu); any = true;
    }
    if (any) pthread_cond_broadcast(&HC.cv);
}
/* experts about to be read that found no slot when they were asked for: asked again, else whole from the OS (128 KB a call: more is cut) */
static void hc_again(const int *ks, int n) {
    for (int i = 0; i < n; i++) if (HC.of[ks[i]] < 0 && HC.kf[ks[i]] >= 0) {
        hc_fetch(ks + i, 1, HC.op); if (HC.of[ks[i]] >= 0) continue;
        HC_nmap++; const uintptr_t a = (uintptr_t)HC.orig[ks[i]] & ~(uintptr_t)4095, z = (uintptr_t)HC.orig[ks[i]] + HC.run;
        for (uintptr_t q = a; q < z; q += 128 << 10) (void)madvise((void *)q, std::min((size_t)(z - q), (size_t)128 << 10), MADV_WILLNEED);
    }
}
static inline bool hc_ready(int k) { const int s = HC.of[k]; return s >= 0 && HC.left[s].load(std::memory_order_acquire) == 0; }
static inline bool hc_pinned(int k) { if (!HC.on || HC.kf[k] < 0) return false; const int s = HC.of[k]; return s >= 0 && s < HC.npin; }
static void hc_wait(int k) {
    if (!HC.on) return;
    const int s = HC.of[k]; if (s < 0 || HC.left[s].load(std::memory_order_acquire) == 0) return;
    const double t = hc_now();
    for (int i = 0; HC.left[s].load(std::memory_order_acquire) > 0; i++) { if (i < 40000) __builtin_ia32_pause(); else usleep(20); }
    HC.tw += hc_now() - t; HC.nw++;
}
static uint64_t *HC_want; static bool HC_det;
/* NC_HOST_SKIP=R: a pick from rank R on whose expert is still on the drive is left out of this token (its weight 0) and read
 * for the ones after (also in a prompt's piece of up to NC_HOST_SKIP_ROWS tokens, 512), the lightest first and at most NC_HOST_SKIP_MAX (0.2) of the layer's weight; NC_HOST_SKIP_READ=S: one left out is read only when its
 * decayed uses before this one were S or more (0: always), for a cache so small that most would be put out before they serve; NC_HOST_RANKS=1 reports each rank's share of the weight */
static int HC_skip, HC_skrows = 512; static double HC_skmax = 0.2, HC_skread; static int HC_sub, HC_subcard, HC_nalt, HC_alt[RMAX]; static float HC_altw[RMAX]; static long long HC_nsub;   /* NC_HOST_SUB=N: one left out gives its place to the first at hand of the router's N next ones; NC_HOST_SUB_CARD=1: of those the card holds, which cost no copy nor CPU product */
static long long HC_nskip, HC_npick; static double HC_wskip, HC_wall, HC_rank[KMAX];
static void hc_skipped() { fprintf(stderr, "nemochonk hostcache: %lld of %lld picks left out (%.3f%% of the weight), %lld of them replaced\n", HC_nskip, HC_npick, HC_wall > 0 ? 100 * HC_wskip / HC_wall : 0., HC_nsub);
    if (getenv("NC_HOST_RANKS")) { fprintf(stderr, "nemochonk hostcache: weight by rank:"); for (int k = 0; k < HC.m->topk; k++) fprintf(stderr, " %.1f%%", 100 * HC_rank[k] / HC_wall); fprintf(stderr, "\n"); } }
static void hc_said() { fprintf(stderr, "nemochonk hostcache: %lld checked, %lld bad\n", HC.nchk, HC.nbad); }
/* NC_HOST_CHECK: an expert about to be used, against the file's bytes; the card's copy of one it holds */
static void hc_check(int k, const uint8_t *p) {
    if (HC.kf[k] < 0) return;
    uint64_t *const want = HC_want;
    auto sum = [&](const uint8_t *q) { uint64_t a[4] = {1, 2, 3, 4}, v; for (size_t i = 0; i + 32 <= HC.run; i += 32) for (int j = 0; j < 4; j++) { memcpy(&v, q + i + 8 * j, 8); a[j] = (a[j] ^ v) * 0x9E3779B97F4A7C15ull; a[j] ^= a[j] >> 29; } return (a[0] ^ a[1] * 3 ^ a[2] * 5 ^ a[3] * 7) | 1; };
    if (!want[k]) want[k] = sum(HC.orig[k]);   /* the file's own, once an expert */
    #pragma omp atomic
    HC.nchk++;
    if (sum(p) != want[k]) { if (HC.nbad++ < 20) fprintf(stderr, "nemochonk hostcache: CHECK: expert %d of block %d differs from the file (RAM slot %d)\n", k % HC.nexp, k / HC.nexp, HC.of[k]); }
}
static void hc_check_card(int k, int sl) {
    static uint8_t *b; if (!b) b = (uint8_t *)malloc(D.slot_bytes);
    CK(cudaMemcpy(b, D.slots + (size_t)sl * D.slot_bytes, D.slot_bytes, cudaMemcpyDeviceToHost)); hc_check(k, b);
}
static void hc_touch(int k, double w) { if (HC.dry) return; HC.score[k] += w * HC.inc; }
/* the next block's likely picks (its router on the streams a block early), read behind this block's own */
static void hc_ahead(int bi, const volatile int *ids, int n) {
    int ks[KMAX], c = 0;
    for (int i = 0; i < n; i++) { const int k = bi * HC.nexp + ids[i]; if (!hc_on_card(k)) ks[c++] = k; }
    if (c) hc_fetch(ks, c, HC.op + 1, false, true);
}
static void hc_tick() { HC.ntick++; HC.inc *= HC.grow; if (HC.inc > 1e200) { for (int k = 0; k < HC.nkey; k++) HC.score[k] /= HC.inc; HC.inc = 1; } }
/* an expert leaving the card: its RAM slot if it has none (pinned, and only over a lower score); -1 to let it go */
static int hc_writeback(int k) {
    if (HC.of[k] >= 0) return -1;
    const int s = hc_victim(true, HC.score[k]); if (s < 0) return -1;
    hc_take(s, k); HC.hold[s] = HC.op; HC.wb++; return s;
}
static void hc_flush(cudaStream_t cst);
static void hc_settle(const int *ks, int n) {   /* a later token of a verify step wants an expert on its way back to RAM: now */
    for (auto &w : HC.wbq) for (int i = 0; i < n; i++) if (HC.key[w.first] == ks[i]) { CK(cudaStreamWaitEvent(D.cp, D.moe_ev, 0)); hc_flush(D.cp); CK(cudaStreamSynchronize(D.cp)); return; }
}
static void hc_flush(cudaStream_t cst) {
    for (auto &w : HC.wbq) CK(cudaMemcpyAsync(hc_data(w.first), D.slots + (size_t)w.second * D.slot_bytes, D.slot_bytes, cudaMemcpyDeviceToHost, cst));
    HC.wbq.clear();
}
/* the card's slot to give up: empty, else the lowest score (below `below`); not this step's */
static int hc_card_victim(double below) {
    if (D.next_free < D.nact) return D.next_free++;
    auto &L = HC.low[2];
    for (int tries = 0; tries < 2; tries++) {
        if (tries || L.i >= L.v.size() || L.at != HC.ntick) hc_lowest(2, D.nact);
        for (; L.i < L.v.size(); L.i++) {
            const int s = L.v[L.i].second; if (s >= D.nact || D.slot_claim[s] == D.clock) continue;
            const double v = D.slot_layer[s] < 0 ? 0 : HC.score[D.slot_layer[s] * HC.nexp + D.slot_exp[s]];
            if (v > L.v[L.i].first * 1.0001 + 1e-300) continue;
            if (v >= below) return -1;
            L.i++; return s;
        }
    }
    return -1;
}
/* the card's empty slots filled with the best of the RAM's experts (after a prompt took them for its workspace) */
static void hc_refill() {
    std::vector<int> fr; for (int s = 0; s < D.nact; s++) if (D.slot_layer[s] < 0) fr.push_back(s);
    std::vector<std::pair<double, int>> c;
    for (int s = 0; s < HC.n; s++) if (HC.key[s] >= 0 && HC.left[s].load() == 0 && !hc_on_card(HC.key[s])) c.push_back({-HC.score[HC.key[s]], s});
    const size_t n = std::min(fr.size(), c.size()); std::partial_sort(c.begin(), c.begin() + n, c.end());
    for (size_t b0 = 0; b0 < n; b0 += KMAX) {
        const int nb = (int)std::min((size_t)KMAX, n - b0);
        #pragma omp parallel for schedule(dynamic, 1)
        for (int i = 0; i < nb; i++) if (c[b0 + i].second >= HC.npin) memcpy(D.stage + (size_t)i * D.slot_bytes, hc_data(c[b0 + i].second), HC.run);
        bool st = false;
        for (int i = 0; i < nb; i++) {
            const int s = c[b0 + i].second, k = HC.key[s], sl = fr[b0 + i]; st |= s >= HC.npin;
            CK(cudaMemcpyAsync(D.slots + (size_t)sl * D.slot_bytes, s < HC.npin ? hc_data(s) : D.stage + (size_t)i * D.slot_bytes, D.slot_bytes, cudaMemcpyHostToDevice, D.st));
            D.slot_layer[sl] = k / HC.nexp; D.slot_exp[sl] = k % HC.nexp; D.b[k / HC.nexp].slot_of[k % HC.nexp] = sl; D.slot_used[sl] = 1;
        }
        if (st) CK(cudaStreamSynchronize(D.st));
    }
    CK(cudaStreamSynchronize(D.st)); HC.ntick++;
    D.next_free = D.nact;   /* what stays empty hc_card_victim finds */
}
static void hc_init(NcModel *m) {
    const char *e = getenv("NC_HOST_GB"); const double gb = e ? atof(e) : 0; if (gb <= 0 || !m->nfile) return;
    HC.m = m; for (int i = 0; i < m->nb; i++) HC.nmoe += m->b[i].ffn == 'E'; HC.nexp = m->nexp; HC.nkey = (m->nb + 1) * m->nexp;
    e = getenv("NC_HOST_PARTS"); HC.parts = e && atoi(e) > 0 && atoi(e) <= 16 ? atoi(e) : 4;
    e = getenv("NC_MIRROR_FROM"); HC.mir = e && atoi(e) > 0 && atoi(e) < HC.parts ? atoi(e) : (HC.parts + 1) / 2;   /* (the second drive's file is made for one pair of the two) */
    HC.run = (size_t)m->einter * (m->lat / 2) + (size_t)m->einter * (m->lat / 32) + (size_t)m->lat * (m->einter / 2) + (size_t)m->lat * (m->einter / 32);
    HC.stride = ((HC.run + 4095) & ~(size_t)4095) + 4096; HC.part = ((HC.stride / HC.parts) + 4095) & ~(size_t)4095; HC.mstride = (int64_t)(HC.stride - HC.mir * HC.part + 4095) & ~(int64_t)4095;
    HC.n = (int)(gb * 1e9 / HC.stride); const size_t bytes = (size_t)HC.n * HC.stride;
    HC.mem = (uint8_t *)mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (HC.mem == MAP_FAILED) { fprintf(stderr, "nemochonk hostcache: no %.1f GB\n", gb); return; }
    madvise(HC.mem, bytes, MADV_HUGEPAGE);
    e = getenv("NC_HOST_PIN_GB"); const size_t want = (size_t)((e ? atof(e) : 12.0) * 1e9), G = (size_t)HC.stride * 64; size_t pin = 0;
    while (pin + G <= std::min(want, bytes) && cudaHostRegister(HC.mem + pin, G, 0) == cudaSuccess) pin += G;
    cudaGetLastError(); HC.npin = (int)(pin / HC.stride);
    for (int f = 0; f < m->nfile && f < 64; f++) { char p[64]; snprintf(p, sizeof p, "/proc/self/fd/%d", m->ffd[f]); HC.fd[f] = open(p, O_RDONLY | O_DIRECT); }
    e = getenv("NC_MIRROR_FILE"); HC.fdm = e ? open(e, O_RDONLY | O_DIRECT) : -1; if (e && HC.fdm < 0) fprintf(stderr, "nemochonk hostcache: %s not read\n", e);
    HC.of = (int *)malloc(sizeof(int) * HC.nkey); HC.kf = (int *)malloc(sizeof(int) * HC.nkey); HC.ko = (int64_t *)calloc(HC.nkey, 8); HC.orig = (const uint8_t **)calloc(HC.nkey, sizeof(void *)); HC.ox = (Expert *)calloc(HC.nkey, sizeof(Expert)); HC.score = (double *)calloc(HC.nkey, 8);
    HC.gmark = (uint8_t *)calloc(HC.nkey, 1); HC.key = (int *)malloc(sizeof(int) * HC.n); HC.hold = (long long *)calloc(HC.n, 8); HC.left = new std::atomic<int>[HC.n]; HC.todo = new std::atomic<int>[HC.n];
    for (int s = 0; s < HC.n; s++) { HC.key[s] = -1; HC.left[s] = 0; HC.todo[s] = 0; }
    const size_t s1o = (size_t)m->einter * (m->lat / 2), w2o = s1o + (size_t)m->einter * (m->lat / 32), s2o = w2o + (size_t)m->lat * (m->einter / 2);
    int ok = 0; HC.first = -1;
    for (int k = 0; k < HC.nkey; k++) {
        HC.of[k] = HC.kf[k] = -1; const int bi = k / HC.nexp;
        if ((bi >= m->nb && !m->mtp) || m->b[bi].ffn != 'E') continue;
        if (HC.first < 0) HC.first = bi;
        const Expert *X = &m->b[bi].ex[k % HC.nexp]; HC.orig[k] = X->w1; HC.ox[k] = *X;
        if (X->s1 != X->w1 + s1o || X->w2 != X->w1 + w2o || X->s2 != X->w1 + s2o) continue;
        for (int f = 0; f < m->nfile && f < 64; f++) if (HC.fd[f] >= 0 && X->w1 >= m->fbase[f] && X->w1 + HC.run <= m->fbase[f] + m->fsize[f]) { HC.kf[k] = f; HC.ko[k] = X->w1 - m->fbase[f]; ok++; }
    }
    if ((e = getenv("NC_MIRROR_MAKE"))) {   /* writes the second drive's file (NC_MIRROR_FILE) and stops */
        const int o = open(e, O_WRONLY | O_CREAT, 0644); uint8_t *b = (uint8_t *)aligned_alloc(4096, HC.mstride); int64_t w = 0;
        if (o < 0 || !b) { perror(e); exit(1); }
        for (int k = 0; k < HC.nkey; k++) if (HC.kf[k] >= 0) {
            const int64_t a = (HC.ko[k] & ~(int64_t)4095) + HC.mir * (int64_t)HC.part, z = std::min((int64_t)m->fsize[HC.kf[k]], a + HC.mstride);
            memset(b, 0, HC.mstride); memcpy(b, m->fbase[HC.kf[k]] + a, (size_t)(z - a));
            if (pwrite(o, b, HC.mstride, (int64_t)k * HC.mstride) != HC.mstride) { perror(e); exit(1); }
            w += HC.mstride; if (k % 512 == 0) { fdatasync(o); posix_fadvise(o, 0, 0, POSIX_FADV_DONTNEED); }
        }
        if (fsync(o)) { perror(e); exit(1); }
        close(o); fprintf(stderr, "nemochonk hostcache: %s written, %.1f GB\n", e, w / 1e9); exit(0);
    }
    { const char *k = getenv("NC_HOST_SKIP"); HC_skip = k ? atoi(k) : 0; if ((k = getenv("NC_HOST_SKIP_MAX"))) HC_skmax = atof(k); if ((k = getenv("NC_HOST_SUB"))) HC_sub = HC_skip > 0 ? std::max(0, std::min(atoi(k), RMAX - m->topk)) : 0; if ((k = getenv("NC_HOST_SUB_CARD"))) HC_subcard = atoi(k); if ((k = getenv("NC_HOST_SKIP_READ"))) HC_skread = atof(k); if ((k = getenv("NC_HOST_SKIP_ROWS"))) HC_skrows = atoi(k); if (HC_skip > 0 || getenv("NC_HOST_RANKS")) atexit(hc_skipped); }
    HC.check = getenv("NC_HOST_CHECK") != nullptr; HC_det = getenv("NC_HOST_DET") != nullptr; if (HC.check) { HC_want = (uint64_t *)calloc(HC.nkey, 8); atexit(hc_said); }
    if (HC.check) { struct sigaction sa; memset(&sa, 0, sizeof sa); sa.sa_sigaction = hc_segv; sa.sa_flags = SA_SIGINFO; sigaction(SIGSEGV, &sa, nullptr); sigaction(SIGBUS, &sa, nullptr); }
    for (int f = 0; f < m->nfile; f++) { madvise((void *)m->fbase[f], m->fsize[f], MADV_DONTNEED); posix_fadvise(m->ffd[f], 0, 0, POSIX_FADV_DONTNEED); if (!getenv("NC_HOST_CHECK")) madvise((void *)m->fbase[f], m->fsize[f], MADV_RANDOM); }
    e = getenv("NC_HOST_HALF"); HC.grow = pow(2.0, 1.0 / (e ? atof(e) : 35.0)); HC.inc = 1; HC.op = 1;
    pthread_mutex_init(&HC.mu, nullptr); pthread_cond_init(&HC.cv, nullptr);
    e = getenv("NC_HOST_IO"); const int nt = e ? atoi(e) : 12; for (int i = 0; i < nt; i++) { pthread_t t; pthread_create(&t, nullptr, hc_io, nullptr); pthread_detach(t); }
    HC.scan = -1; m->advise = 0;   /* (NC_ADVISE asks the OS for pages this cache reads itself) */
    HC.nscr = HC.mscr = std::min(KMAX, m->topk + 2); D.nslots -= HC.nscr; D.nact = D.nslots;   /* the card's last slots: a miss too rare to stay runs from there */
    HC.on = 1;
    fprintf(stderr, "nemochonk hostcache: %d experts in RAM (%.1f GB, %d of them pinned), %d of %d readable whole%s\n", HC.n, bytes / 1e9, HC.npin, ok, HC.nkey, HC.fdm >= 0 ? ", a part of each from the second drive" : "");
}
