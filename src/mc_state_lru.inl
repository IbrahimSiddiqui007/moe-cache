// moe-cache plugin part: state_t (continued, included inside the class body by mc_state.inl): LRU over resident experts, eviction, prepare_group, read flushing.
    // ---- LRU over resident experts ----
    void unlink(int s) {
        node_t & n = nodes[s];
        if (n.prev >= 0) { nodes[n.prev].next = n.next; } else { mruc[n.cls] = n.next; }
        if (n.next >= 0) { nodes[n.next].prev = n.prev; } else { lruc[n.cls] = n.prev; }
        n.prev = n.next = -1;
    }

    // evict-first insertion: a long prompt's experts recycle their own slots instead of pushing out what was cached before (MOE_CACHE_SCAN_TOKENS)
    void push_lru(int s) {
        node_t & n = nodes[s];
        n.next = -1;
        n.prev = lruc[n.cls];
        if (lruc[n.cls] >= 0) { nodes[lruc[n.cls]].next = s; }
        lruc[n.cls] = s;
        if (mruc[n.cls] < 0) { mruc[n.cls] = s; }
    }

    void push_mru(int s) {
        node_t & n = nodes[s];
        n.prev = -1;
        n.next = mruc[n.cls];
        if (mruc[n.cls] >= 0) { nodes[mruc[n.cls]].prev = s; }
        mruc[n.cls] = s;
        if (lruc[n.cls] < 0) { lruc[n.cls] = s; }
    }

    void set_policy(bool cl, int classes, double half_life) {
        classlru = cl;
        nclass = cl ? std::max(2, std::min(MAXCLS, classes)) : 1;
        classlru_hl = std::max(1.0, half_life);
        track_crf = cl || rb_on;
        if (track_crf) {
            const size_t n = (size_t) std::min(65536.0, classlru_hl * 24.0 + 1.0);
            decay_tab.resize(n);
            for (size_t i = 0; i < n; i++) { decay_tab[i] = (float) std::exp2(-(double) i / classlru_hl); }
        }
    }

    // classlru: the node was used by a decode step: decay its count, add the use, move it to the list of its new class (not yet in a list when
    // in_list is false: a miss that has just been given a slot). Prefill batches do not score (as in #31233); they only refresh the age.
    void score_use(int s, bool in_list) {
        node_t & n = nodes[s];
        uint8_t c = n.cls;
        if (cur_decode && !cur_scan) {
            const uint32_t dt = tok - n.crf_tok;
            n.crf = n.crf * (dt < decay_tab.size() ? decay_tab[dt] : 0.0f) + 1.0f;
            n.crf_tok = tok;
            c = (uint8_t) std::min(nclass - 1, std::ilogb(n.crf));      // crf >= 1: ilogb >= 0
            if (c > n.cls) { cls_promotions++; } else if (c < n.cls) { cls_demotions++; }
        }
        if (in_list) { unlink(s); }
        n.cls = c;
        n.last_tok = tok;
        push_mru(s);
    }

    // a hit (or a freshly loaded miss, in_list false) in the counted path: move to the most recently used end
    void touch_use(int s, bool in_list) {
        if (classlru) {
            score_use(s, in_list);
        } else {
            if (track_crf && cur_decode && !cur_scan) {      // the idle rebalance wants the counts, the list order stays plain LRU
                node_t & n = nodes[s];
                const uint32_t dt = tok - n.crf_tok;
                n.crf = n.crf * (dt < decay_tab.size() ? decay_tab[dt] : 0.0f) + 1.0f;
                n.crf_tok = tok;
            }
            if (in_list) { unlink(s); }
            push_mru(s);
        }
    }

    // the node to evict next that this graph does not need, or -1. Plain policy: the least recently used. classlru: the oldest evictable node of
    // every class list competes by age / 2^class (a high class has to stay unused 2^class times as long); ties go to the lower class.
    int pick_victim() const {
        int best = -1;
        double best_sc = -1.0;
        for (int c = 0; c < nclass; c++) {
            int v = lruc[c];
            for (int k = 0; k < 100000 && v >= 0 && in_use(nodes[v]); k++) {
                v = nodes[v].prev;
            }
            if (v < 0 || in_use(nodes[v])) {
                continue;
            }
            if (nclass == 1) {
                return v;
            }
            const double sc = (double) (uint32_t) (tok - nodes[v].last_tok) / (double) (1 << c);
            if (sc > best_sc) {
                best_sc = sc;
                best = v;
            }
        }
        return best;
    }

    // the page-aligned range evict() gives back for node s: the expert's own pages (pages shared with a neighbour expert stay)
    void release_range(int s, uintptr_t & a, size_t & len) const {
        const tinfo_t & ti = *tensors[node_owner[(size_t) s]];
        const uintptr_t start = (uintptr_t) ti.data + (size_t) (s - ti.node0) * ti.nb2;
        a = (start + PAGE - 1) / PAGE * PAGE;
        const uintptr_t b = (start + ti.nb2) / PAGE * PAGE;
        len = b > a ? b - a : 0;
    }

    static void release_now(uintptr_t a, size_t len, bool view) {
        if (view) {
            plat::file_view_drop((void *) a, len);   // the pages leave the working set and stay in the file cache
        } else {
            plat::mem_decommit((void *) a, len);
        }
    }

    // give the physical pages of one expert back to the system. may_defer false: the caller needs the memory back now (commit_for).
    // DECODE-123 (MOE_CACHE_DEFER_EVICT=1): the system call is queued for an idle reader thread instead (queue_release); called with mu held.
    void evict(int s, bool may_defer = true) {
        mcevict::scope_t evict_scope{evict_t, cur_decode};      // DECODE-123: time this eviction (always on)
        tinfo_t & ti = *tensors[node_owner[(size_t) s]];
        uintptr_t a = 0;
        size_t len = 0;
        release_range(s, a, len);
        bool deferred = false;
        if (len) {
            if (mcdefer::may_defer(defer_evict, defer_live, plat::mem_guard(), plat::is_windows && !ti.view, may_defer, relq_bytes, len, defer_cap)) {
                queue_release(s, a, len, ti.nb2, ti.view);
                deferred = true;
            } else {
                if (defer_evict && defer_live && may_defer && relq_bytes + len > defer_cap) { defer_st.inline_full++; }
                release_now(a, len, ti.view);
            }
        }
        evict_age_sum += epoch - nodes[s].epoch;   // how many groups ago this expert was last used
        unlink(s);
        nodes[s].resident = false;
        nodes[s].mapped = false;       // the pages were given back (guard mode: made inaccessible); a later fallback maps them again
        resident_bytes -= ti.nb2;
        if (ti.view && !deferred) { view_bytes -= ti.nb2; }     // deferred: the pages stay mapped until the reader drops them (drain_one_release)
        evictions++;
    }

    // DECODE-123: queue the release of node s for a reader. Called with mu held. Readers are woken only when the queue goes from empty to
    // non-empty (a reader that is awake takes the next entry after each drop); taking rq_mu before the notify closes the gap between a reader's
    // predicate check and its wait (lock order mu -> rq_mu, as in prepare_group).
    void queue_release(int s, uintptr_t a, size_t len, size_t nb2, bool view) {
        mcdefer::job_t j;
        j.node = s; j.a = a; j.len = len; j.nb2 = nb2; j.view = view; j.dec = cur_decode;
        relq.push_back(j);
        __atomic_store_n(&nodes[(size_t) s].rel, mcdefer::REL_QUEUED, __ATOMIC_RELAXED);
        relq_bytes += len;
        defer_st.deferred++;
        if (relq_n.fetch_add(1) == 0) {
            { std::lock_guard<std::mutex> ql(rq_mu); }
            rq_cv.notify_one();
        }
    }

    // DECODE-123: node s is about to be written or mapped again (reload, map_from_file, model unload). Called with mu held, before anything
    // touches the node's pages; never releases mu, so the caller's checks (resident, budget) stay valid. A queued release is cancelled (its
    // pages still hold the old bytes; the read overwrites them). A release a reader is running (one system call: readers take one entry at a
    // time and mark it done without mu) is waited for by spinning, so the drop can never discard freshly read bytes; that spin is the only
    // delay the switch adds before the read is issued (rel_waits / ns_rel_wait).
    void reclaim_release(int s) {
        node_t & n = nodes[(size_t) s];
        const uint8_t st = __atomic_load_n(&n.rel, __ATOMIC_ACQUIRE);
        if (st == mcdefer::REL_QUEUED) {        // QUEUED -> DROPPING happens only under mu, so this cannot race with a claim
            uintptr_t a = 0;
            size_t len = 0;
            release_range(s, a, len);
            relq_bytes = relq_bytes > len ? relq_bytes - len : 0;
            const tinfo_t & ti = *tensors[node_owner[(size_t) s]];
            if (ti.view) { view_bytes -= ti.nb2; }      // the eviction left them counted; the reload counts them again
            __atomic_store_n(&n.rel, mcdefer::REL_NONE, __ATOMIC_RELAXED);
            defer_st.cancelled++;
            return;
        }
        if (st == mcdefer::REL_DROPPING) {
            const auto w0 = std::chrono::steady_clock::now();
            defer_st.waits++;
            while (__atomic_load_n(&n.rel, __ATOMIC_ACQUIRE) == mcdefer::REL_DROPPING) {
                std::this_thread::yield();
            }
            const uint64_t d = (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - w0).count();
            defer_st.ns_wait += d;
            if (cur_decode) { defer_st.ns_wait_dec += d; }
        }
    }

    // DECODE-123: run ONE queued release (a reader thread, between reads). Under mu: skip entries a reload cancelled (or duplicates of a node
    // evicted again), take the first live one (QUEUED -> DROPPING) and do its accounting; then the system call without mu, then DROPPING ->
    // NONE with a release store (no lock: a reload spinning in reclaim_release() holds mu). Returns 1 if a release ran, else 0.
    size_t drain_one_release() {
        mcdefer::job_t j;
        {
            std::lock_guard<std::mutex> lk(mu);
            for (;;) {
                if (relq.empty()) {
                    return 0;
                }
                j = relq.front();
                relq.pop_front();
                relq_n--;
                node_t & n = nodes[(size_t) j.node];
                if (__atomic_load_n(&n.rel, __ATOMIC_RELAXED) == mcdefer::REL_QUEUED) {
                    __atomic_store_n(&n.rel, mcdefer::REL_DROPPING, __ATOMIC_RELAXED);
                    relq_bytes = relq_bytes > j.len ? relq_bytes - j.len : 0;
                    if (j.view) { view_bytes -= j.nb2; }      // the pages go now
                    break;
                }
            }
        }
        const auto t0 = std::chrono::steady_clock::now();
        release_now(j.a, j.len, j.view);
        const uint64_t d = (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count();
        __atomic_store_n(&nodes[(size_t) j.node].rel, mcdefer::REL_NONE, __ATOMIC_RELEASE);
        defer_st.ns_release += d;
        if (j.dec) { defer_st.ns_release_dec += d; }
        defer_st.done++;
        return 1;
    }

    // DECODE-123: at teardown (readers joined) the queued releases are dropped without their system calls: the process is ending or the model's
    // buffers are being freed by their owner. Called without mu.
    void discard_releases() {
        std::lock_guard<std::mutex> lk(mu);
        for (const mcdefer::job_t & j : relq) {
            node_t & n = nodes[(size_t) j.node];
            if (__atomic_load_n(&n.rel, __ATOMIC_RELAXED) == mcdefer::REL_QUEUED) {
                __atomic_store_n(&n.rel, mcdefer::REL_NONE, __ATOMIC_RELAXED);
                if (j.view) { view_bytes -= j.nb2; }
                defer_st.discarded_at_stop++;
            }
        }
        relq.clear();
        relq_n = 0;
        relq_bytes = 0;
    }

    // cache smaller than one op: map expert e of ti straight from the model file over its own address (copy-on-write file pages, the way stock
    // llama.cpp's mmap loading sees it). The expert stays non-resident (outside the budget and the LRU); when it is needed again and fits, it is
    // read into the cache the normal way (the read lands in private copies of these pages). Only for experts stored as in the file (not repacked)
    // whose address matches the file offset modulo the page size (ti.direct). Called with mu held (lk).
    bool map_from_file(const tinfo_t & ti, int64_t e, std::unique_lock<std::mutex> & lk) {
        if (!ti.direct) {
            return false;
        }
        // the pages at both ends are shared with the neighbour experts: no background read may be filling them while the mapping replaces them
        for (;;) {
            bool busy = false;
            for (int64_t k = std::max<int64_t>(0, e - 1); k <= std::min<int64_t>(ti.n_expert - 1, e + 1); k++) {
                busy = busy || nodes[(size_t) (ti.node0 + k)].loading;
            }
            if (!busy) {
                break;
            }
            load_cv.wait(lk);
        }
        const uintptr_t start = (uintptr_t) ti.data + (size_t) e * ti.nb2;
        const uintptr_t a = start / PAGE * PAGE;
        const uintptr_t b = round_up(start + ti.nb2);
        const uint64_t off = ti.file_off + (size_t) e * ti.nb2 - (start - a);
        return plat::mem_map_file((void *) a, b - a, buffered_file(ti.fdi), off);
    }

    // Windows: commit the pages the read of expert e will write (the same range read_job() writes), before the expert is marked resident.
    // When Windows refuses (RAM + page file full: error 1455), evict least-recently-used experts this step does not need and try again, and lower
    // the budget to what fits. Returns false when nothing is left to evict; the caller must then not load the expert. Called with mu held.
    // (Before this, a refused commit was only retried page by page and the read went ahead: "read failed ... error 998", PC 2026-10-27.)
    bool commit_for(const tinfo_t & ti, int64_t e) {
        if (!plat::is_windows || ti.view) {     // a file-view expert uses no commit
            return true;
        }
        char * const p = ti.data + (size_t) e * ti.nb2;      // the range read_job() writes: the expert's own bytes, plus one page
        const size_t n = ti.nb2 + PAGE;
        bool evicted = false;
        // the system as a whole is low on commit (llama.cpp or other programs took it): give an LRU expert back instead of growing
        const size_t low = plat::commit_keep() / 2;
        while (plat::commit_available() < low + n) {
            int v = pick_victim();
            if (v < 0) {
                break;       // nothing to give back: load anyway (this step needs it), the commit below still has to succeed
            }
            evict(v, false);      // the commit is needed now: never deferred
            evicted = true;
            commit_evictions++;
        }
        for (;;) {
            if (plat::mem_commit(p, n)) {
                if (evicted) {
                    budget = std::min(budget, std::max(min_budget, resident_bytes + ti.nb2));   // stay at what Windows lets us commit
                }
                return true;
            }
            int v = pick_victim();
            if (v < 0) {
                return false;
            }
            if (!commit_fail_warned) {
                commit_fail_warned = true;
                fprintf(stderr, "njae: warning: Windows refused memory for an expert (error %lu%s): the cache gives experts back and shrinks; "
                        "a larger page file avoids this\n", plat::commit_error(), plat::commit_error() == 1455 ? ": RAM + page file are full" : "");
            }
            evict(v, false);      // the commit is needed now: never deferred
            evicted = true;
            commit_evictions++;
        }
    }

    // make sure all experts used by the ops of one group (same ids tensor) are resident
    // returns the number of reads handed to the reader threads (async mode), otherwise 0
    size_t prepare_group(const std::vector<int> & tidx, const std::vector<int> & cnt, bool async = false, const int32_t * touched = nullptr, int n_touched = 0) {
        const bool sampled = probe_refresh();          // PACKAGING-011: the /proc readings tune() uses, at most every 250 ms, before the lock
        std::unique_lock<std::mutex> lk(mu);
        if (sampled) {
            probe_take_base();    // PACKAGING-1658: the base is the cache as it is now, before this group's reads
        }
        // Enforce this at the producer as well as the GPU selector. No loading
        // flag may be published unless a reader exists to complete it.
        async = async && !readers.empty();
        epoch++;
        if (track_crf && cur_decode) {
            const int dl = tensors[tidx[0]]->layer;        // layers ascend within a decode token: a lower layer than the last one starts the next token
            if (dl >= 0) {
                if (mclru::starts_new_decode_token(dl, last_dec_layer, loop_start, loop_end, loop_count, loop_pass)) { tok++; }     // a loop pass is not a new token (INKLING-1250 fix 2)
                last_dec_layer = dl;
            }
        }
        std::vector<int> wait_list;       // experts a background read (rebalance) is still filling
        groups++;
        (cur_decode ? g_saw_dec : g_saw_pre) = true;
        // Codex #13/#16: collect active expert IDs once in ascending order using stack storage on decode
        // (0 heap allocations on single-token decode) so Pass 1/2/3 visit only selected experts.
        int64_t active_stack[64];
        std::vector<int64_t> active_heap;
        const int64_t * active_ptr = active_stack;
        size_t active_n = 0;
        if (touched && n_touched <= 64) {
            for (int ti = 0; ti < n_touched; ++ti) {
                const int32_t e = touched[ti];
                if (e >= 0 && (size_t) e < cnt.size() && cnt[(size_t) e] > 0) {
                    active_stack[active_n++] = (int64_t) e;
                }
            }
        } else {
            for (size_t e = 0; e < cnt.size(); ++e) {
                if (cnt[e] > 0) {
                    active_heap.push_back((int64_t) e);
                }
            }
            active_ptr = active_heap.data();
            active_n = active_heap.size();
        }
        // A miss early in ID order must not evict a later hit in this group.
        // Mark only required tensors, never speculative siblings, before tune().
        if (resident_bytes && (auto_mode || resident_bytes >= budget || cur_scan)) {
            for (int idx : tidx) {
                const auto & ti = *tensors[idx];
                for (size_t ai = 0; ai < active_n; ++ai) {
                    const int64_t e = active_ptr[ai];
                    if (e < ti.n_expert) {
                        auto & node = nodes[(size_t) ti.node0 + (size_t) e];
                        if (node.resident) { node.epoch = epoch; }
                    }
                }
            }
        }
        if (auto_mode && (groups % (async ? 4 : 32)) == 1) {
            tune();
        }
        if (!profile_path.empty()) {
            const int layer = tensors[tidx[0]]->layer;
            if (layer >= 0) {
                if ((int) session.size() <= layer) {
                    session.resize((size_t) layer + 1);
                }
                auto & row = session[layer];
                if (row.size() < cnt.size()) {
                    row.resize(cnt.size(), 0.0);
                }
                static const double prompt_w = mcprofweight::prompt_weight_from_env(njae_getenv("MOE_CACHE_PROFILE_PROMPT_WEIGHT"));
                const double scale = mcprofweight::batch_scale(cur_ntok, prompt_w);     // PLUGIN-1405: a long prompt must not swamp the decode picks
                if (scale > 0.0) {
                    for (size_t ai = 0; ai < active_n; ++ai) {
                        const int64_t e = active_ptr[ai];
                        row[(size_t) e] += cnt[(size_t) e] * scale;
                    }
                }
            }
        }
        std::vector<io_job_t> jobs;
        // The gate, up and down tensors of a layer use the same experts. Some models (gpt-oss: bias operations in between) hand them to us in
        // separate calls; then load the siblings' experts in the same parallel batch now, instead of three small batches one after the other.
        std::vector<int> tl = tidx;
        const size_t n_counted = tidx.size();
        if (siblings) {
            auto lt = layer_tensors.find(tensors[tidx[0]]->layer);
            if (lt != layer_tensors.end()) {
                for (int t : lt->second) {
                    if (std::find(tl.begin(), tl.end(), t) == tl.end() && tensors[t]->n_expert == tensors[tidx[0]]->n_expert) {
                        tl.push_back(t);
                    }
                }
            }
        }
        for (size_t q = 0; q < tl.size(); q++) {
            const int ti_i = tl[q];
            const bool counted = q < n_counted;     // sibling tensors are loaded now, but their hits and misses are counted when their own call comes
            tinfo_t & ti = *tensors[ti_i];
            for (size_t ai = 0; ai < active_n; ++ai) {
                const int64_t e = active_ptr[ai];
                if (e >= ti.n_expert) {
                    continue;
                }
                const int s = ti.node0 + (int) e;
                node_t & n = nodes[s];
                if (!counted) {
                    if (n.resident) {
                        if (n.loading) { wait_list.push_back(s); }
                        if (mclru::refresh_recency_of_resident(cur_scan)) {      // CACHE-623: a long prompt does not make an expert "recently used"
                            unlink(s);
                            push_mru(s);
                        }
                        n.epoch = epoch;
                        continue;
                    }
                    sibling_loads++;
                    while (resident_bytes + ti.nb2 > budget) {
                        int v = pick_victim();
                        if (v < 0 || in_use(nodes[v])) {
                            break;     // no room without evicting what this group needs: leave it to the sibling's own call
                        }
                        evict(v);
                    }
                    if (resident_bytes + ti.nb2 > budget) {
                        continue;
                    }
                    reclaim_release(s);      // DECODE-123: a pending release of this expert's pages is cancelled (or waited for) before the read
                    if (!commit_for(ti, e)) {
                        continue;
                    }
                    n.resident = true;
                    n.epoch = epoch;
                    resident_bytes += ti.nb2;
                    if (ti.view) { view_bytes += ti.nb2; }
                    if (cur_scan) { push_lru(s); } else { push_mru(s); }
                    { io_job_t jb{ ti.data + (size_t) e * ti.nb2, ti.file_off + (size_t) e * ti.nb2, ti.nb2, ti.fdi, ti.direct, ti.repack ? ti.tensor : nullptr }; jb.node = s; if (async) { __atomic_store_n(&n.loading, true, __ATOMIC_RELEASE); } jobs.push_back(jb); }
                    pending_bytes += ti.nb2;
                    if (!async && auto_mode && pending_bytes >= ((size_t) 256 << 20)) {
                        flush_reads(jobs);
                    }
                    continue;
                }
                if (ti.layer >= 0) {
                    if ((size_t) ti.layer >= layer_hits.size()) {
                        layer_hits.resize((size_t) ti.layer + 1, 0);
                        layer_misses.resize((size_t) ti.layer + 1, 0);
                    }
                    (n.resident ? layer_hits : layer_misses)[(size_t) ti.layer]++;
                }
                if (n.resident) {
                    hits++;
                    if (cur_decode) { hits_dec++; }
                    if (cur_decode ? rb_armed_dec : rb_armed_pre) { (cur_decode ? rb_dec_hits : rb_pre_hits)++; }
                    if (n.loading) { wait_list.push_back(s); }
                    if (!cur_scan) {          // a long prompt uses (nearly) everything: it does not make an expert "recently used"
                        touch_use(s, true);
                    }
                    n.epoch = epoch;
                    continue;
                }
                misses++;
                if (cur_decode) { misses_dec++; }
                reclaim_release(s);      // DECODE-123: before the read or the file mapping below touches the pages
                if (cur_decode ? rb_armed_dec : rb_armed_pre) { (cur_decode ? rb_dec_miss : rb_pre_miss)++; }
                bool fits = true;
                while (resident_bytes + ti.nb2 > budget) {
                    int v = pick_victim();
                    if (v < 0 || in_use(nodes[v])) {
                        fits = false;      // everything left is needed by this op: the cache is smaller than one op (fixed MOE_CACHE_SIZE_GIB)
                        break;
                    }
                    evict(v);
                }
                if (!fits) {
                    // fall back instead of aborting: map the expert from the model file, as stock llama.cpp does (file cache, reclaimable, the
                    // budget holds); where that is not possible (background reads, repacked or unaligned experts, Windows), load it over the budget
                    if (!small_warned) {
                        small_warned = true;
                        fprintf(stderr, "njae: warning: the cache (%.2f GiB) is smaller than the experts of one op; experts that do not fit are %s. "
                                        "Raise NJAE_SIZE_GIB (or use auto) for full speed\n", budget / 1073741824.0,
                                !async && ti.direct ? "mapped from the model file (the stock way)" : "loaded over the cache size for that step");
                    }
                    if (!async && (n.mapped || map_from_file(ti, e, lk))) {
                        n.mapped = true;
                        n.epoch = epoch;
                        small_mapped++;
                        continue;
                    }
                    small_over++;
                }
                if (!commit_for(ti, e)) {
                    commit_fatal("an expert this step needs (every other expert is in use)", ti.nb2);
                }
                n.resident = true;
                n.epoch = epoch;
                resident_bytes += ti.nb2;
                if (ti.view) { view_bytes += ti.nb2; }
                if (cur_scan) { push_lru(s); } else { touch_use(s, false); }
                { io_job_t jb{ ti.data + (size_t) e * ti.nb2, ti.file_off + (size_t) e * ti.nb2, ti.nb2, ti.fdi, ti.direct, ti.repack ? ti.tensor : nullptr }; jb.node = s; if (async) { __atomic_store_n(&n.loading, true, __ATOMIC_RELEASE); } jobs.push_back(jb); }
                pending_bytes += ti.nb2;
                if (!async && auto_mode && pending_bytes >= ((size_t) 256 << 20)) {
                    flush_reads(jobs);
                }
            }
        }
        if (async) {
            // hand the reads to the reader threads and return: the executor waits for each expert's flag when it needs it
            std::vector<pack_job_t *> pjs;
            pack_extract(jobs, pjs);
            {   // LINUX-002: neighbours merged here too (the reader clears the merged nodes' flags from `more`)
                const size_t f = mcdio::coalesce(jobs, coalesce_async_bytes, true);
                coalesced += f;
                coalesced_async += f;
            }
            const size_t njobs = jobs.size() + pjs.size();
            if (njobs) {
                {
                    std::lock_guard<std::mutex> ql(rq_mu);
                    for (pack_job_t * pj : pjs) {
                        io_job_t pjob;                  // a queue entry that stands for the pack job (the reader that dequeues it owns it)
                        pjob.dst = nullptr; pjob.off = 0; pjob.nb2 = 0; pjob.fdi = 0; pjob.direct = false;
                        pjob.pk = pj;
                        rq.push_back(pjob);
                    }
                    // Scans: neighbouring view reads of this group merged in queue order (decode keeps its first ready expert). Every
                    // merged read keeps the nodes coalesce() gave it in `more` (mcdio::merge_views; tests/dio_test.cpp).
                    if (cur_scan) {
                        coalesced += mcdio::merge_views(jobs, std::min(coalesce_bytes, (size_t) 4 << 20), [this](const io_job_t & j) { return is_view_job(j); });
                    }
                    for (const auto & j : jobs) {
                        rq.push_back(j);      // the reader that dequeues it owns j.more
                    }
                }
                rq_cv.notify_all();
            }
            return njobs;
        }
        flush_reads(jobs);
        for (int s : wait_list) {
            while (nodes[s].loading) {
                load_cv.wait(lk);
            }
        }
        return 0;
    }

    // read the queued experts, then (auto mode) look at the real memory use again
    void flush_reads(std::vector<io_job_t> & jobs) {
        const bool did_reads = !jobs.empty();
        std::vector<pack_job_t *> pjs;
        pack_extract(jobs, pjs);       // expert pack: experts with two or more slices to read come from the pack, one read each
        if (coalesce_bytes && jobs.size() > 1) {
            // long prompts need nearly every expert of a layer, and neighbouring experts of a tensor are neighbours in the file and in memory:
            // one large read instead of many half-megabyte ones (the drive reaches its speed only with large or many parallel reads)
            std::sort(jobs.begin(), jobs.end(), [](const io_job_t & a, const io_job_t & b) { return a.fdi != b.fdi ? a.fdi < b.fdi : a.off < b.off; });
            std::vector<io_job_t> merged;
            merged.reserve(jobs.size());
            for (const auto & j : jobs) {
                if (!merged.empty()) {
                    io_job_t & m = merged.back();
                    const bool view = !m.direct && !j.direct && is_view_job(m) && is_view_job(j);
                    const size_t cap = view ? std::min(coalesce_bytes, (size_t) 4 << 20) : coalesce_bytes;
                    if (((m.direct && j.direct) || view) && !m.rtensor && !j.rtensor && m.fdi == j.fdi &&
                        m.off + m.nb2 == j.off && m.dst + m.nb2 == j.dst && m.nb2 <= cap && j.nb2 <= cap - m.nb2) {
                        m.nb2 += j.nb2;
                        coalesced++;
                        continue;
                    }
                }
                merged.push_back(j);
            }
            jobs.swap(merged);
        }
        if (!jobs.empty() || !pjs.empty()) {
            const auto r0 = std::chrono::steady_clock::now();
            do_reads(jobs, &pjs);
            ns_read += std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - r0).count();
            jobs.clear();
        }
        pending_bytes = 0;
        if (auto_mode && did_reads) {   // nothing was read: memory did not change (prepare_group re-checks every 32 groups anyway); reading /proc each layer cost ~2 ms per token
            tune();
        }
    }
