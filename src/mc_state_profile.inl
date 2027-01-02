// moe-cache plugin part: state_t (continued, included inside the class body by mc_state.inl): tensor registration, usage profile save / warm start, the memory tuner.
    // ---- registration (at load time) ----
    // a buffer of ours is being freed (model unloaded): forget every expert inside it, so nothing later reads, evicts (madvise) or counts memory that
    // may by then belong to someone else. Waits for background reads into that range first. A model loaded afterwards registers afresh.
    void forget_range(const char * base, size_t size) {
        std::unique_lock<std::mutex> lk(mu);
        mcpo::disarm(po_armed, po_ok);     // PROMPT-1362: a model (re)load follows: our buffer must not say "host" while llama.cpp loads
        for (size_t i = 0; i < tensors.size(); i++) {
            tinfo_t & ti = *tensors[i];
            const char * at = ti.view ? ti.buf_addr : ti.data;     // a view tensor's data is in the model-file view, not in this buffer
            if (!ti.data || at < base || at >= base + size) {
                continue;
            }
            for (int64_t e = 0; e < ti.n_expert; e++) {
                node_t & n = nodes[(size_t) (ti.node0 + e)];
                while (__atomic_load_n(&n.loading, __ATOMIC_ACQUIRE)) {
                    load_cv.wait(lk);
                }
                if (n.resident) {
                    unlink(ti.node0 + (int) e);
                    n.resident = false;
                    resident_bytes -= ti.nb2;
                    if (ti.view) { view_bytes -= ti.nb2; }
                }
                reclaim_release(ti.node0 + (int) e);      // DECODE-123: the buffer is going away: no queued drop may run on it later
                n.mapped = false;
            }
            for (auto it = by_tensor.begin(); it != by_tensor.end();) {
                it = it->second == (int) i ? by_tensor.erase(it) : std::next(it);
            }
            const auto lt = layer_tensors.find(ti.layer);   // the layer index forgets it too: a model loaded again in this process compared its
            if (lt != layer_tensors.end()) {                 // tensors with this one's 0 experts and kept every one uncached (audit N4)
                lt->second.erase(std::remove(lt->second.begin(), lt->second.end(), (int) i), lt->second.end());
            }
            ti.n_expert = 0;          // the entry stays (indices are stable) but owns nothing
            ti.data = nullptr;
        }
        // CACHE-694: when nothing registered is left (the whole model is unloaded) the next model starts clean: the tuner's ceiling and floor were sized from
        // the old tensors, the warm start had run for the old model. The pick counts (session) stay: finish() saves them at exit, after the buffers are freed, and a reloaded model is the same GGUF
        for (const auto & tp : tensors) {
            if (tp->n_expert > 0) {
                return;
            }
        }
        max_budget = 0;
        min_budget = 0;
        preload_done = false;
        // LAUNCHER-1396: the read-ahead belongs to the model that was loaded: stop and join its thread (it takes no lock, so joining under mu is safe), and
        // forget what it planned from, so a model loaded again in this process is announced and read ahead again
        mcthr::stop_join(pf_th_mu, pf_th, pf_stop);      // ENGINE-1620/1660: flag and join under the lock a (re)start takes too
        {
            std::lock_guard<std::mutex> pl(pf_mu);
            pf_tens.clear();
            pf_names.clear();
        }
        pf_stop = false;
        pf_started = false;
    }

    // data: the bytes llama.cpp is loading for this tensor (its own copy of the model). Name and size alone do not prove that MOE_CACHE_GGUF is the
    // same model (another quantisation or fine-tune can have the same layout), so the start, the middle and the end of the tensor are compared with
    // the file as well (AUD-017: the first 4 KiB alone agree between files with the same header)
    bool same_bytes_in_file(const std::string & name, size_t off, const void * data, size_t size) {
        auto sh = file_shard.find(name);
        const plat::file_t f = buffered_file(sh != file_shard.end() ? sh->second : 0);
        return mcident::same_samples(data, size, [&](size_t toff, char * buf, size_t n) {
            size_t done = 0;
            while (done < n) {
                const ptrdiff_t got = plat::file_pread(f, buf + done, n - done, (uint64_t) (off + toff + done));
                if (got <= 0) {
                    return false;
                }
                done += (size_t) got;
            }
            return true;
        });
    }

    int register_tensor(const ggml_tensor * t, const void * data) {
        auto it = by_tensor.find(t);
        if (it != by_tensor.end()) {
            return it->second;
        }
        auto ft = file_tensors.find(t->name);
        if (ft == file_tensors.end() || t->ne[2] <= 1 || ft->second.second != t->nb[2] * (size_t) t->ne[2] ||
            !same_bytes_in_file(t->name, ft->second.first, data, ft->second.second)) {
            // not the model MOE_CACHE_GGUF describes: keep this tensor as plain memory (the stock way) instead of stopping the server
            if (unmatched++ == 0) {
                fprintf(stderr, "njae: tensor %s is not in the GGUF, has another size or other bytes: it is loaded normally and not cached (is NJAE_GGUF the model you loaded?)\n", t->name);
            }
            return -1;
        }
        // every tensor of a layer is indexed with the same expert ids (warm start, siblings check them against the layer's first
        // tensor only): a layer whose expert tensors disagree on the expert count, or an absurd count, is left to plain memory
        {
            int layer = -1;
            sscanf(t->name, "blk.%d.", &layer);
            const auto lt = layer >= 0 ? layer_tensors.find(layer) : layer_tensors.end();
            if (t->ne[2] > 65536 || (lt != layer_tensors.end() && !lt->second.empty() && tensors[(size_t) lt->second[0]]->n_expert != t->ne[2])) {
                if (unmatched++ == 0) {
                    fprintf(stderr, "njae: tensor %s has %lld experts, other expert tensors of its layer another count: it is loaded normally and not cached\n",
                            t->name, (long long) t->ne[2]);
                }
                return -1;
            }
        }
        auto ti = std::make_unique<tinfo_t>();
        ti->name = t->name;
        ti->file_off = ft->second.first;
        ti->nb2 = t->nb[2];
        ti->n_expert = t->ne[2];
        ti->data = (char *) t->data;
        {
            auto sh = file_shard.find(t->name);
            ti->fdi = sh != file_shard.end() ? sh->second : 0;
            ti->tensor = const_cast<ggml_tensor *>(t);
            if (repack_buf) {
                ti->tensor->extra = nullptr;
                ggml_backend_buffer_init_tensor(repack_buf, ti->tensor);     // llama.cpp picks the layout, or none for types it cannot repack
                ti->repack = ti->tensor->extra != nullptr;
            }
            ti->direct = direct_ok && !ti->repack && ((uintptr_t) ti->data % PAGE) == (ti->file_off % PAGE);
            if (win_view && !ti->repack && (size_t) ti->fdi < views.size() && ti->file_off + ti->nb2 * (size_t) ti->n_expert <= view_sizes[(size_t) ti->fdi]) {
                // Windows file-view cache: the tensor's data is its bytes in the plugin's read-only view of the model file
                ti->view = true;
                ti->buf_addr = ti->data;
                ti->data = const_cast<char *>(views[(size_t) ti->fdi]) + ti->file_off;
                ti->tensor->data = ti->data;
                ti->direct = false;
            }
        }
        sscanf(t->name, "blk.%d.", &ti->layer);
        pack_tag(*ti);
        ti->node0 = (int) nodes.size();
        nodes.resize(nodes.size() + (size_t) t->ne[2]);
        const int idx = (int) tensors.size();
        node_owner.resize(nodes.size(), (uint32_t) idx);        // idea C15: which tensor owns each node, so evict() needs no search
        if (ti->layer >= 0) {
            layer_tensors[ti->layer].push_back(idx);
        }
        tensors.push_back(std::move(ti));
        by_tensor[t] = idx;
        return idx;
    }

    // true when the profile file was written (Codex #28/#9: serialize writer before snapshotting under mu,
    // then release mu before filesystem I/O so older snapshots can never overwrite newer ones)
    // the writer lock of save_profile; exit_without_threads try-locks it too (ENGINE-2062 B1: a thread ExitProcess ended inside
    // save_profile leaves it held, and a blocking lock there would hang the exit)
    static std::mutex & prof_io_mutex() {
        static std::mutex m;
        return m;
    }

    bool save_profile() {
        if (profile_path.empty()) {
            return false;
        }
        std::lock_guard<std::mutex> io_lk(prof_io_mutex());
        int nl = 0, ne = 0;
        std::vector<float> out;
        std::string path;
        uint64_t fp = 0;
        {
            std::lock_guard<std::mutex> lk(mu);
            if (session.empty()) {               // read under the lock: prepare_group resizes it (audit N9)
                return false;
            }
            nl = std::max<int>(learned.n_layers, (int) session.size());
            ne = learned.n_exp;
            for (const auto & v : session) {
                ne = std::max<int>(ne, (int) v.size());
            }
            out.assign((size_t) nl * ne, 0.0f);
            for (int l = 0; l < nl; l++) {
                for (int e = 0; e < ne; e++) {
                    double v = learned.at(l, e) * profile_decay;
                    if (l < (int) session.size() && e < (int) session[l].size()) {
                        v += session[l][e];
                    }
                    out[(size_t) l * ne + e] = (float) v;
                }
            }
            path = profile_path;
            fp = fingerprint;
        }
        const size_t slash = path.find_last_of("/\\");
        if (slash != std::string::npos && slash > 0) {
            const std::string dir = path.substr(0, slash);
            size_t pos = 0;
            while ((pos = dir.find_first_of("/\\", pos + 1)) != std::string::npos) {
                plat::make_dir(dir.substr(0, pos).c_str());
            }
            plat::make_dir(dir.c_str());
        }
        // one temporary file per process (two servers may share a profile), and the old profile is only replaced by a complete one
        const std::string tmp = path + "." + std::to_string(plat::process_id()) + ".tmp";
        FILE * f = fopen_private(tmp.c_str());
        if (!f) {
            fprintf(stderr, "njae: cannot write profile %s\n", tmp.c_str());
            return false;
        }
        const int32_t h[2] = { nl, ne };
        bool ok = fwrite("XUSE", 1, 4, f) == 4;
        ok = ok && fwrite(h, sizeof(int32_t), 2, f) == 2;
        ok = ok && fwrite(out.data(), sizeof(float), out.size(), f) == out.size();
        ok = ok && fwrite(&fp, 8, 1, f) == 1;
        ok = (fclose(f) == 0) && ok;
        if (!ok) {
            fprintf(stderr, "njae: writing the profile failed (disk full?); the old profile %s is kept\n", path.c_str());
            plat::remove_file(tmp.c_str());
            return false;
        }
        return plat::replace_file(tmp.c_str(), path.c_str());
    }

    // warm start: read the most used experts of the profile into place, most used last (so it is the most recently used)
    void preload() {
        std::lock_guard<std::mutex> lk(mu);
        if (preload_done) {
            return;
        }
        preload_done = true;
        std::map<int, std::vector<int>> by_layer;
        std::vector<mcwarm::tens_t> wt;
        for (size_t i = 0; i < tensors.size(); i++) {
            wt.push_back({ tensors[i]->layer, tensors[i]->nb2, (int64_t) tensors[i]->n_expert, tensors[i]->fdi, tensors[i]->file_off });
            if (tensors[i]->layer >= 0) {
                by_layer[tensors[i]->layer].push_back((int) i);
            }
        }
        if (by_layer.empty()) {
            return;
        }
        // LAUNCHER-1396: the plan (which experts, in which order) is src/mc_warm_plan.h, shared with the background read-ahead (prefetch_start).
        // No profile: if every CPU expert fits in the cache, load them all in layer order (a cache filled expert by expert on demand
        // decodes about 15 % slower than one filled in order; MOE_CACHE_PRELOAD_ALL=0 turns this off)
        const char * pa = njae_getenv("MOE_CACHE_PRELOAD_ALL");
        const mcwarm::plan_t wp = mcwarm::plan(wt, [this](int l, int e) { return learned.at(l, e); }, preload_on, mcenv::is_off(pa), preload_frac, budget);
        const size_t acc = wp.acc;
        size_t n_taken = 0;
        std::vector<io_job_t> jobs;
        struct cand_t { int l, e; };
        std::vector<cand_t> take;
        for (const auto & k : wp.take) {
            take.push_back({ k.layer, k.expert });
        }
        bool refused = false;
        for (size_t i = take.size(); i-- > 0 && !refused;) {
            for (int ti_i : by_layer[take[i].l]) {
                tinfo_t & ti = *tensors[ti_i];
                const int s = ti.node0 + take[i].e;
                if (nodes[s].resident) {
                    continue;
                }
                reclaim_release(s);      // DECODE-123
                if (!commit_for(ti, take[i].e)) {
                    refused = true;   // Windows refused the memory (nothing evictable yet): the warm start stops here, the cache fills on demand
                    break;
                }
                nodes[s].resident = true;
                nodes[s].epoch = 0;
                resident_bytes += ti.nb2;
                if (ti.view) { view_bytes += ti.nb2; }
                push_mru(s);
                jobs.push_back({ ti.data + (size_t) take[i].e * ti.nb2, ti.file_off + (size_t) take[i].e * ti.nb2, ti.nb2, ti.fdi, ti.direct, ti.repack ? ti.tensor : nullptr });
                jobs.back().node = s;      // the pack groups the three slices of an expert by node
                n_taken++;
            }
        }
        const auto r0 = std::chrono::steady_clock::now();
        std::vector<pack_job_t *> pjs;
        pack_extract(jobs, pjs);
        do_reads(jobs, &pjs);
        fprintf(stderr, "njae: warm start loaded %zu expert tensors (%.2f GiB, %.0f%% of the cache) in %.1f s\n", n_taken, acc / (double) (1u << 30),
                100.0 * acc / (double) budget, std::chrono::duration<double>(std::chrono::steady_clock::now() - r0).count());
    }

    // LAUNCHER-1396: background read-ahead of the warm start. Windows kits run llama.cpp without its whole-file PrefetchVirtualMemory (patch 0097,
    // lower RAM peak while loading), so the file is cold when the warm start runs at the first graph (turn 1) and reads the cache's most used experts
    // (12.6 GiB for the 35B at 128k) from disk: about 2.3 s on turn 1 (prompt -12 %). A thread asks the system to read exactly those ranges, in the
    // background, while llama.cpp is still loading. A hint only (no copy, no working set): the warm start's own reads are unchanged and find the pages cached.
    // Windows: default on. Linux: default off (the kits' llama.cpp keeps its stock MADV_WILLNEED there, 0097 is not set, so the file is not cold; nothing to fix).
    // MOE_CACHE_PREFETCH_EXPERTS=0/1 overrides; the launcher passes 0 under --exact.
    //
    // prefetch_announce: called by buf_init_tensor for every expert tensor llama.cpp puts into our buffer. llama.cpp allocates every buffer before it loads the first
    // weight (memory-fit pass: dummy buffers, no init_tensor), so when the first weight arrives the whole expert set, the profile and the start budget are known.
    // It checks only the tensor's name and size against the GGUF table, not register_tensor's same-bytes and layout checks (those need the weights, which are not
    // loaded yet): for a model that is not the one MOE_CACHE_GGUF describes the read-ahead may therefore differ from the warm start. It is a hint only; no data is used from it.
    void prefetch_announce(const ggml_tensor * t) {
        auto ft = file_tensors.find(t->name);
        if (ft == file_tensors.end() || ft->second.second != t->nb[2] * (size_t) t->ne[2]) {
            return;
        }
        std::lock_guard<std::mutex> lk(pf_mu);
        if (!pf_names.insert(t->name).second) {
            return;
        }
        mcwarm::tens_t w;
        sscanf(t->name, "blk.%d.", &w.layer);
        w.nb2 = t->nb[2];
        w.n_expert = t->ne[2];
        auto sh = file_shard.find(t->name);
        w.fdi = sh != file_shard.end() ? sh->second : 0;
        w.file_off = ft->second.first;
        pf_tens.push_back(w);
    }

    // called once, at the first expert weight (buf_set): plan, then start the thread
    void prefetch_start() {
        if (pf_started.exchange(true)) {
            return;
        }
        std::vector<mcwarm::tens_t> ts;
        {
            std::lock_guard<std::mutex> lk(mu);
            if (preload_done) {
                return;
            }
        }
        const bool def_on = plat::is_windows;
        const char * ev = njae_getenv("MOE_CACHE_PREFETCH_EXPERTS");
        if (!mcwarm::switch_value(ev, def_on)) {
            if (ev && *ev) {
                fprintf(stderr, "njae: expert read-ahead: off (NJAE_PREFETCH_EXPERTS=%s)\n", ev);
            }
            return;
        }
        plat::file_prefetch_init();      // resolve the Windows API here, on this thread, not in the worker (loader lock; see platform.h)
        if (!win_view || views.empty()) {
            fprintf(stderr, "njae: expert read-ahead: not started (the cache holds its experts in private memory, not in file views)\n");
            return;
        }
        {
            // only when the whole model file fits the RAM the server may use: the smallest of the plugin's cap (ram_cap(): MOE_CACHE_MAX_RAM_GB / the launcher's limit),
            // physical RAM minus the plugin's margin, the limit the cache is sized under (limit_bytes: --ram, MOE_CACHE_RAM_GIB; 0 in fixed-size mode) and the job / cgroup limit read afresh (read_mem_limit(), which neither the override nor fixed-size mode can lift)
            size_t file_total = 0;
            for (size_t vs : view_sizes) {
                file_total += vs;
            }
            const size_t cap = pf_ram_cap ? pf_ram_cap : mcwarm::eligible_limit(ram_cap(), plat::mem_total(), limit_bytes, read_mem_limit());
            if (!mcwarm::file_fits(file_total, cap)) {
                fprintf(stderr, "njae: expert read-ahead: model file %.1f GiB larger than RAM %.1f GiB (the server's RAM limit): read-ahead off\n",
                        file_total / 1073741824.0, cap / 1073741824.0);
                return;
            }
        }
        {
            std::lock_guard<std::mutex> lk(pf_mu);
            ts = pf_tens;
        }
        size_t bud = 0;
        {
            std::lock_guard<std::mutex> lk(mu);
            bud = budget;
        }
        const char * pa = njae_getenv("MOE_CACHE_PRELOAD_ALL");
        const mcwarm::plan_t wp = mcwarm::plan(ts, [this](int l, int e) { return learned.at(l, e); }, preload_on, mcenv::is_off(pa), preload_frac, bud);
        std::vector<mcwarm::range_t> rs = mcwarm::ranges(ts, wp);
        // only what lies inside the mapped file
        rs.erase(std::remove_if(rs.begin(), rs.end(), [this](const mcwarm::range_t & r) {
            return (size_t) r.fdi >= views.size() || r.off + r.len > view_sizes[(size_t) r.fdi];
        }), rs.end());
        size_t bytes = 0;
        for (const auto & r : rs) {
            bytes += r.len;
        }
        if (rs.empty()) {
            fprintf(stderr, "njae: expert read-ahead: nothing to read ahead (%s)\n",
                    ts.empty() ? "no expert tensors in the cache" : preload_on ? "the warm start plan is empty" : "no usage profile yet, and the experts do not all fit the cache");
            return;
        }
        fprintf(stderr, "njae: expert read-ahead: %.2f GiB of the warm start (%s, %zu ranges) are asked for in the background while the model loads (a hint) (NJAE_PREFETCH_EXPERTS=0 turns it off)\n",
                bytes / 1073741824.0, preload_on ? "from the usage profile" : "every expert, no profile yet", rs.size());
        try {                // an advisory helper: if the system refuses another thread, the load goes on without it (Codex 0d29a820)
        std::lock_guard<std::mutex> th_lk(pf_th_mu);
        if (pf_th.joinable()) {      // ENGINE-1620: a read-ahead of an earlier load still runs (unload and load raced): stop it first; assigning over a joinable thread aborts
            pf_stop = true;
            mcthr::join_safe(pf_th);
            pf_stop = false;
        }
        pf_th = std::thread([this, rs, bytes] {
            mcthr::mark_own();
            const auto t0 = std::chrono::steady_clock::now();
            const size_t keep = live_keep;
            const size_t done = mcwarm::run(rs, (size_t) 256 << 20,
                [this, keep] {
                    if (pf_stop.load()) {
                        return true;      // shutting down
                    }
                    if (keep) {           // RAM-LIVE line: checked between 256 MiB batches; a batch already asked for is not taken back
                        const size_t av = plat::mem_available();
                        if (av && av < keep) {
                            return true;
                        }
                    }
                    return false;
                },
                [this](const mcwarm::range_t & r) { plat::file_prefetch(views[(size_t) r.fdi] + r.off, r.len); });
            fprintf(stderr, "njae: expert read-ahead: asked the system for %.2f of %.2f GiB in %.1f s%s\n", done / 1073741824.0, bytes / 1073741824.0,
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), done < bytes ? " (stopped early: shutdown, or the RAM line)" : "");
        });
        } catch (const std::exception & e) {
            fprintf(stderr, "njae: expert read-ahead: not started (no thread: %s)\n", e.what());
        }
    }

    // CACHE-058 (MOE_CACHE_DROP_READAHEAD=1, default off): when the cache holds its own copy in private memory, the page cache copy of the model
    // files (llama.cpp's load, the warm start's buffered fallback, read-ahead) is only a second copy that the kernel then trades against the cache
    // or swaps it out for. Drop it once, after the startup fill. File-view mode keeps the page cache as the cache and is left alone.
    void drop_readahead() {
        if (!mcram::drop_wanted() || win_view) {
            return;
        }
        int n = 0;
        for (const plat::file_t & f : fds) {
#ifndef _WIN32
            n += mcram::drop_file_cache(f.fd) ? 1 : 0;
#else
            (void) f;
#endif
        }
        if (n) {
            fprintf(stderr, "njae: dropped the read-ahead page cache of %d model file(s) after the startup fill (NJAE_DROP_READAHEAD)\n", n);
        }
    }

    // RAM-LIVE status: one line every 15 s (at once on a squeeze, at most every 5 s) with what the process holds and what the system has left, so a run that
    // starves the machine shows which memory it was (the cache's private memory, the mapped model file, or somebody else's). Needs live_keep.
    void live_status(uint64_t now, bool squeeze) {
        if (now < live_log_ms + (squeeze ? 5000 : 15000)) {
            return;
        }
        live_log_ms = now;
        const plat::proc_mem_t pm = plat::proc_mem();
        const double g = 1073741824.0;
        fprintf(stderr, "njae: mem: system available %.2f GiB (keep %.2f)%s | this process: working set %.2f GiB = private %.2f + mapped files %.2f | cache budget %.2f GiB, "
                        "resident experts %.2f GiB, file views %.2f GiB, working-set minimum %.2f GiB | live: shrinks %llu, grows %llu\n", live_avail / g, live_keep / g, squeeze ? " UNDER THE LINE" : "", pm.total / g, pm.priv / g,
                pm.mapped / g, budget / g, resident_bytes / g, view_bytes / g, ws_min_cur / g, (unsigned long long) live_shrinks, (unsigned long long) live_grows);
    }

    // PACKAGING-011: the readings, through descriptors kept open (pread at 0; no fopen per call). Windows: the system calls as before
    static size_t probe_rss_read() {
#if defined(_WIN32)
        return plat::rss_private();
#else
        static const mcproc::kept_file_t f("/proc/self/status");
        size_t v = 0;
        return f.read_kb("RssAnon", v) ? v : plat::rss_private();
#endif
    }
    static size_t probe_avail_read() {
#if defined(_WIN32)
        return plat::mem_available();
#else
        static const mcproc::kept_file_t f("/proc/meminfo");
        size_t v = 0;
        return f.read_kb("MemAvailable", v) ? v : plat::mem_available();
#endif
    }
    bool probe_wants_avail() const { return live_keep && mclive::follows(win_view, plat::is_windows); }
    // called BEFORE the cache lock is taken (prepare_group): a sample at most every 250 ms, by whichever thread wins the slot; one atomic load otherwise
    // returns true when it took a sample (the caller then calls probe_take_base under mu)
    bool probe_refresh() {
        return auto_mode && mem_probe.refresh(mcproc::now_ms(), probe_wants_avail(), probe_rss_read, probe_avail_read);
    }
    // mu held: the cache's private bytes now (marked but not read yet is not in RAM yet)
    size_t probe_priv_now() const {
        const size_t held = resident_bytes > view_bytes ? resident_bytes - view_bytes : 0;
        return held > pending_bytes ? held - pending_bytes : 0;
    }
    // mu held: tie a new sample to the cache's private bytes at this moment. PACKAGING-1658: prepare_group calls it right after the lock when its
    // probe_refresh sampled, so the reads of that group count as growth since the sample (they used to be taken as the base when tune() first
    // used the sample, after the group's reads: up to one flush missing from the estimate until the next sample)
    void probe_take_base() {
        const uint64_t g = mem_probe.gen.load(std::memory_order_acquire);
        if (g != probe_gen_used) {
            probe_gen_used = g;
            probe_priv_at = probe_priv_now();
        }
    }
    // mu held: the process's private RAM now (see mcproc::estimate): the last sample plus what the cache loaded or dropped since the sample's base
    size_t probe_rss() {
        if (mem_probe.gen.load(std::memory_order_acquire) == 0) {
            mem_probe.refresh(mcproc::now_ms(), probe_wants_avail(), probe_rss_read, probe_avail_read);      // no sample yet (first call): take one here
        }
        probe_take_base();
        return mcproc::estimate(mem_probe.rss.load(std::memory_order_relaxed), probe_priv_at, probe_priv_now());
    }

    // auto mode: keep the real anonymous memory of the process under (limit - margin). Called every 4 (async) or 32 groups and after reads.
    void tune() {
        if (max_budget == 0) {
            size_t tot = 0, big = 0;
            for (const auto & t : tensors) {
                tot += t->nb2 * (size_t) t->n_expert;
                big = std::max(big, t->nb2 * (size_t) t->n_expert);
            }
            max_budget = tot;
            min_budget = std::min(tot, 3 * big);
            budget = std::min(budget, max_budget);
            const size_t tgt = limit_bytes > margin ? limit_bytes - margin : limit_bytes / 2;
            if (min_budget + ((size_t) 512 << 20) > tgt) {
                fprintf(stderr, "njae: warning: the memory limit (%.1f GiB) is very small for this model (the cache needs at least %.1f GiB); expect out-of-memory kills\n",
                        limit_bytes / 1073741824.0, min_budget / 1073741824.0);
            }
        }
        const size_t rss = probe_rss() + view_bytes;     // the file-view cache's experts are not private memory but are this cache's (PACKAGING-011: sampled, see probe_rss)
        if (!rss) {
            return;
        }
        size_t target = limit_bytes > margin ? limit_bytes - margin : limit_bytes / 2;
        if (peers_on && peer_ceiling.load() != (size_t) -1) {
            target = peer_ceiling.load();     // N2: the room the other servers of the registry leave (mc_state_peers.inl)
        }
        // RAM-LIVE: the system's available RAM is the second line: this process never takes it under live_keep (src/mc_livecap.h). Not on the Linux file-view
        // path: evicting there only drops mapped pages to the page cache, which MemAvailable counts already, so the figure would not rise and the cache would
        // shrink to its floor (critic 2026-11-17). Probed at most every 250 ms; after a live shrink the figure is given 500 ms to settle before the next one.
        size_t live_room_ok = 1;
        bool live_limited = false;
        if (live_keep && mclive::follows(win_view, plat::is_windows)) {
            const uint64_t now = (uint64_t) std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
            if (!live_last_ms || now >= live_last_ms + 250) {
                const size_t pa = mem_probe.avail.load(std::memory_order_relaxed);     // PACKAGING-011: the sample taken outside the lock
                live_avail = pa ? pa : probe_avail_read();
                live_last_ms = now;
            }
            const bool settling = now < live_settle_ms;
            const size_t lt = settling ? target : mclive::ceiling(target, rss, live_avail, live_keep);
            live_limited = lt < target;
            target = lt;
            live_room_ok = !settling && mclive::grow_allowed(live_avail, live_keep, now, live_grow_ms) ? 1 : 0;
            live_status(now, live_avail && live_avail < live_keep);
        }
        // bytes of expert data that are really in memory (pending ones are marked but not read yet)
        const size_t have = resident_bytes > pending_bytes ? resident_bytes - pending_bytes : 0;
        // Windows: every loaded expert is committed memory; near the commit limit (RAM + page file) a commit fails and the next write crashes.
        // Keep commit_keep() free (2 GiB or 8 % of the commit limit): shrink by what is missing (on Linux commit_available() is unlimited)
        const size_t commit_free = plat::commit_available(), commit_keep = plat::commit_keep();
        const size_t commit_short = !win_view && commit_free < commit_keep ? commit_keep - commit_free : 0;   // file-view experts use no commit
        if (commit_short && !commit_warned) {
            commit_warned = true;
            fprintf(stderr, "njae: warning: the system is close to its commit limit (%.2f GiB left of RAM + page file): the cache shrinks to "
                    "stay below it; a larger page file avoids this\n", commit_free / 1073741824.0);
        }
        if (rss > target || commit_short) {
            // over the target: the new budget is what is loaded now minus the excess, so eviction starts at once
            const size_t over = std::max(rss > target ? rss - target : 0, commit_short) + ((size_t) 64 << 20);
            size_t nb = have > over ? have - over : 0;
            nb = std::min(std::max(nb, min_budget), budget);
            budget_peak = std::max(budget_peak, budget);
            if (nb < budget) {
                budget = nb;
                tune_shrinks++;
                if (live_limited) {
                    live_shrinks++;
                    live_settle_ms = (uint64_t) std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count() + 500;
                }
                if (mcshrink::under_set(budget, budget_peak, max_budget, under_set_warned)) {
                    // LAUNCHER-1650 (PC 030): the budget fell under the CPU-held experts (9.36 -> 7.61 GiB against ~10 GB) and the half-of-peak line below never fired
                    under_set_warned = true;
                    const double other = (double) (rss > have ? rss - have : 0) / 1073741824.0;
                    fprintf(stderr, "njae: warning: the expert cache shrank from %.2f to %.2f GiB, under the %.2f GiB of experts it serves (the CPU layers' experts), "
                            "because the rest of llama-server now uses %.2f GiB (limit %.2f GiB; its context checkpoints and saved conversations grow there): "
                            "decode reads more experts again. Fewer checkpoints (-- --ctx-checkpoints N), a smaller context or a larger --ram leaves it more room\n",
                            budget_peak / 1073741824.0, budget / 1073741824.0, max_budget / 1073741824.0, other, limit_bytes / 1073741824.0);
                }
                if (!shrink_warned && budget < budget_peak / 2) {
                    // desktop PC 2026-10-26: the cache fell from 14 to 2 GiB without a word; the user only saw a slow server. (The ~15 GB that
                    // llama-server took there was llama.cpp's model-file pages left in its working set, I37, now released at the first graph)
                    shrink_warned = true;
                    const double other = (double) (rss > have ? rss - have : 0) / 1073741824.0;
                    fprintf(stderr, "njae: warning: the expert cache shrank from %.1f to %.1f GiB because the rest of llama-server now uses %.1f GiB "
                            "(limit %.1f GiB): expect many SSD reads. A smaller context, a smaller --cache-ram or closing other programs "
                            "leaves it more room\n", budget_peak / 1073741824.0, budget / 1073741824.0, other, limit_bytes / 1073741824.0);
                }
            }
            while (resident_bytes > budget) {
                int v = pick_victim();
                if (v < 0) {
                    break;
                }
                evict(v);
            }
        } else if (resident_bytes + ((size_t) 512 << 20) >= budget && rss + ((size_t) 512 << 20) < target && budget < max_budget && live_room_ok) {
            // the cache is full and there is clearly room: grow, at most 1 GiB per step (RAM-LIVE: 256 MiB, once a second, 1 GiB over the line)
            size_t g = std::min<size_t>(target - rss - ((size_t) 256 << 20), (size_t) 1 << 30);
            if (live_keep) {
                g = std::min(g, mclive::grow_step(live_avail, live_keep));
            }
            if (g) {
                if (live_keep) {
                    live_grow_ms = (uint64_t) std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
                }
                budget = std::min(max_budget, budget + g);
                tune_grows++;
                if (live_keep) {
                    live_grows++;
                }
            }
        }
        update_ws_min();
    }

    // Windows file-view cache: a hard working-set minimum of the cache budget plus the rest of the process, so the system does not trim the
    // resident experts' file pages (it would otherwise take them first: they are not private). Set again when the target moves by 256 MiB.
    void update_ws_min() {
        if (!win_view || !plat::is_windows) {      // Linux view prototype: no working-set minimum (no mlock either)
            return;
        }
        const size_t step = (size_t) 256 << 20;
        const size_t want = budget + read_rss_anon() + step;
        if (ws_min_cur && (want > ws_min_cur ? want - ws_min_cur : ws_min_cur - want) < step) {
            return;
        }
        size_t w = want;
        while (w >= ((size_t) 1 << 30) && !plat::ws_min_set(w)) {
            w = w / 4 * 3;
        }
        if (w < ((size_t) 1 << 30)) {
            if (!ws_min_warned) {
                ws_min_warned = true;
                fprintf(stderr, "njae: NJAE_WIN_VIEW: Windows refused a working-set minimum of %.2f GiB (error %lu): resident experts may be "
                                "trimmed to the file cache (still correct, slower)\n", want / 1073741824.0, plat::commit_error());
            }
            return;
        }
        if (!ws_min_cur || (w < want && !ws_min_warned)) {
            fprintf(stderr, "njae: NJAE_WIN_VIEW: working-set minimum %.2f GiB%s\n", w / 1073741824.0, w < want ? " (less than asked: the system could not guarantee more)" : "");
            ws_min_warned = ws_min_warned || w < want;
        }
        ws_min_cur = w;
    }

    // N3: the server has been idle for a while (the on-demand listener asks: SIGUSR2 on Linux, event Local\moe-cache-idle-<pid> on Windows).
    // Give the cache's RAM back to the system but keep the process, so the next request needs no restart (PC: +0.5 s instead of a 34 s start).
    // File-view experts (Windows) stay marked resident: the hard minimum is dropped and the working set emptied, so their pages move to the
    // standby list, still in RAM unless another program needs it (a page taken meanwhile is read from the file again: slower, never wrong).
    // On Linux the view pages are unmapped from the process (MADV_COLD + DONTNEED), the same effect. Private-memory experts (MOE_CACHE_WIN_VIEW=0,
    // or repacked experts next to the view) are evicted and read again when used. The next graph sets the minimum again.
    void idle_release() {
        std::lock_guard<std::mutex> lk(mu);
        const size_t before = resident_bytes;
        size_t freed = 0;
        if (win_view) {
            plat::ws_release();
            ws_min_cur = 0;
            freed = view_bytes;
#ifndef _WIN32
            // Linux has no working set to empty (ws_release is a no-op there): take the view pages out of this process instead, the same effect as
            // on Windows. The experts stay marked resident; their pages stay in the page cache and are mapped again on use (audit 2026-10-29 N1:
            // the Linux view default made idle release a no-op that still said "given back")
            for (const auto & tp : tensors) {
                const tinfo_t & ti = *tp;
                if (ti.view && ti.n_expert > 0) {
                    const uintptr_t a = ((uintptr_t) ti.data + PAGE - 1) / PAGE * PAGE;
                    const uintptr_t b = ((uintptr_t) ti.data + (size_t) ti.n_expert * ti.nb2) / PAGE * PAGE;
                    if (b > a) {
                        plat::file_view_drop((void *) a, b - a);
                    }
                }
            }
#endif
            // experts in private memory next to the view (repacked ones) are evicted as without the view, on both systems
            for (const auto & tp : tensors) {
                const tinfo_t & ti = *tp;
                if (ti.view) {
                    continue;
                }
                for (int64_t e = 0; e < ti.n_expert; e++) {
                    const int v = ti.node0 + (int) e;
                    if (nodes[v].resident && !in_use(nodes[v])) {
                        freed += ti.nb2;
                        evict(v);
                    }
                }
            }
        } else {
            for (int c = 0; c < nclass; c++) {
                for (int v = lruc[c]; v >= 0;) {
                    const int prev = nodes[v].prev;
                    if (!in_use(nodes[v])) {
                        evict(v);
                    }
                    v = prev;
                }
            }
            freed = before - resident_bytes;
        }
        idle_released = true;
        idle_releases++;
        fprintf(stderr, "njae: idle: %.2f GiB of experts given back to the system (%s); the next request uses the same server\n", freed / 1073741824.0,
                win_view ? "pages left in the file cache, read again only if another program took them" : "read again from the model file when used");
    }

