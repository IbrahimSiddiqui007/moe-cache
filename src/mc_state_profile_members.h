// CLEANUP-002: usage profile and warm start members
// A data-only base of state_t (src/mc_state.inl): the members moved here unchanged, so every s.name and every method of state_t still reads them by the same name.
#pragma once

struct state_profile_t {
    // usage profile and warm start
    std::string profile_path;          // learn here and warm start from it
    std::string warm_path;             // warm start only
    bool   preload_on = false;
    bool   preload_done = false;
    double preload_frac = -1.0;        // < 0: everything if it fits, else 0.7
    double profile_decay = 0.5;
    uint64_t fingerprint = 0;
    usage_t learned;
    std::vector<std::vector<double>> session;   // [layer][expert] picks of this run
    uint64_t groups_since_save = 0;
    // LAUNCHER-1396: background read-ahead of the warm start's file ranges (prefetch_start in mc_state_profile.inl)
    std::mutex pf_th_mu;                      // ENGINE-1620: taken by every start and join of pf_th (a start never overwrites a running thread)
    std::mutex pf_mu;                         // guards pf_tens / pf_names (announced while llama.cpp allocates its buffers)
    std::vector<mcwarm::tens_t> pf_tens;      // every expert tensor llama.cpp put into our buffers, known before the first weight is loaded
    std::set<std::string> pf_names;
    std::atomic<bool> pf_started{false};               // the thread was started (or the reason it was not was printed): once per loaded model (forget_range resets it when the model is unloaded)
    size_t pf_ram_cap = 0;                    // tests: the RAM cap the file-size check uses (0 = ram_cap(), else physical RAM)
    std::atomic<bool> pf_stop{false};
    std::thread pf_th;
};
