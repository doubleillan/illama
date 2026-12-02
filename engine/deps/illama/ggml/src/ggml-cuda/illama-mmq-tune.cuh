// Shape-local MMQ tuning inspired by NInfer's separate decode/prefill schedules.
// No weight conversion, precision change, or model-specific dimensions. Opt-in.
#pragma once
#include <algorithm>
#include <array>
#include <cstdlib>
#include <map>
#include <mutex>
#include <vector>

static bool illama_mmq_tune_enabled() {
    static const bool enabled = [] {
        const char * value = std::getenv("ILLAMA_MMQ_TUNE");
        return value && std::strcmp(value, "1") == 0;
    }();
    return enabled;
}

// Timing never runs under graph capture. Workspaces are prepared by the caller
// for the largest admitted tile, and every timed call overwrites the same result.
template<class Launch>
static int illama_mmq_tune(const mmq_args & args, int device, int cc, ggml_prec precision,
                           cudaStream_t stream, const std::vector<int> & choices, Launch launch) {
    if (!illama_mmq_tune_enabled() || choices.size() < 2 || args.ids_dst) return args.J_best;
    using Key = std::array<int64_t, 19>;
    const Key key = {device, args.type_x, precision, args.ncols_x, args.nrows_x,
        args.ncols_y, args.nrows_dst, args.nchannels_x, args.nchannels_y,
        args.nsamples_x, args.nsamples_y, args.stride_row_x, args.stride_channel_x,
        args.stride_channel_y, args.stride_channel_dst, args.stride_sample_x,
        args.stride_sample_y, args.stride_sample_dst, args.ncols_max};
    static std::mutex guard;
    static std::map<Key, int> selected;
    std::unique_lock<std::mutex> lock(guard);
    auto found = selected.find(key);
    if (found != selected.end()) return found->second;
    // Bound startup work and persistent host metadata, including variable prompt tails.
    if (selected.size() >= 32) return args.J_best;
    cudaStreamCaptureStatus capture;
    CUDA_CHECK(cudaStreamIsCapturing(stream, &capture));
    if (capture != cudaStreamCaptureStatusNone) return args.J_best;
    cudaEvent_t start, end;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&end));
    int best = args.J_best;
    float best_ms = 0.0f;
    auto measure = [&](int tile) {
        mmq_args candidate = args; candidate.J_best = tile;
        launch(candidate); // warm caches and first-use kernel setup, outside samples
        std::array<float, 3> samples;
        for (float & sample : samples) {
            CUDA_CHECK(cudaEventRecord(start, stream));
            launch(candidate);
            CUDA_CHECK(cudaEventRecord(end, stream));
            CUDA_CHECK(cudaEventSynchronize(end));
            CUDA_CHECK(cudaEventElapsedTime(&sample, start, end));
        }
        std::sort(samples.begin(), samples.end());
        return samples[1];
    };
    best_ms = measure(best);
    const float baseline_ms = best_ms;
    for (int tile : choices) {
        if (tile == args.J_best) continue;
        const float elapsed = measure(tile);
        // Keep the original schedule when timing differences are within noise.
        if (elapsed < best_ms * 0.97f) { best_ms = elapsed; best = tile; }
    }
    CUDA_CHECK(cudaEventDestroy(end));
    CUDA_CHECK(cudaEventDestroy(start));
    selected.emplace(key, best);
    GGML_LOG_INFO("illama mmq tune: device=%d cc=%d type=%s K=%lld N=%lld tokens=%lld tile=%d->%d %.4f->%.4f ms\n",
        device, cc, ggml_type_name(args.type_x), (long long)args.ncols_x,
        (long long)args.nrows_x, (long long)args.ncols_y, args.J_best, best,
        baseline_ms, best_ms);
    return best;
}
