// dev/tools/vision/illama_vision.cpp - the image half of illama's multimodal path.
//
// Turns an image into the embeddings the text model reads in place of its <|image_pad|> tokens, with llama.cpp's
// mtmd library and the model's mmproj file (vision encoder + projector).  The engine does the rest: it places the
// rows at the image's pad tokens and gives them their 2-D M-RoPE positions (see --serve GENI in generate.cpp).
//
//   illama vision --mmproj <mmproj.gguf> [--model <text model .gguf, first split>] [--gpu] [--threads N]
//                 [--max-tokens N] [--min-tokens N] [--flash-attn on|off|auto]
// Flash attention defaults to auto, and to off on the CPU when ggml is built with AVX-512 (see main).
//
// Resident: prints "READY <n_embd>", then per stdin line
//   ENC <image path> <output path>   ->  "OK <n_tokens> <nx> <ny> <ms>"  or  "ERR <message>"
//   QUIT
// The output file is  int32 {0x31455653 'SVE1', n_tokens, nx, ny, n_embd}  then float32 [n_tokens][n_embd],
// row i at grid position (x = i % nx, y = i / nx).  The text model is opened vocab-only (no weights).
#include "ggml-cpu.h"
#include "gguf.h"
#include "llama.h"
#include "mtmd.h"
#include "mtmd-helper.h"

#include <algorithm>
#if !defined(_WIN32)
#include <fcntl.h>
#include <unistd.h>
#endif
#include <chrono>
#ifdef _WIN32
#include <io.h>
#include <fcntl.h>
#endif
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

void quiet_log(ggml_log_level level, const char* text, void*) {
    if (level >= GGML_LOG_LEVEL_WARN) std::fputs(text, stderr);
}

// "ENC <image> <out>": paths may contain spaces, so the image path ends at the last " " before the output path;
// the server always writes paths without spaces, but a user calling the tool by hand might not
bool parse_enc(const std::string& line, std::string& img, std::string& out) {
    if (line.rfind("ENC ", 0) != 0) return false;
    const std::string rest = line.substr(4);
    const size_t sp = rest.rfind(' ');
    if (sp == std::string::npos || sp == 0) return false;
    img = rest.substr(0, sp);
    out = rest.substr(sp + 1);
    return !img.empty() && !out.empty();
}

}  // namespace

#ifdef ILLAMA_WITH_LLAMA
int illama_vision_main(int argc, char** argv) {
#else
int main(int argc, char** argv) {
#endif
    std::string mmproj, model, one_image;bool sve_stdout=false, ram_server=false;
    bool gpu = false;
    int threads = 0, max_tokens = 0, min_tokens = 0;
    llama_flash_attn_type fa = LLAMA_FLASH_ATTN_TYPE_AUTO;
    bool fa_given = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) { std::fprintf(stderr, "%s needs a value\n", a.c_str()); std::exit(2); }
            return argv[++i];
        };
        if(a=="--encode-stdout")one_image=next();
        else if(a=="--sve-stdout"){one_image=next();sve_stdout=true;}
        else if(a=="--ram-server")ram_server=true;
        else if(a=="--sve-output")sve_stdout=true;
        else if (a == "--mmproj") mmproj = next();
        else if (a == "--model") model = next();
        else if (a == "--gpu") gpu = true;
        else if (a == "--threads") threads = std::atoi(next().c_str());
        else if (a == "--max-tokens") max_tokens = std::atoi(next().c_str());
        else if (a == "--min-tokens") min_tokens = std::atoi(next().c_str());   // mtmd image_min_tokens (#767)
        else if (a == "--flash-attn") {   // FA keeps K and V in FP16; off = the attention in FP32
            const std::string v = next();
            fa = v == "on" ? LLAMA_FLASH_ATTN_TYPE_ENABLED : v == "off" ? LLAMA_FLASH_ATTN_TYPE_DISABLED
                                                                        : LLAMA_FLASH_ATTN_TYPE_AUTO;
            fa_given = true;
        }
        else { std::fprintf(stderr, "unknown argument %s\n", a.c_str()); return 2; }
    }
    if (mmproj.empty()) {
        std::fprintf(stderr, "usage: illama vision --mmproj <mmproj.gguf> [--model <model.gguf>] [--gpu] [--threads N] "
                             "[--max-tokens N] [--min-tokens N] [--flash-attn on|off|auto]\n");
        return 2;
    }
    // On the CPU the GPU stays unseen: a CUDA build otherwise opens a context there (measured: 0.4-0.7 GB of VRAM,
    // 150-260 expert slots less for the engine beside it).  Before anything reaches the CUDA runtime.
    if (!gpu) {
#ifdef _WIN32
        _putenv_s("CUDA_VISIBLE_DEVICES", "-1");
#else
        setenv("CUDA_VISIBLE_DEVICES", "-1", 1);
#endif
    }
    if (gpu && model.empty()) {
        // A projector-only run uses the V4.1 linear span. Match its FP32 matmuls on CUDA too.
#ifdef _WIN32
        _putenv_s("NVIDIA_TF32_OVERRIDE", "0");
#else
        setenv("NVIDIA_TF32_OVERRIDE", "0", 1);
#endif
    }
    llama_log_set(quiet_log, nullptr);
    mtmd_helper_log_set(quiet_log, nullptr);
    llama_backend_init();

    const auto load_t0 = std::chrono::steady_clock::now();
#if !defined(_WIN32) && !defined(__APPLE__)   // macOS has no posix_fadvise
    // ask the OS for the projector file up front (128 KiB steps) so the loader's sequential reads find it cached;
    // ILLAMA_READ_AHEAD=0 turns it off, as in the engine
    if (const char* ra = std::getenv("ILLAMA_READ_AHEAD"); ra == nullptr || std::atoi(ra) != 0) {
        const int fd = open(mmproj.c_str(), O_RDONLY);
        if (fd >= 0) {
            const off_t n = lseek(fd, 0, SEEK_END);
            for (off_t at = 0; at < n; at += (off_t) (128 << 10))
                (void) posix_fadvise(fd, at, std::min<off_t>((off_t) (128 << 10), n - at), POSIX_FADV_WILLNEED);
            close(fd);
        }
    }
#endif
    llama_model_params mp = llama_model_default_params();
    mp.vocab_only = true;
    llama_model* text = model.empty() ? nullptr : llama_model_load_from_file(model.c_str(), mp);
    if (!model.empty() && !text) { std::printf("ERR cannot open the text model %s\n", model.c_str()); std::fflush(stdout); return 1; }

    mtmd_context_params cp = mtmd_context_params_default();
    cp.use_gpu = gpu;
    cp.print_timings = false;
    cp.warmup = false;
    // On the CPU "auto" turns flash attention on.  ggml's fast (tiled) CPU kernel for it needs the head size, 72 in this
    // encoder, to be a multiple of the vector width: 8 floats with AVX2 (the release builds), 16 with AVX-512 (a build
    // from source on a CPU that has it), where ggml falls back to a kernel that is several times slower and accumulates
    // in FP16.  A 1024x1024 picture on a Ryzen 7 7700X, 8 threads: AVX2 8-10 s with it, 14-15 s without; AVX-512 44 s
    // with it (26% off the FP32 attention's output), 13 s without.
    if (!gpu && !fa_given && ggml_cpu_has_avx512()) fa = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cp.flash_attn_type = fa;
    // on the CPU without --threads: one per core (mtmd's own default is 4 threads)
    if (threads <= 0 && !gpu) threads = std::max(1u, std::thread::hardware_concurrency() / 2);
    if (threads > 0) cp.n_threads = threads;
    if (max_tokens > 0) cp.image_max_tokens = max_tokens;
    if (model.empty()) sve_stdout = true;
    if (min_tokens > 0) cp.image_min_tokens = min_tokens;
    mtmd_context* ctx = mtmd_init_from_file(mmproj.c_str(), text, cp);
    if (!ctx || !mtmd_support_vision(ctx)) {
        std::printf("ERR cannot load the vision encoder %s\n", mmproj.c_str());
        std::fflush(stdout);
        return 1;
    }
    std::fprintf(stderr, "illama-vision: model files loaded in %.1f s\n",
                 std::chrono::duration<double>(std::chrono::steady_clock::now() - load_t0).count());
    // a vocab-only model reports no hparams, so the width comes from the projector: its output is the model's input
#ifdef ILLAMA_WITH_LLAMA
    const int n_embd = mtmd_get_vision_embd_dim(ctx);
#else
    int n_embd = 0;
    {
        gguf_init_params gp{true, nullptr};
        gguf_context* gg = gguf_init_from_file(mmproj.c_str(), gp);
        const int64_t k = gg ? gguf_find_key(gg, "clip.vision.projection_dim") : -1;
        if (k >= 0) n_embd = (int) gguf_get_val_u32(gg, k);
        if (gg) gguf_free(gg);
    }
#endif
    if (n_embd <= 0) { std::printf("ERR the vision encoder has no projection_dim\n"); std::fflush(stdout); return 1; }
    auto encode_record = [&](const std::string& path) {
        std::vector<unsigned char> out;
        auto append=[&](const void* ptr,size_t size){
            if(!size)return;
            if(out.size()+size>256u*1024u*1024u)throw std::runtime_error("image record too large");
            const auto* begin=static_cast<const unsigned char*>(ptr);out.insert(out.end(),begin,begin+size);
        };
        auto put=[&](uint32_t v){append(&v,sizeof v);};
        auto bw=mtmd_helper_bitmap_init_from_file(ctx,path.c_str(),false,mtmd_helper_init_opt_default());
        if(!bw.bitmap)throw std::runtime_error("cannot read image");
        auto* chunks=mtmd_input_chunks_init();
        auto cleanup=[&](){mtmd_input_chunks_free(chunks);mtmd_bitmap_free(bw.bitmap);if(bw.video_ctx)mtmd_helper_video_free(bw.video_ctx);};
        try {
            const std::string marker=mtmd_default_marker();
            const mtmd_input_text txt{marker.c_str(),marker.size(),false,true};const mtmd_bitmap* bm[1]={bw.bitmap};
            if(mtmd_tokenize(ctx,chunks,&txt,bm,1)!=0)throw std::runtime_error("cannot tokenize image");
            if(!sve_stdout){put(0x3145564d);put(1);put(n_embd);put((uint32_t)mtmd_input_chunks_size(chunks));}
            int images=0;
            for(size_t i=0;i<mtmd_input_chunks_size(chunks);++i) {
                auto* ch=mtmd_input_chunks_get(chunks,i);const auto ty=mtmd_input_chunk_get_type(ch);
                size_t size=0;if(mtmd_input_chunk_save(ch,nullptr,0,&size)||size>16*1024*1024)throw std::runtime_error("invalid image metadata");
                std::vector<char> meta(size);if(mtmd_input_chunk_save(ch,meta.data(),size,nullptr))throw std::runtime_error("cannot serialize image metadata");
                const size_t rows=ty==MTMD_INPUT_CHUNK_TYPE_IMAGE?mtmd_input_chunk_get_n_tokens(ch):0;
                if(ty!=MTMD_INPUT_CHUNK_TYPE_IMAGE&&ty!=MTMD_INPUT_CHUNK_TYPE_TEXT)throw std::runtime_error("unsupported image chunk");
                if(rows&&mtmd_encode_chunk(ctx,ch)!=0)throw std::runtime_error("image encode failed");
                if(sve_stdout) {
                    if(!rows)continue;if(++images>1)throw std::runtime_error("native adapter requires one rectangular image chunk");
                    auto last=mtmd_image_tokens_get_decoder_pos(mtmd_input_chunk_get_tokens_image(ch),0,rows-1);
                    uint32_t nx=rows,ny=1;
                    if (mtmd_decode_use_mrope(ctx)) { nx=last.x+1; ny=last.y+1; }
                    if(nx*ny!=rows)throw std::runtime_error("native adapter requires rectangular positions");
                    put(0x31455653);put((uint32_t)rows);put(nx);put(ny);put(n_embd);
                } else {
                    put((uint32_t)ty);put((mtmd_decode_use_mrope(ctx)?1u:0u)|(rows&&mtmd_decode_use_non_causal(ctx,ch)?2u:0u));put((uint32_t)rows);put((uint32_t)size);append(meta.data(),size);
                }
                if(rows)append(mtmd_get_output_embd(ctx),sizeof(float)*n_embd*rows);
            }
        } catch(...) {cleanup();throw;}
        cleanup();return out;
    };
    if(!one_image.empty()) {
#ifdef _WIN32
        _setmode(_fileno(stdout),_O_BINARY);
#endif
        try {
            const auto out=encode_record(one_image);
            if(std::fwrite(out.data(),1,out.size(),stdout)!=out.size())throw std::runtime_error("encoder pipe closed");
        } catch(const std::exception& e) {std::fprintf(stderr,"%s\n",e.what());return 1;}
        mtmd_free(ctx);llama_model_free(text);llama_backend_free();return 0;
    }
    // Warm up at the LARGEST picture before READY: the encoder's GPU work buffers are allocated now, not at the first
    // real picture.  The server starts this process before the engine, so the engine sizes its expert cache from
    // what is really left; allocating ~1 GB later, on a GPU the engine has filled, made Windows page GPU memory and
    // the engine crawl to a standstill.  (A square image well above any cap; mtmd scales it to the token limit.)
    // On the CPU there is no VRAM to reserve, and the warm-up would only delay the engine's start by one encode
    // (~6 s at 1,024 tokens).
    if (!gpu) std::fprintf(stderr, "illama-vision: on the CPU, %d threads, no warm-up\n", threads);
    else {
        const auto warm_t0 = std::chrono::steady_clock::now();
        const uint32_t side = 2048;
        std::vector<unsigned char> rgb((size_t) side * side * 3, 128);
        mtmd_bitmap* bm = mtmd_bitmap_init(side, side, rgb.data());
        mtmd_input_chunks* chunks = mtmd_input_chunks_init();
        const std::string marker = mtmd_default_marker();
        mtmd_input_text txt{marker.c_str(), marker.size(), false, true};
        const mtmd_bitmap* bms[1] = {bm};
        int warm_tokens = 0;
        if (bm && mtmd_tokenize(ctx, chunks, &txt, bms, 1) == 0) {
            for (size_t c = 0; c < mtmd_input_chunks_size(chunks); ++c) {
                const mtmd_input_chunk* ch = mtmd_input_chunks_get(chunks, c);
                if (mtmd_input_chunk_get_type(ch) == MTMD_INPUT_CHUNK_TYPE_IMAGE && mtmd_encode_chunk(ctx, ch) == 0)
                    warm_tokens = (int) mtmd_input_chunk_get_n_tokens(ch);
            }
        }
        std::fprintf(stderr, "illama-vision: warmed up at %d image tokens in %.1f s\n", warm_tokens,
                     std::chrono::duration<double>(std::chrono::steady_clock::now() - warm_t0).count());
        mtmd_input_chunks_free(chunks);
        if (bm) mtmd_bitmap_free(bm);
    }
    if(ram_server) {
#ifdef _WIN32
        _setmode(_fileno(stdout),_O_BINARY);
#endif
        auto frame=[&](const void* data,uint64_t size){
            if(std::fwrite(&size,sizeof size,1,stdout)!=1||std::fwrite(data,1,(size_t)size,stdout)!=size)throw std::runtime_error("encoder pipe closed");std::fflush(stdout);
        };
        try {
            frame("READY",5);
            std::string path;
            while(std::getline(std::cin,path)) {
                if(!path.empty()&&path.back()=='\r')path.pop_back();
                if(path=="QUIT")break;
                try {const auto out=encode_record(path);frame(out.data(),out.size());}
                catch(const std::exception& e){const std::string error=std::string("ERR:")+e.what();frame(error.data(),error.size());}
            }
        } catch(const std::exception& e){std::fprintf(stderr,"%s\n",e.what());}
        mtmd_free(ctx);llama_model_free(text);llama_backend_free();return 0;
    }
    std::printf("READY %d\n", n_embd);
    std::fflush(stdout);

    std::string line;
    while (std::getline(std::cin, line)) {
        while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
        if (line == "QUIT") break;
        std::string img, out;
        if (!parse_enc(line, img, out)) { std::printf("ERR expected: ENC <image> <output>\n"); std::fflush(stdout); continue; }
        const auto t0 = std::chrono::steady_clock::now();
        mtmd_helper_bitmap_wrapper bw = mtmd_helper_bitmap_init_from_file(ctx, img.c_str(), false,
                                                                            mtmd_helper_init_opt_default());
        if (!bw.bitmap) { std::printf("ERR cannot read the image %s\n", img.c_str()); std::fflush(stdout); continue; }
        mtmd_input_chunks* chunks = mtmd_input_chunks_init();
        const std::string prompt = mtmd_default_marker();
        mtmd_input_text txt{prompt.c_str(), prompt.size(), false, true};
        const mtmd_bitmap* bm[1] = {bw.bitmap};
        std::string err;
        const mtmd_input_chunk* ichunk = nullptr;
        if (mtmd_tokenize(ctx, chunks, &txt, bm, 1) != 0) err = "the image could not be preprocessed";
        for (size_t c = 0; err.empty() && c < mtmd_input_chunks_size(chunks); ++c) {
            const mtmd_input_chunk* ch = mtmd_input_chunks_get(chunks, c);
            if (mtmd_input_chunk_get_type(ch) == MTMD_INPUT_CHUNK_TYPE_IMAGE) ichunk = ch;
        }
        if (err.empty() && !ichunk) err = "no image chunk";
        if (err.empty() && mtmd_encode_chunk(ctx, ichunk) != 0) err = "the vision encoder failed";
        if (err.empty()) {
            const mtmd_image_tokens* it = mtmd_input_chunk_get_tokens_image(ichunk);
            const int n = (int) mtmd_input_chunk_get_n_tokens(ichunk);
            // the grid from the decoder positions (nx/ny getters are deprecated): x and y of the last token
            const mtmd_decoder_pos last = mtmd_image_tokens_get_decoder_pos(it, 0, (size_t) n - 1);
            const bool mrope = mtmd_decode_use_mrope(ctx);
            const int nx = mrope ? (int) last.x + 1 : n;
            const int ny = mrope ? (int) last.y + 1 : 1;
            if (nx * ny != n) err = "the image grid is not rectangular (" + std::to_string(n) + " tokens)";
            const float* embd = mtmd_get_output_embd(ctx);
            FILE* f = err.empty() ? std::fopen(out.c_str(), "wb") : nullptr;
            if (err.empty() && !f) err = "cannot write " + out;
            if (f) {
                const int32_t hdr[5] = {0x31455653, n, nx, ny, n_embd};
                const bool ok = std::fwrite(hdr, sizeof hdr, 1, f) == 1 &&
                                std::fwrite(embd, sizeof(float) * (size_t) n_embd, (size_t) n, f) == (size_t) n;
                std::fclose(f);
                if (!ok) err = "short write to " + out;
                const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                if (ok) std::printf("OK %d %d %d %.0f\n", n, nx, ny, ms);
            }
        }
        if (!err.empty()) std::printf("ERR %s\n", err.c_str());
        std::fflush(stdout);
        mtmd_input_chunks_free(chunks);
        mtmd_bitmap_free(bw.bitmap);
        if (bw.video_ctx) mtmd_helper_video_free(bw.video_ctx);
    }
    mtmd_free(ctx);
    llama_model_free(text);
    llama_backend_free();
    return 0;
}
