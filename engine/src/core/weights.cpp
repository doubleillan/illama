// src/core/weights.cpp - the dense-weight loader.  See the header for the engine-vs-pack distinction.
#include "illama/core/weights.hpp"

#include "illama/artifact/gguf_reader.hpp"
#include "illama/core/geometry.hpp"
#include "illama/kernels/f16_bits.hpp"
#include "illama/platform/memory.hpp"

#include <cinttypes>
#include <cuda_runtime.h>

#include <chrono>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#if defined(_WIN32)
#include <io.h>
#else
#include <unistd.h>
#endif

namespace illama::core {
namespace {

constexpr uint64_t CHUNK = 8ull << 20;   // 8 MiB of SOURCE per staging round

double now_ms() {
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

struct IndexRow {
    std::string name;
    int file = 0;
    WeightKind kind = WeightKind::Verbatim;
    uint64_t src_off = 0, src_bytes = 0, dst_off = 0, dst_bytes = 0;
    int64_t ne0 = 0, ne1 = 0;
    int code_bits = 0, code_bias = 0, group_elems = 0, codebook = 0, has_offset = 0;
    uint64_t codes_bytes = 0, scales_bytes = 0, offset_bytes = 0;
    int scales_fp16 = 0;
    int act_kind = 0;
    bool raw16 = false;   ///< plan v0.3 P6: already 16-bit in the file (kinds 4/5)
};

/// How a segment's bytes must be transformed on the way from the pack to the arena.
enum class Conv : int {
    Copy = 0,      ///< the bytes are already the engine form
    Bf16High = 1,  ///< f32 container holding a bf16 value: take the high 16 bits
    ToF16 = 2,     ///< f32 container holding an f16 value: a real round-to-nearest-even conversion
    WidenF16 = 3,  ///< fp16 bits to be held as f32: EXACT, and the reason this path exists at all
};

/// One contiguous run of a tensor's source span with a single destination range and one transform.
///
/// THE SEGMENT LIST IS WHY THIS LOADER CAN CHANGE WIDTHS PLANE BY PLANE.  A quantized tensor used to be one
/// verbatim span, which is only correct when every plane is already in engine form - and for 90 of the 303
/// quantized tensors the scale plane is fp16 in the pack and must be f32 in the arena.
struct Seg {
    uint64_t src_off = 0;   ///< relative to the row's src_off
    uint64_t src_bytes = 0;
    uint64_t dst_off = 0;   ///< relative to the row's dst_off
    uint64_t dst_bytes = 0;
    Conv conv = Conv::Copy;
};

const char* file_name(int id) {
    switch (id) {
        case 0: return "dense.bin";
        case 1: return "embd.bin";
        case 2: return "experts.bin";
        case 3: return "extra.bin";   // plan v0.3 P6: a native pack's float tensors that the base pack quantized
        default: return nullptr;
    }
}

/// UTF-16 path for CreateFile-free portability: the loader uses `std::fopen`, which on Windows takes an ANSI
/// path.  The pack lives beside the executable in practice, but a pack under a user directory with a
/// non-ASCII name would silently fail to open, so the caller gets the errno rather than a null pointer.
bool read_at(std::FILE* f, uint64_t off, void* dst, size_t n, std::string& err, const char* what) {
#if defined(_WIN32)
    if (_fseeki64(f, (long long) off, SEEK_SET) != 0) { err = std::string(what) + ": seek failed"; return false; }
#else
    if (fseeko(f, (off_t) off, SEEK_SET) != 0) { err = std::string(what) + ": seek failed"; return false; }
#endif
    if (std::fread(dst, 1, n, f) != n) { err = std::string(what) + ": short read"; return false; }
    return true;
}

}  // namespace

bool WeightTable::pool_bytes(const std::string& pack_dir, uint64_t& out, std::string& err,
                             const std::set<std::string>* skip) {
    const std::string path = pack_dir + "/index.txt";
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) { err = "cannot open " + path; return false; }
    char line[1024];
    out = 0;
    uint64_t pool = 0, compact = 0;
    int align = 0;
    while (std::fgets(line, sizeof line, f)) {
        if (line[0] == '#') {
            unsigned long long p = 0;
            int a = 0, tensors = 0;
            if (std::sscanf(line, "# align %d pool %llu tensors %d", &a, &p, &tensors) == 3) { pool = p; align = a; }
            continue;
        }
        if (skip == nullptr) continue;
        char name[256] = {0};
        unsigned long long dst_bytes = 0, dummy = 0;
        int i1 = 0, i2 = 0;
        if (std::sscanf(line, "%255s %d %d %llu %llu %llu %llu", name, &i1, &i2, &dummy, &dummy, &dummy, &dst_bytes) != 7)
            continue;
        if (skip->count(name)) continue;
        const uint64_t a = align > 0 ? (uint64_t) align : 256;
        compact += (dst_bytes + a - 1) / a * a;
    }
    std::fclose(f);
    if (pool == 0) { err = "no '# align ... pool ...' header in " + path; return false; }
    out = skip ? compact : pool;
    return true;
}

bool WeightTable::index_code_bits(const std::string& pack_dir, const std::string& name, int& code_bits,
                                  std::string& err) {
    const std::string path = pack_dir + "/index.txt";
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) { err = "cannot open " + path; return false; }
    char line[1024];
    code_bits = -1;
    while (std::fgets(line, sizeof line, f)) {
        if (line[0] == '#') continue;
        char row[256] = {0};
        unsigned long long dummy = 0;
        long long ne = 0;
        int i1 = 0, i2 = 0, bits = 0;
        // the first ten fields of the row `load` parses: name file kind src_off src_bytes dst_off dst_bytes ne0 ne1 code_bits
        if (std::sscanf(line, "%255s %d %d %llu %llu %llu %llu %lld %lld %d", row, &i1, &i2, &dummy, &dummy, &dummy,
                        &dummy, &ne, &ne, &bits) != 10)
            continue;
        if (name == row) { code_bits = bits; break; }
    }
    std::fclose(f);
    return true;
}

bool WeightTable::read_bf16_host(const std::string& name, std::vector<uint16_t>& out, std::string& err) const {
    const auto it = table_.find(name);
    if (it == table_.end()) { err = name + ": no such tensor"; return false; }
    const WeightRef& r = it->second;
    const char* fn = file_name(r.file_id);
    if (fn == nullptr || r.kind != WeightKind::Bf16InF32) { err = name + ": not a bf16 row of a pack file"; return false; }
    const uint64_t elems = (uint64_t) r.elements;
    const bool raw16 = r.src_bytes == elems * 2;
    if (!raw16 && r.src_bytes != elems * 4) { err = name + ": unexpected source size"; return false; }
    std::FILE* f = std::fopen((pack_dir_ + "/" + fn).c_str(), "rb");
    if (!f) { err = "cannot open " + pack_dir_ + "/" + fn; return false; }
    out.resize((size_t) elems);
    bool ok = true;
    if (raw16) {
        ok = read_at(f, r.src_off, out.data(), (size_t) (elems * 2), err, name.c_str());
    } else {
        std::vector<uint32_t> tmp((size_t) std::min<uint64_t>(elems, 1u << 22));
        for (uint64_t done = 0; ok && done < elems;) {
            const uint64_t n = std::min<uint64_t>(tmp.size(), elems - done);
            ok = read_at(f, r.src_off + done * 4, tmp.data(), (size_t) (n * 4), err, name.c_str());
            for (uint64_t i = 0; ok && i < n; ++i) out[(size_t) (done + i)] = (uint16_t) (tmp[(size_t) i] >> 16);
            done += n;
        }
    }
    std::fclose(f);
    return ok;
}

bool WeightTable::load(const std::string& pack_dir, void* arena_base, uint64_t arena_bytes, std::string& err,
                       const std::set<std::string>* skip) {
    const std::string path = pack_dir + "/index.txt";
    std::FILE* idx = std::fopen(path.c_str(), "rb");
    if (!idx) { err = "cannot open " + path + " (run tools/pack_index.py)"; return false; }

    uint64_t pool = 0;
    int align = 0;
    std::vector<IndexRow> rows;
    char line[1024];
    while (std::fgets(line, sizeof line, idx)) {
        if (line[0] == '#') {
            unsigned long long p = 0;
            int a = 0, t = 0;
            if (std::sscanf(line, "# align %d pool %llu tensors %d", &a, &p, &t) == 3) { pool = p; align = a; }
            continue;
        }
        IndexRow r;
        char name[256] = {0};
        int kind = 0;
        // The format is written by tools/pack_index.py and is space-separated with no quoting; a name with a
        // space in it would break the parse, which is why the parser REFUSES rather than taking what it got.
        const int n = std::sscanf(line,
                                  "%255s %d %d %" SCNu64 " %" SCNu64 " %" SCNu64 " %" SCNu64 " %" SCNd64 " %" SCNd64 " %d %d %d %d %d %" SCNu64 " %" SCNu64 " %" SCNu64 " %d %d",
                                  name, &r.file, &kind, &r.src_off, &r.src_bytes, &r.dst_off, &r.dst_bytes,
                                  &r.ne0, &r.ne1, &r.code_bits, &r.code_bias, &r.group_elems, &r.codebook,
                                  &r.has_offset, &r.codes_bytes, &r.scales_bytes, &r.offset_bytes,
                                  &r.scales_fp16, &r.act_kind);
        if (n != 19) {
            // A malformed index line is a WRONG BYTE OFFSET waiting to happen, and a wrong offset decodes to
            // a plausible weight.  Refuse loudly instead of loading the rows that happened to parse.
            err = "index.txt: could not parse a row (" + std::to_string(n) + " of 19 fields)";
            std::fclose(idx);
            return false;
        }
        r.name = name;
        // plan v0.3 P6: a standalone native pack (tools/iq_pack.py) stores 16-bit floats as they are in the GGUF:
        // index kinds 4 (BF16) and 5 (F16) are copied and take the engine forms of kinds 1 and 3
        if (kind == 4 || kind == 5) {
            r.raw16 = true;
            kind = kind == 4 ? (int) WeightKind::Bf16InF32 : (int) WeightKind::F16InF32;
        }
        r.kind = (WeightKind) kind;
        rows.push_back(r);
    }
    std::fclose(idx);

    if (pool == 0 || rows.empty()) { err = "index.txt has no header or no rows"; return false; }
    // Plan v0.3 P1: a skip set compacts the arena.  Kept rows are re-placed in index order at the index's
    // alignment; skipped rows keep their metadata and get no bytes.
    std::vector<bool> skipped(rows.size(), false);
    if (skip != nullptr) {
        const uint64_t a = align > 0 ? (uint64_t) align : 256;
        uint64_t at = 0;
        for (size_t i = 0; i < rows.size(); ++i) {
            if (skip->count(rows[i].name)) { skipped[i] = true; continue; }
            rows[i].dst_off = at;
            at += (rows[i].dst_bytes + a - 1) / a * a;
        }
        pool = at;
    }
    if (arena_bytes < pool) {
        err = "arena is " + std::to_string(arena_bytes) + " B but the index needs " + std::to_string(pool);
        return false;
    }

    // Two pinned staging buffers, both reused.  Pinned because a 5 GB pageable upload spends its time in the
    // driver copying through a bounce buffer, and bounded by CHUNK rather than by the largest tensor.
    //
    // STAGE_OUT IS NOT OPTIONAL.  The first version of this loop converted the values straight into the
    // destination pointer - which is DEVICE memory - from host code.  A host write to a device address is
    // undefined behaviour, and on this driver it does not fault: it corrupts whatever the address maps to in
    // the host's own space, which is nothing at all, so the tensor would have loaded as the UNCONVERTED pack
    // bytes and every BF16 weight would have been read as 32-bit garbage.  Converted data goes to a host
    // buffer and crosses the bus once.
    //
    // STAGE_OUT IS TWICE STAGE_IN because a conversion can now GROW: widening an fp16 scale plane to f32
    // doubles it.  Sized at CHUNK it would have written 8 MiB past the end of a pinned allocation for every
    // one of the 90 widened tensors - a heap corruption that would have been blamed on whatever ran next.
    void* stage_in = nullptr;
    void* stage_out = nullptr;
    if (cudaHostAlloc(&stage_in, CHUNK, cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc(&stage_out, CHUNK * 2, cudaHostAllocDefault) != cudaSuccess) {
        err = "cudaHostAlloc for the staging buffers failed";
        if (stage_in) cudaFreeHost(stage_in);
        if (stage_out) cudaFreeHost(stage_out);
        return false;
    }

    uint8_t* dst_base = (uint8_t*) arena_base;
    std::FILE* cur = nullptr;
    int cur_file = -1;
    table_.clear();
    report_ = LoadReport{};
    pack_dir_ = pack_dir;

    const double t_read0 = now_ms();
    double upload_ms = 0;
    for (size_t row_i = 0; row_i < rows.size(); ++row_i) {
        const IndexRow& r = rows[row_i];
        if (skipped[row_i]) {
            WeightRef wr;
            wr.data = nullptr;
            wr.resident = false;
            wr.bytes = r.dst_bytes;
            wr.ne0 = r.ne0;
            wr.ne1 = r.ne1;
            wr.elements = r.ne0 * (r.ne1 > 0 ? r.ne1 : 1);
            wr.kind = r.kind;
            wr.code_bits = r.code_bits;
            wr.code_bias = r.code_bias;
            wr.group_elems = r.group_elems;
            wr.codebook_iq4nl = r.codebook != 0;
            wr.has_offset = r.has_offset != 0;
            wr.codes_bytes = r.codes_bytes;
            wr.scales_bytes = r.scales_bytes;
            wr.offset_bytes = r.offset_bytes;
            wr.src_off = r.src_off;
            wr.src_bytes = r.src_bytes;
            wr.file_id = r.file;
            wr.scales_fp16 = r.scales_fp16 != 0;
            wr.act_kind = r.act_kind;
            table_[r.name] = wr;
            ++report_.tensors;
            continue;
        }
        if (r.code_bits != 0 && r.dst_bytes == 0) {
            // plan v0.3 P6: a native pack's row that carries a shape only - the GGUF form must serve it
            err = r.name + ": this pack holds the tensor only in its GGUF form (run with --native SHARD1)";
            cudaFreeHost(stage_in); cudaFreeHost(stage_out);
            return false;
        }
        if (r.file != cur_file) {
            if (cur) std::fclose(cur);
            const char* fn = file_name(r.file);
            const std::string p = pack_dir + "/" + (fn ? fn : "?");
            cur = std::fopen(p.c_str(), "rb");
            if (!cur) { err = "cannot open " + p; cudaFreeHost(stage_in); cudaFreeHost(stage_out); return false; }
            cur_file = r.file;
#if !defined(_WIN32)
            // ask for this file's remaining rows up front so their reads overlap
            for (size_t j = row_i; j < rows.size(); ++j)
                if (rows[j].file == r.file && !skipped[j])
                    illama::platform::advise_willneed(fileno(cur), rows[j].src_off, rows[j].src_bytes);
#endif
        }

        // ---- the segment list: what this tensor's bytes are, plane by plane, in both forms
        Seg segs[3];
        int n_segs = 0;
        bool bad = false;
        uint64_t sum_src = 0, sum_dst = 0;
        if (r.codes_bytes != 0) {
            // A quantized tensor: codes, then scales, then the optional offset plane, each contiguous in the
            // source span in that order (pack_index.py verifies the contiguity and refuses otherwise).
            segs[n_segs++] = Seg{0, r.codes_bytes, 0, r.codes_bytes, Conv::Copy};
            if (r.scales_bytes) {
                const uint64_t src_scale_bytes = r.scales_fp16 ? r.scales_bytes / 2 : r.scales_bytes;
                if (r.scales_fp16 && (r.scales_bytes % 2 || src_scale_bytes * 2 != r.scales_bytes)) {
                    err = r.name + ": an fp16 scale plane of an odd byte count";
                    bad = true;
                }
                segs[n_segs++] = Seg{r.codes_bytes, src_scale_bytes, r.codes_bytes, r.scales_bytes,
                                     r.scales_fp16 ? Conv::WidenF16 : Conv::Copy};
            }
            if (r.offset_bytes) {
                const uint64_t after = r.codes_bytes + (r.scales_fp16 ? r.scales_bytes / 2 : r.scales_bytes);
                segs[n_segs++] = Seg{after, r.offset_bytes, r.codes_bytes + r.scales_bytes, r.offset_bytes,
                                     Conv::Copy};
            }
        } else {
            // Everything else is one run whose transform is the row's kind.  The two promoted types shrink
            // 4 B/elem to 2; the rest are already the engine form.
            Conv c = Conv::Copy;
            if (r.raw16) c = Conv::Copy;
            else if (r.kind == WeightKind::Bf16InF32) c = Conv::Bf16High;
            else if (r.kind == WeightKind::F16InF32) c = Conv::ToF16;
            const uint64_t elems = (uint64_t) r.ne0 * (uint64_t) (r.ne1 > 0 ? r.ne1 : 1);
            if (c != Conv::Copy && (r.src_bytes != elems * 4 || r.dst_bytes != elems * 2)) {
                // A promoted type is 4 B/elem in and 2 B/elem out, and nothing else.  If those two numbers do
                // not say so, the shape and the byte counts disagree and the element count this loop would
                // use to walk the source is not the element count the pack wrote.
                char buf[320];
                std::snprintf(buf, sizeof buf,
                              "%s: a promoted tensor of %llu elements is %llu B in and %llu B out, not %llu/%llu",
                              r.name.c_str(), (unsigned long long) elems, (unsigned long long) r.src_bytes,
                              (unsigned long long) r.dst_bytes, (unsigned long long) (elems * 4),
                              (unsigned long long) (elems * 2));
                err = buf;
                bad = true;
            }
            segs[n_segs++] = Seg{0, r.src_bytes, 0, r.dst_bytes, c};
        }
        for (int i = 0; i < n_segs; ++i) { sum_src += segs[i].src_bytes; sum_dst += segs[i].dst_bytes; }
        // The segment list is this loop's own idea of the layout, and it is the ONLY thing standing between a
        // mis-sized plane and a wrong byte offset.  It is checked against both recorded totals, not trusted.
        if (!bad && (sum_src != r.src_bytes || sum_dst != r.dst_bytes)) {
            char buf[360];
            std::snprintf(buf, sizeof buf,
                          "%s: the segments cover %llu/%llu B but the index says %llu/%llu - the plane layout "
                          "this loader built is not the one the index describes",
                          r.name.c_str(), (unsigned long long) sum_src, (unsigned long long) sum_dst,
                          (unsigned long long) r.src_bytes, (unsigned long long) r.dst_bytes);
            err = buf;
            bad = true;
        }
        if (bad) { cudaFreeHost(stage_in); cudaFreeHost(stage_out); return false; }

        for (int si = 0; si < n_segs; ++si) {
            const Seg& s = segs[si];
            const bool widening = (s.conv == Conv::WidenF16);
            if (widening && (s.src_bytes & 1ull)) {
                err = r.name + ": an fp16 plane with an odd source byte count";
                cudaFreeHost(stage_in); cudaFreeHost(stage_out);
                return false;
            }
            uint64_t done = 0;
            while (done < s.src_bytes) {
                uint64_t n = std::min(CHUNK, s.src_bytes - done);
                // WIDENING NEVER SPLITS AN ELEMENT.  CHUNK is even, so a full chunk cannot, but the tail of a
                // plane whose length is odd would - and half an fp16 is a plausible-looking scale.
                if (widening && (n & 1ull)) {
                    if (n == 1) { err = r.name + ": an fp16 plane ending on a half element"; cudaFreeHost(stage_in); cudaFreeHost(stage_out); return false; }
                    n -= 1;
                }
                if (!read_at(cur, r.src_off + s.src_off + done, stage_in, (size_t) n, err, r.name.c_str())) {
                    cudaFreeHost(stage_in); cudaFreeHost(stage_out);
                    return false;
                }
                const uint8_t* src = (const uint8_t*) stage_in;
                const void* host_src = src;
                uint64_t out_bytes = n;
                uint64_t out_at = s.dst_off + done;

                switch (s.conv) {
                    case Conv::Copy:
                        break;
                    case Conv::Bf16High: {
                        // THE HIGH 16 BITS ARE THE BF16 ENCODING, exactly - not a rounding.  A bf16 value is
                        // the top half of its f32 image, and the pack promoted it without changing it, so
                        // this is a copy with a stride.
                        const uint64_t elems = n / 4;
                        out_bytes = elems * 2;
                        uint8_t* o = (uint8_t*) stage_out;
                        for (uint64_t i = 0; i < elems; ++i) {
                            uint32_t v;
                            std::memcpy(&v, src + i * 4, 4);
                            const uint16_t h = (uint16_t) (v >> 16);
                            std::memcpy(o + i * 2, &h, 2);
                        }
                        host_src = stage_out;
                        out_at = s.dst_off + done / 2;
                        break;
                    }
                    case Conv::ToF16: {
                        const uint64_t elems = n / 4;
                        out_bytes = elems * 2;
                        uint8_t* o = (uint8_t*) stage_out;
                        for (uint64_t i = 0; i < elems; ++i) {
                            float v;
                            std::memcpy(&v, src + i * 4, 4);
                            const uint16_t h = illama::kernels::f16_from_f32(v);
                            std::memcpy(o + i * 2, &h, 2);
                        }
                        host_src = stage_out;
                        out_at = s.dst_off + done / 2;
                        break;
                    }
                    case Conv::WidenF16: {
                        // fp16 bits -> f32.  EXACT: every fp16 value is an f32 value, including the
                        // subnormals, so this cannot change a single weight - which is why the engine may do
                        // it at all, and why doing it costs 10.88 MiB rather than a second kernel family.
                        const uint64_t elems = n / 2;
                        out_bytes = elems * 4;
                        float* o = (float*) stage_out;
                        for (uint64_t i = 0; i < elems; ++i) {
                            uint16_t h;
                            std::memcpy(&h, src + i * 2, 2);
                            o[i] = illama::kernels::f32_from_f16(h);
                        }
                        host_src = stage_out;
                        out_at = s.dst_off + done * 2;
                        break;
                    }
                }

                const double u0 = now_ms();
                if (cudaMemcpy(dst_base + r.dst_off + out_at, host_src, out_bytes, cudaMemcpyHostToDevice) !=
                    cudaSuccess) {
                    err = "cudaMemcpy failed for " + r.name;
                    cudaFreeHost(stage_in); cudaFreeHost(stage_out);
                    return false;
                }
                upload_ms += now_ms() - u0;
                done += n;
            }
        }

        WeightRef wr;
        wr.data = dst_base + r.dst_off;
        wr.bytes = r.dst_bytes;
        wr.ne0 = r.ne0;
        wr.ne1 = r.ne1;
        wr.elements = r.ne0 * (r.ne1 > 0 ? r.ne1 : 1);
        wr.kind = r.kind;
        wr.code_bits = r.code_bits;
        wr.code_bias = r.code_bias;
        wr.group_elems = r.group_elems;
        wr.codebook_iq4nl = r.codebook != 0;
        wr.has_offset = r.has_offset != 0;
        wr.codes_bytes = r.codes_bytes;
        wr.scales_bytes = r.scales_bytes;
        wr.offset_bytes = r.offset_bytes;
        wr.src_off = r.src_off;
        wr.src_bytes = r.src_bytes;
        wr.file_id = r.file;
        wr.scales_fp16 = r.scales_fp16 != 0;
        wr.act_kind = r.act_kind;
        table_[r.name] = wr;

        ++report_.tensors;
        if ((r.kind == WeightKind::Bf16InF32 || r.kind == WeightKind::F16InF32) && !r.raw16) {
            ++report_.re_rounded;
            report_.bytes_saved += r.src_bytes - r.dst_bytes;
        }
    }
    if (cur) std::fclose(cur);
    cudaFreeHost(stage_in);
    cudaFreeHost(stage_out);

    report_.arena_bytes = pool;
    report_.read_ms = now_ms() - t_read0 - upload_ms;
    report_.upload_ms = upload_ms;
    if (cudaDeviceSynchronize() != cudaSuccess) { err = "cudaDeviceSynchronize after the load failed"; return false; }
    return true;
}

const WeightRef* WeightTable::find(const std::string& name) const {
    const auto it = table_.find(name);
    return it == table_.end() ? nullptr : &it->second;
}

namespace {

bool gguf_is_expert_or_ple_table(const std::string& name) {
    if (name == "per_layer_token_embd.weight") return true;
    if (name.find("_exps.") != std::string::npos) return true;
    if (name.rfind("mtp.", 0) == 0 || name.rfind("nextn.", 0) == 0) return true;
    return false;
}

struct GgufWeightEntry {
    std::string name;
    int shard_idx = 0;
    uint32_t ggml_type = 0;
    uint64_t src_off = 0;     // byte offset within shard
    uint64_t src_bytes = 0;   // byte size of this slice in shard
    int64_t ne0 = 0;
    int64_t ne1 = 0;
    WeightKind kind = WeightKind::Verbatim;
    uint64_t dst_bytes = 0;
    int code_bits = 0;
    bool dequant_q8_to_bf16 = false;
};

void append_gguf_entry(std::vector<GgufWeightEntry>& out, const std::string& name, int shard_idx,
                       uint32_t gtype, uint64_t off, int64_t ne0, int64_t ne1,
                       const std::set<std::string>* skip) {
    GgufWeightEntry e;
    e.name = name;
    e.shard_idx = shard_idx;
    e.ggml_type = gtype;
    e.src_off = off;
    e.ne0 = ne0;
    e.ne1 = ne1;
    const int64_t rows = ne1 > 0 ? ne1 : 1;
    const uint64_t elems = (uint64_t) ne0 * (uint64_t) rows;
    const bool is_skipped = (skip != nullptr && skip->count(name) > 0);
    if (gtype == 0) { // F32
        e.kind = WeightKind::F32;
        e.src_bytes = elems * 4;
        e.dst_bytes = elems * 4;
    } else if (gtype == 30) { // BF16
        e.kind = WeightKind::Bf16InF32;
        e.src_bytes = elems * 2;
        e.dst_bytes = elems * 2;
    } else if (gtype == 1) { // F16
        e.kind = WeightKind::F16InF32;
        e.src_bytes = elems * 2;
        e.dst_bytes = elems * 2;
    } else if (gtype == 8) { // Q8_0
        e.src_bytes = (uint64_t) rows * (uint64_t) (ne0 / 32) * 34ull;
        e.code_bits = 8;
        if (is_skipped) {
            e.kind = WeightKind::Verbatim;
            e.dst_bytes = 0;
        } else {
            // Non-skipped Q8_0 (e.g. hc_* / output_hc_* when not served by NativeDense): widen to BF16 in arena
            e.kind = WeightKind::Bf16InF32;
            e.dst_bytes = elems * 2;
            e.code_bits = 0;
            e.dequant_q8_to_bf16 = true;
        }
    } else {
        // Other quantized types: metadata-only entry (must be served by NativeDense / NativeHead / NativeEmbed)
        e.kind = WeightKind::Verbatim;
        e.code_bits = 4;
        e.dst_bytes = 0;
    }
    out.push_back(std::move(e));
}

bool collect_gguf_entries(const std::vector<std::string>& shards, const std::set<std::string>* skip,
                          const ModelGeometry* geom, std::vector<GgufWeightEntry>& out, std::string& err) {
    out.clear();
    if (shards.empty()) { err = "WeightTable::load_gguf: no GGUF shards provided"; return false; }
    try {
        for (int s = 0; s < (int) shards.size(); ++s) {
            illama::GgufFile f(shards[(size_t) s]);
            for (const auto& t : f.tensors()) {
                if (gguf_is_expert_or_ple_table(t.name)) continue;
                const int64_t ne0 = t.shape.size() > 0 ? (int64_t) t.shape[0] : 0;
                const int64_t ne1 = t.shape.size() > 1 ? (int64_t) t.shape[1] : 0;
                const uint64_t base_off = f.data_start() + t.offset;
                const uint64_t row_bytes = (t.type == 0) ? (uint64_t) ne0 * 4ull
                                         : (t.type == 1 || t.type == 30) ? (uint64_t) ne0 * 2ull
                                         : (t.type == 8) ? (uint64_t) (ne0 / 32) * 34ull : 0ull;

                // Split fused qwen4exp projections transparently into canonical unfused names
                auto try_split = [&](const char* suffix, const char* name_a, const char* name_b, int64_t rows_a, int64_t rows_b) -> bool {
                    const size_t slen = std::strlen(suffix);
                    if (t.name.size() <= slen || t.name.compare(t.name.size() - slen, slen, suffix) != 0) return false;
                    if (ne1 != rows_a + rows_b || row_bytes == 0) return false;
                    const std::string prefix = t.name.substr(0, t.name.size() - slen);
                    append_gguf_entry(out, prefix + name_a, s, t.type, base_off, ne0, rows_a, skip);
                    append_gguf_entry(out, prefix + name_b, s, t.type, base_off + (uint64_t) rows_a * row_bytes, ne0, rows_b, skip);
                    return true;
                };
                if (geom != nullptr) {
                    if (try_split(".attn_qkv_gate.weight", ".attn_qkv.weight", ".attn_gate.weight",
                                  geom->ssm_conv_channels, geom->ssm_value_dim)) continue;
                    if (try_split(".ssm_beta_alpha.weight", ".ssm_beta.weight", ".ssm_alpha.weight",
                                  geom->ssm_v_heads, geom->ssm_v_heads)) continue;
                    if (try_split(".hc_attn_down_inject.weight", ".hc_attn_down.weight", ".hc_attn_inject.weight",
                                  geom->hc_lr, geom->hc)) continue;
                    if (try_split(".hc_ffn_down_inject.weight", ".hc_ffn_down.weight", ".hc_ffn_inject.weight",
                                  geom->hc_lr, geom->hc)) continue;
                }
                // Handle 3D/1D tensors cleanly: collapse extra dims into ne1
                int64_t flat_ne1 = ne1;
                if (t.shape.size() > 2) {
                    flat_ne1 = 1;
                    for (size_t d = 1; d < t.shape.size(); ++d) flat_ne1 *= (int64_t) t.shape[d];
                }
                append_gguf_entry(out, t.name, s, t.type, base_off, ne0, flat_ne1, skip);
            }
        }
    } catch (const std::exception& ex) {
        err = std::string("WeightTable::load_gguf: ") + ex.what();
        return false;
    }
    return true;
}

void dequant_q8_0_to_bf16(const uint8_t* src, uint16_t* dst, uint64_t n_blocks) {
    for (uint64_t b = 0; b < n_blocks; ++b) {
        const uint8_t* blk = src + b * 34;
        uint16_t d_bits = 0;
        std::memcpy(&d_bits, blk, 2);
        const float d = illama::kernels::f32_from_f16(d_bits);
        const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2);
        for (int i = 0; i < 32; ++i) {
            const float v = d * (float) qs[i];
            uint32_t u = 0;
            std::memcpy(&u, &v, 4);
            // Round-to-nearest-even f32 -> bf16
            const uint32_t rounding = 0x7FFFu + ((u >> 16) & 1u);
            dst[b * 32 + (uint64_t) i] = (uint16_t) ((u + rounding) >> 16);
        }
    }
}

}  // namespace

bool WeightTable::pool_bytes_gguf(const std::vector<std::string>& shards, uint64_t& out, std::string& err,
                                  const std::set<std::string>* skip, const ModelGeometry* geom) {
    std::vector<GgufWeightEntry> entries;
    if (!collect_gguf_entries(shards, skip, geom, entries, err)) return false;
    uint64_t at = 0;
    constexpr uint64_t kAlign = 64;
    for (const auto& e : entries) {
        if (skip && skip->count(e.name)) continue;
        if (e.dst_bytes == 0) continue;
        at += (e.dst_bytes + kAlign - 1) / kAlign * kAlign;
    }
    out = at;
    return true;
}

bool WeightTable::load_gguf(const std::vector<std::string>& shards, void* arena_base, uint64_t arena_bytes,
                            std::string& err, const std::set<std::string>* skip, const ModelGeometry* geom) {
    std::vector<GgufWeightEntry> entries;
    if (!collect_gguf_entries(shards, skip, geom, entries, err)) return false;

    constexpr uint64_t kAlign = 64;
    std::vector<uint64_t> dst_offs(entries.size(), 0);
    std::vector<bool> skipped(entries.size(), false);
    uint64_t pool = 0;
    for (size_t i = 0; i < entries.size(); ++i) {
        if ((skip && skip->count(entries[i].name)) || entries[i].dst_bytes == 0) {
            skipped[i] = true;
            continue;
        }
        dst_offs[i] = pool;
        pool += (entries[i].dst_bytes + kAlign - 1) / kAlign * kAlign;
    }
    if (arena_bytes < pool) {
        err = "arena is " + std::to_string(arena_bytes) + " B but GGUF weights need " + std::to_string(pool);
        return false;
    }

    table_.clear();
    report_ = LoadReport{};
    pack_dir_.clear();

    uint8_t* dst_base = static_cast<uint8_t*>(arena_base);
    std::FILE* cur = nullptr;
    int cur_shard = -1;
    std::vector<uint8_t> raw_buf;
    std::vector<uint16_t> bf16_buf;
    const double t0 = now_ms();
    double upload_ms = 0.0;

    for (size_t i = 0; i < entries.size(); ++i) {
        const auto& e = entries[i];
        WeightRef wr;
        wr.ne0 = e.ne0;
        wr.ne1 = e.ne1;
        wr.elements = e.ne0 * (e.ne1 > 0 ? e.ne1 : 1);
        wr.kind = e.kind;
        wr.code_bits = e.code_bits;
        wr.src_off = e.src_off;
        wr.src_bytes = e.src_bytes;
        wr.file_id = e.shard_idx;
        if (skipped[i]) {
            wr.data = nullptr;
            wr.resident = false;
            wr.bytes = e.dst_bytes;
            table_[e.name] = wr;
            ++report_.tensors;
            continue;
        }
        if (e.shard_idx != cur_shard) {
            if (cur) std::fclose(cur);
            cur = std::fopen(shards[(size_t) e.shard_idx].c_str(), "rb");
            if (!cur) { err = "WeightTable::load_gguf: cannot open " + shards[(size_t) e.shard_idx]; return false; }
            cur_shard = e.shard_idx;
        }
        raw_buf.resize((size_t) e.src_bytes);
        if (!read_at(cur, e.src_off, raw_buf.data(), (size_t) e.src_bytes, err, e.name.c_str())) {
            std::fclose(cur);
            return false;
        }
        const void* upload_ptr = raw_buf.data();
        if (e.dequant_q8_to_bf16) {
            bf16_buf.resize((size_t) wr.elements);
            dequant_q8_0_to_bf16(raw_buf.data(), bf16_buf.data(), (uint64_t) wr.elements / 32ull);
            upload_ptr = bf16_buf.data();
        }
        const double tu0 = now_ms();
        const cudaError_t ce = cudaMemcpy(dst_base + dst_offs[i], upload_ptr, (size_t) e.dst_bytes, cudaMemcpyHostToDevice);
        upload_ms += now_ms() - tu0;
        if (ce != cudaSuccess) {
            std::fclose(cur);
            err = "WeightTable::load_gguf: cudaMemcpy failed for " + e.name + ": " + cudaGetErrorString(ce);
            return false;
        }
        wr.data = dst_base + dst_offs[i];
        wr.bytes = e.dst_bytes;
        wr.resident = true;
        table_[e.name] = wr;
        ++report_.tensors;
    }
    if (cur) std::fclose(cur);
    report_.arena_bytes = pool;
    report_.read_ms = now_ms() - t0 - upload_ms;
    report_.upload_ms = upload_ms;
    if (cudaDeviceSynchronize() != cudaSuccess) { err = "cudaDeviceSynchronize after load_gguf failed"; return false; }
    return true;
}

}  // namespace illama::core
