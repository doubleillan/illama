// Token-mask transport for native structured decoding. No model state lives here.
#pragma once
#include <cstdint>
#include <sstream>
#include <string>
#include <vector>
#include <algorithm>

namespace illama::core {
struct TokenMaskReply {
    int rows = 0;
    std::vector<uint32_t> words;
    std::vector<int32_t> cut;
};
inline int mask_b64_value(char c) {
    if (c >= 'A' && c <= 'Z') return c - 'A';
    if (c >= 'a' && c <= 'z') return c - 'a' + 26;
    if (c >= '0' && c <= '9') return c - '0' + 52;
    return c == '+' ? 62 : c == '/' ? 63 : -1;
}
inline bool mask_decode_row(const std::string& text, int vocab, std::vector<uint32_t>& words) {
    const size_t nw = ((size_t) vocab + 31) / 32, nb = nw * 4;
    if (text.size() != ((nb + 2) / 3) * 4) return false;
    std::vector<unsigned char> bytes;
    bytes.reserve(nb);
    for (size_t i = 0; i < text.size(); i += 4) {
        const int a = mask_b64_value(text[i]), b = mask_b64_value(text[i+1]);
        const int c = text[i+2] == '=' ? 0 : mask_b64_value(text[i+2]);
        const int d = text[i+3] == '=' ? 0 : mask_b64_value(text[i+3]);
        if (a < 0 || b < 0 || c < 0 || d < 0) return false;
        const bool p2 = text[i+2] == '=', p3 = text[i+3] == '=';
        if ((p2 && !p3) || ((p2 || p3) && i + 4 != text.size())) return false;
        if ((p2 && (b & 15)) || (p3 && !p2 && (c & 3))) return false;
        const uint32_t v = ((uint32_t)a << 18) | ((uint32_t)b << 12) | ((uint32_t)c << 6) | d;
        bytes.push_back((unsigned char)(v >> 16));
        if (!p2) bytes.push_back((unsigned char)(v >> 8));
        if (!p3) bytes.push_back((unsigned char)v);
    }
    if (bytes.size() != nb) return false;
    bool nonempty = false;
    for (size_t i = 0; i < nw; ++i) {
        uint32_t v = (uint32_t)bytes[4*i] | ((uint32_t)bytes[4*i+1] << 8) |
                     ((uint32_t)bytes[4*i+2] << 16) | ((uint32_t)bytes[4*i+3] << 24);
        if (i + 1 == nw && vocab % 32) v &= (1u << (vocab % 32)) - 1;
        nonempty = nonempty || v != 0;
        words.push_back(v);
    }
    return nonempty;
}
inline bool parse_token_mask(const std::string& line, int vocab, int max_rows,
                             TokenMaskReply& reply, std::string& err) {
    reply = {};
    if (vocab <= 0 || max_rows < 1) { err = "invalid token-mask dimensions"; return false; }
    std::istringstream in(line);
    std::string kind, item, extra;
    in >> kind;
    if (kind == "ME") { std::getline(in, err); if (err.empty()) err = "grammar rejected request"; return false; }
    if (kind == "MF") {
        if (!(in >> item)) return true;
        if (item.rfind("cut=", 0) != 0 || (in >> extra)) { err = "invalid MF reply"; return false; }
        std::istringstream ids(item.substr(4));
        while (std::getline(ids, item, ',')) {
            std::istringstream idin(item); int64_t id;
            if (!(idin >> id) || (idin >> extra) || id < 0 || id >= vocab) { err = "invalid MF cut token"; return false; }
            reply.cut.push_back((int32_t)id);
        }
        if (reply.cut.empty()) { err = "empty MF cut list"; return false; }
        return true;
    }
    int rows = 1;
    if (kind != "MK" && (kind != "MKN" || !(in >> rows))) { err = "expected MF, MK, MKN or ME"; return false; }
    if (rows < 1 || rows > max_rows) { err = "token-mask row count out of range"; return false; }
    for (int r = 0; r < rows; ++r) {
        if (!(in >> item) || !mask_decode_row(item, vocab, reply.words)) { err = "invalid or empty token-mask row"; return false; }
    }
    if (in >> extra) { err = "extra token-mask payload"; return false; }
    reply.rows = rows;
    return true;
}
inline int mask_cut_accepted(const std::vector<int32_t>& cut, const int32_t* out, int accepted) {
    for (int i = 0; i <= accepted; ++i)
        if (std::find(cut.begin(), cut.end(), out[i]) != cut.end()) return i;
    return accepted;
}
} // namespace illama::core
