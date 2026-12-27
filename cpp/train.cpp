// lut_train DATA.jsonl OUT.cube [steps]   line: {"image":N,"pairs":[r,g,b,R,G,B,...]} with 0..255
#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <expected>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <string_view>
#include <vector>
using Pair = std::array<float, 6>;
constexpr int N = 33;

struct Data { std::vector<Pair> train, val; std::size_t seen = 0; };

std::expected<std::vector<Pair>, std::string> parse(std::string_view s, long& image) {
    auto a = s.find("\"image\":"), b = s.find("\"pairs\":[");
    if (a == s.npos || b == s.npos || !s.ends_with("]}")) return std::unexpected("missing field");
    const char* p = s.data() + a + 8; const char* end = s.data() + s.size() - 2;
    while (p < end && *p == ' ') ++p;
    if (std::from_chars(p, end, image).ec != std::errc{} || image < 0) return std::unexpected("bad image id");
    std::vector<Pair> out; Pair cur{}; int k = 0;
    for (p = s.data() + b + 9; p < end;) {
        int v; auto [next, ec] = std::from_chars(p, end, v);
        if (ec != std::errc{} || v < 0 || v > 255) return std::unexpected("bad value");
        cur[k++] = v / 255.0f; p = next;
        if (p < end) { if (*p != ',' || p + 1 == end) return std::unexpected("bad list"); ++p; }
        if (k == 6) { out.push_back(cur); k = 0; }
    }
    if (k != 0 || out.empty()) return std::unexpected("incomplete pair");
    return out;
}

struct Net {                       // 3-32-32-3, predicts the change from the input colour
    static constexpr int P = 3 * 32 + 32 + 32 * 32 + 32 + 32 * 3 + 3;
    static constexpr int W0 = 0, B0 = 96, W1 = 128, B1 = 1152, W2 = 1184, B2 = 1280;
    std::array<float, P> w{}, g{}, m{}, v{};
    std::array<float, 3> step(const float* in, const float* want) {   // want == nullptr: inference only
        float x[3], h0[32], h1[32];
        std::array<float, 3> out{};
        for (int i = 0; i < 3; ++i) x[i] = in[i] * 2 - 1;
        for (int j = 0; j < 32; ++j) { float s = w[B0 + j]; for (int i = 0; i < 3; ++i) s += x[i] * w[W0 + i * 32 + j]; h0[j] = std::tanh(s); }
        for (int j = 0; j < 32; ++j) { float s = w[B1 + j]; for (int i = 0; i < 32; ++i) s += h0[i] * w[W1 + i * 32 + j]; h1[j] = std::tanh(s); }
        for (int j = 0; j < 3; ++j) { float s = in[j] + w[B2 + j]; for (int i = 0; i < 32; ++i) s += h1[i] * w[W2 + i * 3 + j]; out[j] = s; }
        if (!want) return out;
        float d2[3], d1[32]{}, d0[32]{};
        for (int j = 0; j < 3; ++j) { d2[j] = 2 * (out[j] - want[j]) / (3 * 512); g[B2 + j] += d2[j]; }
        for (int i = 0; i < 32; ++i) { for (int j = 0; j < 3; ++j) { g[W2 + i * 3 + j] += h1[i] * d2[j]; d1[i] += w[W2 + i * 3 + j] * d2[j]; } d1[i] *= 1 - h1[i] * h1[i]; g[B1 + i] += d1[i]; }
        for (int i = 0; i < 32; ++i) { for (int j = 0; j < 32; ++j) { g[W1 + i * 32 + j] += h0[i] * d1[j]; d0[i] += w[W1 + i * 32 + j] * d1[j]; } d0[i] *= 1 - h0[i] * h0[i]; g[B0 + i] += d0[i]; }
        for (int i = 0; i < 3; ++i) for (int j = 0; j < 32; ++j) g[W0 + i * 32 + j] += x[i] * d0[j];
        return out;
    }
};

int main(int argc, char** argv) {
    if (argc < 3) { std::cerr << "usage: lut_train DATA.jsonl OUT.cube [steps]\n"; return 2; }
    int steps = argc > 3 ? std::max(1, std::atoi(argv[3])) : 4000;
    std::ifstream in(argv[1]);
    if (!in) { std::cerr << "cannot open data\n"; return 1; }
    std::mt19937_64 rng(0); Data d; std::string line;
    constexpr std::size_t cap = 4'000'000;         // memory stays bounded however big the file is
    for (std::size_t n = 1; std::getline(in, line); ++n) {
        long image = 0; auto row = parse(line, image);
        if (!row) { std::cerr << "line " << n << ": " << row.error() << '\n'; return 1; }
        for (const Pair& p : *row) {
            if (image % 10 == 9) { if (d.val.size() < cap / 10) d.val.push_back(p); continue; }  // whole images held out
            ++d.seen;
            if (d.train.size() < cap) d.train.push_back(p);
            else if (auto i = rng() % d.seen; i < cap) d.train[i] = p;
        }
    }
    if (d.train.empty() || d.val.empty()) { std::cerr << "need image ids for both training and held-out (id % 10 == 9)\n"; return 1; }

    Net net; std::normal_distribution<float> nd;
    for (int i = 0; i < 96; ++i) net.w[Net::W0 + i] = nd(rng) / std::sqrt(3.f);
    for (int i = 0; i < 1024; ++i) net.w[Net::W1 + i] = nd(rng) / std::sqrt(32.f);
    for (int t = 1; t <= steps; ++t) {
        net.g.fill(0);
        for (int k = 0; k < 512; ++k) { const Pair& p = d.train[rng() % d.train.size()]; net.step(p.data(), p.data() + 3); }
        float lr = 0.01f * (1 - 0.9f * t / steps), c1 = 1 - std::pow(0.9f, t), c2 = 1 - std::pow(0.999f, t);
        for (int i = 0; i < Net::P; ++i) {
            net.m[i] = 0.9f * net.m[i] + 0.1f * net.g[i]; net.v[i] = 0.999f * net.v[i] + 0.001f * net.g[i] * net.g[i];
            net.w[i] -= lr * (net.m[i] / c1) / (std::sqrt(net.v[i] / c2) + 1e-8f);
        }
    }
    std::vector<std::array<float, 3>> lut; lut.reserve(N * N * N);
    for (int b = 0; b < N; ++b) for (int g = 0; g < N; ++g) for (int r = 0; r < N; ++r) {  // red fastest
        float c[3] = {r / float(N - 1), g / float(N - 1), b / float(N - 1)};
        auto o = net.step(c, nullptr); for (auto& x : o) x = std::clamp(x, 0.f, 1.f); lut.push_back(o);
    }
    double err = 0, base = 0;      // measured through the LUT itself, trilinear
    for (const Pair& p : d.val) {
        int lo[3]; float f[3];
        for (int i = 0; i < 3; ++i) { float q = p[i] * (N - 1); lo[i] = std::min(int(q), N - 2); f[i] = q - lo[i]; }
        for (int ch = 0; ch < 3; ++ch) {
            float s = 0;
            for (int c = 0; c < 8; ++c) {
                int o[3] = {c & 1, c >> 1 & 1, c >> 2 & 1}; float wt = 1;
                for (int i = 0; i < 3; ++i) wt *= o[i] ? f[i] : 1 - f[i];
                s += wt * lut[(lo[0] + o[0]) + N * (lo[1] + o[1]) + N * N * (lo[2] + o[2])][ch];
            }
            err += std::abs(s - p[ch + 3]); base += std::abs(p[ch] - p[ch + 3]);
        }
    }
    std::ofstream out(argv[2]); out << "LUT_3D_SIZE " << N << '\n';
    for (const auto& c : lut) out << c[0] << ' ' << c[1] << ' ' << c[2] << '\n';
    if (!out.flush()) { std::cerr << "cannot write LUT\n"; return 1; }
    err /= 3.0 * d.val.size(); base /= 3.0 * d.val.size();
    std::cout << "train pixels " << d.train.size() << "  held-out error " << err << "  no-change error " << base << '\n';
}
