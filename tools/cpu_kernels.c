// CPU reference kernels for LookAtMyQuant inkling2 packed formats (semantics of runtime_mlx/inkling/kernels.py).
// Build: gcc -O3 -march=native -fopenmp -shared -fPIC -o libcpuk.so cpu_kernels.c
#include <stdint.h>
#include <stddef.h>

static inline uint32_t read12(const uint32_t* row, int wpr, long bitpos) {
    long wi = bitpos >> 5;
    int off = (int)(bitpos & 31);
    uint64_t lo = (wi < wpr) ? row[wi] : 0u;
    uint64_t hi = (wi + 1 < wpr) ? row[wi + 1] : 0u;
    return (uint32_t)((((hi << 32) | lo) >> off) & 0xFFFu);
}

static inline uint32_t lut_idx(uint32_t s, uint32_t hm, int shift) {
    return hm ? (uint32_t)((s * hm) >> shift) : s;
}

static float trellis_row_dot(const uint32_t* row, int wpr, const float* x, int n, int k, int g,
                             const float* lut, uint32_t hm, int shift) {
    float acc = 0.f;
    for (int j = 0; j < n; j += g) {
        uint32_t s = read12(row, wpr, (long)(n - j - g) * k);
        const float* v = lut + (size_t)lut_idx(s, hm, shift) * g;
        for (int t = 0; t < g; t++) acc += v[t] * x[j + t];
    }
    return acc;
}

// out[S, m] = scales[e, r] * sum_j lut[hash(state)] * x[slot / x_div, j]   (eids[s] == 0xFFFFFFFF -> zeros)
void tr_matvec(const float* x, const uint32_t* codes, const float* scales, const float* lut, const uint32_t* eids,
               int S, int m, int n, int k, int g, int log2K, uint32_t hm, int x_div, float* out) {
    int wpr = (n * k) / 32;
    int shift = 32 - log2K;
    #pragma omp parallel for collapse(2) schedule(static)
    for (int s = 0; s < S; s++) {
        for (int r = 0; r < m; r++) {
            uint32_t e = eids[s];
            if (e == 0xFFFFFFFFu) { out[(size_t)s * m + r] = 0.f; continue; }
            const uint32_t* row = codes + ((size_t)e * m + r) * wpr;
            const float* xs = x + (size_t)(s / x_div) * n;
            out[(size_t)s * m + r] = scales[(size_t)e * m + r] * trellis_row_dot(row, wpr, xs, n, k, g, lut, hm, shift);
        }
    }
}

// Dense decode (rotated basis, row-scaled): out[m, n].
void tr_decode(const uint32_t* codes, const float* scales, const float* lut, int m, int n, int k, int g, int log2K,
               uint32_t hm, float* out) {
    int wpr = (n * k) / 32;
    int shift = 32 - log2K;
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < m; r++) {
        const uint32_t* row = codes + (size_t)r * wpr;
        float sc = scales[r];
        float* o = out + (size_t)r * n;
        for (int j = 0; j < n; j += g) {
            uint32_t s = read12(row, wpr, (long)(n - j - g) * k);
            const float* v = lut + (size_t)lut_idx(s, hm, shift) * g;
            for (int t = 0; t < g; t++) o[j + t] = v[t] * sc;
        }
    }
}

// NVFP4: out[S, m] = outer[e] * sum_c e4m3[bscale[e,r,c/2]] * sum_j e2m1[nib] * x  (x unrotated)
void nv_matvec(const float* x, const uint32_t* codes, const uint8_t* bscales, const float* outer, const float* e2m1,
               const float* e4m3, const uint32_t* eids, int S, int m, int n, int x_div, float* out) {
    int wpr = n / 8, spr = n / 16;
    #pragma omp parallel for collapse(2) schedule(static)
    for (int s = 0; s < S; s++) {
        for (int r = 0; r < m; r++) {
            uint32_t e = eids[s];
            if (e == 0xFFFFFFFFu) { out[(size_t)s * m + r] = 0.f; continue; }
            const uint32_t* row = codes + ((size_t)e * m + r) * wpr;
            const uint8_t* bs = bscales + ((size_t)e * m + r) * spr;
            const float* xs = x + (size_t)(s / x_div) * n;
            float acc = 0.f;
            for (int c = 0; c < wpr; c++) {
                uint32_t pk = row[c];
                float part = 0.f;
                for (int j = 0; j < 8; j++) part += e2m1[(pk >> (4 * j)) & 15u] * xs[c * 8 + j];
                acc += part * e4m3[bs[c >> 1]];
            }
            out[(size_t)s * m + r] = acc * outer[e];
        }
    }
}

void nv_decode(const uint32_t* codes, const uint8_t* bscales, float outer, const float* e2m1, const float* e4m3,
               int m, int n, float* out) {
    int wpr = n / 8, spr = n / 16;
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < m; r++) {
        const uint32_t* row = codes + (size_t)r * wpr;
        const uint8_t* bs = bscales + (size_t)r * spr;
        for (int c = 0; c < wpr; c++) {
            uint32_t pk = row[c];
            float sc = e4m3[bs[c >> 1]] * outer;
            for (int j = 0; j < 8; j++) out[(size_t)r * n + c * 8 + j] = e2m1[(pk >> (4 * j)) & 15u] * sc;
        }
    }
}
