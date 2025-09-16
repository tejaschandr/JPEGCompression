#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

#include <cstdint>
#include <cstdio>
#include <vector>
#include <cmath>
#include <algorithm>
#include <array>
#include <cassert>
#include <functional>

struct MCU420{
    const std::array<int16_t, 64>* Y_tl;
    const std::array<int16_t, 64>* Y_tr;
    const std::array<int16_t, 64>* Y_bl;
    const std::array<int16_t, 64>* Y_br;
    const std::array<int16_t, 64>* Cb;
    const std::array<int16_t, 64>* Cr;
};

static void for_each_mcu_420(
    const std::vector<std::array<int16_t, 64>>& Y_blocks, int yBlocksX,
    const std::vector<std::array<int16_t, 64>>& Cb_blocks, int cbBlocksX,
    const std::vector<std::array<int16_t, 64>>& Cr_blocks, int crBlocksX,
    int mcus_x, int mcus_y,
    const std::function<void(const MCU420&)>& fn) {

        (void)cbBlocksX;
        for (int my = 0; my < mcus_y; ++my) {
            for (int mx = 0; mx < mcus_x; ++mx) {
                int ybx = mx*2;
                int yby = my*2;

                const auto& Y_tl = Y_blocks[(yby+0)*yBlocksX + (ybx+0)];
                const auto& Y_tr = Y_blocks[(yby+0)*yBlocksX + (ybx+1)];
                const auto& Y_bl = Y_blocks[(yby+1)*yBlocksX + (ybx+0)];
                const auto& Y_br = Y_blocks[(yby+1)*yBlocksX + (ybx+1)];
                const auto& Cb = Cb_blocks[my*cbBlocksX + mx];
                const auto& Cr = Cr_blocks[my*cbBlocksX + mx];
                fn(MCU420{&Y_tl, &Y_tr, &Y_bl, &Y_br, &Cb, &Cr});
            }
        }
    }

static inline uint8_t clamp_u8(int value) {
    if (value < 0) return 0;
    if (value > 255) return 255;
    return (uint8_t)value;
}

static inline void RGB_to_YCbCr_int(uint8_t R, uint8_t G, uint8_t B,uint8_t &Y, uint8_t &Cb, uint8_t &Cr){

    const int kYR  = 19595;   // 0.299000 * 65536
    const int kYG  = 38470;   // 0.587000 * 65536
    const int kYB  =  7471;   // 0.114000 * 65536

    const int kCbR = -11059;  // -0.168736 * 65536
    const int kCbG = -21709;  // -0.331264 * 65536
    const int kCbB =  32768;  //  0.5      * 65536

    const int kCrR =  32768;  //  0.5      * 65536
    const int kCrG = -27439;  // -0.418688 * 65536
    const int kCrB =  -5329;  // -0.081312 * 65536


    int y = (kYR * R + kYG * G + kYB * B + (1<<15)) >> 16;
    int cb = ((kCbR*R + kCbG*G + kCbB*B + (1<<15)) >> 16) + 128;
    int cr = ((kCrR*R + kCrG*G + kCrB*B + (1<<15)) >> 16) + 128;


    Y = clamp_u8(y);
    Cb = clamp_u8(cb);
    Cr = clamp_u8(cr);
}

static void pad_plane_repeat(std::vector<uint8_t>& p, int srcW, int srcH, int newW, int newH){
    if (srcW == newW && srcH == newH) return;
    std::vector<uint8_t> tmp(newW * newH);
    for(int y = 0; y < newH; ++y){
        int sy = std::min(y, srcH - 1);
        for(int x = 0; x < newW; ++x){
            int sx = std::min(x, srcW - 1);
            tmp[y*newW + x] = p[sy*srcW + sx];
        }
    }
    p.swap(tmp);
}

static void pad_for_420(std::vector<uint8_t> & Y, int& w, int& h,
                        std::vector<uint8_t> & Cb, int& cw, int& ch,
                        std::vector<uint8_t> & Cr){
    const int W = (w + 15) & ~15;
    const int H = (h + 15) & ~15;
    const int CW = (cw + 7) & ~7;
    const int CH = (ch + 7) & ~7;
    pad_plane_repeat(Y, w, h, W, H);
    w = W; h = H;

    int cw0 = cw, ch0 = ch;
    pad_plane_repeat(Cb, cw0, ch0, CW, CH);
    pad_plane_repeat(Cr, cw0, ch0, CW, CH);
    cw = CW; ch = CH; 
}

static std::vector<int16_t> level_shift_to_i16(const std::vector<uint8_t>& p) {
    std::vector<int16_t> out(p.size());
    for (size_t i = 0; i < p.size(); ++i) out[i] = (int16_t)p[i] - 128;
    return out;
}

static std::vector<std::array<int16_t, 64>>
make_blocks_8x8(const std::vector<int16_t>& plane, int W, int H) {
    const int bx = W / 8; 
    const int by = H / 8;

    std::vector<std::array<int16_t, 64>> blocks;
    blocks.reserve(bx * by);
    for (int byy = 0; byy < by; ++byy) {
        for (int bxx = 0; bxx < bx; ++bxx) {
            std::array<int16_t, 64> B{};
            for (int y = 0; y < 8; ++y) {
                for (int x = 0; x < 8; ++x) {
                    B[y * 8 + x] = plane[(byy * 8 + y) * W + (bxx * 8 + x)];
                }
            }
            blocks.push_back(B);
        }
    }
    return blocks;

}

static const uint8_t ZIGZAG[64] = {
 0, 1, 5, 6,14,15,27,28,
 2, 4, 7,13,16,26,29,42,
 3, 8,12,17,25,30,41,43,
 9,11,18,24,31,40,44,53,
10,19,23,32,39,45,52,54,
20,22,33,38,46,51,55,60,
21,34,37,47,50,56,59,61,
35,36,48,49,57,58,62,63
};

static const uint8_t Q_LUMA[64] = {
16,11,10,16,24, 40, 51, 61,
12,12,14,19,26, 58, 60, 55,
14,13,16,24,40, 57, 69, 56,
14,17,22,29,51, 87, 80, 62,
18,22,37,56,68,109,103, 77,
24,35,55,64,81,104,113, 92,
49,64,78,87,103,121,120,101,
72,92,95,98,112,100,103, 99
};

static const uint8_t Q_CHROMA[64] = {
17,18,24,47,99,99,99,99,
18,21,26,66,99,99,99,99,
24,26,56,99,99,99,99,99,
47,66,99,99,99,99,99,99,
99,99,99,99,99,99,99,99,
99,99,99,99,99,99,99,99,
99,99,99,99,99,99,99,99,
99,99,99,99,99,99,99,99
};

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "Usage: %s <image_file>\n", argv[0]);
        return 1;
    }

    int w, h, n;

    unsigned char* data = stbi_load(argv[1], &w, &h, &n, 3);
    if (!data) {
        std::fprintf(stderr, "Failed to load image: %s\n", stbi_failure_reason());
        return 1;
    }

    std::vector<uint8_t> Y(w * h), Cb(w * h), Cr(w * h);

    for (int y = 0; y < h; ++y) {
        const uint8_t* row = data + y * w * 3;
        for (int x = 0; x < w; ++x) {
            uint8_t R = row[3*x + 0];
            uint8_t G = row[3*x + 1];
            uint8_t B = row[3*x + 2];
         
            RGB_to_YCbCr_int(R, G, B, Y[y*w + x], Cb[y*w + x], Cr[y*w + x]);
        }
    }

    int cw = (w + 1) / 2;
    int ch = (h + 1) / 2;
    std::vector<uint8_t> Cb420(cw * ch), Cr420(cw * ch);

    for(int by = 0; by < h; by += 2) {
         for (int bx = 0; bx < w; bx += 2) {
            int x1 = bx; int y1 = by;
            int x2 = std::min(bx + 1, w - 1);
            int y2 = std::min(by + 1, h - 1);

            int idx11 = y1 * w + x1;
            int idx21 = y1 * w + x2;
            int idx12 = y2 * w + x1;
            int idx22 = y2 * w + x2;

            int sumCb = Cb[idx11] + Cb[idx21] + Cb[idx12] + Cb[idx22];
            int sumCr = Cr[idx11] + Cr[idx21] + Cr[idx12] + Cr[idx22];

            int cx = bx/2;
            int cy = by/2;

            Cb420[cy*cw+cx] = (uint8_t)((sumCb + 2) >> 2);
            Cr420[cy*cw+cx] = (uint8_t)((sumCr + 2) >> 2);

         }
        }

    pad_for_420(Y, w, h, Cb420, cw, ch, Cr420);
    std::vector<int16_t> Y_s = level_shift_to_i16(Y);
    std::vector<int16_t> Cb_s = level_shift_to_i16(Cb420);
    std::vector<int16_t> Cr_s = level_shift_to_i16(Cr420);

    auto Y_blocks = make_blocks_8x8(Y_s, w, h);
    auto Cb_blocks = make_blocks_8x8(Cb_s, cw, ch);
    auto Cr_blocks = make_blocks_8x8(Cr_s, cw, ch);

    assert((int)Y_blocks.size() == (w/8)*(h/8));
    assert((int)Cb_blocks.size() == (cw/8)*(ch/8));
    assert((int)Cr_blocks.size() == (cw/8)*(ch/8));
    assert(Y_blocks.size() == 4 * Cb_blocks.size());

    int mcus_x = w / 16;
    int mcus_y = h / 16;
    std::printf("MCUs: %d x %d (Y blocks=%zu, Cb blocks=%zu, Cr blocks=%zu)\n", mcus_x, mcus_y, Y_blocks.size(), Cb_blocks.size(), Cr_blocks.size());
    stbi_image_free(data);
    std::printf("Loaded %dx%d. Built Y (w*h), Cb/Cr (w*h) and 4:2:0 (cw*ch=%dx%d).\n", w, h, cw, ch);
    return 0;
}