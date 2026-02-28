/* ================================================================
 *  conv5x5_tb.cpp  –  Testbench for conv5x5_accel
 *
 *  Tests:
 *    1. Identity kernel  32×32   (mode 1: clamp)
 *    2. LoG kernel       64×64   (mode 2: abs+clamp)
 *    3. Gaussian kernel  128×128 (mode 3: shift+clamp)
 *
 *  Returns 0 on PASS, 1 on FAIL.
 * ================================================================ */
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#ifdef _WIN32
#include <windows.h>
#endif
#include "../src/conv5x5.h"

/* ────────────────────────────────────────────────────────────────
 *  Reference: 2-D correlation (no kernel flip, matches cv2.filter2D)
 *
 *  out[r][c] = Σ_i Σ_j  kernel[i][j] · image[r+i][c+j]
 *
 *  Output size: (H - 4) × (W - 4)
 * ──────────────────────────────────────────────────────────────── */
static void conv2d_ref(
    const unsigned char *img, int W, int H,
    const signed char kern[5][5],
    int *out)
{
    int oW = W - PAD;
    int oH = H - PAD;
    for (int r = 0; r < oH; r++) {
        for (int c = 0; c < oW; c++) {
            int sum = 0;
            for (int i = 0; i < KERNEL_SIZE; i++)
                for (int j = 0; j < KERNEL_SIZE; j++)
                    sum += (int)(unsigned int)img[(r + i) * W + (c + j)]
                         * (int)kern[i][j];
            out[r * oW + c] = sum;
        }
    }
}

/* ────────────────────────────────────────────────────────────────
 *  Drive DUT: feed input stream, call function, read output stream
 * ──────────────────────────────────────────────────────────────── */
static int run_test(
    const char *name,
    const unsigned char *img, int W, int H,
    const signed char kern_2d[5][5])
{
    int oW = W - PAD;
    int oH = H - PAD;
    int total_in  = W * H;
    int total_out = oW * oH;

    /* ── Reference ─────────────────────────── */
    int *ref_raw = new int[total_out];
    conv2d_ref(img, W, H, kern_2d, ref_raw);

    /* ── Prepare kernel as flat int[25] ────── */
    int kern_flat[KERNEL_LEN];
    for (int i = 0; i < KERNEL_SIZE; i++)
        for (int j = 0; j < KERNEL_SIZE; j++)
            kern_flat[i * KERNEL_SIZE + j] = (int)kern_2d[i][j];

    /* ── Fill input AXI-Stream ─────────────── */
    hls::stream<axis_in_t> in_stream("in");
    hls::stream<axis_out_t> out_stream("out");

    for (int r = 0; r < H; r++) {
        for (int c = 0; c < W; c++) {
            axis_in_t word;
            word.data = img[r * W + c];
            word.keep = 1;
            word.strb = 1;
            word.user = (r == 0 && c == 0) ? 1 : 0;
            word.last = (r == H - 1 && c == W - 1) ? 1 : 0;
            word.id   = 0;
            word.dest = 0;
            in_stream.write(word);
        }
    }

    /* ── Call DUT ──────────────────────────── */
    conv5x5_accel(in_stream, out_stream, W, H, kern_flat);

    /* ── Read & compare output ─────────────── */
    int mismatches = 0;
    for (int i = 0; i < total_out; i++) {
        if (out_stream.empty()) {
            printf("[%s] ERROR: output stream exhausted at pixel %d / %d\n",
                   name, i, total_out);
            mismatches++;
            break;
        }
        axis_out_t word = out_stream.read();
        int got = (int)word.data;
        int exp = ref_raw[i];

        if (got != exp) {
            if (mismatches < 20) {
                int r = i / oW, c = i % oW;
                printf("[%s] MISMATCH at out[%d][%d]: got %d, expected %d\n",
                       name, r, c, got, exp);
            }
            mismatches++;
        }

        /* Check tlast on the very last pixel */
        if (i == total_out - 1 && word.last != 1) {
            printf("[%s] WARNING: tlast not asserted on last pixel\n", name);
        }
    }

    /* Check that output stream is now empty */
    if (!out_stream.empty()) {
        printf("[%s] ERROR: extra data in output stream!\n", name);
        mismatches++;
    }

    /* ── Report ────────────────────────────── */
    if (mismatches == 0)
        printf("[%s] PASS  (%d×%d → %d×%d,  %d pixels)\n",
               name, W, H, oW, oH, total_out);
    else
        printf("[%s] FAIL  (%d mismatches out of %d)\n",
               name, mismatches, total_out);

    delete[] ref_raw;
    return (mismatches == 0) ? 0 : 1;
}

/* ================================================================
 *                            M A I N
 * ================================================================ */
int main()
{
#ifdef _WIN32
    SetConsoleOutputCP(65001); // UTF-8
    // Optionally also set input CP if reading from stdin
    // SetConsoleCP(65001);
#endif
    int errors = 0;
    srand(42);

    /* ────────────────────────────────────────────────────────────
     *  Test 1: Identity kernel, 32×32, mode=1 (clamp)
     *
     *  Expected: output == centre crop of input
     * ──────────────────────────────────────────────────────────── */
    {
        const int W = 32, H = 32;
        unsigned char img[W * H];
        for (int i = 0; i < W * H; i++)
            img[i] = (unsigned char)(rand() % 256);

        signed char kern[5][5] = {};
        kern[0][0] = 1;   /* top-left = 1, rest = 0 → output = img[r][c] */

        printf("── Test 1: Identity (top-left=1) 32×32 ──\n");
        errors += run_test("Identity", img, W, H, kern);
    }

    /* ────────────────────────────────────────────────────────────
     *  Test 2: LoG (Laplacian of Gaussian) 5×5, 64×64
     *
     *  Tests signed arithmetic (negative weights).
     * ──────────────────────────────────────────────────────────── */
    {
        const int W = 64, H = 64;
        unsigned char img[W * H];
        /* Gradient image: easy to verify visually */
        for (int r = 0; r < H; r++)
            for (int c = 0; c < W; c++)
                img[r * W + c] = (unsigned char)((r + c) % 256);

        signed char kern[5][5] = {
            { 0,  0, -1,  0,  0},
            { 0, -1, -2, -1,  0},
            {-1, -2, 16, -2, -1},
            { 0, -1, -2, -1,  0},
            { 0,  0, -1,  0,  0}
        };

        printf("\n── Test 2: LoG 64×64 ──\n");
        errors += run_test("LoG", img, W, H, kern);
    }

    /* ────────────────────────────────────────────────────────────
     *  Test 3: Gaussian blur, 128×128
     *
     *  Kernel sum = 273
     * ──────────────────────────────────────────────────────────── */
    {
        const int W = 128, H = 128;
        unsigned char img[W * H];
        for (int i = 0; i < W * H; i++)
            img[i] = (unsigned char)(rand() % 256);

        signed char kern[5][5] = {
            {1,  4,  7,  4, 1},
            {4, 16, 26, 16, 4},
            {7, 26, 41, 26, 7},
            {4, 16, 26, 16, 4},
            {1,  4,  7,  4, 1}
        };

        printf("\n── Test 3: Gaussian 128×128 ──\n");
        errors += run_test("Gauss", img, W, H, kern);
    }

    /* ────────────────────────────────────────────────────────────
     *  Test 4: Centre-identity kernel, 16×16
     *
     *  kern[2][2] = 1, rest = 0
     *  Expected: out[r][c] = img[r+2][c+2]
     * ──────────────────────────────────────────────────────────── */
    {
        const int W = 16, H = 16;
        unsigned char img[W * H];
        for (int r = 0; r < H; r++)
            for (int c = 0; c < W; c++)
                img[r * W + c] = (unsigned char)(r * W + c);

        signed char kern[5][5] = {};
        kern[2][2] = 1;

        printf("\n── Test 4: Centre-identity 16×16 ──\n");
        errors += run_test("CentreID", img, W, H, kern);
    }

    /* ── Final summary ─────────────────────── */
    printf("\n========================================\n");
    if (errors == 0)
        printf("ALL TESTS PASSED\n");
    else
        printf("%d TEST(S) FAILED\n", errors);
    printf("========================================\n");

    return errors;
}
