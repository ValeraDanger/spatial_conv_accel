/* ================================================================
 *  conv5x5_accel.cpp  –  5×5 Spatial Convolution Accelerator
 *
 *  Architecture: Transposed-FIR systolic array (5 rows × 5 taps)
 *  Throughput  : 1 pixel / clock  (II = 1)
 *  DSP usage   : 25 × DSP48E1
 *  Mode        : VALID  — output size = (W-4) × (H-4)
 *  Kernel order: Correlation (no kernel flip, same as cv2.filter2D)
 * ================================================================ */
#include "conv5x5.h"

void conv5x5_accel(
    hls::stream<axis_in_t> &stream_in,
    hls::stream<axis_out_t> &stream_out,
    int width,
    int height,
    int kernel[KERNEL_LEN])
{
    /* ── Interface directives ─────────────────────────────────── */
#pragma HLS INTERFACE axis      port=stream_in
#pragma HLS INTERFACE axis      port=stream_out
#pragma HLS INTERFACE s_axilite port=width        bundle=ctrl
#pragma HLS INTERFACE s_axilite port=height       bundle=ctrl
#pragma HLS INTERFACE s_axilite port=kernel       bundle=ctrl
#pragma HLS INTERFACE s_axilite port=return       bundle=ctrl

    /* ── Local weight matrix (fully partitioned → registers) ── */
    ap_int<8> w[KERNEL_SIZE][KERNEL_SIZE];
#pragma HLS ARRAY_PARTITION variable=w complete dim=0

    LOAD_WEIGHTS:
    for (int k = 0; k < KERNEL_LEN; k++) {
#pragma HLS UNROLL
        w[k / KERNEL_SIZE][k % KERNEL_SIZE] =
            (ap_int<8>)(kernel[k] & 0xFF);
    }

    /* ── Line Buffer — 4 independent BRAM banks ──────────────── */
    ap_uint<8> linebuf[LINE_BUFS][MAX_WIDTH];
#pragma HLS ARRAY_PARTITION variable=linebuf complete dim=1
#pragma HLS RESOURCE        variable=linebuf core=RAM_2P_BRAM

    /* ── Transposed-FIR accumulators (5 rows × 4 delay regs) ── */
    ap_int<32> acc[KERNEL_SIZE][LINE_BUFS];
#pragma HLS ARRAY_PARTITION variable=acc complete dim=0

    /* ── Runtime constants ───────────────────────────────────── */
    const int total_pix = width * height;
    const int out_w     = width  - PAD;
    const int out_h     = height - PAD;
    const int total_out = out_w * out_h;

    /* ── State variables ─────────────────────────────────────── */
    ap_uint<2>  wr_ptr    = 0;   // circular bank write pointer
    ap_uint<16> col       = 0;
    ap_uint<16> row       = 0;
    int         out_count = 0;

    /* ════════════════════════════════════════════════════════════
     *  Main pixel-processing loop — one pixel per clock (II = 1)
     * ════════════════════════════════════════════════════════════ */
    PIXEL_LOOP:
    for (int pix = 0; pix < total_pix; pix++) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT min=76800 max=2073600

        /* ─── 1. Read one input pixel from AXI-Stream ────────── */
        axis_in_t in_word = stream_in.read();
        ap_uint<8> cur_pixel = in_word.data;

        /* ─── 2. Read all 4 BRAM banks at column 'col' ───────── */
        ap_uint<8> bank[LINE_BUFS];
#pragma HLS ARRAY_PARTITION variable=bank complete
        /* Use DEPENDENCE pragma to tell HLS that read and write to the same address
           in the same cycle is safe (read gets old value, write puts new value).
           This prevents HLS from increasing II to 2 due to false memory dependencies. */
#pragma HLS DEPENDENCE variable=linebuf inter false
        bank[0] = linebuf[0][col];
        bank[1] = linebuf[1][col];
        bank[2] = linebuf[2][col];
        bank[3] = linebuf[3][col];

        /* ─── 3. Map banks → window column (oldest→newest) ───── */
        /*   wr_ptr always points to the OLDEST bank              */
        ap_uint<8> cpx[KERNEL_SIZE];   // column pixels
#pragma HLS ARRAY_PARTITION variable=cpx complete
        switch ((unsigned)wr_ptr) {
        case 0:  cpx[0]=bank[0]; cpx[1]=bank[1]; cpx[2]=bank[2]; cpx[3]=bank[3]; break;
        case 1:  cpx[0]=bank[1]; cpx[1]=bank[2]; cpx[2]=bank[3]; cpx[3]=bank[0]; break;
        case 2:  cpx[0]=bank[2]; cpx[1]=bank[3]; cpx[2]=bank[0]; cpx[3]=bank[1]; break;
        default: cpx[0]=bank[3]; cpx[1]=bank[0]; cpx[2]=bank[1]; cpx[3]=bank[2]; break;
        }
        cpx[4] = cur_pixel;           // newest = current input

        /* ─── 4. Write current pixel into oldest bank ─────────── */
        switch ((unsigned)wr_ptr) {
        case 0:  linebuf[0][col] = cur_pixel; break;
        case 1:  linebuf[1][col] = cur_pixel; break;
        case 2:  linebuf[2][col] = cur_pixel; break;
        default: linebuf[3][col] = cur_pixel; break;
        }

        /* ─── 5. Transposed-FIR: 5 parallel 1-D systolic rows ── */
        /*                                                          *
         *  For kernel row i, computes:                             *
         *    result_i[col] = Σ_{j=0}^{4} w[i][j] · cpx_i[col-4+j]*
         *                                                          *
         *  Accumulator shift (right-to-left in tap order):         *
         *    acc[i][0] ← px · w[i][0]                  (no prior) *
         *    acc[i][1] ← acc_old[i][0] + px · w[i][1]             *
         *    acc[i][2] ← acc_old[i][1] + px · w[i][2]             *
         *    acc[i][3] ← acc_old[i][2] + px · w[i][3]             *
         *    row_res   ← acc_old[i][3] + px · w[i][4]  (output)   *
         *                                                          *
         *  Accumulators reset to 0 at each row boundary (col==0).  */

        ap_int<32> row_res[KERNEL_SIZE];
#pragma HLS ARRAY_PARTITION variable=row_res complete

        for (int i = 0; i < KERNEL_SIZE; i++) {
#pragma HLS UNROLL
            /* Sign-extend unsigned pixel to 9-bit signed */
            ap_int<9> px = (ap_int<9>)(ap_uint<9>)cpx[i];

            /* Read accumulators; clear at row boundaries */
            ap_int<32> a0 = (col == 0) ? (ap_int<32>)0 : acc[i][0];
            ap_int<32> a1 = (col == 0) ? (ap_int<32>)0 : acc[i][1];
            ap_int<32> a2 = (col == 0) ? (ap_int<32>)0 : acc[i][2];
            ap_int<32> a3 = (col == 0) ? (ap_int<32>)0 : acc[i][3];

            /* FIR taps — correlation order (w[0]→w[4]) */
            row_res[i] = a3 + px * (ap_int<9>)w[i][4];
            acc[i][3]  = a2 + px * (ap_int<9>)w[i][3];
            acc[i][2]  = a1 + px * (ap_int<9>)w[i][2];
            acc[i][1]  = a0 + px * (ap_int<9>)w[i][1];
            acc[i][0]  =      px * (ap_int<9>)w[i][0];
        }

        /* ─── 6. Adder tree: sum of 5 row results ────────────── */
        ap_int<32> s01  = row_res[0] + row_res[1];
        ap_int<32> s23  = row_res[2] + row_res[3];
        ap_int<32> s014 = s01  + row_res[4];
        ap_int<32> sum  = s014 + s23;

        /* ─── 7. Output Pipeline (Break long routing paths) ──── */
        bool valid_out = (row >= PAD) && (col >= PAD);
        bool is_last   = (out_count == total_out - 1) && valid_out;
        bool is_user   = (out_count == 0) && valid_out;

        if (valid_out) {
            out_count++; // Increment early, based on input valid
        }

        /* ─── 8. Write to AXI-Stream ─────────────────────────── */
        if (valid_out) {
            axis_out_t out_word;
            out_word.data = sum;
            out_word.keep = 0xF; // 4 bytes
            out_word.strb = 0xF; // 4 bytes
            out_word.last = is_last ? 1 : 0;
            out_word.user = is_user ? 1 : 0;
            out_word.id   = 0;
            out_word.dest = 0;
            stream_out.write(out_word);
        }

        /* ─── 9. Advance counters ────────────────────────────── */
        if ((int)col == width - 1) {
            col = 0;
            wr_ptr = (wr_ptr + 1) & 0x3;
            if ((int)row == height - 1)
                row = 0;
            else
                row++;
        } else {
            col++;
        }
    } /* end PIXEL_LOOP */
}
