#ifndef CONV5X5_H
#define CONV5X5_H

#include <ap_int.h>
#include <ap_axi_sdata.h>
#include <hls_stream.h>

/* ──────────────────────────────────────────────────────────────
 *  Constants
 * ────────────────────────────────────────────────────────────── */
#define MAX_WIDTH   1920
#define MAX_HEIGHT  1080
#define KERNEL_SIZE 5
#define KERNEL_LEN  (KERNEL_SIZE * KERNEL_SIZE)  // 25
#define PAD         (KERNEL_SIZE - 1)            // 4
#define LINE_BUFS   (KERNEL_SIZE - 1)            // 4 stored rows

/* ──────────────────────────────────────────────────────────────
 *  AXI-Stream word type
 *  ap_axiu<W, WU, WI, WD>:
 *    W  = 8 or 32 — data width (bits)
 *    WU = 1  — TUSER width
 *    WI = 1  — TID   width
 *    WD = 1  — TDEST width
 *  Fields: data, keep, strb, user, last, id, dest
 * ────────────────────────────────────────────────────────────── */
typedef ap_axiu<8, 1, 1, 1> axis_in_t;
typedef ap_axiu<32, 1, 1, 1> axis_out_t;

/* ──────────────────────────────────────────────────────────────
 *  Top-level function prototype
 *
 *  stream_in    – AXI4-Stream Slave,  8-bit pixels (row-major)
 *  stream_out   – AXI4-Stream Master, 32-bit raw sum
 *  width/height – image dimensions (via AXI-Lite)
 *  kernel[25]   – 5×5 weights, row-major, each stored as int
 *                 (lower 8 bits used as signed int8)
 * ────────────────────────────────────────────────────────────── */
void conv5x5_accel(
    hls::stream<axis_in_t> &stream_in,
    hls::stream<axis_out_t> &stream_out,
    int width,
    int height,
    int kernel[KERNEL_LEN]
);

#endif // CONV5X5_H
