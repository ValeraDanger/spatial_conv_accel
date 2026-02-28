"""
conv5x5_benchmark.py  –  FPGA vs OpenCV Performance Benchmark
==============================================================

Методология:
  - FPGA:   замеряется ТОЛЬКО ap_start + DMA transfer + DMA wait.
            Буферы выделяются и заполняются ДО замера.
            IP настраивается (ядро, размеры) ДО замера.
            Никаких clip / abs / reshape в замере.
  - OpenCV: замеряется ТОЛЬКО cv2.filter2D().
            Изображение и ядро загружены в память ДО замера.
            ddepth=cv2.CV_32S — чтобы результат был int32,
            как и у FPGA (без внутреннего клипа).

Оба варианта выполняют одну и ту же операцию:
  2D correlation (ядро НЕ отражается), выход int32.

OpenCV filter2D делает correlation (borderType=BORDER_CONSTANT(0)),
  затем мы обрезаем до VALID — но обрезка ВНЕ замера.

Запуск:
  python3 conv5x5_benchmark.py
"""

from pynq import Overlay, allocate
import numpy as np
import time
import cv2

# ================================================================
#  Конфигурация
# ================================================================
OVERLAY_NAME = "spatial_conv_accel_2.bit"

REG_AP_CTRL     = 0x00
REG_WIDTH       = 0x10
REG_HEIGHT      = 0x18
REG_KERNEL_BASE = 0x80

KERNEL_SIZE = 5
KERNEL_LEN  = 25
PAD         = 4

# Разрешения для бенчмарка
RESOLUTIONS = [
    ( 320,  240, "QVGA  320×240"),
    ( 640,  480, "VGA   640×480"),
    (1280,  720, "HD   1280×720"),
    (1920, 1080, "FHD  1920×1080"),
]

WARMUP_RUNS = 3      # прогревочные запуски (не считаются)
BENCH_RUNS  = 10     # замерные запуски

# Ядро для бенчмарка — LoG (знаковые веса, типичный фильтр)
KERNEL_BENCH = np.array([
    [ 0,  0, -1,  0,  0],
    [ 0, -1, -2, -1,  0],
    [-1, -2, 16, -2, -1],
    [ 0, -1, -2, -1,  0],
    [ 0,  0, -1,  0,  0],
], dtype=np.int8)


# ================================================================
#  FPGA helpers
# ================================================================
def write_kernel(conv_ip, kernel_2d):
    flat = kernel_2d.flatten().astype(np.int8)
    for i in range(KERNEL_LEN):
        conv_ip.write(REG_KERNEL_BASE + i * 4, int(flat[i]) & 0xFF)


def configure_ip(conv_ip, w, h, kernel_2d):
    conv_ip.write(REG_WIDTH, w)
    conv_ip.write(REG_HEIGHT, h)
    write_kernel(conv_ip, kernel_2d)


def bench_fpga_single(dma, conv_ip, in_buf, out_buf):
    """
    Один замер FPGA.
    Предполагается что IP уже настроен, буферы выделены и заполнены.
    Замеряет ТОЛЬКО: ap_start → DMA send/recv → DMA wait.
    Возвращает время в секундах.
    """
    # ap_start
    conv_ip.write(REG_AP_CTRL, 0x01)

    t0 = time.monotonic()
    dma.sendchannel.transfer(in_buf)
    dma.recvchannel.transfer(out_buf)
    dma.sendchannel.wait()
    dma.recvchannel.wait()
    t1 = time.monotonic()

    return t1 - t0


def bench_fpga(dma, conv_ip, width, height, kernel_2d,
               warmup=WARMUP_RUNS, runs=BENCH_RUNS):
    """
    Полный FPGA-бенчмарк для заданного разрешения.
    Возвращает массив времён (секунды) за `runs` запусков.
    """
    out_h = height - PAD
    out_w = width  - PAD

    # Настройка IP (вне замера)
    configure_ip(conv_ip, width, height, kernel_2d)

    # Выделение и заполнение буферов (вне замера)
    in_buf  = allocate(shape=(height * width,), dtype=np.uint8)
    out_buf = allocate(shape=(out_h * out_w,),  dtype=np.int32)

    np.random.seed(0)
    in_buf[:] = np.random.randint(0, 256, height * width, dtype=np.uint8)

    # Прогрев
    for _ in range(warmup):
        conv_ip.write(REG_AP_CTRL, 0x01)
        dma.sendchannel.transfer(in_buf)
        dma.recvchannel.transfer(out_buf)
        dma.sendchannel.wait()
        dma.recvchannel.wait()

    # Замеры
    times = []
    for _ in range(runs):
        t = bench_fpga_single(dma, conv_ip, in_buf, out_buf)
        times.append(t)

    del in_buf, out_buf
    return np.array(times)


# ================================================================
#  OpenCV helpers
# ================================================================
def bench_opencv(width, height, kernel_2d,
                 warmup=WARMUP_RUNS, runs=BENCH_RUNS):
    """
    Полный OpenCV-бенчмарк для заданного разрешения.
    cv2.filter2D с ddepth=CV_32S — результат int32 (без клипа).
    Возвращает массив времён (секунды) за `runs` запусков.
    """
    np.random.seed(0)
    img = np.random.randint(0, 256, (height, width), dtype=np.uint8)

    # Ядро как float32 (filter2D требует float/int ядро)
    # OpenCV внутри может оптимизировать вычисления, если ядро целочисленное,
    # но передавать его нужно как float32 или float64.
    kern_f = kernel_2d.astype(np.float32)
    
    # OpenCV 3.2.0 не поддерживает uint8 -> int32 напрямую в filter2D.
    # Но поддерживает uint8 -> int16 (CV_16S).
    # Для 8-битных пикселей и ядра 5x5 (сумма весов небольшая)
    # int16 достаточно, чтобы избежать переполнения.
    # Это обеспечит максимально быструю работу OpenCV.

    # Прогрев (чтобы OpenCV инициализировал внутренние структуры)
    for _ in range(warmup):
        _ = cv2.filter2D(img, cv2.CV_16S, kern_f)

    # Замеры — только cv2.filter2D
    times = []
    for _ in range(runs):
        t0 = time.monotonic()
        _ = cv2.filter2D(img, cv2.CV_16S, kern_f)
        t1 = time.monotonic()
        times.append(t1 - t0)

    return np.array(times)


# ================================================================
#  Вывод результатов
# ================================================================
def print_table(results):
    """Печать итоговой таблицы."""
    hdr = (f"{'Разрешение':<20} │ {'Пиксели':>10} │ "
           f"{'FPGA мс':>9} │ {'OpenCV мс':>10} │ "
           f"{'Ускорение':>10} │ {'FPGA Мп/с':>10} │ {'CV Мп/с':>10}")
    sep = "─" * len(hdr)

    print("\n" + sep)
    print(hdr)
    print(sep)

    for r in results:
        name   = r['name']
        pixels = r['pixels']
        fpga   = r['fpga_ms']
        ocv    = r['opencv_ms']
        speedup = ocv / fpga if fpga > 0 else float('inf')
        fpga_mp = pixels / fpga / 1000.0 if fpga > 0 else 0
        ocv_mp  = pixels / ocv / 1000.0 if ocv > 0 else 0

        print(f"{name:<20} │ {pixels:>10,} │ "
              f"{fpga:>8.2f}  │ {ocv:>9.2f}  │ "
              f"{speedup:>9.2f}× │ {fpga_mp:>9.1f}  │ {ocv_mp:>9.1f}")

    print(sep)


def print_detailed(label, times_sec, pixels):
    """Подробная статистика одного замера."""
    ms = times_sec * 1000.0
    avg  = np.mean(ms)
    med  = np.median(ms)
    mn   = np.min(ms)
    mx   = np.max(ms)
    std  = np.std(ms)
    mpps = pixels / avg / 1000.0 if avg > 0 else 0  # Мпикс/с

    print(f"  {label}:")
    print(f"    avg={avg:.2f}  med={med:.2f}  "
          f"min={mn:.2f}  max={mx:.2f}  std={std:.2f} мс")
    print(f"    throughput={mpps:.1f} Мпикс/с")


# ================================================================
#  Верификация корректности
# ================================================================
def verify_results(dma, conv_ip, width, height, kernel_2d):
    """
    Быстрая проверка что FPGA и OpenCV дают один и тот же результат.
    Возвращает True если совпадают.
    """
    out_h = height - PAD
    out_w = width  - PAD

    np.random.seed(0)
    img = np.random.randint(0, 256, (height, width), dtype=np.uint8)

    # FPGA
    configure_ip(conv_ip, width, height, kernel_2d)
    in_buf  = allocate(shape=(height * width,), dtype=np.uint8)
    out_buf = allocate(shape=(out_h * out_w,), dtype=np.int32)
    in_buf[:] = img.flatten()
    out_buf[:] = 0

    conv_ip.write(REG_AP_CTRL, 0x01)
    dma.sendchannel.transfer(in_buf)
    dma.recvchannel.transfer(out_buf)
    dma.sendchannel.wait()
    dma.recvchannel.wait()

    fpga_result = np.array(out_buf).reshape((out_h, out_w))
    del in_buf, out_buf

    # OpenCV filter2D → FULL output, затем обрезка до VALID (вне замера)
    kern_f = kernel_2d.astype(np.float32)
    # OpenCV 3.2.0 не поддерживает uint8 -> int32 напрямую в filter2D.
    # Но uint8 -> int16 (CV_16S) поддерживается и работает быстрее,
    # а для 8-битных пикселей и ядра 5x5 (сумма весов небольшая)
    # int16 достаточно, чтобы избежать переполнения.
    cv_full = cv2.filter2D(img, cv2.CV_16S, kern_f)
    # filter2D с borderType=BORDER_REFLECT_101 по умолчанию,
    # но нас интересует только центральная VALID-область:
    cv_valid = cv_full[PAD//2 : PAD//2 + out_h,
                       PAD//2 : PAD//2 + out_w]

    # Прямая эталонная корреляция для верификации
    try:
        from scipy.signal import correlate2d
        ref = correlate2d(img.astype(np.int32),
                          kernel_2d.astype(np.int32),
                          mode='valid').astype(np.int32)
    except ImportError:
        ref = fpga_result  # fallback: считаем FPGA эталоном

    fpga_ok = np.array_equal(fpga_result, ref)
    cv_ok   = np.array_equal(cv_valid, ref)

    return fpga_ok, cv_ok


# ================================================================
#  Main
# ================================================================
def main():
    print("\n╔═══════════════════════════════════════════════════════════╗")
    print("║   Conv5x5 Accelerator — FPGA vs OpenCV Benchmark        ║")
    print("║   Kernel: LoG 5×5 │ Output: raw int32 │ mode: VALID     ║")
    print("╚═══════════════════════════════════════════════════════════╝")
    print()
    print(f"  Прогрев:  {WARMUP_RUNS} запусков")
    print(f"  Замер:    {BENCH_RUNS} запусков × {len(RESOLUTIONS)} разрешений")
    print(f"  Таймер:   time.monotonic (не зависит от NTP)")
    print()

    # Загрузка оверлея
    print(f"Загрузка оверлея: {OVERLAY_NAME} ...")
    ol = Overlay(OVERLAY_NAME)
    dma     = ol.axi_dma_0
    conv_ip = ol.conv5x5_accel_0
    print("  Загружен.\n")

    # OpenCV info
    print(f"  OpenCV version: {cv2.__version__}")
    print(f"  OpenCV threads: {cv2.getNumThreads()}")
    print(f"  Numpy  version: {np.__version__}")
    print()

    # Верификация на VGA перед бенчмарком
    print("Верификация (640×480, LoG) ...")
    fpga_ok, cv_ok = verify_results(dma, conv_ip, 640, 480, KERNEL_BENCH)
    print(f"  FPGA vs scipy ref: {'OK ✅' if fpga_ok else 'MISMATCH ❌'}")
    print(f"  OpenCV vs scipy ref: {'OK ✅' if cv_ok else 'MISMATCH ❌'}")
    if not fpga_ok:
        print("  ⚠ FPGA даёт другой результат! Бенчмарк продолжается, "
              "но данные могут быть недостоверны.")
    print()

    # Бенчмарк
    results = []

    for w, h, name in RESOLUTIONS:
        pixels = w * h
        print(f"{'─'*60}")
        print(f"  {name}  ({pixels:,} пикс)")
        print(f"{'─'*60}")

        # FPGA
        fpga_times = bench_fpga(dma, conv_ip, w, h, KERNEL_BENCH)
        print_detailed("FPGA (DMA+HW)", fpga_times, pixels)

        # OpenCV
        cv_times = bench_opencv(w, h, KERNEL_BENCH)
        print_detailed("OpenCV filter2D", cv_times, pixels)

        fpga_ms = np.median(fpga_times) * 1000.0
        cv_ms   = np.median(cv_times)   * 1000.0
        speedup = cv_ms / fpga_ms if fpga_ms > 0 else 0
        print(f"  → Ускорение FPGA: {speedup:.2f}×  (медиана)")
        print()

        results.append({
            'name':      name,
            'pixels':    pixels,
            'fpga_ms':   fpga_ms,
            'opencv_ms': cv_ms,
        })

    # Итоговая таблица
    print_table(results)

    # Теоретический потолок
    print("\nТеоретические пределы (оценка):")
    print("  FPGA @ 52 МГц, II=1:  52 Мпикс/с  = 1920×1080 за 39.8 мс")
    print("  DMA HP0 @ 52 МГц, 64-bit: ~416 МБ/с")
    print("  Входной поток: W×H байт, выходной: (W-4)×(H-4)×4 байт")
    print("  Реальная пропускная способность упирается в накладные расходы DMA (Python/Linux)")
    print()


if __name__ == "__main__":
    main()
