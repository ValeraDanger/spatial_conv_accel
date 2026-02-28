"""
conv5x5_test.py  –  Тест свёрточного акселератора 5×5 на PYNQ
=============================================================

Порядок использования:
1. Скопировать на PYNQ-Z1/Z2:
      conv5x5_overlay.bit
      conv5x5_overlay.hwh
      conv5x5_test.py            (этот файл)
   Все три файла — в одну папку.

2. Запустить:
      python3 conv5x5_test.py

   Или скопировать блоки в Jupyter Notebook.

Карта AXI-Lite регистров (из xconv5x5_accel_hw.h):
  0x00  AP_CTRL           (ap_start / ap_done / ap_idle / ap_ready)
  0x10  width             (int32)
  0x18  height            (int32)
  0x80  kernel[0]         (int32, нижние 8 бит → signed int8)
  0x84  kernel[1]
  ...
  0xE0  kernel[24]

Выход: 32-bit signed (raw sum), DMA S2MM.
Размер выхода: (H-4) × (W-4) пикселей (VALID mode).
Операция: correlation (kernel НЕ отражается, как cv2.filter2D).
"""

from pynq import Overlay, allocate
import numpy as np
import time
import os

# ================================================================
#  Конфигурация
# ================================================================
OVERLAY_NAME = "spatial_conv_accel_1.bit"  # Поменять если другое имя

# Адреса регистров HLS IP (из xconv5x5_accel_hw.h)
REG_AP_CTRL      = 0x00
REG_WIDTH        = 0x10
REG_HEIGHT       = 0x18
REG_KERNEL_BASE  = 0x80   # 25 слов × 4 байта = до 0xE0

KERNEL_SIZE = 5
KERNEL_LEN  = 25
PAD         = 4  # KERNEL_SIZE - 1


# ================================================================
#  Вспомогательные функции
# ================================================================
def load_overlay(bitfile=OVERLAY_NAME):
    """Загрузка оверлея. Возвращает (dma, conv_ip)."""
    print(f"Загрузка оверлея: {bitfile} ...")
    ol = Overlay(bitfile)
    dma     = ol.axi_dma_0
    conv_ip = ol.conv5x5_accel_1
    print("  IP блоки:", list(ol.ip_dict.keys()))
    print("  Оверлей загружен.\n")
    return ol, dma, conv_ip


def write_kernel(conv_ip, kernel_2d):
    """
    Записать 5×5 ядро в AXI-Lite регистры IP.
    kernel_2d: np.ndarray shape=(5,5), dtype=int8 (или приводимый).
    Каждое значение записывается как 32-bit слово;
    HLS берёт нижние 8 бит как signed int8.
    """
    flat = kernel_2d.flatten().astype(np.int8)
    assert flat.shape[0] == KERNEL_LEN, f"Ожидалось {KERNEL_LEN} весов, получено {flat.shape[0]}"
    for i in range(KERNEL_LEN):
        # int8 → unsigned 32-bit для записи в регистр
        val = int(flat[i]) & 0xFF
        conv_ip.write(REG_KERNEL_BASE + i * 4, val)


def configure_ip(conv_ip, width, height, kernel_2d):
    """Полная настройка IP: размеры + ядро."""
    conv_ip.write(REG_WIDTH,  width)
    conv_ip.write(REG_HEIGHT, height)
    write_kernel(conv_ip, kernel_2d)


def start_ip(conv_ip):
    """Запуск IP (ap_start = 1)."""
    conv_ip.write(REG_AP_CTRL, 0x01)


def wait_ip_done(conv_ip, timeout_sec=5.0):
    """Ожидание ap_done (бит 1 в AP_CTRL)."""
    t0 = time.time()
    while True:
        status = conv_ip.read(REG_AP_CTRL)
        if status & 0x02:  # ap_done
            return True
        if time.time() - t0 > timeout_sec:
            print(f"  TIMEOUT: IP не завершил работу за {timeout_sec} сек")
            print(f"  AP_CTRL = 0x{status:08X}")
            return False


def run_convolution(dma, conv_ip, input_img, kernel_2d):
    """
    Выполнить свёртку на FPGA.

    Параметры:
        input_img  : np.uint8, shape=(H, W)
        kernel_2d  : np.int8,  shape=(5, 5)

    Возвращает:
        result : np.int32, shape=(H-4, W-4)  — сырая сумма
        elapsed_ms : float — время выполнения (мс)
    """
    h, w = input_img.shape
    out_h = h - PAD
    out_w = w - PAD

    assert h >= KERNEL_SIZE, f"Высота {h} < {KERNEL_SIZE}"
    assert w >= KERNEL_SIZE, f"Ширина {w} < {KERNEL_SIZE}"

    # 1. Настройка IP
    configure_ip(conv_ip, w, h, kernel_2d)

    # 2. Выделение DMA буферов
    in_buf  = allocate(shape=(h * w,), dtype=np.uint8)
    out_buf = allocate(shape=(out_h * out_w,), dtype=np.int32)

    in_buf[:] = input_img.flatten()
    out_buf[:] = 0

    # 3. Запуск IP (ПЕРЕД DMA!)
    start_ip(conv_ip)

    # 4. DMA-трансфер
    t_start = time.time()
    dma.sendchannel.transfer(in_buf)
    dma.recvchannel.transfer(out_buf)
    dma.sendchannel.wait()
    dma.recvchannel.wait()
    t_end = time.time()

    elapsed_ms = (t_end - t_start) * 1000.0

    # 5. Копируем результат и освобождаем буферы
    result = np.array(out_buf).reshape((out_h, out_w))
    del in_buf, out_buf

    return result, elapsed_ms


def reference_correlate(input_img, kernel_2d):
    """
    Эталонная 2D корреляция (VALID mode) на CPU.
    Identical to HLS: result[r][c] = Σ pixel[r+i][c+j] * kernel[i][j]
    Это correlation, а НЕ convolution (ядро не отражается).
    Эквивалент cv2.filter2D с якорем (-1,-1).
    """
    img = input_img.astype(np.int32)
    ker = kernel_2d.astype(np.int32)
    h, w = img.shape
    out_h = h - PAD
    out_w = w - PAD
    out = np.zeros((out_h, out_w), dtype=np.int32)
    for r in range(out_h):
        for c in range(out_w):
            val = 0
            for ki in range(KERNEL_SIZE):
                for kj in range(KERNEL_SIZE):
                    val += int(img[r + ki, c + kj]) * int(ker[ki, kj])
            out[r, c] = val
    return out


def reference_correlate_fast(input_img, kernel_2d):
    """
    Быстрая эталонная корреляция через scipy/numpy.
    Fallback на наивную реализацию если scipy недоступен.
    """
    try:
        from scipy.signal import correlate2d
        result = correlate2d(
            input_img.astype(np.int32),
            kernel_2d.astype(np.int32),
            mode='valid'
        )
        return result.astype(np.int32)
    except ImportError:
        return reference_correlate(input_img, kernel_2d)


def postprocess_for_display(raw_int32, mode='clamp'):
    """
    Python-сторонний постпроцессинг для визуализации.

    mode:
      'clamp'  — clamp(0, 255)         → uint8
      'abs'    — abs → clamp(0, 255)   → uint8
      'shift'  — >>N → clamp(0, 255)   → uint8  (для Gaussian)
      'norm'   — normalize to 0..255   → uint8
    """
    arr = raw_int32.astype(np.float64)
    if mode == 'clamp':
        arr = np.clip(arr, 0, 255)
    elif mode == 'abs':
        arr = np.clip(np.abs(arr), 0, 255)
    elif mode == 'norm':
        mn, mx = arr.min(), arr.max()
        if mx > mn:
            arr = (arr - mn) / (mx - mn) * 255
        else:
            arr = np.zeros_like(arr)
    return arr.astype(np.uint8)


# ================================================================
#  Тестовые ядра
# ================================================================
KERNEL_IDENTITY = np.array([
    [0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0],
    [0, 0, 1, 0, 0],
    [0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0],
], dtype=np.int8)

KERNEL_LOG = np.array([
    [ 0,  0, -1,  0,  0],
    [ 0, -1, -2, -1,  0],
    [-1, -2, 16, -2, -1],
    [ 0, -1, -2, -1,  0],
    [ 0,  0, -1,  0,  0],
], dtype=np.int8)

KERNEL_EDGE = np.array([
    [-1, -1, -1, -1, -1],
    [-1, -1, -1, -1, -1],
    [-1, -1, 24, -1, -1],
    [-1, -1, -1, -1, -1],
    [-1, -1, -1, -1, -1],
], dtype=np.int8)

KERNEL_GAUSSIAN = np.array([
    [1, 4,  7,  4,  1],
    [4, 16, 26, 16, 4],
    [7, 26, 41, 26, 7],
    [4, 16, 26, 16, 4],
    [1, 4,  7,  4,  1],
], dtype=np.int8)

KERNEL_SHARPEN = np.array([
    [ 0,  0, -1,  0,  0],
    [ 0, -1, -1, -1,  0],
    [-1, -1, 13, -1, -1],
    [ 0, -1, -1, -1,  0],
    [ 0,  0, -1,  0,  0],
], dtype=np.int8)


# ================================================================
#  Тест 1: Identity kernel (маленькая матрица-градиент)
# ================================================================
def test_identity_small(dma, conv_ip):
    """Identity kernel + маленькое изображение 16×16."""
    print("=" * 60)
    print("Тест 1: Identity kernel, 16×16 градиент")
    print("=" * 60)

    W, H = 16, 16
    img = np.zeros((H, W), dtype=np.uint8)
    for r in range(H):
        for c in range(W):
            img[r, c] = (r * W + c) % 256

    result, ms = run_convolution(dma, conv_ip, img, KERNEL_IDENTITY)
    ref = reference_correlate_fast(img, KERNEL_IDENTITY)

    match = np.array_equal(result, ref)
    out_h, out_w = result.shape

    print(f"  Вход:     {H}×{W} = {H*W} пикселей")
    print(f"  Выход:    {out_h}×{out_w} = {out_h*out_w} пикселей")
    print(f"  Время DMA: {ms:.2f} мс")
    print(f"  Результат: {'PASS ✅' if match else 'FAIL ❌'}")

    if not match:
        diff = result.astype(np.int64) - ref.astype(np.int64)
        max_diff = np.max(np.abs(diff))
        n_err = np.sum(diff != 0)
        print(f"  Макс. расхождение: {max_diff}")
        print(f"  Ошибочных пикселей: {n_err} / {out_h*out_w}")
        # Вывод первых отличий
        idxs = np.argwhere(diff != 0)
        for idx in idxs[:5]:
            r, c = idx
            print(f"    [{r},{c}]: FPGA={result[r,c]}, REF={ref[r,c]}")

    print()
    return match


# ================================================================
#  Тест 2: Identity kernel (640×480)
# ================================================================
def test_identity_vga(dma, conv_ip):
    """Identity kernel + VGA-размер с случайными пикселями."""
    print("=" * 60)
    print("Тест 2: Identity kernel, 640×480 случайное изображение")
    print("=" * 60)

    W, H = 640, 480
    np.random.seed(42)
    img = np.random.randint(0, 256, (H, W), dtype=np.uint8)

    result, ms = run_convolution(dma, conv_ip, img, KERNEL_IDENTITY)
    ref = reference_correlate_fast(img, KERNEL_IDENTITY)

    match = np.array_equal(result, ref)
    out_h, out_w = result.shape
    pixels = H * W
    throughput = pixels / (ms / 1000.0) / 1e6 if ms > 0 else 0

    print(f"  Вход:        {H}×{W} = {pixels} пикселей")
    print(f"  Выход:       {out_h}×{out_w}")
    print(f"  Время DMA:   {ms:.2f} мс")
    print(f"  Пропускная:  {throughput:.1f} Мпикс/с")
    print(f"  Результат:   {'PASS ✅' if match else 'FAIL ❌'}")

    if not match:
        diff = result.astype(np.int64) - ref.astype(np.int64)
        max_diff = np.max(np.abs(diff))
        n_err = np.sum(diff != 0)
        print(f"  Макс. расхождение: {max_diff}")
        print(f"  Ошибочных пикселей: {n_err} / {out_h*out_w}")

    print()
    return match


# ================================================================
#  Тест 3: LoG-ядро (знаковые веса, проверка signed арифметики)
# ================================================================
def test_log_kernel(dma, conv_ip):
    """LoG (Laplacian of Gaussian) kernel, 64×64."""
    print("=" * 60)
    print("Тест 3: LoG kernel, 64×64 случайное изображение")
    print("=" * 60)

    W, H = 64, 64
    np.random.seed(123)
    img = np.random.randint(0, 256, (H, W), dtype=np.uint8)

    result, ms = run_convolution(dma, conv_ip, img, KERNEL_LOG)
    ref = reference_correlate_fast(img, KERNEL_LOG)

    match = np.array_equal(result, ref)
    out_h, out_w = result.shape

    print(f"  Вход:     {H}×{W}")
    print(f"  Выход:    {out_h}×{out_w}")
    print(f"  Время DMA: {ms:.2f} мс")
    print(f"  Диапазон FPGA:  [{result.min()}, {result.max()}]")
    print(f"  Диапазон REF:   [{ref.min()}, {ref.max()}]")
    print(f"  Результат: {'PASS ✅' if match else 'FAIL ❌'}")

    if not match:
        diff = result.astype(np.int64) - ref.astype(np.int64)
        max_diff = np.max(np.abs(diff))
        n_err = np.sum(diff != 0)
        print(f"  Макс. расхождение: {max_diff}")
        print(f"  Ошибочных пикселей: {n_err} / {out_h*out_w}")

    print()
    return match


# ================================================================
#  Тест 4: Edge-detect kernel, VGA
# ================================================================
def test_edge_vga(dma, conv_ip):
    """Edge detection kernel, 640×480."""
    print("=" * 60)
    print("Тест 4: Edge-detect kernel, 640×480")
    print("=" * 60)

    W, H = 640, 480
    np.random.seed(77)
    img = np.random.randint(0, 256, (H, W), dtype=np.uint8)

    result, ms = run_convolution(dma, conv_ip, img, KERNEL_EDGE)
    ref = reference_correlate_fast(img, KERNEL_EDGE)

    match = np.array_equal(result, ref)
    out_h, out_w = result.shape
    pixels = H * W
    throughput = pixels / (ms / 1000.0) / 1e6 if ms > 0 else 0

    print(f"  Вход:        {H}×{W}")
    print(f"  Выход:       {out_h}×{out_w}")
    print(f"  Время DMA:   {ms:.2f} мс")
    print(f"  Пропускная:  {throughput:.1f} Мпикс/с")
    print(f"  Результат:   {'PASS ✅' if match else 'FAIL ❌'}")

    if not match:
        diff = result.astype(np.int64) - ref.astype(np.int64)
        max_diff = np.max(np.abs(diff))
        n_err = np.sum(diff != 0)
        print(f"  Макс. расхождение: {max_diff}")
        print(f"  Ошибочных пикселей: {n_err} / {out_h*out_w}")

    print()
    return match


# ================================================================
#  Тест 5: Gaussian blur (все положительные веса, большие суммы)
# ================================================================
def test_gaussian(dma, conv_ip):
    """Gaussian blur 5×5, 64×64. Веса все положительные."""
    print("=" * 60)
    print("Тест 5: Gaussian blur kernel, 64×64")
    print("=" * 60)

    W, H = 64, 64
    np.random.seed(99)
    img = np.random.randint(0, 256, (H, W), dtype=np.uint8)

    result, ms = run_convolution(dma, conv_ip, img, KERNEL_GAUSSIAN)
    ref = reference_correlate_fast(img, KERNEL_GAUSSIAN)

    match = np.array_equal(result, ref)
    out_h, out_w = result.shape

    print(f"  Вход:     {H}×{W}")
    print(f"  Выход:    {out_h}×{out_w}")
    print(f"  Время DMA: {ms:.2f} мс")
    print(f"  Диапазон FPGA:  [{result.min()}, {result.max()}]")
    print(f"  Диапазон REF:   [{ref.min()}, {ref.max()}]")
    print(f"  Сумма весов:    {KERNEL_GAUSSIAN.astype(int).sum()}")
    print(f"  Результат: {'PASS ✅' if match else 'FAIL ❌'}")

    if not match:
        diff = result.astype(np.int64) - ref.astype(np.int64)
        max_diff = np.max(np.abs(diff))
        n_err = np.sum(diff != 0)
        print(f"  Макс. расхождение: {max_diff}")
        print(f"  Ошибочных пикселей: {n_err} / {out_h*out_w}")

    print()
    return match


# ================================================================
#  Тест 6: HD 1280×720 — проверка производительности
# ================================================================
def test_hd_performance(dma, conv_ip):
    """Identity kernel, 1280×720 — замер пропускной способности."""
    print("=" * 60)
    print("Тест 6: Производительность, 1280×720 (Identity)")
    print("=" * 60)

    W, H = 1280, 720
    np.random.seed(2024)
    img = np.random.randint(0, 256, (H, W), dtype=np.uint8)

    # Прогрев
    _ = run_convolution(dma, conv_ip, img, KERNEL_IDENTITY)

    # Замер (среднее по 3 запускам)
    times = []
    for i in range(3):
        result, ms = run_convolution(dma, conv_ip, img, KERNEL_IDENTITY)
        times.append(ms)

    avg_ms = np.mean(times)
    pixels = H * W
    throughput = pixels / (avg_ms / 1000.0) / 1e6

    ref = reference_correlate_fast(img, KERNEL_IDENTITY)
    match = np.array_equal(result, ref)

    print(f"  Разрешение:     {H}×{W} = {pixels} пикс")
    print(f"  Среднее время:  {avg_ms:.2f} мс  (за {len(times)} запуска)")
    print(f"  Пропускная:     {throughput:.1f} Мпикс/с")
    print(f"  FPS (теор.):    {1000.0/avg_ms:.1f}")
    print(f"  Данные верны:   {'PASS ✅' if match else 'FAIL ❌'}")
    print()
    return match


# ================================================================
#  Точка входа
# ================================================================
def main():
    print("\n╔════════════════════════════════════════════════════════╗")
    print("║   Conv5x5 Accelerator — PYNQ Test Suite              ║")
    print("║   Output: raw int32 sum (no post-processing in HW)   ║")
    print("╚════════════════════════════════════════════════════════╝\n")

    ol, dma, conv_ip = load_overlay()

    results = {}
    results['1_identity_small'] = test_identity_small(dma, conv_ip)
    results['2_identity_vga']   = test_identity_vga(dma, conv_ip)
    results['3_log_kernel']     = test_log_kernel(dma, conv_ip)
    results['4_edge_vga']       = test_edge_vga(dma, conv_ip)
    results['5_gaussian']       = test_gaussian(dma, conv_ip)
    results['6_hd_perf']        = test_hd_performance(dma, conv_ip)

    # Итоговый отчёт
    print("=" * 60)
    print("ИТОГО:")
    print("=" * 60)
    all_pass = True
    for name, passed in results.items():
        status = "PASS ✅" if passed else "FAIL ❌"
        print(f"  {name}: {status}")
        if not passed:
            all_pass = False

    print()
    if all_pass:
        print("🎉 Все тесты пройдены!")
    else:
        print("⚠️  Есть ошибки — проверьте отчёт выше.")

    print()
    return all_pass


if __name__ == "__main__":
    main()
