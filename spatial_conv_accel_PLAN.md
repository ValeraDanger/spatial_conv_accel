# План реализации: Ускоритель свёртки 5×5 (Systolic Array) на Zynq-7010

> **Ссылка на ТЗ:** `spatial_conv_accel_TZ.md`
> **Целевая плата:** Zynq-7010 (XC7Z010CLG400-1, 80 DSP48E1, 60 BRAM36K, 17 600 LUT, 35 200 FF)
> **Среда:** Vivado HLS 2019.1 → Vivado 2019.1

---

## Чеклист (общий прогресс)

- [x] **Этап 1.** Создание HLS IP-ядра
- [x] **Этап 2.** C-Simulation (функциональная верификация)
- [x] **Этап 3.** HLS-синтез и анализ ресурсов
- [x] **Этап 4.** C/RTL Co-Simulation
- [x] **Этап 5.** Экспорт IP
- [ ] **Этап 6.** Создание Block Design в Vivado
- [ ] **Этап 7.** Синтез, имплементация, генерация битстрима
- [ ] **Этап 8.** Развёртывание на PYNQ: статический тест
- [ ] **Этап 9.** Тест на реальном изображении (OpenCV)
- [ ] **Этап 10.** Тест на видеопотоке (webcam / файл)
- [ ] **Этап 11.** Бенчмарк: FPS, латентность, Memory Bound анализ

---

## Этап 1. Создание HLS IP-ядра

### Чеклист

- [x] 1.1. Создать проект Vivado HLS
- [x] 1.2. Написать заголовочный файл `conv5x5.h`
- [x] 1.3. Написать HLS top-level функцию `conv5x5_accel.cpp`
- [x] 1.4. Написать testbench `conv5x5_tb.cpp`

### 1.1. Создание проекта Vivado HLS

```
Vivado HLS → Create New Project
  Project Name: spatial_conv_accel
  Top Function: conv5x5_accel
  Clock Period: 10 ns (100 МГц) или 6.67 ns (150 МГц)
  Part: xc7z010clg400-1 (Zynq-7010)
```

### 1.2. Заголовочный файл `conv5x5.h`

Содержит:
- Константы: `MAX_WIDTH = 1920`, `MAX_HEIGHT = 1080`, `K = 5`, `R = 2`
- Typedef: `typedef ap_int<8> pixel_t;`, `typedef ap_int<8> weight_t;`, `typedef ap_int<32> acc_t;`
- Struct для AXI-Stream слова: `struct axis_word { ap_uint<8> data; ap_uint<1> last; ap_uint<1> user; };`
- Прототип top-функции

### 1.3. Top-level функция `conv5x5_accel.cpp`

**Интерфейсные прагмы:**

```cpp
#pragma HLS INTERFACE axis port=stream_in
#pragma HLS INTERFACE axis port=stream_out
#pragma HLS INTERFACE s_axilite port=width      bundle=ctrl
#pragma HLS INTERFACE s_axilite port=height     bundle=ctrl
#pragma HLS INTERFACE s_axilite port=weights    bundle=ctrl
#pragma HLS INTERFACE s_axilite port=output_mode bundle=ctrl
#pragma HLS INTERFACE s_axilite port=output_shift bundle=ctrl
#pragma HLS INTERFACE s_axilite port=return     bundle=ctrl
```

**Алгоритм (псевдокод):**

```
1. Объявить Line Buffer:  pixel_t linebuf[4][MAX_WIDTH]  (4 BRAM-массива)
    #pragma HLS ARRAY_PARTITION variable=linebuf complete dim=1
    #pragma HLS RESOURCE variable=linebuf core=RAM_2P_BRAM

2. Объявить массив весов:  weight_t w[5][5]
    #pragma HLS ARRAY_PARTITION variable=w complete dim=0

3. Объявить аккумуляторы систолического массива: acc_t acc[5][5]
    #pragma HLS ARRAY_PARTITION variable=acc complete dim=0

4. Внешний цикл: for (pix = 0; pix < width * height; pix++)
    #pragma HLS PIPELINE II=1

    4a. Считать 1 пиксель из stream_in → cur_pixel
    4b. Вычислить row, col по pix
    4c. Извлечь 5 пикселей из Line Buffer: row_pix[0..3] = linebuf[0..3][col], row_pix[4] = cur_pixel
    4d. Записать cur_pixel в linebuf[wr_row][col]  (циклическая запись)
    4e. Sistolic compute:
        for i = 0..4:  // строки ядра (UNROLL)
            for j = 4..0 (shift right):  // отводы FIR (UNROLL)
                acc[i][j] = (j > 0 ? acc[i][j-1] : 0) + row_pix[i] * w[i][j]
    4f. Финальный сумматор: result = acc[0][4] + acc[1][4] + acc[2][4] + acc[3][4] + acc[4][4]
        (3-уровневое дерево с регистрами)
    4g. Постобработка result по output_mode → out_pixel
    4h. Формирование valid_out через shift-register задержки (7 тактов)
    4i. Если valid_out: записать out_pixel в stream_out с корректными tlast, tuser
```

### 1.4. Testbench `conv5x5_tb.cpp`

- Эталонная функция `conv2d_reference()` — простая двойная петля свёртки
- Тестовые случаи:
  1. Матрица-градиент 32×32, единичное ядро (identity → центральный вес 1, остальные 0)
  2. Матрица-градиент 64×64, LoG-ядро (знаковые веса)
  3. Full HD 1920×1080, Гаусс-ядро (smoke test на размер)
- Сравнение: bit-exact match выходного изображения с эталоном
- `return 0` при совпадении, `return 1` при ошибке

---

## Этап 2. C-Simulation

### Чеклист

- [ ] 2.1. Запуск C-Simulation в Vivado HLS
- [ ] 2.2. Прохождение теста identity-ядра (32×32)
- [ ] 2.3. Прохождение теста LoG-ядра (64×64)
- [ ] 2.4. Прохождение smoke-теста Full HD

**Команда:** `Project → Run C Simulation` или из tcl: `csim_design`

**Критерий прохождения:** Все тесты возвращают 0 (bit-exact match).

---

## Этап 3. HLS-синтез и анализ ресурсов

### Чеклист

- [ ] 3.1. Запустить синтез: `csynth_design`
- [ ] 3.2. Проверить II = 1 в отчёте
- [ ] 3.3. Проверить утилизацию DSP = 25
- [ ] 3.4. Проверить BRAM ≤ 4
- [ ] 3.5. Проверить Estimated Clock Period < target
- [ ] 3.6. При необходимости — итерация оптимизации прагм

**Целевые метрики:**

| Метрика          | Ожидание    |
|------------------|-------------|
| II               | 1           |
| DSP48E1          | 25          |
| BRAM             | 2–4         |
| Estimated Fmax   | ≥ 100 МГц  |
| Pipeline Latency | 7–10 тактов |

---

## Этап 4. C/RTL Co-Simulation

### Чеклист

- [ ] 4.1. Запустить Co-Simulation: `cosim_design -rtl verilog`
- [ ] 4.2. Убедиться: testbench проходит (return 0)
- [ ] 4.3. Открыть waveform, проверить `tready`/`tvalid` на AXI-Stream
- [ ] 4.4. Убедиться в отсутствии stall'ов внутри строки

---

## Этап 5. Экспорт IP

### Чеклист

- [ ] 5.1. Экспортировать IP: `export_design -format ip_catalog -display_name "Conv5x5 Systolic" -vendor user.org -version 1.0`
- [ ] 5.2. Проверить создание ZIP-архива IP в `solution1/impl/ip/`
- [ ] 5.3. Добавить путь к IP в Vivado IP Repository

---

## Этап 6. Создание Block Design в Vivado

### Чеклист

- [ ] 6.1. Создать проект Vivado
- [ ] 6.2. Добавить IP Repository
- [ ] 6.3. Создать Block Design
- [ ] 6.4. Добавить и настроить ZYNQ PS
- [ ] 6.5. Добавить Conv5x5 IP
- [ ] 6.6. Добавить и настроить AXI DMA
- [ ] 6.7. Добавить AXI Interconnect / SmartConnect
- [ ] 6.8. Подключить все интерфейсы
- [ ] 6.9. Добавить Concat для прерываний
- [ ] 6.10. Запустить Validate Design (без ошибок)
- [ ] 6.11. Create HDL Wrapper

### 6.1. Создание проекта Vivado

```
Vivado → Create New Project
  Project Name: conv5x5_system
  Project Type: RTL Project
  Part: xc7z010clg400-1
```

### 6.2. Добавить IP Repository

```
Settings → IP → Repository → Add:
  путь: <path_to_hls_project>/solution1/impl/ip
```

### 6.3–6.11. Подробное описание Block Design

#### Схема Block Design

```
┌──────────────┐
│  ZYNQ7 PS    │
│              │
│ M_AXI_GP0 ──┼──→ AXI Interconnect ──→ AXI DMA (S_AXI_LITE)
│              │                    ──→ Conv5x5  (S_AXI_LITE / ctrl)
│              │
│ S_AXI_HP0 ←─┼──← AXI SmartConnect ←── AXI DMA (M_AXI_MM2S)
│              │                     ←── AXI DMA (M_AXI_S2MM)
│              │
│ IRQ_F2P   ←─┼──← Concat (mm2s_introut, s2mm_introut)
│              │
│ FCLK_CLK0 ──┼──→ (100 МГц → все блоки)
│ FCLK_RESET ─┼──→ Proc Sys Reset → peripheral_aresetn
└──────────────┘

AXI DMA:
  M_AXIS_MM2S ──→ Conv5x5 (stream_in)
  Conv5x5 (stream_out) ──→ S_AXIS_S2MM
```

#### Блок: ZYNQ7 Processing System

Двойной клик → параметры:

| Параметр | Значение |
|----------|----------|
| **Clock Configuration → PL Fabric Clocks → FCLK_CLK0** | 100 МГц |
| **PS-PL Configuration → HP Slave AXI Interface → S AXI HP0** | Enabled |
| **PS-PL Configuration → GP Master AXI Interface → M AXI GP0** | Enabled |
| **PS-PL Configuration → GP Master AXI Interface → M AXI GP1** | Enabled |
| **Interrupts → Fabric Interrupts → PL-PS → IRQ_F2P** | Enabled |

DDR и MIO настраиваются вручную под конкретную плату:

| Параметр | Значение |
|----------|----------|
| DDR → Memory Part | MT41K256M16 RE-125 |
| DDR → Bus Width | 16 bit |
| MIO → UART1 | MIO 48..49 |
| MIO → SD0 | MIO 40..45 |
| MIO → Ethernet0 | MIO 16..27 |

#### Блок: AXI DMA

Добавить: `Add IP → AXI Direct Memory Access`

Двойной клик → параметры:

| Параметр | Значение |
|----------|----------|
| **Enable Scatter Gather Engine** | **Unchecked** (Simple DMA mode) |
| **Width of Buffer Length Register** | 26 (макс. трансфер до 64 МБ) |
| **Memory Map Data Width** | 32 |
| **Stream Data Width** | 8 |
| **Max Burst Size** | 256 |
| **Enable Read Channel (MM2S)** | Checked |
| **Enable Write Channel (S2MM)** | Checked |
| **Allow Unaligned Transfers** | Unchecked |

#### Блок: Conv5x5 Systolic (наш HLS IP)

Добавить: `Add IP → Conv5x5 Systolic`

Параметры задаются через AXI-Lite в runtime. HDL-параметров для настройки нет.

Порты IP:

| Порт | Тип | Подключение |
|------|-----|-------------|
| `stream_in` | AXI4-Stream Slave (8 бит) | ← DMA `M_AXIS_MM2S` |
| `stream_out` | AXI4-Stream Master (8 бит) | → DMA `S_AXIS_S2MM` |
| `s_axi_ctrl` | AXI4-Lite Slave | ← PS `M_AXI_GP1` (напрямую или через Interconnect) |
| `ap_clk` | Clock | ← FCLK_CLK0 |
| `ap_rst_n` | Reset | ← Proc Sys Reset `peripheral_aresetn` |

#### Блок: AXI Interconnect (для AXI-Lite)

Добавить: `Add IP → AXI Interconnect`

| Параметр | Значение |
|----------|----------|
| Number of Master Interfaces | 2 |
| Master 0 → DMA S_AXI_LITE | |
| Master 1 → Conv5x5 s_axi_ctrl | |

Или использовать Run Connection Automation, Vivado создаст его автоматически.

#### Блок: AXI SmartConnect (для HP порта)

Добавить: `Add IP → AXI SmartConnect`

| Параметр | Значение |
|----------|----------|
| Number of Slave Interfaces | 2 |
| Slave 0 ← DMA M_AXI_MM2S | |
| Slave 1 ← DMA M_AXI_S2MM | |
| Master → PS S_AXI_HP0 | |

#### Блок: Concat (для прерываний)

Добавить: `Add IP → Concat`

| Параметр | Значение |
|----------|----------|
| Number of Ports | 2 |
| In0 ← DMA mm2s_introut | |
| In1 ← DMA s2mm_introut | |
| dout → PS IRQ_F2P[1:0] | |

#### Блок: Processor System Reset

Добавить: `Add IP → Processor System Reset`

| Порт | Подключение |
|------|-------------|
| `slowest_sync_clk` | ← FCLK_CLK0 |
| `ext_reset_in` | ← PS `FCLK_RESET0_N` |
| `peripheral_aresetn` | → все `_aresetn` входы |

#### Финальная валидация

1. **Run Connection Automation** (при необходимости — для оставшихся подключений).
2. Проверить адресное пространство: `Address Editor` — убедиться что DMA и Conv5x5 имеют назначенные адреса.
   - DMA (на GP0): `0x4040_0000`
   - Conv5x5 ctrl (на GP1): `0x8000_0000` (ОБЯЗАТЕЛЬНО изменить с 0x43C0_0000)
   - HP0/HP1: `0x0000_0000 – 0x1FFF_FFFF` (512 MB DDR)
3. **Tools → Validate Design** (Ctrl+F5) — ожидаем 0 Critical Warnings, 0 Errors.
4. **Create HDL Wrapper:** ПКМ на design → Create HDL Wrapper → Let Vivado manage.

---

## Этап 7. Синтез, имплементация, генерация битстрима

### Чеклист

- [x] 7.1. Run Synthesis (Ctrl+Shift+S)
- [ ] 7.2. Проверить Timing: WNS ≥ 0 (no timing violations)
- [ ] 7.3. Run Implementation
- [ ] 7.4. Проверить Post-Implementation Timing: WNS ≥ 0
- [ ] 7.5. Проверить утилизацию ресурсов (Utilization Report)
- [ ] 7.6. Generate Bitstream
- [ ] 7.7. Export Hardware: `File → Export → Export Hardware → Include Bitstream` → `.xsa` файл
- [ ] 7.8. Скопировать `.bit` + `.hwh` файлы для PYNQ

**Файлы для PYNQ:**
```
conv5x5_system.bit     — в каталоге: <project>.runs/impl_1/
conv5x5_system.hwh     — в каталоге: <project>.gen/sources_1/bd/<design>/hw_handoff/
```

Оба файла переименовать одинаково (например `conv5x5_overlay.bit` и `conv5x5_overlay.hwh`) и скопировать на PYNQ.

---

## Этап 8. Развёртывание на PYNQ: статический тест

### Чеклист

- [ ] 8.1. Загрузить `.bit` + `.hwh` на PYNQ (через Jupyter upload или scp)
- [ ] 8.2. Написать и запустить Jupyter Notebook: тест на матрице-градиенте
- [ ] 8.3. Сравнить результат с NumPy-эталоном (scipy.signal.convolve2d)
- [ ] 8.4. Тест с LoG-ядром (знаковые веса)

### Код PYNQ (Python): базовый драйвер

```python
from pynq import Overlay, allocate
import numpy as np

# --- Загрузка оверлея ---
ol = Overlay('conv5x5_overlay.bit')
dma = ol.axi_dma_0
conv_ip = ol.conv5x5_accel_0  # имя IP из block design

# --- Параметры ---
WIDTH  = 64
HEIGHT = 64
OUT_W  = WIDTH - 4   # VALID mode
OUT_H  = HEIGHT - 4

# --- Настройка IP через AXI-Lite ---
# Адреса регистров из xconv5x5_accel_hw.h:
#   0x10 = width, 0x18 = height, 0x80..0xE0 = kernel[0..24]
conv_ip.write(0x10, WIDTH)          # image_width
conv_ip.write(0x18, HEIGHT)         # image_height
# Постобработки нет — выход = raw int32 сумма

# Запись весов (25 × int8, упакованных в 32-bit слова)
# Пример: identity kernel (центральный = 1, остальные = 0)
kernel = np.zeros((5, 5), dtype=np.int8)
kernel[2, 2] = 1
weights_flat = kernel.flatten()

WEIGHTS_BASE = 0x80  # начальный адрес весов (из xconv5x5_accel_hw.h)
for i in range(25):
    conv_ip.write(WEIGHTS_BASE + i * 4, int(weights_flat[i]) & 0xFF)

# --- Подготовка данных ---
input_img = np.random.randint(0, 256, (HEIGHT, WIDTH), dtype=np.uint8)
input_buf  = allocate(shape=(HEIGHT * WIDTH,), dtype=np.uint8)
output_buf = allocate(shape=(OUT_H * OUT_W,), dtype=np.int32)  # 32-bit raw sum

input_buf[:] = input_img.flatten()

# --- Запуск IP (ap_start) ---
conv_ip.write(0x00, 0x01)  # ap_ctrl = ap_start

# --- Запуск DMA ---
dma.sendchannel.transfer(input_buf)
dma.recvchannel.transfer(output_buf)
dma.sendchannel.wait()
dma.recvchannel.wait()

# --- Проверка ---
result = output_buf.reshape((OUT_H, OUT_W))  # int32
from scipy.signal import correlate2d
expected = correlate2d(input_img.astype(np.int32), kernel.astype(np.int32), mode='valid')

if np.array_equal(result, expected):
    print("✅ PASS: результат совпадает с эталоном")
else:
    diff = np.sum(result != expected)
    print(f"❌ FAIL: {diff} пикселей не совпадают из {OUT_H * OUT_W}")

# --- Освобождение ---
del input_buf, output_buf
```

> **Регистры** (из `xconv5x5_accel_hw.h`):
> `0x00` AP_CTRL, `0x10` width, `0x18` height, `0x80`..`0xE0` kernel[0..24].
> Постобработки в HW нет — выход = raw int32 сумма (correlation, ядро НЕ отражается).

---

## Этап 9. Тест на реальном изображении (OpenCV)

### Чеклист

- [ ] 9.1. Загрузить тестовое изображение (Lena, cameraman и т.д.)
- [ ] 9.2. Применить LoG-фильтр через FPGA
- [ ] 9.3. Визуально сравнить результат с OpenCV `cv2.filter2D()`
- [ ] 9.4. Вычислить PSNR / MSE

### Код: обработка реального изображения

```python
import cv2
import numpy as np
from pynq import Overlay, allocate

ol = Overlay('conv5x5_overlay.bit')
dma = ol.axi_dma_0
conv_ip = ol.conv5x5_accel_0

# --- Загрузка изображения ---
img_bgr = cv2.imread('/home/xilinx/test_images/lena.png')
img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
HEIGHT, WIDTH = img_gray.shape

OUT_W = WIDTH - 4
OUT_H = HEIGHT - 4

# --- LoG-ядро 5×5 ---
log_kernel = np.array([
    [ 0,  0, -1,  0,  0],
    [ 0, -1, -2, -1,  0],
    [-1, -2, 16, -2, -1],
    [ 0, -1, -2, -1,  0],
    [ 0,  0, -1,  0,  0]
], dtype=np.int8)

# --- Настройка IP ---
conv_ip.write(0x10, WIDTH)
conv_ip.write(0x18, HEIGHT)

WEIGHTS_BASE = 0x80
for i in range(25):
    conv_ip.write(WEIGHTS_BASE + i * 4, int(log_kernel.flatten()[i]) & 0xFF)

# --- DMA трансфер ---
input_buf  = allocate(shape=(HEIGHT * WIDTH,), dtype=np.uint8)
output_buf = allocate(shape=(OUT_H * OUT_W,),  dtype=np.int32)  # 32-bit raw sum
input_buf[:] = img_gray.flatten()

conv_ip.write(0x00, 0x01)
dma.sendchannel.transfer(input_buf)
dma.recvchannel.transfer(output_buf)
dma.sendchannel.wait()
dma.recvchannel.wait()

result_fpga = output_buf.reshape((OUT_H, OUT_W))  # int32 raw sum

# --- Эталон (correlation, ядро НЕ отражается) ---
from scipy.signal import correlate2d
result_ref = correlate2d(img_gray.astype(np.int32), log_kernel.astype(np.int32), mode='valid')

# --- Точное сравнение (int32 vs int32) ---
match = np.array_equal(result_fpga, result_ref)
print(f"Exact match: {match}")

# --- Постобработка для визуализации (Python-сторона) ---
result_vis = np.clip(np.abs(result_fpga), 0, 255).astype(np.uint8)
result_cv  = np.clip(np.abs(result_ref),  0, 255).astype(np.uint8)

# --- Визуализация ---
import matplotlib.pyplot as plt
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
axes[0].imshow(img_gray, cmap='gray'); axes[0].set_title('Original')
axes[1].imshow(result_vis, cmap='gray'); axes[1].set_title('FPGA LoG (abs+clamp)')
axes[2].imshow(result_cv, cmap='gray'); axes[2].set_title('Reference LoG (abs+clamp)')
plt.tight_layout(); plt.show()

del input_buf, output_buf
```

---

## Этап 10. Тест на видеопотоке

### Чеклист

- [ ] 10.1. Подключить USB-камеру к PYNQ или подготовить видеофайл
- [ ] 10.2. Реализовать цикл покадровой обработки
- [ ] 10.3. Измерить FPS
- [ ] 10.4. Визуализировать обработанное видео в реальном времени

### Код: обработка видео через FPGA

```python
import cv2
import numpy as np
import time
from pynq import Overlay, allocate

ol = Overlay('conv5x5_overlay.bit')
dma = ol.axi_dma_0
conv_ip = ol.conv5x5_accel_0

# --- Параметры ---
WIDTH  = 640
HEIGHT = 480
OUT_W  = WIDTH - 4
OUT_H  = HEIGHT - 4

# --- Настройка IP ---
conv_ip.write(0x10, WIDTH)
conv_ip.write(0x18, HEIGHT)

# Gaussian blur kernel
gauss_kernel = np.array([
    [1,  4,  7,  4, 1],
    [4, 16, 26, 16, 4],
    [7, 26, 41, 26, 7],
    [4, 16, 26, 16, 4],
    [1,  4,  7,  4, 1]
], dtype=np.int8)

WEIGHTS_BASE = 0x80
for i in range(25):
    conv_ip.write(WEIGHTS_BASE + i * 4, int(gauss_kernel.flatten()[i]) & 0xFF)

# Постобработка в Python: raw_sum // 273 (сумма весов)

# --- Буферы ---
input_buf  = allocate(shape=(HEIGHT * WIDTH,), dtype=np.uint8)
output_buf = allocate(shape=(OUT_H * OUT_W,),  dtype=np.int32)  # 32-bit raw sum

# --- Источник видео ---
# Вариант 1: USB камера
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)

# Вариант 2: видеофайл
# cap = cv2.VideoCapture('/home/xilinx/test_video.mp4')

NUM_FRAMES = 100
fps_list = []

for frame_idx in range(NUM_FRAMES):
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    # Обрезаем/ресайзим до нужного размера при необходимости
    gray = cv2.resize(gray, (WIDTH, HEIGHT))

    input_buf[:] = gray.flatten()

    t0 = time.time()

    # Запуск ядра
    conv_ip.write(0x00, 0x01)

    # DMA
    dma.sendchannel.transfer(input_buf)
    dma.recvchannel.transfer(output_buf)
    dma.sendchannel.wait()
    dma.recvchannel.wait()

    t1 = time.time()
    fps = 1.0 / (t1 - t0) if (t1 - t0) > 0 else 0
    fps_list.append(fps)

    # Опционально: собрать кадр для отображения
    # result = output_buf.reshape((OUT_H, OUT_W))

cap.release()

print(f"Средний FPS: {np.mean(fps_list):.1f}")
print(f"Мин/Макс FPS: {np.min(fps_list):.1f} / {np.max(fps_list):.1f}")
print(f"Обработано кадров: {len(fps_list)}")

del input_buf, output_buf
```

---

## Этап 11. Бенчмарк и анализ

### Чеклист

- [ ] 11.1. Измерить FPS для разных разрешений (320×240, 640×480, 1280×720, 1920×1080)
- [ ] 11.2. Сравнить с программной реализацией на ARM (scipy / OpenCV)
- [ ] 11.3. Оценить Memory Bound: время DMA vs время вычисления
- [ ] 11.4. Задокументировать результаты

### Таблица бенчмарка (заполняется по результатам)

| Разрешение | Пикселей | FPGA DMA+Compute (мс) | ARM-only (мс) | Ускорение |
|------------|----------|----------------------|----------------|-----------|
| 320×240    | 76 800   | —                    | —              | —         |
| 640×480    | 307 200  | —                    | —              | —         |
| 1280×720   | 921 600  | —                    | —              | —         |
| 1920×1080  | 2 073 600| —                    | —              | —         |

### Теоретическая оценка

**Чистое время вычисления FPGA (100 МГц, II=1):**
$T_{compute} = \frac{W \times H}{100 \times 10^6} = \frac{1920 \times 1080}{10^8} = 20.7$ мс → **48 FPS**

**Пропускная способность HP порта (теория):**
HP0 @ 100 МГц, 64-bit = 800 МБ/с. Для Full HD Grayscale: 2 МБ вход + 2 МБ выход = 4 МБ.
$T_{DMA} \approx \frac{4 \text{ МБ}}{800 \text{ МБ/с}} = 5$ мс.

**Итого (с учётом DMA overhead):** ~25–30 мс → **33–40 FPS** для Full HD.

---

## Возможные проблемы и решения

| Проблема | Симптом | Решение |
|----------|---------|---------|
| II > 1 | Синтез показывает II=2+ | Проверить зависимости в цикле, добавить `#pragma HLS DEPENDENCE` |
| DSP > 25 | Перерасход DSP | Проверить что аккумуляторы не дублируются; использовать `ap_int` вместо `int` |
| Timing violation | WNS < 0 | Снизить частоту до 100 МГц; добавить pipeline-регистры |
| DMA зависает | `wait()` не возвращается | Проверить `tlast` генерацию; проверить размер трансфера |
| Неверный результат | Mismatch с эталоном | Проверить порядок весов (row-major); проверить знаковость типов |
| BRAM overflow | Не хватает BRAM для линейного буфера | Уменьшить MAX_WIDTH или использовать `#pragma HLS RESOURCE core=RAM_S2P_LUTRAM` для малых буферов |

---

## Структура файлов проекта

```
spatial_conv_accel/
├── spatial_conv_accel_TZ.md          # Техническое задание
├── spatial_conv_accel_PLAN.md        # Этот план реализации
│
├── hls/                              # Vivado HLS проект
│   ├── src/
│   │   ├── conv5x5.h                # Типы, константы, прототипы
│   │   └── conv5x5_accel.cpp        # Top-level HLS функция
│   ├── tb/
│   │   └── conv5x5_tb.cpp           # Testbench
│   └── solution1/
│       └── script.tcl               # TCL-скрипт синтеза
│
├── vivado/                           # Vivado проект
│   └── conv5x5_system/
│       ├── conv5x5_system.xpr
│       └── conv5x5_system.srcs/
│           └── sources_1/bd/         # Block Design
│
├── pynq/                             # Файлы для PYNQ
│   ├── conv5x5_overlay.bit
│   ├── conv5x5_overlay.hwh
│   ├── 01_static_test.ipynb          # Этап 8
│   ├── 02_image_test.ipynb           # Этап 9
│   ├── 03_video_test.ipynb           # Этап 10
│   └── 04_benchmark.ipynb            # Этап 11
│
└── docs/
    └── results/                      # Скриншоты, waveform, отчёты
```

