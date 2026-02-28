"""
conv5x5_image_filters.py  –  Применение различных фильтров 5x5 к изображению на FPGA
====================================================================================

Скрипт загружает изображение, применяет к нему набор различных 5x5 ядер
с помощью аппаратного ускорителя на FPGA, выполняет постобработку (нормализацию/клиппинг)
и сохраняет результаты в виде отдельных файлов, а также создает сводный коллаж.

Использование:
  python3 conv5x5_image_filters.py <путь_к_изображению>
"""

import sys
import os
import time
import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Отключаем GUI-бэкенд для работы без X-сервера
import matplotlib.pyplot as plt
from pynq import Overlay, allocate

# ================================================================
#  Конфигурация
# ================================================================
OVERLAY_NAME = "spatial_conv_accel_1.bit"

REG_AP_CTRL     = 0x00
REG_WIDTH       = 0x10
REG_HEIGHT      = 0x18
REG_KERNEL_BASE = 0x80

KERNEL_SIZE = 5
KERNEL_LEN  = 25
PAD         = 4

# ================================================================
#  Библиотека ядер 5x5
# ================================================================
KERNELS = {
    "1_Original": None,  # Специальный случай для вывода оригинала

    "2_Gaussian_Blur": {
        "kernel": np.array([
            [1,  4,  7,  4, 1],
            [4, 16, 26, 16, 4],
            [7, 26, 41, 26, 7],
            [4, 16, 26, 16, 4],
            [1,  4,  7,  4, 1]
        ], dtype=np.int8),
        "postprocess": "shift",
        "shift_val": 273,  # Сумма всех весов
        "desc": "Размытие по Гауссу (сглаживание шума)"
    },

    "3_Sharpen": {
        "kernel": np.array([
            [-1, -1, -1, -1, -1],
            [-1,  2,  2,  2, -1],
            [-1,  2,  8,  2, -1],
            [-1,  2,  2,  2, -1],
            [-1, -1, -1, -1, -1]
        ], dtype=np.int8),
        "postprocess": "shift",
        "shift_val": 8, # Сумма весов = 8
        "desc": "Повышение резкости (усиление границ)"
    },

    "4_Edge_Detect": {
        "kernel": np.array([
            [-1, -1, -1, -1, -1],
            [-1, -1, -1, -1, -1],
            [-1, -1, 24, -1, -1],
            [-1, -1, -1, -1, -1],
            [-1, -1, -1, -1, -1]
        ], dtype=np.int8),
        "postprocess": "abs_clamp",
        "desc": "Выделение всех контуров (ненаправленное)"
    },

    "5_Sobel_X": {
        "kernel": np.array([
            [-1, -2,  0,  2,  1],
            [-2, -3,  0,  3,  2],
            [-3, -5,  0,  5,  3],
            [-2, -3,  0,  3,  2],
            [-1, -2,  0,  2,  1]
        ], dtype=np.int8),
        "postprocess": "abs_norm",
        "desc": "Оператор Собеля (вертикальные границы)"
    },

    "6_Sobel_Y": {
        "kernel": np.array([
            [-1, -2, -3, -2, -1],
            [-2, -3, -5, -3, -2],
            [ 0,  0,  0,  0,  0],
            [ 2,  3,  5,  3,  2],
            [ 1,  2,  3,  2,  1]
        ], dtype=np.int8),
        "postprocess": "abs_norm",
        "desc": "Оператор Собеля (горизонтальные границы)"
    },

    "7_LoG": {
        "kernel": np.array([
            [ 0,  0, -1,  0,  0],
            [ 0, -1, -2, -1,  0],
            [-1, -2, 16, -2, -1],
            [ 0, -1, -2, -1,  0],
            [ 0,  0, -1,  0,  0]
        ], dtype=np.int8),
        "postprocess": "abs_clamp",
        "desc": "Лапласиан Гауссиана (LoG, поиск пятен/контуров)"
    },

    "8_Emboss": {
        "kernel": np.array([
            [-2, -1,  0,  0,  0],
            [-1, -1,  1,  0,  0],
            [ 0,  1,  2,  1,  0],
            [ 0,  0,  1, -1, -1],
            [ 0,  0,  0, -1, -2]
        ], dtype=np.int8),
        "postprocess": "offset",
        "offset_val": 128,
        "desc": "Тиснение (Emboss, эффект рельефа)"
    },
    
    "9_Motion_Blur": {
        "kernel": np.array([
            [ 1,  0,  0,  0,  0],
            [ 0,  1,  0,  0,  0],
            [ 0,  0,  1,  0,  0],
            [ 0,  0,  0,  1,  0],
            [ 0,  0,  0,  0,  1]
        ], dtype=np.int8),
        "postprocess": "shift",
        "shift_val": 5,
        "desc": "Размытие в движении (диагональное)"
    }
}

# ================================================================
#  FPGA Helpers
# ================================================================
def write_kernel(conv_ip, kernel_2d):
    flat = kernel_2d.flatten().astype(np.int8)
    for i in range(KERNEL_LEN):
        conv_ip.write(REG_KERNEL_BASE + i * 4, int(flat[i]) & 0xFF)

def configure_ip(conv_ip, w, h, kernel_2d):
    conv_ip.write(REG_WIDTH, w)
    conv_ip.write(REG_HEIGHT, h)
    write_kernel(conv_ip, kernel_2d)

def run_fpga_filter(dma, conv_ip, img_gray, kernel_info):
    """Запускает фильтр на FPGA и возвращает сырой int32 результат."""
    h, w = img_gray.shape
    out_h = h - PAD
    out_w = w - PAD

    configure_ip(conv_ip, w, h, kernel_info["kernel"])

    in_buf  = allocate(shape=(h * w,), dtype=np.uint8)
    out_buf = allocate(shape=(out_h * out_w,), dtype=np.int32)

    in_buf[:] = img_gray.flatten()
    out_buf[:] = 0

    conv_ip.write(REG_AP_CTRL, 0x01)
    
    t0 = time.time()
    dma.sendchannel.transfer(in_buf)
    dma.recvchannel.transfer(out_buf)
    dma.sendchannel.wait()
    dma.recvchannel.wait()
    t1 = time.time()

    result_raw = np.array(out_buf).reshape((out_h, out_w))
    del in_buf, out_buf

    return result_raw, (t1 - t0) * 1000.0

# ================================================================
#  Постобработка (CPU)
# ================================================================
def apply_postprocess(raw_int32, kernel_info):
    """Применяет программную постобработку к сырому int32 выходу FPGA."""
    mode = kernel_info["postprocess"]
    arr = raw_int32.astype(np.float32)

    if mode == "shift":
        # Деление на сумму весов (нормализация яркости)
        val = kernel_info.get("shift_val", 1)
        arr = arr / val
        arr = np.clip(arr, 0, 255)
        
    elif mode == "abs_clamp":
        # Модуль и обрезка (для контуров)
        arr = np.abs(arr)
        arr = np.clip(arr, 0, 255)
        
    elif mode == "abs_norm":
        # Модуль и растяжение на весь диапазон 0-255 (для Собеля)
        arr = np.abs(arr)
        mx = np.max(arr)
        if mx > 0:
            arr = (arr / mx) * 255.0
            
    elif mode == "offset":
        # Смещение к серому (для Emboss)
        offset = kernel_info.get("offset_val", 128)
        arr = arr + offset
        arr = np.clip(arr, 0, 255)
        
    else:
        arr = np.clip(arr, 0, 255)

    return arr.astype(np.uint8)

# ================================================================
#  Main
# ================================================================
def main():
    if os.geteuid() != 0:
        print("Ошибка: Для работы с PYNQ (доступ к памяти и регистрам) требуются права root.")
        print("Пожалуйста, запустите скрипт через sudo:")
        print("  sudo python3 conv5x5_image_filters.py <путь_к_изображению>")
        sys.exit(1)

    if len(sys.argv) < 2:
        print("Использование: sudo python3 conv5x5_image_filters.py <путь_к_изображению>")
        sys.exit(1)

    img_path = sys.argv[1]
    if not os.path.exists(img_path):
        print(f"Ошибка: Файл '{img_path}' не найден.")
        sys.exit(1)

    print(f"Загрузка изображения: {img_path}")
    img_bgr = cv2.imread(img_path)
    if img_bgr is None:
        print("Ошибка: Не удалось прочитать изображение.")
        sys.exit(1)

    img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    h, w = img_gray.shape
    print(f"Разрешение: {w}x{h}")

    # Проверка размеров
    if w < KERNEL_SIZE or h < KERNEL_SIZE:
        print(f"Ошибка: Изображение слишком маленькое (минимум {KERNEL_SIZE}x{KERNEL_SIZE}).")
        sys.exit(1)

    # Загрузка оверлея
    print(f"\nЗагрузка оверлея: {OVERLAY_NAME} ...")
    ol = Overlay(OVERLAY_NAME)
    dma = ol.axi_dma_0
    conv_ip = ol.conv5x5_accel_1
    print("Оверлей загружен.\n")

    # Создаем папку для результатов
    out_dir = "filter_results"
    os.makedirs(out_dir, exist_ok=True)

    results_dict = {}
    
    # Сохраняем оригинал (обрезанный под VALID mode для честного сравнения)
    valid_orig = img_gray[PAD//2 : h - PAD//2, PAD//2 : w - PAD//2]
    results_dict["1_Original"] = valid_orig
    cv2.imwrite(os.path.join(out_dir, "1_Original.png"), valid_orig)

    print("Начинаем обработку фильтрами на FPGA...\n")

    # Применяем все фильтры
    for name, info in sorted(KERNELS.items()):
        if info is None:
            continue # Пропускаем оригинал
            
        print(f"[{name}] - {info['desc']}")
        
        # 1. Аппаратная свертка
        raw_res, ms = run_fpga_filter(dma, conv_ip, img_gray, info)
        
        # 2. Программная постобработка
        final_img = apply_postprocess(raw_res, info)
        
        results_dict[name] = final_img
        
        # Сохранение
        out_path = os.path.join(out_dir, f"{name}.png")
        cv2.imwrite(out_path, final_img)
        
        print(f"  -> Время FPGA+DMA: {ms:.2f} мс")
        print(f"  -> Сохранено: {out_path}\n")

    # ================================================================
    #  Создание сводного коллажа (Matplotlib)
    # ================================================================
    print("Создание сводного коллажа...")
    
    num_filters = len(results_dict)
    cols = 3
    rows = (num_filters + cols - 1) // cols
    
    fig, axes = plt.subplots(rows, cols, figsize=(15, 5 * rows))
    axes = axes.flatten()
    
    for i, (name, img) in enumerate(sorted(results_dict.items())):
        ax = axes[i]
        ax.imshow(img, cmap='gray')
        
        # Формируем красивый заголовок
        title = name.split('_', 1)[1].replace('_', ' ')
        if name in KERNELS and KERNELS[name] is not None:
            title += f"\n({KERNELS[name]['desc']})"
            
        ax.set_title(title, fontsize=12)
        ax.axis('off')
        
    # Скрываем пустые оси, если фильтров не кратно 3
    for i in range(num_filters, len(axes)):
        axes[i].axis('off')
        
    plt.tight_layout()
    collage_path = os.path.join(out_dir, "0_All_Filters_Collage.png")
    plt.savefig(collage_path, dpi=150, bbox_inches='tight')
    print(f"Коллаж сохранен: {collage_path}")
    
    print("\n✅ Обработка завершена!")

if __name__ == "__main__":
    main()
