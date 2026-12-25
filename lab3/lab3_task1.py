# Лабораторна робота 3, завдання 1
# Варіант 2: поворот зображення, переведення в бінарне
import cv2
import numpy as np

SURNAME = "Vietluzhskykh"   # шрифти Hershey не мають кирилиці, тому латинкою


def sign(img, text, size=None):
    """Підпис перетворення і прізвища в лівому верхньому куті."""
    out = img.copy()
    if len(out.shape) == 2:
        out = cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)
    label = text + " | " + SURNAME
    font = cv2.FONT_HERSHEY_SIMPLEX
    if size is None:
        size = out.shape[1] / 1100      # щоб підпис читався на зображеннях різного розміру
    (w, h), base = cv2.getTextSize(label, font, size, 2)
    cv2.rectangle(out, (5, 5), (25 + w, 25 + h + base), (255, 255, 255), -1)
    cv2.putText(out, label, (15, 15 + h), font, size, (0, 0, 255), 2, cv2.LINE_AA)
    return out


def rotate(img, angle, scale=1.0, interp=cv2.INTER_LINEAR):
    """Поворот навколо центру, розмір кадру не змінюється (кути обрізаються)."""
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, scale)
    return cv2.warpAffine(img, M, (w, h), flags=interp)


def rotate_full(img, angle, interp=cv2.INTER_LINEAR):
    """Поворот зі збільшенням полотна, щоб зображення вмістилося повністю."""
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    cos, sin = abs(M[0, 0]), abs(M[0, 1])
    new_w = int(h * sin + w * cos)
    new_h = int(h * cos + w * sin)
    M[0, 2] += new_w / 2 - w / 2
    M[1, 2] += new_h / 2 - h / 2
    return cv2.warpAffine(img, M, (new_w, new_h), flags=interp)


img = cv2.imread("images/input.jpg", cv2.IMREAD_COLOR)
if img is None:
    raise SystemExit("Не знайдено images/input.jpg")
print("Розмір зображення:", img.shape)

# ---------- поворот ----------
# 1) різні кути
for angle in (30, 45, 90, -30):
    res = rotate(img, angle)
    cv2.imwrite(f"out/rot_{angle}.jpg", sign(res, f"Rotation {angle} deg"))

# 2) зі збереженням усього зображення
res = rotate_full(img, 30)
print("Розмір після rotate_full(30):", res.shape)
cv2.imwrite("out/rot_30_full.jpg", sign(res, "Rotation 30 deg, full canvas"))

# 3) масштаб у матриці повороту
for scale in (0.7, 1.3):
    res = rotate(img, 30, scale)
    cv2.imwrite(f"out/rot_30_scale_{scale}.jpg", sign(res, f"Rotation 30 deg, scale {scale}"))

# 4) метод інтерполяції: збільшений фрагмент після повороту на 15 градусів
methods = {"NEAREST": cv2.INTER_NEAREST, "LINEAR": cv2.INTER_LINEAR, "CUBIC": cv2.INTER_CUBIC}
for name, flag in methods.items():
    res = rotate(img, 15, interp=flag)
    crop = res[330:450, 560:680]          # фрагмент зі стікерами на дошці
    crop = cv2.resize(crop, None, fx=5, fy=5, interpolation=cv2.INTER_NEAREST)
    cv2.imwrite(f"out/rot_interp_{name}.jpg", sign(crop, name, 0.7))

# ---------- бінаризація ----------
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
cv2.imwrite("out/gray.jpg", sign(gray, "Grayscale"))

# 1) різні пороги
for thr in (80, 127, 170):
    _, bw = cv2.threshold(gray, thr, 255, cv2.THRESH_BINARY)
    white = 100 * np.count_nonzero(bw) / bw.size
    print(f"Поріг {thr}: білих пікселів {white:.1f} %")
    cv2.imwrite(f"out/bin_{thr}.jpg", sign(bw, f"Binary, thr={thr}"))

# 2) інверсний тип порога
_, bw = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY_INV)
cv2.imwrite("out/bin_127_inv.jpg", sign(bw, "Binary INV, thr=127"))

# 3) поріг за методом Оцу
otsu, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
white = 100 * np.count_nonzero(bw) / bw.size
print(f"Поріг Оцу: {otsu:.0f}, білих пікселів {white:.1f} %")
cv2.imwrite("out/bin_otsu.jpg", sign(bw, f"Binary, Otsu thr={otsu:.0f}"))

# ---------- обидва перетворення разом ----------
res = rotate(img, 30)
_, res = cv2.threshold(cv2.cvtColor(res, cv2.COLOR_BGR2GRAY), otsu, 255, cv2.THRESH_BINARY)
cv2.imwrite("out/rot_30_bin.jpg", sign(res, "Rotation 30 deg + binary"))
