# Лабораторна робота 4, завдання 3
# Варіант 2: виявлення об'єктів тільки класів "автомобіль" і "вантажівка"
import glob
import os
import cv2
from lab4_task12 import classes, forward, detect

TH = 0.3                       # найкращий поріг за результатами завдання 2
ONLY = (2, 7)                  # car, truck (нумерація класів з 0)
COLORS = {2: (0, 170, 0), 7: (255, 0, 255)}

os.makedirs("out_task3", exist_ok=True)
for image_file in sorted(glob.glob("images_task3/*.jpg")):
    image = cv2.imread(image_file)
    height, width = image.shape[:2]
    outs = forward(image)
    everything = detect(outs, width, height, TH)
    found = detect(outs, width, height, TH, only=ONLY)
    kinds = sorted(set(classes[c] for c, _, _ in everything))
    cars = sum(1 for c, _, _ in found if c == 2)
    trucks = sum(1 for c, _, _ in found if c == 7)
    print(os.path.basename(image_file), "- знайдено класів без фільтра:", len(kinds), kinds)
    print("   car:", cars, " truck:", trucks)
    for class_id, conf, (x, y, w, h) in found:
        color = COLORS[class_id]
        cv2.rectangle(image, (round(x), round(y)), (round(x + w), round(y + h)), color, 2)
        label = f"{classes[class_id]} {conf:.2f}"
        (tw, tht), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        yy = max(round(y), tht + 4)
        cv2.rectangle(image, (round(x), yy - tht - 4), (round(x) + tw + 2, yy), color, -1)
        cv2.putText(image, label, (round(x) + 1, yy - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.imwrite("out_task3/" + os.path.basename(image_file), image)
