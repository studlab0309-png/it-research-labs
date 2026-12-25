# Лабораторна робота 4, завдання 1 і 2
# Виявлення об'єктів мережею YOLOv4 (OpenCV dnn) та оцінка точності й повноти
import csv
import glob
import os
import cv2
import numpy as np

CONFIG = "yolov4.cfg"
WEIGHTS = "yolov4.weights"
CLASSES = "coco.names"
SIZE = (608, 608)            # розмір вхідного шару, кратний 32
NMS_THRESHOLD = 0.4
CONF_THRESHOLDS = [0.3, 0.5, 0.7, 0.9]
IOU_MATCH = 0.5              # об'єкт знайдено правильно, якщо IoU >= 0.5

net = cv2.dnn.readNetFromDarknet(CONFIG, WEIGHTS)
with open(CLASSES, "r") as f:
    classes = [line.strip() for line in f.readlines()]
out_layers = net.getUnconnectedOutLayersNames()


def forward(image):
    """Один прохід мережі; повертає сирі виходи трьох шарів YOLO."""
    blob = cv2.dnn.blobFromImage(image, 1 / 255, SIZE, (0, 0, 0), True, crop=False)
    net.setInput(blob)
    return net.forward(out_layers)


def detect(outs, width, height, th, only=None):
    """Відбір рамок з упевненістю > th і придушення немаксимумів.
    only - номери класів, які треба залишити (None - усі)."""
    class_ids, confidences, boxes = [], [], []
    for out in outs:
        for detection in out:
            scores = detection[5:]
            class_id = int(np.argmax(scores))
            confidence = float(scores[class_id])
            if confidence > th:
                if only is not None and class_id not in only:
                    continue
                w = detection[2] * width
                h = detection[3] * height
                x = detection[0] * width - w / 2
                y = detection[1] * height - h / 2
                class_ids.append(class_id)
                confidences.append(confidence)
                boxes.append([float(x), float(y), float(w), float(h)])
    result = []
    if boxes:
        indices = cv2.dnn.NMSBoxes(boxes, confidences, th, NMS_THRESHOLD)
        for i in np.array(indices).flatten():
            result.append((class_ids[i], confidences[i], boxes[i]))
    return result


def read_truth(path, width, height):
    """Розмітка MS COCO у форматі: клас, центр x, центр y, ширина, висота (частки кадру)."""
    truth = []
    with open(path) as f:
        for line in f:
            c, cx, cy, w, h = line.split()
            w, h = float(w) * width, float(h) * height
            truth.append((int(c), [float(cx) * width - w / 2, float(cy) * height - h / 2, w, h]))
    return truth


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[0] + a[2], b[0] + b[2]), min(a[1] + a[3], b[1] + b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    return inter / (a[2] * a[3] + b[2] * b[3] - inter)


def match(detections, truth):
    """Зіставлення знайдених рамок з розміткою. Повертає позначки для рамок
    (True - правильне виявлення) і номери пропущених об'єктів."""
    used = set()
    marks = []
    for class_id, conf, box in sorted(detections, key=lambda d: -d[1]):
        best, best_iou = None, IOU_MATCH
        for k, (c, tbox) in enumerate(truth):
            if k in used or c != class_id:
                continue
            v = iou(box, tbox)
            if v >= best_iou:
                best, best_iou = k, v
        if best is not None:
            used.add(best)
        marks.append((class_id, conf, box, best is not None))
    missed = [k for k in range(len(truth)) if k not in used]
    return marks, missed


def draw(image, marks, truth, missed):
    out = image.copy()
    for class_id, conf, (x, y, w, h), ok in marks:
        color = (0, 170, 0) if ok else (0, 0, 255)          # зелений - TP, червоний - FP
        cv2.rectangle(out, (round(x), round(y)), (round(x + w), round(y + h)), color, 2)
        label = f"{classes[class_id]} {conf:.2f}"
        (tw, tht), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        yy = max(round(y), tht + 4)
        cv2.rectangle(out, (round(x), yy - tht - 4), (round(x) + tw + 2, yy), color, -1)
        cv2.putText(out, label, (round(x) + 1, yy - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    for k in missed:                                          # синій - пропущений об'єкт (FN)
        c, (x, y, w, h) = truth[k]
        cv2.rectangle(out, (round(x), round(y)), (round(x + w), round(y + h)), (255, 120, 0), 1)
        cv2.putText(out, classes[c], (round(x) + 2, round(y + h) - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 120, 0), 1, cv2.LINE_AA)
    return out


if __name__ == "__main__":
    images = sorted(glob.glob("images/*.jpg"))
    rows = []
    total = {th: [0, 0, 0] for th in CONF_THRESHOLDS}
    for image_file in images:
        name = os.path.splitext(os.path.basename(image_file))[0]
        image = cv2.imread(image_file)
        height, width = image.shape[:2]
        truth = read_truth(f"labels/{name}.txt", width, height)
        outs = forward(image)
        for th in CONF_THRESHOLDS:
            marks, missed = match(detect(outs, width, height, th), truth)
            tp = sum(1 for m in marks if m[3])
            fp = len(marks) - tp
            fn = len(missed)
            p = tp / (tp + fp) if tp + fp else None
            r = tp / (tp + fn)
            rows.append([name, th, len(truth), tp, fp, fn, "" if p is None else round(p, 2), round(r, 2)])
            for k, v in enumerate((tp, fp, fn)):
                total[th][k] += v
            os.makedirs(f"out/th_{th}", exist_ok=True)
            cv2.imwrite(f"out/th_{th}/{name}.jpg", draw(image, marks, truth, missed))
        print(name, "готово")

    with open("results.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image", "threshold", "objects", "TP", "FP", "FN", "precision", "recall"])
        w.writerows(rows)

    print("\nРазом по 10 зображеннях:")
    for th in CONF_THRESHOLDS:
        tp, fp, fn = total[th]
        p, r = tp / (tp + fp), tp / (tp + fn)
        print(f"th={th}: TP={tp} FP={fp} FN={fn}  p={p:.3f}  r={r:.3f}  F1={2 * p * r / (p + r):.3f}")
