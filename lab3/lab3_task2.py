# Лабораторна робота 3, завдання 2
# Пошук 68 особливих точок обличчя (dlib) на знімках однієї людини
import glob
import os
import cv2
import dlib

MODEL = "shape_predictor_68_face_landmarks.dat"

detector = dlib.get_frontal_face_detector()
predictor = dlib.shape_predictor(MODEL)

files = sorted(glob.glob("faces/*.jpg") + glob.glob("faces/*.jpeg") + glob.glob("faces/*.png"))
os.makedirs("out_faces", exist_ok=True)

for path in files:
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    # великі знімки зменшуємо, щоб довша сторона була 1000 пікселів
    k = 1000 / max(img.shape[:2])
    if k < 1:
        img = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    faces = detector(gray, 1)   # 1 - один раз збільшити зображення перед пошуком
    print(os.path.basename(path), img.shape[:2], "знайдено облич:", len(faces))

    for face in faces:
        cv2.rectangle(img, (face.left(), face.top()), (face.right(), face.bottom()), (0, 255, 0), 2)
        shape = predictor(gray, face)
        r = max(2, face.width() // 70)
        for i in range(68):
            p = shape.part(i)
            cv2.circle(img, (p.x, p.y), r, (0, 0, 255), -1)

    if len(faces) == 0:
        cv2.putText(img, "face not found", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)

    cv2.imwrite(os.path.join("out_faces", os.path.basename(path)), img)
