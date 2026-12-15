"""Two-stage tomato classification reconstructed from the project report."""
import argparse
from pathlib import Path
from time import perf_counter

import cv2
import joblib
import numpy as np
from sklearn.metrics import classification_report
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.svm import SVC

LABELS = ("not_tomato", "chin", "chua_chin")
HOG = cv2.HOGDescriptor((224, 224), (64, 64), (32, 32), (32, 32), 9)
CLAHE = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))


def read_image(path):
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Invalid image: {path}")
    return image


def preprocess(image):
    resized = cv2.resize(image, (224, 224), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)
    hsv[:, :, 2] = CLAHE.apply(hsv[:, :, 2])
    return hsv


def histogram(image, ranges):
    parts = []
    for channel, limit in enumerate(ranges):
        hist = cv2.calcHist([image], [channel], None, [32], [0, limit])
        parts.append(cv2.normalize(hist, None).ravel())
    return np.concatenate(parts)


def shape_color(hsv):
    v = hsv[:, :, 2]
    dx = cv2.Sobel(v, cv2.CV_32F, 1, 0)
    dy = cv2.Sobel(v, cv2.CV_32F, 0, 1)
    edges = cv2.convertScaleAbs(cv2.magnitude(dx, dy))
    rgb = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
    return np.concatenate([HOG.compute(edges).ravel(), histogram(rgb, (256, 256, 256))])


def ripeness(hsv):
    return histogram(hsv, (180, 256, 256))


def predict(models, hsv):
    detector, classifier = models
    if detector.predict([shape_color(hsv)])[0] == "not_tomato":
        return "not_tomato"
    return classifier.predict([ripeness(hsv)])[0]


def fit_stage(x, y, grid):
    folds = min(5, min(np.unique(y, return_counts=True)[1]))
    search = GridSearchCV(SVC(), grid, cv=int(folds), scoring="accuracy")
    search.fit(x, y)
    for params, score in zip(search.cv_results_["params"], search.cv_results_["mean_test_score"]):
        print(params, f"CV accuracy {score:.2%}")
    print("Selected", search.best_params_)
    return search.best_estimator_


def train(root, output):
    paths, labels = [], []
    for label in LABELS:
        files = sorted(p for p in (root / label).rglob("*")
                       if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"})
        if len(files) < 5:
            raise ValueError(f"Need at least 5 images in {root / label}")
        paths.extend(files)
        labels.extend([label] * len(files))

    y = np.array(labels)
    train_ids, test_ids = train_test_split(np.arange(len(y)), test_size=.2,
                                           random_state=42, stratify=y)
    binary = np.where(y == "not_tomato", "not_tomato", "tomato")
    features, colors = [], []
    for path in paths:
        hsv = preprocess(read_image(path))
        features.append(shape_color(hsv))
        colors.append(ripeness(hsv))
    features, colors = np.array(features), np.array(colors)
    tomato_train = train_ids[y[train_ids] != "not_tomato"]
    tomato_test = test_ids[y[test_ids] != "not_tomato"]
    detector = fit_stage(features[train_ids], binary[train_ids], [
        dict(kernel=["linear"], C=[.01, 1]),
        dict(kernel=["rbf"], C=[1, 10], gamma=[.01, "scale"])])
    classifier = fit_stage(colors[tomato_train], y[tomato_train], [
        dict(kernel=["linear"], C=[1, 10]),
        dict(kernel=["rbf"], C=[1, 10], gamma=[.002, "scale"])])
    models = (detector, classifier)
    for title, actual, predicted in [
        ("Detection", binary[test_ids], detector.predict(features[test_ids])),
        ("Ripeness", y[tomato_test], classifier.predict(colors[tomato_test]))]:
        print(title, classification_report(actual, predicted, digits=4, zero_division=0))

    results = []
    elapsed = 0.0
    for i in test_ids:
        image = read_image(paths[i])
        start = perf_counter()
        results.append(predict(models, preprocess(image)))
        elapsed += perf_counter() - start
    print(f"Mean preprocessing + inference: {elapsed*1000/len(results):.2f} ms/image")
    print("Combined", classification_report(y[test_ids], results, digits=4, zero_division=0))
    output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(models, output)


def webcam(models, index):
    camera = cv2.VideoCapture(index)
    try:
        while True:
            ok, frame = camera.read()
            if not ok:
                raise RuntimeError("Cannot read webcam")
            label = predict(models, preprocess(frame))
            cv2.putText(frame, label, (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
            cv2.imshow("Tomato - Q to exit", frame)
            if cv2.waitKey(1) & 255 in (27, ord("q")):
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=Path("models/tomato.joblib"))
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--train", type=Path)
    action.add_argument("--image", type=Path)
    action.add_argument("--camera", type=int)
    args = parser.parse_args()
    if args.train:
        train(args.train, args.model)
    else:
        if not args.model.is_file():
            parser.error("Train first with --train data")
        models = joblib.load(args.model)
        if args.image:
            print(predict(models, preprocess(read_image(args.image))))
        else:
            webcam(models, args.camera)
