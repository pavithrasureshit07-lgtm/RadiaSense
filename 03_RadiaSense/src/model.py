from pathlib import Path
import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

def make_demo_images(samples=240, size=16, seed=42):
    rng = np.random.default_rng(seed)
    images, labels = [], []
    for i in range(samples):
        label = i % 2
        img = rng.normal(0.35, 0.10, (size, size))
        if label == 0:
            img[:, size//2-2:size//2+2] += 0.35
        else:
            for k in range(3, size, 5):
                img[k:k+2, :] += 0.35
        images.append(np.clip(img, 0, 1))
        labels.append(label)
    return np.asarray(images), np.asarray(labels)

def image_features(images):
    # Compact image summary features for a reproducible toy demonstration.
    return np.asarray([[im.mean(), im.std(), im[:8].mean(), im[8:].mean(),
                        im[:, :8].mean(), im[:, 8:].mean()] for im in images])

def train_model(model_path):
    images, labels = make_demo_images()
    X = image_features(images)
    X_train, X_test, y_train, y_test = train_test_split(
        X, labels, test_size=0.2, random_state=42, stratify=labels
    )
    model = RandomForestClassifier(n_estimators=120, random_state=42)
    model.fit(X_train, y_train)
    score = accuracy_score(y_test, model.predict(X_test))
    joblib.dump(model, model_path)
    return score

def predict_demo_pattern(model, image):
    return int(model.predict(image_features(np.asarray([image])))[0])
