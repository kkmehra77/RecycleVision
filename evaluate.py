import os
import json
import shutil
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, classification_report)

DATA_DIR = "dataset"
IMG_SIZE = (224, 224)
BATCH = 32
SEED = 42

val_ds = tf.keras.utils.image_dataset_from_directory(
    DATA_DIR, validation_split=0.2, subset="validation",
    seed=SEED, image_size=IMG_SIZE, batch_size=BATCH)
class_names = val_ds.class_names

os.makedirs("outputs", exist_ok=True)
model_names = ["baseline_cnn", "mobilenetv2", "efficientnetb0"]
results = []

for name in model_names:
    print(f"\n===== Evaluating {name} =====")
    model = tf.keras.models.load_model(f"models/{name}.keras")

    y_true, y_pred = [], []
    for images, labels in val_ds:
        probs = model.predict(images, verbose=0)
        y_pred.extend(np.argmax(probs, axis=1))
        y_true.extend(labels.numpy())

    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, average="weighted", zero_division=0)
    rec = recall_score(y_true, y_pred, average="weighted", zero_division=0)
    f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)
    results.append({"Model": name, "Accuracy": acc, "Precision": prec,
                    "Recall": rec, "F1-Score": f1})

    print(classification_report(y_true, y_pred, target_names=class_names, zero_division=0))

    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(7, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Greens",
                xticklabels=class_names, yticklabels=class_names)
    plt.title(f"Confusion Matrix - {name}")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(f"outputs/confusion_matrix_{name}.png")
    plt.close()

df = pd.DataFrame(results).round(4)
df.to_csv("outputs/model_comparison.csv", index=False)
print("\n", df)

best = df.loc[df["F1-Score"].idxmax(), "Model"]
print("\nBest model:", best)
shutil.copy(f"models/{best}.keras", "models/best_model.keras")