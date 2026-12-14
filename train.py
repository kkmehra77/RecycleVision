import os
import json
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from sklearn.utils.class_weight import compute_class_weight

DATA_DIR = "dataset"
IMG_SIZE = (224, 224)
BATCH = 32
SEED = 42
EPOCHS = 10
ONLY_TRAIN = ["baseline_cnn"]

train_ds = tf.keras.utils.image_dataset_from_directory(
    DATA_DIR, validation_split=0.2, subset="training",
    seed=SEED, image_size=IMG_SIZE, batch_size=BATCH)

val_ds = tf.keras.utils.image_dataset_from_directory(
    DATA_DIR, validation_split=0.2, subset="validation",
    seed=SEED, image_size=IMG_SIZE, batch_size=BATCH)

class_names = train_ds.class_names
print("Classes:", class_names)

os.makedirs("models", exist_ok=True)
with open("models/class_names.json", "w") as f:
    json.dump(class_names, f)

labels = np.concatenate([y.numpy() for _, y in train_ds])
weights = compute_class_weight("balanced", classes=np.unique(labels), y=labels)
class_weights = dict(enumerate(weights))
print("Class weights:", class_weights)

AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.prefetch(AUTOTUNE)
val_ds = val_ds.prefetch(AUTOTUNE)

augment = tf.keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.1),
    layers.RandomZoom(0.1),
])

NUM_CLASSES = len(class_names)


def build_baseline_cnn():
    return models.Sequential([
        layers.Input(shape=(224, 224, 3)),
        augment,
        layers.Rescaling(1.0 / 255),          # normalize
        layers.Conv2D(32, 3, activation="relu"),
        layers.MaxPooling2D(),
        layers.Conv2D(64, 3, activation="relu"),
        layers.MaxPooling2D(),
        layers.Conv2D(128, 3, activation="relu"),
        layers.MaxPooling2D(),
        layers.Flatten(),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.5),
        layers.Dense(NUM_CLASSES, activation="softmax"),
    ])

def build_mobilenetv2():
    base = tf.keras.applications.MobileNetV2(
        input_shape=(224, 224, 3), include_top=False, weights="imagenet")
    base.trainable = False                    # base layers freeze
    return models.Sequential([
        layers.Input(shape=(224, 224, 3)),
        augment,
        layers.Rescaling(1.0 / 127.5, offset=-1),   # MobileNetV2 ko [-1, 1] chahiye
        base,
        layers.GlobalAveragePooling2D(),
        layers.Dropout(0.3),
        layers.Dense(128, activation="relu"),
        layers.Dense(NUM_CLASSES, activation="softmax"),
    ])

def build_efficientnetb0():
    base = tf.keras.applications.EfficientNetB0(
        input_shape=(224, 224, 3), include_top=False, weights="imagenet")
    base.trainable = False
    return models.Sequential([
        layers.Input(shape=(224, 224, 3)),
        augment,
        base,                                 # EfficientNet apna normalize khud karta hai
        layers.GlobalAveragePooling2D(),
        layers.Dropout(0.3),
        layers.Dense(128, activation="relu"),
        layers.Dense(NUM_CLASSES, activation="softmax"),
    ])

builders = {
    "baseline_cnn": build_baseline_cnn,
    "mobilenetv2": build_mobilenetv2,
    "efficientnetb0": build_efficientnetb0,
}

for name, build in builders.items():
    if name not in ONLY_TRAIN:
        continue
    print(f"\n===== Training {name} =====")
    model = build()
    model.compile(optimizer="adam",
                  loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    history = model.fit(train_ds, validation_data=val_ds,
                        epochs=EPOCHS, class_weight=class_weights)
    model.save(f"models/{name}.keras")
    with open(f"models/{name}_history.json", "w") as f:
        json.dump({k: [float(x) for x in v] for k, v in history.history.items()}, f)
    print(f"{name} saved.")