import os
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

DATA_DIR = "dataset"
OUT_DIR = "outputs"
os.makedirs(OUT_DIR, exist_ok=True)

classes = sorted(os.listdir(DATA_DIR))
print("Classes:", classes)

counts = {}
for c in classes:
    counts[c] = len(os.listdir(os.path.join(DATA_DIR, c)))
print(counts)

plt.figure(figsize=(8, 5))
plt.bar(counts.keys(), counts.values(), color="seagreen")
plt.title("Images per class")
plt.ylabel("Count")
plt.savefig(os.path.join(OUT_DIR, "class_distribution.png"))
plt.show()

plt.figure(figsize=(14, 6))
for i, c in enumerate(classes):
    img_name = os.listdir(os.path.join(DATA_DIR, c))[0]
    img = Image.open(os.path.join(DATA_DIR, c, img_name))
    plt.subplot(2, 3, i + 1)
    plt.imshow(img)
    plt.title(c)
    plt.axis("off")
plt.savefig(os.path.join(OUT_DIR, "sample_images.png"))
plt.show()

avg_colors = {}
for c in classes:
    files = os.listdir(os.path.join(DATA_DIR, c))[:50]  # sirf 50 images (fast)
    means = []
    for f in files:
        img = Image.open(os.path.join(DATA_DIR, c, f)).convert("RGB").resize((224, 224))
        means.append(np.array(img).mean(axis=(0, 1)))
    avg_colors[c] = np.mean(means, axis=0)

x = np.arange(len(classes))
plt.figure(figsize=(9, 5))
plt.bar(x - 0.25, [avg_colors[c][0] for c in classes], 0.25, label="Red", color="red")
plt.bar(x,        [avg_colors[c][1] for c in classes], 0.25, label="Green", color="green")
plt.bar(x + 0.25, [avg_colors[c][2] for c in classes], 0.25, label="Blue", color="blue")
plt.xticks(x, classes)
plt.title("Average color intensity per class")
plt.legend()
plt.savefig(os.path.join(OUT_DIR, "color_distribution.png"))
plt.show()