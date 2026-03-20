import os
import numpy as np

IMAGE_DIR = "dataset/images"
MASK_DIR = "dataset/masks"

X = []
y = []

threshold = 500  # adjust if needed

images = sorted(os.listdir(IMAGE_DIR))

for img_name in images:

    img_path = os.path.join(IMAGE_DIR, img_name)
    mask_path = os.path.join(MASK_DIR, img_name.replace("img","mask"))

    image = np.load(img_path)
    mask = np.load(mask_path)

    tumor_size = mask.sum()

    # Skip empty slices
    if tumor_size == 0:
        continue

    # Label based on tumor size
    if tumor_size > threshold:
        label = 1   # High Grade
    else:
        label = 0   # Low Grade

    X.append(image)
    y.append(label)

X = np.array(X)
y = np.array(y)

np.save("X_class.npy", X)
np.save("y_class.npy", y)

print("Dataset created:", X.shape, y.shape)