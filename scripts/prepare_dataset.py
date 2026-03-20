import os
import nibabel as nib
import numpy as np
import cv2

# Change this path
DATASET_PATH = "MICCAI_BraTS2020_TrainingData"

IMAGE_SAVE_PATH = "dataset/images"
MASK_SAVE_PATH = "dataset/masks"

os.makedirs(IMAGE_SAVE_PATH, exist_ok=True)
os.makedirs(MASK_SAVE_PATH, exist_ok=True)

patients = os.listdir(DATASET_PATH)

count = 0

for patient in patients[:50]:   # use only 50 patients (CPU friendly)

    patient_path = os.path.join(DATASET_PATH, patient)

    flair_path = os.path.join(patient_path, patient + "_flair.nii")
    seg_path = os.path.join(patient_path, patient + "_seg.nii")

    flair = nib.load(flair_path).get_fdata()
    mask = nib.load(seg_path).get_fdata()

    for slice_idx in range(30,120):

        image = flair[:,:,slice_idx]
        m = mask[:,:,slice_idx]

        # resize
        image = cv2.resize(image,(128,128))
        m = cv2.resize(m,(128,128))

        # normalize
        image = (image - np.min(image)) / (np.max(image) - np.min(image))

        # convert mask to binary
        m[m>0] = 1

        np.save(f"{IMAGE_SAVE_PATH}/img_{count}.npy", image)
        np.save(f"{MASK_SAVE_PATH}/mask_{count}.npy", m)

        count += 1

print("Total slices created:", count)