import torch
import numpy as np
from torch.utils.data import DataLoader

from dataset_loader import BrainTumorDataset
from unet_model import UNet


# Dice score function
def dice_score(pred, target):

    pred = pred > 0.5
    target = target > 0.5

    intersection = (pred & target).sum()

    return (2. * intersection) / (pred.sum() + target.sum() + 1e-8)


# Load dataset
dataset = BrainTumorDataset("dataset/images", "dataset/masks")
loader = DataLoader(dataset, batch_size=1, shuffle=False)

# Load model
model = UNet()
model.load_state_dict(torch.load("unet_model.pth", map_location=torch.device("cpu")))
model.eval()

scores = []

with torch.no_grad():

    for images, masks in loader:

        outputs = model(images)

        pred = outputs.squeeze().numpy()
        pred = (pred > 0.5).astype(np.float32)
        mask = masks.squeeze().numpy()

        # skip slices with no tumor
        if mask.sum() == 0:
            continue

        score = dice_score(pred, mask)
        scores.append(score)

print("Average Dice Score:", np.mean(scores))