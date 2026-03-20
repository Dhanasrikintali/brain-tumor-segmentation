# import torch
# from torch.utils.data import DataLoader
# import torch.nn as nn

# from dataset_loader import BrainTumorDataset
# from unet_model import UNet

# # Load dataset
# dataset = BrainTumorDataset("dataset/images","dataset/masks")
# loader = DataLoader(dataset, batch_size=4, shuffle=True)

# # Create model
# model = UNet()

# optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
# criterion = nn.BCELoss()

# # Run only 1 epoch (quick run just to save model)
# for epoch in range(5):

#     total_loss = 0

#     for images, masks in loader:

#         outputs = model(images)

#         loss = criterion(outputs, masks)

#         optimizer.zero_grad()
#         loss.backward()
#         optimizer.step()

#         total_loss += loss.item()

#     print("Epoch:", epoch+1, "Loss:", total_loss/len(loader))

# # Save the model
# torch.save(model.state_dict(), "unet_model.pth")

# print("Model saved successfully!")
import torch
from torch.utils.data import DataLoader
import torch.nn as nn

from dataset_loader import BrainTumorDataset
from unet_model import UNet

# -----------------------------
# Dice Loss Function
# -----------------------------
def dice_loss(pred, target):
    smooth = 1e-8

    pred = pred.view(-1)
    target = target.view(-1)

    intersection = (pred * target).sum()

    return 1 - (2. * intersection + smooth) / (pred.sum() + target.sum() + smooth)

# -----------------------------
# Combined Loss (BCE + Dice)
# -----------------------------
bce = nn.BCELoss()

def loss_fn(pred, target):
    return bce(pred, target) + dice_loss(pred, target)

# -----------------------------
# Load Dataset
# -----------------------------
dataset = BrainTumorDataset("dataset/images", "dataset/masks")
loader = DataLoader(dataset, batch_size=4, shuffle=True)

# -----------------------------
# Model
# -----------------------------
model = UNet()

optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# -----------------------------
# Training
# -----------------------------
epochs = 5   # you can increase to 8–10 later

for epoch in range(epochs):

    total_loss = 0

    for images, masks in loader:

        outputs = model(images)

        loss = loss_fn(outputs, masks)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    print(f"Epoch {epoch+1}, Loss: {total_loss/len(loader)}")

# -----------------------------
# Save Model
# -----------------------------
torch.save(model.state_dict(), "unet_model.pth")

print("✅ Training complete. Model saved as unet_model.pth")