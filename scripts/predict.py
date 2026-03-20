import torch
import numpy as np
import matplotlib.pyplot as plt

from unet_model import UNet

# load model
model = UNet()
model.load_state_dict(torch.load("unet_model.pth"))
model.eval()

# load sample image
image = np.load("dataset/images/img_100.npy")
mask = np.load("dataset/masks/mask_100.npy")

input_tensor = torch.tensor(image, dtype=torch.float32).unsqueeze(0).unsqueeze(0)

with torch.no_grad():
    prediction = model(input_tensor)

prediction = prediction.squeeze().numpy()

# plot results
plt.figure(figsize=(12,4))

plt.subplot(1,3,1)
plt.title("MRI Image")
plt.imshow(image, cmap="gray")

plt.subplot(1,3,2)
plt.title("True Mask")
plt.imshow(mask)

plt.subplot(1,3,3)
plt.title("Predicted Tumor")
plt.imshow(prediction)

plt.show()