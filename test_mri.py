import nibabel as nib
import matplotlib.pyplot as plt

path = "MICCAI_BraTS2020_TrainingData/BraTS20_Training_001/BraTS20_Training_001_flair.nii"

img = nib.load(path)
data = img.get_fdata()

print("Shape:", data.shape)

slice_index = data.shape[2] // 2

plt.imshow(data[:,:,slice_index], cmap="gray")
plt.title("MRI Slice")
plt.show()