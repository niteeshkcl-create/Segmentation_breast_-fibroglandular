import numpy as np
import matplotlib.pyplot as plt
import os
from pathlib import Path

# Paths
processed_img_path = '/Users/niteeshkumar/Documents/breast_cancer/processed_images/Breast_MRI_025.npy'
predicted_mask_path = '/Users/niteeshkumar/Documents/breast_cancer/segmentation_results/Breast_MRI_025.npy'
output_plot_path = '/Users/niteeshkumar/Documents/breast_cancer/segmentation_results/visualization.png'

print("Loading data for visualization...")
img = np.load(processed_img_path)
mask = np.load(predicted_mask_path)

print(f"Image shape: {img.shape}")
print(f"Mask shape: {mask.shape}")

# Select a few slices that show the breast
slices = [img.shape[2] // 3, img.shape[2] // 2, 2 * img.shape[2] // 3]

fig, axes = plt.subplots(len(slices), 3, figsize=(15, 5 * len(slices)))

for i, s in enumerate(slices):
    # Original Image
    axes[i, 0].imshow(img[:, :, s], cmap='gray')
    axes[i, 0].set_title(f'MRI Slice {s}')
    axes[i, 0].axis('off')

    # Mask
    axes[i, 1].imshow(mask[:, :, s], cmap='jet', alpha=0.8)
    axes[i, 1].set_title('Predicted Breast Mask')
    axes[i, 1].axis('off')

    # Overlay
    axes[i, 2].imshow(img[:, :, s], cmap='gray')
    axes[i, 2].imshow(mask[:, :, s], cmap='jet', alpha=0.3)
    axes[i, 2].set_title('Overlay')
    axes[i, 2].axis('off')

plt.tight_layout()
plt.savefig(output_plot_path)
print(f"Visualization saved to {output_plot_path}")
