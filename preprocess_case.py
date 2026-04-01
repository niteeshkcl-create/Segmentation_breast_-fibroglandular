import os
import sys
import numpy as np
import pandas as pd
from pathlib import Path

# Add the repo to path to import preprocessing
sys.path.append('/Users/niteeshkumar/Documents/breast_cancer/segmentation_repo')
from preprocessing import read_precontrast_mri, normalize_image, zscore_image

# Manual mapping for Breast_MRI_025
subject_id = 'Breast_MRI_025'
tcia_data_dir = '/Users/niteeshkumar/Documents/breast_cancer/data/Duke-Breast-Cancer-MRI'
precontrast_seq_dir = '1.3.6.1.4.1.14519.5.2.1.143759667969157072659280822310240577160'

# Create the mock DataFrame
fpath_mapping_df = pd.DataFrame([
    {'subject_id': subject_id, 'precontrast_dir': precontrast_seq_dir}
])

print(f"Processing {subject_id}...")

try:
    # Use read_precontrast_mri (just the image, no manual segmentations)
    image_array, dcm_data = read_precontrast_mri(
        subject_id,
        tcia_data_dir,
        fpath_mapping_df
    )

    print(f"Original image shape: {image_array.shape}")

    # Preprocess
    image_array = normalize_image(image_array)
    image_array = zscore_image(image_array)

    # Save to npy
    processed_dir = Path('/Users/niteeshkumar/Documents/breast_cancer/processed_images')
    processed_dir.mkdir(exist_ok=True)
    
    output_path = processed_dir / f"{subject_id}.npy"
    np.save(output_path, image_array)
    
    print(f"Processed image saved to {output_path}")
    print(f"Final shape: {image_array.shape}")

except Exception as e:
    print(f"Error during preprocessing: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)
