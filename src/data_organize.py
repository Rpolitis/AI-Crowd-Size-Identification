# Organizes data directory into separate image and annotations folders
# Converts csvs into npy files
# removes original jpg and csv files after storing them inside images and annotations folders

import os
import shutil
import pandas as pd
import numpy as np

data_dir = 'data'
image_output_dir = os.path.join(data_dir, 'images')
annot_output_dir = os.path.join(data_dir, 'annotations')

os.makedirs(image_output_dir, exist_ok=True)
os.makedirs(annot_output_dir, exist_ok=True)

for file in os.listdir(data_dir):
  filepath = os.path.join(data_dir, file)
  name, ext = os.path.splitext(file)

  if ext.lower() in ['.jpg']:
    shutil.copy(filepath, os.path.join(image_output_dir, file))
    os.remove(filepath)

  elif ext.lower() == '.csv':
    df = pd.read_csv(filepath)

    # Annotation files should have a 0, 1 index row
    if '0' in df.columns and '1' in df.columns:
      points = df[['0', '1']].values.astype(np.float32)
      np.save(os.path.join(annot_output_dir, f"{name}.npy"), points)
      os.remove(filepath)
