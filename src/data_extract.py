# Creates data directory from database file
# Converts .mat files to .csv
# Copies over jpg images

import os
import shutil
from scipy.io import loadmat
import pandas as pd

raw_dir = "UCF_CC_50"
data_dir = "data"
os.makedirs(data_dir, exist_ok=True)

for i in range(1, 51):
    mat_file = os.path.join(raw_dir, f"{i}_ann.mat")
    jpg_file = os.path.join(raw_dir, f"{i}.jpg")

    data = loadmat(mat_file)
    x = data["annPoints"]
    df = pd.DataFrame(x)

    csv_file = os.path.join(data_dir, f"{i}_ann.csv")
    df.to_csv(csv_file, index=False)

    jpg_output_file = os.path.join(data_dir, f"{i}.jpg")
    shutil.copy(jpg_file, jpg_output_file)

print("Files copied and CSVs saved successfully.")
