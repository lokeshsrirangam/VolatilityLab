
from pathlib import Path
from huggingface_hub import hf_hub_download
import pandas as pd

REPO_ID = "bsakash137/india-index-options-1m"

# Create local data directory
Path("data/raw").mkdir(parents=True, exist_ok=True)

print("Downloading NIFTY options data...")

options_file = hf_hub_download(
    repo_id=REPO_ID,
    filename="options/NIFTY/2021-05-27.parquet",
    repo_type="dataset",
    local_dir="data/raw"
)

print("Downloading NIFTY spot data...")

spot_file = hf_hub_download(
    repo_id=REPO_ID,
    filename="index/NIFTY.parquet",
    repo_type="dataset",
    local_dir="data/raw"
)

# Read Parquet files
options = pd.read_parquet(options_file)
spot = pd.read_parquet(spot_file)

print("\nOPTIONS DATA")
print("Shape:", options.shape)
print("Columns:", options.columns.tolist())
print(options.head())

print("\nSPOT DATA")
print("Shape:", spot.shape)
print("Columns:", spot.columns.tolist())
print(spot.head())

print("\nOptions data downloaded successfully!")
