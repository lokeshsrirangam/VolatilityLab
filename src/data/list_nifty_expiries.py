
from huggingface_hub import HfApi
import pandas as pd
import re

REPO_ID = "bsakash137/india-index-options-1m"

api = HfApi()

print("Fetching available NIFTY option files...")

files = api.list_repo_files(
    repo_id=REPO_ID,
    repo_type="dataset"
)

nifty_files = [
    file for file in files
    if file.startswith("options/NIFTY/")
    and file.endswith(".parquet")
]

expiry_data = []

for file in nifty_files:
    match = re.search(r"(\d{4}-\d{2}-\d{2})\.parquet$", file)

    if match:
        expiry_data.append({
            "expiry": match.group(1),
            "file": file
        })

expiry_df = pd.DataFrame(expiry_data)

if expiry_df.empty:
    print("No expiry files found.")
else:
    expiry_df["expiry"] = pd.to_datetime(expiry_df["expiry"])
    expiry_df = expiry_df.sort_values("expiry")

    print("\nTotal expiry files:", len(expiry_df))
    print("\nAvailable expiry dates:")
    print(expiry_df.to_string(index=False))
