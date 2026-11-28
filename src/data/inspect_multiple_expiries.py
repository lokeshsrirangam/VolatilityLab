
from pathlib import Path
import pandas as pd
from huggingface_hub import hf_hub_download

REPO_ID = "bsakash137/india-index-options-1m"

EXPIRIES = [
    "2021-05-27",
    "2021-06-03",
    "2021-06-10",
    "2021-06-17",
    "2021-06-24",
]

TARGET_DATE = "2021-05-24"
TARGET_TIME = pd.Timestamp(
    "2021-05-24 14:30:00",
    tz="Asia/Kolkata"
)

results = []

for expiry in EXPIRIES:

    filename = f"options/NIFTY/{expiry}.parquet"

    print(f"\nDownloading expiry: {expiry}")

    path = hf_hub_download(
        repo_id=REPO_ID,
        filename=filename,
        repo_type="dataset",
        local_dir="data/raw"
    )

    df = pd.read_parquet(path)

    df["timestamp"] = pd.to_datetime(
        df["timestamp"],
        errors="coerce"
    )

    # Normalize timestamps to Indian time
    if df["timestamp"].dt.tz is None:
        df["timestamp"] = df["timestamp"].dt.tz_localize(
            "Asia/Kolkata"
        )
    else:
        df["timestamp"] = df["timestamp"].dt.tz_convert(
            "Asia/Kolkata"
        )

    # Select common observation date
    day_data = df[
        df["trading_day"].astype(str).str[:10] == TARGET_DATE
    ].copy()

    # Only observations available before 2:30 PM
    available = day_data[
        day_data["timestamp"] <= TARGET_TIME
    ]

    if available.empty:
        print("No data available at target time.")
        continue

    latest_time = available["timestamp"].max()

    results.append({
        "expiry": expiry,
        "total_rows": len(df),
        "rows_on_target_date": len(day_data),
        "rows_before_snapshot": len(available),
        "latest_timestamp": latest_time,
        "contracts": available[
            ["strike", "option_type"]
        ].drop_duplicates().shape[0]
    })

    print("Target-date rows:", len(day_data))
    print("Rows before snapshot:", len(available))
    print("Latest timestamp:", latest_time)

summary = pd.DataFrame(results)

print("\n========== EXPIRY DATA SUMMARY ==========")
print(summary.to_string(index=False))

Path("data/processed").mkdir(
    parents=True,
    exist_ok=True
)

summary.to_csv(
    "data/processed/expiry_data_check.csv",
    index=False
)

print("\nSaved: data/processed/expiry_data_check.csv")
