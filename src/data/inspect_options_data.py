
import pandas as pd

options = pd.read_parquet(
    "data/raw/options/NIFTY/2021-05-27.parquet"
)

spot = pd.read_parquet(
    "data/raw/index/NIFTY.parquet"
)

print("\nOPTIONS DATE RANGE")
print(options["trading_day"].min())
print(options["trading_day"].max())

print("\nOPTIONS RECORDS BY TRADING DAY")
print(options.groupby("trading_day").size().sort_index())

print("\nOPTION TYPES")
print(options["option_type"].value_counts())

print("\nEXPIRIES")
print(options["expiry"].value_counts())

print("\nSPOT DATE RANGE")
print(spot["trading_day"].min())
print(spot["trading_day"].max())

print("\nSPOT SYMBOLS")
print(spot["symbol"].value_counts())
