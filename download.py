
from datasets import load_dataset
import pandas as pd
import os

CHANNEL = "P-1"

ds = load_dataset(
    "appleparan/telemanom",
    name=CHANNEL
)

train_df = ds["train"].to_pandas()
test_df = ds["test"].to_pandas()


os.makedirs("data/raw", exist_ok=True)
train_df.to_parquet(
    f"data/raw/{CHANNEL}_train.parquet",
    index=False
)

test_df.to_parquet(
    f"data/raw/{CHANNEL}_test.parquet",
    index=False
)

print("Dataset downloaded successfully!")

print("\nTraining data:")
print(train_df.shape)
print(train_df.head())

print("\nTesting data:")
print(test_df.shape)
print(test_df.head())
