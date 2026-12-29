
import pandas as pd

file_path = "data/raw/space_missions.csv"
df = pd.read_csv(file_path, encoding="latin1")
df = df.drop_duplicates().reset_index(drop=True)
df["Date"] = pd.to_datetime(df["Date"], errors="coerce")

df["LaunchYear"] = df["Date"].dt.year
df["LaunchMonth"] = df["Date"].dt.month

time_parsed = pd.to_datetime(
    df["Time"],
    format="%H:%M:%S",
    errors="coerce"
)

df["LaunchHour"] = time_parsed.dt.hour
df["LaunchMinute"] = time_parsed.dt.minute

y = df["MissionStatus"].replace({
    "Prelaunch Failure": "Failure"
})

selected_features = [
    "Company",
    "Location",
    "Rocket",
    "LaunchYear",
    "LaunchMonth",
    "LaunchHour",
    "LaunchMinute"
]

X = df[selected_features].copy()
df["Target"] = y
df["Decade"] = (df["LaunchYear"] // 10) * 10

print("\n--- MISSION OUTCOMES BY DECADE ---")

decade_distribution = pd.crosstab(
    df["Decade"],
    df["Target"]
)

print(decade_distribution)

cutoff_date = df["Date"].quantile(0.80)

train_mask = df["Date"] < cutoff_date
test_mask = df["Date"] >= cutoff_date

print("\n--- PROPOSED CHRONOLOGICAL SPLIT ---")
print("Cutoff date:", cutoff_date)

print("\nTraining records:", train_mask.sum())
print("Testing records:", test_mask.sum())

print("\nTraining class distribution:")
print(y[train_mask].value_counts())

print("\nTesting class distribution:")
print(y[test_mask].value_counts())

print("\nTraining class percentages:")
print((y[train_mask].value_counts(normalize=True) * 100).round(2))

print("\nTesting class percentages:")
print((y[test_mask].value_counts(normalize=True) * 100).round(2))

print("\n--- DATASET SUMMARY ---")
print("X shape:", X.shape)
print("y shape:", y.shape)
print("Missing dates:", df["Date"].isna().sum())
