
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
import numpy as np
from scipy.sparse import issparse


file_path = "data/raw/space_missions.csv"

df = pd.read_csv(file_path, encoding="latin1")

df = df.drop_duplicates().reset_index(drop=True)

df["Date"] = pd.to_datetime(
    df["Date"],
    errors="coerce"
)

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


categorical_features = [
    "Company",
    "Location",
    "Rocket"
]

numerical_features = [
    "LaunchYear",
    "LaunchMonth",
    "LaunchHour",
    "LaunchMinute"
]

selected_features = categorical_features + numerical_features

X = df[selected_features].copy()

sorted_indices = df["Date"].sort_values().index

X = X.loc[sorted_indices].reset_index(drop=True)
y = y.loc[sorted_indices].reset_index(drop=True)

dates = df.loc[sorted_indices, "Date"].reset_index(drop=True)

split_index = int(len(X) * 0.80)

X_train = X.iloc[:split_index].copy()
X_test = X.iloc[split_index:].copy()

y_train = y.iloc[:split_index].copy()
y_test = y.iloc[split_index:].copy()

train_dates = dates.iloc[:split_index]
test_dates = dates.iloc[split_index:]

categorical_transformer = Pipeline(
    steps=[
        (
            "imputer",
            SimpleImputer(strategy="most_frequent")
        ),
        (
            "encoder",
            OneHotEncoder(handle_unknown="ignore")
        )
    ]
)


numerical_transformer = Pipeline(
    steps=[
        (
            "imputer",
            SimpleImputer(strategy="median")
        ),
        (
            "scaler",
            StandardScaler()
        )
    ]
)


preprocessor = ColumnTransformer(
    transformers=[
        (
            "categorical",
            categorical_transformer,
            categorical_features
        ),
        (
            "numerical",
            numerical_transformer,
            numerical_features
        )
    ]
)


X_train_processed = preprocessor.fit_transform(X_train)

X_test_processed = preprocessor.transform(X_test)

print("\n--- CHRONOLOGICAL SPLIT ---")

print("\nTraining date range:")
print(train_dates.min(), "to", train_dates.max())

print("\nTesting date range:")
print(test_dates.min(), "to", test_dates.max())

print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))



print("\n--- TRAINING CLASS DISTRIBUTION ---")
print(y_train.value_counts())

print("\n--- TESTING CLASS DISTRIBUTION ---")
print(y_test.value_counts())



print("\n--- PREPROCESSING RESULTS ---")

print("Original training shape:", X_train.shape)
print("Original testing shape:", X_test.shape)

print("Processed training shape:", X_train_processed.shape)
print("Processed testing shape:", X_test_processed.shape)

print("\nNumber of encoded features:", X_train_processed.shape[1])


print("\n--- MISSING VALUE CHECK ---")

def count_missing(matrix):

    if issparse(matrix):
        return np.isnan(matrix.data).sum()

    return np.isnan(matrix).sum()


print(
    "Training missing values:",
    count_missing(X_train_processed)
)

print(
    "Testing missing values:",
    count_missing(X_test_processed)
)

print("\nPreprocessing completed successfully.")