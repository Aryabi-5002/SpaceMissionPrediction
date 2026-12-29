
import pandas as pd
import numpy as np

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)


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



split_index = int(len(X) * 0.80)

X_train = X.iloc[:split_index].copy()
X_test = X.iloc[split_index:].copy()

y_train = y.iloc[:split_index].copy()
y_test = y.iloc[split_index:].copy()

print("\n--- DATASET INFORMATION ---")

print("Training records:", len(X_train))
print("Testing records:", len(X_test))

print("\nTraining date range:")
print(
    df.loc[sorted_indices, "Date"].iloc[0],
    "to",
    df.loc[sorted_indices, "Date"].iloc[split_index - 1]
)

print("\nTesting date range:")
print(
    df.loc[sorted_indices, "Date"].iloc[split_index],
    "to",
    df.loc[sorted_indices, "Date"].iloc[-1]
)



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



models = {

    "Logistic Regression": LogisticRegression(
        class_weight="balanced",
        max_iter=2000,
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=300,
        class_weight="balanced",
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        n_jobs=-1,
        random_state=42
    )

}



results = []

trained_models = {}

for model_name, classifier in models.items():

    print("\n" + "=" * 60)
    print("MODEL:", model_name)
    print("=" * 60)

    # Complete pipeline
    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", classifier)
        ]
    )

    # Train model
    pipeline.fit(X_train, y_train)

    # Predictions
    y_pred = pipeline.predict(X_test)

    # Metrics
    accuracy = accuracy_score(y_test, y_pred)

    balanced_accuracy = balanced_accuracy_score(
        y_test,
        y_pred
    )

    precision = precision_score(
        y_test,
        y_pred,
        average="macro",
        zero_division=0
    )

    recall = recall_score(
        y_test,
        y_pred,
        average="macro",
        zero_division=0
    )

    macro_f1 = f1_score(
        y_test,
        y_pred,
        average="macro",
        zero_division=0
    )

    weighted_f1 = f1_score(
        y_test,
        y_pred,
        average="weighted",
        zero_division=0
    )

    # Store results
    results.append({
        "Model": model_name,
        "Accuracy": accuracy,
        "Balanced Accuracy": balanced_accuracy,
        "Macro Precision": precision,
        "Macro Recall": recall,
        "Macro F1": macro_f1,
        "Weighted F1": weighted_f1
    })

    trained_models[model_name] = pipeline



    print("\nClassification Report:\n")

    print(
        classification_report(
            y_test,
            y_pred,
            labels=[
                "Failure",
                "Partial Failure",
                "Success"
            ],
            zero_division=0
        )
    )

    # ======================================
    # CONFUSION MATRIX
    # ======================================

    labels = [
        "Failure",
        "Partial Failure",
        "Success"
    ]

    cm = confusion_matrix(
        y_test,
        y_pred,
        labels=labels
    )

    cm_df = pd.DataFrame(
        cm,
        index=labels,
        columns=labels
    )

    print("\nConfusion Matrix:")
    print(cm_df)



results_df = pd.DataFrame(results)

print("\n" + "=" * 70)
print("FINAL MODEL COMPARISON")
print("=" * 70)

print(
    results_df.round(4).to_string(index=False)
)



results_df.to_csv(
    "model_comparison.csv",
    index=False
)

print("\nResults saved to model_comparison.csv")



import joblib

for model_name, pipeline in trained_models.items():

    filename = (
        model_name.lower().replace(" ", "_")
        + ".joblib"
    )

    joblib.dump(
        pipeline,
        filename
    )

    print(f"Saved: {filename}")

print("\nModel training and evaluation completed.")
