
import pandas as pd
import joblib

from imblearn.over_sampling import RandomOverSampler
from imblearn.pipeline import Pipeline as ImbPipeline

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

df = pd.read_csv(
    "data/raw/space_missions.csv",
    encoding="latin1"
)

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

X = df[
    categorical_features + numerical_features
].copy()



sorted_indices = df["Date"].sort_values().index

X = X.loc[sorted_indices].reset_index(drop=True)
y = y.loc[sorted_indices].reset_index(drop=True)



split_index = int(len(X) * 0.80)

X_train = X.iloc[:split_index].copy()
X_test = X.iloc[split_index:].copy()

y_train = y.iloc[:split_index].copy()
y_test = y.iloc[split_index:].copy()

print("\nOriginal training distribution:")
print(y_train.value_counts())

print("\nOriginal testing distribution:")
print(y_test.value_counts())



def create_preprocessor():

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

    return ColumnTransformer(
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


def create_model(classifier):

    return ImbPipeline(
        steps=[
            ("preprocessor", create_preprocessor()),

            ("oversampler", RandomOverSampler(
                random_state=42
            )),

            ("classifier", classifier)
        ]
    )


models = {

    "Logistic Regression + ROS":
        LogisticRegression(
            max_iter=2000,
            random_state=42
        ),

    "Random Forest + ROS":
        RandomForestClassifier(
            n_estimators=300,
            max_depth=None,
            min_samples_split=2,
            min_samples_leaf=1,
            n_jobs=-1,
            random_state=42
        )
}



results = []

labels = [
    "Failure",
    "Partial Failure",
    "Success"
]

for model_name, classifier in models.items():

    print("\n" + "=" * 60)
    print("MODEL:", model_name)
    print("=" * 60)

    pipeline = create_model(classifier)


    pipeline.fit(X_train, y_train)

    # Display resampled training distribution
    y_resampled = pipeline.named_steps[
        "oversampler"
    ].sample_indices_

    print("\nResampled training distribution:")

    print(
        y_train.iloc[y_resampled].value_counts()
    )

    
    y_pred = pipeline.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)

    balanced_accuracy = balanced_accuracy_score(
        y_test, y_pred
    )

    macro_precision = precision_score(
        y_test,
        y_pred,
        average="macro",
        zero_division=0
    )

    macro_recall = recall_score(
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

    results.append({
        "Model": model_name,
        "Accuracy": accuracy,
        "Balanced Accuracy": balanced_accuracy,
        "Macro Precision": macro_precision,
        "Macro Recall": macro_recall,
        "Macro F1": macro_f1,
        "Weighted F1": weighted_f1
    })

    print("\nClassification Report:")

    print(
        classification_report(
            y_test,
            y_pred,
            labels=labels,
            zero_division=0
        )
    )

    print("\nConfusion Matrix:")

    print(
        pd.DataFrame(
            confusion_matrix(
                y_test,
                y_pred,
                labels=labels
            ),
            index=labels,
            columns=labels
        )
    )



results_df = pd.DataFrame(results)

print("\n" + "=" * 70)
print("OVERSAMPLING MODEL COMPARISON")
print("=" * 70)

print(results_df.round(4).to_string(index=False))

results_df.to_csv(
    "oversampling_comparison.csv",
    index=False
)


print("\n" + "=" * 60)
print("TRAINING FINAL MODEL")
print("=" * 60)

final_model = create_model(
    LogisticRegression(
        max_iter=2000,
        random_state=42
    )
)

final_model.fit(X, y)



joblib.dump(
    final_model,
    "final_model.joblib"
)

print("\nFinal model saved successfully!")
print("File: final_model.joblib")

print("\nFinal model classes:")
print(final_model.named_steps["classifier"].classes_)

print("\nAll operations completed.")
