
import streamlit as st
import pandas as pd
import joblib

from datetime import time


st.set_page_config(
    page_title="Space Mission Predictor",
    page_icon="",
    layout="wide"
)

st.title(" Space Mission Success Prediction")

st.write(
    "Predict the historical mission outcome using "
    "pre-launch information."
)

st.divider()


@st.cache_resource
def load_model():
    return joblib.load("final_model.joblib")


@st.cache_data
def load_dataset():
    data = pd.read_csv(
        "data/raw/space_missions.csv",
        encoding="latin1"
    )

    data["Date"] = pd.to_datetime(
        data["Date"],
        errors="coerce"
    )

    return data


try:
    model = load_model()
    df = load_dataset()

except FileNotFoundError as error:
    st.error(
        f"Required file not found: {error.filename}"
    )
    st.stop()

companies = sorted(
    df["Company"].dropna().unique().tolist(),
    key=str
)

locations = sorted(
    df["Location"].dropna().unique().tolist(),
    key=str
)

rockets = sorted(
    df["Rocket"].dropna().unique().tolist(),
    key=str
)

valid_dates = df["Date"].dropna()

if valid_dates.empty:
    st.error("No valid launch dates found in dataset.")
    st.stop()

min_date = valid_dates.min().date()
max_date = valid_dates.max().date()

st.subheader("Enter Pre-launch Mission Details")

with st.form("mission_prediction_form"):

    col1, col2 = st.columns(2)

    with col1:

        company = st.selectbox(
            "Space Agency / Company",
            companies
        )

        location = st.selectbox(
            "Launch Location",
            locations
        )

        rocket = st.selectbox(
            "Rocket",
            rockets
        )

    with col2:

        launch_date = st.date_input(
            "Launch Date",
            value=max_date,
            min_value=min_date,
            max_value=max_date
        )

        launch_time = st.time_input(
            "Launch Time",
            value=time(12, 0)
        )

    submitted = st.form_submit_button(
        "Predict Mission Outcome",
        type="primary",
        use_container_width=True
    )


if submitted:

    launch_input = pd.DataFrame([{

        "Company": company,

        "Location": location,

        "Rocket": rocket,

        "LaunchYear": launch_date.year,

        "LaunchMonth": launch_date.month,

        "LaunchHour": launch_time.hour,

        "LaunchMinute": launch_time.minute

    }])

    prediction = model.predict(launch_input)[0]

    probabilities = model.predict_proba(
        launch_input
    )[0]

    classes = model.named_steps[
        "classifier"
    ].classes_

    probability_df = pd.DataFrame({
        "Mission Status": classes,
        "Model Score": probabilities
    })

    probability_df = probability_df.sort_values(
        by="Model Score",
        ascending=False
    )


    st.divider()

    st.subheader("Prediction Result")

    if prediction == "Success":
        st.success(f"Predicted Outcome: {prediction}")

    elif prediction == "Failure":
        st.error(f"Predicted Outcome: {prediction}")

    else:
        st.warning(
            f"Predicted Outcome: {prediction}"
        )

    st.subheader("Class-wise Model Scores")

    col1, col2, col3 = st.columns(3)

    for column, (_, row) in zip(
        [col1, col2, col3],
        probability_df.iterrows()
    ):

        with column:

            st.metric(
                label=row["Mission Status"],
                value=f"{row['Model Score'] * 100:.2f}%"
            )

    st.bar_chart(
        probability_df.set_index("Mission Status")
    )


    with st.expander("View Submitted Mission Details"):

        st.dataframe(
            launch_input,
            use_container_width=True
        )

    st.caption(
        "These scores are model-estimated probabilities, "
        "not verified real-world launch probabilities."
    )

st.divider()

with st.expander("About this prediction system"):

    st.write(
        """
        This application uses a Logistic Regression model
        trained with Random Oversampling.

        **Input features:**
        - Company
        - Launch location
        - Rocket
        - Launch year and month
        - Launch hour and minute

        **Prediction classes:**
        - Success
        - Failure
        - Partial Failure

        This is an experimental historical classification
        system. Its evaluation showed difficulty detecting
        minority-class outcomes, particularly Partial Failure.

        Predictions should not be used for actual launch
        safety decisions.
        """
    )
