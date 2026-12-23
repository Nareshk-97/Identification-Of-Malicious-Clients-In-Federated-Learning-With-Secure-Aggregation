
import streamlit as st
import joblib
import pandas as pd
import json
import altair as alt

# -----------------------------
# Page Configuration
# -----------------------------
st.set_page_config(
    page_title="FedGT Malicious Client Detection",
    page_icon="🛡️",
    layout="wide"
)

# -----------------------------
# Load Model and Metrics
# -----------------------------
model = joblib.load("model.pkl")

with open("metrics.json", "r") as f:
    metrics = json.load(f)

# -----------------------------
# Sidebar Navigation
# -----------------------------
st.sidebar.title("🛡️ FedGT System")

page = st.sidebar.radio(
    "Navigation",
    ["Home", "Prediction", "Dashboard"]
)

# -----------------------------
# Home
# -----------------------------
if page == "Home":

    st.title("🛡️ Identification of Malicious Clients")

    st.subheader(
        "Federated Learning with Secure Aggregation"
    )

    st.write("""
    This application identifies potentially malicious clients
    in a federated learning environment using a trained
    Random Forest classification model.

    ### Features

    - Client Attack Prediction
    - Interactive Analytics Dashboard
    - Model Accuracy
    - Feature Importance Analysis
    - Dataset Distribution
    """)

    st.info(
        "Navigate to the Prediction page to analyze a client "
        "or Dashboard to explore model analytics."
    )

# -----------------------------
# Prediction
# -----------------------------
elif page == "Prediction":

    st.title("🔍 Client Prediction")

    st.write(
        "Enter the network and system parameters "
        "to identify the client category."
    )

    col1, col2 = st.columns(2)

    with col1:

        packet = st.number_input(
            "Packet Loss Rate",
            min_value=0.0,
            value=10.0
        )

        latency = st.number_input(
            "Latency (ms)",
            min_value=0.0,
            value=100.0
        )

        upload = st.number_input(
            "Upload Throughput (Mbps)",
            min_value=0.0,
            value=25.0
        )

    with col2:

        download = st.number_input(
            "Download Throughput (Mbps)",
            min_value=0.0,
            value=80.0
        )

        cpu = st.number_input(
            "CPU Usage (%)",
            min_value=0.0,
            max_value=100.0,
            value=50.0
        )

        memory = st.number_input(
            "Memory Usage (%)",
            min_value=0.0,
            max_value=100.0,
            value=60.0
        )

    if st.button("Predict Client Category", type="primary"):

        data = pd.DataFrame(
            [[
                packet,
                latency,
                upload,
                download,
                cpu,
                memory
            ]],
            columns=[
                "Packet Loss Rate",
                "Latency (ms)",
                "Upload Throughput (Mbps)",
                "Download Throughput (Mbps)",
                "CPU Usage (%)",
                "Memory Usage (%)"
            ]
        )

        prediction = model.predict(data)[0]

        st.success(
            f"Predicted Client Category: **{prediction}**"
        )

        if hasattr(model, "predict_proba"):

            probabilities = model.predict_proba(data)[0]

            probability_df = pd.DataFrame({
                "Category": model.classes_,
                "Probability": probabilities
            })

            st.subheader("Prediction Confidence")

            confidence_chart = (
                alt.Chart(probability_df)
                .mark_bar(cornerRadiusEnd=5)
                .encode(
                    x=alt.X(
                        "Probability:Q",
                        title="Probability",
                        scale=alt.Scale(domain=[0, 1])
                    ),
                    y=alt.Y(
                        "Category:N",
                        sort="-x",
                        title="Client Category"
                    ),
                    tooltip=[
                        "Category",
                        alt.Tooltip(
                            "Probability:Q",
                            format=".2%"
                        )
                    ]
                )
                .properties(height=250)
            )

            st.altair_chart(
                confidence_chart,
                use_container_width=True
            )

# -----------------------------
# Dashboard
# -----------------------------
elif page == "Dashboard":

    st.title("🛡️ FedGT Analytics Dashboard")

    st.subheader(
        "Malicious Client Identification in Federated Learning"
    )

    st.markdown("---")

    # -----------------------------
    # Performance Metrics
    # -----------------------------
    st.subheader("Model Performance")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Model Accuracy",
        f"{metrics['accuracy'] * 100:.2f}%"
    )

    col2.metric(
        "Total Dataset Samples",
        f"{metrics['total_samples']:,}"
    )

    col3.metric(
        "ML Algorithm",
        "Random Forest"
    )

    st.markdown("---")

    # -----------------------------
    # Dataset Distribution
    # -----------------------------
    st.subheader("📊 Dataset Distribution")

    df = pd.DataFrame(
        list(metrics["label_counts"].items()),
        columns=["Attack", "Count"]
    )

    pie_chart = (
        alt.Chart(df)
        .mark_arc(
            innerRadius=75,
            outerRadius=180,
            stroke="white",
            strokeWidth=2
        )
        .encode(
            theta=alt.Theta(
                field="Count",
                type="quantitative"
            ),
            color=alt.Color(
                field="Attack",
                type="nominal",
                title="Attack Category"
            ),
            tooltip=[
                alt.Tooltip(
                    "Attack:N",
                    title="Attack Category"
                ),
                alt.Tooltip(
                    "Count:Q",
                    title="Number of Samples",
                    format=","
                )
            ]
        )
        .properties(
            title="Malicious Client Dataset Distribution",
            height=450
        )
    )

    st.altair_chart(
        pie_chart,
        use_container_width=True
    )

    # -----------------------------
    # Dataset Statistics
    # -----------------------------
    st.subheader("📋 Dataset Statistics")

    df["Percentage"] = (
        df["Count"] / df["Count"].sum() * 100
    )

    display_df = df.copy()

    display_df["Percentage"] = (
        display_df["Percentage"].map(
            lambda value: f"{value:.2f}%"
        )
    )

    st.dataframe(
        display_df,
        use_container_width=True,
        hide_index=True
    )

    st.markdown("---")

    # -----------------------------
    # Feature Importance
    # -----------------------------
    st.subheader("🎯 Feature Importance")

    fi = pd.DataFrame(
        list(metrics["feature_importance"].items()),
        columns=["Feature", "Importance"]
    )

    fi = fi.sort_values(
        by="Importance",
        ascending=True
    )

    feature_chart = (
        alt.Chart(fi)
        .mark_bar(
            cornerRadiusEnd=6
        )
        .encode(
            x=alt.X(
                "Importance:Q",
                title="Importance Score"
            ),
            y=alt.Y(
                "Feature:N",
                sort="-x",
                title="Input Features"
            ),
            color=alt.Color(
                "Importance:Q",
                scale=alt.Scale(scheme="blues"),
                legend=None
            ),
            tooltip=[
                alt.Tooltip(
                    "Feature:N",
                    title="Feature"
                ),
                alt.Tooltip(
                    "Importance:Q",
                    title="Importance Score",
                    format=".4f"
                )
            ]
        )
        .properties(
            title="Random Forest Feature Importance",
            height=350
        )
    )

    st.altair_chart(
        feature_chart,
        use_container_width=True
    )

    # -----------------------------
    # Feature Importance Details
    # -----------------------------
    st.subheader("Feature Importance Details")

    fi_display = fi.sort_values(
        by="Importance",
        ascending=False
    ).copy()

    fi_display["Importance"] = (
        fi_display["Importance"].map(
            lambda value: f"{value:.4f}"
        )
    )

    st.dataframe(
        fi_display,
        use_container_width=True,
        hide_index=True
    )

    # -----------------------------
    # Footer
    # -----------------------------
    st.markdown("---")

    st.caption(
        "FedGT | Identification of Malicious Clients "
        "in Federated Learning with Secure Aggregation"
    )

    st.caption(
        "Machine Learning Model: Random Forest Classifier"
    )
