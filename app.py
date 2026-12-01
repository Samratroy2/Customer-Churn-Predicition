from pathlib import Path
import json
import joblib
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

# -------------------- App configuration --------------------
st.set_page_config(
    page_title="Customer Churn Intelligence",
    page_icon="📊",
    layout="wide",
)

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "churn_model.joblib"
METRICS_PATH = ROOT / "outputs" / "metrics.json"
CONFUSION_PATH = ROOT / "outputs" / "confusion_matrix.png"

st.title("📊 Customer Churn Intelligence")
st.caption("Predict churn risk, compare models, and explore model insights.")

if not MODEL_PATH.exists():
    st.error("Trained model not found. Run `python train.py` first.")
    st.stop()

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

@st.cache_data
def load_metrics():
    if METRICS_PATH.exists():
        with open(METRICS_PATH, "r", encoding="utf-8") as file:
            return json.load(file)
    return {}

model = load_model()
metrics_data = load_metrics()

# -------------------- Sidebar --------------------
with st.sidebar:
    st.header("About this project")
    st.write(
        "A machine-learning demo that estimates whether a telecom customer "
        "may cancel their service."
    )
    st.divider()
    st.caption("Model: Logistic Regression / Random Forest")
    st.caption("Dataset: Synthetic telecom customer data")
    st.caption("For educational and portfolio use only.")

# -------------------- Navigation --------------------
predict_tab, insights_tab, history_tab, about_tab = st.tabs(
    ["🔮 Predict Churn", "📈 Model Insights", "🧾 Prediction History", "ℹ️ About"]
)

# -------------------- Prediction tab --------------------
with predict_tab:
    st.subheader("Customer profile")
    st.write("Enter the customer's details and click **Predict churn risk**.")

    with st.form("churn_prediction_form"):
        col1, col2 = st.columns(2)

        with col1:
            tenure = st.slider("Tenure (months)", 1, 72, 18)
            monthly_charge = st.number_input(
                "Monthly charge", min_value=20.0, max_value=180.0,
                value=85.0, step=5.0
            )
            support_calls = st.slider("Support calls", 0, 10, 2)
            late_payments = st.slider("Late payments", 0, 6, 1)

        with col2:
            contract_type = st.selectbox(
                "Contract type",
                ["Month-to-month", "One year", "Two year"]
            )
            internet_service = st.selectbox(
                "Internet service", ["Fiber optic", "DSL", "None"]
            )
            paperless_billing = st.selectbox("Paperless billing", ["Yes", "No"])
            senior_citizen = st.selectbox("Senior citizen", ["No", "Yes"])

        submitted = st.form_submit_button(
            "Predict churn risk", type="primary", use_container_width=True
        )

    if submitted:
        customer = {
            "tenure_months": tenure,
            "monthly_charge": monthly_charge,
            "support_calls": support_calls,
            "late_payments": late_payments,
            "contract_type": contract_type,
            "internet_service": internet_service,
            "paperless_billing": paperless_billing,
            "senior_citizen": 1 if senior_citizen == "Yes" else 0,
        }
        input_df = pd.DataFrame([customer])
        probability = float(model.predict_proba(input_df)[0, 1])
        prediction = int(probability >= 0.5)

        if probability < 0.30:
            risk = "Low"
            st.success("Low churn risk")
        elif probability < 0.60:
            risk = "Medium"
            st.warning("Medium churn risk")
        else:
            risk = "High"
            st.error("High churn risk")

        left, right = st.columns(2)
        left.metric("Estimated churn probability", f"{probability:.1%}")
        right.metric("Predicted outcome", "Likely to churn" if prediction else "Likely to stay")
        st.progress(probability)
        st.caption(
            "Risk bands are simple demonstration thresholds: Low < 30%, "
            "Medium 30–59.9%, High ≥ 60%. They are not business-validated."
        )

        record = {
            "Prediction #": len(st.session_state.get("prediction_history", [])) + 1,
            **customer,
            "Churn probability": round(probability, 4),
            "Risk level": risk,
            "Prediction": "Churn" if prediction else "Stay",
        }

        if "prediction_history" not in st.session_state:
            st.session_state.prediction_history = []
        st.session_state.prediction_history.append(record)

        report_text = (
            "CUSTOMER CHURN PREDICTION REPORT\n"
            "================================\n"
            f"Prediction: {'Likely to churn' if prediction else 'Likely to stay'}\n"
            f"Churn probability: {probability:.1%}\n"
            f"Risk level: {risk}\n\n"
            "Customer inputs:\n"
            + "\n".join(f"{key}: {value}" for key, value in customer.items())
            + "\n\nEducational demonstration using synthetic data. "
              "Do not use for real customer decisions.\n"
        )
        st.download_button(
            "Download this prediction report (.txt)",
            data=report_text,
            file_name="churn_prediction_report.txt",
            mime="text/plain",
        )

# -------------------- Model insights tab --------------------
with insights_tab:
    st.subheader("Model comparison")
    if metrics_data and metrics_data.get("models"):
        score_df = pd.DataFrame(metrics_data["models"]).T
        score_df.index.name = "Model"
        score_df = score_df.rename(
            columns={
                "accuracy": "Accuracy",
                "precision": "Precision",
                "recall": "Recall",
                "f1": "F1 score",
                "roc_auc": "ROC-AUC",
            }
        )
        st.dataframe(
            score_df.style.format("{:.1%}"),
            use_container_width=True,
        )
        best_model = metrics_data.get("best_model", "Not available")
        st.info(
            f"Best model selected during training: **{best_model}** "
            f"(based on ROC-AUC)."
        )
        st.caption(
            f"Evaluation used {metrics_data.get('test_rows', 'unknown')} held-out "
            "test rows. These are synthetic-data results."
        )
    else:
        st.info("Metrics file not found. Run `python train.py` to generate it.")

    st.divider()
    st.subheader("Confusion matrix")
    if CONFUSION_PATH.exists():
        st.image(str(CONFUSION_PATH), caption="Confusion matrix for the selected best model")
    else:
        st.info("Confusion matrix not found. Run `python train.py`.")

    st.divider()
    st.subheader("Important model features")
    try:
        preprocessor = model.named_steps["preprocessor"]
        estimator = model.named_steps["model"]
        feature_names = preprocessor.get_feature_names_out()

        if hasattr(estimator, "feature_importances_"):
            importance_values = estimator.feature_importances_
            importance_label = "Feature importance"
        elif hasattr(estimator, "coef_"):
            importance_values = abs(estimator.coef_[0])
            importance_label = "Absolute coefficient magnitude"
        else:
            importance_values = None

        if importance_values is not None:
            importance_df = pd.DataFrame({
                "Feature": feature_names,
                "Importance": importance_values,
            }).sort_values("Importance", ascending=False).head(12)
            importance_df = importance_df.sort_values("Importance")
            fig, ax = plt.subplots(figsize=(9, 5))
            ax.barh(importance_df["Feature"], importance_df["Importance"])
            ax.set_xlabel(importance_label)
            ax.set_title("Top 12 model features")
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
            st.caption(
                "For Logistic Regression, absolute coefficients show strength, "
                "not whether the feature increases or decreases churn."
            )
        else:
            st.info("This model does not expose feature importance or coefficients.")
    except Exception as exc:
        st.warning(f"Could not display feature insights: {exc}")

# -------------------- History tab --------------------
with history_tab:
    st.subheader("Predictions made during this session")
    history = st.session_state.get("prediction_history", [])

    if history:
        history_df = pd.DataFrame(history)
        st.dataframe(history_df, use_container_width=True, hide_index=True)
        st.download_button(
            "Download prediction history (.csv)",
            data=history_df.to_csv(index=False).encode("utf-8"),
            file_name="customer_churn_prediction_history.csv",
            mime="text/csv",
        )

        if st.button("Clear prediction history"):
            st.session_state.prediction_history = []
            st.rerun()
    else:
        st.info("No predictions yet. Make a prediction in the first tab.")

# -------------------- About tab --------------------
with about_tab:
    st.subheader("Project overview")
    st.markdown(
        """
        **Workflow**

        1. Generate/load the synthetic telecom customer dataset.
        2. Preprocess numerical and categorical columns.
        3. Train Logistic Regression and Random Forest.
        4. Compare models using Accuracy, Precision, Recall, F1-score and ROC-AUC.
        5. Use the selected model to estimate churn probability.
        """
    )
    st.warning(
        "This project uses synthetic data for learning and demonstration. "
        "It has not been validated on real telecom customers and should not "
        "be used to make real customer or business decisions."
    )
