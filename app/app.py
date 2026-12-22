import os

import requests
import streamlit as st


API_URL = os.getenv(
    "API_URL",
    "http://127.0.0.1:8000"
)


st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)


st.title("Customer Churn Prediction")

st.caption(
    "Predict customer churn probability using Machine Learning."
)

st.divider()


with st.form("customer_form"):

    st.subheader("1. Customer Information")

    col1, col2, col3 = st.columns(3)

    with col1:

        gender = st.selectbox(
            "Gender",
            ["Female", "Male"]
        )

        senior_citizen = st.selectbox(
            "Senior Citizen",
            [0, 1],
            format_func=lambda x: "Yes" if x == 1 else "No"
        )

    with col2:

        partner = st.selectbox(
            "Partner",
            ["Yes", "No"]
        )

        dependents = st.selectbox(
            "Dependents",
            ["No", "Yes"]
        )

    with col3:

        tenure = st.number_input(
            "Tenure (months)",
            min_value=0,
            value=12,
            step=1
        )

    st.divider()

    st.subheader("2. Phone and Internet Services")

    col1, col2, col3 = st.columns(3)

    with col1:

        phone_service = st.selectbox(
            "Phone Service",
            ["Yes", "No"]
        )

        multiple_lines = st.selectbox(
            "Multiple Lines",
            ["No", "Yes", "No phone service"]
        )

        internet_service = st.selectbox(
            "Internet Service",
            ["Fiber optic", "DSL", "No"]
        )

    with col2:

        online_security = st.selectbox(
            "Online Security",
            ["No", "Yes", "No internet service"]
        )

        online_backup = st.selectbox(
            "Online Backup",
            ["Yes", "No", "No internet service"]
        )

        device_protection = st.selectbox(
            "Device Protection",
            ["No", "Yes", "No internet service"]
        )

    with col3:

        tech_support = st.selectbox(
            "Technical Support",
            ["No", "Yes", "No internet service"]
        )

        streaming_tv = st.selectbox(
            "Streaming TV",
            ["Yes", "No", "No internet service"]
        )

        streaming_movies = st.selectbox(
            "Streaming Movies",
            ["Yes", "No", "No internet service"]
        )

    st.divider()

    st.subheader("3. Contract and Billing")

    col1, col2, col3 = st.columns(3)

    with col1:

        contract = st.selectbox(
            "Contract",
            [
                "Month-to-month",
                "One year",
                "Two year"
            ]
        )

        paperless_billing = st.selectbox(
            "Paperless Billing",
            ["Yes", "No"]
        )

    with col2:

        payment_method = st.selectbox(
            "Payment Method",
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)"
            ]
        )

    with col3:

        monthly_charges = st.number_input(
            "Monthly Charges ($)",
            min_value=0.0,
            value=89.90,
            step=0.10,
            format="%.2f"
        )

        total_charges = st.number_input(
            "Total Charges ($)",
            min_value=0.0,
            value=None,
            step=0.10,
            format="%.2f"
        )

    st.divider()

    submitted = st.form_submit_button(
        "Predict Churn",
        type="primary",
        width="stretch"
    )


if submitted:

    customer = {
        "gender": gender,
        "SeniorCitizen": senior_citizen,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone_service,
        "MultipleLines": multiple_lines,
        "InternetService": internet_service,
        "OnlineSecurity": online_security,
        "OnlineBackup": online_backup,
        "DeviceProtection": device_protection,
        "TechSupport": tech_support,
        "StreamingTV": streaming_tv,
        "StreamingMovies": streaming_movies,
        "Contract": contract,
        "PaperlessBilling": paperless_billing,
        "PaymentMethod": payment_method,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges
    }

    if phone_service == "No":
        customer["MultipleLines"] = "No phone service"

    if (
        phone_service == "Yes"
        and multiple_lines == "No phone service"
    ):
        st.error("Please select Yes or No for Multiple Lines.")
        st.stop()

    internet_features = [
        "OnlineSecurity",
        "OnlineBackup",
        "DeviceProtection",
        "TechSupport",
        "StreamingTV",
        "StreamingMovies"
    ]

    if internet_service == "No":

        for feature in internet_features:
            customer[feature] = "No internet service"

    elif any(
        customer[feature] == "No internet service"
        for feature in internet_features
    ):
        st.error(
            "Please select Yes or No for all internet services."
        )
        st.stop()

    try:

        with st.spinner("Computing prediction..."):

            response = requests.post(
                f"{API_URL}/predict",
                json=customer,
                timeout=15
            )

            response.raise_for_status()

            result = response.json()

        probability = result["churn_probability"]

        prediction = result["churn_prediction"]

        st.divider()

        st.subheader("Prediction Results")

        col1, col2 = st.columns(2)

        with col1:

            st.metric(
                "Churn Probability",
                f"{probability:.2%}"
            )

            st.progress(float(probability))

        with col2:

            st.metric(
                "Predicted Class",
                "Churn" if prediction == 1 else "No Churn"
            )

        if prediction == 1:

            st.error(
                "Customer identified as being at risk of churn."
            )

        else:

            st.success(
                "Customer is predicted to stay."
            )

    except requests.exceptions.Timeout:

        st.error("The prediction request timed out.")

    except requests.exceptions.ConnectionError:

        st.error(
            "Cannot connect to FastAPI. "
            "Please start the API server."
        )

    except requests.exceptions.HTTPError as error:

        if error.response.status_code == 422:

            st.error(
                "Invalid customer data. "
                "Please check the input values."
            )

        else:

            st.error("An error occurred on the API server.")