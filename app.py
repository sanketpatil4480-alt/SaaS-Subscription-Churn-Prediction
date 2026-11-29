
import streamlit as st
import pandas as pd
import pickle
import json
import matplotlib.pyplot as plt

# Page configuration
st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)

# Load ML model
with open("models/churn_model.pkl", "rb") as file:
    model = pickle.load(file)

with open("models/model_columns.pkl", "rb") as file:
    model_columns = pickle.load(file)

# Load dataset for dashboard statistics
df = pd.read_csv("data/cleaned_churn.csv")

# Load model performance metrics
with open("reports/model_metrics.json", "r") as file:
    metrics = json.load(file)

total_customers = len(df)
churned_customers = (df["Churn"] == "Yes").sum()
churn_rate = (churned_customers / total_customers) * 100


df = pd.read_csv("data/cleaned_churn.csv")

with open("reports/model_metrics.json", "r") as file:
    metrics = json.load(file)


total_customers = len(df)
churned_customers = (df["Churn"] == "Yes").sum()
churn_rate = (churned_customers / total_customers) * 100

# Dark theme
st.markdown("""
<style>
.stApp {
    background-color: #0B1120;
    color: white;
}
[data-testid="stHeader"] {
    background-color: #0B1120;
}
h1, h2, h3 {
    color: #60A5FA !important;
}
p, label {
    color: #E2E8F0 !important;
}
[data-testid="stMetric"] {
    background-color: #172033;
    padding: 20px;
    border-radius: 12px;
    border: 1px solid #334155;
}
.stButton > button {
    background: linear-gradient(90deg, #2563EB, #7C3AED);
    color: white;
    border-radius: 10px;
    border: none;
    width: 100%;
    font-weight: bold;
    padding: 12px;
}
[data-testid="stForm"] {
    background-color: #172033;
    padding: 20px;
    border-radius: 15px;
    border: 1px solid #334155;
}
</style>
""", unsafe_allow_html=True)

# Sidebar
st.sidebar.title("📊 Churn Analytics")
page = st.sidebar.radio(
    "Navigation",
    ["Dashboard", "Churn Prediction", "About Project"]
)

# Dashboard page

if page == "Dashboard":

    st.title("📊 Customer Churn Dashboard")
    st.subheader("🎯 Model Performance")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Model Accuracy",
        f"{metrics['Accuracy']}%"
    )

    col2.metric(
        "Model Precision",
        f"{metrics['Precision']}%"
    )

    col3.metric(
        "Model Recall",
        f"{metrics['Recall']}%"
    )

    st.divider()

    st.write("Welcome to the Customer Churn Prediction System.")

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Customers", f"{total_customers:,}")
    col2.metric("Churned Customers", f"{churned_customers:,}")
    col3.metric("Churn Rate", f"{churn_rate:.2f}%")

    st.divider()

    st.subheader("Customer Churn Overview")

    churn_counts = df["Churn"].value_counts()

    chart_data = pd.DataFrame({
        "Customer Status": churn_counts.index,
        "Number of Customers": churn_counts.values
    })

    st.bar_chart(
        
        chart_data,
        x="Customer Status",
        y="Number of Customers"
    )


    st.subheader("🍩 Customer Churn Distribution")

    churn_counts = df["Churn"].value_counts()

    fig, ax = plt.subplots(figsize=(6, 4))

    ax.pie(
        churn_counts,
        labels=churn_counts.index,
        autopct="%1.1f%%",
        startangle=90
    )

    ax.set_title("Customer Churn Percentage")

    st.pyplot(fig)

    plt.close(fig)
    
    st.subheader("📌 Business Insights")

    retained_customers = total_customers - churned_customers

    col1, col2 = st.columns(2)

    with col1:
        st.metric("Retained Customers", retained_customers)

    with col2:
        st.metric(
            "Customer Retention Rate",
            f"{100 - churn_rate:.2f}%"
        )
    st.subheader("💰 Monthly Charges Analysis")

    monthly_analysis = df.groupby("Churn")["MonthlyCharges"].mean()
    st.bar_chart(monthly_analysis)

    st.write("Average monthly charges for customers who stayed and left.")

    # Feature Importance Analysis
    st.subheader("📌 Top 10 Important Churn Factors")

    feature_importance = pd.DataFrame({
        "Feature": model_columns,
        "Importance": model.feature_importances_
    })

    feature_importance = feature_importance.sort_values(
        by="Importance",
        ascending=False
    ).head(10)

    st.bar_chart(feature_importance.set_index("Feature"))


    feature_importance = pd.DataFrame({
        "Feature": model_columns,
        "Importance": model.feature_importances_
    })

    feature_importance = feature_importance.sort_values(
        by="Importance",
        ascending=False
    ).head(10)

    st.bar_chart(
        feature_importance.set_index("Feature")
    )

    monthly_analysis = df.groupby("Churn")["MonthlyCharges"].mean()

    st.bar_chart(monthly_analysis)

    st.write("Average monthly charges for customers who stayed and left.")

    st.subheader("Contract-wise Churn Analysis")

    st.subheader("📊 Model Confusion Matrix")

    st.image(
        "reports/confusion_matrix.png",
        caption="Customer Churn Model Performance",
        use_container_width=True
    )

    st.subheader("📥 Download Customer Report")

    csv = df.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="Download Customer Report",
        data=csv,
        file_name="customer_churn_report.csv",
        mime="text/csv"
    )

    contract_analysis = pd.crosstab(
        df["Contract"],
        df["Churn"]
    )

    st.bar_chart(contract_analysis)
elif page == "Churn Prediction":
    st.write("Enter customer information to predict churn.")

    with st.form("customer_form"):

        st.subheader("Personal Information")

        col1, col2 = st.columns(2)

        with col1:
            gender = st.selectbox("Gender", ["Female", "Male"])
            senior = st.selectbox("Senior Citizen", [0, 1])
            partner = st.selectbox("Partner", ["Yes", "No"])
            dependents = st.selectbox("Dependents", ["Yes", "No"])

        with col2:
            tenure = st.number_input(
                "Tenure (months)", 0, 100, 12
            )
            phone = st.selectbox("Phone Service", ["Yes", "No"])
            multiple = st.selectbox(
                "Multiple Lines",
                ["No", "Yes", "No phone service"]
            )

        st.subheader("Internet Services")

        col3, col4 = st.columns(2)

        with col3:
            internet = st.selectbox(
                "Internet Service",
                ["DSL", "Fiber optic", "No"]
            )
            security = st.selectbox(
                "Online Security",
                ["Yes", "No", "No internet service"]
            )
            backup = st.selectbox(
                "Online Backup",
                ["Yes", "No", "No internet service"]
            )
            device = st.selectbox(
                "Device Protection",
                ["Yes", "No", "No internet service"]
            )

        with col4:
            tech = st.selectbox(
                "Tech Support",
                ["Yes", "No", "No internet service"]
            )
            tv = st.selectbox(
                "Streaming TV",
                ["Yes", "No", "No internet service"]
            )
            movies = st.selectbox(
                "Streaming Movies",
                ["Yes", "No", "No internet service"]
            )

        st.subheader("Billing Information")

        col5, col6 = st.columns(2)

        with col5:
            contract = st.selectbox(
                "Contract",
                ["Month-to-month", "One year", "Two year"]
            )
            paperless = st.selectbox(
                "Paperless Billing", ["Yes", "No"]
            )

        with col6:
            payment = st.selectbox(
                "Payment Method",
                [
                    "Electronic check",
                    "Mailed check",
                    "Bank transfer (automatic)",
                    "Credit card (automatic)"
                ]
            )
            monthly = st.number_input(
                "Monthly Charges",
                min_value=0.0,
                value=70.0
            )

        total = st.number_input(
            "Total Charges",
            min_value=0.0,
            value=840.0
        )

        submitted = st.form_submit_button(
            "🚀 Predict Customer Churn"
        )

    if submitted:

        customer_data = {
            "gender": gender,
            "SeniorCitizen": senior,
            "Partner": partner,
            "Dependents": dependents,
            "tenure": tenure,
            "PhoneService": phone,
            "MultipleLines": multiple,
            "InternetService": internet,
            "OnlineSecurity": security,
            "OnlineBackup": backup,
            "DeviceProtection": device,
            "TechSupport": tech,
            "StreamingTV": tv,
            "StreamingMovies": movies,
            "Contract": contract,
            "PaperlessBilling": paperless,
            "PaymentMethod": payment,
            "MonthlyCharges": monthly,
            "TotalCharges": total
        }

        input_df = pd.DataFrame([customer_data])

        input_df = pd.get_dummies(input_df, dtype=int)

        input_df = input_df.reindex(
            columns=model_columns,
            fill_value=0
        )

        prediction = model.predict(input_df)

        probability = model.predict_proba(input_df)[0][1]

        st.subheader("🔮 Prediction Result")

        col1, col2 = st.columns(2)

        if prediction[0] == 1:
            col1.error("⚠️ High Churn Risk")
            col2.metric(
                "Churn Probability",
                f"{probability * 100:.2f}%"
            )
            st.warning(
                "This customer is likely to leave. Consider offering a retention plan."
            )
        else:
            col1.success("✅ Low Churn Risk")
            col2.metric(
                "Churn Probability",
                f"{probability * 100:.2f}%"
            )
            st.success("This customer is likely to stay.")

# About page
elif page == "About Project":

    st.title("ℹ️ About This Project")

    st.write("""
    **Customer Churn Prediction System**

    This project uses Machine Learning to predict whether
    a customer is likely to leave a subscription service.

    **Technologies Used:**
    - Python
    - Pandas
    - Scikit-learn
    - Random Forest Algorithm
    - Streamlit
    - Matplotlib

    **Project Objective:**

    Help businesses identify customers who may leave
    and take action to improve customer retention.
    """)
