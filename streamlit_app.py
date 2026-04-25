import streamlit as st
import joblib
import pandas as pd

# ===== LOAD MODEL =====
bundle = joblib.load("model_clean.pkl")

clf = bundle["classifier"]
reg = bundle["regressor"]
FEATURES = bundle["features"]

st.set_page_config(page_title="Delivery Delay Predictor", layout="centered")

st.title("🚚 Delivery Delay Prediction System")
st.markdown("Fill in the details below to predict delivery delay.")

# ===== INPUT UI =====
st.subheader("📥 Enter Order Details")

user_input = {}

# Better input types
user_input["days_for_shipping_(real)"] = st.slider(
    "Actual Shipping Days", 0, 30, 5
)

user_input["days_for_shipment_(scheduled)"] = st.slider(
    "Scheduled Shipping Days", 0, 30, 5
)

user_input["windspeed_max"] = st.number_input(
    "Max Wind Speed", min_value=0.0, max_value=200.0, value=10.0
)

user_input["latitude"] = st.number_input(
    "Latitude", min_value=-90.0, max_value=90.0, value=19.0760, format="%.6f"
)

user_input["longitude"] = st.number_input(
    "Longitude", min_value=-180.0, max_value=180.0, value=72.8777, format="%.6f"
)

user_input["customer_zipcode"] = st.text_input(
    "Customer Zip Code (e.g., 400001)"
)

user_input["benefit_per_order"] = st.number_input(
    "Benefit per Order", value=100.0
)

user_input["order_profit_per_order"] = st.number_input(
    "Order Profit per Order", value=50.0
)

user_input["precipitation_sum"] = st.number_input(
    "Total Precipitation", min_value=0.0, value=0.0
)

user_input["order_item_profit_ratio"] = st.slider(
    "Profit Ratio", 0.0, 1.0, 0.2
)

user_input["order_item_total"] = st.number_input(
    "Total Order Amount", value=500.0
)

# ===== PREDICTION =====
st.subheader("🔍 Prediction")

if st.button("Predict Delivery Status"):
    try:
        # Convert zipcode to numeric (important)
        try:
            user_input["customer_zipcode"] = float(user_input["customer_zipcode"])
        except:
            st.error("Zip code must be numeric")
            st.stop()

        df = pd.DataFrame([[user_input[f] for f in FEATURES]], columns=FEATURES)

        prediction_class = int(clf.predict(df)[0])
        prediction_value = float(reg.predict(df)[0])

        # ===== INTERPRETABLE OUTPUT =====
        st.subheader("📊 Results")

        if prediction_class == 1:
            st.error("⚠️ High Risk of Delivery Delay")
        else:
            st.success("✅ Delivery Likely On Time")

        st.info(f"📦 Estimated Value: {round(prediction_value, 2)}")

    except Exception as e:
        st.error(f"Error: {str(e)}")