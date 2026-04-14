"""
UrbanNest Analytics — Dynamic House Rent Prediction Engine
Streamlit frontend for the Random Forest rent-prediction model.
"""

import os
import pickle
import numpy as np
import pandas as pd
import streamlit as st

# ---------------------------------------------------------------------------
# Page configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="UrbanNest — Rent Predictor",
    page_icon="🏠",
    layout="wide",
)

st.title("🏠 UrbanNest Analytics — House Rent Predictor")
st.caption(
    "Predict monthly rental prices across Mumbai, Delhi, Pune & Hisar "
    "using a tuned Random Forest model."
)

# ---------------------------------------------------------------------------
# Load model + encoders + feature order (cached so they load only once)
# ---------------------------------------------------------------------------
MODEL_PATH    = os.path.join("models", "best_rf_model.pkl")
ENCODERS_PATH = os.path.join("models", "label_encoders.pkl")
FEATURES_PATH = os.path.join("models", "feature_order.pkl")


@st.cache_resource
def load_artifacts():
    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)
    with open(ENCODERS_PATH, "rb") as f:
        encoders = pickle.load(f)
    with open(FEATURES_PATH, "rb") as f:
        feature_order = pickle.load(f)
    return model, encoders, feature_order


try:
    model, encoders, FEATURE_ORDER = load_artifacts()
except FileNotFoundError as e:
    st.error(
        f"❌ Could not load model artifacts: {e}\n\n"
        "Please run `train.ipynb` first so the `models/` folder is populated."
    )
    st.stop()

# ---------------------------------------------------------------------------
# Sidebar — property description
# ---------------------------------------------------------------------------
st.sidebar.header("📋 Property Details")

# --- Categorical inputs (we show the original strings from the encoder) ---
city_options         = list(encoders["city"].classes_)
location_options     = list(encoders["location"].classes_)
status_options       = list(encoders["Status"].classes_)
property_type_options = list(encoders["property_type"].classes_)

city = st.sidebar.selectbox("City", city_options, index=0)
location = st.sidebar.selectbox(
    "Location / Neighborhood",
    location_options,
    help="Specific area inside the city.",
)
status = st.sidebar.selectbox("Furnishing Status", status_options)
property_type = st.sidebar.selectbox("Property Type", property_type_options)

# --- Numeric inputs ---
st.sidebar.markdown("### 📐 Size & Rooms")

size_ft2 = st.sidebar.number_input(
    "Size (sq. ft.)", min_value=100, max_value=15000, value=800, step=50
)
bhk = st.sidebar.selectbox(
    "Dwelling Type",
    options=[1, 0],
    format_func=lambda x: "BHK (Bedroom-Hall-Kitchen)" if x == 1 else "RK (Room-Kitchen)",
)
rooms_num = st.sidebar.slider("Total Rooms", min_value=1, max_value=12, value=2)
num_bathrooms = st.sidebar.slider("Bathrooms", min_value=0, max_value=10, value=2)
num_balconies = st.sidebar.slider("Balconies", min_value=0, max_value=8, value=1)

st.sidebar.markdown("### 💰 Financials")

security_deposit = st.sidebar.number_input(
    "Security Deposit (INR)",
    min_value=0,
    max_value=5_000_000,
    value=50_000,
    step=5_000,
)
is_negotiable = st.sidebar.selectbox(
    "Is the rent negotiable?",
    options=[1, 0],
    format_func=lambda x: "Yes" if x == 1 else "No",
)

st.sidebar.markdown("### 📍 Geo & Listing")

latitude = st.sidebar.number_input(
    "Latitude", min_value=17.0, max_value=32.0, value=19.10, step=0.0001, format="%.6f"
)
longitude = st.sidebar.number_input(
    "Longitude", min_value=18.0, max_value=92.0, value=72.90, step=0.0001, format="%.6f"
)
verification_days = st.sidebar.slider(
    "Listing Age (days since posted)",
    min_value=0, max_value=1825, value=30,
)

# ---------------------------------------------------------------------------
# Main panel — show the chosen inputs
# ---------------------------------------------------------------------------
col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("Selected Property Summary")
    summary = {
        "City":             city,
        "Location":         location,
        "Property Type":    property_type,
        "Furnishing":       status,
        "Size (sq.ft)":     size_ft2,
        "Rooms / Bath / Balcony": f"{rooms_num} / {num_bathrooms} / {num_balconies}",
        "BHK or RK":        "BHK" if bhk == 1 else "RK",
        "Security Deposit": f"₹ {security_deposit:,}",
        "Negotiable":       "Yes" if is_negotiable == 1 else "No",
        "Coordinates":      f"({latitude:.4f}, {longitude:.4f})",
        "Listing Age":      f"{verification_days} days",
    }
    st.table(pd.DataFrame(summary.items(), columns=["Attribute", "Value"]))

with col2:
    st.subheader("About")
    st.info(
        "This model was trained on ~11K rental listings from Mumbai, Delhi, "
        "Pune, and Hisar. The winning hyper-parameters were selected by "
        "comparing Grid Search, Random Search and Bayesian Optimization "
        "(Optuna) under a fixed 60-trial compute budget."
    )

st.markdown("---")

# ---------------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------------
def build_feature_row() -> np.ndarray:
    """Encode categoricals with the saved LabelEncoders and build the row
    in the exact order the model was trained on."""
    raw_row = {
        "location":          encoders["location"].transform([location])[0],
        "city":              encoders["city"].transform([city])[0],
        "latitude":          latitude,
        "longitude":         longitude,
        "numBathrooms":      num_bathrooms,
        "numBalconies":      num_balconies,
        "isNegotiable":      is_negotiable,
        "SecurityDeposit":   security_deposit,
        "Status":            encoders["Status"].transform([status])[0],
        "Size_ft²":          size_ft2,
        "BHK":               bhk,
        "rooms_num":         rooms_num,
        "property_type":     encoders["property_type"].transform([property_type])[0],
        "verification_days": verification_days,
    }
    # Use the saved training feature order to avoid column-order bugs
    return np.array([[raw_row[col] for col in FEATURE_ORDER]], dtype=float)


if st.button("🔮 Predict Rent", type="primary", use_container_width=True):
    try:
        X = build_feature_row()
        predicted_price = float(model.predict(X)[0])

        st.success(
            f"💰 **Predicted Monthly Rent: ₹ {predicted_price:,.0f}**"
        )

        # A little extra context
        low  = predicted_price * 0.90
        high = predicted_price * 1.10
        st.write(
            f"Typical listings with these attributes rent for roughly "
            f"**₹ {low:,.0f} – ₹ {high:,.0f}** per month (±10% band)."
        )

        with st.expander("🔍 Raw model input (debug)"):
            st.dataframe(
                pd.DataFrame(X, columns=FEATURE_ORDER),
                use_container_width=True,
            )

    except Exception as e:
        st.error(f"Prediction failed: {e}")

st.markdown("---")
st.caption("UrbanNest Analytics • Assignment 4 • Software Tools & Techniques for AI")
