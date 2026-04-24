import streamlit as st
import numpy as np
import pickle

# Load model
model = pickle.load(open("model.pkl", "rb"))
columns = pickle.load(open("columns.pkl", "rb"))

# Page config
st.set_page_config(page_title="House Price Estimator", layout="centered")

# 🎨 BLUE PROFESSIONAL UI
st.markdown("""
<style>

/* Background */
.stApp {
    background: linear-gradient(to right, #dbeafe, #bfdbfe);
    font-family: Arial;
}

/* Make ALL text dark blue */
html, body, [class*="css"] {
    color: #0f172a !important;
}

/* Title */
h1 {
    color: #0f172a !important;
    text-align: center;
}

/* Subheaders */
h2, h3 {
    color: #1e3a8a !important;
}

/* Labels */
label {
    color: #1e3a8a !important;
    font-weight: 600;
}

/* Inputs text */
input, select, textarea {
    color: #0f172a !important;
}

/* Button */
.stButton>button {
    background-color: #2563eb;
    color: white !important;
    border-radius: 8px;
    height: 3em;
    font-weight: bold;
}

/* Success / result box */
.stSuccess {
    color: #0c4a6e !important;
}

/* Info / warning */
.stInfo, .stWarning {
    color: #0f172a !important;
}

</style>
""", unsafe_allow_html=True)
st.markdown("""
<style>
div[data-testid="stMarkdownContainer"] p {
    color: #1e3a8a !important;
}
</style>
""", unsafe_allow_html=True)

# 🏠 TITLE
st.title("🏠 House Price Estimator")
st.write("Estimate property prices in Bangalore easily")

st.write("---")

# 🖼️ BANGALORE HOUSE IMAGE
st.image(
    "https://images.unsplash.com/photo-1568605114967-8130f3a36994",
    caption="Modern House in Bangalore"
)

st.write("---")

# Locations
locations = [col for col in columns if col not in ['total_sqft', 'bath', 'bhk']]

# 📊 INPUT SECTION
st.subheader("🏠 Property Details")

sqft = st.number_input("📏 Area (Square Feet)", value=1000)

rooms = st.slider("🛏️ Number of Rooms (BHK)", 1, 6, 2)

bath = st.slider("🛁 Number of Bathrooms", 1, 5, 2)

location = st.selectbox("📍 Select Location", locations)

property_type = st.selectbox(
    "🏢 Property Type",
    ["Apartment", "Villa", "Independent House", "Plot"]
)

st.write("---")

# Prediction function
def predict_price(location, sqft, bath, bhk):
    x = np.zeros(len(columns))
    x[columns.get_loc('total_sqft')] = sqft
    x[columns.get_loc('bath')] = bath
    x[columns.get_loc('bhk')] = bhk

    if location in columns:
        x[columns.get_loc(location)] = 1

    return model.predict([x])[0]

# 💰 BUTTON + RESULT
if st.button("💰 Estimate Price"):
    price = predict_price(location, sqft, bath, rooms)

    st.subheader("💰 Estimated Price")
    st.success(f"₹ {price:.2f} Lakhs")

    # Feedback
    if price < 50:
        st.info("💡 Budget-friendly property")
    elif price > 150:
        st.warning("⚠️ Expensive property")
    else:
        st.success("✅ Fair price range")

    st.caption("Note: This is an approximate prediction based on data.")

# Footer
st.write("---")
st.caption("Built for learning | Bangalore Housing Model")