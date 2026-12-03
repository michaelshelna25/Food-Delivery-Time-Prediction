import pickle
import numpy as np
import streamlit as st
from PIL import Image, UnidentifiedImageError

st.set_page_config(
    page_title="Food Delivery Time Prediction",
    page_icon="🛵",
    layout="centered",
)

CUSTOM_CSS = """
<style>
    /* Soft sky-aqua page backdrop matching the illustration */
    .stApp {
        background: linear-gradient(180deg, #b8f1fc 0%, #dcf8fe 55%, #effbfd 100%);
    }
    [data-testid="stWidgetLabel"],
    [data-testid="stWidgetLabel"] p,
    [data-testid="stWidgetLabel"] label {
        color: #163244 !important;
    }
    .block-container {
        max-width: 780px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }

    /* Crisp card with soft sky-tinted gradient & coral-orange border */
    .hero-card {
        background: linear-gradient(135deg, #ffffff 0%, #e6f9fd 100%);
        border: 1.5px solid #7dd8ec;
        border-radius: 16px;
        padding: 1.5rem 1.75rem;
        margin-bottom: 1.25rem;
        box-shadow: 0 8px 24px rgba(15, 76, 92, 0.08);
    }

    /* Coral-red / orange pill matching the scooter & awning */
    .hero-badge {
        display: inline-block;
        background: #f04e37;
        color: #ffffff !important;
        font-size: 0.78rem;
        font-weight: 700;
        padding: 0.25rem 0.7rem;
        border-radius: 999px;
        margin-bottom: 0.65rem;
        letter-spacing: 0.04em;
    }

    /* Deep slate-teal / dark charcoal title so it pops cleanly */
    h1.hero-title,
    h1.hero-title * {
        margin: 0 0 0.4rem 0;
        font-size: 1.85rem;
        font-weight: 800;
        color: #163244 !important;
    }

    .hero-sub {
        margin: 0;
        color: #3b5868;
        font-size: 0.98rem;
        line-height: 1.5;
    }

    /* Section labels matching the coral-red accent */
    .section-label {
        font-size: 0.85rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #d9412b;
        margin-top: 0.85rem;
        margin-bottom: 0.35rem;
    }

    /* Result card using the illustration's checkmark green & crisp white */
    .result-card {
        background: #ffffff;
        border: 1.5px solid #99e2f2;
        border-left: 6px solid #2e8b67;
        border-radius: 14px;
        padding: 1.5rem;
        margin: 1rem 0 1.25rem 0;
        box-shadow: 0 8px 20px rgba(15, 76, 92, 0.08);
    }

    .result-time {
        font-size: 2.3rem;
        font-weight: 800;
        color: #1f6f50;
        margin: 0.25rem 0;
    }

    .result-note {
        color: #3b5868;
        font-size: 0.92rem;
        margin: 0;
    }
</style>
"""







@st.cache_resource
def load_artifacts():
    with open("xgb.sav", "rb") as f:
        model = pickle.load(f)
    with open("scaler.sav", "rb") as f:
        scaler = pickle.load(f)
    with open("encoder.sav", "rb") as f:
        encoder = pickle.load(f)
    return model, scaler, encoder


def show_banner():
    try:
        img = Image.open("delivery-staff-ride.png")
        st.image(img, use_container_width=True)
    except (FileNotFoundError, UnidentifiedImageError):
        pass


def make_prediction(model, scaler, encoder):
    # Keep exact column order used during training
    num_input = np.array([[
        st.session_state.order_hour,
        st.session_state.is_festival,
        st.session_state.rider_experience,
        st.session_state.rider_rating,
        st.session_state.restaurant_rating,
        st.session_state.order_items,
        st.session_state.preparation_time,
        st.session_state.road_distance,
        st.session_state.number_of_signals,
        st.session_state.order_day,
        st.session_state.order_month,
    ]], dtype=float)

    cat_input = [[
        st.session_state.day_of_week,
        st.session_state.weather,
        st.session_state.pickup_zone,
        st.session_state.dropoff_zone,
        st.session_state.vehicle_type,
        st.session_state.cuisine_type,
        st.session_state.restaurant_load,
        st.session_state.traffic_level,
        st.session_state.delivery_priority,
    ]]

    encoded_cat = encoder.transform(cat_input)
    if hasattr(encoded_cat, "toarray"):
        encoded_cat = encoded_cat.toarray()

    combined = np.hstack((num_input, encoded_cat))
    scaled = scaler.transform(combined)
    return float(model.predict(scaled)[0])


def render_home(model, encoder):
    st.markdown(
        """
        <div class="hero-card">
            <span class="hero-badge">LIVE ETA ESTIMATOR</span>
            <h1 class="hero-title">🛵 Food Delivery Time Prediction</h1>
            <p class="hero-sub">
                Enter order, rider, restaurant, and route details below to estimate
                delivery duration in minutes.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    show_banner()

    with st.form("delivery_form"):
        st.markdown('<div class="section-label">Order & Timing</div>', unsafe_allow_html=True)
        c1, c2, c3 = st.columns(3)
        c1.number_input("Order hour (0–23)", 0, 23, 12, key="order_hour")
        c2.number_input("Day of month (1–31)", 1, 31, 15, key="order_day")
        c3.number_input("Month (1–12)", 1, 12, 6, key="order_month")

        c4, c5 = st.columns(2)
        c4.selectbox(
            "Festival day?",
            [0, 1],
            format_func=lambda x: "Yes" if x == 1 else "No",
            key="is_festival",
        )
        c5.number_input("Number of items", min_value=1, value=2, key="order_items")

        st.markdown('<div class="section-label">Rider & Restaurant</div>', unsafe_allow_html=True)
        r1, r2 = st.columns(2)
        r1.number_input("Rider experience (yrs)", min_value=0.0, value=2.0, key="rider_experience")
        r2.number_input("Prep time (mins)", min_value=0, value=15, key="preparation_time")

        r3, r4 = st.columns(2)
        r3.selectbox("Rider rating", (0,1,2,3,4,5),key='rider_rating')
        r4.selectbox("Restaurant rating", (1,2,3,4,5),key='restaurant_rating')

        st.markdown('<div class="section-label">Route & Conditions</div>', unsafe_allow_html=True)
        d1, d2 = st.columns(2)
        d1.number_input("Road distance (km)", min_value=0.0, value=3.0, key="road_distance")
        d2.number_input("Traffic signals", min_value=0, value=3, key="number_of_signals")

        cat_fields = [
            ("Day of week", "day_of_week", 0),
            ("Weather", "weather", 1),
            ("Pickup zone", "pickup_zone", 2),
            ("Drop-off zone", "dropoff_zone", 3),
            ("Vehicle type", "vehicle_type", 4),
            ("Cuisine type", "cuisine_type", 5),
            ("Restaurant load", "restaurant_load", 6),
            ("Traffic level", "traffic_level", 7),
            ("Delivery priority", "delivery_priority", 8),
        ]

        for idx in range(0, len(cat_fields), 3):
            cols = st.columns(3)
            for col, (label, key_name, cat_idx) in zip(cols, cat_fields[idx:idx + 3]):
                options = encoder.categories_[cat_idx].tolist()
                col.selectbox(label, options, key=key_name)

        submitted = st.form_submit_button(
            "Predict Delivery Time",
            type="primary",
            use_container_width=True,
        )

    if submitted:
        try:
            st.session_state.prediction = make_prediction(model, st.session_state.scaler, encoder)
        except AttributeError:
            # Fallback if scaler wasn't stored in session_state
            _, scaler, _ = load_artifacts()
            st.session_state.prediction = make_prediction(model, scaler, encoder)
        except Exception as e:
            st.error(f"Could not make prediction: {e}")
            return

        st.session_state.page = "result"
        st.rerun()


def render_result():
    eta = st.session_state.get("prediction", 0.0)
    st.markdown(
        f"""
        <div class="result-card">
            <div class="section-label" style="margin-top:0;">Estimated Delivery Time</div>
            <div class="result-time">{eta:.1f} minutes</div>
            <p class="result-note">
                Estimated from your order, traffic, route, and kitchen inputs. Actual times can vary.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if st.button("Edit Details & Predict Again", type="primary", use_container_width=True):
        st.session_state.page = "home"
        st.rerun()


def main():
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    if "page" not in st.session_state:
        st.session_state.page = "home"

    model, scaler, encoder = load_artifacts()
    st.session_state.scaler = scaler

    if st.session_state.page == "result":
        render_result()
    else:
        render_home(model, encoder)


if __name__ == "__main__":
    main()