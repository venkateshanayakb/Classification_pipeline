import streamlit as st
import requests
import pandas as pd
import matplotlib.pyplot as plt

# ------------------------------------------------------------
# CONFIG
# ------------------------------------------------------------
API_URL = "http://127.0.0.1:8000"
st.set_page_config(page_title="Clinical Risk Classifier", page_icon="🩺", layout="centered")

# ------------------------------------------------------------
# SIMPLE CSS FOR ELEGANT UI
# ------------------------------------------------------------
CUSTOM_CSS = """
<style>
/* remove default top padding */
.block-container { padding-top: 1.3rem; padding-bottom: 2rem; }

/* title + subtitle */
h1 { font-weight: 800 !important; letter-spacing: -0.5px; }
.small-muted {
  color: rgba(255, 255, 255, 0.75);
  font-size: 0.95rem;
}

/* card look */
.card {
    background: #ffffff;
    border: 1px solid rgba(49, 51, 63, 0.45);
    border-radius: 16px;
    padding: 16px 18px;
    box-shadow: 0px 1px 10px rgba(0,0,0,0.04);
}

/* badges */
.badge {
    display: inline-block;
    padding: 6px 10px;
    border-radius: 999px;
    font-size: 0.85rem;
    font-weight: 600;
    border: 1px solid rgba(49, 51, 63, 0.14);
}
.badge-ok { background: rgba(46, 204, 113, 0.12); }
.badge-bad { background: rgba(231, 76, 60, 0.12); }
.badge-warn { background: rgba(241, 196, 15, 0.12); }

/* result header */
.result-title {
    font-size: 1.2rem;
    font-weight: 800;
    margin-bottom: 2px;
}

/* spacing */
.spacer { height: 10px; }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# ------------------------------------------------------------
# HEADER
# ------------------------------------------------------------
st.title("🩺 Clinical Risk Classification Dashboard")
st.markdown(
    "<div class='spacer'>A clean UI that sends patient features → FastAPI → ML model → predicted class + probabilities.</div>",
    unsafe_allow_html=True
)

st.markdown("<div class='spacer'></div>", unsafe_allow_html=True)

# ------------------------------------------------------------
# HOW IT WORKS (EXPLAINER)
# ------------------------------------------------------------
with st.expander("📌 How this system works (simple explanation)"):
    st.write(
        """
        This app is connected to your FastAPI server.
        
        **Workflow**
        1. You enter patient features (age, BMI, BP, lifestyle factors).
        2. Streamlit sends this data as JSON to **FastAPI `/predict`**.
        3. FastAPI loads your trained ML model (**model.joblib**).
        4. The model returns:
           - **Predicted class** (example: low / medium / high)
           - **Class probabilities** (confidence for each class)
        
        **Why this matters**
        - This is exactly how real ML systems work in hospitals and healthtech apps:
          UI → API → Model → Result
        """
    )

# ------------------------------------------------------------
# API STATUS CARD
# ------------------------------------------------------------
st.subheader("🔌 System Status")

with st.container(border=True):
    col1, col2 = st.columns([2, 1])

    try:
        health_res = requests.get(f"{API_URL}/health", timeout=3)
        if health_res.status_code == 200:
            health = health_res.json()
            model_loaded = health.get("model_loaded", False)

            with col1:
                st.markdown("### FastAPI Connection")
                st.success("ONLINE")
                st.caption("FastAPI server responded successfully.")

            with col2:
                st.markdown("### Model Status")
                if model_loaded:
                    st.success("MODEL LOADED")
                else:
                    st.warning("MODEL NOT LOADED")
                    st.caption("Run training.py to create model.joblib")
        else:
            st.error("FastAPI responded but returned an error.")
    except Exception:
        st.error("FastAPI is not reachable")
        st.code("uvicorn main:app --reload")
        st.stop()

# ------------------------------------------------------------
# INPUT SECTION
# ------------------------------------------------------------

st.markdown("<div class='spacer'></div>", unsafe_allow_html=True)

st.subheader("🧾 Patient Input Features")
st.caption("Enter values carefully. The model will classify risk level using these inputs.")

with st.container(border=True):
    colA, colB = st.columns(2)

    with colA:
        age = st.slider("Age (years)", 0, 120, 35)
        bmi = st.slider("BMI (kg/m²)", 10.0, 60.0, 24.8, 0.1)

    with colB:
        bp = st.slider("Systolic BP (mmHg)", 70, 220, 122)
        smoker = st.selectbox("Smoker", ["yes", "no"])

    activity = st.selectbox("Daily Activity Level", ["low", "medium", "high"])

payload = {
    "age": age,
    "bmi": bmi,
    "bp": bp,
    "smoker": smoker,
    "activity": activity
}

st.markdown("##### JSON Preview (what is sent to FastAPI)")
st.code(payload, language="json")

# ------------------------------------------------------------
# PREDICT BUTTON
# ------------------------------------------------------------
st.markdown("<div class='spacer'></div>", unsafe_allow_html=True)

predict_col1, predict_col2 = st.columns([1, 2])
with predict_col1:
    predict_btn = st.button("🔮 Predict", use_container_width=True)

with predict_col2:
    st.markdown(
        "<div class='small-muted'>Click Predict to send your inputs to the API and get a classification result.</div>",
        unsafe_allow_html=True
    )

# ------------------------------------------------------------
# RESULT SECTION
# ------------------------------------------------------------
if predict_btn:
    st.markdown("<div class='spacer'></div>", unsafe_allow_html=True)
    st.subheader("📊 Prediction Result")

    with st.spinner("Running model inference via FastAPI..."):
        try:
            res = requests.post(f"{API_URL}/predict", json=payload, timeout=8)

            if res.status_code != 200:
                st.error(f"FastAPI returned an error ({res.status_code})")
                st.json(res.json())
                st.stop()

            data = res.json()

        except Exception as e:
            st.error("Prediction failed due to API connection issue.")
            st.write(str(e))
            st.stop()

    predicted_class = data.get("predicted_class", "")
    probs = data.get("probabilities", {})

    # Pretty result card
    with st.container(border=True):
        st.markdown("### Predicted Category")

        st.success(predicted_class.upper())

        st.markdown("**Interpretation**")
        st.write(
            "The predicted class is the category with the highest probability. "
            "Probabilities show the model's confidence distribution across classes."
        )


    st.markdown("**Interpretation**")
    st.write(
        """
        The predicted class is the category with the **highest probability**.
        Probabilities show the model's confidence distribution across classes.
        """
    )

    st.markdown("</div>", unsafe_allow_html=True)

    # Probabilities table + chart
    if isinstance(probs, dict) and len(probs) > 0:
        prob_df = pd.DataFrame({
            "Class": list(probs.keys()),
            "Probability": list(probs.values())
        }).sort_values("Probability", ascending=False)

        st.markdown("<div class='spacer'></div>", unsafe_allow_html=True)
        st.markdown("### 🧠 Class Probabilities")

        tab1, tab2 = st.tabs(["📋 Table", "📈 Chart"])

        with tab1:
            st.dataframe(prob_df, use_container_width=True)

        with tab2:
            fig, ax = plt.subplots()
            ax.bar(prob_df["Class"], prob_df["Probability"])
            ax.set_ylabel("Probability")
            ax.set_ylim(0, 1)
            st.pyplot(fig)

        # Safety check
        total = prob_df["Probability"].sum()
        st.caption(f"Total probability sum: {total:.3f} (should be close to 1.0)")
    else:
        st.warning("No probabilities returned from API.")
