import streamlit as st
import requests
import plotly.graph_objects as go

# ---------------------------------------------------------
# Page Config
# ---------------------------------------------------------
st.set_page_config(
    page_title="Student Wellbeing Lab",
    page_icon="🧠",
    layout="wide"
)

API_URL = "http://127.0.0.1:8000/predict"   # change if backend runs elsewhere

# ---------------------------------------------------------
# Custom CSS - Dark theme, purple/gold accents (matches screenshot)
# ---------------------------------------------------------
st.markdown("""
<style>
    .stApp {
        background: radial-gradient(circle at 20% 10%, #171a2e 0%, #0c0e1a 55%, #08090f 100%);
        color: #e5e5f0;
    }
    #MainMenu, footer, header {visibility: hidden;}

    .block-container {padding-top: 2.5rem; max-width: 1150px;}

    .brand-tag {
        color: #9d8cff;
        font-size: 0.78rem;
        letter-spacing: 0.12em;
        text-transform: uppercase;
        font-weight: 600;
        margin-bottom: 0.4rem;
    }
    .hero-title {
        font-size: 2.1rem;
        font-weight: 700;
        color: #f2f2f7;
        line-height: 1.25;
        margin-bottom: 0.3rem;
    }
    .hero-title .accent {
        color: #b9a7ff;
        font-style: italic;
        font-weight: 600;
    }
    .hero-sub {
        color: #8b8ba3;
        font-size: 0.92rem;
        max-width: 620px;
        margin-bottom: 1.8rem;
    }

    .card {
        background: rgba(255, 255, 255, 0.03);
        border: 1px solid rgba(255, 255, 255, 0.07);
        border-radius: 18px;
        padding: 1.6rem 1.8rem;
        box-shadow: 0 8px 30px rgba(0,0,0,0.35);
    }

    .section-label {
        color: #7d7d99;
        font-size: 0.7rem;
        letter-spacing: 0.14em;
        text-transform: uppercase;
        font-weight: 700;
        margin: 1.1rem 0 0.6rem 0;
        border-bottom: 1px solid rgba(255,255,255,0.06);
        padding-bottom: 0.4rem;
    }
    .section-label.first {margin-top: 0;}

    label, .stSlider label, .stSelectbox label, .stNumberInput label, .stTextInput label {
        color: #b7b7c9 !important;
        font-size: 0.8rem !important;
        font-weight: 500 !important;
    }

    div[data-baseweb="select"] > div, .stTextInput input, .stNumberInput input {
        background-color: rgba(255,255,255,0.04) !important;
        border: 1px solid rgba(255,255,255,0.1) !important;
        border-radius: 10px !important;
        color: #e5e5f0 !important;
    }

    .stSlider [data-baseweb="slider"] > div > div {
        background: linear-gradient(90deg, #7b6ef6, #b9a7ff) !important;
    }

    div.stButton > button {
        background: linear-gradient(90deg, #7b6ef6, #a084f0);
        color: white;
        border: none;
        border-radius: 12px;
        padding: 0.65rem 1.4rem;
        font-weight: 600;
        width: 100%;
        margin-top: 1.3rem;
        box-shadow: 0 6px 18px rgba(123, 110, 246, 0.35);
    }
    div.stButton > button:hover {
        background: linear-gradient(90deg, #8b7ef8, #b39cf2);
        box-shadow: 0 6px 22px rgba(123, 110, 246, 0.55);
    }

    .score-card {
        background: rgba(255, 255, 255, 0.03);
        border: 1px solid rgba(255, 255, 255, 0.07);
        border-radius: 18px;
        padding: 1.6rem;
        text-align: center;
        box-shadow: 0 8px 30px rgba(0,0,0,0.35);
        height: 100%;
    }
    .score-caption {
        color: #7d7d99;
        font-size: 0.75rem;
        letter-spacing: 0.05em;
        margin-top: -0.6rem;
    }
    .interpretation {
        margin-top: 1rem;
        font-size: 0.82rem;
        color: #b7b7c9;
        background: rgba(255,255,255,0.04);
        border-radius: 10px;
        padding: 0.6rem 0.8rem;
    }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------
# Header
# ---------------------------------------------------------
st.markdown('<div class="brand-tag">◍ Student Wellbeing Lab</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="hero-title">How\'s your digital<br><span class="accent">rhythm</span> treating you?</div>',
    unsafe_allow_html=True
)
st.markdown(
    '<div class="hero-sub">Answer a few questions about your habits, sleep, and screen time. '
    'A model trained on student profiles will estimate a Mental Health Score from 0-10.</div>',
    unsafe_allow_html=True
)

# ---------------------------------------------------------
# Session state for result
# ---------------------------------------------------------
if "score" not in st.session_state:
    st.session_state.score = None
if "error" not in st.session_state:
    st.session_state.error = None

# ---------------------------------------------------------
# Layout: form (left) + gauge (right)
# ---------------------------------------------------------
left, right = st.columns([1.55, 1], gap="large")

with left:
    st.markdown('<div class="card">', unsafe_allow_html=True)

    # ABOUT YOU -------------------------------------------------
    st.markdown('<div class="section-label first">About You</div>', unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1:
        age = st.number_input("Age", min_value=10, max_value=100, value=21, step=1)
    with c2:
        gender = st.selectbox("Gender", ["Male", "Female"])

    c3, c4 = st.columns(2)
    with c3:
        country = st.text_input("Country", value="India")
    with c4:
        academic_level = st.selectbox("Academic level", ["Undergraduate", "Graduate", "High School"])

    # DAILY RHYTHM -------------------------------------------------
    st.markdown('<div class="section-label">Daily Rhythm</div>', unsafe_allow_html=True)
    sleep_hours = st.slider("Sleep per night (hours)", 0.0, 24.0, 7.5, 0.1)
    study_hours = st.slider("Study time (hours/day)", 0.0, 24.0, 3.0, 0.1)
    physical_activity_hours = st.slider("Physical activity (hours/day)", 0.0, 24.0, 1.0, 0.1)
    stress_level = st.selectbox("Stress level", ["Low", "Medium", "High", "Very High"], index=1)

    # DIGITAL HABITS -------------------------------------------------
    st.markdown('<div class="section-label">Digital Habits</div>', unsafe_allow_html=True)
    c5, c6 = st.columns(2)
    with c5:
        most_used_platform = st.selectbox(
            "Most-used platform",
            ["Facebook", "LinkedIn", "Instagram", "Snapchat", "Twitter",
             "YouTube", "TikTok", "LINE", "KakaoTalk", "VKontakte", "WhatsApp", "WeChat"]
        )
    with c6:
        purpose_of_use = st.selectbox(
            "Main purpose",
            ["Networking", "Education", "Entertainment", "News"]
        )

    avg_daily_usage_hours = st.slider("Social media use (hours/day)", 0.0, 24.0, 4.0, 0.1)
    daily_unlocks = st.number_input("Phone unlocks (per day)", min_value=0, value=80, step=1)

    predict_clicked = st.button("Predict my score")

    st.markdown('</div>', unsafe_allow_html=True)

with right:
    st.markdown('<div class="score-card">', unsafe_allow_html=True)

    display_score = st.session_state.score if st.session_state.score is not None else 0.0

    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=display_score,
        number={"suffix": "", "font": {"size": 42, "color": "#f2f2f7"}},
        gauge={
            "axis": {"range": [0, 10], "visible": False},
            "bar": {"color": "#b9a7ff", "thickness": 0.28},
            "bgcolor": "rgba(0,0,0,0)",
            "borderwidth": 0,
            "steps": [
                {"range": [0, 4], "color": "#f5a623"},
                {"range": [4, 7], "color": "#7b6ef6"},
                {"range": [7, 10], "color": "#5b4fd6"},
            ],
        },
        domain={"x": [0, 1], "y": [0, 1]}
    ))
    fig.update_layout(
        height=260,
        margin=dict(l=10, r=10, t=10, b=0),
        paper_bgcolor="rgba(0,0,0,0)",
        font={"color": "#e5e5f0"}
    )
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
    st.markdown('<div class="score-caption">out of 10</div>', unsafe_allow_html=True)

    if st.session_state.error:
        st.error(st.session_state.error)
    elif st.session_state.score is not None:
        score = st.session_state.score
        if score >= 7:
            msg = "🌿 Looking healthy — your habits are supporting your wellbeing."
        elif score >= 4:
            msg = "⚖️ Balanced, but there's room to improve sleep or screen time."
        else:
            msg = "⚠️ Your score suggests some strain — consider adjusting screen time, sleep, or stress levels."
        st.markdown(f'<div class="interpretation">{msg}</div>', unsafe_allow_html=True)

    st.markdown('</div>', unsafe_allow_html=True)

# ---------------------------------------------------------
# Handle prediction
# ---------------------------------------------------------
if predict_clicked:
    payload = {
        "age": int(age),
        "gender": gender,
        "country": country,
        "academic_level": academic_level,
        "most_used_platform": most_used_platform,
        "purpose_of_use": purpose_of_use,
        "avg_daily_usage_hours": float(avg_daily_usage_hours),
        "daily_unlocks": int(daily_unlocks),
        "study_hours": float(study_hours),
        "physical_activity_hours": float(physical_activity_hours),
        "sleep_hours_per_night": float(sleep_hours),
        "stress_level": stress_level,
    }
    try:
        with st.spinner("Calculating your score..."):
            response = requests.post(API_URL, json=payload, timeout=10)
        if response.status_code == 200:
            st.session_state.score = response.json()["predicted_mental_health_score"]
            st.session_state.error = None
        else:
            st.session_state.error = f"API error {response.status_code}: {response.text}"
            st.session_state.score = None
    except requests.exceptions.ConnectionError:
        st.session_state.error = "⚠️ Can't reach the API. Make sure FastAPI is running (uvicorn backend:app --reload)."
        st.session_state.score = None
    except Exception as e:
        st.session_state.error = f"Something went wrong: {e}"
        st.session_state.score = None

    st.rerun()