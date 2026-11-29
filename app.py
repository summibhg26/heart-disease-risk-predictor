from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

MODEL_DIR = Path(__file__).parent / "models"

st.set_page_config(page_title="Heart Risk Predictor", page_icon="❤️", layout="wide")

# ---------- Styling ----------
CSS = """<style>
#MainMenu, footer {visibility: hidden;}
.block-container {padding-top: 2rem; max-width: 1200px;}
.hero {padding: 1.4rem 1.8rem; border-radius: 18px; color: #fff; margin-bottom: 1.2rem;
       background: linear-gradient(135deg, #e63946 0%, #8338ec 100%);}
.hero-title {font-size: 2rem; font-weight: 700; line-height: 1.2;}
.hero-sub {opacity: .92; margin-top: .3rem;}
.card {padding: 1.2rem 1.4rem; border-radius: 16px; margin-bottom: 1rem;
       border: 1px solid rgba(128,128,128,.25); background: rgba(128,128,128,.07);}
.card-title {font-weight: 600; font-size: 1.05rem; margin-bottom: .6rem;}
.ring-wrap {position: relative; width: 200px; height: 200px; margin: .5rem auto 1rem;}
.ring {position: absolute; inset: 0; border-radius: 50%;
       background: conic-gradient(var(--c) var(--p), rgba(128,128,128,.22) 0);
       -webkit-mask: radial-gradient(farthest-side, transparent calc(100% - 18px), #000 calc(100% - 17px));
       mask: radial-gradient(farthest-side, transparent calc(100% - 18px), #000 calc(100% - 17px));}
.ring-label {position: absolute; inset: 0; display: flex; flex-direction: column;
             align-items: center; justify-content: center;}
.ring-pct {font-size: 2.6rem; font-weight: 700; line-height: 1;}
.ring-cap {font-size: .8rem; opacity: .7; margin-top: .25rem;}
.badge {display: inline-block; padding: .3rem 1rem; border-radius: 999px; color: #fff; font-weight: 600;}
.center {text-align: center;}
.delta {font-size: .9rem; opacity: .8; margin-top: .5rem;}
.drv {margin-bottom: .7rem;}
.drv-top {display: flex; justify-content: space-between; font-size: .9rem; margin-bottom: .2rem;}
.bar {height: 8px; border-radius: 6px; background: rgba(128,128,128,.2); overflow: hidden;}
.bar > div {height: 100%; border-radius: 6px;}
</style>"""
st.markdown(CSS, unsafe_allow_html=True)


# ---------- Model ----------
@st.cache_resource
def load_artifacts():
    return joblib.load(MODEL_DIR / "heart_pipeline.pkl"), joblib.load(MODEL_DIR / "meta.pkl")


model, meta = load_artifacts()

# ---------- Defaults and presets ----------
DEFAULTS = dict(age=50, sex="M", cp="ASY", bp=130, chol=220, chol_unknown=False,
                fbs=False, ecg="Normal", hr=140, angina=False, oldpeak=0.0, slope="Flat")
PRESETS = {
    "🟢 Low-risk example": dict(age=35, sex="F", cp="ATA", bp=115, chol=190, chol_unknown=False,
                               fbs=False, ecg="Normal", hr=175, angina=False, oldpeak=0.0, slope="Up"),
    "🔴 High-risk example": dict(age=62, sex="M", cp="ASY", bp=150, chol=260, chol_unknown=False,
                                fbs=True, ecg="ST", hr=110, angina=True, oldpeak=2.5, slope="Flat"),
}
for k, v in DEFAULTS.items():
    st.session_state.setdefault(k, v)


def load_values(values, label):
    st.session_state.update(values)
    st.toast(f"Loaded: {label}", icon="✅")


CP_LABELS = {"ATA": "Atypical angina", "NAP": "Non-anginal pain",
             "ASY": "Asymptomatic", "TA": "Typical angina"}
ECG_LABELS = {"Normal": "Normal", "ST": "ST-T abnormality", "LVH": "Left ventricular hypertrophy"}

NICE = {
    "Age": "Age", "RestingBP": "Resting blood pressure", "Cholesterol": "Cholesterol",
    "MaxHR": "Max heart rate", "Oldpeak": "ST depression (Oldpeak)",
    "FastingBS": "High fasting blood sugar", "Chol_missing": "Cholesterol not recorded",
    "Sex_M": "Male", "Sex_F": "Female",
    "ChestPainType_ASY": "Asymptomatic chest pain", "ChestPainType_ATA": "Atypical angina",
    "ChestPainType_NAP": "Non-anginal pain", "ChestPainType_TA": "Typical angina",
    "RestingECG_Normal": "Normal resting ECG", "RestingECG_ST": "ST-T abnormality on ECG",
    "RestingECG_LVH": "LV hypertrophy on ECG",
    "ExerciseAngina_Y": "Exercise-induced angina", "ExerciseAngina_N": "No exercise-induced angina",
    "ST_Slope_Up": "Upward ST slope", "ST_Slope_Flat": "Flat ST slope", "ST_Slope_Down": "Downward ST slope",
}

# ---------- Sidebar ----------
with st.sidebar:
    st.markdown("### ❤️ Heart Risk Predictor")
    st.caption("Try an example profile, then tweak the inputs and watch the estimate change live.")
    for name, vals in PRESETS.items():
        st.button(name, on_click=load_values, args=(vals, name), use_container_width=True)
    st.button("↺ Reset to defaults", on_click=load_values, args=(DEFAULTS, "defaults"),
              use_container_width=True)
    st.divider()
    st.caption(f"Model: **{type(model.named_steps['clf']).__name__}**")
    st.caption("Educational project. Not a medical device and not medical advice.")

# ---------- Header ----------
st.markdown(
    '<div class="hero"><div class="hero-title">Heart Disease Risk Predictor</div>'
    '<div class="hero-sub">Adjust the patient details and the estimate updates instantly.</div></div>',
    unsafe_allow_html=True,
)

left, right = st.columns([3, 2], gap="large")

# ---------- Inputs ----------
with left:
    tab_basic, tab_symptoms, tab_tests = st.tabs(["🧍 Basics", "🩺 Symptoms", "🧪 Test results"])

    with tab_basic:
        st.slider("Age", 18, 100, key="age")
        st.radio("Sex", ["M", "F"], key="sex", horizontal=True,
                 format_func=lambda x: {"M": "Male", "F": "Female"}[x])
        st.slider("Resting blood pressure (mm Hg)", 70, 250, key="bp")
        st.checkbox("Cholesterol not available", key="chol_unknown")
        st.slider("Cholesterol (mg/dl)", 100, 600, key="chol",
                  disabled=st.session_state.chol_unknown)

    with tab_symptoms:
        st.selectbox("Chest pain type", list(CP_LABELS), key="cp",
                     format_func=lambda x: f"{CP_LABELS[x]} ({x})")
        st.toggle("Exercise-induced angina", key="angina")

    with tab_tests:
        st.toggle("Fasting blood sugar above 120 mg/dl", key="fbs")
        st.selectbox("Resting ECG", list(ECG_LABELS), key="ecg",
                     format_func=lambda x: ECG_LABELS[x])
        st.slider("Max heart rate achieved", 60, 220, key="hr")
        st.slider("ST depression (Oldpeak)", -3.0, 7.0, step=0.1, key="oldpeak")
        st.radio("ST slope", ["Up", "Flat", "Down"], key="slope", horizontal=True)

# ---------- Prediction ----------
s = st.session_state
raw = pd.DataFrame([{
    "Age": s.age, "Sex": s.sex, "ChestPainType": s.cp, "RestingBP": s.bp,
    "Cholesterol": meta["chol_mean"] if s.chol_unknown else s.chol,
    "FastingBS": int(s.fbs), "RestingECG": s.ecg, "MaxHR": s.hr,
    "ExerciseAngina": "Y" if s.angina else "N", "Oldpeak": s.oldpeak,
    "ST_Slope": s.slope, "Chol_missing": int(s.chol_unknown),
}])
prob = float(model.predict_proba(raw)[0][1])
pct = round(prob * 100)

if prob < 0.30:
    level, color = "Low risk", "#2a9d8f"
elif prob < 0.60:
    level, color = "Moderate risk", "#f4a261"
else:
    level, color = "High risk", "#e63946"

prev = s.get("last_prob")
s["last_prob"] = prob
delta_html = ""
if prev is not None and abs(prob - prev) >= 0.005:
    diff = round((prob - prev) * 100)
    arrow, dcol = ("▲", "#e63946") if diff > 0 else ("▼", "#2a9d8f")
    delta_html = f'<div class="delta center" style="color:{dcol}">{arrow} {abs(diff)} pts vs. previous</div>'


def driver_rows(model, raw):
    """Per-feature contribution for linear models; None for other model types."""
    try:
        pre, clf = model.named_steps["pre"], model.named_steps["clf"]
        if not hasattr(clf, "coef_"):
            return None
        x = pre.transform(raw)
        x = x.toarray() if hasattr(x, "toarray") else x
        names = [n.split("__", 1)[-1] for n in pre.get_feature_names_out()]
        d = pd.DataFrame({"feature": names, "impact": clf.coef_[0] * x[0]})
        d = d[d["impact"].abs() > 1e-9]
        return d.reindex(d["impact"].abs().sort_values(ascending=False).index).head(6)
    except Exception:
        return None


# ---------- Results ----------
with right:
    st.markdown(
        '<div class="card"><div class="card-title">Estimated risk</div>'
        f'<div class="ring-wrap"><div class="ring" style="--p:{pct}%; --c:{color}"></div>'
        f'<div class="ring-label"><div class="ring-pct">{pct}%</div>'
        '<div class="ring-cap">probability</div></div></div>'
        f'<div class="center"><span class="badge" style="background:{color}">{level}</span></div>'
        f'{delta_html}</div>',
        unsafe_allow_html=True,
    )

    drivers = driver_rows(model, raw)
    if drivers is not None and len(drivers):
        top = drivers["impact"].abs().max()
        rows = ""
        for _, r in drivers.iterrows():
            w = max(4, abs(r["impact"]) / top * 100)
            up = r["impact"] > 0
            c = "#e63946" if up else "#2a9d8f"
            label = NICE.get(r["feature"], r["feature"].replace("_", " "))
            rows += (f'<div class="drv"><div class="drv-top"><span>{label}</span>'
                     f'<span style="color:{c}">{"▲ raises" if up else "▼ lowers"}</span></div>'
                     f'<div class="bar"><div style="width:{w:.0f}%; background:{c}"></div></div></div>')
        st.markdown(f'<div class="card"><div class="card-title">What is driving this estimate</div>{rows}</div>',
                    unsafe_allow_html=True)
    elif drivers is None:
        st.info("The factor breakdown is available for Logistic Regression models.")

    with st.expander("How to read this"):
        st.write(
            "The percentage is the model's estimated probability of heart disease for the details entered. "
            "The bars show which inputs push the estimate up or down the most. "
            "Risk bands (under 30%, 30 to 60%, over 60%) are illustrative. "
            "This is a learning project trained on a small public dataset."
        )