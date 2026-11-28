import joblib
import matplotlib.pyplot as plt
import pandas as pd
import requests
import shap
import streamlit as st

st.set_page_config(
    page_title="Predictor Preventivo de Diabetes | UTBIS",
    page_icon="🩺",
    layout="wide"
)

API_URL = "http://127.0.0.1:8000/predict"


@st.cache_resource
def cargar_modelo_local():
    modelo = joblib.load("models/modelo_diabetes_xgb.joblib")
    scaler = joblib.load("models/scaler_diabetes.joblib")
    columnas = joblib.load("models/columnas.joblib")
    explainer = shap.TreeExplainer(modelo)
    return modelo, scaler, columnas, explainer


st.title("🩺 Sistema Preventivo de Riesgo de Diabetes (XGBoost + SHAP)")
st.caption("Proyecto Académico UTBIS Puebla — Evaluación de riesgo metabólico con IA Explicable")

with st.sidebar:
    st.header("📋 Indicadores del Paciente")
    pregnancies = st.number_input("Embarazos (Pregnancies)", min_value=0, max_value=20, value=1)
    glucose = st.slider("Glucosa en sangre (mg/dL)", min_value=40, max_value=250, value=110)
    blood_pressure = st.slider("Presión arterial diastólica (mm Hg)", min_value=30, max_value=140, value=72)
    skin_thickness = st.slider("Grosor pliegue cutáneo (mm)", min_value=5, max_value=100, value=23)
    insulin = st.slider("Insulina sérica (µU/mL)", min_value=0, max_value=850, value=80)
    bmi = st.number_input("Índice de Masa Corporal (IMC)", min_value=10.0, max_value=70.0, value=25.0, step=0.1)
    dpf = st.number_input("Antecedentes familiares (Diabetes Pedigree)", min_value=0.0, max_value=3.0, value=0.45, step=0.01)
    age = st.slider("Edad (años)", min_value=15, max_value=100, value=30)

    calcular = st.button("🔍 Calcular Riesgo", type="primary", use_container_width=True)

payload = {
    "Pregnancies": float(pregnancies),
    "Glucose": float(glucose),
    "BloodPressure": float(blood_pressure),
    "SkinThickness": float(skin_thickness),
    "Insulin": float(insulin),
    "BMI": float(bmi),
    "DiabetesPedigreeFunction": float(dpf),
    "Age": float(age),
}

if calcular:
    resultado = None
    via = ""

    try:
        resp = requests.post(API_URL, json=payload, timeout=5)
        if resp.status_code == 200:
            resultado = resp.json()
            via = "FastAPI + PostgreSQL"
    except Exception:
        resultado = None

    if resultado is None:
        modelo, scaler, columnas, explainer = cargar_modelo_local()
        df_in = pd.DataFrame([payload])[columnas]
        x_scaled = scaler.transform(df_in)
        prob = float(modelo.predict_proba(x_scaled)[0, 1])
        pred = int(prob >= 0.5)
        nivel = "Alto" if prob >= 0.65 else ("Moderado" if prob >= 0.35 else "Bajo")

        shap_vals = explainer.shap_values(x_scaled)
        vals = shap_vals[1][0] if isinstance(shap_vals, list) else shap_vals[0]
        imp = dict(sorted({c: round(float(v), 4) for c, v in zip(columnas, vals)}.items(), key=lambda x: abs(x[1]), reverse=True))

        resultado = {
            "id_registro": None,
            "probabilidad_riesgo": round(prob, 4),
            "diagnostico_predicho": pred,
            "nivel_riesgo": nivel,
            "explicacion_shap": imp,
        }
        via = "Evaluación directa local (API apagada)"

    st.info(f"Origen del cálculo: **{via}**")

    col1, col2, col3 = st.columns(3)
    col1.metric("Probabilidad de Riesgo", f"{resultado['probabilidad_riesgo'] * 100:.1f}%")
    col2.metric("Nivel de Riesgo", resultado["nivel_riesgo"])
    col3.metric("ID en Base de Datos", str(resultado["id_registro"]) if resultado["id_registro"] else "No guardado")

    st.subheader("📊 Explicación de Variables (SHAP)")
    st.write("Valores positivos empujan hacia mayor riesgo; valores negativos hacia menor riesgo:")

    exp_df = pd.DataFrame(
        list(resultado["explicacion_shap"].items()),
        columns=["Variable", "Impacto SHAP"]
    ).sort_values("Impacto SHAP", ascending=True)

    fig, ax = plt.subplots(figsize=(7, 3.5))
    colores = ["#e74c3c" if v > 0 else "#2ecc71" for v in exp_df["Impacto SHAP"]]
    ax.barh(exp_df["Variable"], exp_df["Impacto SHAP"], color=colores)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Impacto en la predicción (SHAP)")
    st.pyplot(fig)
else:
    st.write("Ajusta los indicadores en la barra lateral izquierda y haz clic en **Calcular Riesgo**.")