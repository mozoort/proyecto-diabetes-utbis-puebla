import joblib
import numpy as np
import pandas as pd
import shap
from fastapi import FastAPI, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from src.database import PrediccionDiabetes, init_db, get_db

app = FastAPI(
    title="API Predicción Preventiva de Diabetes",
    description="Backend con FastAPI, XGBoost, SHAP y SQLAlchemy/PostgreSQL",
    version="1.0.0"
)

modelo = joblib.load("models/modelo_diabetes_xgb.joblib")
scaler = joblib.load("models/scaler_diabetes.joblib")
columnas = joblib.load("models/columnas.joblib")
explainer = shap.TreeExplainer(modelo)


class PacienteInput(BaseModel):
    Pregnancies: float = Field(..., ge=0, le=25)
    Glucose: float = Field(..., gt=0, le=350)
    BloodPressure: float = Field(..., gt=0, le=250)
    SkinThickness: float = Field(..., gt=0, le=150)
    Insulin: float = Field(..., ge=0, le=1000)
    BMI: float = Field(..., gt=0, le=100)
    DiabetesPedigreeFunction: float = Field(..., ge=0, le=5)
    Age: float = Field(..., ge=1, le=120)


@app.on_event("startup")
def on_startup():
    try:
        init_db()
    except Exception as e:
        print(f"Aviso al iniciar BD (verifica PostgreSQL en .env): {e}")


@app.get("/")
def root():
    return {"estado": "activo", "modelo": "XGBoost + SHAP"}


@app.post("/predict")
def predecir_riesgo(datos: PacienteInput, db: Session = Depends(get_db)):
    try:
        df_entrada = pd.DataFrame([datos.model_dump()])[columnas]
        datos_escalados = scaler.transform(df_entrada)

        probabilidad = float(modelo.predict_proba(datos_escalados)[0, 1])
        prediccion = int(probabilidad >= 0.5)

        if probabilidad >= 0.65:
            nivel = "Alto"
        elif probabilidad >= 0.35:
            nivel = "Moderado"
        else:
            nivel = "Bajo"

        shap_vals = explainer.shap_values(datos_escalados)
        if isinstance(shap_vals, list):
            valores_shap = shap_vals[1][0]
        else:
            valores_shap = shap_vals[0]

        importancia_variables = {
            col: round(float(val), 4)
            for col, val in zip(columnas, valores_shap)
        }
        importancia_ordenada = dict(
            sorted(importancia_variables.items(), key=lambda x: abs(x[1]), reverse=True)
        )

        registro = PrediccionDiabetes(
            pregnancies=datos.Pregnancies,
            glucose=datos.Glucose,
            blood_pressure=datos.BloodPressure,
            skin_thickness=datos.SkinThickness,
            insulin=datos.Insulin,
            bmi=datos.BMI,
            diabetes_pedigree_function=datos.DiabetesPedigreeFunction,
            age=datos.Age,
            probabilidad_riesgo=round(probabilidad, 4),
            diagnostico_predicho=prediccion,
            nivel_riesgo=nivel
        )

        try:
            db.add(registro)
            db.commit()
            db.refresh(registro)
            registro_id = registro.id
        except Exception:
            db.rollback()
            registro_id = None

        return {
            "id_registro": registro_id,
            "probabilidad_riesgo": round(probabilidad, 4),
            "diagnostico_predicho": prediccion,
            "nivel_riesgo": nivel,
            "explicacion_shap": importancia_ordenada
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))