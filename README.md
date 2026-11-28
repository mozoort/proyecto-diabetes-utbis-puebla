# Sistema Preventivo de Riesgo de Diabetes (UTBIS Puebla)

## 1. Contexto en Puebla y Criterio SEAES
- **Contexto:** Tamizaje preventivo de riesgo metabólico/diabetes orientado a apoyar la prevención en el contexto de Puebla (utilizando un dataset clínico de referencia para entrenamiento y validación).
- **Criterio SEAES rector:** **Responsabilidad social**, ofreciendo una herramienta accesible de orientación preventiva y explicable (`XGBoost + SHAP`) sin sustituir la valoración médica profesional.

## 2. Gobernanza Ética y Privacidad
- **Privacidad:** No se recaban datos personales identificables (nombre, CURP, teléfono o dirección); solo variables clínicas para estimar el riesgo y registrar la consulta.
- **Alcance:** Herramienta de apoyo preventivo y tamizaje, no diagnóstico médico definitivo.

## 3. Data Warehouse, Métricas y Despliegue
- **Data Warehouse (Google Drive):** `DataWarehouse_Diabetes_UTBIS` organizado en `raw/`, `processed/` y `artifacts/`.
- **Métricas del modelo:** Accuracy `0.7597`, F1-Score `0.6263`, ROC-AUC `0.8283` y CV ROC-AUC (5-folds) `0.8197`.
- **Arquitectura:** FastAPI + PostgreSQL (`diabetes_db`) + Streamlit (`XGBoost + SHAP`) desplegada en AWS EC2.