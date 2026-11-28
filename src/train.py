import os
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, confusion_matrix, classification_report
from xgboost import XGBClassifier

# 1. EXTRACCIÓN DE DATOS (ETL)
os.makedirs("data", exist_ok=True)
os.makedirs("models", exist_ok=True)

ruta_csv = "data/diabetes.csv"
if not os.path.exists(ruta_csv):
    url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"
    columnas = ["Pregnancies", "Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI", "DiabetesPedigreeFunction", "Age", "Outcome"]
    df = pd.read_csv(url, names=columnas)
    df.to_csv(ruta_csv, index=False)
else:
    df = pd.read_csv(ruta_csv)

print(f"Dataset cargado exitosamente: {df.shape[0]} registros, {df.shape[1]} columnas.")

# 2. TRANSFORMACIÓN Y LIMPIEZA
cols_con_ceros = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
for col in cols_con_ceros:
    df[col] = df[col].replace(0, np.nan)
    df[col] = df[col].fillna(df[col].median())

X = df.drop("Outcome", axis=1)
y = df["Outcome"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 3. ENTRENAMIENTO DEL MODELO (XGBoost)
modelo = XGBClassifier(
    n_estimators=100,
    max_depth=4,
    learning_rate=0.05,
    random_state=42,
    eval_metric="logloss"
)
modelo.fit(X_train_scaled, y_train)

# 4. EVALUACIÓN Y MÉTRICAS
y_pred = modelo.predict(X_test_scaled)
y_prob = modelo.predict_proba(X_test_scaled)[:, 1]
cv_scores = cross_val_score(modelo, X_train_scaled, y_train, cv=5, scoring="roc_auc")

print("\n--- MÉTRICAS DE EVALUACIÓN DEL MODELO ---")
print(f"Accuracy:  {accuracy_score(y_test, y_pred):.4f}")
print(f"F1-Score:  {f1_score(y_test, y_pred):.4f}")
print(f"ROC-AUC:   {roc_auc_score(y_test, y_prob):.4f}")
print(f"CV ROC-AUC (5-folds): {cv_scores.mean():.4f}")
print("\nMatriz de Confusión:")
print(confusion_matrix(y_test, y_pred))
print("\nReporte de Clasificación:")
print(classification_report(y_test, y_pred))

# 5. GUARDADO DE ARTEFACTOS SERIALIZADOS
joblib.dump(modelo, "models/modelo_diabetes_xgb.joblib")
joblib.dump(scaler, "models/scaler_diabetes.joblib")
joblib.dump(list(X.columns), "models/columnas.joblib")
print("\nArtefactos guardados correctamente en la carpeta 'models/'.")
