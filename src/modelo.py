"""Entrenamiento/evaluación de un árbol de decisión supervisado (clasificación)."""
from __future__ import annotations
import json
from pathlib import Path
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (accuracy_score, confusion_matrix, classification_report,
                             precision_score, recall_score, f1_score, ConfusionMatrixDisplay)
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree

RAIZ = Path(__file__).resolve().parents[1]
CSV = RAIZ / "data" / "viajes_simulados.csv"
RESULTADOS = RAIZ / "resultados"
MODELO = RESULTADOS / "modelo_arbol.joblib"
SEMILLA = 42
# Importante: ni id_viaje ni demora_min_simulada entran a X (evita fuga de información).
CATEGORICAS = ["origen", "destino", "congestion"]
NUMERICAS = ["dia_semana", "hora", "lluvia", "pasajeros_estimados", "transbordos", "duracion_base_min"]
CARACTERISTICAS = CATEGORICAS + NUMERICAS
OBJETIVO = "demora_alta"


def validar_datos(df: pd.DataFrame) -> None:
    necesarias = set(CARACTERISTICAS + [OBJETIVO, "id_viaje", "demora_min_simulada"])
    if not necesarias.issubset(df.columns):
        raise ValueError(f"Columnas ausentes: {sorted(necesarias - set(df.columns))}")
    if df[list(necesarias)].isna().any().any():
        raise ValueError("El CSV contiene valores faltantes")
    if not set(df[OBJETIVO].unique()).issubset({0, 1}) or df[OBJETIVO].nunique() != 2:
        raise ValueError("La variable objetivo debe contener las dos clases: 0 y 1")
    if df.id_viaje.duplicated().any():
        raise ValueError("Existen identificadores repetidos")


def separar_datos(df: pd.DataFrame):
    X = df[CARACTERISTICAS].copy()
    y = df[OBJETIVO].astype(int)
    # Los índices originales permiten verificar ausencia de solapamiento.
    return train_test_split(X, y, test_size=0.20, random_state=SEMILLA, stratify=y)


def crear_pipeline() -> Pipeline:
    preprocesamiento = ColumnTransformer([
        ("categoricas", OneHotEncoder(handle_unknown="ignore"), CATEGORICAS),
        ("numericas", "passthrough", NUMERICAS),
    ])
    return Pipeline([
        ("preparar", preprocesamiento),
        ("arbol", DecisionTreeClassifier(max_depth=5, min_samples_leaf=18,
                                        random_state=SEMILLA, class_weight="balanced")),
    ])


def entrenar(csv: Path = CSV, salida: Path = RESULTADOS):
    datos = pd.read_csv(csv, encoding="utf-8-sig")
    validar_datos(datos)
    X_ent, X_prueba, y_ent, y_prueba = separar_datos(datos)
    modelo = crear_pipeline()
    # La validación cruzada se realiza SOLAMENTE con el conjunto de entrenamiento.
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEMILLA)
    cv_f1 = cross_val_score(modelo, X_ent, y_ent, cv=cv, scoring="f1", n_jobs=1)
    modelo.fit(X_ent, y_ent)
    pred = modelo.predict(X_prueba)
    matrix = confusion_matrix(y_prueba, pred, labels=[0, 1])
    medidas = {
        "dataset": "SIMULADO - NO OPERATIVO",
        "cantidad_filas": int(len(datos)), "entrenamiento_filas": int(len(X_ent)),
        "prueba_filas": int(len(X_prueba)), "semilla": SEMILLA,
        "regla_clase_positiva": "demora_min_simulada >= 10 min",
        "accuracy": round(float(accuracy_score(y_prueba, pred)), 4),
        "precision": round(float(precision_score(y_prueba, pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_prueba, pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_prueba, pred, zero_division=0)), 4),
        "f1_validacion_cruzada_promedio": round(float(cv_f1.mean()), 4),
        "f1_validacion_cruzada_desviacion": round(float(cv_f1.std()), 4),
        "matriz_confusion": matrix.tolist(),
        "prevalencia_demora_alta": round(float(datos[OBJETIVO].mean()), 4),
    }
    salida.mkdir(parents=True, exist_ok=True)
    with (salida / "metricas.json").open("w", encoding="utf-8") as f:
        json.dump(medidas, f, indent=2, ensure_ascii=False)
    with (salida / "reporte_clasificacion.txt").open("w", encoding="utf-8") as f:
        f.write(classification_report(y_prueba, pred,
                 target_names=["Sin demora alta", "Demora alta"], zero_division=0))
    joblib.dump(modelo, salida / "modelo_arbol.joblib")

    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ConfusionMatrixDisplay(matrix, display_labels=["No alta", "Alta"]).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title("Matriz de confusión - prueba no vista (simulación)")
    fig.tight_layout()
    fig.savefig(salida / "matriz_confusion.png", dpi=170)
    plt.close(fig)
    nombres = modelo.named_steps["preparar"].get_feature_names_out()
    arbol = modelo.named_steps["arbol"]
    reglas = export_text(arbol, feature_names=list(nombres), max_depth=5)
    (salida / "reglas_arbol.txt").write_text(reglas, encoding="utf-8")
    fig, ax = plt.subplots(figsize=(21, 10))
    plot_tree(arbol, feature_names=nombres, class_names=["No alta", "Alta"],
              filled=True, rounded=True, fontsize=7, ax=ax, max_depth=3)
    fig.suptitle("Árbol de decisión (primeros cuatro niveles) - datos simulados", fontsize=16)
    fig.savefig(salida / "arbol_decision.png", dpi=145, bbox_inches="tight")
    plt.close(fig)
    print(json.dumps(medidas, indent=2, ensure_ascii=False))
    return modelo, medidas


if __name__ == "__main__":
    entrenar()
