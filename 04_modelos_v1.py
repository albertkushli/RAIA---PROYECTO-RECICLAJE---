# -*- coding: utf-8 -*-
"""Fase 4: iteración 1 - entrenamiento y comparativa de NB, Regresión Logística y Random Forest."""

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

import config


def main():
    # 1. CARGA Y DIVISIÓN ESTRATIFICADA (80% Train / 20% Test)
    df = pd.read_csv(config.CSV_BALANCEADO)
    X = df["descripcion"]
    y = df["contenedor"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=config.RANDOM_STATE, stratify=y
    )
    print(f"Train: {len(X_train)} muestras | Test: {len(X_test)} muestras\n")

    # 2. TRAIN MODELS
    modelos = {
        "Multinomial Naive Bayes": MultinomialNB(),
        "Regresión Logística": LogisticRegression(
            max_iter=1000, C=2.0, random_state=config.RANDOM_STATE
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, random_state=config.RANDOM_STATE
        ),
    }

    resultados = []
    pipelines_entrenados = {}

    for nombre, clf in modelos.items():
        pipe = Pipeline([("tfidf", config.crear_tfidf(sublinear_tf=False)), ("modelo", clf)])
        pipe.fit(X_train, y_train)
        pipelines_entrenados[nombre] = pipe

        y_pred = pipe.predict(X_test)
        resultados.append({
            "Modelo": nombre,
            "Accuracy": accuracy_score(y_test, y_pred),
            "F1-Score Macro": f1_score(y_test, y_pred, average="macro"),
        })

    df_resultados = pd.DataFrame(resultados).sort_values(by="F1-Score Macro", ascending=False)
    print("=== COMPARATIVA DE MODELOS (Fase: Evaluate Models) ===")
    print(df_resultados.to_string(index=False))

    mejor_nombre = df_resultados.iloc[0]["Modelo"]
    mejor_modelo = pipelines_entrenados[mejor_nombre]
    y_pred_mejor = mejor_modelo.predict(X_test)

    print(f"\n=== INFORME DETALLADO DEL GANADOR: {mejor_nombre} ===")
    print(classification_report(y_test, y_pred_mejor))

    # 3. MATRIZ DE CONFUSIÓN
    etiquetas = sorted(y.unique())
    cm = confusion_matrix(y_test, y_pred_mejor, labels=etiquetas)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=etiquetas, yticklabels=etiquetas)
    plt.title(f"Matriz de Confusión - {mejor_nombre}")
    plt.xlabel("Predicción del Modelo")
    plt.ylabel("Contenedor Real")
    plt.tight_layout()
    ruta_fig = config.FIGURAS_DIR / "matriz_confusion.png"
    plt.savefig(ruta_fig, dpi=150)
    plt.close()
    print(f"Matriz de confusión guardada en {ruta_fig}\n")

    # 4. EXPLICABILIDAD: TOP 5 PALABRAS POR CONTENEDOR (Regresión Logística)
    pipe_lr = pipelines_entrenados["Regresión Logística"]
    vocabulario = np.array(pipe_lr.named_steps["tfidf"].get_feature_names_out())
    coeficientes = pipe_lr.named_steps["modelo"].coef_
    clases_lr = pipe_lr.named_steps["modelo"].classes_

    print("=== TOP 5 PALABRAS CON MÁS PESO POR CONTENEDOR ===")
    for idx, clase in enumerate(clases_lr):
        top_indices = np.argsort(coeficientes[idx])[-5:][::-1]
        print(f"- {clase:13s}: {', '.join(vocabulario[top_indices])}")

    # 5. DEPLOY
    joblib.dump(mejor_modelo, config.MODELO_V1)
    print(f"\nModelo exportado en {config.MODELO_V1}")

    print("\n=== PRUEBA EN DIRECTO CON CASOS REALES Y TRAMPA ===")
    predicciones = mejor_modelo.predict(config.EJEMPLOS_TEST)
    probabilidades = mejor_modelo.predict_proba(config.EJEMPLOS_TEST).max(axis=1)
    for texto, cont, prob in zip(config.EJEMPLOS_TEST, predicciones, probabilidades):
        print(f"'{texto}'  -->  {cont} (confianza: {prob:.1%})")


if __name__ == "__main__":
    main()
