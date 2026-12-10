# -*- coding: utf-8 -*-
"""Fase 6: iteración 3 - Linear SVM calibrado sobre el dataset v3 (modelo tradicional final)."""

import json

import joblib
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

import config
from datos_extra import cargar_dataset_v3


def main():
    df_v3 = (
        cargar_dataset_v3()
        .sample(frac=1, random_state=config.RANDOM_STATE)
        .reset_index(drop=True)
    )

    X_train, X_test, y_train, y_test = train_test_split(
        df_v3["descripcion"],
        df_v3["contenedor"],
        test_size=0.20,
        random_state=config.RANDOM_STATE,
        stratify=df_v3["contenedor"],
    )

    # LinearSVC (el ganador) calibrado para obtener probabilidades
    modelo_v3 = Pipeline([
        ("tfidf", config.crear_tfidf()),
        ("modelo", CalibratedClassifierCV(LinearSVC(C=1.0, random_state=config.RANDOM_STATE))),
    ])

    modelo_v3.fit(X_train, y_train)
    y_pred = modelo_v3.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average="macro")

    print(f"=== ITERACIÓN 3 (Linear SVM Calibrado): Accuracy {acc:.1%} | F1-Macro {f1:.1%} ===")
    print(classification_report(y_test, y_pred))

    joblib.dump(modelo_v3, config.MODELO_V3)
    config.METRICAS_V3.write_text(
        json.dumps({"accuracy": acc, "f1_macro": f1}, indent=2), encoding="utf-8"
    )
    print(f"Modelo guardado en {config.MODELO_V3}\n")

    print("=== PRUEBA DE LOS 6 CASOS EN DIRECTO ===")
    for texto in config.EJEMPLOS_TEST:
        pred = modelo_v3.predict([texto])[0]
        prob = modelo_v3.predict_proba([texto]).max()
        print(f"'{texto}'  -->  {pred} (confianza: {prob:.1%})")


if __name__ == "__main__":
    main()
