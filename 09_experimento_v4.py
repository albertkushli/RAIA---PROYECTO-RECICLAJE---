# -*- coding: utf-8 -*-
"""Fase 9: experimento final con el dataset v4.

Para cada semilla:
  1. Divide las frases REALES en 70% train / 10% validación / 20% test (estratificado).
  2. Añade las frases de plantilla SOLO al train (val y test son 100% reales).
  3. Entrena SVM calibrado y BETO (la mejor época se elige con VALIDACIÓN, no con test).
  4. Ensemble: media de las probabilidades de SVM y BETO.
  5. Guarda métricas y fallos del test.
Al final muestra media ± desviación por modelo. Los modelos de la primera semilla
se guardan para usarlos en predecir.py.

Uso:
    python 09_experimento_v4.py                      # semillas 42 7 2024, 8 épocas
    python 09_experimento_v4.py --seeds 42 --epochs 3
    python 09_experimento_v4.py --solo-svm           # rápido, sin BETO
"""

import argparse
import shutil

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

import config

MAX_LENGTH = 32  # Las descripciones son cortas; con relleno dinámico apenas se usa


def dividir(df, seed):
    reales = df[df["origen"] == "real"]
    plantillas = df[df["origen"] == "plantilla"]
    train_r, test = train_test_split(
        reales, test_size=0.20, random_state=seed, stratify=reales["contenedor"]
    )
    # 0.125 del 80% restante = 10% del total
    train_r, val = train_test_split(
        train_r, test_size=0.125, random_state=seed, stratify=train_r["contenedor"]
    )
    evaluacion = set(val["descripcion"]) | set(test["descripcion"])
    plantillas = plantillas[~plantillas["descripcion"].isin(evaluacion)]
    train = pd.concat([train_r, plantillas]).sample(frac=1, random_state=seed)
    return train_r, train, val, test


def entrenar_svm(train, seed):
    modelo = Pipeline([
        ("tfidf", config.crear_tfidf()),
        ("modelo", CalibratedClassifierCV(LinearSVC(C=1.0, random_state=seed))),
    ])
    modelo.fit(train["descripcion"], train["contenedor"])
    return modelo


def entrenar_beto(train, val, clases, seed, args):
    import torch
    from datasets import Dataset
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        DataCollatorWithPadding,
        Trainer,
        TrainingArguments,
    )

    label2id = {c: i for i, c in enumerate(clases)}
    tokenizer = AutoTokenizer.from_pretrained(config.BETO_MODEL_NAME)

    def a_dataset(df):
        ds = Dataset.from_dict({
            "descripcion": df["descripcion"].tolist(),
            "label": [label2id[c] for c in df["contenedor"]],
        })
        return ds.map(
            lambda b: tokenizer(b["descripcion"], truncation=True, max_length=MAX_LENGTH),
            batched=True,
            remove_columns=["descripcion"],
        )

    torch.manual_seed(seed)
    model = AutoModelForSequenceClassification.from_pretrained(
        config.BETO_MODEL_NAME,
        num_labels=len(clases),
        id2label=dict(enumerate(clases)),
        label2id=label2id,
    )

    training_args = TrainingArguments(
        output_dir=str(config.BETO_V4_CHECKPOINTS_DIR),
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        learning_rate=args.lr,
        warmup_steps=int(0.1 * args.epochs * np.ceil(len(train) / 16)),  # 10% de los pasos
        per_device_train_batch_size=16,
        per_device_eval_batch_size=64,
        num_train_epochs=args.epochs,
        weight_decay=0.01,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",  # Más estable que accuracy con una validación pequeña
        greater_is_better=False,
        logging_strategy="epoch",
        report_to="none",
        seed=seed,
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=a_dataset(train),
        eval_dataset=a_dataset(val),
        data_collator=DataCollatorWithPadding(tokenizer),
    )
    trainer.train()

    def predecir_proba(df):
        logits = trainer.predict(a_dataset(df)).predictions
        e = np.exp(logits - logits.max(axis=1, keepdims=True))
        return e / e.sum(axis=1, keepdims=True)

    return trainer, tokenizer, predecir_proba


def metricas(y_true, y_pred):
    return accuracy_score(y_true, y_pred), f1_score(y_true, y_pred, average="macro")


def guardar_matriz(y_true, y_pred, clases, titulo, ruta):
    cm = confusion_matrix(y_true, y_pred, labels=clases)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Purples", xticklabels=clases, yticklabels=clases)
    plt.title(titulo)
    plt.xlabel("Predicción del Modelo")
    plt.ylabel("Contenedor Real")
    plt.tight_layout()
    plt.savefig(ruta, dpi=150)
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 7, 2024])
    parser.add_argument("--epochs", type=float, default=8)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--solo-svm", action="store_true")
    args = parser.parse_args()

    df = pd.read_csv(config.CSV_V4)
    clases = sorted(df["contenedor"].unique())
    resultados, errores = [], []

    for i, seed in enumerate(args.seeds):
        primera = i == 0
        train_r, train, val, test = dividir(df, seed)
        print(f"\n######## SEMILLA {seed} ########")
        print(f"Train: {len(train)} ({len(train_r)} reales + {len(train) - len(train_r)} plantillas)"
              f" | Val: {len(val)} | Test: {len(test)} (solo reales)")

        y_test = test["contenedor"].to_numpy()
        preds = {}

        # SVM sin plantillas: sirve para medir cuánto aportan las plantillas
        svm_base = entrenar_svm(train_r, seed)
        preds["SVM (solo reales)"] = svm_base.predict(test["descripcion"])

        svm = entrenar_svm(train, seed)
        assert list(svm.classes_) == clases
        p_svm = svm.predict_proba(test["descripcion"])
        preds["SVM"] = np.array(clases)[p_svm.argmax(1)]

        if not args.solo_svm:
            trainer, tokenizer, beto_proba = entrenar_beto(train, val, clases, seed, args)
            p_beto = beto_proba(test)
            preds["BETO"] = np.array(clases)[p_beto.argmax(1)]
            p_ens = (p_svm + p_beto) / 2
            preds["Ensemble SVM+BETO"] = np.array(clases)[p_ens.argmax(1)]

            if primera:
                trainer.save_model(str(config.BETO_V4_DIR))
                tokenizer.save_pretrained(config.BETO_V4_DIR)
                guardar_matriz(y_test, preds["Ensemble SVM+BETO"], clases,
                               f"Matriz de Confusión - Ensemble v4 (semilla {seed})",
                               config.FIGURAS_DIR / "matriz_confusion_v4_ensemble.png")
            shutil.rmtree(config.BETO_V4_CHECKPOINTS_DIR, ignore_errors=True)

        if primera:
            joblib.dump(svm, config.MODELO_SVM_V4)

        print(f"\n{'Modelo':22s} | Accuracy | F1-Macro")
        for nombre, y_pred in preds.items():
            acc, f1 = metricas(y_test, y_pred)
            resultados.append({"seed": seed, "modelo": nombre, "accuracy": acc, "f1_macro": f1})
            print(f"{nombre:22s} | {acc:8.1%} | {f1:8.1%}")
            for texto, real, pred in zip(test["descripcion"], y_test, y_pred):
                if real != pred:
                    errores.append({"seed": seed, "modelo": nombre, "descripcion": texto,
                                    "real": real, "prediccion": pred})

    df_res = pd.DataFrame(resultados)
    df_res.to_csv(config.RESULTADOS_V4, index=False)
    df_err = pd.DataFrame(errores)
    df_err.to_csv(config.CSV_ERRORES_V4, index=False, encoding="utf-8")

    orden = list(dict.fromkeys(df_res["modelo"]))
    resumen = df_res.groupby("modelo")[["accuracy", "f1_macro"]].agg(["mean", "std"]).loc[orden]
    print(f"\n=== RESUMEN ({len(args.seeds)} semillas: {args.seeds}) ===")
    for modelo, fila in resumen.iterrows():
        std_acc = 0 if np.isnan(fila[("accuracy", "std")]) else fila[("accuracy", "std")]
        std_f1 = 0 if np.isnan(fila[("f1_macro", "std")]) else fila[("f1_macro", "std")]
        print(f"{modelo:22s} | Accuracy {fila[('accuracy', 'mean')]:.1%} ± {std_acc:.1%}"
              f" | F1-Macro {fila[('f1_macro', 'mean')]:.1%} ± {std_f1:.1%}")

    mejor = orden[-1]
    err_mejor = df_err[df_err["modelo"] == mejor]
    if not err_mejor.empty:
        print(f"\n=== CONFUSIONES MÁS FRECUENTES ({mejor}, todas las semillas) ===")
        print(err_mejor.groupby(["real", "prediccion"]).size()
              .sort_values(ascending=False).head(8).to_string())
        print(f"\n=== FALLOS DE {mejor} (semilla {args.seeds[0]}) ===")
        print(err_mejor[err_mejor["seed"] == args.seeds[0]][["descripcion", "real", "prediccion"]]
              .to_string(index=False))

    print(f"\nResultados: {config.RESULTADOS_V4}\nFallos: {config.CSV_ERRORES_V4}")


if __name__ == "__main__":
    main()
