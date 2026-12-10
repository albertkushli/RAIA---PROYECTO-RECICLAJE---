# -*- coding: utf-8 -*-
"""Fase 7: fine-tuning de BETO (BERT en español) y comparativa con el SVM tradicional.

Uso:
    python 07_beto.py              # 5 épocas (como en Colab)
    python 07_beto.py --epochs 2   # prueba rápida en CPU
"""

import argparse
import json

import numpy as np
import torch
import torch.nn.functional as F
from datasets import Dataset
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)

import config
from datos_extra import cargar_dataset_v3

MAX_LENGTH = 64
ACCURACY_SVM_POR_DEFECTO = 0.821  # Resultado obtenido en Colab con 06_modelo_v3_svm.py


def predecir_contenedor_beto(texto, model, tokenizer, clases, device):
    inputs = tokenizer(texto, return_tensors="pt", truncation=True,
                       max_length=MAX_LENGTH, padding=True)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        probs = F.softmax(model(**inputs).logits, dim=-1).cpu().numpy()[0]
    idx_max = int(np.argmax(probs))
    return clases[idx_max], float(probs[idx_max])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=float, default=5)
    args = parser.parse_args()

    # 1. Dataset v3 consolidado
    df_v3 = cargar_dataset_v3().drop_duplicates().reset_index(drop=True)

    # 2. Codificar etiquetas
    label_encoder = LabelEncoder()
    df_v3["label"] = label_encoder.fit_transform(df_v3["contenedor"])
    clases = list(label_encoder.classes_)

    # 3. Train / test (80% / 20%)
    train_df, test_df = train_test_split(
        df_v3, test_size=0.20, random_state=config.RANDOM_STATE, stratify=df_v3["label"]
    )
    train_dataset = Dataset.from_pandas(train_df[["descripcion", "label"]], preserve_index=False)
    test_dataset = Dataset.from_pandas(test_df[["descripcion", "label"]], preserve_index=False)

    # 4. Tokenización con BETO
    tokenizer = AutoTokenizer.from_pretrained(config.BETO_MODEL_NAME)

    def tokenize_function(examples):
        return tokenizer(examples["descripcion"], padding="max_length",
                         truncation=True, max_length=MAX_LENGTH)

    tokenized_train = train_dataset.map(tokenize_function, batched=True)
    tokenized_test = test_dataset.map(tokenize_function, batched=True)
    print(f"Dataset tokenizado y listo. Clases: {clases}")

    # 5. Modelo y métricas
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Utilizando dispositivo: {device}")
    model = AutoModelForSequenceClassification.from_pretrained(
        config.BETO_MODEL_NAME,
        num_labels=len(clases),
        id2label=dict(enumerate(clases)),
        label2id={c: i for i, c in enumerate(clases)},
    )
    model.to(device)

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        return {"accuracy": accuracy_score(labels, np.argmax(logits, axis=-1))}

    # 6. Entrenamiento
    training_args = TrainingArguments(
        output_dir=str(config.BETO_CHECKPOINTS_DIR),
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        learning_rate=2e-5,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=16,
        num_train_epochs=args.epochs,
        weight_decay=0.01,
        load_best_model_at_end=True,
        metric_for_best_model="accuracy",
        logging_steps=10,
        report_to="none",
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_train,
        eval_dataset=tokenized_test,
        compute_metrics=compute_metrics,
    )
    trainer.train()

    eval_results = trainer.evaluate()
    print("\n=== RESULTADO FINAL DE BETO ===")
    print(f"Accuracy en Test: {eval_results['eval_accuracy']:.1%}")

    # 7. Guardar modelo (las clases quedan en config.json -> id2label)
    model.save_pretrained(config.BETO_DIR)
    tokenizer.save_pretrained(config.BETO_DIR)
    np.save(config.BETO_DIR / "classes.npy", np.array(clases))
    print(f"Modelo guardado en {config.BETO_DIR}")

    # 8. Prueba en directo
    model.eval()
    print("\n=== PRUEBA EN DIRECTO CON MODELO DE DEEP LEARNING (BETO) ===")
    for texto in config.EJEMPLOS_TEST:
        pred, conf = predecir_contenedor_beto(texto, model, tokenizer, clases, device)
        print(f"'{texto}'  -->  {pred} (confianza: {conf:.1%})")

    # 9. Comparativa con el SVM tradicional
    y_verdadero = test_df["contenedor"].tolist()
    y_predicho = [
        predecir_contenedor_beto(t, model, tokenizer, clases, device)[0]
        for t in test_df["descripcion"]
    ]
    accuracy_beto = accuracy_score(y_verdadero, y_predicho)

    accuracy_svm = ACCURACY_SVM_POR_DEFECTO
    if config.METRICAS_V3.exists():
        accuracy_svm = json.loads(config.METRICAS_V3.read_text(encoding="utf-8"))["accuracy"]

    print("\n===============================================")
    print(f"  ACCURACY SVM TRADICIONAL (v3):  {accuracy_svm:.1%}")
    print(f"  ACCURACY MODELO BETO (DL):      {accuracy_beto:.1%}")
    print("===============================================")
    if accuracy_beto > accuracy_svm:
        print(f"¡BETO supera al modelo tradicional por {accuracy_beto - accuracy_svm:.1%}!")
    else:
        print("El clasificador tradicional sigue siendo competitivo o el dataset es "
              "pequeño para ver todo el potencial de BETO.")

    print("\nReporte de Clasificación Detallado de BETO:")
    print(classification_report(y_verdadero, y_predicho))


if __name__ == "__main__":
    main()
