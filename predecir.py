# -*- coding: utf-8 -*-
"""Predicción interactiva del contenedor con los modelos entrenados.

Uso:
    python predecir.py                               # interactivo (ensemble v4 si existe)
    python predecir.py "botella de vino" "pañal"     # predicción directa
    python predecir.py --modelo svm "pila"           # solo SVM v4
    python predecir.py --modelo beto_v3 "pila"       # BETO de 07_beto.py

Modelos: ensemble, svm, beto (v4, de 09_experimento_v4.py) | svm_v3, beto_v3
"""

import argparse

import numpy as np

import config


def cargar_svm(ruta):
    import joblib

    modelo = joblib.load(ruta)
    return lambda texto: (list(modelo.classes_), modelo.predict_proba([texto])[0])


def cargar_beto(ruta):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(ruta)
    model = AutoModelForSequenceClassification.from_pretrained(ruta).eval()
    clases = [model.config.id2label[i] for i in range(model.config.num_labels)]

    def predecir(texto):
        inputs = tokenizer(texto, return_tensors="pt", truncation=True, max_length=64)
        with torch.no_grad():
            probs = torch.softmax(model(**inputs).logits, dim=-1)[0].numpy()
        return clases, probs

    return predecir


def cargar_predictor(tipo):
    if tipo == "svm_v3":
        return cargar_svm(config.MODELO_V3)
    if tipo == "beto_v3":
        return cargar_beto(config.BETO_DIR)
    if tipo == "svm":
        return cargar_svm(config.MODELO_SVM_V4)
    if tipo == "beto":
        return cargar_beto(config.BETO_V4_DIR)

    svm, beto = cargar_svm(config.MODELO_SVM_V4), cargar_beto(config.BETO_V4_DIR)

    def ensemble(texto):
        clases_s, p_s = svm(texto)
        clases_b, p_b = beto(texto)
        p_b = np.array([p_b[clases_b.index(c)] for c in clases_s])
        return clases_s, (p_s + p_b) / 2

    return ensemble


def main():
    defecto = "ensemble" if config.BETO_V4_DIR.exists() else "svm_v3"
    parser = argparse.ArgumentParser()
    parser.add_argument("--modelo", choices=["ensemble", "svm", "beto", "svm_v3", "beto_v3"],
                        default=defecto)
    parser.add_argument("textos", nargs="*")
    args = parser.parse_args()

    predictor = cargar_predictor(args.modelo)

    def predecir(texto):
        clases, probs = predictor(texto)
        idx = int(np.argmax(probs))
        return clases[idx], float(probs[idx])

    if args.textos:
        for texto in args.textos:
            cont, prob = predecir(texto)
            print(f"'{texto}'  -->  {cont} (confianza: {prob:.1%})")
        return

    print(f"Modelo: {args.modelo}. Escribe un residuo (Enter vacío para salir).")
    while True:
        texto = input("> ").strip()
        if not texto:
            break
        cont, prob = predecir(texto)
        print(f"  --> {cont} (confianza: {prob:.1%})")


if __name__ == "__main__":
    main()
