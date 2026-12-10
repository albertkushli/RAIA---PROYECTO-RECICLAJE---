# -*- coding: utf-8 -*-
"""Rutas y parámetros compartidos por todos los scripts del proyecto."""

from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODELOS_DIR = BASE_DIR / "modelos"
FIGURAS_DIR = BASE_DIR / "figuras"

for _d in (DATA_DIR, MODELOS_DIR, FIGURAS_DIR):
    _d.mkdir(exist_ok=True)

# Datasets
CSV_OFF_BRUTO = DATA_DIR / "openfoodfacts_bruto.csv"
CSV_OFF_LIMPIO = DATA_DIR / "openfoodfacts_limpio.csv"
CSV_BALANCEADO = DATA_DIR / "dataset_final_balanceado.csv"
CSV_V2 = DATA_DIR / "dataset_v2_mejorado.csv"
CSV_V4 = DATA_DIR / "dataset_v4.csv"
CSV_ERRORES_V4 = DATA_DIR / "errores_v4.csv"

# Modelos
MODELO_V1 = MODELOS_DIR / "modelo_residuos.joblib"
MODELO_V2 = MODELOS_DIR / "modelo_residuos_v2.joblib"
MODELO_V3 = MODELOS_DIR / "modelo_residuos_final.joblib"
METRICAS_V3 = MODELOS_DIR / "metricas_svm_v3.json"
BETO_DIR = MODELOS_DIR / "modelo_beto_residuos"
BETO_CHECKPOINTS_DIR = MODELOS_DIR / "resultados_beto"
BETO_MODEL_NAME = "dccuchile/bert-base-spanish-wwm-cased"

# Iteración 4 (datos mejorados + ensemble)
MODELO_SVM_V4 = MODELOS_DIR / "modelo_svm_v4.joblib"
BETO_V4_DIR = MODELOS_DIR / "modelo_beto_v4"
BETO_V4_CHECKPOINTS_DIR = MODELOS_DIR / "checkpoints_v4"
RESULTADOS_V4 = MODELOS_DIR / "resultados_v4.csv"

# Demo de reconocimiento de imagenes (TrashNet)
TRASHNET_DIR = DATA_DIR / "dataset-resized"
MODELO_IMAGENES = MODELOS_DIR / "modelo_imagenes.joblib"
METRICAS_IMAGENES = MODELOS_DIR / "metricas_imagenes.json"

RANDOM_STATE = 42

# Stopwords mínimas (conservamos palabras clave como 'sin', 'roto', 'sucia' o 'limpia')
STOPWORDS_ES = [
    "de", "la", "el", "en", "y", "a", "los", "las", "un", "una",
    "del", "al", "por", "para", "con", "o",
]

EJEMPLOS_TEST = [
    "botella de vino",
    "brik de leche desnatada",
    "vaso de cristal roto",
    "servilleta de papel sucia de aceite",
    "caja de zapatos de carton",
    "pila alcalina gastada",
]


def crear_tfidf(sublinear_tf: bool = True) -> TfidfVectorizer:
    return TfidfVectorizer(
        ngram_range=(1, 2),  # Unigramas y bigramas (ej. 'vaso cristal')
        strip_accents="unicode",  # Unifica 'cartón' y 'carton'
        sublinear_tf=sublinear_tf,
        stop_words=STOPWORDS_ES,
    )
