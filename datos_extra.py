# -*- coding: utf-8 -*-
"""Muestras extra de la iteración 3 (20 Marrón + 20 Gris) y carga del dataset v3."""

import pandas as pd

import config

EXTRA_MARRON = [
    "servilleta sucia", "servilleta de papel usada", "servilleta manchada de comida",
    "papel de cocina sucio", "papel sucio de aceite", "papel manchado de grasa",
    "carton sucio de comida", "servilleta usada", "restos de comida organica",
    "piel de fruta", "cascara de fruta", "sobras del plato", "comida en mal estado",
    "restos vegetales", "hojas y flores secas", "posos de cafe usados",
    "infusion usada", "restos de pan", "huesos y espinas", "cascaras de frutos secos",
]

EXTRA_GRIS = [
    "vaso roto", "copa rota", "plato roto", "taza rota", "ceramica rota",
    "cristal de vaso", "pañal sucio", "toallitas humedas", "colillas de tabaco",
    "bastoncillos de algodon", "compresas y tampones", "arena para gatos",
    "excrementos de perro", "polvo y pelusas", "tiritas y gasas",
    "mascarilla desechable", "cepillo dental", "cuchilla desechable",
    "boligrafo y lapiz", "estropajo y bayeta",
]


def extra_v3() -> pd.DataFrame:
    return pd.concat(
        [
            pd.DataFrame({"descripcion": EXTRA_MARRON, "contenedor": "Marron"}),
            pd.DataFrame({"descripcion": EXTRA_GRIS, "contenedor": "Gris"}),
        ],
        ignore_index=True,
    )


def cargar_dataset_v3() -> pd.DataFrame:
    """Dataset v2 + muestras extra v3 (100 por contenedor)."""
    if not config.CSV_V2.exists():
        raise FileNotFoundError(
            f"No existe {config.CSV_V2}. Ejecuta antes 05_modelos_v2.py"
        )
    df = pd.read_csv(config.CSV_V2)
    return pd.concat([df, extra_v3()], ignore_index=True)
