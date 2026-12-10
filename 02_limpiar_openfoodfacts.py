# -*- coding: utf-8 -*-
"""Fase 2: exploración, limpieza y mapeo de envases a contenedores españoles."""

import re

import pandas as pd

import config

VIDRIO = ["glass", "verre", "vidrio", "glas", "bocal", "staklo", "jar", "botella-de-vidrio"]
AMARILLO = [
    "plastic", "plastique", "plastico", "plastik", "kunststoff", "pet", "hdpe", "pp-",
    "ldpe", "tetra-pak", "tetra-brik", "composite-carton", "brique", "brick",
    "aluminium", "aluminum", "metal", "steel", "can", "lata", "sachet", "film",
    "bag", "bolsa", "pot", "tray", "barquette", "tube",
]
AZUL = [
    "cardboard", "carton", "cartão", "paper", "papier", "papel", "carta", "pappe",
    "box", "boite", "caja", "etui", "envelope",
]


def mapear_contenedor(tags):
    """El orden es clave: Vidrio -> Verde; Plástico/Metal/Brik -> Amarillo; Cartón/Papel -> Azul."""
    t = str(tags).lower()
    # Vidrio primero: aunque lleve tapa metálica, el tarro va al Verde
    if any(p in t for p in VIDRIO):
        return "Verde"
    # Amarillo antes que Azul porque los briks llevan 'cardboard'
    if any(p in t for p in AMARILLO):
        return "Amarillo"
    if any(p in t for p in AZUL):
        return "Azul"
    # Etiquetas inútiles como 'en:green-dot' o 'unknown-packaging'
    return None


def limpiar_descripcion(nombre):
    texto = re.sub(
        r"\b\d+\s*(g|gr|kg|ml|cl|l|uds|x\d+)\b", "", str(nombre), flags=re.IGNORECASE
    ).strip()
    texto = re.sub(r"[^\w\sáéíóúÁÉÍÓÚñÑ]", " ", texto)
    return re.sub(r"\s+", " ", texto).strip()


def main():
    # 1. EXPLORE
    df = pd.read_csv(config.CSV_OFF_BRUTO)
    print("=== 1. EXPLORACIÓN INICIAL (EDA) ===")
    print(f"Total de filas en bruto: {len(df)}")
    print(f"Nulos por columna:\n{df.isnull().sum()}\n")

    # 2. CLEAN
    df_clean = df.dropna(subset=["product_name", "packaging_tags"]).copy()
    # Textos basura anormalmente largos (ej. ingredientes colados en packaging)
    df_clean = df_clean[df_clean["packaging_tags"].str.len() < 250]
    # Descartamos nombres sin caracteres latinos (ej. cirílico)
    df_clean = df_clean[
        df_clean["product_name"].str.contains(r"[a-zA-ZáéíóúÁÉÍÓÚñÑ]", regex=True)
    ]
    df_clean["descripcion"] = df_clean["product_name"].apply(limpiar_descripcion)

    # 3. TARGET ENGINEERING
    df_clean["contenedor"] = df_clean["packaging_tags"].apply(mapear_contenedor)
    df_clean = df_clean.dropna(subset=["contenedor"])

    df_final = df_clean[["descripcion", "contenedor"]].drop_duplicates()

    print("=== 2. RESULTADO TRAS LIMPIEZA ===")
    print(f"Filas válidas finales: {len(df_final)}")
    print(f"\nDistribución por contenedor:\n{df_final['contenedor'].value_counts()}")

    df_final.to_csv(config.CSV_OFF_LIMPIO, index=False, encoding="utf-8")
    print(f"\nArchivo guardado en {config.CSV_OFF_LIMPIO}")


if __name__ == "__main__":
    main()
