# -*- coding: utf-8 -*-
"""Fase 8: dataset v4 = datos reales limpios + ejemplos generados por plantillas.

- Se eliminan las frases derivadas de Open Food Facts ("envase de plastico Der Sahnige"...):
  nombres comerciales en varios idiomas que solo aportaban ruido.
- Se añaden frases sintéticas (plantillas.py) marcadas con origen="plantilla".
  En el experimento (09) estas frases solo se usan para ENTRENAR; validación y test
  contienen únicamente frases reales escritas a mano.
"""

import pandas as pd

import config
from datos_extra import cargar_dataset_v3
from plantillas import generar_plantillas

N_PLANTILLAS_POR_CLASE = 160
# El 05 generó las frases OFF como "<prefijo> <nombre comercial>"
PREFIJOS_OFF = r"^(?:envase de plastico|lata metalica|brik de carton y plastico|tarro o botella de vidrio|caja de carton) "
# Frases escritas a mano que comparten prefijo y deben conservarse
NO_OFF = r"^(?:caja de carton limpia|envase de plastico de )"


def main():
    df_v3 = cargar_dataset_v3().drop_duplicates()
    es_off = df_v3["descripcion"].str.contains(PREFIJOS_OFF, regex=True) & ~df_v3[
        "descripcion"
    ].str.contains(NO_OFF, regex=True)
    print(f"Frases de Open Food Facts eliminadas: {es_off.sum()}")
    print(df_v3[es_off]["descripcion"].head(8).to_string(), "\n")

    reales = df_v3[~es_off].copy()
    # Si una misma frase aparece con dos contenedores distintos, la descartamos
    conflictos = reales.groupby("descripcion")["contenedor"].nunique()
    reales = reales[~reales["descripcion"].isin(conflictos[conflictos > 1].index)]
    reales["origen"] = "real"

    sinteticas = pd.DataFrame(
        generar_plantillas(N_PLANTILLAS_POR_CLASE), columns=["descripcion", "contenedor"]
    )
    sinteticas["origen"] = "plantilla"
    # No repetimos frases que ya existen como datos reales
    sinteticas = sinteticas[~sinteticas["descripcion"].isin(reales["descripcion"])]

    df_v4 = pd.concat([reales, sinteticas], ignore_index=True)
    df_v4.to_csv(config.CSV_V4, index=False, encoding="utf-8")

    print("=== DATASET V4 ===")
    print(pd.crosstab(df_v4["contenedor"], df_v4["origen"], margins=True, margins_name="Total"))
    print("\nEjemplos de plantillas:")
    print(sinteticas.sample(12, random_state=0).to_string(index=False))
    print(f"\nGuardado en {config.CSV_V4}")


if __name__ == "__main__":
    main()
