# -*- coding: utf-8 -*-
"""Fase 1: descarga de productos españoles desde la API de Open Food Facts."""

import time

import pandas as pd
import requests

import config

URL = "https://es.openfoodfacts.org/api/v2/search"
HEADERS = {"User-Agent": "ProyectoRAIA_ML/1.0 (contacto_proyecto@raia.edu)"}


def main():
    productos = []
    for pagina in range(1, 11):
        params = {
            "countries_tags_en": "spain",
            "fields": "code,product_name,brands,packaging,packaging_tags",
            "page_size": 100,
            "page": pagina,
        }
        try:
            resp = requests.get(URL, params=params, headers=HEADERS, timeout=30)
        except requests.RequestException as e:
            print(f"Página {pagina}: error de red ({e})")
            continue
        if resp.status_code == 200 and resp.text.strip():
            productos.extend(resp.json().get("products", []))
        print(f"Página {pagina}: {len(productos)} productos acumulados")
        time.sleep(0.5)

    if not productos:
        print("No se descargó ningún producto; se mantiene el CSV existente.")
        return

    pd.DataFrame(productos).to_csv(config.CSV_OFF_BRUTO, index=False)
    print(f"Descargado: {len(productos)} filas -> {config.CSV_OFF_BRUTO}")


if __name__ == "__main__":
    main()
