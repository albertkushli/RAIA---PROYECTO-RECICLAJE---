"""Entrena la demo visual con TrashNet y MobileNetV3 preentrenada.

Uso:
    python 10_modelo_imagenes.py

Descarga unos 43 MB de imagenes y los pesos de MobileNet la primera vez.
La red se mantiene congelada; se entrena una regresion logistica sobre sus
caracteristicas. No modifica los modelos de texto existentes.
"""

import hashlib
import json
import shutil
import tempfile
import zipfile
from pathlib import Path

import joblib
import numpy as np
import requests
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder

import config
from predecir_imagen import MATERIALES, cargar_extractor

URL_DATASET = (
    "https://huggingface.co/datasets/garythung/trashnet/resolve/main/dataset-resized.zip"
)
SHA256_DATASET = "c060e8abfe5d6de0578ca15be1ed8ad0794a865d333c3473d53d1d9ad6e38b8c"


def descargar_dataset():
    if config.TRASHNET_DIR.is_dir():
        return

    print("Descargando TrashNet (43 MB)...", flush=True)
    with tempfile.TemporaryDirectory(dir=config.DATA_DIR) as temporal:
        temporal = Path(temporal)
        archivo = temporal / "trashnet.zip"
        resumen = hashlib.sha256()
        with requests.get(URL_DATASET, stream=True, timeout=(15, 120)) as respuesta:
            respuesta.raise_for_status()
            with archivo.open("wb") as salida:
                for bloque in respuesta.iter_content(chunk_size=1024 * 1024):
                    salida.write(bloque)
                    resumen.update(bloque)
        if resumen.hexdigest() != SHA256_DATASET:
            raise ValueError("La descarga de TrashNet no coincide con el SHA-256 esperado.")

        with zipfile.ZipFile(archivo) as comprimido:
            # Solo extraemos las fotos esperadas, sin aceptar rutas del ZIP.
            for miembro in comprimido.infolist():
                partes = miembro.filename.split("/")
                if (len(partes) == 3 and partes[0] == "dataset-resized"
                        and partes[1] in MATERIALES
                        and partes[2].lower().endswith(".jpg")):
                    destino = temporal / "dataset-resized" / partes[1] / partes[2]
                    destino.parent.mkdir(parents=True, exist_ok=True)
                    with comprimido.open(miembro) as origen, destino.open("wb") as salida:
                        shutil.copyfileobj(origen, salida)
        carpeta = temporal / "dataset-resized"
        if not all((carpeta / clase).is_dir() for clase in MATERIALES):
            raise ValueError("El ZIP no contiene las seis clases esperadas de TrashNet.")
        shutil.move(str(carpeta), str(config.TRASHNET_DIR))


def main():
    torch.set_num_threads(min(4, torch.get_num_threads()))
    descargar_dataset()
    red, transformar = cargar_extractor()
    dataset = ImageFolder(config.TRASHNET_DIR, transform=transformar)
    if set(dataset.classes) != set(MATERIALES):
        raise ValueError(f"Clases de TrashNet inesperadas: {dataset.classes}")

    etiquetas = np.array([dataset.classes[indice] for indice in dataset.targets])
    train, test = train_test_split(
        np.arange(len(dataset)), test_size=0.20,
        random_state=config.RANDOM_STATE, stratify=etiquetas,
    )
    train, val = train_test_split(
        train, test_size=0.125, random_state=config.RANDOM_STATE,
        stratify=etiquetas[train],
    )

    print(f"Extrayendo caracteristicas de {len(dataset)} imagenes en CPU...", flush=True)
    lotes = []
    with torch.inference_mode():
        for numero, (imagenes, _) in enumerate(DataLoader(dataset, batch_size=32), start=1):
            lotes.append(red(imagenes).numpy())
            if numero % 10 == 0:
                print(f"  {min(numero * 32, len(dataset))}/{len(dataset)}", flush=True)
    caracteristicas = np.concatenate(lotes)

    mejor_modelo = None
    mejor_accuracy = -1.0
    for c in (0.1, 1.0, 10.0):
        modelo = LogisticRegression(C=c, max_iter=2000, random_state=config.RANDOM_STATE)
        modelo.fit(caracteristicas[train], etiquetas[train])
        accuracy = modelo.score(caracteristicas[val], etiquetas[val])
        print(f"C={c}: accuracy de validacion = {accuracy:.1%}", flush=True)
        if accuracy > mejor_accuracy:
            mejor_modelo, mejor_accuracy = modelo, accuracy

    predicciones = mejor_modelo.predict(caracteristicas[test])
    ejemplos_test = {}
    for indice in test:
        clase = etiquetas[indice]
        if clase not in ejemplos_test:
            ruta = Path(dataset.samples[indice][0]).relative_to(config.BASE_DIR)
            ejemplos_test[clase] = str(ruta)
    metricas = {
        "dataset": "https://github.com/garythung/trashnet",
        "extractor": "mobilenet_v3_small / IMAGENET1K_V1 (congelado)",
        "semilla": config.RANDOM_STATE,
        "imagenes": {"train": len(train), "validacion": len(val), "test": len(test)},
        "C": mejor_modelo.C,
        "accuracy_validacion": mejor_accuracy,
        "accuracy_test": accuracy_score(etiquetas[test], predicciones),
        "f1_macro_test": f1_score(etiquetas[test], predicciones, average="macro"),
        "informe_test": classification_report(
            etiquetas[test], predicciones, output_dict=True, zero_division=0,
        ),
        "ejemplos_test": ejemplos_test,
    }
    joblib.dump(mejor_modelo, config.MODELO_IMAGENES)
    config.METRICAS_IMAGENES.write_text(
        json.dumps(metricas, indent=2, ensure_ascii=False), encoding="utf-8",
    )
    print(classification_report(etiquetas[test], predicciones, zero_division=0))
    print(f"Modelo guardado en: {config.MODELO_IMAGENES}")
    print(f"Metricas y fotos de test en: {config.METRICAS_IMAGENES}")
    print('Prueba: python predecir_imagen.py "ruta\\a\\tu_foto.jpg"')


if __name__ == "__main__":
    main()
