"""Demo: imagen de un residuo -> material -> clasificador de contenedores.

Uso:
    python predecir_imagen.py "foto.jpg"
"""

import argparse
from pathlib import Path

import joblib
import numpy as np
import torch
from PIL import Image, ImageOps
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

import config
from predecir import cargar_predictor

MATERIALES = {
    "cardboard": "carton",
    "glass": "vidrio",
    "metal": "metal",
    "paper": "papel",
    "plastic": "plastico",
    "trash": "basura general",
}

# El resto de materiales no identifica un residuo suficientemente concreto.
DESCRIPCIONES = {"cardboard": "carton", "paper": "papel"}


def cargar_extractor():
    pesos = MobileNet_V3_Small_Weights.IMAGENET1K_V1
    red = mobilenet_v3_small(weights=pesos)
    red.classifier = torch.nn.Identity()
    return red.eval(), pesos.transforms()


def reconocer_imagen(ruta, red, transformar, clasificador):
    with Image.open(ruta) as imagen:
        entrada = transformar(ImageOps.exif_transpose(imagen).convert("RGB"))
    with torch.inference_mode():
        caracteristicas = red(entrada.unsqueeze(0)).numpy()
    probabilidades = clasificador.predict_proba(caracteristicas)[0]
    indice = int(np.argmax(probabilidades))
    return str(clasificador.classes_[indice]), float(probabilidades[indice])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("imagen", type=Path)
    parser.add_argument("--modelo-texto", default="svm",
                        choices=["ensemble", "svm", "beto", "svm_v3", "beto_v3"])
    args = parser.parse_args()
    if not args.imagen.is_file():
        parser.error(f"No existe la imagen: {args.imagen}")
    if not config.MODELO_IMAGENES.is_file():
        parser.error("Primero ejecuta: python 10_modelo_imagenes.py")

    torch.set_num_threads(min(4, torch.get_num_threads()))
    clasificador = joblib.load(config.MODELO_IMAGENES)
    red, transformar = cargar_extractor()
    clase, puntuacion = reconocer_imagen(args.imagen, red, transformar, clasificador)
    print(f"Material reconocido: {MATERIALES[clase]} (puntuacion: {puntuacion:.1%})")
    print("Demo: el modelo siempre elige una de las seis clases de TrashNet.")

    descripcion = DESCRIPCIONES.get(clase)
    if descripcion is None:
        print("No se propone contenedor: falta identificar el objeto concreto, no solo el material.")
        return

    predictor = cargar_predictor(args.modelo_texto)
    clases, probabilidades = predictor(descripcion)
    indice = int(np.argmax(probabilidades))
    print(f"Texto enviado al modelo actual: {descripcion}")
    print(f"Contenedor propuesto: {clases[indice]} (puntuacion: {probabilidades[indice]:.1%})")
    print("Se presupone papel/carton limpio; revisa el resultado si esta sucio.")


if __name__ == "__main__":
    main()
