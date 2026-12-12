

from fastapi import FastAPI, HTTPException, UploadFile, File
from io import BytesIO
from functools import lru_cache
from PIL import Image, UnidentifiedImageError
from predecir import cargar_predictor
import config
from predecir_imagen import cargar_extractor, reconocer_imagen, MATERIALES, DESCRIPCIONES
import torch
from pydantic import BaseModel
from datetime import datetime
from pathlib import Path
import pandas as pd
import joblib
import time

app = FastAPI(
    title="EcoClassify API",
    description="API inteligente de clasificación de residuos",
    version="2.0"
)

BASE_DIR = Path(__file__).resolve().parent

predictor = cargar_predictor("ensemble")
clases_modelo, _ = predictor("botella de vidrio")

@lru_cache(maxsize=1)
def recursos_visuales():
    red, transformar = cargar_extractor()
    return red, transformar, joblib.load(config.MODELO_IMAGENES)

FEEDBACK_FILE = BASE_DIR / "feedback.csv"

contenedores = {
    "Amarillo": {
        "nombre": "Amarillo",
        "icono": "🟡",
        "color": "#EAB308",
        "descripcion": "Envases de plástico, latas y briks.",
        "consejo": "Vacía los envases antes de depositarlos."
    },
    "Verde": {
        "nombre": "Verde",
        "icono": "🟢",
        "color": "#16A34A",
        "descripcion": "Botellas y tarros de vidrio.",
        "consejo": "Retira los tapones y deposítalos por separado."
    },
    "Azul": {
        "nombre": "Azul",
        "icono": "🔵",
        "color": "#2563EB",
        "descripcion": "Papel y cartón.",
        "consejo": "Pliega las cajas y evita el papel sucio."
    },
    "Marron": {
        "nombre": "Marrón",
        "icono": "🟤",
        "color": "#92400E",
        "descripcion": "Residuos orgánicos.",
        "consejo": "Separa los restos de comida de sus envases."
    },
    "Gris": {
        "nombre": "Gris",
        "icono": "⚫",
        "color": "#64748B",
        "descripcion": "Residuos de fracción resto.",
        "consejo": "Deposita los residuos no reciclables de recogida ordinaria."
    },
    "Punto_Limpio": {
        "nombre": "Punto limpio",
        "icono": "♻️",
        "color": "#9333EA",
        "descripcion": "Residuos de recogida especial.",
        "consejo": "Consulta el punto de recogida autorizado para este residuo."
    }
}


def normalizar_clase(clase):

    clase = str(clase).strip()

    equivalencias = {
        "amarillo": "Amarillo",
        "verde": "Verde",
        "azul": "Azul",
        "marron": "Marron",
        "marrón": "Marron",
        "gris": "Gris",
        "punto limpio": "Punto_Limpio",
        "punto_limpio": "Punto_Limpio"
    }

    return equivalencias.get(clase.lower(), clase)


class Residuo(BaseModel):
    descripcion: str


class Feedback(BaseModel):
    descripcion: str
    prediccion: str
    correccion: str
    confianza: float


@app.get("/")
def inicio():

    return {
        "mensaje": "Bienvenido a EcoClassify API",
        "version": "2.0"
    }


@app.get("/health")
def health():

    return {
        "estado": "online",
        "modelo_cargado": True
    }


@app.get("/modelo")
def informacion_modelo():

    return {
        "nombre": "EcoClassify",
        "algoritmo": "Ensemble SVM + BETO",
        "vectorizacion": "TF-IDF + tokenizer BETO",
        "version": "4.0",
        "clases": [
            normalizar_clase(clase)
            for clase in clases_modelo
        ]
    }


@app.get("/contenedores")
def obtener_contenedores():

    return contenedores


@app.post("/predecir")
def predecir(residuo: Residuo):

    descripcion = residuo.descripcion.strip()

    if not descripcion:
        raise HTTPException(
            status_code=400,
            detail="Introduce una descripción válida."
        )

    if len(descripcion) > 300:
        raise HTTPException(
            status_code=400,
            detail="La descripción no puede superar los 300 caracteres."
        )

    inicio = time.perf_counter()

    clases, probabilidades = predictor(descripcion)

    indice = probabilidades.argmax()

    prediccion = normalizar_clase(
        clases[indice]
    )

    confianza = float(probabilidades[indice]) * 100

    tiempo = time.perf_counter() - inicio

    probabilidades_clases = {}

    for clase, probabilidad in zip(
        clases, probabilidades
    ):
        nombre = normalizar_clase(clase)

        probabilidades_clases[nombre] = round(
            float(probabilidad) * 100, 2
        )

    if confianza >= 80:
        nivel_confianza = "Alta"

    elif confianza >= 50:
        nivel_confianza = "Moderada"

    else:
        nivel_confianza = "Baja"

    if prediccion not in contenedores:
        raise HTTPException(
            status_code=500,
            detail="Categoría desconocida en el modelo."
        )

    return {
        "descripcion": descripcion,
        "contenedor": prediccion,
        "confianza": round(confianza, 2),
        "nivel_confianza": nivel_confianza,
        "tiempo": round(tiempo, 6),
        "probabilidades": probabilidades_clases,
        "informacion": contenedores[prediccion]
    }


@app.post("/feedback")
def guardar_feedback(feedback: Feedback):

    prediccion = normalizar_clase(feedback.prediccion)
    correccion = normalizar_clase(feedback.correccion)

    if prediccion not in contenedores:
        raise HTTPException(
            status_code=400,
            detail="Predicción no válida."
        )

    if correccion not in contenedores:
        raise HTTPException(
            status_code=400,
            detail="Corrección no válida."
        )

    if not feedback.descripcion.strip():
        raise HTTPException(
            status_code=400,
            detail="Descripción no válida."
        )

    if not 0 <= feedback.confianza <= 100:
        raise HTTPException(
            status_code=400,
            detail="Confianza no válida."
        )

    nuevo_registro = pd.DataFrame([{
        "fecha": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "descripcion": feedback.descripcion,
        "prediccion": prediccion,
        "correccion": correccion,
        "confianza": feedback.confianza,
        "correcta": prediccion == correccion
    }])

    nuevo_registro.to_csv(
        FEEDBACK_FILE,
        mode="a",
        header=not FEEDBACK_FILE.exists(),
        index=False,
        encoding="utf-8"
    )

    return {
        "mensaje": "Feedback guardado correctamente."
    }


@app.get("/estadisticas")
def estadisticas():

    if not FEEDBACK_FILE.exists():

        return {
            "total_feedback": 0,
            "correctas": 0,
            "incorrectas": 0,
            "porcentaje_correctas": 0
        }

    df = pd.read_csv(FEEDBACK_FILE)

    total = len(df)

    correctas = int(
        (df["prediccion"] == df["correccion"]).sum()
    )

    incorrectas = total - correctas

    porcentaje = (
        correctas / total * 100 if total > 0 else 0
    )

    return {
        "total_feedback": total,
        "correctas": correctas,
        "incorrectas": incorrectas,
        "porcentaje_correctas": round(porcentaje, 2)
    }


@app.post("/predecir-imagen")
def predecir_imagen(archivo: UploadFile = File(...)):
    contenido = archivo.file.read(10 * 1024 * 1024 + 1)
    if len(contenido) > 10 * 1024 * 1024:
        raise HTTPException(413, "La imagen supera los 10 MB.")
    try:
        with Image.open(BytesIO(contenido)) as imagen:
            if imagen.format not in ("JPEG", "PNG") or imagen.width * imagen.height > 25000000:
                raise HTTPException(400, "Usa una imagen JPG o PNG de hasta 25 megapíxeles.")
            imagen.verify()
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError, SyntaxError, ValueError):
        raise HTTPException(400, "Imagen no válida.")
    red, transformar, clasificador = recursos_visuales()
    inicio = time.perf_counter()
    clase, puntuacion = reconocer_imagen(BytesIO(contenido), red, transformar, clasificador)
    descripcion = DESCRIPCIONES.get(clase)
    resultado = predecir(Residuo(descripcion=descripcion)) if descripcion else None
    return {
        "material": MATERIALES[clase],
        "clase": clase,
        "confianza_material": round(puntuacion * 100, 2),
        "resultado": resultado,
        "tiempo": round(time.perf_counter() - inicio, 6),
        "requiere_aclaracion": descripcion is None,
    }
