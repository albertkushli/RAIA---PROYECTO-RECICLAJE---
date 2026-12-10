# IA Reciclaje – Clasificador de residuos por contenedor

Clasifica la descripción de un residuo en texto (p. ej. *"brik de leche"*) en el contenedor español correspondiente:
**Amarillo, Azul, Verde, Marron, Gris o Punto_Limpio**.

Proyecto migrado desde Google Colab a scripts locales para VS Code.

📖 **Explicación detallada de cada archivo:** [GUIA_DEL_CODIGO.md](GUIA_DEL_CODIGO.md)

## Estructura

```
IA_RECICLAJE/
├── config.py                      # Rutas, stopwords, ejemplos de prueba y TF-IDF común
├── datos_extra.py                 # Muestras extra de la iteración 3 (Marron/Gris)
├── 01_descargar_openfoodfacts.py  # Descarga productos españoles de la API de Open Food Facts
├── 02_limpiar_openfoodfacts.py    # EDA, limpieza y mapeo envase -> contenedor
├── 03_dataset_balanceado.py       # Dataset v1 balanceado (OFF + datos en español)
├── 04_modelos_v1.py               # Iteración 1: Naive Bayes vs Regresión Logística vs Random Forest
├── 05_modelos_v2.py               # Iteración 2: dataset v2 (100/contenedor) + NB / LR / SVM
├── 06_modelo_v3_svm.py            # Iteración 3: Linear SVM calibrado (modelo tradicional final)
├── 07_beto.py                     # Deep Learning: fine-tuning de BETO y comparativa con el SVM
├── plantillas.py                  # Generador de frases sintéticas "{objeto} {estado}"
├── 08_dataset_v4.py               # Dataset v4: datos reales sin ruido de OFF + plantillas
├── 09_experimento_v4.py           # SVM, BETO y ensemble con split 70/10/20 y varias semillas
├── predecir.py                    # Predicción interactiva / por línea de comandos
├── requirements.txt
├── data/                          # CSVs (bruto, limpio, balanceado, v2)
├── modelos/                       # .joblib, métricas y modelo BETO
└── figuras/                       # Matrices de confusión
```

## Instalación

```powershell
cd IA_RECICLAJE
python -m pip install -r requirements.txt
```

### Archivos incluidos en GitHub

Se incluyen el código, los CSV pequeños, las figuras y los modelos ligeros
SVM y visual. No se incluyen las imágenes descargadas de TrashNet ni los
pesos/checkpoints de BETO (cada modelo ocupa unos 419 MB).

La demo de imágenes funciona con el SVM incluido, sin necesitar BETO.
Para usar `--modelo-texto ensemble` tras clonar el repositorio, primero
genera los pesos BETO v4 con `python 09_experimento_v4.py --seeds 42`
(requiere tener preparado `data/dataset_v4.csv`, ya incluido).
Las imágenes de TrashNet se vuelven a descargar al ejecutar
`python 10_modelo_imagenes.py`.

## Ejecución (en orden)

```powershell
python 01_descargar_openfoodfacts.py   # opcional: data/ ya incluye el CSV descargado
python 02_limpiar_openfoodfacts.py
python 03_dataset_balanceado.py
python 04_modelos_v1.py
python 05_modelos_v2.py
python 06_modelo_v3_svm.py
python 07_beto.py                      # 5 épocas; en CPU tarda bastante (usa --epochs 1 para probar)
python 08_dataset_v4.py
python 09_experimento_v4.py            # 3 semillas x (SVM + BETO 8 épocas); usa --solo-svm para probar rápido
```

## Iteración 4: mejora de datos y evaluación rigurosa

- **Análisis de errores:** BETO confundía objetos Gris con Punto_Limpio cuando aparecían
  palabras como *viejo, roto, gastado*, y materiales de Amarillo (*aluminio, film, corcho blanco*).
- **Limpieza:** se eliminan las 75 frases de Open Food Facts con nombres comerciales en
  varios idiomas (*"envase de plastico Der Sahnige"*).
- **Plantillas** (`plantillas.py`): ~890 frases sintéticas `"{objeto} {estado}"`. Los estados
  se reparten entre todas las clases para que el modelo aprenda que decide el objeto, no el
  adjetivo, y se añaden contrastes difíciles (*lata de pintura* vs *lata de refresco*).
- **Evaluación honesta:** split 70/10/20 solo con frases reales en validación y test (las
  plantillas solo se usan para entrenar), mejor época elegida con validación y resultados
  como media ± desviación sobre 3 semillas.
- **Ensemble:** media de las probabilidades de SVM y BETO.

Salidas: `modelos/resultados_v4.csv` (métricas por semilla), `data/errores_v4.csv` (fallos),
`figuras/matriz_confusion_v4_ensemble.png`, `modelos/modelo_svm_v4.joblib` y `modelos/modelo_beto_v4/`.

Cada script lee/escribe en `data/`, `modelos/` y `figuras/`, así que se pueden ejecutar desde cualquier directorio.

## Predecir

```powershell
python predecir.py                              # modo interactivo (ensemble v4)
python predecir.py "botella de vino" "pañal"    # predicción directa
python predecir.py --modelo beto "pila gastada" # solo BETO v4 (también: svm, svm_v3, beto_v3)
```

## Demo sencilla con imágenes

Primera prueba de **foto → material → modelo de texto → contenedor**.
No cambia ni reentrena los modelos de texto.

```powershell
python -m pip install -r requirements.txt
python 10_modelo_imagenes.py
python predecir_imagen.py "C:\ruta\a\foto_carton.jpg"
```

Si `python` no está disponible en Windows, utiliza `py -3.15` (o la versión
de Python que tengas con las dependencias instaladas) en su lugar.

Ejemplo comprobado con una foto del conjunto de test:

```powershell
py -3.15 predecir_imagen.py "data\dataset-resized\cardboard\cardboard290.jpg"
```

Reconoce `carton` y el modelo de texto propone `Azul`. El primer entrenamiento
obtuvo **84,8 % de accuracy global** en las 506 imágenes de test de TrashNet;
no representa la precisión con fotos de móvil fuera de ese dataset.

- **Datos:** [TrashNet, de Gary Thung y Mindy Yang](https://github.com/garythung/trashnet),
  2.527 fotos de cartón, papel, vidrio, plástico, metal y basura general.
  La descarga automática usa el [dataset publicado por su autor](https://huggingface.co/datasets/garythung/trashnet)
  (unos 43 MB); se guarda en `data/dataset-resized/`.
- **Modelo:** MobileNetV3 Small preentrenada en ImageNet como extractor congelado
  y regresión logística para reconocer los seis materiales. Requiere Internet
  para descargar imágenes y pesos la primera vez; las fotos de entrada se procesan
  localmente, no se envían a ningún servicio.
- **Evaluación:** 70 % entrenamiento, 10 % validación para elegir `C` y 20 % test.
  Guarda `modelos/modelo_imagenes.joblib` y `modelos/metricas_imagenes.json`;
  este último incluye métricas y una ruta de foto de test por material.
- **Conexión:** si reconoce cartón o papel, envía ese texto al SVM v4 existente
  y muestra el contenedor propuesto, presuponiendo que está limpio. Se puede usar
  `--modelo-texto ensemble` para utilizar SVM + BETO.
  Para los demás materiales solo muestra el reconocimiento: «plástico» o «vidrio»
  no permiten saber si es un envase.

Para la demo, usa un objeto por foto sobre fondo sencillo, idealmente cartón.
TrashNet se fotografió sobre fondo blanco: el resultado puede empeorar con
fondos reales. El clasificador siempre elige una de sus seis clases, incluso
con objetos desconocidos; la puntuación no garantiza un acierto. Todavía no
reconoce cáscaras de plátano ni objetos concretos dentro de cada material.

Pruebas de preprocesado y conexión al modelo de texto:

```powershell
py -3.15 -m unittest test_predecir_imagen -v
```

## Resultados de referencia

| Modelo                          | Accuracy test |
|---------------------------------|---------------|
| v2 – Regresión Logística        | ~80 %         |
| v3 – Linear SVM calibrado       | ~82 %         |
| BETO v3 (5 épocas)              | ~86 %         |

Iteración 4 (`09_experimento_v4.py`, test solo con frases reales, media ± desviación de 3 semillas):

| Modelo                      | Accuracy      | F1-Macro      |
|-----------------------------|---------------|---------------|
| SVM sin plantillas          | 77,8 % ± 5,4  | 79,1 % ± 4,8  |
| SVM con plantillas          | 90,5 % ± 2,3  | 91,1 % ± 1,9  |
| BETO con plantillas         | 89,5 % ± 2,0  | 89,7 % ± 2,1  |
| **Ensemble SVM + BETO**     | **92,8 % ± 0,6** | **93,0 % ± 0,5** |

Las cifras v2/v3 no son directamente comparables con las de v4: usan otra partición y su test
incluía frases de Open Food Facts.
