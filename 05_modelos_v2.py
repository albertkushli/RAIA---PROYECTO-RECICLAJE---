# -*- coding: utf-8 -*-
"""Fase 5: iteración 2 - dataset v2 enriquecido (100 por contenedor) y comparativa NB / LR / SVM."""

import re
import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

# 1. FEATURE ENGINEERING SOBRE OPEN FOOD FACTS (si existe el CSV en bruto)
filas_off_enriquecidas = []
if config.CSV_OFF_BRUTO.exists():
  df_bruto = pd.read_csv(config.CSV_OFF_BRUTO).dropna(
      subset=["product_name", "packaging_tags"]
  )
  df_bruto = df_bruto[df_bruto["packaging_tags"].str.len() < 250]

  for _, row in df_bruto.iterrows():
    nombre = re.sub(
        r"\b\d+\s*(g|gr|kg|ml|cl|l|uds|x\d+)\b",
        "",
        str(row["product_name"]),
        flags=re.IGNORECASE,
    )
    nombre = re.sub(r"[^\w\sáéíóúÁÉÍÓÚñÑ]", " ", nombre).strip()
    tags = str(row["packaging_tags"]).lower()

    # Filtramos productos con nombres muy cortos o extranjeros obvios
    if len(nombre) < 4 or any(
        w in nombre.lower()
        for w in [
            "sans",
            "avec",
            "aux",
            "noix",
            "flocons",
            "beurre",
            "ohne",
            "mit",
            "datteln",
        ]
    ):
      continue

    if any(p in tags for p in ["glass", "verre", "vidrio", "bocal", "jar"]):
      filas_off_enriquecidas.append(
          {"descripcion": f"tarro o botella de vidrio {nombre}", "contenedor": "Verde"}
      )
    elif any(
        p in tags
        for p in ["tetra-pak", "tetra-brik", "composite-carton", "brique"]
    ):
      filas_off_enriquecidas.append(
          {"descripcion": f"brik de carton y plastico {nombre}", "contenedor": "Amarillo"}
      )
    elif any(
        p in tags
        for p in ["aluminium", "aluminum", "metal", "steel", "can", "lata"]
    ):
      filas_off_enriquecidas.append(
          {"descripcion": f"lata metalica {nombre}", "contenedor": "Amarillo"}
      )
    elif any(
        p in tags
        for p in ["plastic", "plastique", "plastico", "pet", "hdpe", "pp-"]
    ):
      filas_off_enriquecidas.append(
          {"descripcion": f"envase de plastico {nombre}", "contenedor": "Amarillo"}
      )
    elif any(
        p in tags
        for p in ["cardboard", "carton", "paper", "papier", "papel", "box"]
    ):
      filas_off_enriquecidas.append(
          {"descripcion": f"caja de carton {nombre}", "contenedor": "Azul"}
      )

df_off_v2 = pd.DataFrame(filas_off_enriquecidas).drop_duplicates()

# 2. DATASET ESPAÑOL AMPLIADO Y EQUILIBRADO (100 por contenedor)
datos_es = {
    "Amarillo": [
        "brik de leche entero", "tetrabrik de zumo", "brik de caldo", "brik de batido",
        "brik de tomate frito", "brik de nata liquida", "envase tetrabrik",
        "botella de agua de plastico", "botella de refresco de plastico", "garrafa de agua de plastico",
        "botella de aceite de plastico vacia", "botella de suavizante", "bote de detergente liquido",
        "bote de champu de plastico", "bote de gel de ducha", "envase de crema hidratante plastico",
        "envase de yogur de plastico", "tarrina de mantequilla", "tarrina de helado de plastico",
        "bandeja de corcho blanco", "bandeja de porexpan de carne", "bandeja de plastico de fruta",
        "bolsa de plastico del supermercado", "bolsa de patatas fritas", "envoltorio de plastico de galletas",
        "film transparente de cocina", "papel film usado", "malla de plastico de naranjas",
        "red de plastico de patatas", "lata de refresco de cola", "lata de cerveza de aluminio",
        "lata de atun vacia", "lata de conservas metalica", "lata de aceitunas",
        "lata de berberechos", "bote de spray desodorante vacio", "aerosol de laca vacio",
        "papel de aluminio usado", "papel albal arrugado", "bandeja de aluminio de comida",
        "tapa metalica de tarro", "chapa de botella", "tapon de plastico de botella",
        "tapon de corcho sintetico de plastico", "envase de queso rallado", "blister de plastico de pilas",
        "tubo de pasta de dientes vacio", "envase de ketchup de plastico", "bote de mayonesa de plastico",
        "vaso de plastico desechable", "plato de plastico de usar y tirar", "cubiertos de plastico",
        "pajita de plastico", "capsula de cafe de aluminio", "capsula de cafe de plastico",
        "envase de flan de plastico", "botella de lejia vacia", "bote de limpiacristales vacio",
        "envoltorio de chocolatina", "bolsa de congelados de plastico", "envase de embutido en lonchas",
        "tupper de plastico viejo", "fiambrera de plastico", "bote de suavizante vacio",
        "envase de plastico de huevos", "huevera de plastico", "maceta de plastico de vivero",
        "lata de bebida energetica", "lata de melocoton en almibar", "lata de sardinas",
    ],
    "Verde": [
        "botella de vino tinto", "botella de vino blanco", "botella de vino vacia",
        "botella de cava", "botella de champan", "botella de sidra de vidrio",
        "botellin de cerveza de vidrio", "tercio de cerveza de vidrio", "botella de cerveza",
        "botella de vidrio verde", "botella de vidrio transparente", "botella de licor",
        "botella de ginebra", "botella de ron", "botella de whisky", "botella de vermut",
        "botella de aceite de oliva de vidrio", "botella de vinagre de vidrio",
        "botella de zumo de vidrio", "botella de agua de vidrio", "botella de refresco de vidrio",
        "botella de gazpacho de vidrio", "botella de mosto", "tarro de vidrio vacio",
        "tarro de cristal de mermelada", "tarro de miel de vidrio", "tarro de mayonesa de vidrio",
        "tarro de tomate frito de vidrio", "tarro de salsa de vidrio", "tarro de pate de vidrio",
        "tarro de yogur de vidrio", "tarro de compota de vidrio", "tarro de esparragos",
        "tarro de pimientos asados", "tarro de aceitunas de vidrio", "frasco de vidrio vacio",
        "frasco de perfume de vidrio", "frasco de colonia de vidrio", "frasco de crema facial de vidrio",
        "frasco de especias de vidrio", "frasco de alcaparras", "frasco de pepinillos",
        "bote de vidrio de legumbres", "bote de garbanzos de vidrio", "bote de alubias de vidrio",
        "bote de lentejas de vidrio", "bote de conservas de vidrio", "bote de aceitunas de cristal",
        "recipiente de vidrio de comida", "botella de salsa de soja de vidrio",
        "botella de sangria", "tarro de crema de cacao de vidrio", "frasco de jarabe de vidrio",
        "botella de anis", "botella de pacharan", "tarro de bonito en aceite de vidrio",
        "tarro de alcachofas de vidrio", "frasco de aceitunas negras", "botella de tonica de vidrio",
        "tarro de judias verdes de vidrio", "botella de limonada de vidrio", "frasco de vidrio pequeño",
        "tarro de cristal grande", "botella de vidrio sin tapon", "frasco de esencia de vidrio",
        "tarro de pesto de vidrio", "tarro de aceitunas rellenas", "botella de vino rosado",
        "botellin de agua con gas", "frasco de vidrio de conservas",
    ],
    "Azul": [
        "caja de carton limpia", "caja de zapatos de carton", "caja de galletas de carton",
        "caja de cereales de carton", "caja de pasta de carton", "caja de arroz de carton",
        "caja de medicamentos de carton", "caja de pañuelos de carton", "caja de infusiones",
        "caja de bombones de carton", "caja de detergente en polvo de carton", "caja de embalaje",
        "caja de mudanza de carton", "caja de amazon de carton", "caja de pizza limpia sin grasa",
        "carton plegado limpio", "carton ondulado limpio", "plancha de carton limpia",
        "huevera de carton limpia", "tubo de carton de papel higienico", "rollo de carton de cocina",
        "periodico viejo", "diario de papel", "revista vieja", "revista de moda",
        "folleto de publicidad", "catalogo de supermercado", "propaganda de buzon",
        "folio de papel escrito", "hojas de papel impresas", "apuntes en folios",
        "libreta de papel usada", "cuaderno de papel", "agenda de papel vieja",
        "libro viejo sin tapas", "novela de papel", "diccionario viejo",
        "sobre de papel sin ventana", "carta de papel", "bolsa de papel de tienda",
        "bolsa de papel del pan", "bolsa de papel kraft", "papel de regalo usado",
        "papel de estraza", "cartulina usada", "carpeta de cartulina",
        "prospecto de medicamento de papel", "ticket de compra de papel", "factura de papel",
        "manual de instrucciones en papel", "poster de papel", "calendario de papel",
        "envase de carton de congelados limpio", "bandeja de carton limpia", "funda de carton de yogures",
        "carton de leche en polvo", "caja de herramientas de carton", "caja de juguetes de carton",
        "archivador de carton", "bloc de notas de papel", "papel continuo de impresora",
        "sobres de papel", "cartel de carton", "caja de vino de carton",
        "separadores de carton", "tarjeta de felicitacion de papel", "postales de papel",
        "guia telefonica vieja", "cuaderno de dibujo", "lamina de papel",
    ],
    "Marron": [
        "cascara de platano", "piel de naranja", "piel de mandarina", "piel de limon",
        "corazon de manzana", "piel de pera", "cascara de sandia", "piel de melon",
        "piel de kiwi", "piel de aguacate", "hueso de aguacate", "hueso de melocoton",
        "hueso de aceituna", "rabos de cerezas", "fruta podrida", "fruta pasada",
        "peladuras de patata", "peladuras de zanahoria", "piel de calabacin", "piel de cebolla",
        "piel de ajo", "hojas de lechuga pochas", "tallo de brocoli", "tomate podrido",
        "verdura estropeada", "restos de ensalada", "restos de verdura", "restos de fruta",
        "restos de comida", "sobras de comida", "restos de carne", "huesos de pollo",
        "huesos de chuleta", "espinas de pescado", "restos de pescado", "cabezas de gambas",
        "cascara de mejillon", "cascara de almeja", "restos de marisco", "cascara de huevo",
        "pan duro", "migas de pan", "restos de queso", "corteza de queso",
        "restos de pasta y arroz", "restos de legumbres", "restos de tortilla", "restos de guiso",
        "posos de cafe", "filtro de cafetera con posos", "bolsita de infusion usada",
        "bolsita de te usada", "cascara de nuez", "cascara de almendra", "cascara de avellana",
        "cascara de pistacho", "cascara de cacahuete", "cascara de pipa",
        "servilleta de papel sucia de aceite", "servilleta usada con comida",
        "papel de cocina manchado de aceite", "papel absorvente sucio de grasa",
        "papel de hornear sucio de comida", "caja de pizza manchada de grasa",
        "carton manchado de aceite", "tapon de corcho natural", "corcho de botella de vino",
        "palillos de madera usados", "palillo de helado de madera", "brocheta de madera usada",
        "hojas secas de plantas", "flores marchitas", "petalos de flores", "cesped cortado",
        "hierba del jardin", "ramas pequeñas de poda", "serrin de madera natural",
        "tierra de maceta", "comida caducada sin envase", "galletas blandas",
    ],
    "Gris": [
        "vaso de cristal roto", "copa de cristal rota", "vaso de agua roto",
        "jarra de cristal rota", "taza de ceramica rota", "plato de porcelana roto",
        "fuente de ceramica rota", "cuenco de barro roto", "maceta de barro rota",
        "figura de escayola rota", "jarron de ceramica roto", "cenicero de cristal",
        "pañal usado", "pañal de bebe sucio", "compresa usada", "tampon usado",
        "toallita humeda usada", "bastoncillo de los oidos", "algodon desmaquillante sucio",
        "pañuelo de papel con mocos", "mascarilla quirurgica usada", "guante de latex usado",
        "tirita usada", "gasa con sangre", "venda usada", "preservativo usado",
        "hilo dental usado", "cepillo de dientes viejo", "cuchilla de afeitar",
        "maquinilla de afeitar desechable", "esponja de baño vieja", "lima de uñas usada",
        "pelo cortado", "uñas cortadas", "chupete viejo", "tetina de biberon",
        "colilla de cigarro apagada", "ceniza de tabaco", "ceniza de chimenea",
        "arena de gato usada", "excrementos de mascota", "arena de pajaro sucia",
        "polvo de barrer", "pelusas del suelo", "bolsa de aspiradora llena",
        "estropajo viejo", "bayeta de cocina gastada", "fregona vieja", "escoba rota",
        "boligrafo gastado", "rotulador seco", "lapiz gastado", "goma de borrar",
        "cinta adhesiva usada", "celo usado", "etiqueta adhesiva", "pegatina usada",
        "papel plastificado", "papel fotografico", "fotografia vieja", "papel carbon",
        "ticket termico borrado", "chicle masticado", "globo pinchado", "vela gastada",
        "cera de vela", "plastilina seca", "tiza", "peine de plastico roto",
        "pinza de la ropa rota", "percha de plastico rota", "cubo de plastico roto",
        "juguete de plastico sin pilas", "funda de movil vieja", "gafas de sol rotas",
        "paraguas roto", "mechero vacio", "cd o dvd rayado", "tarjeta de credito caducada",
        "carpetilla de plastico rota",
    ],
    "Punto_Limpio": [
        "pila alcalina gastada", "pilas AA usadas", "pila de boton", "bateria de movil",
        "bateria de portatil hinchada", "bateria de coche", "cargador de movil roto",
        "cable usb pelado", "cables electricos viejos", "regleta electrica rota",
        "bombilla fundida", "bombilla led estropeada", "bombilla de bajo consumo",
        "tubo fluorescente", "lampara vieja", "flexo estropeado",
        "aceite de cocina usado", "garrafa de aceite de freir usado", "aceite de motor usado",
        "anticongelante de coche", "espejo roto", "espejo de baño viejo",
        "cristal de ventana grande", "mampara de ducha", "movil viejo estropeado",
        "telefono fijo viejo", "tablet rota", "ordenador portatil viejo",
        "torre de ordenador", "monitor de ordenador viejo", "teclado de ordenador roto",
        "raton de ordenador estropeado", "impresora rota", "escaner viejo",
        "disco duro estropeado", "memoria usb rota", "consola de videojuegos rota",
        "mando a distancia estropeado", "auriculares rotos", "altavoz estropeado",
        "camara de fotos vieja", "television vieja", "televisor roto",
        "microondas estropeado", "tostadora rota", "cafetera electrica rota",
        "batidora estropeada", "exprimidor electrico roto", "plancha de ropa rota",
        "secador de pelo estropeado", "plancha del pelo rota", "aspiradora estropeada",
        "ventilador roto", "estufa electrica vieja", "radiador viejo",
        "lavadora estropeada", "nevera vieja", "frigorifico roto", "lavavajillas roto",
        "horno viejo", "taladro estropeado", "herramientas oxidadas",
        "bote de pintura con restos", "lata de pintura abierta", "disolvente de pintura",
        "barniz usado", "aguarras", "spray aerosol con producto quimico",
        "pesticida o insecticida", "productos quimicos de limpieza", "cartucho de tinta de impresora",
        "toner de impresora vacio", "radiografia medica antigua", "termometro de mercurio",
        "termometro digital roto", "medicamentos caducados", "blister con pastillas",
        "jarabe caducado", "jeringuilla usada", "sarten vieja antiadherente",
        "olla de metal vieja", "cacerola vieja", "colchon viejo", "somier viejo",
        "silla rota", "mesa de madera vieja", "armario desmontado", "sofa viejo",
        "neumatico viejo", "rueda de coche", "bicicleta vieja rota", "patinete electrico roto",
        "ropa vieja rota", "zapatos viejos", "escombros de obra", "azulejos rotos",
        "ladrillos de reforma", "inodoro viejo", "lavabo roto", "grifo viejo",
        "bombona de gas vacia", "extintor caducado",
    ],
}

# Combinamos OFF enriquecido + Datos españoles hasta tener 105 muestras por clase
dfs = []
for clase, lista_es in datos_es.items():
  df_clase_es = pd.DataFrame({"descripcion": lista_es, "contenedor": clase})
  if not df_off_v2.empty and clase in df_off_v2["contenedor"].values:
    df_clase_off = df_off_v2[df_off_v2["contenedor"] == clase]
    n_off = min(len(df_clase_off), 25)
    df_comb = pd.concat(
        [df_clase_off.sample(n=n_off, random_state=42), df_clase_es],
        ignore_index=True,
    )
  else:
    df_comb = df_clase_es
  dfs.append(df_comb.sample(n=min(len(df_comb), 100), random_state=42))

df_v2 = (
    pd.concat(dfs, ignore_index=True)
    .sample(frac=1, random_state=42)
    .reset_index(drop=True)
)
df_v2.to_csv(config.CSV_V2, index=False, encoding="utf-8")

# 3. ENTRENAMIENTO Y EVALUACIÓN DE ITERACIÓN 2
X_train, X_test, y_train, y_test = train_test_split(
    df_v2["descripcion"],
    df_v2["contenedor"],
    test_size=0.20,
    random_state=42,
    stratify=df_v2["contenedor"],
)

stopwords_es = config.STOPWORDS_ES

modelos = {
    "Multinomial Naive Bayes": MultinomialNB(alpha=0.5),
    "Regresión Logística": LogisticRegression(
        max_iter=1000, C=3.0, random_state=42
    ),
    "Linear SVM": LinearSVC(C=1.0, random_state=42),
}

print(f"=== ITERACIÓN 2: {len(df_v2)} muestras totales (100 por contenedor) ===")
for nombre, clf in modelos.items():
  pipe = Pipeline([
      (
          "tfidf",
          TfidfVectorizer(
              ngram_range=(1, 2),
              strip_accents="unicode",
              sublinear_tf=True,
              stop_words=stopwords_es,
          ),
      ),
      ("modelo", clf),
  ])
  pipe.fit(X_train, y_train)
  y_pred = pipe.predict(X_test)
  print(
      f"{nombre:25s} | Accuracy: {accuracy_score(y_test, y_pred):.1%} |"
      f" F1-Macro: {f1_score(y_test, y_pred, average='macro'):.1%}"
  )

# Guardamos la Regresión Logística v2 como modelo definitivo
modelo_final_v2 = Pipeline([
    (
        "tfidf",
        TfidfVectorizer(
            ngram_range=(1, 2),
            strip_accents="unicode",
            sublinear_tf=True,
            stop_words=stopwords_es,
        ),
    ),
    ("modelo", LogisticRegression(max_iter=1000, C=3.0, random_state=42)),
])
modelo_final_v2.fit(X_train, y_train)
y_pred_v2 = modelo_final_v2.predict(X_test)

print("\n=== INFORME DETALLADO MODELO V2 (Regresión Logística) ===")
print(classification_report(y_test, y_pred_v2))

# Matriz de confusión v2
etiquetas = sorted(df_v2["contenedor"].unique())
cm = confusion_matrix(y_test, y_pred_v2, labels=etiquetas)
plt.figure(figsize=(8, 6))
sns.heatmap(
    cm, annot=True, fmt="d", cmap="Greens",
    xticklabels=etiquetas, yticklabels=etiquetas,
)
plt.title("Matriz de Confusión - Modelo v2 Mejorado")
plt.xlabel("Predicción del Modelo")
plt.ylabel("Contenedor Real")
plt.tight_layout()
plt.savefig(config.FIGURAS_DIR / "matriz_confusion_v2.png", dpi=150)
plt.close()

joblib.dump(modelo_final_v2, config.MODELO_V2)
print(f"Modelo guardado en {config.MODELO_V2}\n")

print("=== PRUEBA EN DIRECTO V2 (INCLUYENDO LOS CASOS TRAMPA) ===")
ejemplos_test = config.EJEMPLOS_TEST
for texto in ejemplos_test:
  pred = modelo_final_v2.predict([texto])[0]
  prob = modelo_final_v2.predict_proba([texto]).max()
  print(f"'{texto}'  -->  {pred} (confianza: {prob:.1%})")
