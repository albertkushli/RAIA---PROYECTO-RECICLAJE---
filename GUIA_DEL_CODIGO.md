# Guía detallada del código – IA Reciclaje

Este documento explica **qué hace cada archivo del proyecto, línea a línea en las partes importantes,
y por qué se hizo así**. Está pensado para entender el código y poder defenderlo en la memoria
y la presentación.

## Índice

1. [Visión general del proyecto](#1-visión-general-del-proyecto)
2. [01_descargar_openfoodfacts.py](#2-01_descargar_openfoodfactspy--obtención-de-datos)
3. [02_limpiar_openfoodfacts.py](#3-02_limpiar_openfoodfactspy--limpieza-y-etiquetado)
4. [03_dataset_balanceado.py](#4-03_dataset_balanceadopy--dataset-v1-balanceado)
5. [04_modelos_v1.py](#5-04_modelos_v1py--iteración-1-primeros-modelos)
6. [05_modelos_v2.py](#6-05_modelos_v2py--iteración-2-más-datos-y-svm)
7. [06_modelo_v3_svm.py](#7-06_modelo_v3_svmpy--iteración-3-svm-calibrado)
8. [07_beto.py](#8-07_betopy--deep-learning-con-beto)
9. [plantillas.py](#9-plantillaspy--generador-de-frases-sintéticas)
10. [08_dataset_v4.py](#10-08_dataset_v4py--dataset-v4)
11. [09_experimento_v4.py](#11-09_experimento_v4py--experimento-final-y-ensemble)
12. [predecir.py](#12-predecirpy--usar-el-modelo)
13. [config.py](#13-configpy--configuración-compartida)
14. [datos_extra.py](#14-datos_extrapy--muestras-extra-de-la-v3)
15. [requirements.txt y carpetas](#15-requirementstxt-y-carpetas)
16. [Evolución de resultados](#16-evolución-de-resultados)
17. [Glosario](#17-glosario)

---

## 1. Visión general del proyecto

**Objetivo:** dada una descripción en texto de un residuo (*"brik de leche"*, *"pila gastada"*),
predecir en qué contenedor español va:

| Contenedor | Qué va |
|---|---|
| **Amarillo** | Envases de plástico, latas, briks, aluminio |
| **Azul** | Papel y cartón limpios |
| **Verde** | Envases de vidrio (botellas, tarros) |
| **Marron** | Orgánico (restos de comida, papel sucio de comida, jardín) |
| **Gris** | Resto (no reciclable: cerámica, pañales, vasos de cristal...) |
| **Punto_Limpio** | Peligrosos/voluminosos (pilas, electrónica, aceite, muebles...) |

Es un problema de **clasificación de texto supervisada multiclase** (6 clases).

### Flujo de datos

```
API Open Food Facts
        │  01_descargar_openfoodfacts.py
        ▼
data/openfoodfacts_bruto.csv
        │  02_limpiar_openfoodfacts.py
        ▼
data/openfoodfacts_limpio.csv ──► 03_dataset_balanceado.py ──► data/dataset_final_balanceado.csv
                                                                     │  04_modelos_v1.py
                                                                     ▼
                                                     modelos/modelo_residuos.joblib  (v1)

data/openfoodfacts_bruto.csv ──► 05_modelos_v2.py ──► data/dataset_v2_mejorado.csv
                                                      modelos/modelo_residuos_v2.joblib  (v2)
                                        │
                     datos_extra.py ────┤  06_modelo_v3_svm.py ──► modelos/modelo_residuos_final.joblib (v3)
                                        │  07_beto.py           ──► modelos/modelo_beto_residuos/      (BETO v3)
                                        │
                     plantillas.py ─────┤  08_dataset_v4.py ──► data/dataset_v4.csv
                                        ▼
                               09_experimento_v4.py ──► modelos/modelo_svm_v4.joblib
                                                        modelos/modelo_beto_v4/
                                                        modelos/resultados_v4.csv
                                                        data/errores_v4.csv
                                        │
                                        ▼
                                   predecir.py
```

### Metodología: iteraciones

El proyecto sigue un ciclo clásico de *Machine Learning*: **obtener datos → limpiar → entrenar →
evaluar → analizar errores → mejorar datos/modelo → repetir**. Cada script numerado es una fase
o una iteración de ese ciclo.

> ⚠️ Los scripts dependen unos de otros a través de los CSV. Si vuelves a ejecutar uno anterior
> (por ejemplo el 01, que descarga datos nuevos), los resultados de los siguientes pueden cambiar.

---

## 2. `01_descargar_openfoodfacts.py` – Obtención de datos

**Qué hace:** descarga productos vendidos en España desde la API pública de
[Open Food Facts](https://es.openfoodfacts.org) y los guarda en `data/openfoodfacts_bruto.csv`.

**Por qué esta fuente:** cada producto indica su **envase** (`packaging_tags`). Del envase se
deduce el contenedor, así que obtenemos ejemplos etiquetados *sin etiquetar a mano*.

### Configuración

```python
URL = "https://es.openfoodfacts.org/api/v2/search"
HEADERS = {"User-Agent": "ProyectoRAIA_ML/1.0 (contacto_proyecto@raia.edu)"}
```

- `URL`: el buscador de la API (v2).
- `User-Agent`: identifica nuestro programa. Open Food Facts lo exige; sin él puede bloquear.

### Bucle de páginas

```python
for pagina in range(1, 11):
    params = {
        "countries_tags_en": "spain",
        "fields": "code,product_name,brands,packaging,packaging_tags",
        "page_size": 100,
        "page": pagina,
    }
```

La API **pagina** los resultados: pedimos 10 páginas × 100 productos = hasta 1000.

| Parámetro | Significado |
|---|---|
| `countries_tags_en: spain` | Solo productos vendidos en España |
| `fields` | Solo los campos necesarios (respuesta más ligera) |
| `code` | Código de barras |
| `product_name` | Nombre → será **la X** (entrada del modelo) |
| `brands` | Marca |
| `packaging` | Envase en texto libre (*"Verre, Bocal"*) |
| `packaging_tags` | Envase normalizado (*`['en:glass', 'en:jar']`*) → sirve para construir **la Y** |

### Petición y control de errores

```python
try:
    resp = requests.get(URL, params=params, headers=HEADERS, timeout=30)
except requests.RequestException as e:
    print(f"Página {pagina}: error de red ({e})")
    continue
if resp.status_code == 200 and resp.text.strip():
    productos.extend(resp.json().get("products", []))
time.sleep(0.5)
```

- `requests.get`: hace la petición HTTP; si en 30 s no responde, se abandona (`timeout`).
- `try/except`: si falla la red en una página, se salta esa página en lugar de romper todo.
- `status_code == 200`: la respuesta fue correcta; además se comprueba que no esté vacía.
- `.json()`: convierte la respuesta en diccionario Python; cogemos la lista `products`.
- `time.sleep(0.5)`: pausa de cortesía para no saturar el servidor (*rate limiting*).

### Guardado

```python
pd.DataFrame(productos).to_csv(config.CSV_OFF_BRUTO, index=False)
```

Lista de diccionarios → tabla pandas → CSV. Se llama **"bruto"** porque está sin limpiar:
hay productos sin envase, sin nombre, nombres en otros idiomas y casi todo es plástico.

---

## 3. `02_limpiar_openfoodfacts.py` – Limpieza y etiquetado

**Qué hace:** explora los datos, elimina ruido y **convierte el envase en contenedor**.
Sigue tres fases: **Explore → Clean → Target Engineering**.

### Fase 1: Exploración (EDA)

```python
df = pd.read_csv(config.CSV_OFF_BRUTO)
print(f"Total de filas en bruto: {len(df)}")
print(f"Nulos por columna:\n{df.isnull().sum()}\n")
```

EDA (*Exploratory Data Analysis*): mirar cuántas filas hay y cuántos valores faltan en cada
columna antes de tocar nada.

### Fase 2: Limpieza

```python
df_clean = df.dropna(subset=["product_name", "packaging_tags"]).copy()
```
Elimina filas sin nombre (no hay X) o sin envase (no hay Y).

```python
df_clean = df_clean[df_clean["packaging_tags"].str.len() < 250]
```
Descarta etiquetas de envase anormalmente largas: suelen ser texto basura (ingredientes
pegados por error en el campo de envase).

```python
df_clean = df_clean[df_clean["product_name"].str.contains(r"[a-zA-ZáéíóúÁÉÍÓÚñÑ]", regex=True)]
```
Se queda solo con nombres que contienen letras latinas (elimina, p. ej., nombres en cirílico).

#### `limpiar_descripcion(nombre)`

```python
texto = re.sub(r"\b\d+\s*(g|gr|kg|ml|cl|l|uds|x\d+)\b", "", str(nombre), flags=re.IGNORECASE)
texto = re.sub(r"[^\w\sáéíóúÁÉÍÓÚñÑ]", " ", texto)
return re.sub(r"\s+", " ", texto).strip()
```

Usa **expresiones regulares** (regex):
1. Quita pesos y medidas: *"Leche 1L"* → *"Leche"*, *"Atún 3x80g"* → *"Atún"*.
   `\b` = límite de palabra, `\d+` = uno o más dígitos, `\s*` = espacios opcionales.
2. Sustituye signos de puntuación por espacios (`[^...]` = "cualquier carácter que NO sea...").
3. Colapsa espacios múltiples en uno.

### Fase 3: Target Engineering – `mapear_contenedor(tags)`

Convierte las etiquetas de envase en el contenedor (la variable objetivo, *target*):

```python
if any(p in t for p in VIDRIO):    return "Verde"
if any(p in t for p in AMARILLO):  return "Amarillo"
if any(p in t for p in AZUL):      return "Azul"
return None
```

**El orden importa:**
- **Vidrio primero:** un tarro de vidrio con tapa metálica tiene ambas etiquetas, pero el
  tarro va al Verde.
- **Amarillo antes que Azul:** los briks llevan etiqueta `cardboard` (cartón), pero van al
  Amarillo por su capa de plástico/aluminio.
- **`None`:** etiquetas inútiles (*`en:green-dot`*, *`unknown-packaging`*) → la fila se descarta.

Las listas incluyen palabras en varios idiomas (*glass, verre, vidrio, glas...*) porque las
etiquetas de Open Food Facts son multilingües.

```python
df_final = df_clean[["descripcion", "contenedor"]].drop_duplicates()
df_final.to_csv(config.CSV_OFF_LIMPIO, index=False, encoding="utf-8")
```

Se queda con solo dos columnas (X e Y), quita duplicados exactos y guarda.

**Resultado típico:** ~413 filas, pero muy desequilibradas: **Amarillo 337, Verde 40, Azul 36**,
y **ninguna** de Marron, Gris o Punto_Limpio (en un supermercado no se venden pañales usados).

---

## 4. `03_dataset_balanceado.py` – Dataset v1 balanceado

**Qué hace:** combina los datos de Open Food Facts con frases escritas a mano para obtener
un dataset con **las 6 clases y el mismo número de ejemplos en cada una**.

### Undersampling de Amarillo

```python
df_amarillo_off = df_off[df_off["contenedor"] == "Amarillo"].sample(n=65, random_state=42)
df_verde_off = df_off[df_off["contenedor"] == "Verde"]
df_azul_off = df_off[df_off["contenedor"] == "Azul"]
```

**Undersampling (submuestreo):** de 337 Amarillos se cogen solo 65 al azar. Si no, el modelo
vería casi todo Amarillo y aprendería a decir "Amarillo" siempre (sesgo por **desbalanceo**).

### Datos complementarios en español

Listas escritas a mano: `amarillo_extra`, `verde_extra`, `azul_extra`, `marron_items`,
`gris_items`, `punto_limpio_items`. Incluyen **casos trampa** a propósito:

- *"servilleta de papel sucia de aceite"* → Marron (aunque diga "papel").
- *"vaso de cristal roto"* → Gris (aunque diga "cristal"; los vasos no son envases).
- *"caja de pizza manchada de grasa"* → Marron.
- *"papel de aluminio usado"* → Amarillo (aunque diga "papel").

### Unión y mezcla

```python
df_completo = (
    pd.concat([df_amarillo_off, df_verde_off, df_azul_off, df_extra], ignore_index=True)
    .sample(frac=1, random_state=42)
    .reset_index(drop=True)
)
```

- `pd.concat`: une las tablas.
- `.sample(frac=1)`: **baraja** todas las filas (shuffle), para que no queden agrupadas por clase.
- `reset_index(drop=True)`: renumera las filas 0, 1, 2...

**Resultado:** 480 filas, 80 por contenedor (si los datos de OFF traen menos vidrio o cartón,
Verde y Azul pueden quedarse algo por debajo de 80).

---

## 5. `04_modelos_v1.py` – Iteración 1: primeros modelos

**Qué hace:** entrena 3 modelos clásicos, compara cuál funciona mejor y guarda el ganador.

### 5.1 Carga y división de los datos

```python
df = pd.read_csv(config.CSV_BALANCEADO)
X = df["descripcion"]   # el texto: "botella de vino"
y = df["contenedor"]    # la respuesta: "Verde"

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=config.RANDOM_STATE, stratify=y
)
```

- **X** = lo que el modelo lee (entrada). **y** = lo que debe predecir (salida, etiqueta).
- **`train_test_split`** separa en:
  - **80 % train:** el modelo aprende con estas frases.
  - **20 % test:** frases que el modelo **nunca ve** durante el entrenamiento. Sirven para medir si
    **generaliza** o solo **memoriza** (*overfitting*).
- **`stratify=y`:** mantiene la misma proporción de cada contenedor en train y test. Sin esto,
  por azar, el test podría quedarse casi sin ejemplos de alguna clase.
- **`random_state=42`:** fija la semilla aleatoria → la división es siempre la misma →
  resultados **reproducibles**.

### 5.2 TF-IDF: convertir texto en números

Los modelos no entienden texto, solo números. `config.crear_tfidf()` crea:

```python
TfidfVectorizer(
    ngram_range=(1, 2),
    strip_accents="unicode",
    sublinear_tf=sublinear_tf,
    stop_words=STOPWORDS_ES,
)
```

**TF-IDF** convierte cada frase en un **vector** donde cada posición es una palabra del
vocabulario y su valor indica lo importante que es esa palabra en esa frase:

- **TF** (*Term Frequency*): cuántas veces aparece la palabra en la frase.
- **IDF** (*Inverse Document Frequency*): penaliza las palabras que aparecen en muchas frases.
  *"botella"* aparece en muchas → discrimina poco. *"vidrio"* es más específica → pesa más.

Fórmula simplificada: `tfidf(palabra, frase) = tf(palabra, frase) × log(N / nº frases con la palabra)`.

Ejemplo: con el vocabulario `[botella, vino, vidrio, lata, ...]`, la frase *"botella de vino"*
se convierte en algo como `[0.45, 0.89, 0, 0, ...]` (la mayoría de posiciones son 0 → vector
**disperso**, *sparse*).

| Parámetro | Efecto |
|---|---|
| `ngram_range=(1, 2)` | Usa palabras sueltas (*"vaso"*, *"roto"*) **y parejas seguidas** (*"vaso roto"*). Las parejas capturan contexto: *"cristal roto"* ≠ *"cristal"* |
| `strip_accents="unicode"` | Quita tildes: *"cartón"* = *"carton"* |
| `stop_words` | Ignora palabras vacías (*de, la, el, y, con...*). La lista es **mínima a propósito**: no quita *"sin"*, porque *"sin grasa"* cambia el significado |
| `sublinear_tf` | Si es `True`, usa `1 + log(tf)` en vez de `tf`: una palabra repetida no pesa el doble. En el 04 está a `False` (como en Colab); desde el 05 a `True` |

### 5.3 Pipeline: vectorizador y modelo en un solo objeto

```python
pipe = Pipeline([("tfidf", config.crear_tfidf(sublinear_tf=False)), ("modelo", clf)])
pipe.fit(X_train, y_train)
```

Un **Pipeline** encadena pasos: *texto → TF-IDF → modelo*. Ventajas:

- Basta con `pipe.predict(["frase"])`: por dentro vectoriza y clasifica.
- **Evita fuga de datos (*data leakage*):** el vocabulario TF-IDF y los pesos IDF se aprenden
  **solo del train**. Si se aprendieran también del test, el modelo tendría información que no
  debería conocer y la evaluación sería optimista.
- Se guarda todo junto en un único archivo `.joblib`.

**`fit`** = entrenar: el modelo ajusta sus parámetros para relacionar vectores con contenedores.

### 5.4 Los tres modelos

```python
modelos = {
    "Multinomial Naive Bayes": MultinomialNB(),
    "Regresión Logística": LogisticRegression(max_iter=1000, C=2.0, random_state=...),
    "Random Forest": RandomForestClassifier(n_estimators=200, random_state=...),
}
```

| Modelo | Cómo funciona (intuición) | Pros / contras en texto |
|---|---|---|
| **Multinomial Naive Bayes** | Calcula `P(contenedor | palabras)` con el teorema de Bayes, suponiendo que las palabras son **independientes** entre sí (por eso "naive", ingenuo). Ej.: si aparece *"vidrio"*, ¿qué probabilidad hay de Verde? | Muy rápido, funciona bien con pocos datos. La suposición de independencia es falsa (*"vaso"* y *"roto"* se relacionan) |
| **Regresión Logística** | Aprende un **peso por palabra y por contenedor**. Para una frase suma los pesos de sus palabras y aplica *softmax* para obtener probabilidades. `C=2.0` = inverso de la regularización (más alto → se ajusta más a los datos). `max_iter=1000` = iteraciones máximas del optimizador | Interpretable (podemos ver los pesos), sólida en texto |
| **Random Forest** | Construye 200 **árboles de decisión** (*"¿contiene 'pila'? → sí → Punto_Limpio"*), cada uno con un subconjunto aleatorio de datos y palabras, y **votan** | Excelente en datos tabulares; peor en texto, porque los vectores tienen miles de columnas casi todas a cero |

### 5.5 Evaluación

```python
y_pred = pipe.predict(X_test)
acc = accuracy_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred, average="macro")
```

- **Accuracy:** % de aciertos en el test. Simple, pero engaña si las clases están desbalanceadas.
- **Precision** (por clase): de lo que el modelo dijo que era Gris, ¿cuánto era Gris de verdad?
- **Recall** (por clase): de todo lo que era Gris de verdad, ¿cuánto encontró?
- **F1**: media armónica de precision y recall → `2·P·R / (P + R)`.
- **F1 Macro:** media del F1 de cada clase, **todas con el mismo peso**. Si el modelo falla
  mucho en una clase se nota, aunque acierte en las demás. **Por eso el ganador se elige por F1 Macro.**

```python
df_resultados = pd.DataFrame(resultados).sort_values(by="F1-Score Macro", ascending=False)
mejor_nombre = df_resultados.iloc[0]["Modelo"]
```

Ordena por F1 Macro y coge el primero. `classification_report` imprime precision, recall,
F1 y *support* (nº de ejemplos reales) de cada contenedor.

**Resultado v1:** Naive Bayes ≈ 58,7 %, Regresión Logística ≈ 57,6 %, Random Forest ≈ 56,5 %.
Muy igualados y bajos → **pocos datos y de poca calidad**. Esto motiva la iteración 2.

### 5.6 Matriz de confusión

```python
cm = confusion_matrix(y_test, y_pred_mejor, labels=etiquetas)
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ...)
plt.savefig(config.FIGURAS_DIR / "matriz_confusion.png", dpi=150)
```

Tabla con **filas = contenedor real** y **columnas = predicción**:
- **Diagonal** = aciertos.
- **Fuera de la diagonal** = errores, e indica *con qué se confunde* cada clase.

`seaborn.heatmap` la dibuja con colores; `matplotlib.use("Agg")` hace que la imagen se guarde
en `figuras/` sin abrir ventana (así el script no se queda parado).

### 5.7 Explicabilidad: top 5 palabras por contenedor

```python
vocabulario = np.array(pipe_lr.named_steps["tfidf"].get_feature_names_out())
coeficientes = pipe_lr.named_steps["modelo"].coef_
for idx, clase in enumerate(clases_lr):
    top_indices = np.argsort(coeficientes[idx])[-5:][::-1]
```

- `get_feature_names_out()`: lista de palabras/bigramas del vocabulario.
- `coef_`: matriz de pesos de la Regresión Logística, con forma `(6 clases × nº palabras)`.
- `np.argsort(...)[-5:][::-1]`: índices de los 5 pesos más altos, de mayor a menor.

Ejemplo de salida:
- Verde: *vidrio, tarro, botella...*
- Punto_Limpio: *estropeado, vieja, viejo, rota, roto*

Esto revela un **problema**: el modelo asocia *"roto"/"viejo"* con Punto_Limpio en lugar de
fijarse en el objeto. Lo arreglamos en la iteración 4 con plantillas.

### 5.8 Guardado y prueba

```python
joblib.dump(mejor_modelo, config.MODELO_V1)
predicciones = mejor_modelo.predict(config.EJEMPLOS_TEST)
probabilidades = mejor_modelo.predict_proba(config.EJEMPLOS_TEST).max(axis=1)
```

- `joblib.dump`: serializa el pipeline entero en `modelos/modelo_residuos.joblib` para reusarlo
  sin reentrenar.
- `predict_proba`: probabilidad de cada contenedor; `.max(axis=1)` = la más alta = "confianza".
- `EJEMPLOS_TEST`: 6 **casos trampa** fijos que se usan en todas las iteraciones para compararlas.

---

## 6. `05_modelos_v2.py` – Iteración 2: más datos y SVM

**Qué hace:** construye un dataset mejor (**v2**, 100 ejemplos por contenedor) y vuelve a comparar
modelos, ahora incluyendo un **SVM lineal**.

### 6.1 Feature engineering sobre Open Food Facts

```python
if config.CSV_OFF_BRUTO.exists():
    df_bruto = pd.read_csv(config.CSV_OFF_BRUTO).dropna(subset=["product_name", "packaging_tags"])
    df_bruto = df_bruto[df_bruto["packaging_tags"].str.len() < 250]
```

Vuelve a partir del CSV bruto y aplica la misma limpieza que el 02.

```python
if len(nombre) < 4 or any(w in nombre.lower() for w in ["sans", "avec", "aux", ...]):
    continue
```

Descarta nombres muy cortos o con palabras francesas/alemanas obvias (*sans, avec, ohne, mit...*).

**La gran idea de la v2:** en lugar de usar solo el nombre del producto (*"Nutella"*, que no dice
nada del envase), se le **antepone una descripción del envase**:

```python
if any(p in tags for p in ["glass", "verre", "vidrio", "bocal", "jar"]):
    {"descripcion": f"tarro o botella de vidrio {nombre}", "contenedor": "Verde"}
elif ... ["tetra-pak", "tetra-brik", ...]:
    {"descripcion": f"brik de carton y plastico {nombre}", "contenedor": "Amarillo"}
elif ... ["aluminium", "metal", "can", "lata", ...]:
    {"descripcion": f"lata metalica {nombre}", "contenedor": "Amarillo"}
elif ... ["plastic", "pet", "hdpe", ...]:
    {"descripcion": f"envase de plastico {nombre}", "contenedor": "Amarillo"}
elif ... ["cardboard", "carton", "paper", "box", ...]:
    {"descripcion": f"caja de carton {nombre}", "contenedor": "Azul"}
```

Así *"Nutella"* se convierte en *"tarro o botella de vidrio Nutella"*: el texto ya contiene la
pista del material, como escribiría un usuario real.

> En la iteración 4 se descubrió que la parte del nombre comercial (*"Der Sahnige"*,
> *"Confiture de fraises"*) aportaba sobre todo **ruido**, y estas frases se eliminaron.

### 6.2 Dataset español ampliado

El diccionario `datos_es` contiene ~70-100 frases escritas a mano por contenedor, con más
variedad que en la v1 (sinónimos, distintos objetos, más casos trampa).

```python
for clase, lista_es in datos_es.items():
    df_clase_es = pd.DataFrame({"descripcion": lista_es, "contenedor": clase})
    if not df_off_v2.empty and clase in df_off_v2["contenedor"].values:
        df_clase_off = df_off_v2[df_off_v2["contenedor"] == clase]
        n_off = min(len(df_clase_off), 25)
        df_comb = pd.concat([df_clase_off.sample(n=n_off, random_state=42), df_clase_es])
    else:
        df_comb = df_clase_es
    dfs.append(df_comb.sample(n=min(len(df_comb), 100), random_state=42))
```

Para cada contenedor:
1. Si hay datos de OFF para esa clase (Amarillo, Verde, Azul), coge **como máximo 25**.
2. Los junta con las frases en español.
3. Se queda con **como máximo 100** al azar → dataset equilibrado.

Se guarda en `data/dataset_v2_mejorado.csv` (~545 filas).

### 6.3 Comparativa de modelos

```python
modelos = {
    "Multinomial Naive Bayes": MultinomialNB(alpha=0.5),
    "Regresión Logística": LogisticRegression(max_iter=1000, C=3.0, random_state=42),
    "Linear SVM": LinearSVC(C=1.0, random_state=42),
}
```

Cambios respecto a la v1:
- **Naive Bayes `alpha=0.5`:** *suavizado de Laplace* más bajo. `alpha` evita probabilidades 0
  para palabras no vistas en una clase; un valor menor confía más en los datos.
- **Regresión Logística `C=3.0`:** menos regularización.
- **Random Forest sustituido por Linear SVM.**
- **TF-IDF con `sublinear_tf=True`.**

**Linear SVM (Support Vector Machine):** busca el **hiperplano** que separa las clases dejando el
**máximo margen** posible entre ellas. En texto (vectores de muchas dimensiones y dispersos) suele
ser uno de los mejores modelos clásicos. `C=1.0` controla el equilibrio entre margen amplio y
cometer pocos errores en el entrenamiento.

**Resultados v2:** Naive Bayes ≈ 73 %, Regresión Logística ≈ 80 %, **Linear SVM ≈ 82 %**.
¡Más de 20 puntos de mejora solo por mejorar los datos!

### 6.4 ¿Por qué se guarda la Regresión Logística y no el SVM?

```python
modelo_final_v2 = Pipeline([..., ("modelo", LogisticRegression(max_iter=1000, C=3.0, random_state=42))])
```

`LinearSVC` **no tiene `predict_proba`**: solo da la clase, no la confianza. Como queríamos mostrar
la confianza, se guardó la Regresión Logística. Esto se resuelve en la v3 calibrando el SVM.

Después genera `figuras/matriz_confusion_v2.png`, guarda `modelos/modelo_residuos_v2.joblib` y
prueba los casos trampa.

---

## 7. `06_modelo_v3_svm.py` – Iteración 3: SVM calibrado

**Qué hace:** añade 40 frases extra (20 Marrón, 20 Gris, de [datos_extra.py](datos_extra.py)) y
entrena el SVM **calibrado** para que dé probabilidades. Es el **mejor modelo tradicional**.

### 7.1 Datos

```python
df_v3 = cargar_dataset_v3().sample(frac=1, random_state=config.RANDOM_STATE).reset_index(drop=True)
```

`cargar_dataset_v3()` = dataset v2 + 40 frases extra. Las extra refuerzan las clases que más
fallaban: servilletas/papel sucio (Marron) y objetos rotos no reciclables (Gris).

### 7.2 Modelo

```python
modelo_v3 = Pipeline([
    ("tfidf", config.crear_tfidf()),
    ("modelo", CalibratedClassifierCV(LinearSVC(C=1.0, random_state=config.RANDOM_STATE))),
])
```

**`CalibratedClassifierCV`** envuelve al SVM y le añade probabilidades:
1. Divide internamente el train en 5 partes (*cross-validation*, `cv=5` por defecto).
2. Entrena el SVM con 4 partes y mira sus puntuaciones (*decision_function*) en la 5ª.
3. Ajusta una **función sigmoide** (*Platt scaling*) que convierte esas puntuaciones en
   probabilidades entre 0 y 1.
4. Repite para las 5 combinaciones y promedia.

Resultado: un SVM con `predict_proba`, sin perder su precisión.

### 7.3 Evaluación y guardado

```python
acc = accuracy_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred, average="macro")
joblib.dump(modelo_v3, config.MODELO_V3)
config.METRICAS_V3.write_text(json.dumps({"accuracy": acc, "f1_macro": f1}, indent=2), ...)
```

- Guarda el modelo en `modelos/modelo_residuos_final.joblib`.
- Guarda las métricas en `modelos/metricas_svm_v3.json`, que el 07 lee para compararse con BETO.

**Resultado v3:** accuracy ≈ **82,1 %**, F1 Macro ≈ 81,4 %. Punto débil: **Gris** (recall 35 %,
muchos Gris se predicen como Punto_Limpio).

---

## 8. `07_beto.py` – Deep Learning con BETO

**Qué hace:** hace *fine-tuning* de **BETO**, un modelo de lenguaje tipo BERT preentrenado en
español, para clasificar residuos. Compara el resultado con el SVM v3.

### 8.1 ¿Qué es BETO y por qué puede ser mejor?

- **BERT** (*Bidirectional Encoder Representations from Transformers*) es una red neuronal
  **Transformer** de ~110 millones de parámetros, preentrenada leyendo enormes cantidades de texto.
- **BETO** (`dccuchile/bert-base-spanish-wwm-cased`) es BERT entrenado en español por la
  Universidad de Chile. `wwm` = *whole word masking* (técnica de preentrenamiento); `cased` =
  distingue mayúsculas y minúsculas.
- **Ventaja sobre TF-IDF:** TF-IDF solo reconoce palabras que ha visto en el entrenamiento.
  BETO ya "sabe" que *"móvil"*, *"tablet"* y *"portátil"* son parecidos, y entiende el
  **contexto** (*"cristal roto"* de un vaso vs de una botella).
- **Fine-tuning:** partimos de BETO ya preentrenado y lo ajustamos ligeramente con nuestros datos
  (*transfer learning*). Mucho más barato que entrenar desde cero.

### 8.2 Codificación de etiquetas

```python
label_encoder = LabelEncoder()
df_v3["label"] = label_encoder.fit_transform(df_v3["contenedor"])
```

La red neuronal necesita números como etiqueta: `Amarillo→0, Azul→1, Gris→2, Marron→3,
Punto_Limpio→4, Verde→5` (orden alfabético).

### 8.3 Formato Hugging Face

```python
train_dataset = Dataset.from_pandas(train_df[["descripcion", "label"]], preserve_index=False)
```

Convierte el DataFrame al formato `Dataset` de la librería `datasets`, que es el que usa `Trainer`.

### 8.4 Tokenización

```python
tokenizer = AutoTokenizer.from_pretrained(config.BETO_MODEL_NAME)

def tokenize_function(examples):
    return tokenizer(examples["descripcion"], padding="max_length", truncation=True, max_length=MAX_LENGTH)
```

El **tokenizador** trocea el texto en **tokens** (palabras o sub-palabras, algoritmo *WordPiece*)
y los convierte en IDs numéricos del vocabulario de BETO:

```
"pila alcalina" → ["[CLS]", "pila", "alc", "##alina", "[SEP]"] → [4, 8123, 3021, 9876, 5]
```

- `[CLS]`: token especial al inicio; su representación final se usa para clasificar.
- `[SEP]`: marca el final.
- `padding="max_length"`: rellena con ceros hasta 64 tokens para que todas las frases midan igual.
- `truncation=True`: corta si supera 64 tokens.
- Además genera la `attention_mask` (1 = token real, 0 = relleno) para que el modelo ignore el relleno.

### 8.5 Modelo

```python
model = AutoModelForSequenceClassification.from_pretrained(
    config.BETO_MODEL_NAME, num_labels=len(clases),
    id2label=dict(enumerate(clases)), label2id={c: i for i, c in enumerate(clases)},
)
```

Carga BETO y le añade encima una **capa de clasificación** nueva (6 salidas, una por contenedor).
Por eso al cargar aparece el aviso `MISSING: classifier.weight / classifier.bias`: esa capa se
inicializa aleatoriamente y se aprende en el fine-tuning. Es normal.

`id2label`/`label2id` guardan el mapeo número↔contenedor **dentro del modelo**, para que
`predecir.py` sepa qué significa cada salida.

### 8.6 Entrenamiento

```python
training_args = TrainingArguments(
    eval_strategy="epoch", save_strategy="epoch", save_total_limit=1,
    learning_rate=2e-5,
    per_device_train_batch_size=16, per_device_eval_batch_size=16,
    num_train_epochs=args.epochs,
    weight_decay=0.01,
    load_best_model_at_end=True, metric_for_best_model="accuracy",
    logging_steps=10, report_to="none",
)
```

| Parámetro | Significado |
|---|---|
| `num_train_epochs=5` | **Época** = pasar una vez por todos los datos de entrenamiento. Se hacen 5 |
| `per_device_train_batch_size=16` | Se procesan 16 frases a la vez (**batch**); tras cada batch se actualizan los pesos |
| `learning_rate=2e-5` | **Tasa de aprendizaje**: tamaño del paso al ajustar pesos. Muy pequeña porque BETO ya sabe mucho y no queremos "romperlo" |
| `weight_decay=0.01` | Regularización: penaliza pesos grandes para reducir el sobreajuste |
| `eval_strategy="epoch"` | Evalúa al final de cada época |
| `save_strategy="epoch"` + `save_total_limit=1` | Guarda un *checkpoint* por época, conservando solo el último |
| `load_best_model_at_end=True` | Al terminar, recupera la época con mejor `accuracy` |
| `report_to="none"` | No envía métricas a servicios externos (wandb, etc.) |

```python
trainer = Trainer(model=model, args=training_args, train_dataset=tokenized_train,
                  eval_dataset=tokenized_test, compute_metrics=compute_metrics)
trainer.train()
```

`Trainer` hace todo el bucle de entrenamiento: forward → cálculo de la pérdida (*cross-entropy*)
→ *backpropagation* → actualización de pesos con el optimizador *AdamW*.

En los logs verás:
- `loss`: error en entrenamiento (debe bajar).
- `eval_loss` / `eval_accuracy`: error y acierto en evaluación tras cada época.

> ⚠️ **Limitación metodológica:** aquí `eval_dataset` es el **test**. Elegir la mejor época
> mirando el test lo hace algo optimista. Se corrige en el 09 con un conjunto de validación separado.

### 8.7 Predicción

```python
def predecir_contenedor_beto(texto, model, tokenizer, clases, device):
    inputs = tokenizer(texto, return_tensors="pt", truncation=True, max_length=MAX_LENGTH, padding=True)
    with torch.no_grad():
        probs = F.softmax(model(**inputs).logits, dim=-1).cpu().numpy()[0]
```

- `return_tensors="pt"`: devuelve tensores de PyTorch.
- `torch.no_grad()`: no calcula gradientes (solo predecimos) → más rápido y menos memoria.
- `logits`: puntuaciones brutas de cada clase.
- **`softmax`**: convierte los logits en probabilidades que suman 1.

### 8.8 Guardado y comparación

- Guarda modelo + tokenizador en `modelos/modelo_beto_residuos/` y las clases en `classes.npy`.
- Calcula la accuracy de BETO en el test y la compara con la del SVM (leída de `metricas_svm_v3.json`).

**Resultado (5 épocas):** BETO ≈ **86,3 %** frente al SVM ≈ 82,1 %.

> ⚠️ Esta comparación no es del todo justa: el 06 y el 07 usan **particiones distintas** del
> dataset (el 06 baraja antes de dividir y el 07 quita duplicados). La comparación rigurosa
> está en el 09.

Uso: `python 07_beto.py` (5 épocas) o `python 07_beto.py --epochs 1` para una prueba rápida.

---

## 9. `plantillas.py` – Generador de frases sintéticas

**Qué hace:** genera automáticamente cientos de frases del tipo `"{objeto} {estado}"` para
aumentar los datos (*data augmentation*). No se ejecuta solo; lo usa el 08.

### 9.1 Por qué

El análisis de errores de BETO mostró que:
- Objetos Gris con *"viejo"*, *"roto"*, *"gastado"* se predecían como Punto_Limpio → el modelo
  decidía por el **adjetivo**, no por el **objeto**.
- Fallaban materiales de Amarillo: *aluminio, film, corcho blanco, tarrina*.

Solución: **repartir los mismos adjetivos entre todas las clases**. Si *"roto"* aparece igual en
*"botella de vidrio rota"* (Verde), *"vaso roto"* (Gris) y *"microondas roto"* (Punto_Limpio),
el adjetivo deja de ser una pista y el modelo aprende a fijarse en el objeto.

### 9.2 Estados con género

```python
E_GRIS = [("", ""), ("roto", "rota"), ("viejo", "vieja"), ("usado", "usada"), ...]
```

Cada estado es una tupla `(masculino, femenino)`. `("", "")` = sin estado (el objeto solo).
Hay listas de estados distintas por tipo de objeto, porque no todos tienen sentido:

| Lista | Para | Ejemplo |
|---|---|---|
| `E_ENVASE` | Amarillo | vacío, aplastado, abierto |
| `E_VIDRIO` | Verde | sin tapón, roto, limpio |
| `E_CARTON` / `E_PAPEL` | Azul | doblado, arrugado, escrito (**nunca "sucio"**, porque el papel sucio va al Marrón) |
| `E_ORGANICO` | Marron | podrido, pasado, con moho, **estropeado** |
| `E_PAPEL_SUCIO` | Marron | sucio de aceite, manchado de grasa |
| `E_GRIS` | Gris | roto, viejo, gastado, **estropeado** |
| `E_PUNTO_LIMPIO` | Punto_Limpio | estropeado, averiado, que no funciona |

### 9.3 Objetos

Listas como `AMARILLO`, `VERDE`, `GRIS`... de tuplas `(objeto, género)`:

```python
("botella de plastico", "f"), ("bote de champu", "m"), ...
```

También hay:
- **`*_PLANTILLAS`**: plantillas con hueco, p. ej. `"lata de {}"` + `["atun", "mejillones", ...]`.
- **`*_EXTRA`**: frases fijas con **contrastes difíciles**, por ejemplo:
  - *"lata de pintura"* → Punto_Limpio (frente a *"lata de refresco"* → Amarillo).
  - *"aerosol vacío"* → Amarillo (frente a *"spray con producto"* → Punto_Limpio).
  - *"tapón de corcho natural"* → Marron (frente a *"bandeja de corcho blanco"* → Amarillo).

### 9.4 Funciones

```python
def _combinar(objetos, estados):
    for objeto, genero in objetos:
        for masc, fem in estados:
            estado = masc if genero == "m" else fem
            frases.append(f"{objeto} {estado}".strip())
```

Producto cartesiano objetos × estados con **concordancia de género**:
`("botella de vino", "f")` + `("roto", "rota")` → *"botella de vino rota"*.

```python
def _rellenar(plantillas):
    return [p.format(x) for p, xs in plantillas.items() for x in xs]
```

Rellena los huecos: `"lata de {}"` + `"atun"` → *"lata de atun"*.

```python
def generar_plantillas(n_por_clase=160, seed=0):
```

Para cada contenedor:
1. Las frases **fijas** (contrastes) entran siempre.
2. Las **combinaciones** se barajan con una semilla fija y se completan hasta `n_por_clase`.
3. Devuelve una lista de `(descripcion, contenedor)`.

---

## 10. `08_dataset_v4.py` – Dataset v4

**Qué hace:** construye `data/dataset_v4.csv` = **datos reales limpios + frases de plantilla**,
con una columna `origen` que indica de dónde viene cada frase.

### 10.1 Eliminación de las frases de Open Food Facts

```python
PREFIJOS_OFF = r"^(?:envase de plastico|lata metalica|brik de carton y plastico|tarro o botella de vidrio|caja de carton) "
NO_OFF = r"^(?:caja de carton limpia|envase de plastico de )"
es_off = df_v3["descripcion"].str.contains(PREFIJOS_OFF) & ~df_v3["descripcion"].str.contains(NO_OFF)
```

- Detecta las frases que generó el 05 a partir de OFF (prefijo + nombre comercial).
- `NO_OFF` protege dos frases escritas a mano que empiezan igual (*"caja de carton limpia"*,
  *"envase de plastico de huevos"*).
- `^` = inicio del texto; `(?:...)` = grupo sin captura; `|` = "o"; `~` = negación en pandas.

Se eliminan **75 frases** como *"envase de plastico Der Sahnige"*: nombres comerciales en varios
idiomas que no se parecen a lo que escribiría un usuario.

### 10.2 Conflictos

```python
conflictos = reales.groupby("descripcion")["contenedor"].nunique()
reales = reales[~reales["descripcion"].isin(conflictos[conflictos > 1].index)]
```

Si la misma frase aparece con dos contenedores distintos, es ambigua → se descarta.

### 10.3 Unión con plantillas

```python
sinteticas = pd.DataFrame(generar_plantillas(N_PLANTILLAS_POR_CLASE), columns=["descripcion", "contenedor"])
sinteticas["origen"] = "plantilla"
sinteticas = sinteticas[~sinteticas["descripcion"].isin(reales["descripcion"])]
```

Se marcan con `origen="plantilla"` y se quitan las que coinciden con una frase real.

**Resultado:** 1396 filas = **510 reales + 886 plantillas** (223-246 por contenedor).

---

## 11. `09_experimento_v4.py` – Experimento final y ensemble

**Qué hace:** el experimento más riguroso del proyecto. Entrena **SVM**, **BETO** y un
**ensemble** de ambos, con validación separada y **repitiendo con 3 semillas**.

### 11.1 División 70 / 10 / 20 – `dividir(df, seed)`

```python
reales = df[df["origen"] == "real"]
plantillas = df[df["origen"] == "plantilla"]
train_r, test = train_test_split(reales, test_size=0.20, random_state=seed, stratify=...)
train_r, val = train_test_split(train_r, test_size=0.125, random_state=seed, stratify=...)
```

| Conjunto | % | Para qué | Contenido |
|---|---|---|---|
| **Train** | 70 % de las reales + **todas** las plantillas | Aprender | ~357 reales + 886 plantillas |
| **Validación** | 10 % | Elegir la mejor época de BETO | ~51 frases **reales** |
| **Test** | 20 % | Medir el resultado final (solo se mira al final) | ~102 frases **reales** |

`0.125` del 80 % restante = 10 % del total.

**Decisiones clave:**
- **Las plantillas solo se usan para entrenar:** el test mide el rendimiento en frases reales
  escritas por personas, no en frases sintéticas fáciles.
- **Validación ≠ test:** la mejor época se elige con validación, así el test no influye en
  ninguna decisión (corrige la limitación del 07).

```python
evaluacion = set(val["descripcion"]) | set(test["descripcion"])
plantillas = plantillas[~plantillas["descripcion"].isin(evaluacion)]
```

Evita **fuga de datos**: si una plantilla es idéntica a una frase de val/test, se quita del train.

### 11.2 SVM – `entrenar_svm(train, seed)`

Igual que en el 06 (TF-IDF + `CalibratedClassifierCV(LinearSVC)`). Se entrenan **dos**:
- **SVM (solo reales):** sin plantillas → sirve de **referencia** para medir cuánto aportan.
- **SVM:** con plantillas.

### 11.3 BETO – `entrenar_beto(train, val, clases, seed, args)`

Como el 07, con mejoras:

```python
ds.map(lambda b: tokenizer(b["descripcion"], truncation=True, max_length=MAX_LENGTH), ...)
data_collator=DataCollatorWithPadding(tokenizer)
```

- **Relleno dinámico (*dynamic padding*):** en vez de rellenar todas las frases a 64 tokens,
  `DataCollatorWithPadding` rellena cada batch solo hasta la frase más larga de ese batch
  (~10 tokens). **~5 veces más rápido** en CPU con el mismo resultado.
- `MAX_LENGTH = 32`: las descripciones son cortas.

```python
warmup_steps=int(0.1 * args.epochs * np.ceil(len(train) / 16)),
learning_rate=args.lr,                  # 3e-5
num_train_epochs=args.epochs,           # 8
metric_for_best_model="eval_loss", greater_is_better=False,
seed=seed,
```

- **Warmup:** durante el primer 10 % de los pasos el *learning rate* sube poco a poco desde 0.
  Evita que los primeros batches (con la capa de clasificación aún aleatoria) desajusten BETO.
- **8 épocas y lr 3e-5:** en el 07 la pérdida seguía bajando en la época 5.
- **Mejor época por `eval_loss`** (pérdida en validación): con solo ~51 frases de validación,
  la accuracy varía a saltos (cada fallo = 2 %); la pérdida es más estable.
- `seed=seed`: reproducibilidad.

```python
def predecir_proba(df):
    logits = trainer.predict(a_dataset(df)).predictions
    e = np.exp(logits - logits.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)
```

*Softmax* implementado con numpy. Restar el máximo evita desbordamientos numéricos (`exp` de
números grandes) sin cambiar el resultado.

### 11.4 Ensemble

```python
p_ens = (p_svm + p_beto) / 2
preds["Ensemble SVM+BETO"] = np.array(clases)[p_ens.argmax(1)]
```

**Ensemble por promedio de probabilidades (*soft voting*):** para cada frase se hace la media de
las probabilidades de SVM y BETO y se elige el contenedor con mayor media.

**Por qué funciona:** SVM (basado en palabras exactas) y BETO (basado en significado) **se
equivocan en frases distintas**. Cuando uno duda y el otro está seguro, gana el seguro.

`assert list(svm.classes_) == clases` comprueba que ambos modelos ordenan las clases igual
(alfabéticamente); si no, la media mezclaría contenedores.

### 11.5 Repetición con varias semillas

```python
for i, seed in enumerate(args.seeds):   # [42, 7, 2024]
```

Con un test de ~102 frases, **cada fallo vale ~1 %**: una sola partición puede dar resultados
engañosos por suerte. Repetir con 3 semillas (3 particiones distintas) y dar **media ± desviación
típica** es mucho más fiable.

### 11.6 Salidas

- **`modelos/resultados_v4.csv`:** accuracy y F1 de cada modelo en cada semilla.
- **`data/errores_v4.csv`:** cada frase mal clasificada (semilla, modelo, frase, real, predicción).
- **Resumen** en consola con media ± desviación.
- **Confusiones más frecuentes** del mejor modelo (pares real→predicción).
- Con la **primera semilla** guarda los modelos para `predecir.py`:
  `modelos/modelo_svm_v4.joblib`, `modelos/modelo_beto_v4/` y
  `figuras/matriz_confusion_v4_ensemble.png`.
- `shutil.rmtree(...)` borra los checkpoints intermedios (~1,3 GB cada uno).

### 11.7 Uso

```powershell
python 09_experimento_v4.py                       # 3 semillas × 8 épocas (~30 min en CPU)
python 09_experimento_v4.py --seeds 42 --epochs 3 # más rápido
python 09_experimento_v4.py --solo-svm            # solo SVM, segundos
```

`argparse` lee estos parámetros de la línea de comandos.

---

## 12. `predecir.py` – Usar el modelo

**Qué hace:** carga un modelo entrenado y predice el contenedor de las frases que escribas.

### Modos de uso

```powershell
python predecir.py                              # interactivo con el ensemble v4
python predecir.py "botella de vino" "pañal"    # predicción directa
python predecir.py --modelo beto "pila"         # elegir modelo
```

| `--modelo` | Modelo cargado | Origen |
|---|---|---|
| `ensemble` (por defecto) | Media SVM v4 + BETO v4 | 09 |
| `svm` | SVM v4 | 09 |
| `beto` | BETO v4 | 09 |
| `svm_v3` | SVM calibrado v3 | 06 |
| `beto_v3` | BETO v3 | 07 |

Si todavía no existe el modelo v4, el valor por defecto es `svm_v3`.

### Funciones

- **`cargar_svm(ruta)`:** carga el `.joblib` y devuelve una función `texto → (clases, probabilidades)`.
- **`cargar_beto(ruta)`:** carga tokenizador + modelo, y lee los nombres de las clases de
  `model.config.id2label` (guardados en el entrenamiento).
- **`cargar_predictor(tipo)`:** elige el modelo; para `ensemble` combina los dos:

```python
p_b = np.array([p_b[clases_b.index(c)] for c in clases_s])
return clases_s, (p_s + p_b) / 2
```

Reordena las probabilidades de BETO en el mismo orden de clases que el SVM antes de promediar.

- **`main()`:** si se pasan frases por argumento, las predice; si no, entra en un bucle
  `input("> ")` hasta que pulses Enter sin escribir.

---

## 13. `config.py` – Configuración compartida

**Qué hace:** centraliza rutas y parámetros para no repetirlos en cada script. Si quieres cambiar
algo común (una ruta, las stopwords), se cambia solo aquí.

### Rutas

```python
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODELOS_DIR = BASE_DIR / "modelos"
FIGURAS_DIR = BASE_DIR / "figuras"

for _d in (DATA_DIR, MODELOS_DIR, FIGURAS_DIR):
    _d.mkdir(exist_ok=True)
```

- `Path(__file__).resolve().parent` = la carpeta donde está `config.py` (`IA_RECICLAJE`).
  Así los scripts funcionan **se ejecuten desde donde se ejecuten**.
- `pathlib.Path` permite unir rutas con `/` y funciona en Windows, Linux y Mac.
- `mkdir(exist_ok=True)`: crea las carpetas si no existen, sin error si ya están.

### Constantes de archivos

| Constante | Archivo | Lo crea |
|---|---|---|
| `CSV_OFF_BRUTO` | `data/openfoodfacts_bruto.csv` | 01 |
| `CSV_OFF_LIMPIO` | `data/openfoodfacts_limpio.csv` | 02 |
| `CSV_BALANCEADO` | `data/dataset_final_balanceado.csv` | 03 |
| `CSV_V2` | `data/dataset_v2_mejorado.csv` | 05 |
| `CSV_V4` | `data/dataset_v4.csv` | 08 |
| `CSV_ERRORES_V4` | `data/errores_v4.csv` | 09 |
| `MODELO_V1` | `modelos/modelo_residuos.joblib` | 04 |
| `MODELO_V2` | `modelos/modelo_residuos_v2.joblib` | 05 |
| `MODELO_V3` | `modelos/modelo_residuos_final.joblib` | 06 |
| `METRICAS_V3` | `modelos/metricas_svm_v3.json` | 06 |
| `BETO_DIR` | `modelos/modelo_beto_residuos/` | 07 |
| `BETO_CHECKPOINTS_DIR` | `modelos/resultados_beto/` (temporal) | 07 |
| `MODELO_SVM_V4` | `modelos/modelo_svm_v4.joblib` | 09 |
| `BETO_V4_DIR` | `modelos/modelo_beto_v4/` | 09 |
| `BETO_V4_CHECKPOINTS_DIR` | `modelos/checkpoints_v4/` (temporal, se borra) | 09 |
| `RESULTADOS_V4` | `modelos/resultados_v4.csv` | 09 |

### Parámetros

- `BETO_MODEL_NAME = "dccuchile/bert-base-spanish-wwm-cased"`: modelo de Hugging Face que se
  descarga la primera vez (~440 MB, queda en caché en `~/.cache/huggingface`).
- `RANDOM_STATE = 42`: semilla común para reproducibilidad.
- `STOPWORDS_ES`: 16 palabras vacías. Mínimas a propósito (ver 5.2).
- `EJEMPLOS_TEST`: los 6 casos trampa que se prueban en todas las iteraciones.

### `crear_tfidf(sublinear_tf=True)`

Fábrica del vectorizador TF-IDF con los parámetros comunes (ver 5.2). Usar una función garantiza
que todos los modelos usan **exactamente** la misma configuración.

---

## 14. `datos_extra.py` – Muestras extra de la v3

**Qué hace:** guarda las 40 frases añadidas en la iteración 3 y la función que carga el dataset v3.
Antes estas frases estaban **copiadas en tres sitios** del notebook; ahora están en uno solo.

- `EXTRA_MARRON`: 20 frases (servilletas sucias, restos, posos de café...).
- `EXTRA_GRIS`: 20 frases (vasos/platos rotos, pañales, colillas, cuchillas...).
- `extra_v3()`: las convierte en un DataFrame con su contenedor.
- `cargar_dataset_v3()`: lee `dataset_v2_mejorado.csv` y le añade las 40 frases.
  Si no existe el CSV v2, avisa de que hay que ejecutar antes el 05.

La usan el 06, el 07 y el 08.

---

## 15. `requirements.txt` y carpetas

### Librerías

| Librería | Para qué |
|---|---|
| `pandas` | Tablas (DataFrames): leer/escribir CSV, filtrar, agrupar |
| `numpy` | Cálculo numérico con arrays |
| `requests` | Peticiones HTTP a la API |
| `scikit-learn` | TF-IDF, modelos clásicos, métricas, `train_test_split` |
| `joblib` | Guardar/cargar modelos de scikit-learn |
| `matplotlib`, `seaborn` | Gráficos (matrices de confusión) |
| `torch` | PyTorch: motor de redes neuronales |
| `transformers` | Hugging Face: BETO, tokenizador, `Trainer` |
| `datasets` | Formato de datos de Hugging Face |
| `accelerate` | Dependencia de `Trainer` para gestionar CPU/GPU |

Instalación: `python -m pip install -r requirements.txt`

### Carpetas

| Carpeta | Contenido |
|---|---|
| `data/` | Todos los CSV (bruto, limpio, datasets v1/v2/v4, errores) |
| `modelos/` | Modelos `.joblib`, carpetas de BETO y métricas |
| `figuras/` | Matrices de confusión en PNG (para la memoria) |

---

## 16. Evolución de resultados

| Iteración | Cambio principal | Mejor modelo | Accuracy |
|---|---|---|---|
| v1 (04) | Primer dataset (OFF + español) | Naive Bayes | ~59 % |
| v2 (05) | +datos en español, OFF con prefijo de envase, SVM | Linear SVM | ~82 % |
| v3 (06) | +40 frases Marron/Gris, SVM calibrado | SVM calibrado | ~82 % |
| BETO v3 (07) | Deep Learning (Transformer) | BETO | ~86 % |
| **v4 (09)** | Sin ruido OFF, +886 plantillas, val separada, 3 semillas | **Ensemble SVM+BETO** | **92,8 % ± 0,6** |

Detalle v4 (media ± desviación, 3 semillas, test solo con frases reales):

| Modelo | Accuracy | F1-Macro |
|---|---|---|
| SVM sin plantillas | 77,8 % ± 5,4 | 79,1 % ± 4,8 |
| SVM con plantillas | 90,5 % ± 2,3 | 91,1 % ± 1,9 |
| BETO con plantillas | 89,5 % ± 2,0 | 89,7 % ± 2,1 |
| **Ensemble SVM + BETO** | **92,8 % ± 0,6** | **93,0 % ± 0,5** |

**Conclusiones:**
1. **Los datos importan más que el modelo:** mejorar los datos (v1→v2, plantillas) dio los
   mayores saltos; cambiar de modelo, mejoras menores.
2. **El ensemble es el mejor y el más estable** (desviación de solo 0,6 puntos).
3. **Limitaciones:**
   - Las cifras v1-v3 y v4 no son directamente comparables (particiones y test distintos).
   - El 92,8 % puede ser algo optimista: las plantillas se diseñaron tras ver los errores. Para
     una cifra totalmente independiente, lo ideal sería que otra persona escribiera 50-100 frases
     nuevas y evaluar solo al final.
   - La confusión más frecuente sigue siendo **Gris ↔ Punto_Limpio**.

---

## 17. Glosario

| Término | Significado |
|---|---|
| **Accuracy** | % de predicciones correctas |
| **Backpropagation** | Algoritmo que calcula cómo ajustar cada peso de la red para reducir el error |
| **Batch** | Grupo de ejemplos que se procesan juntos antes de actualizar los pesos |
| **BERT / BETO** | Modelo Transformer preentrenado; BETO es la versión en español |
| **Checkpoint** | Copia del modelo guardada durante el entrenamiento |
| **Data augmentation** | Generar datos nuevos a partir de los existentes (aquí, con plantillas) |
| **Data leakage (fuga de datos)** | Cuando información del test se cuela en el entrenamiento → resultados falsamente buenos |
| **Desbalanceo** | Unas clases tienen muchos más ejemplos que otras |
| **EDA** | Análisis exploratorio de datos |
| **Ensemble** | Combinar varios modelos para obtener una predicción mejor |
| **Época** | Una pasada completa por todos los datos de entrenamiento |
| **F1 / F1 Macro** | Media armónica de precision y recall / media del F1 de todas las clases |
| **Fine-tuning** | Ajustar un modelo preentrenado a una tarea concreta |
| **Hiperparámetro** | Parámetro que se fija antes de entrenar (C, learning rate, épocas...) |
| **Learning rate** | Tamaño del paso al actualizar los pesos |
| **Logits** | Puntuaciones brutas de la red antes del softmax |
| **Loss (pérdida)** | Medida del error del modelo; el entrenamiento la minimiza |
| **Matriz de confusión** | Tabla real vs predicho que muestra aciertos y confusiones |
| **N-grama** | Secuencia de N palabras seguidas (bigrama = 2) |
| **Overfitting (sobreajuste)** | El modelo memoriza el train y generaliza mal |
| **Pipeline** | Cadena de pasos de procesamiento + modelo en un solo objeto |
| **Precision / Recall** | Fiabilidad de las predicciones de una clase / cobertura de esa clase |
| **Regularización** | Técnica que penaliza la complejidad para evitar el sobreajuste (C, weight_decay) |
| **Semilla (seed / random_state)** | Número que fija el azar para que los resultados sean reproducibles |
| **Softmax** | Función que convierte puntuaciones en probabilidades que suman 1 |
| **Stopwords** | Palabras muy frecuentes y poco informativas que se ignoran |
| **Stratify** | Dividir manteniendo la proporción de cada clase |
| **SVM** | Modelo que separa clases con el hiperplano de máximo margen |
| **TF-IDF** | Representación de texto que pondera las palabras por frecuencia y rareza |
| **Token / Tokenizador** | Trozo de texto (palabra o sub-palabra) / herramienta que trocea el texto |
| **Train / Validación / Test** | Datos para aprender / para elegir hiperparámetros / para la medición final |
| **Transfer learning** | Reutilizar un modelo entrenado en otra tarea |
| **Undersampling** | Reducir los ejemplos de la clase mayoritaria para equilibrar |
| **Warmup** | Subir el learning rate gradualmente al inicio del entrenamiento |
