
import streamlit as st
import requests
import pandas as pd
from datetime import datetime

URL_API = "http://127.0.0.1:8000"

st.set_page_config(
    page_title="EcoClassify",
    page_icon="♻️",
    layout="wide"
)

# Estado de la aplicación

if "historial" not in st.session_state:
    st.session_state.historial = []

if "resultado" not in st.session_state:
    st.session_state.resultado = None

if "descripcion" not in st.session_state:
    st.session_state.descripcion = ""

if "feedback_enviado" not in st.session_state:
    st.session_state.feedback_enviado = False

# Diseño

st.markdown("""
<style>
    .block-container {
        max-width: 1100px;
        padding-top: 3rem;
    }

    .stButton > button {
        border-radius: 8px;
    }

    div[data-testid="stMetric"] {
        border: 1px solid rgba(128,128,128,0.25);
        border-radius: 12px;
        padding: 15px;
    }
</style>
""", unsafe_allow_html=True)

# Conexión con el backend

try:

    respuesta = requests.get(
        URL_API + "/health",
        timeout=3
    )

    conectado = respuesta.status_code == 200

except requests.exceptions.RequestException:

    conectado = False

# Sidebar

with st.sidebar:

    st.title("♻️ EcoClassify")

    st.caption("Asistente inteligente de reciclaje")

    st.divider()

    if conectado:
        st.success("API conectada")
    else:
        st.error("API desconectada")

    st.subheader("Modelo de IA")

    if conectado:

        try:

            respuesta = requests.get(
                URL_API + "/modelo",
                timeout=3
            )

            respuesta.raise_for_status()

            modelo = respuesta.json()

            st.write("**Algoritmo:**", modelo["algoritmo"])
            st.write("**Vectorización:**", modelo["vectorizacion"])
            st.write("**Versión:**", modelo["version"])

        except requests.exceptions.RequestException:

            st.warning("Información no disponible.")

    st.divider()

    st.subheader("Contenedores")

    st.write("🟡 Amarillo — Envases")
    st.write("🟢 Verde — Vidrio")
    st.write("🔵 Azul — Papel y cartón")
    st.write("🟤 Marrón — Orgánico")
    st.write("⚫ Gris — Resto")
    st.write("♻️ Punto limpio — Especiales")

    st.divider()

    st.caption("RAIA · Proyecto de inteligencia artificial")

# Información de contenedores

contenedores = {}

if conectado:

    try:

        respuesta = requests.get(
            URL_API + "/contenedores",
            timeout=3
        )

        respuesta.raise_for_status()

        contenedores = respuesta.json()

    except requests.exceptions.RequestException:

        st.warning("No se han podido cargar los contenedores.")

# Cabecera

st.title("♻️ EcoClassify")

st.write(
    "Descubre dónde reciclar tus residuos "
    "mediante inteligencia artificial."
)

tab1, tab4, tab5, tab2, tab3 = st.tabs([
    "🔍 Texto",
    "📷 Fotografía",
    "🎓 Aprende",
    "📋 Historial",
    "📊 Estadísticas"
])

# ==========================================
# CLASIFICADOR
# ==========================================

with tab1:

    st.subheader("¿Qué quieres reciclar hoy?")

    st.caption("Prueba con alguno de estos ejemplos:")

    ejemplos = [
        "Botella de vidrio",
        "Brik de leche",
        "Caja de cartón",
        "Piel de plátano",
        "Cepillo de dientes",
        "Pila usada"
    ]

    columnas = st.columns(3)

    for i, ejemplo in enumerate(ejemplos):

        if columnas[i % 3].button(
            ejemplo,
            key=f"ejemplo_{i}",
            use_container_width=True
        ):
            st.session_state.descripcion = ejemplo
            st.session_state.resultado = None

    descripcion = st.text_input(
        "Descripción del residuo",
        placeholder="Ejemplo: botella de vino vacía",
        key="descripcion",
        max_chars=300
    )

    if st.button(
        "Clasificar residuo",
        type="primary",
        use_container_width=True,
        disabled=not conectado
    ):

        if not descripcion.strip():

            st.warning("Introduce una descripción válida.")

        else:

            st.session_state.resultado = None

            try:

                with st.spinner("Analizando el residuo..."):

                    respuesta = requests.post(
                        URL_API + "/predecir",
                        json={"descripcion": descripcion},
                        timeout=60
                    )

                if respuesta.status_code == 200:

                    datos = respuesta.json()

                    st.session_state.resultado = datos

                    st.session_state.feedback_enviado = False

                    st.session_state.historial.append({
                        "Hora": datetime.now().strftime("%H:%M:%S"),
                        "Residuo": datos["descripcion"],
                        "Contenedor": datos["informacion"]["nombre"],
                        "Confianza (%)": datos["confianza"],
                        "Tiempo (ms)": round(
                            datos["tiempo"] * 1000, 2
                        )
                    })

                else:

                    st.error(
                        respuesta.json().get(
                            "detail",
                            "Error en la predicción."
                        )
                    )

            except requests.exceptions.RequestException:

                st.error("No se ha podido conectar con FastAPI.")

    # Resultado

    if st.session_state.resultado is not None:

        datos = st.session_state.resultado

        info = datos["informacion"]

        confianza = datos["confianza"]

        st.divider()

        st.subheader("Resultado de la clasificación")

        st.caption(
            "Residuo analizado: " + datos["descripcion"]
        )

        st.markdown(
            f"""
            <div style="
                border: 2px solid {info['color']};
                border-radius: 14px;
                padding: 25px;
                margin-bottom: 20px;
            ">
                <p style="margin: 0; font-size: 14px;">
                    Contenedor recomendado por el modelo
                </p>
                <h1 style="
                    color: {info['color']};
                    margin: 10px 0;
                    font-size: 36px;
                ">
                    {info['icono']} {info['nombre']}
                </h1>
                <p style="margin: 0;">
                    {info['descripcion']}
                </p>
            </div>
            """,
            unsafe_allow_html=True
        )

        if datos["nivel_confianza"] == "Alta":

            st.success("Predicción con confianza alta.")

        elif datos["nivel_confianza"] == "Moderada":

            st.warning(
                "Confianza moderada. "
                "Comprueba el material del residuo."
            )

        else:

            st.warning(
                "Confianza baja. "
                "Añade más información antes de reciclarlo."
            )

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Confianza estimada",
            f"{confianza:.2f}%"
        )

        col2.metric(
            "Tiempo de predicción",
            f"{datos['tiempo'] * 1000:.2f} ms"
        )

        col3.metric(
            "Nivel de confianza",
            datos["nivel_confianza"]
        )

        st.progress(confianza / 100)

        st.caption(
            "La confianza del modelo no garantiza "
            "que la clasificación sea correcta."
        )

        st.info("💡 Consejo: " + info["consejo"])

        # Probabilidades de todas las categorías

        st.subheader("Probabilidades del modelo")

        probabilidades = sorted(
            datos["probabilidades"].items(),
            key=lambda x: x[1],
            reverse=True
        )

        for clase, probabilidad in probabilidades:

            informacion = contenedores.get(clase, {})

            color = informacion.get("color", "#64748B")
            nombre = informacion.get("nombre", clase)
            icono = informacion.get("icono", "")

            st.markdown(
                f"""
                <div style="margin-bottom: 12px;">
                    <div style="
                        display: flex;
                        justify-content: space-between;
                        margin-bottom: 5px;
                    ">
                        <span>{icono} {nombre}</span>
                        <strong>{probabilidad:.2f}%</strong>
                    </div>
                    <div style="
                        background: rgba(128,128,128,0.15);
                        border-radius: 6px;
                        height: 12px;
                        overflow: hidden;
                    ">
                        <div style="
                            background: {color};
                            width: {probabilidad}%;
                            height: 12px;
                            border-radius: 6px;
                        "></div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )

        # Feedback

        st.divider()

        st.subheader("¿Ha sido correcta la clasificación?")

        if st.session_state.feedback_enviado:

            st.success("¡Gracias por tu colaboración!")

        else:

            with st.form("feedback_form"):

                valoracion = st.radio(
                    "Valora la predicción",
                    ["Correcta", "Incorrecta"],
                    horizontal=True
                )

                opciones = list(contenedores.keys())

                if opciones:

                    indice = opciones.index(
                        datos["contenedor"]
                    )

                    correccion = st.selectbox(
                        "Contenedor correcto (si es incorrecta)",
                        opciones,
                        index=indice,
                        format_func=lambda x: contenedores[x]["nombre"]
                    )

                    enviar = st.form_submit_button(
                        "Enviar feedback"
                    )

                    if enviar:

                        if valoracion == "Correcta":

                            correccion = datos["contenedor"]

                        if (
                            valoracion == "Incorrecta"
                            and correccion == datos["contenedor"]
                        ):

                            st.warning(
                                "Selecciona un contenedor diferente."
                            )

                        else:

                            try:

                                respuesta = requests.post(
                                    URL_API + "/feedback",
                                    json={
                                        "descripcion": datos["descripcion"],
                                        "prediccion": datos["contenedor"],
                                        "correccion": correccion,
                                        "confianza": datos["confianza"]
                                    },
                                    timeout=5
                                )

                                if respuesta.status_code == 200:

                                    st.session_state.feedback_enviado = True

                                    st.rerun()

                                else:

                                    st.error("Error al guardar el feedback.")

                            except requests.exceptions.RequestException:

                                st.error("No se ha podido conectar con la API.")

                else:

                    st.warning("Contenedores no disponibles.")

# Clasificador visual
with tab4:
    st.subheader("Identifica un residuo con una fotografía")
    st.caption("El modelo reconoce seis materiales; no identifica todos los objetos ni residuos.")
    archivo = st.file_uploader("Sube una fotografía", type=["jpg", "jpeg", "png"])
    if archivo is not None:
        import hashlib
        identidad = hashlib.sha256(archivo.getvalue()).hexdigest()
        if st.session_state.get("imagen_id") != identidad:
            st.session_state.imagen_id = identidad
            st.session_state.pop("resultado_visual", None)
            st.session_state.pop("resultado_aclaracion", None)
            st.session_state.pop("aclaracion_visual", None)
        st.image(archivo, width=320)
        if st.button("Analizar fotografía", type="primary", disabled=not conectado):
            st.session_state.pop("resultado_visual", None)
            st.session_state.pop("resultado_aclaracion", None)
            try:
                with st.spinner("Reconociendo material..."):
                    r = requests.post(URL_API + "/predecir-imagen", files={"archivo": (archivo.name, archivo.getvalue(), archivo.type)}, timeout=180)
                    r.raise_for_status()
                    st.session_state.resultado_visual = r.json()
            except requests.exceptions.RequestException as exc:
                st.error(f"No se pudo analizar la imagen: {exc}")
        visual = st.session_state.get("resultado_visual")
        if visual:
            st.metric("Material estimado", visual["material"].capitalize())
            st.metric("Puntuación visual", f"{visual['confianza_material']:.2f}%")
            st.caption(f"Inferencia: {visual['tiempo']*1000:.2f} ms. La puntuación no garantiza un acierto.")
            if visual["resultado"]:
                info = visual["resultado"]["informacion"]
                st.info(f"Propuesta si está limpio: {info['icono']} {info['nombre']}. {info['consejo']}")
            else:
                st.warning("El material no basta para recomendar un contenedor.")
            ejemplos_visuales = {"glass": "Ej.: vaso de cristal roto o botella de vidrio", "plastic": "Ej.: botella de plástico o cepillo de dientes", "metal": "Ej.: lata de refresco o sartén vieja", "paper": "Ej.: servilleta sucia o folio limpio", "cardboard": "Ej.: caja de pizza manchada o caja limpia"}
            detalle = st.text_input("Describe el objeto y su estado para confirmar el contenedor", placeholder=ejemplos_visuales.get(visual["clase"], "Ej.: piel de plátano"), key="aclaracion_visual", max_chars=300)
            if st.button("Confirmar mediante texto", disabled=not conectado or not detalle.strip()):
                st.session_state.pop("resultado_aclaracion", None)
                try:
                    r = requests.post(URL_API + "/predecir", json={"descripcion": detalle}, timeout=60)
                    r.raise_for_status()
                    d = r.json()
                    st.session_state.resultado_aclaracion = d
                    st.session_state.historial.append({"Hora": datetime.now().strftime("%H:%M:%S"), "Residuo": d["descripcion"], "Contenedor": d["informacion"]["nombre"], "Confianza (%)": d["confianza"], "Tiempo (ms)": round(d["tiempo"]*1000, 2)})
                except requests.exceptions.RequestException as exc:
                    st.error(f"No se pudo confirmar: {exc}")
            d = st.session_state.get("resultado_aclaracion")
            if d and d["descripcion"] == detalle.strip():
                info = d["informacion"]
                st.subheader(f"{info['icono']} {info['nombre']}")
                st.write(info["descripcion"])
                st.info(info["consejo"])
                st.metric("Confianza textual", f"{d['confianza']:.2f}%")
                st.caption("Recomendación del modelo textual; comprueba las normas locales.")

with tab5:
    st.subheader("Aprende a reciclar")
    preguntas = [
        ("¿Dónde va un brik de leche vacío?", "Amarillo", "Es un envase compuesto, no papel puro."),
        ("¿Dónde va un periódico limpio?", "Azul", "El papel limpio se recoge por separado."),
        ("¿Dónde va un tarro de vidrio vacío?", "Verde", "Es un envase de vidrio."),
        ("¿Dónde van los restos de fruta?", "Marron", "Son residuos orgánicos."),
        ("¿Dónde va un pañal usado?", "Gris", "Pertenece a la fracción resto."),
        ("¿Dónde llevar una pila gastada?", "Punto_Limpio", "Requiere recogida específica; también existen contenedores de pilas."),
    ]
    opciones_quiz = {"Amarillo":"🟡 Amarillo", "Azul":"🔵 Azul", "Verde":"🟢 Verde", "Marron":"🟤 Marrón", "Gris":"⚫ Gris", "Punto_Limpio":"♻️ Punto limpio"}
    with st.form("quiz_reciclaje"):
        respuestas = [st.radio(q, list(opciones_quiz), index=None, format_func=opciones_quiz.get, key=f"quiz_{i}") for i, (q, _, _) in enumerate(preguntas)]
        evaluar = st.form_submit_button("Comprobar respuestas")
    if evaluar:
        if None in respuestas:
            st.warning("Responde todas las preguntas.")
        else:
            aciertos = sum(r == correcta for r, (_, correcta, _) in zip(respuestas, preguntas))
            st.metric("Resultado", f"{aciertos}/{len(preguntas)}")
            for r, (q, correcta, explicacion) in zip(respuestas, preguntas):
                mensaje = f"{q} — {opciones_quiz[correcta]}. {explicacion}"
                (st.success if r == correcta else st.warning)(mensaje)
    st.caption("Actividad educativa con respuestas predefinidas, independiente de la IA.")

# ==========================================
# HISTORIAL
# ==========================================

with tab2:

    st.subheader("Historial de consultas")

    if st.session_state.historial:

        df = pd.DataFrame(
            st.session_state.historial
        )

        st.dataframe(
            df.iloc[::-1],
            use_container_width=True,
            hide_index=True
        )

        col1, col2 = st.columns(2)

        col1.metric(
            "Consultas realizadas",
            len(df)
        )

        col2.metric(
            "Confianza media",
            f"{df['Confianza (%)'].mean():.2f}%"
        )

        st.subheader("Distribución por contenedores")

        st.bar_chart(
            df["Contenedor"].value_counts()
        )

        st.download_button(
            "Descargar historial CSV",
            df.to_csv(index=False).encode("utf-8-sig"),
            file_name="historial_reciclaje.csv",
            mime="text/csv"
        )

        if st.button("Borrar historial"):

            st.session_state.historial = []

            st.rerun()

    else:

        st.info("Todavía no has realizado ninguna consulta.")

# ==========================================
# ESTADÍSTICAS
# ==========================================

with tab3:

    st.subheader("Estadísticas del sistema")

    if conectado:

        try:

            respuesta = requests.get(
                URL_API + "/estadisticas",
                timeout=5
            )

            respuesta.raise_for_status()

            estadisticas = respuesta.json()

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Valoraciones recibidas",
                estadisticas["total_feedback"]
            )

            col2.metric(
                "Predicciones aceptadas",
                estadisticas["correctas"]
            )

            col3.metric(
                "Predicciones corregidas",
                estadisticas["incorrectas"]
            )

            if estadisticas["total_feedback"] > 0:

                st.metric(
                    "Porcentaje de valoraciones positivas",
                    f"{estadisticas['porcentaje_correctas']:.2f}%"
                )

                df_feedback = pd.DataFrame({
                    "Valoraciones": [
                        estadisticas["correctas"],
                        estadisticas["incorrectas"]
                    ]
                }, index=["Correctas", "Incorrectas"])

                st.bar_chart(df_feedback)

            else:

                st.info("Todavía no se ha recibido feedback.")

            st.caption(
                "Estas estadísticas proceden de las valoraciones "
                "de los usuarios y no equivalen a la accuracy "
                "del modelo sobre el conjunto de test."
            )

        except requests.exceptions.RequestException:

            st.error("No se han podido cargar las estadísticas.")

    else:

        st.warning("El servidor FastAPI no está disponible.")

st.divider()

st.caption(
    "EcoClassify · Machine Learning · NLP · FastAPI · Streamlit"
)
