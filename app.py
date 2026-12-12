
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

# Identidad visual
from html import escape
import hashlib
import random

st.markdown("""
<style>
.stApp {background: #F4F7F1; color:#183D30;}
[data-testid="stHeader"] {background:transparent;}
[data-testid="stToolbar"], #MainMenu, footer {visibility:hidden;}
.block-container {max-width:1180px;padding-top:2.5rem;padding-bottom:3rem;}
[data-testid="stSidebar"] {background:#E7EFE5;}
h1,h2,h3 {letter-spacing:-.035em;color:#123D2D;}
.eco-hero {background:linear-gradient(115deg,#123D2D,#236548);border-radius:24px;padding:32px 38px;margin:12px 0 24px;color:white;}
.eco-hero h1 {color:white;font-size:clamp(28px,4vw,48px);margin:8px 0;}
.eco-hero p {color:#D1E6D8;margin:0;}
.eco-kicker {color:#BCEB9D;font-size:12px;font-weight:700;letter-spacing:2px;}
.eco-brand {font-size:26px;font-weight:800;letter-spacing:-1px;color:#123D2D;}
.eco-brand span {color:#32865C;}
[data-testid="stMetric"], [data-testid="stVerticalBlockBorderWrapper"] {background:white;border:1px solid #DCE7DB;border-radius:18px;padding:16px;box-shadow:0 4px 18px #123D2D08;}
.stButton button, .stDownloadButton button, [data-testid="stFormSubmitButton"] button {border-radius:12px;min-height:44px;font-weight:600;}
button[kind="primary"] {background:#236548!important;color:white!important;border-color:#236548!important;}
[data-testid="stTabs"] [role="tablist"] {gap:8px;background:white;border-radius:16px;padding:8px;flex-wrap:wrap;}
[data-testid="stTabs"] [role="tab"] {border-radius:10px;padding:10px 14px;font-weight:600;}
[data-testid="stTabs"] [aria-selected="true"] {background:#E2EFE0;color:#123D2D;}
[data-testid="stFileUploaderDropzone"] {background:white;border:1px dashed #91B29B;border-radius:16px;}
.eco-result {background:white;border-radius:20px;padding:24px;border:1px solid #DCE7DB;border-left:7px solid var(--accent);margin:12px 0;}
.eco-result h2 {margin:8px 0;}
.eco-note {background:#E6F0E2;border-radius:14px;padding:16px;margin:10px 0;}
@media(max-width:600px){.eco-hero{padding:24px}.block-container{padding-left:1rem;padding-right:1rem}}
</style>
""", unsafe_allow_html=True)

def sugerencias(texto):
    t = texto.casefold()
    grupos = [
        (("papel","servilleta","folio"), ["Papel limpio o periódico","Papel sucio con restos de comida","Papel plastificado"]),
        (("cartón","carton","caja"), ["Caja de cartón limpia","Caja de pizza con restos de comida","Brik de leche vacío"]),
        (("vidrio","cristal","vaso"), ["Botella de vidrio vacía","Vaso de cristal roto","Espejo roto"]),
        (("plástico","plastico"), ["Botella de plástico vacía","Cepillo de dientes de plástico","Juguete de plástico"]),
        (("metal","lata"), ["Lata de refresco vacía","Sartén vieja","Pieza metálica"]),
    ]
    for claves, opciones in grupos:
        if any(c in t for c in claves):
            return opciones
    return []

def registrar(datos):
    st.session_state.historial.append({
        "Hora": datetime.now().strftime("%H:%M:%S"),
        "Residuo": datos["descripcion"],
        "Contenedor": datos["informacion"]["nombre"],
        "Confianza (%)": datos["confianza"],
        "Tiempo (ms)": round(datos["tiempo"]*1000,2)
    })

def consultar(texto):
    r = requests.post(URL_API+"/predecir", json={"descripcion":texto}, timeout=60)
    r.raise_for_status()
    return r.json()

def tarjeta(datos, provisional=False):
    info=datos["informacion"]
    color=info["color"]
    etiqueta="Hipótesis del modelo · pendiente de aclaración" if provisional else "Recomendación del modelo"
    st.markdown(f'<div class="eco-result" style="--accent:{color}"><small>{etiqueta}</small><h2>{escape(info["icono"])} {escape(info["nombre"])}</h2><p>{escape(info["descripcion"])}</p></div>',unsafe_allow_html=True)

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

st.markdown('<div class="eco-brand">◈ Eco<span>Classify.</span></div>',unsafe_allow_html=True)
st.markdown('<div class="eco-hero"><div class="eco-kicker">INTELIGENCIA PARA UN FUTURO SOSTENIBLE</div><h1>Pequeñas acciones. Grandes cambios.</h1><p>Recicla mejor. Aprende en cada consulta.</p></div>',unsafe_allow_html=True)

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

    if "descripcion_pendiente" in st.session_state:
        st.session_state.descripcion=st.session_state.pop("descripcion_pendiente")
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

    if st.session_state.resultado is not None and st.session_state.resultado["descripcion"] == descripcion.strip():

        datos = st.session_state.resultado

        info = datos["informacion"]

        confianza = datos["confianza"]

        st.divider()

        st.subheader("Resultado de la clasificación")

        st.caption(
            "Residuo analizado: " + datos["descripcion"]
        )

        baja = confianza < 50
        tarjeta(datos, provisional=baja)
        if baja:
            st.markdown("### Vamos a concretar un poco")
            st.write("La composición, el uso y el estado del residuo pueden cambiar su destino. Selecciona una descripción solo si coincide con tu residuo.")
            opciones = sugerencias(datos["descripcion"])
            clave = hashlib.sha256(datos["descripcion"].encode()).hexdigest()[:16]
            elegida = st.radio("¿Cuál se parece a tu residuo?", opciones+["Otra descripción"], index=None, key="op_"+clave) if opciones else "Otra descripción"
            detalle = st.text_input("Describe el objeto, su material y su estado", key="detalle_"+clave, max_chars=300) if elegida=="Otra descripción" else (elegida or "")
            if st.button("Volver a analizar", key="refinar_"+clave, type="primary", disabled=not conectado or not detalle.strip() or detalle.strip()==datos["descripcion"]):
                try:
                    nuevo=consultar(detalle.strip())
                    st.session_state.resultado=nuevo
                    st.session_state.feedback_enviado=False
                    st.session_state.descripcion_pendiente=nuevo["descripcion"]
                    registrar(nuevo)
                    st.rerun()
                except requests.exceptions.RequestException:
                    st.error("No se pudo completar la consulta.")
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

        if not baja:
            st.info("💡 Consejo: " + info["consejo"])
        with st.expander("Detalles de inteligencia artificial", expanded=False):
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

            with st.form("feedback_form_"+hashlib.sha256(datos["descripcion"].encode()).hexdigest()[:16]):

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
    modo = st.radio("Origen de la imagen", ["Subir fotografía", "Hacer fotografía"], horizontal=True)
    archivo = st.camera_input("Captura tu residuo", key="camara") if modo=="Hacer fotografía" else st.file_uploader("Sube una fotografía", type=["jpg", "jpeg", "png"], key="galeria")
    if archivo is None:
        st.info("Coloca un solo residuo, con buena iluminación y un fondo sencillo.")
    if archivo is not None:
        import hashlib
        identidad = hashlib.sha256(archivo.getvalue()).hexdigest()
        if st.session_state.get("imagen_id") != identidad:
            st.session_state.imagen_id = identidad
            st.session_state.pop("resultado_visual", None)
            st.session_state.pop("resultado_aclaracion", None)
            st.session_state.pop("aclaracion_visual", None)
        izquierda, derecha = st.columns([1,1], gap="large")
        izquierda.image(archivo, use_container_width=True)
        if derecha.button("Analizar fotografía", type="primary", disabled=not conectado, use_container_width=True):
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
            derecha.metric("Material estimado", {"carton":"Cartón","plastico":"Plástico"}.get(visual["material"],visual["material"].capitalize()))
            derecha.metric("Puntuación visual", f"{visual['confianza_material']:.2f}%")
            st.caption(f"Inferencia: {visual['tiempo']*1000:.2f} ms. La puntuación no garantiza un acierto.")
            if visual["resultado"] and visual["confianza_material"] >= 50:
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
                if d["confianza"] >= 50:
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
    preguntas += [
        ("¿Dónde va una lata de refresco vacía?", "Amarillo", "Es un envase metálico."),
        ("¿Dónde va una caja de cartón limpia?", "Azul", "El cartón limpio se recoge con el papel."),
        ("¿Dónde llevar un aparato electrónico roto?", "Punto_Limpio", "Los aparatos electrónicos requieren recogida específica."),
        ("¿Dónde van las cáscaras de huevo?", "Marron", "Son residuos orgánicos."),
        ("¿Dónde va una botella de vino vacía?", "Verde", "Es un envase de vidrio."),
        ("¿Dónde va una colilla apagada?", "Gris", "Es un residuo de fracción resto."),
    ]
    if "quiz_orden" not in st.session_state:
        st.session_state.quiz_orden=random.sample(range(len(preguntas)),6)
        st.session_state.quiz_respuestas=[]
        st.session_state.quiz_ronda=0
    orden=st.session_state.quiz_orden
    respuestas=st.session_state.quiz_respuestas
    i=len(respuestas)
    st.progress(i/len(orden))
    if i < len(orden):
        q, correcta, explicacion=preguntas[orden[i]]
        with st.container(border=True):
            st.caption(f"PREGUNTA {i+1} DE {len(orden)}")
            st.subheader(q)
            seleccion=st.radio("Selecciona un contenedor",list(opciones_quiz),index=None,format_func=opciones_quiz.get,key=f"eco_quiz_{st.session_state.quiz_ronda}_{i}")
            if st.button("Comprobar respuesta",type="primary",disabled=seleccion is None):
                respuestas.append(seleccion)
                st.rerun()
    else:
        aciertos=sum(r==preguntas[j][1] for r,j in zip(respuestas,orden))
        st.metric("Tu puntuación",f"{aciertos}/{len(orden)}")
    if i:
        q, correcta, explicacion=preguntas[orden[i-1]]
        (st.success if respuestas[-1]==correcta else st.warning)(f"{q} — {opciones_quiz[correcta]}. {explicacion}")
    if i==len(orden):
        with st.expander("Revisar todas las respuestas"):
            for r,j in zip(respuestas,orden):
                q,c,e=preguntas[j]
                (st.success if r==c else st.warning)(f"{q} — {opciones_quiz[c]}. {e}")
        if st.button("Jugar otra vez",type="primary"):
            st.session_state.quiz_orden=random.sample(range(len(preguntas)),6)
            st.session_state.quiz_respuestas=[]
            st.session_state.quiz_ronda+=1
            st.rerun()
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
