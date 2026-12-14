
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
 
.stApp {background: radial-gradient(ellipse at 10% 12%,#d1e8ce 0,transparent 42%),radial-gradient(ellipse at 95% 35%,#d4e9e3 0,transparent 45%),linear-gradient(135deg,#f8faf5,#edf3eb);background-attachment:fixed;}
.eco-brand,.eco-hero,.assistant-head,.eco-result,.eco-note {font-family:"Inter","Segoe UI",system-ui,sans-serif;}
.block-container {max-width:1120px;padding-top:1.6rem;}
.eco-brand {font-size:30px;letter-spacing:-1.6px;margin-bottom:8px;}
.eco-hero {position:relative;overflow:hidden;background:radial-gradient(ellipse at 95% 0%,#4c9366 0,transparent 50%),linear-gradient(115deg,#103a2d,#205c43);padding:38px 42px;box-shadow:0 20px 50px #173e3025;border:1px solid #ffffff35;}
.eco-hero:after {content:"";position:absolute;width:270px;height:270px;border:1px solid #ffffff28;border-radius:50%;right:-75px;top:-100px;box-shadow:0 0 0 30px #ffffff0b,0 0 0 65px #ffffff08;pointer-events:none;}
.eco-hero h1 {font-weight:750;line-height:1.12;letter-spacing:-.055em;max-width:850px;}
[data-testid="stMetric"],[data-testid="stVerticalBlockBorderWrapper"],.eco-result {background:#ffffffb8;backdrop-filter:blur(18px);border:1px solid #ffffffdf;box-shadow:0 12px 35px #173e3010;}
.st-key-eco_nav {background:#ffffff99;border-radius:22px;backdrop-filter:blur(20px);}
.stButton button,[data-testid="stPopoverButton"] {transition:background .18s,box-shadow .18s,transform .18s;min-height:48px;border-radius:13px;}
.stButton button:hover,[data-testid="stPopoverButton"]:hover {box-shadow:0 5px 16px #173e3020;transform:translateY(-1px);}
[data-testid="stChatMessage"] {background:#ffffffb8;border:1px solid #ffffff;border-radius:20px;padding:18px;margin-bottom:8px;box-shadow:0 5px 18px #173e300a;}
[data-testid="stChatInput"] {background:#ffffffb8;border-radius:18px;}
.assistant-head {background:linear-gradient(120deg,#143f30,#327554);color:#eaf5e8;padding:26px 32px;border-radius:24px;margin:12px 0 20px;}
.assistant-head h2 {color:white;font-size:36px;margin:4px 0;}
[data-testid="stSidebar"] {background:#e8f0e5e8;}
@media(max-width:600px){.eco-hero{padding:24px}.eco-hero h1{font-size:32px}.assistant-head{padding:20px}}
</style>
""", unsafe_allow_html=True)

# Fondo local opcional: se conserva el degradado si no hay fotografía.
from pathlib import Path
from base64 import b64encode

for extension, mime in (("webp", "image/webp"), ("jpg", "image/jpeg"),
                        ("jpeg", "image/jpeg"), ("png", "image/png")):
    fondo = Path(__file__).resolve().parent / "assets" / f"forest.{extension}"
    if fondo.is_file():
        try:
            imagen = b64encode(fondo.read_bytes()).decode("ascii")
        except OSError:
            continue
        st.markdown(f"""
        <style>
        .stApp {{ isolation: isolate; }}
        .stApp::before {{
            content: "";
            position: fixed;
            inset: -24px;
            z-index: -1;
            pointer-events: none;
            background: linear-gradient(135deg, rgba(246,250,242,.50), rgba(226,240,229,.45)),
                        url("data:{mime};base64,{imagen}") center / cover no-repeat;
            filter: blur(5px) saturate(.9);
        }}
        [data-testid="stAppViewContainer"], [data-testid="stMain"] {{ background: transparent; }}
        </style>
        """, unsafe_allow_html=True)
        break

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

# Navegación nativa: conserva el estado de sesión al cambiar de sección.
if "vista" not in st.session_state:
    st.session_state.vista = "texto"
def navegar(vista):
    st.session_state.vista = vista
with st.container(border=True, key="eco_nav"):
    n1,n2,n3,n4 = st.columns(4)
    with n1:
        with st.popover("Clasificar", use_container_width=True):
            st.button("Clasificar por texto", key="nav_texto", on_click=navegar, args=("texto",), use_container_width=True)
            st.button("Clasificar por imagen", key="nav_imagen", on_click=navegar, args=("imagen",), use_container_width=True)
    for col, nombre, vista in [(n2,"EcoAssistant","asistente"),(n3,"Historial","historial"),(n4,"Estadísticas","estadisticas")]:
        col.button(nombre, key="nav_"+vista, on_click=navegar, args=(vista,), type="primary" if st.session_state.vista==vista else "secondary", use_container_width=True)
pagina = st.session_state.vista
# ==========================================
# CLASIFICADOR
# ==========================================

if pagina == "texto":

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
if pagina == "imagen":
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
                st.caption("Recomendación del modelo textual; comprueba las normas locales." if d["confianza"] >= 50 else "Confianza baja: añade más información antes de reciclarlo.")

if pagina == "asistente":
    st.markdown('<div class="assistant-head"><span class="eco-kicker">ASISTENTE EDUCATIVO · IA LOCAL</span><h2>EcoAssistant.</h2><p>Un futuro más sostenible empieza con una pregunta.</p></div>', unsafe_allow_html=True)
    if "eco_messages" not in st.session_state:
        st.session_state.eco_messages = []
    try:
        r = requests.get(URL_API+"/chat/modelos", timeout=5)
        r.raise_for_status()
        modelos = r.json()["modelos"]
    except (requests.RequestException, ValueError, KeyError):
        modelos = []
    # Modelo interno: Qwen preferido, Llama como alternativa si no está instalado.
    modelo = next((m for m in ("qwen3.5:4b", "llama3.2:latest") if m in modelos), None)
    c1, c2 = st.columns([3,1], vertical_alignment="center")
    if c2.button("Nueva conversación", use_container_width=True):
        st.session_state.eco_messages = []
        st.rerun()
    if not modelo:
        c1.warning("EcoAssistant no está disponible. Comprueba que Ollama está abierto y que Qwen o Llama están instalados.")
    else:
        c1.caption("● Ollama conectado · conversación local")
    mensajes = st.session_state.eco_messages
    with st.chat_message("assistant", avatar="🌿"):
        st.markdown("¡Hola! Soy EcoAssistant. Puedo ayudarte a reducir residuos, reutilizar objetos y aprender a reciclar mejor.")
    pregunta = None
    if not mensajes:
        cols = st.columns(2)
        for i, ejemplo in enumerate(["¿Cómo reduzco los residuos en casa?", "¿Cómo empiezo a compostar?", "¿Qué errores de reciclaje son frecuentes?", "¿Cómo reutilizo envases de vidrio?"]):
            if cols[i%2].button(ejemplo, key="chat_sug_"+str(i), disabled=not modelo, use_container_width=True):
                pregunta = ejemplo
    for m in mensajes:
        with st.chat_message(m["role"], avatar="🌿" if m["role"] == "assistant" else "👤"):
            st.markdown(m["content"])
    entrada = st.chat_input("Pregunta sobre reciclaje y sostenibilidad…", disabled=not modelo, max_chars=2000)
    pregunta = entrada or pregunta
    if pregunta:
        mensajes.append({"role":"user","content":pregunta})
        with st.chat_message("user", avatar="👤"):
            st.markdown(pregunta)
        with st.chat_message("assistant", avatar="🌿"):
            partes = []
            def flujo():
                import json
                with requests.post(URL_API+"/chat", json={"modelo":modelo,"mensajes":mensajes[-12:]}, stream=True, timeout=(5,180)) as r:
                    r.raise_for_status()
                    for linea in r.iter_lines():
                        if not linea:
                            continue
                        evento = json.loads(linea)
                        if evento.get("error"):
                            raise RuntimeError(evento["error"])
                        texto = evento.get("texto","")
                        if texto:
                            partes.append(texto)
                            yield texto
            try:
                st.write_stream(flujo())
                if partes:
                    mensajes.append({"role":"assistant","content":"".join(partes)})
                else:
                    st.warning("El modelo no devolvió una respuesta. Inténtalo de nuevo.")
            except (requests.RequestException, ValueError, RuntimeError) as exc:
                st.error("No se pudo completar la respuesta. Comprueba Ollama e inténtalo de nuevo.")
                if partes:
                    mensajes.append({"role":"assistant","content":"".join(partes)+" [Respuesta interrumpida]"})
    st.caption("IA generativa preentrenada · Puede cometer errores. Consulta las normas de tu municipio. Para clasificar residuos utiliza Clasificar.")

# ==========================================
# HISTORIAL
# ==========================================

if pagina == "historial":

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

if pagina == "estadisticas":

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
