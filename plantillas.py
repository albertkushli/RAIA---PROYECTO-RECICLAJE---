# -*- coding: utf-8 -*-
"""Generación de ejemplos sintéticos por plantillas "{objeto} {estado}".

Los estados (roto, viejo, usado, sucio...) se reparten entre TODAS las clases para que
el modelo aprenda que el contenedor lo decide el objeto, no el adjetivo. También se
incluyen contrastes difíciles: "lata de pintura" (Punto_Limpio) vs "lata de refresco"
(Amarillo), "vaso de cristal roto" (Gris) vs "botella de vidrio rota" (Verde), etc.
"""

import random

# Cada estado es (masculino, femenino); "" = sin estado
E_ENVASE = [("", ""), ("vacio", "vacia"), ("usado", "usada"), ("sucio", "sucia"),
            ("aplastado", "aplastada"), ("roto", "rota"), ("abierto", "abierta"), ("viejo", "vieja")]
E_VIDRIO = [("", ""), ("vacio", "vacia"), ("roto", "rota"), ("sin tapon", "sin tapon"),
            ("usado", "usada"), ("limpio", "limpia"), ("sucio", "sucia")]
E_CARTON = [("", ""), ("vacio", "vacia"), ("limpio", "limpia"), ("roto", "rota"),
            ("doblado", "doblada"), ("aplastado", "aplastada"), ("usado", "usada"), ("viejo", "vieja")]
E_PAPEL = [("", ""), ("viejo", "vieja"), ("usado", "usada"), ("arrugado", "arrugada"),
           ("roto", "rota"), ("escrito", "escrita")]
E_ORGANICO = [("", ""), ("podrido", "podrida"), ("pasado", "pasada"), ("en mal estado", "en mal estado"),
              ("estropeado", "estropeada"), ("con moho", "con moho"), ("mordido", "mordida"),
              ("sobrante", "sobrante")]
E_PAPEL_SUCIO = [("sucio de aceite", "sucia de aceite"), ("manchado de grasa", "manchada de grasa"),
                 ("con restos de comida", "con restos de comida"), ("manchado de salsa", "manchada de salsa"),
                 ("sucio de comida", "sucia de comida")]
E_GRIS = [("", ""), ("roto", "rota"), ("viejo", "vieja"), ("usado", "usada"),
          ("gastado", "gastada"), ("sucio", "sucia"), ("estropeado", "estropeada")]
E_PUNTO_LIMPIO = [("", ""), ("roto", "rota"), ("viejo", "vieja"), ("estropeado", "estropeada"),
                  ("averiado", "averiada"), ("que no funciona", "que no funciona"), ("usado", "usada")]

AMARILLO = [
    ("botella de plastico", "f"), ("botella de agua", "f"), ("botella de refresco de plastico", "f"),
    ("garrafa de plastico", "f"), ("bote de champu", "m"), ("bote de gel", "m"),
    ("bote de detergente", "m"), ("bote de suavizante", "m"), ("bote de lejia", "m"),
    ("envase de yogur", "m"), ("tarrina de plastico", "f"), ("tarrina de mantequilla", "f"),
    ("tarrina de queso de untar", "f"), ("bandeja de corcho blanco", "f"), ("bandeja de porexpan", "f"),
    ("bandeja de plastico", "f"), ("bolsa de plastico", "f"), ("bolsa de patatas fritas", "f"),
    ("envoltorio de plastico", "m"), ("film transparente", "m"), ("papel film", "m"),
    ("papel de aluminio", "m"), ("papel albal", "m"), ("bandeja de aluminio", "f"),
    ("lata de refresco", "f"), ("lata de cerveza", "f"), ("lata de atun", "f"),
    ("lata de conserva", "f"), ("lata de aluminio", "f"), ("lata de sardinas", "f"),
    ("brik de leche", "m"), ("brik de zumo", "m"), ("tetrabrik", "m"), ("brik de caldo", "m"),
    ("tapon de plastico", "m"), ("tapa metalica", "f"), ("capsula de cafe de aluminio", "f"),
    ("tubo de pasta de dientes", "m"), ("vaso de plastico", "m"), ("plato de plastico desechable", "m"),
    ("envase de plastico", "m"), ("malla de naranjas", "f"), ("bote de ketchup", "m"),
    ("envoltorio de chocolatina", "m"), ("bolsa de congelados", "f"), ("botella de leche de plastico", "f"),
    ("bote de desodorante en spray", "m"), ("bandeja de carne de corcho blanco", "f"),
]
AMARILLO_PLANTILLAS = {
    "envase de plastico de {}": ["yogur", "queso", "embutido", "jamon", "galletas", "fruta",
                                 "ensalada", "hummus", "aceitunas", "fiambre", "helado", "natillas"],
    "lata de {}": ["atun", "mejillones", "berberechos", "melocoton en almibar", "maiz", "refresco",
                   "cerveza", "bebida energetica", "tomate", "aceitunas", "sardinas", "fabada"],
    "brik de {}": ["leche", "zumo de naranja", "caldo de pollo", "nata", "tomate frito",
                   "batido de chocolate", "bebida de avena", "gazpacho", "vino", "leche de almendras"],
    "bolsa de {}": ["patatas fritas", "frutos secos", "ensalada", "congelados", "pan de molde",
                    "gominolas", "snacks", "arroz", "pasta"],
}
AMARILLO_EXTRA = ["spray vacio", "aerosol vacio", "bote de espuma de afeitar vacio",
                  "bote de laca vacio", "corcho blanco de embalaje", "porexpan de embalaje"]

VERDE = [
    ("botella de vino", "f"), ("botella de cerveza", "f"), ("botellin de cerveza", "m"),
    ("botella de vidrio", "f"), ("botella de cristal", "f"), ("botella de cava", "f"),
    ("botella de licor", "f"), ("botella de aceite de vidrio", "f"), ("tarro de cristal", "m"),
    ("tarro de vidrio", "m"), ("tarro de mermelada", "m"), ("tarro de miel", "m"),
    ("frasco de vidrio", "m"), ("frasco de perfume", "m"), ("frasco de colonia", "m"),
    ("bote de cristal", "m"), ("bote de vidrio de conservas", "m"), ("botella de sidra", "f"),
    ("tercio de cerveza", "m"), ("botella de zumo de cristal", "f"), ("botella de whisky", "f"),
    ("tarro de yogur de cristal", "m"), ("frasco de especias de vidrio", "m"),
]
VERDE_PLANTILLAS = {
    "tarro de vidrio de {}": ["garbanzos", "lentejas", "alubias", "pimientos", "esparragos",
                              "mermelada de fresa", "tomate", "pesto", "aceitunas", "alcachofas",
                              "pepinillos", "mayonesa", "salsa boloñesa", "atun en aceite"],
    "botella de vidrio de {}": ["vino tinto", "agua con gas", "zumo", "aceite de oliva", "vinagre",
                                "refresco", "cerveza", "licor", "gazpacho", "tonica", "salsa de soja"],
}

AZUL = [
    ("caja de carton", "f"), ("caja de zapatos", "f"), ("caja de cereales", "f"),
    ("caja de galletas", "f"), ("caja de envio", "f"), ("caja de amazon", "f"),
    ("carton", "m"), ("huevera de carton", "f"), ("tubo de carton", "m"),
    ("carpeta de carton", "f"), ("embalaje de carton", "m"), ("bolsa de papel", "f"),
    ("sobre de papel", "m"), ("caja de mudanza", "f"), ("caja de juguetes de carton", "f"),
]
AZUL_PAPEL = [
    ("periodico", "m"), ("revista", "f"), ("folio", "m"), ("cuaderno", "m"), ("libreta", "f"),
    ("cartulina", "f"), ("folleto", "m"), ("catalogo", "m"), ("libro", "m"), ("diccionario", "m"),
    ("papel de regalo", "m"), ("hoja de papel", "f"), ("agenda de papel", "f"),
    ("calendario de papel", "m"), ("papel de oficina", "m"), ("apuntes de papel", "m"),
]

MARRON_PLANTILLAS = {
    "piel de {}": ["naranja", "mandarina", "platano", "manzana", "pera", "kiwi", "melon", "patata",
                   "zanahoria", "cebolla", "pepino", "calabacin", "mango", "aguacate"],
    "cascara de {}": ["huevo", "platano", "nuez", "almendra", "pipa", "cacahuete", "pistacho",
                      "sandia", "mejillon", "gamba", "avellana", "castaña"],
    "restos de {}": ["pollo", "pescado", "ensalada", "arroz", "pasta", "verdura", "fruta", "carne",
                     "lentejas", "pizza", "tortilla", "guiso", "paella", "cocido", "comida"],
    "hueso de {}": ["melocoton", "aceituna", "aguacate", "pollo", "cereza", "ciruela", "jamon"],
}
MARRON_ALIMENTOS = [
    ("manzana", "f"), ("pera", "f"), ("platano", "m"), ("naranja", "f"), ("tomate", "m"),
    ("lechuga", "f"), ("patata", "f"), ("zanahoria", "f"), ("cebolla", "f"), ("pimiento", "m"),
    ("aguacate", "m"), ("melocoton", "m"), ("pan", "m"), ("queso", "m"), ("pescado", "m"),
    ("pollo", "m"), ("arroz", "m"), ("fresa", "f"), ("pepino", "m"), ("fruta", "f"), ("verdura", "f"),
]
MARRON_PAPEL_SUCIO = [
    ("servilleta", "f"), ("servilleta de papel", "f"), ("papel de cocina", "m"),
    ("papel absorbente", "m"), ("papel de horno", "m"), ("caja de pizza", "f"),
    ("carton", "m"), ("mantel de papel", "m"),
]
MARRON_EXTRA = [
    "hojas secas", "cesped cortado", "hierba cortada", "flores marchitas", "ramas de poda",
    "restos de poda", "plantas secas", "hojas del jardin", "bolsita de te usada",
    "bolsita de manzanilla usada", "infusion usada", "posos de cafe", "filtro de cafe usado",
    "tapon de corcho natural", "corcho de vino", "palillo de madera", "serrin natural",
    "cesped del jardin", "malas hierbas arrancadas", "planta muerta",
]

GRIS = [
    ("vaso de cristal", "m"), ("copa de cristal", "f"), ("vaso", "m"), ("copa", "f"),
    ("plato de ceramica", "m"), ("plato de porcelana", "m"), ("taza", "f"), ("taza de ceramica", "f"),
    ("jarra de cristal", "f"), ("fuente de ceramica", "f"), ("maceta de barro", "f"),
    ("escoba", "f"), ("fregona", "f"), ("cepillo de dientes", "m"), ("cepillo del pelo", "m"),
    ("peine", "m"), ("esponja", "f"), ("estropajo", "m"), ("bayeta", "f"), ("boligrafo", "m"),
    ("rotulador", "m"), ("lapiz", "m"), ("cd", "m"), ("dvd", "m"), ("vela", "f"),
    ("funda de movil", "f"), ("juguete de plastico", "m"), ("chupete", "m"), ("biberon", "m"),
    ("percha de plastico", "f"), ("pinza de la ropa", "f"), ("cubo de plastico", "m"),
    ("mechero", "m"), ("paraguas", "m"), ("cuchilla de afeitar", "f"), ("maquinilla de afeitar", "f"),
    ("tarjeta de plastico", "f"), ("goma de borrar", "f"), ("cenicero", "m"), ("jarron de ceramica", "m"),
]
GRIS_EXTRA = [
    "pañal usado", "pañal sucio", "pañal de bebe", "compresa usada", "toallita humeda",
    "toallitas desmaquillantes", "bastoncillo de algodon", "colilla", "colillas de cigarro",
    "ceniza de cigarro", "arena de gato", "excrementos de perro", "pelusas", "polvo de barrer",
    "mascarilla usada", "guantes de latex usados", "tirita", "chicle", "pelo de la peluqueria",
    "algodon usado", "hilo dental", "cristal de vaso roto", "trozos de plato roto",
    "trozos de ceramica", "ticket termico", "papel plastificado", "foto de papel fotografico",
]

PUNTO_LIMPIO = [
    ("pila", "f"), ("bateria", "f"), ("bateria de movil", "f"), ("movil", "m"),
    ("telefono movil", "m"), ("ordenador", "m"), ("portatil", "m"), ("tablet", "f"),
    ("television", "f"), ("televisor", "m"), ("monitor", "m"), ("impresora", "f"),
    ("teclado", "m"), ("raton de ordenador", "m"), ("cargador", "m"), ("cable electrico", "m"),
    ("bombilla", "f"), ("fluorescente", "m"), ("lampara", "f"), ("microondas", "m"),
    ("tostadora", "f"), ("secador de pelo", "m"), ("plancha", "f"), ("batidora", "f"),
    ("cafetera electrica", "f"), ("aspiradora", "f"), ("ventilador", "m"), ("radiador", "m"),
    ("estufa", "f"), ("nevera", "f"), ("frigorifico", "m"), ("lavadora", "f"), ("horno", "m"),
    ("consola", "f"), ("mando a distancia", "m"), ("altavoz", "m"), ("router", "m"),
    ("disco duro", "m"), ("memoria usb", "f"), ("patinete electrico", "m"),
    ("juguete electronico", "m"), ("juguete con pilas", "m"), ("reloj digital", "m"),
    ("colchon", "m"), ("sofa", "m"), ("silla", "f"), ("mueble", "m"), ("armario", "m"),
    ("espejo", "m"), ("neumatico", "m"), ("sarten", "f"), ("olla", "f"), ("termometro", "m"),
    ("cartucho de tinta", "m"), ("toner", "m"), ("extintor", "m"),
]
PUNTO_LIMPIO_EXTRA = [
    "lata de pintura", "bote de pintura", "lata de pintura con restos", "restos de pintura",
    "aceite de cocina usado", "aceite de freir", "aceite usado de la freidora", "aceite de motor",
    "disolvente", "aguarras", "barniz", "spray con producto", "aerosol a medio usar",
    "insecticida en spray", "medicamentos caducados", "pastillas caducadas", "jarabe caducado",
    "blister de pastillas", "radiografia", "pila gastada", "pilas gastadas", "bateria gastada",
    "bombona de butano", "productos quimicos", "lejia caducada con producto", "veneno para ratas",
    "ropa vieja", "zapatos viejos", "escombros", "azulejos rotos", "pintura seca en lata",
]


def _combinar(objetos, estados):
    frases = []
    for objeto, genero in objetos:
        for masc, fem in estados:
            estado = masc if genero == "m" else fem
            frases.append(f"{objeto} {estado}".strip())
    return frases


def _rellenar(plantillas):
    return [p.format(x) for p, xs in plantillas.items() for x in xs]


def generar_plantillas(n_por_clase=160, seed=0):
    """Devuelve una lista de (descripcion, contenedor) con como mucho n_por_clase por clase.

    Las frases fijas (contrastes difíciles) entran siempre; el resto se muestrea.
    """
    clases = {
        "Amarillo": (AMARILLO_EXTRA, _combinar(AMARILLO, E_ENVASE) + _rellenar(AMARILLO_PLANTILLAS)),
        "Verde": ([], _combinar(VERDE, E_VIDRIO) + _rellenar(VERDE_PLANTILLAS)),
        "Azul": ([], _combinar(AZUL, E_CARTON) + _combinar(AZUL_PAPEL, E_PAPEL)),
        "Marron": (MARRON_EXTRA + _combinar(MARRON_PAPEL_SUCIO, E_PAPEL_SUCIO),
                   _rellenar(MARRON_PLANTILLAS) + _combinar(MARRON_ALIMENTOS, E_ORGANICO)),
        "Gris": (GRIS_EXTRA, _combinar(GRIS, E_GRIS)),
        "Punto_Limpio": (PUNTO_LIMPIO_EXTRA, _combinar(PUNTO_LIMPIO, E_PUNTO_LIMPIO)),
    }
    rng = random.Random(seed)
    filas = []
    for clase, (fijas, combinaciones) in clases.items():
        combinaciones = sorted(set(combinaciones) - set(fijas))
        rng.shuffle(combinaciones)
        frases = list(dict.fromkeys(fijas)) + combinaciones
        filas.extend((f, clase) for f in frases[:n_por_clase])
    return filas
