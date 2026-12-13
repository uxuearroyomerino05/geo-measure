"""Detección, agrupación y clasificación de componentes conectados de la imagen."""


import cv2
import numpy as np
import math


# ------------------------------------------------------------------------
# 1. EXTRACCIÓN DE COMPONENTES
# ------------------------------------------------------------------------


def obtener_componentes(binaria, area_minima=2):
    import cv2

    cantidad, etiquetas, estadisticas, centroides = (
        cv2.connectedComponentsWithStats(
            binaria,
            connectivity=8
        )
    )

    componentes = []

    for i in range(1, cantidad):
        x, y, ancho, alto, area = estadisticas[i]

        if area >= area_minima:
            componentes.append({
                "id": i,
                "x": x,
                "y": y,
                "ancho": ancho,
                "alto": alto,
                "area": area
            })

    return componentes, etiquetas


# ------------------------------------------------------------------------
# 2. AGRUPACIÓN ESPACIAL
# ------------------------------------------------------------------------


def distancia_cajas(a, b):
    """
    Calcula la distancia mínima entre dos rectángulos.
    Si se solapan o se tocan, la distancia es 0.
    """

    derecha_a = a["x"] + a["ancho"]
    abajo_a = a["y"] + a["alto"]

    derecha_b = b["x"] + b["ancho"]
    abajo_b = b["y"] + b["alto"]

    dx = max(
        0,
        a["x"] - derecha_b,
        b["x"] - derecha_a
    )

    dy = max(
        0,
        a["y"] - abajo_b,
        b["y"] - abajo_a
    )

    return math.sqrt(dx ** 2 + dy ** 2)



def _agrupar_por_cajas(
    componentes,
    distancia_maxima=30,
    componentes_minimos=3
):
    """
    Agrupa componentes cercanos y devuelve los grupos
    que contienen al menos componentes_minimos elementos.
    """

    num = len(componentes)
    grupos = list(range(num))

    def buscar(i):
        if grupos[i] != i:
            grupos[i] = buscar(grupos[i])
        return grupos[i]

    def unir(a, b):
        raiz_a = buscar(a)
        raiz_b = buscar(b)

        if raiz_a != raiz_b:
            grupos[raiz_b] = raiz_a

    # Índice espacial por celdas. Cada caja se registra en las celdas que
    # ocupa ampliada por la distancia máxima. Así solo se comparan vecinos
    # potenciales y se evita el coste cuadrático de miles de componentes.
    tam_celda = max(1, int(distancia_maxima))
    celdas = {}

    for i, a in enumerate(componentes):
        x1 = int(math.floor((a["x"] - distancia_maxima) / tam_celda))
        y1 = int(math.floor((a["y"] - distancia_maxima) / tam_celda))
        x2 = int(math.floor((a["x"] + a["ancho"] + distancia_maxima) / tam_celda))
        y2 = int(math.floor((a["y"] + a["alto"] + distancia_maxima) / tam_celda))

        candidatos = set()
        for gx in range(x1, x2 + 1):
            for gy in range(y1, y2 + 1):
                candidatos.update(celdas.get((gx, gy), ()))

        for j in candidatos:
            if distancia_cajas(a, componentes[j]) <= distancia_maxima:
                unir(i, j)

        for gx in range(x1, x2 + 1):
            for gy in range(y1, y2 + 1):
                celdas.setdefault((gx, gy), []).append(i)

    agrupaciones = {}

    for i, componente in enumerate(componentes):
        raiz = buscar(i)

        if raiz not in agrupaciones:
            agrupaciones[raiz] = []

        agrupaciones[raiz].append(componente)

    # Conservar grupos suficientemente grandes
    resultado = [
        grupo
        for grupo in agrupaciones.values()
        if len(grupo) >= componentes_minimos
    ]

    return resultado


def agrupar_componentes(
    componentes,
    distancia_maxima=30,
    componentes_minimos=3,
    etiquetas=None
):
    """
    Agrupa componentes cercanos y devuelve los grupos con al menos
    componentes_minimos elementos.

    Si se pasa 'etiquetas' (la imagen de etiquetas de obtener_componentes) la cercanía se
    mide entre PÍXELES: dos componentes se unen si algún píxel de uno está a menos de
    distancia_maxima de algún píxel del otro (se dilata la máscara y se etiquetan las
    regiones resultantes). Con la distancia entre CAJAS, un arco o un círculo (cuya caja
    abarca toda la figura) se traga los números que hay dentro.
    Sin 'etiquetas' se usa el criterio original entre cajas.
    """
    if etiquetas is None or not componentes:
        return _agrupar_por_cajas(componentes, distancia_maxima, componentes_minimos)

    ids = np.array([c["id"] for c in componentes])
    tabla = np.zeros(int(etiquetas.max()) + 1, dtype=bool)
    tabla[ids] = True
    mascara = tabla[etiquetas].astype(np.uint8) * 255

    r = max(1, int(round(distancia_maxima / 2)))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    _, etiquetas_grupo = cv2.connectedComponents(cv2.dilate(mascara, kernel), connectivity=8)

    # grupo de cada componente = etiqueta de la región dilatada que contiene sus píxeles
    sobre_trazo = mascara > 0
    etiquetas_trazo = etiquetas[sobre_trazo]
    grupos_trazo = etiquetas_grupo[sobre_trazo]
    unicas, primera = np.unique(etiquetas_trazo, return_index=True)
    grupo_de = dict(zip(unicas.tolist(), grupos_trazo[primera].tolist()))

    agrupaciones = {}
    for c in componentes:
        agrupaciones.setdefault(grupo_de.get(c["id"], -c["id"]), []).append(c)

    return [g for g in agrupaciones.values() if len(g) >= componentes_minimos]


# ------------------------------------------------------------------------
# 3. ANÁLISIS DE TRAZOS Y AGRUPACIÓN POR NIVELES
# ------------------------------------------------------------------------


def esta_fragmentada(componentes, fraccion=0.5):
    """
    La máscara está rota en muchos pedazos (lápiz muy tenue) si el componente mayor tiene
    poca parte de la tinta total y hay bastantes componentes grandes.
    """
    if not componentes:
        return False
    total = sum(c["area"] for c in componentes)
    mayor = max(c["area"] for c in componentes)
    grandes = sum(1 for c in componentes if c["area"] >= 0.03 * mayor)
    return mayor / total < fraccion and grandes > 6


def detectar_rayas(componentes, etiquetas, grosor,
                   angulo_max=15, distancia_max=7.0, largo_max=7.0):
    """
    Detecta las rayas de una línea discontinua (la altura): componentes cortos y alargados,
    con la misma orientación, alineados y a poca distancia entre sí. Una raya aislada no
    cuenta (podría ser un "1"): hacen falta al menos dos.
    Devuelve (ids de los componentes que son rayas, líneas [{"inicio","fin","n"}]).
    """
    candidatas = []
    for c in componentes:
        x, y, w, h = c["x"], c["y"], c["ancho"], c["alto"]
        ys, xs = np.nonzero(etiquetas[y:y + h, x:x + w] == c["id"])
        if len(xs) < 10:
            continue
        pts = np.column_stack([xs + x, ys + y]).astype(np.float64)
        media = pts.mean(axis=0)
        valores, vectores = np.linalg.eigh(np.cov((pts - media).T))
        largo = 3.46 * math.sqrt(max(valores[1], 1e-9))
        ancho = 3.46 * math.sqrt(max(valores[0], 1e-9))
        if (largo / max(ancho, 1e-9) >= 2.0 and 0.8 * grosor <= largo <= largo_max * grosor
                and ancho <= 1.8 * grosor):
            candidatas.append({"c": c, "m": media, "d": vectores[:, 1], "largo": largo, "pts": pts})

    n = len(candidatas)
    padre = list(range(n))

    def raiz(i):
        while padre[i] != i:
            padre[i] = padre[padre[i]]
            i = padre[i]
        return i

    for i in range(n):
        for j in range(i + 1, n):
            a, b = candidatas[i], candidatas[j]
            cos = abs(float(np.dot(a["d"], b["d"])))
            if math.degrees(math.acos(min(1.0, cos))) > angulo_max:
                continue
            v = b["m"] - a["m"]
            dist = float(np.linalg.norm(v))
            if dist == 0 or dist > distancia_max * grosor:
                continue
            cos2 = abs(float(np.dot(v / dist, a["d"])))
            if math.degrees(math.acos(min(1.0, cos2))) > angulo_max:
                continue
            if max(a["largo"], b["largo"]) / min(a["largo"], b["largo"]) > 2.0:
                continue
            padre[raiz(i)] = raiz(j)

    grupos = {}
    for i in range(n):
        grupos.setdefault(raiz(i), []).append(candidatas[i])

    ids, lineas = set(), []
    for g in grupos.values():
        if len(g) < 2:
            continue
        pts = np.vstack([x["pts"] for x in g])
        media = pts.mean(axis=0)
        _, vectores = np.linalg.eigh(np.cov((pts - media).T))
        d = vectores[:, 1]
        normal = np.array([-d[1], d[0]])
        t = (pts - media) @ d
        miembros = list(g)

        # Una vez hay línea, se añaden las rayas alineadas con ella aunque queden más lejos
        # que la distancia entre rayas vecinas (la tercera raya de F068).
        for otra in candidatas:
            if any(otra is x for x in miembros):
                continue
            cos = abs(float(np.dot(otra["d"], d)))
            if math.degrees(math.acos(min(1.0, cos))) > 20:
                continue
            rel = otra["m"] - media
            if abs(float(rel @ normal)) > 1.2 * grosor:
                continue
            tc = float(rel @ d)
            if t.min() - 8 * grosor <= tc <= t.max() + 8 * grosor:
                miembros.append(otra)

        pts = np.vstack([x["pts"] for x in miembros])
        media = pts.mean(axis=0)
        t = (pts - media) @ d
        ids.update(x["c"]["id"] for x in miembros)
        lineas.append({"inicio": tuple((media + d * t.min()).tolist()),
                       "fin": tuple((media + d * t.max()).tolist()), "n": len(miembros)})
    return ids, lineas


def _fraccion_hueco(componente, etiquetas):
    """
    Fracción de la caja del componente que ocupa su mayor hueco interior. Un anillo (círculo
    dibujado) tiene un hueco enorme (~0.6); una cifra como el 0, el 6 o el 8, uno pequeño.
    """
    x, y, w, h = componente["x"], componente["y"], componente["ancho"], componente["alto"]
    mascara = (etiquetas[y:y + h, x:x + w] == componente["id"]).astype(np.uint8) * 255
    mascara = cv2.copyMakeBorder(mascara, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=0)
    contornos, jerarquia = cv2.findContours(mascara, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if jerarquia is None:
        return 0.0
    huecos = [cv2.contourArea(contornos[i]) for i in range(len(contornos))
              if jerarquia[0][i][3] != -1]
    return max(huecos, default=0.0) / max(1, w * h)


def _forma_de_trazo(c):
    """
    Un trozo de la figura es un TRAZO: muy alargado (caja con proporción >= 6) o con poca tinta
    en su caja (una recta en diagonal o un contorno: relleno <= 0.18). Una cifra grande, en
    cambio, es compacta (proporción < 6 y relleno de 0.25 a 0.7): sin esta comprobación una
    cifra de 9 veces el grosor se absorbía como si fuera un trozo de la figura.
    """
    largo, corto = max(c["ancho"], c["alto"]), max(1, min(c["ancho"], c["alto"]))
    relleno = c["area"] / max(1, c["ancho"] * c["alto"])
    return largo / corto >= 6 or relleno <= 0.18


def agrupar_por_niveles(componentes, etiquetas, grosor, escala, distancia_figura=None,
                        distancia_numeros=None):
    """
    Agrupamiento en dos niveles, adaptado al tamaño del trazo y de la imagen.

    Un único valor de distancia no sirve: pequeño, deja una cifra partida en dos grupos
    (F037); grande, funde con la figura los números que están cerca del trazo (F053, F004).

      1. La FIGURA se agrupa con una distancia pequeña (un cuarto del grosor del trazo).
      2. Los componentes restantes (cifras, rayas, ruido) se agrupan ENTRE SÍ con la
         distancia original de 25 px (escalada) o el grosor si es mayor: así se reúnen los
         fragmentos de una misma cifra, pero nunca se unen a la figura.
      3. Las rayas de una línea discontinua (altura) se apartan y no cuentan como números.

    Con lápiz muy tenue (máscara fragmentada) se mantiene el agrupamiento original, con una
    única distancia, porque entonces la propia figura está hecha de fragmentos.
    Devuelve (agrupaciones, info).
    """
    d_original = max(8, int(round(25 * escala)))
    info = {"modo": "unico", "distancia_figura": d_original, "distancia_numeros": d_original,
            "rayas": [], "anillos": []}
    if not componentes:
        return [], info

    if esta_fragmentada(componentes):
        return agrupar_componentes(componentes, d_original, 1, etiquetas), info

    d1 = int(distancia_figura or np.clip(0.25 * grosor, 5, d_original))
    d2 = int(distancia_numeros or min(max(d_original, grosor), 80 * escala))
    info.update(modo="niveles", distancia_figura=d1, distancia_numeros=d2)

    grupos1 = agrupar_componentes(componentes, d1, 1, etiquetas)
    figura = max(grupos1, key=lambda g: sum(c["area"] for c in g))
    ids_figura = {c["id"] for c in figura}
    resto = [c for c in componentes if c["id"] not in ids_figura]

    # Piezas SUELTAS del grupo de la figura con forma de raya (la línea de ayuda de la altura cuyo
    # extremo queda a menos de la distancia pequeña del contorno): se apartan para que no se
    # fundan en una línea continua que parta la figura en dos celdas falsas.
    principal = max(figura, key=lambda c: c["area"])
    sueltas = [c for c in figura if c["id"] != principal["id"]]
    ids_rayas_fig, lineas_fig = detectar_rayas(sueltas, etiquetas, grosor)
    if ids_rayas_fig:
        figura = [c for c in figura if c["id"] not in ids_rayas_fig]
        ids_figura = {c["id"] for c in figura}
        info["rayas"] = list(info["rayas"]) + lineas_fig

    # trozos largos de trazo que quedaron sueltos junto a la figura también son figura
    x0 = min(c["x"] for c in figura) - 2 * grosor
    y0 = min(c["y"] for c in figura) - 2 * grosor
    x1 = max(c["x"] + c["ancho"] for c in figura) + 2 * grosor
    y1 = max(c["y"] + c["alto"] for c in figura) + 2 * grosor
    lado_figura = max(x1 - x0, y1 - y0)
    anillos = []
    for _ in range(2):                       # dos pasadas: lo absorbido amplía la caja
        for c in list(resto):
            dentro_caja = (x0 <= c["x"] + c["ancho"] / 2 <= x1 and y0 <= c["y"] + c["alto"] / 2 <= y1)
            # junto a la figura: su caja toca la de la figura ampliada en 3 veces el grosor
            junto = (c["x"] <= x1 + 3 * grosor and c["x"] + c["ancho"] >= x0 - 3 * grosor
                     and c["y"] <= y1 + 3 * grosor and c["y"] + c["alto"] >= y0 - 3 * grosor)
            lado = max(c["ancho"], c["alto"])
            # Una figura cerrada DENTRO de la figura (el estanque de una parcela) es un anillo:
            # un hueco amplio y un tamaño que ninguna cifra alcanza. Es la figura que RESTA.
            if (dentro_caja and lado >= 0.18 * lado_figura and lado >= 4 * grosor
                    and _fraccion_hueco(c, etiquetas) >= 0.35):
                anillos.append(c)
                resto.remove(c)
            elif lado >= 9 * grosor and junto and _forma_de_trazo(c):
                figura.append(c)
                resto.remove(c)
                x0 = min(x0, c["x"])
                y0 = min(y0, c["y"])
                x1 = max(x1, c["x"] + c["ancho"])
                y1 = max(y1, c["y"] + c["alto"])
    info["anillos"] = anillos

    ids_rayas, lineas = detectar_rayas(resto, etiquetas, grosor)
    info["rayas"] = lineas
    resto = [c for c in resto if c["id"] not in ids_rayas]

    grupos2 = agrupar_componentes(resto, d2, 1, etiquetas) if resto else []
    return [figura] + grupos2, info


# ------------------------------------------------------------------------
# 4. RESUMEN DE AGRUPACIONES
# ------------------------------------------------------------------------


def analizar_agrupaciones(agrupaciones):
    """
    Calcula las características geométricas de cada grupo
    y devuelve sus resultados ordenados por número de componentes.
    """

    resultados = []

    for i, grupo in enumerate(agrupaciones):

        x_min = min(c["x"] for c in grupo)
        y_min = min(c["y"] for c in grupo)

        x_max = max(
            c["x"] + c["ancho"] for c in grupo
        )

        y_max = max(
            c["y"] + c["alto"] for c in grupo
        )

        ancho = x_max - x_min
        alto = y_max - y_min

        area_total = sum(c["area"] for c in grupo)

        resultados.append({
            "id": i + 1,
            "componentes": len(grupo),
            "x": x_min,
            "y": y_min,
            "ancho": ancho,
            "alto": alto,
            "area": area_total,
            "proporcion": round(ancho / alto, 2) if alto else 0
        })

    resultados.sort(
        key=lambda g: g["componentes"],
        reverse=True
    )

    return resultados


# ------------------------------------------------------------------------
# 5. VISUALIZACIÓN Y CLASIFICACIÓN
# ------------------------------------------------------------------------


def visualizar_grupos_principales(binaria, resultados, cantidad=10):
    """
    Dibuja únicamente los grupos principales.
    """

    imagen = cv2.cvtColor(binaria, cv2.COLOR_GRAY2BGR)

    for grupo in resultados[:cantidad]:

        x = grupo["x"]
        y = grupo["y"]
        ancho = grupo["ancho"]
        alto = grupo["alto"]

        cv2.rectangle(
            imagen,
            (x, y),
            (x + ancho, y + alto),
            (0, 255, 0),
            4
        )

        cv2.putText(
            imagen,
            f'G{grupo["id"]}',
            (x, max(30, y - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 0, 255),
            3
        )

    return imagen


def estimar_grosor(binaria):
    """
    Grosor típico del trazo en píxeles. En un trazo de grosor w la transformada de distancia
    vale entre 0 y w/2 de forma uniforme, así que w ~ 4 * mediana (medido a media resolución).
    """
    reducida = cv2.resize(binaria, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_NEAREST)
    dt = cv2.distanceTransform(reducida, cv2.DIST_L2, 3)
    valores = dt[dt > 0]
    if valores.size == 0:
        return 4.0
    return float(8 * np.median(valores))


def clasificar_grupos(
    resultados,
    proporcion_tamano=0.03,
    proporcion_area=0.04,
    grosor=None
):
    """
    Clasifica los grupos en: figura geométrica, números y ruido.

    - La figura es el grupo con más píxeles de trazo (la caja más grande puede ser una sombra
      o un trozo de cuadrícula con muy poca tinta).
    - Con 'grosor' (grosor del trazo en px), un grupo es número si su lado mayor mide entre
      2 y 40 veces el grosor y su proporción ancho/alto es la de una cifra. No depende del
      tamaño de la figura.
    - Sin 'grosor' se usa el criterio original (proporciones respecto a la figura).
    """

    if not resultados:
        return {
            "figura": None,
            "numeros": [],
            "ruido": []
        }

    if grosor is None:
        figura = max(resultados, key=lambda g: g["ancho"] * g["alto"])
    else:
        figura = max(resultados, key=lambda g: (g["area"], g["ancho"] * g["alto"]))

    superficie_figura = figura["ancho"] * figura["alto"]
    area_figura = figura["area"]

    numeros = []
    ruido = []

    for grupo in resultados:

        if grupo["id"] == figura["id"]:
            continue

        if grosor is None:
            superficie = grupo["ancho"] * grupo["alto"]
            es_numero = (
                superficie >= superficie_figura * proporcion_tamano
                and grupo["area"] >= area_figura * proporcion_area
            )
        else:
            lado = max(grupo["ancho"], grupo["alto"])
            proporcion = grupo["ancho"] / max(1, grupo["alto"])
            es_numero = (
                2 * grosor <= lado <= 40 * grosor
                and 0.14 <= proporcion <= 3.0
                and grupo["area"] >= 0.5 * grosor ** 2
                and lado <= 0.6 * max(figura["ancho"], figura["alto"])
            )

        if es_numero:
            numeros.append(grupo)
        else:
            ruido.append(grupo)

    if grosor is not None and numeros:
        numeros, descartados = _filtrar_numeros(numeros, figura)
        ruido.extend(descartados)

    # Ordenar los números de izquierda a derecha
    numeros.sort(key=lambda g: g["x"])

    return {
        "figura": figura,
        "numeros": numeros,
        "ruido": ruido
    }


def _filtrar_numeros(numeros, figura):
    """
    Descarta lo que no es una cifra (restos de ruido o de cuadrícula).

    Tras la figura, las cifras son lo más grande de la imagen y tienen un tamaño parecido
    entre sí: se ordenan por tamaño y se corta donde hay un salto claro (< 62 %). Además
    deben estar cerca de la figura, tener proporción de cifra y rellenar parte de su caja.
    """
    lado_figura = max(figura["ancho"], figura["alto"])
    x0, y0 = figura["x"], figura["y"]
    x1, y1 = x0 + figura["ancho"], y0 + figura["alto"]
    margen = 0.35 * lado_figura

    candidatos = []
    for g in numeros:
        cx, cy = g["x"] + g["ancho"] / 2, g["y"] + g["alto"] / 2
        proporcion = g["ancho"] / max(1, g["alto"])
        relleno = g["area"] / max(1, g["ancho"] * g["alto"])
        if (x0 - margen <= cx <= x1 + margen and y0 - margen <= cy <= y1 + margen
                and 0.14 <= proporcion <= 3.0 and relleno >= 0.10):
            candidatos.append(g)

    # Una raya SUELTA de la línea de ayuda (de la que solo sobrevive una pieza) no forma línea y
    # parece un "1". Pero un "1" real mide como las demás cifras: un candidato muy alargado y
    # bastante más corto que las cifras compactas no es una cifra (F003: 211 px frente a ~330).
    def _alargado(g):
        return max(g["ancho"], g["alto"]) / max(1, min(g["ancho"], g["alto"])) >= 2.5

    compactos = [max(g["ancho"], g["alto"]) for g in candidatos if not _alargado(g)]
    if compactos:
        referencia_cifra = float(np.median(compactos))
        sueltas = [g for g in candidatos
                   if _alargado(g) and max(g["ancho"], g["alto"]) < 0.7 * referencia_cifra]
        candidatos = [g for g in candidatos if g not in sueltas]
    else:
        sueltas = []

    candidatos.sort(key=lambda g: -max(g["ancho"], g["alto"]))
    validos = []
    for g in candidatos:
        lado = max(g["ancho"], g["alto"])
        if validos:
            anterior = max(validos[-1]["ancho"], validos[-1]["alto"])
            if lado < 0.62 * anterior or lado < 0.45 * max(validos[0]["ancho"], validos[0]["alto"]):
                break
        validos.append(g)

    descartados = [g for g in numeros if g not in validos]
    return validos, descartados


def visualizar_clasificacion(binaria, clasificacion):

    imagen = cv2.cvtColor(binaria, cv2.COLOR_GRAY2BGR)

    elementos = []

    if clasificacion["figura"] is not None:
        elementos.append(
            (clasificacion["figura"], (0, 255, 0), "FIGURA")
        )

    for numero, grupo in enumerate(clasificacion["numeros"]):
        elementos.append(
            (grupo, (255, 0, 0), f"NUMERO {numero + 1}")
        )

    for grupo in clasificacion["ruido"]:
        elementos.append(
            (grupo, (0, 0, 255), "RUIDO")
        )

    for grupo, color, etiqueta in elementos:

        x = grupo["x"]
        y = grupo["y"]

        cv2.rectangle(
            imagen,
            (x, y),
            (x + grupo["ancho"], y + grupo["alto"]),
            color,
            4
        )

        cv2.putText(
            imagen,
            etiqueta,
            (x, max(30, y - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            color,
            2
        )

    return imagen


def visualizar_agrupaciones(binaria, agrupaciones):
    """
    Dibuja los rectángulos delimitadores de cada grupo
    con un color diferente.
    """

    imagen = cv2.cvtColor(binaria, cv2.COLOR_GRAY2BGR)

    np.random.seed(42)

    for numero, grupo in enumerate(agrupaciones):

        color = tuple(
            int(c) for c in np.random.randint(50, 256, 3)
        )

        x_min = min(c["x"] for c in grupo)
        y_min = min(c["y"] for c in grupo)

        x_max = max(
            c["x"] + c["ancho"] for c in grupo
        )

        y_max = max(
            c["y"] + c["alto"] for c in grupo
        )

        cv2.rectangle(
            imagen,
            (x_min, y_min),
            (x_max, y_max),
            color,
            3
        )

        cv2.putText(
            imagen,
            f"Grupo {numero + 1}",
            (x_min, max(25, y_min - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            color,
            2
        )

    return imagen



# ------------------------------------------------------------------------
# 6. EXTRACCIÓN DE REGIONES NUMÉRICAS
# ------------------------------------------------------------------------


def extraer_regiones_numeros(binaria, numeros, margen=10, etiquetas=None, agrupaciones=None):
    """
    Extrae una imagen independiente para cada número.

    numeros: grupos clasificados como números.
    margen: espacio adicional alrededor de cada número.
    etiquetas y agrupaciones (opcionales): si se pasan, el recorte contiene SOLO los píxeles
    de los componentes del grupo, sin trozos de la figura o de otros números que caigan
    dentro del margen.
    """

    alto_imagen, ancho_imagen = binaria.shape

    regiones = []

    for grupo in numeros:

        x = grupo["x"]
        y = grupo["y"]
        ancho = grupo["ancho"]
        alto = grupo["alto"]

        # Añadir margen sin salir de los límites
        x1 = max(0, x - margen)
        y1 = max(0, y - margen)

        x2 = min(ancho_imagen, x + ancho + margen)
        y2 = min(alto_imagen, y + alto + margen)

        # Extraer la región
        region = binaria[y1:y2, x1:x2].copy()

        indice = int(grupo.get("id", 0)) - 1
        if etiquetas is not None and agrupaciones is not None and 0 <= indice < len(agrupaciones):
            ids = [c["id"] for c in agrupaciones[indice]]
            propios = np.isin(etiquetas[y1:y2, x1:x2], ids)
            region = np.where(propios, region, 0).astype(region.dtype)

        regiones.append({
            "imagen": region,
            "posicion": (x1, y1, x2 - x1, y2 - y1)
        })

    return regiones


def guardar_regiones_numeros(regiones, carpeta="proyecto/resultados/debug"):
    """
    Guarda cada número extraído como una imagen independiente.
    """

    import os

    os.makedirs(carpeta, exist_ok=True)

    for i, region in enumerate(regiones):

        cv2.imwrite(
            os.path.join(carpeta, f"numero_{i + 1}.png"),
            region["imagen"]
        )


def recuperar_grupos_numero(componentes, grupo_figura, distancia_maxima=15):
    """Recupera anotaciones fragmentadas que no superan el filtro principal.

    La agrupación principal mantiene el umbral de tres componentes para evitar
    que el ruido del fondo se convierta en figura. Esta segunda búsqueda
    admite grupos pequeños, pero exige tamaño, tinta y proporciones compatibles
    con una cifra y descarta los componentes que ya pertenecen a la figura.
    """
    if not componentes or not grupo_figura:
        return []

    ids_figura = {c["id"] for c in grupo_figura}
    x_fig = min(c["x"] for c in grupo_figura)
    y_fig = min(c["y"] for c in grupo_figura)
    x_fin = max(c["x"] + c["ancho"] for c in grupo_figura)
    y_fin = max(c["y"] + c["alto"] for c in grupo_figura)
    ancho_fig, alto_fig = x_fin - x_fig, y_fin - y_fig
    superficie_figura = max(1, ancho_fig * alto_fig)
    area_figura = max(1, sum(c["area"] for c in grupo_figura))

    grupos = agrupar_componentes(
        componentes, distancia_maxima=distancia_maxima, componentes_minimos=1
    )
    resumenes = analizar_agrupaciones(grupos)
    candidatos = []

    for resumen in resumenes:
        indice_grupo = int(resumen["id"]) - 1
        if not 0 <= indice_grupo < len(grupos):
            continue
        grupo = grupos[indice_grupo]
        # No recuperar ningún trazo que ya se haya usado para reconstruir
        # el contorno principal.
        if any(c["id"] in ids_figura for c in grupo):
            continue

        ancho, alto = resumen["ancho"], resumen["alto"]
        superficie = ancho * alto
        proporcion = ancho / max(1, alto)
        densidad = resumen["area"] / max(1, superficie)
        cumple = (
            ancho >= max(20, ancho_fig * 0.025)
            and alto >= max(20, alto_fig * 0.04)
            and superficie >= superficie_figura * 0.001
            and superficie <= superficie_figura * 0.12
            and resumen["area"] >= max(100, area_figura * 0.001)
            and 0.18 <= proporcion <= 5.5
            and densidad >= 0.015
            and len(grupo) >= 3
        )
        if cumple:
            candidatos.append(resumen)

    candidatos.sort(key=lambda g: (g["y"], g["x"]))
    return candidatos
