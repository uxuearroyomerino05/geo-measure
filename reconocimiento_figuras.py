"""Reconstrucción de trazos y reconocimiento de figuras poligonales y curvas."""

import cv2
import numpy as np
import math

# ---------------------------------------------------------
# 0. RECONSTRUIR FIGURA
# ---------------------------------------------------------

def reconstruir_figura(etiquetas, grupo, margen=10):
    # Obtener los límites del grupo
    x_min = min(c["x"] for c in grupo)
    y_min = min(c["y"] for c in grupo)

    x_max = max(c["x"] + c["ancho"] for c in grupo)
    y_max = max(c["y"] + c["alto"] for c in grupo)

    # Añadir margen
    alto_img, ancho_img = etiquetas.shape

    x1 = max(0, x_min - margen)
    y1 = max(0, y_min - margen)
    x2 = min(ancho_img, x_max + margen)
    y2 = min(alto_img, y_max + margen)

    # Crear fondo negro
    resultado = np.zeros((y2 - y1, x2 - x1), dtype=np.uint8)

    # Seleccionar exclusivamente los componentes del grupo
    for componente in grupo:
        id_componente = componente["id"]

        mascara = etiquetas[y1:y2, x1:x2] == id_componente
        resultado[mascara] = 255

    return resultado

# ---------------------------------------------------------
# 1. EXTRAER ARISTAS
# ---------------------------------------------------------

def extraer_aristas(imagen):
    """
    Detecta los bordes de la figura mediante Canny.
    """

    if len(imagen.shape) == 3:
        gris = cv2.cvtColor(imagen, cv2.COLOR_BGR2GRAY)
    else:
        gris = imagen.copy()

    # Suavizado ligero para reducir pequeños puntos de ruido
    suavizada = cv2.GaussianBlur(gris, (3, 3), 0)

    # Detección de bordes
    aristas = cv2.Canny(
        suavizada,
        threshold1=40,
        threshold2=120
    )

    return aristas


# ---------------------------------------------------------
# 2. DETECTAR SEGMENTOS RECTOS
# ---------------------------------------------------------

def detectar_segmentos(aristas):
    """
    Detecta segmentos rectos con HoughLinesP.
    Descarta los segmentos demasiado cortos.
    """

    alto, ancho = aristas.shape
    dimension = min(alto, ancho)

    lineas = cv2.HoughLinesP(
        aristas,
        rho=1,
        theta=np.pi / 180,
        threshold=max(20, int(dimension * 0.025)),
        minLineLength=max(25, int(dimension * 0.06)),
        maxLineGap=max(10, int(dimension * 0.02))
    )

    segmentos = []

    if lineas is None:
        return segmentos

    lineas = np.asarray(lineas).reshape(-1, 4)

    for x1, y1, x2, y2 in lineas:

        x1, y1, x2, y2 = map(int, (x1, y1, x2, y2))

        longitud = math.hypot(x2 - x1, y2 - y1)

        angulo = math.degrees(
            math.atan2(y2 - y1, x2 - x1)
        ) % 180

        segmentos.append({
            "inicio": (x1, y1),
            "fin": (x2, y2),
            "longitud": longitud,
            "angulo": angulo
        })

    return segmentos


# ---------------------------------------------------------
# 3. FUSIONAR SEGMENTOS DE LA MISMA ARISTA
# ---------------------------------------------------------

def diferencia_angulos(a1, a2):
    """
    Diferencia angular teniendo en cuenta que una recta
    con ángulo 0 y otra con ángulo 180 tienen la misma dirección.
    """

    diferencia = abs(a1 - a2)
    return min(diferencia, 180 - diferencia)


def fusionar_segmentos(
    segmentos,
    tolerancia_angular=8,
    tolerancia_distancia=12,
    distancia_maxima=60
):
    """
    Fusiona segmentos que están aproximadamente alineados,
    próximos y tienen una orientación similar.
    """

    segmentos = [
        [np.array(s["inicio"], dtype=float),
         np.array(s["fin"], dtype=float)]
        for s in segmentos
    ]

    cambio = True

    while cambio:
        cambio = False

        for i in range(len(segmentos)):
            if cambio:
                break

            p1, p2 = segmentos[i]

            vector = p2 - p1
            longitud = np.linalg.norm(vector)

            if longitud == 0:
                continue

            direccion = vector / longitud
            normal = np.array([-direccion[1], direccion[0]])

            angulo1 = math.degrees(
                math.atan2(direccion[1], direccion[0])
            ) % 180

            medio1 = (p1 + p2) / 2
            posicion1 = np.dot(medio1, normal)

            proyecciones1 = sorted([
                np.dot(p1, direccion),
                np.dot(p2, direccion)
            ])

            for j in range(i + 1, len(segmentos)):

                q1, q2 = segmentos[j]

                vector2 = q2 - q1
                longitud2 = np.linalg.norm(vector2)

                if longitud2 == 0:
                    continue

                direccion2 = vector2 / longitud2

                angulo2 = math.degrees(
                    math.atan2(direccion2[1], direccion2[0])
                ) % 180

                # 1. Orientaciones similares
                if diferencia_angulos(
                    angulo1, angulo2
                ) > tolerancia_angular:
                    continue

                medio2 = (q1 + q2) / 2
                posicion2 = np.dot(medio2, normal)

                # 2. Pertenecen aproximadamente a la misma recta
                if abs(posicion1 - posicion2) > tolerancia_distancia:
                    continue

                proyecciones2 = sorted([
                    np.dot(q1, direccion),
                    np.dot(q2, direccion)
                ])

                # 3. Los segmentos no están demasiado separados
                hueco = max(
                    0,
                    max(proyecciones1[0], proyecciones2[0])
                    - min(proyecciones1[1], proyecciones2[1])
                )

                if hueco > distancia_maxima:
                    continue

                # Fusionar ambos segmentos
                minimo = min(
                    proyecciones1[0],
                    proyecciones2[0]
                )

                maximo = max(
                    proyecciones1[1],
                    proyecciones2[1]
                )

                posicion_media = (posicion1 + posicion2) / 2

                nuevo_inicio = (
                    direccion * minimo
                    + normal * posicion_media
                )

                nuevo_fin = (
                    direccion * maximo
                    + normal * posicion_media
                )

                segmentos[i] = [nuevo_inicio, nuevo_fin]
                segmentos.pop(j)

                cambio = True
                break

    resultado = []

    for p1, p2 in segmentos:

        inicio = tuple(np.round(p1).astype(int))
        fin = tuple(np.round(p2).astype(int))

        longitud = np.linalg.norm(p2 - p1)

        resultado.append({
            "inicio": inicio,
            "fin": fin,
            "longitud": float(longitud),
            "angulo": math.degrees(
                math.atan2(
                    fin[1] - inicio[1],
                    fin[0] - inicio[0]
                )
            ) % 180
        })

    return resultado


# ---------------------------------------------------------
# 4. CONECTAR EXTREMOS PRÓXIMOS
# ---------------------------------------------------------

def conectar_extremos(segmentos, forma, distancia_maxima=35):
    """
    Conecta extremos de segmentos próximos.
    Evita conectar segmentos que ya son prácticamente
    la misma recta.
    """

    alto, ancho = forma
    conexiones = []

    extremos = []

    for i, segmento in enumerate(segmentos):
        extremos.append((i, segmento["inicio"]))
        extremos.append((i, segmento["fin"]))

    usados = set()

    for i in range(len(extremos)):

        id1, p1 = extremos[i]

        for j in range(i + 1, len(extremos)):

            id2, p2 = extremos[j]

            if id1 == id2:
                continue

            if (i, j) in usados:
                continue

            distancia = math.dist(p1, p2)

            if distancia > distancia_maxima:
                continue

            angulo1 = segmentos[id1]["angulo"]
            angulo2 = segmentos[id2]["angulo"]

            diferencia = diferencia_angulos(
                angulo1, angulo2
            )

            # No conectar dos segmentos que sean casi paralelos
            if diferencia < 15:
                continue

            conexiones.append((p1, p2))
            usados.add((i, j))

    return conexiones


# ---------------------------------------------------------
# 5. RECONSTRUIR LAS ARISTAS SOBRE FONDO NEGRO
# ---------------------------------------------------------

def reconstruir_aristas(imagen, segmentos, conexiones):
    """
    Dibuja las aristas fusionadas y las conexiones
    sobre un fondo negro.
    """

    alto, ancho = imagen.shape[:2]

    resultado = np.zeros(
        (alto, ancho),
        dtype=np.uint8
    )

    for segmento in segmentos:

        cv2.line(
            resultado,
            segmento["inicio"],
            segmento["fin"],
            255,
            thickness=2
        )

    for p1, p2 in conexiones:

        cv2.line(
            resultado,
            p1,
            p2,
            255,
            thickness=2
        )

    return resultado


# ---------------------------------------------------------
# 6. DETECTAR CÍRCULOS
# ---------------------------------------------------------

def detectar_circulos(imagen):
    """
    Busca círculos mediante HoughCircles.
    """

    alto, ancho = imagen.shape[:2]
    dimension = min(alto, ancho)

    suavizada = cv2.GaussianBlur(
        imagen,
        (9, 9),
        2
    )

    circulos = cv2.HoughCircles(
        suavizada,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=max(20, dimension // 2),
        param1=100,
        param2=45,
        minRadius=max(10, int(dimension * 0.15)),
        maxRadius=max(11, int(dimension * 0.65))
    )

    resultado = []

    if circulos is not None:

        circulos = np.round(
            circulos[0]
        ).astype(int)

        for x, y, radio in circulos:

            resultado.append({
                "centro": (int(x), int(y)),
                "radio": int(radio)
            })

    return resultado


# ---------------------------------------------------------
# 7. RECONOCER FIGURA
# ---------------------------------------------------------


def clasificar_linea_circulo(imagen, curva):
    """
    Decide si el número de un círculo es un RADIO o un DIÁMETRO mirando las líneas interiores:
      - una sola línea que sale del centro hasta el borde (con su punto central) -> "radio"
      - una línea que cruza el círculo de lado a lado (dos rayos opuestos)       -> "diametro"
      - ninguna línea interior                                                    -> None
    Se estudian los píxeles entre el 25 % y el 78 % del radio (sin la circunferencia ni el
    punto central) y la distribución de sus ángulos alrededor del centro.
    """
    cx, cy = curva["centro"]
    radio = curva["radio_px"]
    ys, xs = np.nonzero(imagen > 0)
    d = np.hypot(xs - cx, ys - cy)
    seleccion = (d >= 0.25 * radio) & (d <= 0.78 * radio)
    if seleccion.sum() < 0.004 * math.pi * radio * radio:
        return None

    angulos = np.degrees(np.arctan2(ys[seleccion] - cy, xs[seleccion] - cx)) % 360.0
    hist, _ = np.histogram(angulos, bins=36, range=(0, 360))
    activos = hist >= max(3, 0.25 * hist.max())
    if not activos.any():
        return None

    # grupos circulares de bins activos contiguos = rayos
    rayos = []
    visitado = np.zeros(36, dtype=bool)
    for i in range(36):
        if activos[i] and not visitado[i]:
            j, bins = i, []
            while activos[j % 36] and not visitado[j % 36]:
                visitado[j % 36] = True
                bins.append(j % 36)
                j += 1
            peso = hist[bins]
            rayos.append(float(np.average(np.array(bins) * 10 + 5, weights=peso)))

    if len(rayos) == 1:
        return "radio"
    for i in range(len(rayos)):
        for j in range(i + 1, len(rayos)):
            diferencia = abs(rayos[i] - rayos[j])
            diferencia = min(diferencia, 360 - diferencia)
            if abs(diferencia - 180) <= 35:
                return "diametro"
    return None


def reconocer_figura_curva(imagen):
    """
    Intenta reconocer un círculo o semicírculo en una máscara binaria.
    Devuelve None cuando la evidencia geométrica no es suficiente.
    Las medidas devueltas están expresadas en píxeles.
    """
    if imagen is None or imagen.size == 0:
        return None

    gris = imagen if imagen.ndim == 2 else cv2.cvtColor(imagen, cv2.COLOR_BGR2GRAY)
    mascara = np.where(gris > 0, 255, 0).astype(np.uint8)
    mascara = cv2.morphologyEx(
        mascara, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)
    )

    # Ajuste algebraico de circunferencia. Funciona también con arcos abiertos.
    # Un radio, un diámetro o un punto central dibujados DENTRO de la figura desplazan el ajuste
    # si se usan todos los píxeles, así que:
    #   1. ajuste inicial con el contorno exterior (no incluye las líneas interiores),
    #   2. refinado iterativo con los píxeles que caen sobre la circunferencia (inliers),
    #   3. se exige que los inliers sean la mayor parte del trazo (un cuadrado no pasa).
    def ajustar(pts):
        matriz = np.column_stack((pts[:, 0], pts[:, 1], np.ones(len(pts))))
        objetivo = -(pts[:, 0] ** 2 + pts[:, 1] ** 2)
        coef, *_ = np.linalg.lstsq(matriz, objetivo, rcond=None)
        cx_, cy_ = -coef[0] / 2.0, -coef[1] / 2.0
        return cx_, cy_, math.sqrt(max(0.0, cx_ * cx_ + cy_ * cy_ - coef[2]))

    ys, xs = np.where(mascara > 0)
    if len(xs) >= 30:
        puntos = np.column_stack((xs, ys)).astype(np.float64)
        if len(puntos) > 40000:
            indices = np.linspace(0, len(puntos) - 1, 40000).astype(int)
            puntos = puntos[indices]
        try:
            ext, _ = cv2.findContours(mascara, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            inicial = np.vstack([c[:, 0, :] for c in ext]).astype(np.float64) if ext else puntos
            cx, cy, radio = ajustar(inicial)
            inliers = puntos
            for _ in range(4):
                if radio <= 10:
                    break
                errores_todos = np.abs(np.hypot(puntos[:, 0] - cx, puntos[:, 1] - cy) - radio)
                seleccion = errores_todos <= max(0.10 * radio, 6.0)
                if seleccion.sum() < 30:
                    break
                inliers = puntos[seleccion]
                cx, cy, radio = ajustar(inliers)
            errores = np.abs(np.hypot(inliers[:, 0] - cx, inliers[:, 1] - cy) - radio)
            error_mediano = float(np.median(errores))
            fraccion = len(inliers) / max(1, len(puntos))
            if radio > 10 and error_mediano / radio < 0.045 and fraccion >= 0.55:
                angulos = np.sort(np.mod(
                    np.degrees(np.arctan2(inliers[:, 1] - cy, inliers[:, 0] - cx)), 360.0
                ))
                huecos = np.diff(np.r_[angulos, angulos[0] + 360.0])
                cobertura = 360.0 - float(np.max(huecos))
                datos = {
                    "centro": (float(cx), float(cy)),
                    "radio_px": float(radio),
                    "diametro_px": float(2 * radio),
                    "circularidad": float(1.0 - error_mediano / radio),
                    "cobertura_angular": cobertura
                }
                if cobertura >= 285 and fraccion >= 0.55:
                    return dict(tipo="circulo", **datos)

        except (ValueError, np.linalg.LinAlgError, FloatingPointError):
            pass

    contornos, _ = cv2.findContours(
        mascara, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
    )
    if not contornos:
        return None

    contorno = max(contornos, key=cv2.contourArea)
    area = float(cv2.contourArea(contorno))
    perimetro = float(cv2.arcLength(contorno, True))
    if area <= 0 or perimetro <= 0:
        return None

    x, y, ancho, alto = cv2.boundingRect(contorno)
    circularidad = 4.0 * math.pi * area / (perimetro * perimetro)
    relacion = max(ancho, alto) / max(1, min(ancho, alto))

    # Círculo completo: contorno compacto e isotrópico. Un cuadrado tiene circularidad 0.785,
    # así que se exige bastante más.
    if circularidad >= 0.85 and relacion <= 1.20:
        (cx, cy), radio = cv2.minEnclosingCircle(contorno)
        return {
            "tipo": "circulo",
            "centro": (float(cx), float(cy)),
            "radio_px": float(radio),
            "diametro_px": float(2 * radio),
            "circularidad": float(circularidad)
        }

    # Semicírculo: un lado recto (la cuerda = el diámetro) y el resto del contorno a la misma
    # distancia del punto medio de la cuerda. Mucho más estricto que mirar solo la proporción
    # de la caja, que acepta casi cualquier rectángulo.
    # Se usan los contornos de TODOS los componentes del trazo: con un lápiz tenue el arco y la
    # cuerda pueden llegar separados y el contorno mayor solo contiene una parte.
    # (se descartan los contornos pequeños: un resto suelto parte la cuerda del casco en dos)
    mayor_arco = max(cv2.arcLength(c, True) for c in contornos)
    validos = [c for c in contornos if cv2.arcLength(c, True) >= 0.25 * mayor_arco]
    todos = np.vstack([c[:, 0, :] for c in validos]).astype(np.float64)
    casco = cv2.convexHull(todos.astype(np.float32).reshape(-1, 1, 2))
    area_casco = float(cv2.contourArea(casco))

    # En un semicírculo el rectángulo de área mínima mide 2R x R y la cuerda (el diámetro) está
    # en uno de sus lados largos. Es más estable que la arista más larga del casco, que se
    # parte en dos si la cuerda dibujada está algo curvada.
    (rcx, rcy), _, _ = cv2.minAreaRect(todos.astype(np.float32).reshape(-1, 1, 2))
    caja = cv2.boxPoints(cv2.minAreaRect(todos.astype(np.float32).reshape(-1, 1, 2)))
    e0, e1 = caja[1] - caja[0], caja[2] - caja[1]
    if np.linalg.norm(e0) >= np.linalg.norm(e1):
        largo, alto_r, u = float(np.linalg.norm(e0)), float(np.linalg.norm(e1)), e0 / np.linalg.norm(e0)
    else:
        largo, alto_r, u = float(np.linalg.norm(e1)), float(np.linalg.norm(e0)), e1 / np.linalg.norm(e1)
    radio = largo / 2.0
    if largo > 0 and 0.7 * radio <= alto_r <= 1.3 * radio:
        normal = np.array([-u[1], u[0]])
        centro_caja = np.array([rcx, rcy])
        desplazamiento = (todos - centro_caja) @ normal
        en_alto = np.abs(desplazamiento - alto_r / 2) < 0.05 * largo
        en_bajo = np.abs(desplazamiento + alto_r / 2) < 0.05 * largo
        lado_cuerda = 1.0 if en_alto.sum() >= en_bajo.sum() else -1.0
        medio = centro_caja + lado_cuerda * normal * (alto_r / 2)
        distancia_cuerda = np.abs(desplazamiento - lado_cuerda * alto_r / 2)
        lejos = distancia_cuerda > 0.15 * largo
        if lejos.sum() >= 0.2 * len(todos):
            # Redondez del arco: las distancias de sus puntos al centro de la cuerda varían
            # poco respecto a su mediana (p95 = 0.03 en los semicírculos del dataset, frente a
            # 0.08-0.13 en los trapecios). Segundo criterio, independiente: el área del casco
            # es ~ pi R^2 / 2 (cociente 1.16-1.18 frente a 0.75-0.90 en los trapecios).
            distancias = np.linalg.norm(todos[lejos] - medio, axis=1)
            relativa = distancias / np.median(distancias) - 1.0
            p5, p95 = np.percentile(relativa, [5, 95])
            relacion_area = area_casco / (math.pi * radio * radio / 2.0)
            if p95 <= 0.055 and p5 >= -0.12 and 0.95 <= relacion_area <= 1.5:
                return {
                    "tipo": "semicirculo",
                    "centro": (float(medio[0]), float(medio[1])),
                    "radio_px": float(radio),
                    "diametro_px": float(largo),
                    "circularidad": float(circularidad)
                }

    return None


def reconocer_figura(vertices, tolerancia_longitud=0.12,
                     tolerancia_angulo=10,
                     tolerancia_paralelismo=0.10,
                     tolerancia_opuestos=70):
    """
    Clasifica un polígono por sus vértices. En los cuadriláteros no rectos se usan los
    ÁNGULOS: en rombo y romboide los ángulos opuestos son iguales, y en un trapecio no.
    'tolerancia_opuestos' es la suma máxima (en grados) de |a0-a2| + |a1-a3| para aceptar
    "ángulos opuestos iguales". Con datos del dataset: rectángulos/rombos 4-22, romboides
    deformados por la perspectiva 30-51, trapecios 125-162; 70 deja margen a los dos lados.
    """

    if vertices is None or len(vertices) < 3:
        return {"tipo": "desconocida"}

    puntos = np.array(vertices, dtype=np.float64)
    n = len(puntos)

    # Vectores y longitudes de los lados
    lados = np.roll(puntos, -1, axis=0) - puntos
    longitudes = np.linalg.norm(lados, axis=1)

    if np.any(longitudes == 0):
        return {"tipo": "desconocida"}

    # Ángulos interiores
    angulos = []

    for i in range(n):
        anterior = puntos[(i - 1) % n] - puntos[i]
        siguiente = puntos[(i + 1) % n] - puntos[i]

        coseno = np.dot(anterior, siguiente) / (
            np.linalg.norm(anterior) * np.linalg.norm(siguiente)
        )

        coseno = np.clip(coseno, -1.0, 1.0)
        angulo = np.degrees(np.arccos(coseno))
        angulos.append(angulo)

    # Comprobar si dos lados son paralelos
    def son_paralelos(v1, v2):
        producto_cruzado = abs(
            v1[0] * v2[1] - v1[1] * v2[0]
        )
        denominador = np.linalg.norm(v1) * np.linalg.norm(v2)

        return producto_cruzado / denominador <= tolerancia_paralelismo

    # Comprobar si dos longitudes son similares
    def longitudes_similares(a, b):
        return abs(a - b) / max(a, b) <= tolerancia_longitud

    lados_iguales = all(
        longitudes_similares(longitudes[i], longitudes[0])
        for i in range(n)
    )

    # Clasificación de triángulos
    if n == 3:
        if lados_iguales:
            tipo = "triangulo_equilatero"
        elif (
            longitudes_similares(longitudes[0], longitudes[1])
            or longitudes_similares(longitudes[1], longitudes[2])
            or longitudes_similares(longitudes[2], longitudes[0])
        ):
            tipo = "triangulo_isosceles"
        else:
            tipo = "triangulo_escaleno"

    # Clasificación de cuadriláteros
    elif n == 4:

        angulos_rectos = all(
            abs(angulo - 90) <= tolerancia_angulo
            for angulo in angulos
        )

        paralelo_02 = son_paralelos(lados[0], lados[2])
        paralelo_13 = son_paralelos(lados[1], lados[3])

        opuestos_iguales = (
            longitudes_similares(longitudes[0], longitudes[2])
            and longitudes_similares(longitudes[1], longitudes[3])
        )

        # Los ángulos opuestos de un rombo y de un romboide son iguales (con margen)
        desviacion_opuestos = abs(angulos[0] - angulos[2]) + abs(angulos[1] - angulos[3])
        angulos_opuestos_iguales = desviacion_opuestos <= tolerancia_opuestos
        angulos_contiguos_distintos = abs(angulos[0] - angulos[1]) > 15

        # Cuadrado
        if lados_iguales and angulos_rectos:
            tipo = "cuadrado"

        # Rectángulo: cuatro ángulos rectos. Con la mano nunca coinciden del todo las longitudes
        # opuestas ni el paralelismo, y los ángulos son lo más fiable que se mide.
        elif angulos_rectos:
            tipo = "rectangulo"

        # Rombo: cuatro lados iguales
        elif lados_iguales and angulos_opuestos_iguales:
            tipo = "rombo"

        # Romboide: ángulos opuestos iguales, contiguos distintos y lados contiguos desiguales
        elif angulos_opuestos_iguales and angulos_contiguos_distintos:
            tipo = "romboide"

        # Trapecio
        elif paralelo_02 or paralelo_13:
            tipo = "trapecio"

        else:
            tipo = "cuadrilatero"

    else:
        tipo = f"poligono_{n}_lados"

    return {
        "tipo": tipo,
        "numero_vertices": n,
        "longitudes_lados": np.round(longitudes, 2).tolist(),
        "angulos": np.round(angulos, 2).tolist()
    }

# ---------------------------------------------------------
# 8. VISUALIZAR RESULTADOS
# ---------------------------------------------------------

def visualizar_deteccion(resultados):

    imagen = cv2.cvtColor(
        resultados["imagen_original"],
        cv2.COLOR_GRAY2BGR
    )

    # Aristas fusionadas en verde
    for segmento in resultados["aristas"]:

        cv2.line(
            imagen,
            segmento["inicio"],
            segmento["fin"],
            (0, 255, 0),
            3
        )

    # Conexiones en rojo
    for p1, p2 in resultados["conexiones"]:

        cv2.line(
            imagen,
            p1,
            p2,
            (0, 0, 255),
            2
        )

    # Círculos en azul
    for circulo in resultados["circulos"]:

        x, y = circulo["centro"]
        radio = circulo["radio"]

        cv2.circle(
            imagen,
            (x, y),
            radio,
            (255, 0, 0),
            2
        )

    return imagen


#----------------------------------------------------


import cv2
import numpy as np


def limpiar_componentes(imagen, area_minima=8):
    """
    Elimina pequeños componentes aislados.
    """

    num, etiquetas, stats, _ = cv2.connectedComponentsWithStats(
        imagen, connectivity=8
    )

    resultado = np.zeros_like(imagen)

    for i in range(1, num):
        area = stats[i, cv2.CC_STAT_AREA]

        if area >= area_minima:
            resultado[etiquetas == i] = 255

    return resultado



def _poligono_estable(contorno):
    """
    Polígono del contorno con el número de vértices más ESTABLE: se aproxima con muchas
    tolerancias y se elige el número de vértices que se mantiene en más de ellas. Es mucho
    más robusto que fijar una única tolerancia (esquinas redondeadas, trazo tembloroso).
    """
    perimetro = cv2.arcLength(contorno, True)
    candidatos = {}
    for eps in np.linspace(0.012, 0.07, 16):
        ap = cv2.approxPolyDP(contorno, eps * perimetro, True)[:, 0, :]
        if len(ap) >= 3:
            candidatos.setdefault(len(ap), []).append((eps, ap))
    if not candidatos:
        return None
    n = max(candidatos, key=lambda k: (len(candidatos[k]), -k))
    lista = candidatos[n]
    return lista[len(lista) // 2][1].astype(float)


def detectar_vertices_contorno(imagen, area_minima=8):
    """
    Vértices de la figura a partir de su CONTORNO exterior (trazos continuos y gruesos).
    Devuelve (vertices, lineas, limpia) como detectar_vertices().
    """
    limpia = limpiar_componentes(imagen, area_minima)
    alto, ancho = limpia.shape
    diagonal = math.hypot(ancho, alto)

    r = max(2, int(0.006 * diagonal))
    cerrada = cv2.morphologyEx(
        limpia, cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    )
    contornos, _ = cv2.findContours(cerrada, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contornos:
        return None, [], limpia

    contorno = max(contornos, key=cv2.contourArea)

    # Figura ABIERTA (lápiz tenue: falta algún lado y el contorno no encierra ningún hueco): se
    # completa con el casco convexo, que cierra el lado que falta. Las figuras que llegan aquí
    # (triángulos, cuadriláteros) son convexas.
    todos, jerarquia = cv2.findContours(cerrada, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    area_c = cv2.contourArea(contorno)
    hay_hueco = jerarquia is not None and any(
        jerarquia[0][i][3] != -1 and cv2.contourArea(c) >= 0.02 * area_c
        for i, c in enumerate(todos))
    if not hay_hueco:
        contorno = cv2.convexHull(contorno)

    poligono = _poligono_estable(contorno)
    if poligono is None:
        return None, [], limpia

    lineas = []
    n = len(poligono)
    for i in range(n):
        a, b = poligono[i], poligono[(i + 1) % n]
        d = b - a
        lineas.append({"punto": a, "direccion": d / (np.linalg.norm(d) + 1e-9),
                       "inicio": a, "fin": b,
                       "longitud": float(np.linalg.norm(d)), "soporte": float(np.linalg.norm(d))})
    return poligono, lineas, limpia


def detectar_vertices(
    imagen,
    area_minima=8,
    tolerancia_angular=10,
    tolerancia_distancia=0.025,
    longitud_minima=0.08,
    metodo="contorno"
):
    """
    Detecta los vértices mediante:
        1. Limpieza de componentes pequeños.
        2. Detección de segmentos con HoughLinesP.
        3. Agrupación de segmentos colineales.
        4. Ajuste de rectas principales.
        5. Cálculo de intersecciones.

    Devuelve:
        vertices: coordenadas de las intersecciones.
        lineas: rectas principales detectadas.
        limpia: imagen después de eliminar ruido pequeño.
    """

    # Por defecto, vértices a partir del contorno (trazos continuos). Con
    # metodo="hough" se usa el procedimiento original (líneas de Hough).
    if metodo == "contorno":
        vertices, lineas, limpia = detectar_vertices_contorno(imagen, area_minima)
        if vertices is not None:
            return vertices, lineas, limpia

    # -------------------------------------------------
    # 1. LIMPIAR IMAGEN
    # -------------------------------------------------

    limpia = limpiar_componentes(imagen, area_minima)

    alto, ancho = limpia.shape
    diagonal = math.hypot(ancho, alto)

    # -------------------------------------------------
    # 2. DETECTAR SEGMENTOS
    # -------------------------------------------------

    bordes = cv2.Canny(limpia, 40, 120)

    segmentos = cv2.HoughLinesP(
        bordes,
        rho=1,
        theta=np.pi / 180,
        threshold=max(20, int(diagonal * 0.025)),
        minLineLength=max(20, int(diagonal * longitud_minima)),
        maxLineGap=max(10, int(diagonal * 0.04))
    )

    if segmentos is None:
        return None, [], limpia

    segmentos = np.asarray(segmentos).reshape(-1, 4)

    # -------------------------------------------------
    # 3. AGRUPAR SEGMENTOS DE LA MISMA RECTA
    # -------------------------------------------------

    grupos = []

    for x1, y1, x2, y2 in segmentos:

        p1 = np.array([x1, y1], dtype=float)
        p2 = np.array([x2, y2], dtype=float)

        vector = p2 - p1
        longitud = np.linalg.norm(vector)

        if longitud == 0:
            continue

        direccion = vector / longitud

        angulo = math.atan2(
            direccion[1],
            direccion[0]
        ) % np.pi

        normal = np.array([
            -np.sin(angulo),
            np.cos(angulo)
        ])

        centro = (p1 + p2) / 2
        rho = np.dot(centro, normal)

        asignado = False

        for grupo in grupos:

            diferencia_angulo = abs(
                math.degrees(angulo - grupo["angulo"])
            )

            diferencia_angulo = min(
                diferencia_angulo,
                180 - diferencia_angulo
            )

            if (
                diferencia_angulo <= tolerancia_angular
                and abs(rho - grupo["rho"])
                <= diagonal * tolerancia_distancia
            ):

                grupo["puntos"].extend([p1, p2])
                grupo["longitud"] += longitud

                # Actualizar posición media de la recta
                grupo["rho"] = np.mean([
                    np.dot(p, normal)
                    for p in grupo["puntos"]
                ])

                asignado = True
                break

        if not asignado:

            grupos.append({
                "angulo": angulo,
                "rho": rho,
                "puntos": [p1, p2],
                "longitud": longitud
            })

    # -------------------------------------------------
    # 4. AJUSTAR RECTAS A LOS GRUPOS
    # -------------------------------------------------

    lineas = []

    for grupo in grupos:

        puntos = np.array(
            grupo["puntos"],
            dtype=np.float32
        )

        if len(puntos) < 4:
            continue

        vx, vy, x0, y0 = cv2.fitLine(
            puntos,
            cv2.DIST_L2,
            0,
            0.01,
            0.01
        ).flatten()

        direccion = np.array([vx, vy], dtype=float)
        punto = np.array([x0, y0], dtype=float)

        normal = np.array([-vy, vx], dtype=float)

        # Extremos de la recta ajustada
        proyecciones = np.dot(
            puntos - punto,
            direccion
        )

        minimo = np.min(proyecciones)
        maximo = np.max(proyecciones)

        inicio = punto + minimo * direccion
        fin = punto + maximo * direccion

        lineas.append({
            "punto": punto,
            "direccion": direccion,
            "inicio": inicio,
            "fin": fin,
            "longitud": float(maximo - minimo),
            "soporte": grupo["longitud"]
        })

    # -------------------------------------------------
    # 5. SELECCIONAR LAS RECTAS PRINCIPALES
    # -------------------------------------------------

    # Primero las rectas con mayor longitud y soporte
    lineas.sort(
        key=lambda l: l["longitud"] * l["soporte"],
        reverse=True
    )

    # Evitar que sobrevivan varias rectas casi coincidentes
    principales = []

    for linea in lineas:

        duplicada = False

        for otra in principales:

            v1 = linea["direccion"]
            v2 = otra["direccion"]

            angulo = abs(
                math.degrees(
                    math.atan2(
                        v1[1] * v2[0] - v1[0] * v2[1],
                        np.dot(v1, v2)
                    )
                )
            )

            angulo = min(angulo, 180 - angulo)

            if angulo > tolerancia_angular:
                continue

            normal = np.array([-v2[1], v2[0]])

            distancia = abs(
                np.dot(linea["punto"] - otra["punto"], normal)
            )

            if distancia < diagonal * tolerancia_distancia:
                duplicada = True
                break

        if not duplicada:
            principales.append(linea)

    # -------------------------------------------------
    # 6. CALCULAR INTERSECCIONES
    # -------------------------------------------------

    vertices = []

    for i in range(len(principales)):

        for j in range(i + 1, len(principales)):

            linea1 = principales[i]
            linea2 = principales[j]

            p = linea1["punto"]
            q = linea2["punto"]

            v = linea1["direccion"]
            w = linea2["direccion"]

            determinante = (
                v[0] * w[1] - v[1] * w[0]
            )

            # Rectas paralelas o casi paralelas
            if abs(determinante) < 0.15:
                continue

            diferencia = q - p

            t = (
                diferencia[0] * w[1]
                - diferencia[1] * w[0]
            ) / determinante

            interseccion = p + t * v

            x, y = interseccion

            # Conservar solo intersecciones dentro de la imagen
            if 0 <= x < ancho and 0 <= y < alto:
                vertices.append([
                    int(round(x)),
                    int(round(y))
                ])

    # Eliminar intersecciones duplicadas
    vertices_unicos = []

    for vertice in vertices:

        if not any(
            np.linalg.norm(
                np.array(vertice) - np.array(otro)
            ) < 10
            for otro in vertices_unicos
        ):
            vertices_unicos.append(vertice)

    # Ordenar los vértices alrededor de su centro
    if len(vertices_unicos) >= 3:

        centro = np.mean(vertices_unicos, axis=0)

        vertices_unicos.sort(
            key=lambda p: math.atan2(
                p[1] - centro[1],
                p[0] - centro[0]
            )
        )

    return (
        np.array(vertices_unicos, dtype=np.int32)
        if vertices_unicos else None,
        principales,
        limpia
    )



def reconstruir_poligono(imagen, vertices):
    """
    Reconstruye el polígono utilizando únicamente sus vértices.
    """

    resultado = np.zeros_like(imagen)

    if vertices is None or len(vertices) < 3:
        return resultado

    for i in range(len(vertices)):

        p1 = tuple(vertices[i])
        p2 = tuple(vertices[(i + 1) % len(vertices)])

        cv2.line(
            resultado,
            p1,
            p2,
            255,
            thickness=2
        )

        cv2.circle(
            resultado,
            p1,
            6,
            255,
            -1
        )

    return resultado


def visualizar_vertices(imagen, vertices, lineas):
    visualizacion = cv2.cvtColor(
        imagen.copy(),
        cv2.COLOR_GRAY2BGR
    )

    # Rectas ajustadas en verde
    for linea in lineas:

        inicio = tuple(np.round(linea["inicio"]).astype(int))
        fin = tuple(np.round(linea["fin"]).astype(int))

        cv2.line(
            visualizacion,
            inicio,
            fin,
            (0, 255, 0),
            2
        )

    # Intersecciones en rojo
    if vertices is not None:

        for i, punto in enumerate(vertices):

            x, y = map(int, punto)

            cv2.circle(
                visualizacion,
                (x, y),
                8,
                (0, 0, 255),
                -1
            )

            cv2.putText(
                visualizacion,
                str(i + 1),
                (x + 10, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 0, 255),
                2
            )

    return visualizacion


def eliminar_vertices_intermedios(vertices, tolerancia_angular=15):
    """
    Elimina los vértices intermedios que pertenecen a una
    misma arista.

    Parámetros:
        vertices: coordenadas de los vértices detectados.
        tolerancia_angular: desviación máxima respecto a 180°
                            para considerar tres puntos alineados.

    Devuelve:
        Lista de vértices simplificada.
    """

    if vertices is None or len(vertices) < 3:
        return vertices

    vertices = [np.array(p, dtype=float) for p in vertices]

    cambio = True

    while cambio and len(vertices) > 3:

        cambio = False
        resultado = []

        n = len(vertices)

        for i in range(n):

            anterior = vertices[(i - 1) % n]
            actual = vertices[i]
            siguiente = vertices[(i + 1) % n]

            # Vectores desde el punto actual
            v1 = anterior - actual
            v2 = siguiente - actual

            norma1 = np.linalg.norm(v1)
            norma2 = np.linalg.norm(v2)

            if norma1 == 0 or norma2 == 0:
                cambio = True
                continue

            coseno = np.dot(v1, v2) / (norma1 * norma2)
            coseno = np.clip(coseno, -1.0, 1.0)

            angulo = np.degrees(np.arccos(coseno))

            # Si el ángulo está cerca de 180°, es un punto intermedio
            if abs(180 - angulo) <= tolerancia_angular:
                cambio = True
                continue

            resultado.append(actual)

        if len(resultado) < 3:
            break

        vertices = resultado

    return np.array(
        [np.round(p).astype(int) for p in vertices],
        dtype=np.int32
    )



def visualizar_asociaciones(
    imagen_original,
    imagen_figura,
    vertices,
    resultados,
    asociaciones,
    origen=(0, 0)
):
    """
    Crea una visualización del tamaño de la imagen original.

    Blanco: figura reconstruida.
    Verde: lados de la figura.
    Azul: vértices.
    Rojo: centros de números.
    Verde claro: asociación aceptada.
    Naranja: asociación rechazada por distancia.
    """

    alto, ancho = imagen_original.shape[:2]

    visualizacion = np.zeros((alto, ancho, 3), dtype=np.uint8)

    # Colocar la figura reconstruida en su posición original
    x, y = origen
    h, w = imagen_figura.shape[:2]

    x1 = max(0, x)
    y1 = max(0, y)
    x2 = min(ancho, x + w)
    y2 = min(alto, y + h)

    if x1 < x2 and y1 < y2:
        recorte = imagen_figura[
            y1 - y:y2 - y,
            x1 - x:x2 - x
        ]

        visualizacion[y1:y2, x1:x2][recorte > 0] = (255, 255, 255)

    # Dibujar lados y vértices en coordenadas originales
    if vertices is not None and len(vertices) >= 3:

        puntos = np.asarray(vertices, dtype=np.float64)
        puntos += np.asarray(origen, dtype=np.float64)
        puntos = np.round(puntos).astype(int)

        for i in range(len(puntos)):
            p1 = tuple(puntos[i])
            p2 = tuple(puntos[(i + 1) % len(puntos)])

            cv2.line(
                visualizacion, p1, p2,
                (0, 255, 0), 3
            )

            cv2.circle(
                visualizacion, p1,
                7, (255, 0, 0), -1
            )

    # Dibujar centros de los números y asociaciones
    for lado, numeros in asociaciones.items():

        for dato in numeros:

            centro = dato["centro"]
            punto_lado = dato["punto_lado"]

            if dato["asociado"]:
                color = (0, 255, 0)
            else:
                color = (0, 165, 255)

            cv2.line(
                visualizacion,
                centro,
                punto_lado,
                color,
                2
            )

            cv2.circle(
                visualizacion,
                centro,
                7,
                (0, 0, 255),
                -1
            )

            cv2.putText(
                visualizacion,
                str(dato["numero"]),
                (centro[0] + 10, centro[1] - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 0),
                2
            )

            cv2.putText(
                visualizacion,
                f"{lado}: {dato['distancia']:.1f}px",
                (centro[0] + 10, centro[1] + 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                1
            )

    return visualizacion
