"""Asociación espacial de las medidas reconocidas con lados, curvas y elementos interiores."""

import math
import cv2
import numpy as np



# ------------------------------------------------------------------------
# 1. ASOCIACIÓN CON LADOS DE POLÍGONOS
# ------------------------------------------------------------------------


def asociar_numeros_lados(
    resultados,
    vertices,
    origen=(0, 0),
    distancia_maxima=150
):
    if vertices is None or len(vertices) < 3:
        return {}

    vertices = np.asarray(vertices, dtype=np.float64)
    vertices += np.asarray(origen, dtype=np.float64)

    numero_lados = len(vertices)

    asociaciones = {
        f"lado_{i + 1}": []
        for i in range(numero_lados)
    }

    def punto_mas_cercano_segmento(punto, inicio, fin):
        vector = fin - inicio
        longitud_cuadrada = np.dot(vector, vector)

        if longitud_cuadrada == 0:
            cercano = inicio
        else:
            t = np.dot(punto - inicio, vector) / longitud_cuadrada
            t = np.clip(t, 0, 1)
            cercano = inicio + t * vector

        distancia = np.linalg.norm(punto - cercano)

        return cercano, distancia

    for resultado in resultados:

        if "posicion" not in resultado:
            continue

        x, y, ancho, alto = resultado["posicion"]

        centro = np.array([
            x + ancho / 2,
            y + alto / 2
        ], dtype=np.float64)

        mejor_lado = None
        mejor_punto = None
        mejor_distancia = float("inf")

        for i in range(numero_lados):

            inicio = vertices[i]
            fin = vertices[(i + 1) % numero_lados]

            punto_cercano, distancia = punto_mas_cercano_segmento(
                centro,
                inicio,
                fin
            )

            if distancia < mejor_distancia:
                mejor_distancia = distancia
                mejor_lado = i
                mejor_punto = punto_cercano

        nombre_lado = f"lado_{mejor_lado + 1}"

        asociaciones[nombre_lado].append({
            "numero": int(resultado["numero"]),
            "posicion": resultado["posicion"],
            "centro": tuple(np.round(centro).astype(int)),
            "punto_lado": tuple(np.round(mejor_punto).astype(int)),
            "distancia": round(float(mejor_distancia), 2),
            "asociado": mejor_distancia <= distancia_maxima
        })

    return asociaciones


# ------------------------------------------------------------------------
# 2. ASOCIACIÓN CON CONTORNOS CURVOS
# ------------------------------------------------------------------------


def asociar_numeros_curva(resultados, curva, origen=(0, 0), distancia_maxima=260):
    """Asocia cada medida al contorno circular mediante distancia radial."""
    if not curva:
        return []

    cx, cy = curva["centro"]
    cx += origen[0]
    cy += origen[1]
    radio = curva["radio_px"]
    asociaciones = []

    for resultado in resultados:
        if resultado.get("numero") is None:
            continue
        x, y, ancho, alto = resultado["posicion"]
        centro = (x + ancho / 2, y + alto / 2)
        distancia_al_centro = float(np.hypot(centro[0] - cx, centro[1] - cy))
        distancia_radial = abs(distancia_al_centro - radio)
        # Aceptar anotaciones escritas dentro del círculo/arco o junto al borde.
        dentro = distancia_al_centro <= radio * 0.88
        asociaciones.append({
            "numero": int(resultado["numero"]),
            "posicion": resultado["posicion"],
            "centro": tuple(np.round(centro).astype(int)),
            "distancia": round(distancia_radial, 2),
            "asociado": dentro or distancia_radial <= distancia_maxima
        })

    return sorted(asociaciones, key=lambda dato: dato["distancia"])


# ------------------------------------------------------------------------
# 3. DETECCIÓN DE ELEMENTOS INTERIORES
# ------------------------------------------------------------------------


def detectar_elementos_interiores(imagen, vertices, tolerancia_extremo=None):
    """Detecta alturas y diagonales dibujadas dentro de un polígono.

    Solo conserva segmentos cuyos extremos llegan cerca del contorno y cuyo
    centro queda claramente en el interior. Así se descartan la mayoría de
    rayas sueltas y se evita confundir los propios lados con líneas auxiliares.
    Las coordenadas devueltas son locales a ``imagen``.
    """
    if imagen is None or vertices is None or len(vertices) != 4:
        return []

    gris = imagen if imagen.ndim == 2 else cv2.cvtColor(imagen, cv2.COLOR_BGR2GRAY)
    alto, ancho = gris.shape[:2]
    escala = max(alto, ancho)
    tol = tolerancia_extremo or max(8, int(escala * 0.035))
    poligono = np.asarray(vertices, dtype=np.float32).reshape(-1, 1, 2)
    bordes = cv2.Canny(cv2.GaussianBlur(gris, (3, 3), 0), 35, 110)
    lineas = cv2.HoughLinesP(
        bordes, 1, np.pi / 180,
        threshold=max(18, int(escala * 0.025)),
        minLineLength=max(18, int(escala * 0.12)),
        maxLineGap=max(8, int(escala * 0.035))
    )
    if lineas is None:
        return []

    puntos = np.asarray(vertices, dtype=float)
    lados = [(puntos[i], puntos[(i + 1) % 4]) for i in range(4)]

    def distancia_segmento(p, a, b):
        v = b - a
        den = float(np.dot(v, v))
        t = 0.0 if den == 0 else float(np.clip(np.dot(p - a, v) / den, 0, 1))
        return float(np.linalg.norm(p - (a + t * v)))

    candidatos = []
    vistos = set()
    for linea in np.asarray(lineas).reshape(-1, 4):
        p1 = np.array(linea[:2], dtype=float)
        p2 = np.array(linea[2:], dtype=float)
        longitud = float(np.linalg.norm(p2 - p1))
        if longitud < escala * 0.12:
            continue
        medio = (p1 + p2) / 2
        if cv2.pointPolygonTest(poligono, tuple(medio), True) < tol * 1.2:
            continue
        d1 = min(distancia_segmento(p1, a, b) for a, b in lados)
        d2 = min(distancia_segmento(p2, a, b) for a, b in lados)
        if d1 > tol or d2 > tol:
            continue

        # Diagonal: los dos extremos llegan cerca de vértices opuestos.
        dist_vertices_1 = np.linalg.norm(puntos - p1, axis=1)
        dist_vertices_2 = np.linalg.norm(puntos - p2, axis=1)
        i1, i2 = int(np.argmin(dist_vertices_1)), int(np.argmin(dist_vertices_2))
        es_diagonal = (i1 != i2 and (i1 - i2) % 2 == 0
                       and min(dist_vertices_1[i1], dist_vertices_2[i2]) <= tol * 1.5)

        # Altura: perpendicular a uno de los pares de lados opuestos.
        vector = p2 - p1
        vector /= max(1e-9, np.linalg.norm(vector))
        es_altura = False
        for i in (0, 1):
            base = lados[i][1] - lados[i][0]
            base /= max(1e-9, np.linalg.norm(base))
            if abs(float(np.dot(vector, base))) <= 0.35:
                es_altura = True
                break

        tipo = "diagonal" if es_diagonal else ("altura" if es_altura else "auxiliar")
        if tipo == "auxiliar":
            continue
        clave = tuple(sorted((tuple(np.round(p1 / 8).astype(int)), tuple(np.round(p2 / 8).astype(int)))))
        if clave in vistos:
            continue
        # Hough suele devolver varias versiones casi idénticas del mismo trazo.
        duplicado = False
        angulo = math.degrees(math.atan2(vector[1], vector[0])) % 180
        for previo in candidatos:
            pm = np.asarray(previo["centro"], dtype=float)
            pv = np.asarray(previo["fin"], dtype=float) - np.asarray(previo["inicio"], dtype=float)
            pa = math.degrees(math.atan2(pv[1], pv[0])) % 180
            da = abs(angulo - pa)
            da = min(da, 180 - da)
            if da < 7 and np.linalg.norm(medio - pm) < max(12, escala * 0.025):
                duplicado = True
                break
        if duplicado:
            continue
        vistos.add(clave)
        candidatos.append({
            "tipo": tipo,
            "inicio": tuple(np.round(p1).astype(int)),
            "fin": tuple(np.round(p2).astype(int)),
            "centro": tuple(np.round(medio).astype(int)),
            "longitud_px": longitud
        })
    return candidatos


def asociar_numeros_elementos(resultados, vertices, interiores, origen=(0, 0), distancia_maxima=260):
    """Asocia cada anotación al lado exterior o a una altura/diagonal interior."""
    if vertices is None or len(vertices) < 3:
        return {}
    puntos = np.asarray(vertices, dtype=float) + np.asarray(origen, dtype=float)
    elementos = []
    for i in range(len(puntos)):
        elementos.append((f"lado_{i + 1}", puntos[i], puntos[(i + 1) % len(puntos)]))
    for i, linea in enumerate(interiores or []):
        p1 = np.asarray(linea["inicio"], dtype=float) + origen
        p2 = np.asarray(linea["fin"], dtype=float) + origen
        elementos.append((f"{linea['tipo']}_{i + 1}", p1, p2))

    asociaciones = {nombre: [] for nombre, _, _ in elementos}
    for resultado in resultados:
        if resultado.get("numero") is None or "posicion" not in resultado:
            continue
        x, y, w, h = resultado["posicion"]
        centro = np.array([x + w / 2, y + h / 2], dtype=float)
        mejor = None
        for nombre, a, b in elementos:
            v = b - a
            den = float(np.dot(v, v))
            t = 0 if den == 0 else float(np.clip(np.dot(centro - a, v) / den, 0, 1))
            cercano = a + t * v
            distancia = float(np.linalg.norm(centro - cercano))
            if mejor is None or distancia < mejor[0]:
                mejor = (distancia, nombre, cercano)
        distancia, nombre, cercano = mejor
        asociaciones[nombre].append({
            "numero": int(resultado["numero"]),
            "posicion": resultado["posicion"],
            "centro": tuple(np.round(centro).astype(int)),
            "punto_elemento": tuple(np.round(cercano).astype(int)),
            "distancia": round(distancia, 2),
            "asociado": distancia <= distancia_maxima
        })
    return asociaciones
