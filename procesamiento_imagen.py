"""Preprocesamiento adaptativo de fotografías de figuras geométricas.

La orientación de la figura se conserva: una figura girada no implica que la
fotografía esté mal tomada. La perspectiva solo se corrige cuando se detecta
un contorno de página muy claro que ocupa prácticamente toda la imagen.
"""

import cv2
import numpy as np


# ------------------------------------------------------------------------
# 1. CONVERSIÓN Y CORRECCIÓN DE PERSPECTIVA
# ------------------------------------------------------------------------


def _gris(imagen):
    if imagen is None:
        raise ValueError("La imagen de entrada está vacía.")
    if imagen.ndim == 2:
        return imagen.copy()
    if imagen.shape[2] == 4:
        return cv2.cvtColor(imagen, cv2.COLOR_BGRA2GRAY)
    return cv2.cvtColor(imagen, cv2.COLOR_BGR2GRAY)


def _ordenar_esquinas(puntos):
    puntos = np.asarray(puntos, dtype=np.float32).reshape(4, 2)
    suma = puntos.sum(axis=1)
    diferencia = np.diff(puntos, axis=1).ravel()
    return np.array([
        puntos[np.argmin(suma)],       # arriba izquierda
        puntos[np.argmax(diferencia)], # arriba derecha
        puntos[np.argmax(suma)],       # abajo derecha
        puntos[np.argmin(diferencia)]  # abajo izquierda
    ], dtype=np.float32)


def _detectar_esquinas_pagina(imagen):
    """Busca una página que llegue casi a los cuatro bordes de la foto."""
    gris = _gris(imagen)
    alto, ancho = gris.shape
    suavizada = cv2.GaussianBlur(gris, (5, 5), 0)
    bordes = cv2.Canny(suavizada, 45, 130)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    bordes = cv2.morphologyEx(bordes, cv2.MORPH_CLOSE, kernel, iterations=2)
    contornos, _ = cv2.findContours(
        bordes, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE
    )

    area_imagen = float(alto * ancho)
    mejor = None
    mejor_area = 0.0

    for contorno in sorted(contornos, key=cv2.contourArea, reverse=True)[:30]:
        area = cv2.contourArea(contorno)
        if area < area_imagen * 0.72:
            continue
        perimetro = cv2.arcLength(contorno, True)
        aproximacion = cv2.approxPolyDP(contorno, 0.018 * perimetro, True)
        if len(aproximacion) != 4 or not cv2.isContourConvex(aproximacion):
            continue

        esquinas = _ordenar_esquinas(aproximacion.reshape(4, 2))
        # La página debe ocupar casi todo el encuadre. Esto evita confundir
        # normalmente el propio polígono dibujado con los bordes del papel.
        margen_x = ancho * 0.16
        margen_y = alto * 0.16
        if not (
            esquinas[0, 0] < margen_x and esquinas[0, 1] < margen_y
            and esquinas[1, 0] > ancho - margen_x and esquinas[1, 1] < margen_y
            and esquinas[2, 0] > ancho - margen_x and esquinas[2, 1] > alto - margen_y
            and esquinas[3, 0] < margen_x and esquinas[3, 1] > alto - margen_y
        ):
            continue
        if area > mejor_area:
            mejor, mejor_area = esquinas, area

    return mejor


def corregir_perspectiva(imagen, devolver_info=False):
    """Rectifica únicamente una página detectada con confianza alta.

    No gira la figura ni fuerza una orientación horizontal/vertical.
    """
    esquinas = _detectar_esquinas_pagina(imagen)
    info = {"aplicada": False, "motivo": "No se ha detectado una página completa con suficiente confianza."}
    if esquinas is None:
        return (imagen.copy(), info) if devolver_info else imagen.copy()

    arriba_izq, arriba_der, abajo_der, abajo_izq = esquinas
    ancho = int(round(max(
        np.linalg.norm(arriba_der - arriba_izq),
        np.linalg.norm(abajo_der - abajo_izq)
    )))
    alto = int(round(max(
        np.linalg.norm(abajo_izq - arriba_izq),
        np.linalg.norm(abajo_der - arriba_der)
    )))
    if ancho < 2 or alto < 2:
        return (imagen.copy(), info) if devolver_info else imagen.copy()

    destino = np.array([
        [0, 0], [ancho - 1, 0],
        [ancho - 1, alto - 1], [0, alto - 1]
    ], dtype=np.float32)
    matriz = cv2.getPerspectiveTransform(esquinas, destino)
    corregida = cv2.warpPerspective(
        imagen, matriz, (ancho, alto),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE
    )
    info = {
        "aplicada": True,
        "motivo": "Se ha detectado un contorno de página de cuatro esquinas.",
        "esquinas": esquinas.astype(int).tolist(),
        "tamano_salida": [ancho, alto]
    }
    return (corregida, info) if devolver_info else corregida


# ------------------------------------------------------------------------
# 2. DETECCIÓN DE CUADRÍCULA Y MARCOS
# ------------------------------------------------------------------------


def _grupos_lineas(proyeccion, minimo):
    indices = np.flatnonzero(proyeccion >= minimo)
    if len(indices) == 0:
        return []
    grupos = np.split(indices, np.where(np.diff(indices) > 2)[0] + 1)
    return [int(round(float(g.mean()))) for g in grupos if len(g)]


def eliminar_cuadricula_adaptativa(binaria, gris):
    """Detecta cuadrículas incluso cuando la hoja está girada.

    Se exige una familia de muchas líneas paralelas y otra aproximadamente
    perpendicular. Un polígono normal, con 3-6 lados, no cumple este criterio.
    """
    alto, ancho = binaria.shape
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gris)
    bordes = cv2.Canny(clahe, 25, 75)
    longitud_minima = max(45, int(min(alto, ancho) * 0.10))
    lineas = cv2.HoughLinesP(
        bordes, 1, np.pi / 180,
        threshold=max(45, int(min(alto, ancho) * 0.025)),
        minLineLength=longitud_minima,
        maxLineGap=max(15, int(min(alto, ancho) * 0.012))
    )

    familias = {}
    if lineas is not None:
        for x1, y1, x2, y2 in lineas.reshape(-1, 4):
            dx, dy = int(x2 - x1), int(y2 - y1)
            longitud = float(np.hypot(dx, dy))
            angulo = int(round((np.degrees(np.arctan2(dy, dx)) % 180) / 5) * 5) % 180
            rad = np.deg2rad(angulo)
            rho = float(-np.sin(rad) * x1 + np.cos(rad) * y1)
            familias.setdefault(angulo, []).append((rho, (int(x1), int(y1), int(x2), int(y2)), longitud))

    def offsets_distintos(elementos):
        valores = sorted(e[0] for e in elementos)
        grupos = []
        tolerancia = max(10.0, min(alto, ancho) * 0.004)
        for valor in valores:
            if not grupos or valor - grupos[-1][-1] > tolerancia:
                grupos.append([valor])
            else:
                grupos[-1].append(valor)
        return [float(np.mean(g)) for g in grupos]

    resumen = {}
    for angulo, elementos in familias.items():
        offsets = offsets_distintos(elementos)
        if len(offsets) >= 5:
            resumen[angulo] = {
                "elementos": elementos,
                "offsets": offsets,
                "lineas_distintas": len(offsets),
                "longitud_media": float(np.mean([e[2] for e in elementos]))
            }

    pares = []
    angulos = sorted(resumen)
    for i, a in enumerate(angulos):
        for b in angulos[i + 1:]:
            diferencia = abs(a - b)
            if 80 <= diferencia <= 100:
                ra, rb = resumen[a], resumen[b]
                if ra["lineas_distintas"] >= 9 and rb["lineas_distintas"] >= 9:
                    pares.append((ra["lineas_distintas"] + rb["lineas_distintas"], a, b))
    info = {
        "detectada": bool(pares),
        "lineas_horizontales": 0,
        "lineas_verticales": 0,
        "familias_detectadas": {
            str(a): v["lineas_distintas"] for a, v in resumen.items()
        },
        "angulos_familias": None,
        "eliminada": False
    }
    if not pares:
        return binaria.copy(), np.zeros_like(binaria), info

    _, angulo_a, angulo_b = max(pares)
    info["angulos_familias"] = [angulo_a, angulo_b]
    mascara = np.zeros_like(binaria)
    for angulo in (angulo_a, angulo_b):
        for _, (x1, y1, x2, y2), _ in resumen[angulo]["elementos"]:
            cv2.line(mascara, (x1, y1), (x2, y2), 255, 2, cv2.LINE_AA)
    mascara = cv2.dilate(mascara, np.ones((3, 3), np.uint8), iterations=1)

    # Protege los píxeles más oscuros (normalmente el lápiz) donde se cruza
    # una línea de cuadrícula, para no cortar lados dibujados encima del papel.
    valores = gris[mascara > 0]
    if valores.size:
        umbral_proteccion = min(125, int(np.percentile(valores, 28)))
        mascara[gris <= umbral_proteccion] = 0

    resultado = cv2.bitwise_and(binaria, cv2.bitwise_not(mascara))
    info["eliminada"] = bool(np.count_nonzero(mascara))
    info["pixeles_mascara"] = int(np.count_nonzero(mascara))
    info["lineas_horizontales"] = resumen[angulo_a]["lineas_distintas"]
    info["lineas_verticales"] = resumen[angulo_b]["lineas_distintas"]
    return resultado, mascara, info


def eliminar_recuadro_exterior(binaria):
    """Elimina un marco rectangular pegado al borde de la fotografía.

    La condición exige detectar los cuatro lados cerca de los límites de la
    imagen. Un rectángulo dibujado en el centro no se considera un marco.
    """
    alto, ancho = binaria.shape
    kh = max(40, int(ancho * 0.62))
    kv = max(40, int(alto * 0.62))
    horizontal = cv2.morphologyEx(
        binaria, cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (kh, 1))
    )
    vertical = cv2.morphologyEx(
        binaria, cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (1, kv))
    )
    filas = _grupos_lineas(np.count_nonzero(horizontal, axis=1), int(ancho * 0.45))
    columnas = _grupos_lineas(np.count_nonzero(vertical, axis=0), int(alto * 0.45))
    limite_y, limite_x = int(alto * 0.08), int(ancho * 0.08)
    arriba = [v for v in filas if v <= limite_y]
    abajo = [v for v in filas if v >= alto - limite_y]
    izquierda = [v for v in columnas if v <= limite_x]
    derecha = [v for v in columnas if v >= ancho - limite_x]
    detectado = bool(arriba and abajo and izquierda and derecha)

    info = {
        "detectado": detectado,
        "eliminado": False,
        "lados": {
            "arriba": arriba[:2], "abajo": abajo[:2],
            "izquierda": izquierda[:2], "derecha": derecha[:2]
        }
    }
    if not detectado:
        return binaria.copy(), info

    mascara = cv2.bitwise_or(horizontal, vertical)
    mascara = cv2.dilate(mascara, np.ones((3, 3), np.uint8), iterations=1)
    resultado = cv2.bitwise_and(binaria, cv2.bitwise_not(mascara))
    info["eliminado"] = True
    return resultado, info


REFERENCIA = 4096          # lado largo (px) para el que estaban pensados los parámetros


# ------------------------------------------------------------------------
# 3. AJUSTE DE ESCALA Y CONTRASTE
# ------------------------------------------------------------------------


def escala_imagen(imagen):
    """Factor para escalar parámetros definidos para fotos de 4096 px."""
    return max(imagen.shape[:2]) / REFERENCIA


def _fondo(canal, reduccion=4, k=31):
    """Estima el papel (fondo) de un canal: cierre grande a baja resolución + suavizado."""
    alto, ancho = canal.shape
    pequeno = cv2.resize(canal, (max(1, ancho // reduccion), max(1, alto // reduccion)),
                         interpolation=cv2.INTER_AREA)
    fondo = cv2.morphologyEx(pequeno, cv2.MORPH_CLOSE,
                             cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    fondo = cv2.GaussianBlur(fondo, (0, 0), k / 3)
    return cv2.resize(fondo, (ancho, alto), interpolation=cv2.INTER_LINEAR)


def mapa_oscuridad(imagen):
    """
    0 = papel, 1 = negro. Normaliza la iluminación (cada canal entre su fondo) y solo cuenta
    lo que oscurece los TRES canales a la vez: el lápiz es gris neutro, mientras que la
    cuadrícula del cuaderno es azulada y deja casi intacto uno de los canales.
    """
    if imagen.ndim == 2:
        imagen = cv2.cvtColor(imagen, cv2.COLOR_GRAY2BGR)
    sigma = 1.5 * max(0.5, escala_imagen(imagen))
    suave = cv2.GaussianBlur(imagen[:, :, :3], (0, 0), sigma)
    ratio_max = None
    for c in range(3):
        canal = suave[:, :, c]
        r = canal.astype(np.float32) / np.maximum(_fondo(canal).astype(np.float32), 1)
        ratio_max = r if ratio_max is None else np.maximum(ratio_max, r)
    return 1.0 - ratio_max


def umbral_otsu(valores, minimo=0.0, maximo=0.6, bins=256):
    hist, bordes = np.histogram(valores, bins=bins, range=(minimo, maximo))
    centros = (bordes[:-1] + bordes[1:]) / 2
    w0 = np.cumsum(hist)
    w1 = w0[-1] - w0
    m0 = np.cumsum(hist * centros) / np.maximum(w0, 1)
    m1 = (np.sum(hist * centros) - np.cumsum(hist * centros)) / np.maximum(w1, 1)
    return float(centros[np.argmax(w0 * w1 * (m0 - m1) ** 2)])


# ------------------------------------------------------------------------
# 4. BINARIZACIÓN
# ------------------------------------------------------------------------


def _figura_cerrada(binaria):
    """
    True si el trazo principal encierra algún hueco (contorno cerrado). Se comprueba a baja
    resolución sobre el componente de más tinta.
    """
    pequena = cv2.resize(binaria, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    pequena = (pequena > 0).astype(np.uint8) * 255
    pequena = cv2.dilate(pequena, np.ones((3, 3), np.uint8))
    n, etiquetas, est, _ = cv2.connectedComponentsWithStats(pequena, connectivity=8)
    if n <= 1:
        return False
    mayor = 1 + int(np.argmax(est[1:, cv2.CC_STAT_AREA]))
    comp = (etiquetas == mayor).astype(np.uint8) * 255
    contornos, jerarquia = cv2.findContours(comp, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if jerarquia is None:
        return False
    x, y, w, h, _ = est[mayor]
    minimo = 0.02 * w * h
    return any(jerarquia[0][i][3] != -1 and cv2.contourArea(c) >= minimo
               for i, c in enumerate(contornos))


def _binaria_con_umbral(oscuridad, umbral, base_debil, r):
    fuerte = oscuridad > umbral
    debil = oscuridad > max(base_debil, 0.5 * umbral)
    cerca = cv2.dilate(fuerte.astype(np.uint8),
                       cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))) > 0
    return ((fuerte | (debil & cerca)).astype(np.uint8)) * 255


def binarizar(imagen, devolver_info=False, base=0.05, limites=(0.08, 0.30), crecimiento=12):
    """
    Binariza (trazo = 255) de forma robusta a sombras, textura de papel y cuadrícula.

    - Umbral: Otsu sobre los píxeles algo oscuros (> base), distinto para cada foto.
    - Los trazos más tenues solo se recuperan a menos de 'crecimiento' px (escalados) de un
      trazo fuerte: se completan líneas tenues sin arrastrar líneas enteras de la cuadrícula.
    - Si con ese umbral el dibujo no queda cerrado (lápiz muy tenue), se baja el umbral y se
      amplía el crecimiento hasta que el contorno se cierre.
    La binarización original (CLAHE + umbral adaptativo) sigue disponible: binarizar_original().
    """
    oscuridad = mapa_oscuridad(imagen)
    pequeno = cv2.resize(oscuridad, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    valores = pequeno[pequeno > base]
    umbral = limites[0] if valores.size < 100 else float(np.clip(umbral_otsu(valores), *limites))

    r = max(1, int(round(crecimiento * escala_imagen(imagen))))
    binaria = _binaria_con_umbral(oscuridad, umbral, limites[0], r)
    reintentos = 0
    if not _figura_cerrada(binaria):
        tinta_base = float(np.count_nonzero(binaria))
        componentes_base = cv2.connectedComponents(
            cv2.resize(binaria, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA))[0]
        for factor, mult in ((0.75, 1.5), (0.6, 2.0), (0.5, 2.5)):
            u = max(0.05, umbral * factor)
            candidata = _binaria_con_umbral(oscuridad, u, 0.04, int(round(r * mult)))
            reintentos += 1
            # Bajar el umbral recupera trazo tenue, pero también deja entrar la cuadrícula y la
            # textura del papel: se rechaza si la tinta o el número de componentes se disparan.
            demasiada_tinta = np.count_nonzero(candidata) > 2.6 * tinta_base
            componentes = cv2.connectedComponents(
                cv2.resize(candidata, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA))[0]
            if demasiada_tinta or componentes > 6 * componentes_base + 100:
                break
            if _figura_cerrada(candidata):
                binaria, umbral = candidata, u
                break

    alto, ancho = binaria.shape
    info = {"tamano": [int(ancho), int(alto)], "metodo": "iluminacion_plana_3_canales",
            "umbral_oscuridad": round(float(umbral), 3), "crecimiento_px": r,
            "reintentos_cierre": reintentos, "perfil": "normal"}
    return (binaria, info) if devolver_info else binaria


def binarizar_original(imagen, devolver_info=False):
    gris = _gris(imagen)
    alto, ancho = gris.shape

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    mejorado = clahe.apply(gris)
    mejorado = cv2.GaussianBlur(mejorado, (5, 5), 0)

    p5, p95 = np.percentile(gris, [5, 95])
    contraste = float(p95 - p5)
    # Se conserva el preprocesamiento que funciona en fotografías normales.
    # En fotos muy oscuras se amplía la ventana y el umbral para reducir
    # respuestas aisladas del ruido del sensor y de las sombras.
    if contraste < 45 and float(np.median(gris)) < 100:
        bloque, constante = 51, 9
    else:
        bloque, constante = 31, 8

    binaria = cv2.adaptiveThreshold(
        mejorado, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        bloque, constante
    )
    info = {
        "tamano": [int(ancho), int(alto)],
        "ventana_adaptativa": bloque,
        "constante_umbral": constante,
        "contraste_percentiles": [round(float(p5), 1), round(float(p95), 1)],
        "perfil": "oscuro_bajo_contraste" if bloque > 31 else "normal"
    }
    return (binaria, info) if devolver_info else binaria


# ------------------------------------------------------------------------
# 5. ORQUESTACIÓN DEL PREPROCESAMIENTO
# ------------------------------------------------------------------------


def preprocesar_imagen(imagen):
    """Diagnostica la foto y aplica solo correcciones consideradas seguras.

    La cuadrícula se detecta, pero no se elimina automáticamente: cuando sus
    líneas coinciden con la orientación del polígono podría borrar lados o
    diagonales. La máscara queda disponible para inspección y para ajustar
    después una estrategia específica a esa imagen.
    """
    corregida, info_perspectiva = corregir_perspectiva(imagen, devolver_info=True)
    gris = _gris(corregida)
    binaria, info_binaria = binarizar(corregida, devolver_info=True)
    _, mascara_cuadricula, info_cuadricula = eliminar_cuadricula_adaptativa(
        binaria, gris
    )
    info_cuadricula["eliminada"] = False
    if info_cuadricula.get("detectada"):
        info_cuadricula["motivo"] = (
            "Detectada, pero no eliminada automáticamente: puede coincidir "
            "con la orientación de los lados de la figura."
        )
    limpia, info_recuadro = eliminar_recuadro_exterior(binaria)

    diagnostico = {
        "perspectiva": info_perspectiva,
        "binarizacion": info_binaria,
        "cuadricula": info_cuadricula,
        "recuadro_exterior": info_recuadro,
        "rotacion_aplicada_grados": 0.0,
        "rotacion_motivo": (
            "Se conserva la orientación de la figura; no se gira la imagen "
            "sin una referencia fiable de los bordes de la hoja."
        )
    }
    # Solo se sustituye el binario original si se ha identificado un marco
    # completo pegado a los cuatro bordes; no se borra la cuadrícula por defecto.
    return corregida, limpia, mascara_cuadricula, diagnostico

