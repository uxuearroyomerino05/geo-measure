"""
Figuras compuestas. Tres categorías:

  1. FIGURA SIMPLE            -> el camino normal del pipeline.
  2. FIGURA QUE SE UNE A OTRA -> se dibuja la línea que las separa, como el resto del trazo.
     Esa línea corta la figura en regiones cerradas (CELDAS). Cada celda es una figura
     independiente que se identifica por separado (rectángulo, triángulo, semicírculo...):
        rectángulo + 1 semicírculo  -> ventana en arco / rectángulo con semicírculo lateral
        rectángulo + 2 semicírculos -> pista de atletismo
        triángulo  + rectángulo     -> casa (el tejado puede sobresalir de la pared)
        rectángulo + rectángulo     -> figura en L
  3. FIGURA QUE RESTA A OTRA  -> una figura cerrada DENTRO de la principal, más grande que una
     cifra (el estanque de una parcela). Se detecta al agrupar (agrupamiento_componentes:
     "anillos") y se resta de la figura que la contiene.

Todo se construye con la clase única Compuesta (lista de figuras, restar, lados compartidos).
"""
import math

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

try:
    from .figuras import Rectangulo, Triangulo, Semicirculo, Circulo, Compuesta
    from .reconocimiento_figuras import _poligono_estable
except ImportError:
    from figuras import Rectangulo, Triangulo, Semicirculo, Circulo, Compuesta
    from reconocimiento_figuras import _poligono_estable


# ---------------------------------------------------------------------------
# Utilidades geométricas
# ---------------------------------------------------------------------------
def lados_de(v):
    n = len(v)
    return [(v[i], v[(i + 1) % n]) for i in range(n)]


def largo(seg):
    return float(np.linalg.norm(seg[1] - seg[0]))


def distancia_a_segmento(p, seg):
    a, b = seg
    ab = b - a
    t = np.clip(np.dot(p - a, ab) / (np.dot(ab, ab) + 1e-9), 0, 1)
    return float(np.linalg.norm(p - (a + t * ab)))


def dentro(contorno, punto):
    """Distancia con signo del punto al contorno (> 0 si está dentro)."""
    return cv2.pointPolygonTest(contorno.astype(np.float32), (float(punto[0]), float(punto[1])), True)


def asignar(numeros, segmentos):
    """Asignación húngara número -> segmento: cada segmento recibe como mucho un número."""
    if not numeros or not segmentos:
        return {}
    coste = np.array([[distancia_a_segmento(np.array(n["centro"], float), s) for s in segmentos]
                      for n in numeros])
    filas, cols = linear_sum_assignment(coste)
    return {int(f): int(c) for f, c in zip(filas, cols)}


def moda(valores):
    if not valores:
        return None
    cuentas = {}
    for v in valores:
        cuentas[v] = cuentas.get(v, 0) + 1
    return max(cuentas, key=lambda k: (cuentas[k], -k))


# ---------------------------------------------------------------------------
# Celdas: regiones cerradas que deja la línea separadora dentro de la figura
# ---------------------------------------------------------------------------
def _densificar(cnt, pasos=600):
    """Puntos equiespaciados a lo largo del contorno (el casco convexo solo tiene vértices)."""
    p = cnt[:, 0, :].astype(np.float64)
    q = np.roll(p, -1, axis=0)
    tramos = np.linalg.norm(q - p, axis=1)
    acumulado = np.r_[0.0, np.cumsum(tramos)]
    t = np.linspace(0, acumulado[-1], pasos, endpoint=False)
    i = np.clip(np.searchsorted(acumulado, t, side="right") - 1, 0, len(p) - 1)
    f = (t - acumulado[i]) / np.maximum(tramos[i], 1e-9)
    return (p[i] + (q[i] - p[i]) * f[:, None]).astype(np.float32)


def _es_semicirculo(cnt):
    """Contorno de un semicírculo: devuelve (True, (p, q)) con los extremos de la cuerda."""
    if len(cnt) < 5:
        return False, None
    pts = _densificar(cnt)
    rect = cv2.minAreaRect(pts.reshape(-1, 1, 2))
    (rcx, rcy), _, _ = rect
    caja = cv2.boxPoints(rect)
    e0, e1 = caja[1] - caja[0], caja[2] - caja[1]
    if np.linalg.norm(e0) >= np.linalg.norm(e1):
        largo_r, alto_r, u = float(np.linalg.norm(e0)), float(np.linalg.norm(e1)), e0 / np.linalg.norm(e0)
    else:
        largo_r, alto_r, u = float(np.linalg.norm(e1)), float(np.linalg.norm(e0)), e1 / np.linalg.norm(e1)
    radio = largo_r / 2.0
    if largo_r <= 0 or not 0.75 * radio <= alto_r <= 1.30 * radio:
        return False, None

    normal = np.array([-u[1], u[0]])
    centro_caja = np.array([rcx, rcy])
    desp = (pts.astype(np.float64) - centro_caja) @ normal
    en_alto = np.abs(desp - alto_r / 2) < 0.05 * largo_r
    en_bajo = np.abs(desp + alto_r / 2) < 0.05 * largo_r
    lado = 1.0 if en_alto.sum() >= en_bajo.sum() else -1.0
    medio = centro_caja + lado * normal * (alto_r / 2)
    lejos = np.abs(desp - lado * alto_r / 2) > 0.15 * largo_r
    if lejos.sum() < 0.2 * len(pts):
        return False, None

    dist = np.linalg.norm(pts[lejos].astype(np.float64) - medio, axis=1)
    relativa = dist / np.median(dist) - 1.0
    p5, p95 = np.percentile(relativa, [5, 95])
    relacion_area = cv2.contourArea(cnt) / (math.pi * radio * radio / 2.0)
    # Dispersión del arco: p95 0.06-0.11 en las celdas semicirculares del dataset y >= 0.15 en
    # las rectangulares; 0.125 queda en medio.
    if p95 <= 0.125 and p5 >= -0.17 and 0.80 <= relacion_area <= 1.50:
        return True, (medio - u * radio, medio + u * radio)
    return False, None


def clasificar_celda(cnt):
    """Forma de una celda: circulo, semicirculo, triangulo, cuadrilatero o poligono."""
    area = cv2.contourArea(cnt)
    perimetro = cv2.arcLength(cnt, True)
    circularidad = 4 * math.pi * area / perimetro ** 2 if perimetro > 0 else 0
    area_casco = cv2.contourArea(cv2.convexHull(cnt))
    solidez = area / area_casco if area_casco > 0 else 0
    base = {"contorno": cnt, "cuerda": None, "vertices": None, "area": area}

    # El semicírculo se prueba antes que el círculo: la caja mínima de un círculo es un cuadrado
    # (cociente 2), así que nunca pasa por semicírculo, pero un semicírculo achatado sí podría
    # pasar por círculo.
    ok, cuerda = _es_semicirculo(cnt)
    if ok:
        return dict(base, forma="semicirculo", cuerda=cuerda)
    (_, _), (rw, rh), _ = cv2.minAreaRect(cnt)
    aspecto = max(rw, rh) / max(1.0, min(rw, rh))
    if circularidad > 0.88 and solidez > 0.93 and aspecto <= 1.15:
        return dict(base, forma="circulo")
    vertices = _poligono_estable(cnt)
    forma = {3: "triangulo", 4: "cuadrilatero"}.get(0 if vertices is None else len(vertices), "poligono")
    return dict(base, forma=forma, vertices=vertices)


def _celdas_con_cierre(imagen_figura, origen, radio, fraccion_minima):
    cerrada = cv2.morphologyEx(
        np.where(imagen_figura > 0, 255, 0).astype(np.uint8), cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radio + 1, 2 * radio + 1)))
    contornos, jerarquia = cv2.findContours(cerrada, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if jerarquia is None or not contornos:
        return None, 0
    jerarquia = jerarquia[0]
    off = np.array(origen, dtype=np.int32).reshape(1, 1, 2)
    externos = [i for i in range(len(contornos)) if jerarquia[i][3] == -1]
    principal_i = max(externos, key=lambda i: cv2.contourArea(contornos[i]))
    area_figura = cv2.contourArea(contornos[principal_i])
    celdas = []
    h = jerarquia[principal_i][2]
    while h != -1:
        if cv2.contourArea(contornos[h]) >= fraccion_minima * area_figura:
            # Las celdas de estas figuras son convexas: el casco convexo ignora la muesca que
            # abre una cifra pegada a la línea separadora.
            celdas.append(clasificar_celda(cv2.convexHull(contornos[h]) + off))
        h = jerarquia[h][0]
    return {"principal": contornos[principal_i] + off, "celdas": celdas}, len(externos)


def analizar_celdas(imagen_figura, origen, grosor, fraccion_minima=0.02):
    """
    Cierra pequeñas grietas del trazo y devuelve el contorno exterior de la figura y sus
    celdas (huecos cerrados), en coordenadas de la imagen completa. Una celda debe ocupar al
    menos 'fraccion_minima' del área de la figura para no contar los huecos de los números.
    Si solo sale una celda (el tejado o el arco no llegaron a cerrarse del todo), se repite el
    cierre con radios mayores hasta que aparezcan al menos dos.
    """
    resultado = None
    for factor in (0.25, 0.5, 0.8, 1.2, 1.8):
        radio = max(2, int(round(factor * grosor)))
        analisis, _ = _celdas_con_cierre(imagen_figura, origen, radio, fraccion_minima)
        if analisis is None:
            return resultado
        resultado = analisis
        resultado["factor_cierre"] = factor
        if len(analisis["celdas"]) >= 2:
            break
    return resultado


# ---------------------------------------------------------------------------
# Interpretación de cada combinación de celdas
# ---------------------------------------------------------------------------
def _lado_mas_cercano(vertices, punto):
    lados = lados_de(np.asarray(vertices, float))
    return int(np.argmin([np.linalg.norm((s[0] + s[1]) / 2 - punto) for s in lados]))


def _rect_semis(celdas, numeros):
    rect = next(c for c in celdas if c["forma"] == "cuadrilatero")
    semis = [c for c in celdas if c["forma"] == "semicirculo"]
    V = np.asarray(rect["vertices"], float)
    lados = lados_de(V)
    L = [largo(s) for s in lados]

    idx_cuerdas = []
    for s in semis:
        p, q = (np.asarray(x, float) for x in s["cuerda"])
        idx_cuerdas.append(_lado_mas_cercano(V, (p + q) / 2))

    en_semi = [n for n in numeros
               if any(dentro(s["contorno"], n["centro"]) > -0.3 * max(L) / 4 for s in semis)]
    resto = [n for n in numeros if n not in en_semi]
    asig = asignar(resto, lados)
    por_lado = {}
    for i, j in asig.items():
        por_lado.setdefault(j, []).append(resto[i]["valor"])

    avisos = []
    if len(semis) == 1:
        j = idx_cuerdas[0]
        opuesto, perp = (j + 2) % 4, [(j + 1) % 4, (j + 3) % 4]
        d = en_semi[0]["valor"] if en_semi else moda(por_lado.get(j, []) + por_lado.get(opuesto, []))
        if d is None:
            return None, "rectangulo_semicirculo", ["falta el diámetro del semicírculo"]
        h = moda([v for p in perp for v in por_lado.get(p, [])])
        estimado = False
        if h is None:
            h = round(d * (L[perp[0]] + L[perp[1]]) / (L[j] + L[opuesto]), 2)
            estimado = True
            avisos.append("falta el otro lado: se estima por proporciones del dibujo")
        v_op = moda(por_lado.get(opuesto, [])) or d
        fig = Compuesta([Rectangulo(d, h), Semicirculo(diametro=d)],
                        lado_coincide=True, lados_compartidos=[(v_op, d)])
        fig.estimado = estimado
        return fig, "rectangulo_semicirculo", avisos

    # pista de atletismo: dos semicírculos en lados opuestos
    d = moda([n["valor"] for n in en_semi])
    largas = [j for j in range(4) if j not in idx_cuerdas]
    largo_rect = moda([v for j in largas for v in por_lado.get(j, [])])
    if d is None:
        d = moda([v for j in idx_cuerdas for v in por_lado.get(j, [])])
    if d is None or largo_rect is None:
        return None, "pista_atletismo", ["faltan números de la pista"]
    fig = Compuesta([Rectangulo(largo_rect, d), Semicirculo(diametro=d), Semicirculo(diametro=d)],
                    lado_coincide=True, lados_compartidos=[(d, d), (d, d)])
    return fig, "pista_atletismo", avisos


def _casa(celdas, numeros):
    tri = next(c for c in celdas if c["forma"] == "triangulo")
    rec = next(c for c in celdas if c["forma"] == "cuadrilatero")
    T, R = np.asarray(tri["vertices"], float), np.asarray(rec["vertices"], float)
    lt, lr = lados_de(T), lados_de(R)

    # lado compartido: el par (lado del triángulo, lado del rectángulo) más próximo
    mejor = None
    for i, s in enumerate(lt):
        for j, r in enumerate(lr):
            d = np.linalg.norm((s[0] + s[1]) / 2 - (r[0] + r[1]) / 2)
            if mejor is None or d < mejor[0]:
                mejor = (d, i, j)
    _, it, jr = mejor
    media = ((lt[it][0] + lt[it][1]) / 2 + (lr[jr][0] + lr[jr][1]) / 2) / 2
    u = (lt[it][1] - lt[it][0]) / (largo(lt[it]) + 1e-9)
    compartido = (media - u * largo(lt[it]) / 2, media + u * largo(lt[it]) / 2)

    tejado = [lt[(it + 1) % 3], lt[(it + 2) % 3]]
    opuesto, lat1, lat2 = lr[(jr + 2) % 4], lr[(jr + 1) % 4], lr[(jr + 3) % 4]
    segmentos = [tejado[0], tejado[1], compartido, opuesto, lat1, lat2]
    roles = ["t1", "t2", "base", "ancho", "alto1", "alto2"]
    longitudes = dict(zip(roles, [largo(s) for s in segmentos]))

    asig = asignar(numeros, segmentos)
    v = {roles[j]: numeros[i]["valor"] for i, j in asig.items()}
    if "ancho" not in v and "base" not in v:
        return None, "casa", ["faltan el ancho de la pared y la base del tejado"]

    avisos, estimado = [], False
    faltan = [r for r in ("t1", "t2") if r not in v] + ([] if ("alto1" in v or "alto2" in v) else ["alto1"])
    if faltan:
        k = float(np.median([v[r] / longitudes[r] for r in v if longitudes[r] > 0]))
        for r in faltan:
            v[r] = round(longitudes[r] * k, 2)
        estimado = True
        avisos.append("faltan números: se estiman por proporciones del dibujo")

    ancho = v.get("ancho", v.get("base"))
    base = v.get("base", ancho)
    alto = v.get("alto1", v.get("alto2"))
    fig = Compuesta([Rectangulo(ancho, alto), Triangulo(lado_a=v["t1"], lado_b=v["t2"], lado_c=base)],
                    lado_coincide=True, lados_compartidos=[(ancho, base)])
    fig.estimado = estimado
    return fig, "casa", avisos


def _poligono_6(contorno):
    per = cv2.arcLength(contorno, True)
    for eps in (0.02, 0.015, 0.025, 0.03, 0.035, 0.04):
        v = cv2.approxPolyDP(contorno, eps * per, True)[:, 0, :].astype(float)
        if len(v) == 6:
            return v
    return None


def _figura_L(principal, numeros):
    v = _poligono_6(principal)
    if v is None:
        return None, "figura_L", ["el contorno exterior no tiene 6 vértices"]
    n = 6
    cruces = []
    for i in range(n):
        a, b, c = v[(i - 1) % n], v[i], v[(i + 1) % n]
        cruces.append((b - a)[0] * (c - b)[1] - (b - a)[1] * (c - b)[0])
    signo = np.sign(np.sum(cruces))
    reflex = [i for i, c in enumerate(cruces) if np.sign(c) != signo]
    if len(reflex) != 1:
        return None, "figura_L", ["no hay un único vértice cóncavo"]
    r = reflex[0]
    lados = lados_de(v)
    rol = {(r + 2) % n: "ext1", (r + 3) % n: "ext2", (r + 1) % n: "tapa1", (r + 4) % n: "tapa2"}
    ids = list(rol)
    asig = asignar(numeros, [lados[i] for i in ids])
    val = {rol[ids[j]]: numeros[i]["valor"] for i, j in asig.items()}
    L = {rol[i]: largo(lados[i]) for i in ids}

    avisos, estimado = [], False
    if val and len(val) < 4:
        k = float(np.median([val[x] / L[x] for x in val]))
        for x in ("ext1", "ext2", "tapa1", "tapa2"):
            val.setdefault(x, round(L[x] * k, 2))
        estimado = True
        avisos.append("faltan números: se estiman por proporciones del dibujo")
    if len(val) < 4:
        return None, "figura_L", ["faltan números de la L"]

    b, gb = val["ext2"], val["tapa2"]
    h_total, gv = val["ext1"], val["tapa1"]
    if h_total - gb <= 0:
        return None, "figura_L", ["medidas incoherentes en la L"]
    fig = Compuesta([Rectangulo(b, gb), Rectangulo(gv, h_total - gb)],
                    lado_coincide=True, lados_compartidos=[(gv, gv)])
    fig.estimado = estimado
    return fig, "figura_L", avisos


def interpretar_L_contorno(principal, numeros):
    """
    Figura en L a partir del CONTORNO EXTERIOR, sin necesitar que los dos rectángulos estén
    cerrados: 6 vértices, un solo vértice cóncavo y una forma claramente cóncava.
    Devuelve (Compuesta | None, "figura_L", avisos) o None si el contorno no es una L.
    """
    area = cv2.contourArea(principal)
    area_casco = cv2.contourArea(cv2.convexHull(principal))
    if area_casco <= 0 or area / area_casco > 0.9:         # una L deja un hueco de al menos 10 %
        return None
    if _poligono_6(principal) is None:
        return None
    resultado = _figura_L(principal, numeros)
    if resultado[0] is None and any("cóncavo" in a for a in resultado[2]):
        return None
    return resultado


def interpretar_unida(analisis, numeros):
    """
    Figuras que se unen: identifica cada celda por separado y las combina.
    Devuelve (Compuesta | None, subtipo | None, avisos) o None si las celdas no son una
    combinación de figuras que se unen (un círculo con diámetro, un rombo con diagonales...).
    numeros: [{"valor", "centro": (x, y)}] en coordenadas de la imagen completa.
    """
    celdas = analisis["celdas"]
    formas = [c["forma"] for c in celdas]
    n_semi, n_rect, n_tri = formas.count("semicirculo"), formas.count("cuadrilatero"), formas.count("triangulo")
    try:
        if n_rect == 1 and n_semi in (1, 2) and len(celdas) == 1 + n_semi:
            return _rect_semis(celdas, numeros)
        if n_tri == 1 and n_rect == 1 and len(celdas) == 2:
            return _casa(celdas, numeros)
        if n_rect == 2 and len(celdas) == 2:
            return _figura_L(analisis["principal"], numeros)
    except (StopIteration, IndexError, ValueError, TypeError) as e:
        return None, "compuesta", ["error interpretando la compuesta: %s" % e]
    return None


# ---------------------------------------------------------------------------
# Figura que resta: círculo dentro de otra figura
# ---------------------------------------------------------------------------
def resta_circulo(figura_exterior, anillo_curva, numeros_dentro, medida_tipo):
    """Compuesta(exterior - círculo). El número dentro del círculo es su radio o su diámetro."""
    if figura_exterior is None or not numeros_dentro:
        return None, ["falta la medida del círculo interior"]
    valor = float(numeros_dentro[0]["valor"])
    circulo = Circulo(diametro=valor) if medida_tipo == "diametro" else Circulo(radio=valor)
    return Compuesta([figura_exterior, circulo], restar=True), []
