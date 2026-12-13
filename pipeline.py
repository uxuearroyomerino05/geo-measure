"""Pipeline completo de reconocimiento de figuras y medidas."""

from pathlib import Path
import copy
import hashlib

import cv2
import numpy as np

try:
    from .procesamiento_imagen import preprocesar_imagen, escala_imagen
    from .agrupamiento_componentes import (
        obtener_componentes, agrupar_componentes, analizar_agrupaciones,
        clasificar_grupos, visualizar_clasificacion,
        extraer_regiones_numeros, guardar_regiones_numeros,
        recuperar_grupos_numero, estimar_grosor, agrupar_por_niveles
    )
    from .reconocimiento_digitos import reconocer_regiones, cargar_modelo
    from .reconocimiento_figuras import (
        reconstruir_figura, detectar_vertices, eliminar_vertices_intermedios,
        reconstruir_poligono, visualizar_vertices, visualizar_asociaciones,
        reconocer_figura, reconocer_figura_curva, clasificar_linea_circulo
    )
    from .asociacion import asociar_numeros_lados, asociar_numeros_curva, detectar_elementos_interiores, asociar_numeros_elementos
    from .calculos import crear_figura
    from .guardar_resultados import guardar_resultados
    from .compuestas import analizar_celdas, interpretar_unida, interpretar_L_contorno, resta_circulo
except ImportError:
    from procesamiento_imagen import preprocesar_imagen, escala_imagen
    from agrupamiento_componentes import (
        obtener_componentes, agrupar_componentes, analizar_agrupaciones,
        clasificar_grupos, visualizar_clasificacion,
        extraer_regiones_numeros, guardar_regiones_numeros,
        recuperar_grupos_numero, estimar_grosor, agrupar_por_niveles
    )
    from reconocimiento_digitos import reconocer_regiones, cargar_modelo
    from reconocimiento_figuras import (
        reconstruir_figura, detectar_vertices, eliminar_vertices_intermedios,
        reconstruir_poligono, visualizar_vertices, visualizar_asociaciones,
        reconocer_figura, reconocer_figura_curva, clasificar_linea_circulo
    )
    from asociacion import asociar_numeros_lados, asociar_numeros_curva, detectar_elementos_interiores, asociar_numeros_elementos
    from calculos import crear_figura
    from guardar_resultados import guardar_resultados
    from compuestas import analizar_celdas, interpretar_unida, interpretar_L_contorno, resta_circulo


BASE = Path(__file__).resolve().parent
CARPETA_DEBUG = BASE / "resultados" / "debug"


_MEMORIA = {}


# ------------------------------------------------------------------------
# 1. UTILIDADES Y FUNCIONES AUXILIARES
# ------------------------------------------------------------------------


def _memorizar(clave, calcular):
    """Guarda resultados que no cambian entre los reintentos de pipeline() (el preprocesado y la
    lectura de las cifras tardan varios segundos y se repetirían con cada lectura alternativa)."""
    if clave not in _MEMORIA:
        if len(_MEMORIA) >= 6:
            _MEMORIA.clear()
        _MEMORIA[clave] = calcular()
    return _MEMORIA[clave]


def _guardar_debug(nombre, imagen, activar=True):
    if activar and imagen is not None:
        CARPETA_DEBUG.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(CARPETA_DEBUG / nombre), imagen)


def _grupo_figura(agrupaciones, clasificacion):
    elegido = clasificacion.get("figura")
    if elegido is None:
        return None
    # El id se asigna antes de ordenar los resúmenes de grupos.
    indice = int(elegido["id"]) - 1
    if 0 <= indice < len(agrupaciones):
        return agrupaciones[indice]
    return max(agrupaciones, key=lambda g: sum(c["area"] for c in g))


def _medidas_de_lados(asociaciones):
    medidas = {}
    for lado, datos in asociaciones.items():
        validos = [
            d["numero"] for d in datos
            if d.get("asociado") and d.get("numero") is not None
        ]
        if validos:
            medidas[lado] = float(validos[-1])
    return medidas


def _parametros_trapecio(resultado_figura):
    """Estima qué par de lados es base y la proporción de desplazamiento lateral."""
    vertices = resultado_figura.get("vertices")
    if vertices is None or len(vertices) != 4:
        return None
    p = np.asarray(vertices, dtype=float)
    lados = np.roll(p, -1, axis=0) - p
    longitudes = np.linalg.norm(lados, axis=1)
    paralelos = []
    for i, j in ((0, 2), (1, 3)):
        u, v = lados[i] / max(longitudes[i], 1e-9), lados[j] / max(longitudes[j], 1e-9)
        # producto cruzado 2D escrito a mano: np.cross con vectores 2D falla en NumPy >= 2.0
        if abs(float(u[0] * v[1] - u[1] * v[0])) <= 0.18:
            paralelos.append((i, j))
    if not paralelos:
        return None
    i, j = min(paralelos, key=lambda par: abs(longitudes[par[0]] - longitudes[par[1]]))
    piernas = [k for k in range(4) if k not in (i, j)]
    base = lados[i] / max(longitudes[i], 1e-9)
    diferencia = abs(longitudes[i] - longitudes[j])
    if diferencia < 1e-6:
        t = 0.5
    else:
        proyeccion = abs(float(np.dot(lados[piernas[0]], base)))
        t = float(np.clip(proyeccion / diferencia, 0.0, 1.0))
    return {"indices_bases": (i + 1, j + 1), "t": t}


def _numeros_interiores_a_elementos(asociaciones, tipo, vertices, origen):
    """
    Los números que caen DENTRO de la figura no son medidas de un lado: son la altura
    (trapecio, romboide, triángulo con altura) o las diagonales (rombo). Las rayas de la
    altura discontinua no siempre se detectan como línea interior, así que si no hay elementos
    interiores detectados se reasignan los números interiores según el tipo de figura.
    """
    if not asociaciones or vertices is None or not isinstance(asociaciones, dict):
        return asociaciones
    if any(k.startswith(("altura_", "diagonal_")) for k in asociaciones):
        return asociaciones
    if not (tipo in ("trapecio", "romboide", "rombo") or tipo.startswith("triangulo")):
        return asociaciones

    poligono = (np.asarray(vertices, dtype=np.float64) + np.asarray(origen, dtype=np.float64))
    poligono = poligono.astype(np.float32).reshape(-1, 1, 2)

    dentro = []
    for nombre in [k for k in asociaciones if k.startswith("lado_")]:
        fuera = []
        for dato in asociaciones[nombre]:
            cx, cy = dato["centro"]
            if cv2.pointPolygonTest(poligono, (float(cx), float(cy)), False) > 0:
                dentro.append(dato)
            else:
                fuera.append(dato)
        asociaciones[nombre] = fuera

    prefijo = "diagonal_" if tipo == "rombo" else "altura_"
    for i, dato in enumerate(dentro, 1):
        dato = dict(dato, distancia=0.0, asociado=True)
        asociaciones[f"{prefijo}{i}"] = [dato]
    return asociaciones


# ------------------------------------------------------------------------
# 2. CONSTRUCCIÓN DEL OBJETO GEOMÉTRICO
# ------------------------------------------------------------------------


def _crear_objeto_geometrico(tipo, asociaciones, resultado_figura, curva=None):
    """Construye objetos geométricos usando lados y líneas interiores detectadas."""
    if curva:
        candidatas = [d for d in asociaciones if d.get("asociado") and d.get("numero") is not None]
        if not candidatas:
            return None, {}, ["No se ha encontrado una medida asociada al contorno."]
        valor = float(min(candidatas, key=lambda d: d["distancia"])["numero"])
        if tipo == "circulo" and curva.get("medida_tipo") == "radio":
            medidas = {"radio": valor}
            aviso = "Línea desde el centro hasta el borde: la medida se interpreta como radio."
        else:
            medidas = {"diametro": valor}
            aviso = "La medida de la curva se interpreta como diámetro."
        return crear_figura(tipo, medidas), medidas, [aviso]

    lados = _medidas_de_lados(asociaciones)
    interiores = {}
    for nombre, datos in asociaciones.items():
        if nombre.startswith(("altura_", "diagonal_")):
            validos = [d for d in datos if d.get("asociado") and d.get("numero") is not None]
            if validos:
                interiores[nombre] = float(min(validos, key=lambda d: d["distancia"])["numero"])
    medidas, avisos = {}, []

    if tipo == "cuadrado":
        valores = [v for k, v in lados.items() if k.startswith("lado_")]
        if valores:
            if max(valores) - min(valores) <= max(valores) * 0.20:
                medidas["lado"] = float(np.mean(valores))
            else:
                avisos.append("Las medidas asignadas a los lados del cuadrado son contradictorias.")
    elif tipo == "rectangulo":
        # La convención admite dos lados contiguos (o los cuatro): basta un número en cada par
        # de lados opuestos; si hay dos en el mismo par deben coincidir.
        pares = [[lados[k] for k in par if k in lados] for par in (("lado_1", "lado_3"), ("lado_2", "lado_4"))]
        if all(len(p) >= 1 for p in pares):
            if all(len(p) < 2 or abs(p[0] - p[1]) / max(p) <= 0.20 for p in pares):
                a, b = float(np.mean(pares[0])), float(np.mean(pares[1]))
                if abs(a - b) <= 0.01 * max(a, b):
                    medidas = {"lado": a}
                    tipo = "cuadrado"
                else:
                    medidas = {"ancho": a, "alto": b}
            else:
                avisos.append("Las medidas de lados opuestos no coinciden; se evita calcular.")
        else:
            avisos.append("Falta una medida en alguno de los dos pares de lados opuestos.")
    elif tipo == "romboide":
        pares = (("lado_1", "lado_3"), ("lado_2", "lado_4"))
        par_base = max(pares, key=lambda par: sum(k in lados for k in par))
        par_lado = pares[1] if par_base == pares[0] else pares[0]
        base_vals = [lados[k] for k in par_base if k in lados]
        lado_vals = [lados[k] for k in par_lado if k in lados]
        alturas = [v for k, v in interiores.items() if k.startswith("altura_")]
        if base_vals and alturas:
            medidas = {"base": float(np.mean(base_vals)), "altura": float(min(alturas))}
            if lado_vals:
                medidas["lado"] = float(np.mean(lado_vals))
            else:
                avisos.append("Se calcula el área, pero falta el lado oblicuo para obtener el perímetro.")
        else:
            avisos.append("El romboide necesita una medida de base y una altura interior perpendicular.")
    elif tipo == "trapecio":
        info = _parametros_trapecio(resultado_figura)
        if info:
            b1, b2 = (f"lado_{i}" for i in info["indices_bases"])
            alturas = [v for k, v in interiores.items() if k.startswith("altura_")]
            if b1 in lados and b2 in lados and alturas:
                medidas = {"base1": lados[b1], "base2": lados[b2], "altura": float(min(alturas)), "t": info["t"]}
            else:
                avisos.append("El trapecio necesita las dos bases exteriores y una altura interior perpendicular.")
        else:
            avisos.append("No se ha podido determinar de forma fiable el par de bases paralelas.")
    elif tipo == "rombo":
        diagonales = [v for k, v in interiores.items() if k.startswith("diagonal_")]
        if len(diagonales) >= 2:
            medidas = {"diagonal1": diagonales[0], "diagonal2": diagonales[1]}
        else:
            avisos.append("El rombo necesita las dos diagonales interiores para calcular área y perímetro.")
    elif tipo.startswith("triangulo"):
        alturas = [v for k, v in interiores.items() if k.startswith("altura_")]
        if alturas and lados:
            medidas = {"base": float(next(iter(lados.values()))), "altura": float(min(alturas))}
        elif len(lados) >= 3:
            valores = [lados.get(f"lado_{i}") for i in range(1, 4)]
            if all(v is not None for v in valores):
                medidas = dict(zip(("lado_a", "lado_b", "lado_c"), valores))
        elif len(lados) == 2:
            for i, angulo in enumerate(resultado_figura.get("angulos", [])):
                if abs(float(angulo) - 90) <= 12:
                    a, b = ((i - 1) % 3) + 1, i + 1
                    if f"lado_{a}" in lados and f"lado_{b}" in lados:
                        medidas = {"cateto1": lados[f"lado_{a}"], "cateto2": lados[f"lado_{b}"]}
                        break
        if not medidas:
            avisos.append("Para calcular el triángulo hacen falta tres lados o dos catetos rectángulos.")
    else:
        avisos.append("La clasificación está disponible, pero no hay un modelo de cálculo para este polígono.")

    if not medidas:
        return None, {}, avisos
    try:
        return crear_figura(tipo, medidas), medidas, avisos
    except (KeyError, TypeError, ValueError, ZeroDivisionError) as error:
        return None, medidas, avisos + [f"No se pudo calcular la figura: {error}"]


# ------------------------------------------------------------------------
# 3. EJECUCIÓN DE LAS FASES DEL PIPELINE
# ------------------------------------------------------------------------


def _pipeline_base(imagen, modelo=None, distancia_asociacion=260, guardar_debug=True,
                   forzar_cifras=None):
    """
    Ejecuta el reconocimiento de principio a fin.

    Las medidas numéricas se conservan en las unidades escritas por el usuario.
    Las longitudes geométricas extraídas del dibujo se expresan en píxeles.
    """
    if imagen is None or not isinstance(imagen, np.ndarray):
        raise ValueError("La imagen de entrada no es válida.")

    original = imagen.copy()
    _guardar_debug("01_original.jpg", original, guardar_debug)

    print("[1/7] Preprocesando imagen...")
    huella = hashlib.md5(original.tobytes()).hexdigest()
    corregida, binaria, mascara_cuadricula, diagnostico_preprocesamiento = _memorizar(
        (huella, "preprocesado"), lambda: preprocesar_imagen(original)
    )
    _guardar_debug("02_corregida.jpg", corregida, guardar_debug)
    _guardar_debug("02b_mascara_cuadricula.jpg", mascara_cuadricula, guardar_debug)
    _guardar_debug("03_binarizada.jpg", binaria, guardar_debug)

    print("[2/7] Detectando y agrupando componentes...")
    componentes, etiquetas = obtener_componentes(binaria, area_minima=2)
    escala = escala_imagen(original)
    grosor = estimar_grosor(binaria)
    # Agrupamiento en dos niveles adaptado al grosor del trazo y a la resolución: la figura
    # con una distancia pequeña, y las cifras entre sí con la distancia original (25 px a
    # 4096 px de lado largo). Con lápiz muy tenue se mantiene el agrupamiento de una distancia.
    agrupaciones, info_agrupamiento = agrupar_por_niveles(
        componentes, etiquetas, grosor, escala
    )
    distancia_componentes = info_agrupamiento["distancia_numeros"]
    if not agrupaciones:
        print("No se encontraron grupos de componentes.")
        return {
            "clasificacion": {"figura": None, "numeros": [], "ruido": []},
            "regiones": [], "numeros": [], "figura": {"tipo": "desconocida"},
            "vertices": None, "asociaciones": {}, "medidas": {},
            "objeto_geometrico": None,
            "diagnostico_preprocesamiento": diagnostico_preprocesamiento,
            "avisos": ["No se han encontrado grupos de componentes."]
        }

    print("[3/7] Clasificando figura y anotaciones...")
    resumenes = analizar_agrupaciones(agrupaciones)
    clasificacion = clasificar_grupos(resumenes, grosor=grosor)

    grupo_figura = _grupo_figura(agrupaciones, clasificacion)
    if grupo_figura is None:
        raise RuntimeError("No se ha podido identificar el grupo de la figura.")

    recuperacion_numeros = {"activada": False, "candidatos": 0}
    if len(clasificacion.get("numeros", [])) == 0:
        candidatos = recuperar_grupos_numero(
            componentes, grupo_figura, distancia_maxima=15
        )
        if candidatos:
            clasificacion["numeros"] = candidatos
            recuperacion_numeros = {
                "activada": True,
                "candidatos": len(candidatos),
                "motivo": "Se han recuperado grupos de anotaciones que no superaban el filtro principal."
            }

    print("[4/7] Reconociendo la forma de la figura...")
    margen = 10
    imagen_figura = reconstruir_figura(etiquetas, grupo_figura, margen=margen)
    origen = (
        max(0, min(c["x"] for c in grupo_figura) - margen),
        max(0, min(c["y"] for c in grupo_figura) - margen)
    )

    curva = reconocer_figura_curva(imagen_figura)
    if curva and curva["tipo"] == "circulo":
        curva["medida_tipo"] = clasificar_linea_circulo(imagen_figura, curva)
    numeros_generales = bool(clasificacion.get("numeros")) and not recuperacion_numeros["activada"]
    if curva and not numeros_generales:
        # En figuras curvas, las medidas suelen estar dentro de la silueta y
        # pueden formar un grupo de pocos componentes (por ejemplo, el "4").
        grupos_sueltos = agrupar_componentes(
            componentes,
            distancia_maxima=45,
            componentes_minimos=1
        )
        resumenes_sueltos = analizar_agrupaciones(grupos_sueltos)
        candidatos = []
        x_fig = min(c["x"] for c in grupo_figura)
        y_fig = min(c["y"] for c in grupo_figura)
        ancho_fig = max(c["x"] + c["ancho"] for c in grupo_figura) - x_fig
        alto_fig = max(c["y"] + c["alto"] for c in grupo_figura) - y_fig
        cx, cy = curva["centro"]
        radio = curva["radio_px"]

        for grupo in resumenes_sueltos:
            proporcion = grupo["proporcion"]
            centro_x = grupo["x"] + grupo["ancho"] / 2 - origen[0]
            centro_y = grupo["y"] + grupo["alto"] / 2 - origen[1]
            distancia_centro = float(np.hypot(centro_x - cx, centro_y - cy))
            dentro_caja_figura = (
                grupo["x"] >= x_fig - ancho_fig * 0.02
                and grupo["y"] >= y_fig - alto_fig * 0.02
                and grupo["x"] + grupo["ancho"] <= x_fig + ancho_fig * 1.02
                and grupo["y"] + grupo["alto"] <= y_fig + alto_fig * 1.02
            )
            es_cifra_interior = (
                dentro_caja_figura
                and grupo["alto"] >= max(8, alto_fig * 0.025)
                and grupo["ancho"] <= ancho_fig * 0.25
                and 0.12 <= proporcion <= 2.5
                and grupo["area"] >= max(12, clasificacion["figura"]["area"] * 0.001)
                and distancia_centro <= radio * 0.88
            )
            if es_cifra_interior:
                candidatos.append(grupo)

        # Fusionar fragmentos del mismo dígito manuscrito que quedaron separados
        # por pequeñas discontinuidades del lápiz.
        candidatos.sort(key=lambda g: g["x"])
        fusionados = []
        for grupo in candidatos:
            unido = False
            for acumulado in fusionados:
                ax1, ay1 = acumulado["x"], acumulado["y"]
                ax2 = ax1 + acumulado["ancho"]
                ay2 = ay1 + acumulado["alto"]
                bx1, by1 = grupo["x"], grupo["y"]
                bx2 = bx1 + grupo["ancho"]
                by2 = by1 + grupo["alto"]
                dx = max(0, ax1 - bx2, bx1 - ax2)
                dy = max(0, ay1 - by2, by1 - ay2)
                if np.hypot(dx, dy) <= max(15, radio * 0.10):
                    nx1, ny1 = min(ax1, bx1), min(ay1, by1)
                    nx2, ny2 = max(ax2, bx2), max(ay2, by2)
                    acumulado["x"], acumulado["y"] = nx1, ny1
                    acumulado["ancho"], acumulado["alto"] = nx2 - nx1, ny2 - ny1
                    acumulado["area"] += grupo["area"]
                    acumulado["proporcion"] = acumulado["ancho"] / max(1, acumulado["alto"])
                    unido = True
                    break
            if not unido:
                fusionados.append(dict(grupo))
        clasificacion["numeros"] = sorted(fusionados, key=lambda g: g["x"])
    else:
        _guardar_debug(
            "08_clasificacion.png",
            visualizar_clasificacion(binaria, clasificacion),
            guardar_debug
        )

    print("[5/7] Extrayendo y reconociendo números...")
    # --- Rayas de la cuadrícula leídas como número: la máscara de la cuadrícula ya se calcula en el
    # preprocesado (solo como diagnóstico); se descartan los candidatos que están sobre ella ---
    if (numeros_generales and mascara_cuadricula is not None and np.any(mascara_cuadricula)
            and mascara_cuadricula.shape == etiquetas.shape):
        sin_cuadricula = []
        for grupo in clasificacion["numeros"]:
            indice = int(grupo.get("id", 0)) - 1
            if 0 <= indice < len(agrupaciones):
                ids_grupo = [c["id"] for c in agrupaciones[indice]]
                x, y, w, h = grupo["x"], grupo["y"], grupo["ancho"], grupo["alto"]
                propios = np.isin(etiquetas[y:y + h, x:x + w], ids_grupo)
                sobre = mascara_cuadricula[y:y + h, x:x + w] > 0
                if (propios & sobre).sum() / max(1, propios.sum()) >= 0.6:
                    clasificacion["ruido"].append(grupo)
                    continue
            sin_cuadricula.append(grupo)
        clasificacion["numeros"] = sin_cuadricula

    regiones = extraer_regiones_numeros(
        binaria, clasificacion["numeros"], margen=10,
        etiquetas=etiquetas if numeros_generales else None,
        agrupaciones=agrupaciones if numeros_generales else None
    )
    if guardar_debug:
        guardar_regiones_numeros(regiones, str(CARPETA_DEBUG))

    if modelo is None:
        modelo = cargar_modelo()
    numeros = copy.deepcopy(_memorizar(
        (huella, "cifras", tuple(r["posicion"] for r in regiones), bool(curva)),
        lambda: reconocer_regiones(regiones, modelo, confianza_minima=0.70 if curva else 0.45)
    ))

    # Cifras forzadas por el reintento con la geometría (ver pipeline()).
    for indice, valor in (forzar_cifras or {}).items():
        if indice < len(numeros):
            numeros[indice]["numero"] = valor
            numeros[indice]["digitos"] = [valor]
            numeros[indice]["forzada"] = True

    # La distancia máxima número-lado se adapta al tamaño de las cifras (en fotos de cerca
    # las cifras miden ~300 px y su centro queda mucho más lejos del lado que en una foto
    # de lejos): al menos 2 veces el tamaño típico de una cifra.
    tamanos = [max(n["posicion"][2], n["posicion"][3]) for n in numeros if n.get("numero") is not None]
    if tamanos:
        distancia_asociacion = max(distancia_asociacion, 2.0 * float(np.median(tamanos)))

    # --- Categoría "figura que RESTA": un anillo cerrado dentro de la figura (estanque) ----
    def _centro_numero(n):
        x, y, w, h = n["posicion"]
        return (x + w / 2.0, y + h / 2.0)

    estanque = None
    numeros_asoc = numeros
    for anillo in sorted(info_agrupamiento.get("anillos", []), key=lambda c: -c["area"]):
        x0a, y0a, wa, ha = anillo["x"], anillo["y"], anillo["ancho"], anillo["alto"]
        mascara_anillo = (etiquetas[y0a:y0a + ha, x0a:x0a + wa] == anillo["id"]).astype(np.uint8) * 255
        mascara_anillo = cv2.copyMakeBorder(mascara_anillo, 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=0)
        curva_anillo = reconocer_figura_curva(mascara_anillo)
        if not curva_anillo or curva_anillo["tipo"] != "circulo":
            continue
        centro_a = (curva_anillo["centro"][0] + x0a - 20, curva_anillo["centro"][1] + y0a - 20)
        dentro_anillo = [
            n for n in numeros
            if n.get("numero") is not None
            and np.hypot(_centro_numero(n)[0] - centro_a[0], _centro_numero(n)[1] - centro_a[1])
            <= 1.15 * curva_anillo["radio_px"]
        ]
        estanque = {
            "centro": centro_a, "radio_px": curva_anillo["radio_px"],
            "medida_tipo": clasificar_linea_circulo(mascara_anillo, curva_anillo) or "radio",
            "numeros": [{"valor": n["numero"], "centro": _centro_numero(n)} for n in dentro_anillo],
        }
        numeros_asoc = [n for n in numeros if n not in dentro_anillo]
        break

    # --- Categoría "figura que se UNE a otra": la línea separadora deja celdas cerradas -----
    compuesta_unida = None
    analisis_celdas = None
    if not (curva and curva["tipo"] == "circulo"):
        analisis_celdas = analizar_celdas(imagen_figura, origen, grosor)
        if analisis_celdas is not None:
            numeros_celdas = [{"valor": n["numero"], "centro": _centro_numero(n)}
                              for n in numeros_asoc if n.get("numero") is not None]
            if len(analisis_celdas["celdas"]) >= 2:
                compuesta_unida = interpretar_unida(analisis_celdas, numeros_celdas)
                # Si la segunda celda solo aparece con un cierre grande (>= 0.8 veces el grosor) y
                # la compuesta tiene que estimar una medida, lo más probable es que sea una línea
                # de ayuda discontinua que se ha fundido (F004): se sigue por la figura simple.
                if (compuesta_unida is not None and compuesta_unida[0] is not None
                        and compuesta_unida[0].estimado
                        and analisis_celdas.get("factor_cierre", 0) >= 0.8):
                    compuesta_unida = None
            else:
                # Una L cuyo segundo rectángulo no llega a cerrarse: no hay dos celdas, pero el
                # contorno exterior sigue teniendo 6 vértices y un solo vértice cóncavo.
                compuesta_unida = interpretar_L_contorno(analisis_celdas["principal"], numeros_celdas)

    print("[6/7] Analizando geometría y asociando medidas...")
    vertices = None
    vertices_simplificados = None
    lineas = []
    asociaciones = {}
    interiores = []

    if compuesta_unida is not None:
        resultado_figura = {"tipo": "compuesta", "subtipo": compuesta_unida[1],
                            "numero_vertices": 0,
                            "celdas": [c["forma"] for c in analisis_celdas["celdas"]]}
        poligono = np.zeros_like(imagen_figura)
    elif curva:
        resultado_figura = {
            "tipo": curva["tipo"],
            "numero_vertices": 0,
            "centro": curva["centro"],
            "radio_px": curva["radio_px"],
            "diametro_px": curva["diametro_px"],
            "circularidad": curva["circularidad"]
        }
        asociaciones = asociar_numeros_curva(
            numeros_asoc, curva, origen=origen,
            distancia_maxima=distancia_asociacion
        )
        poligono = np.zeros_like(imagen_figura)
    else:
        vertices, lineas, imagen_limpia = detectar_vertices(imagen_figura)
        vertices_simplificados = eliminar_vertices_intermedios(
            vertices, tolerancia_angular=15
        )
        # Tolerancias más amplias que las de reconocer_figura() por defecto: un dibujo a mano
        # nunca es exacto (el rectángulo de una foto tiene lados opuestos con un 15 % de
        # diferencia y esquinas de 85 a 95 grados).
        resultado_figura = reconocer_figura(
            vertices_simplificados, tolerancia_longitud=0.18,
            tolerancia_angulo=12, tolerancia_paralelismo=0.15
        )
        resultado_figura["vertices"] = (np.asarray(vertices_simplificados).tolist()
                                         if vertices_simplificados is not None else None)
        interiores = detectar_elementos_interiores(imagen_figura, vertices_simplificados)

        if (
            vertices_simplificados is not None
            and len(vertices_simplificados) >= 3
            and resultado_figura.get("tipo") != "desconocida"
        ):
            asociaciones = asociar_numeros_elementos(
                numeros_asoc, vertices_simplificados, interiores,
                origen=origen, distancia_maxima=distancia_asociacion
            )
        asociaciones = _numeros_interiores_a_elementos(
            asociaciones, resultado_figura.get("tipo", ""), vertices_simplificados, origen
        )
        poligono = reconstruir_poligono(
            imagen_figura, vertices_simplificados
        )

        _guardar_debug(
            "02_vertices_originales.jpg",
            visualizar_vertices(imagen_figura, vertices, lineas),
            guardar_debug
        )
        _guardar_debug(
            "03_vertices_simplificados.jpg",
            visualizar_vertices(imagen_figura, vertices_simplificados, lineas),
            guardar_debug
        )
        _guardar_debug("04_poligono_reconstruido.jpg", poligono, guardar_debug)

    medidas = {}
    objeto = None
    avisos = []
    if compuesta_unida is not None:
        objeto, _, avisos = compuesta_unida
        avisos = list(avisos)
        if objeto is not None:
            objeto.calcular()
            medidas = {"subtipo": compuesta_unida[1],
                       "figuras": [f.tipo for f in objeto.figuras],
                       "tramos_compartidos": objeto.tramos_compartidos,
                       "lados_verificados": objeto.lados_verificados}
        else:
            avisos.append("No se ha podido calcular la figura compuesta.")
    elif resultado_figura.get("tipo") != "desconocida":
        objeto, medidas, avisos = _crear_objeto_geometrico(
            resultado_figura["tipo"], asociaciones, resultado_figura, curva
        )
        if numeros:
            avisos.append(
                "Verifica visualmente los dígitos reconocidos antes de utilizar "
                "los cálculos: la confianza de KNN no está calibrada."
            )
    else:
        avisos.append("No se ha podido clasificar la geometría de la figura.")

    if estanque is not None and objeto is not None and compuesta_unida is None:
        resta, av_resta = resta_circulo(objeto, None, estanque["numeros"], estanque["medida_tipo"])
        avisos = list(avisos) + av_resta
        if resta is not None:
            resta.calcular()
            medidas = dict(medidas, circulo_interior={estanque["medida_tipo"]: estanque["numeros"][0]["valor"]})
            resultado_figura = dict(resultado_figura, tipo="compuesta", subtipo="parcela_estanque")
            objeto = resta

    print("[7/7] Generando resultado visual...")
    # Crear una visualización sobre la fotografía original.
    visualizacion = original.copy()
    if visualizacion.ndim == 2:
        visualizacion = cv2.cvtColor(visualizacion, cv2.COLOR_GRAY2BGR)

    if curva:
        cx, cy = curva["centro"]
        centro_global = (int(round(cx + origen[0])), int(round(cy + origen[1])))
        cv2.circle(
            visualizacion, centro_global, int(round(curva["radio_px"])),
            (0, 255, 0), 4
        )
    elif vertices_simplificados is not None and len(vertices_simplificados) >= 3:
        puntos = np.asarray(vertices_simplificados, dtype=int) + np.asarray(origen)
        cv2.polylines(visualizacion, [puntos.reshape(-1, 1, 2)], True, (0, 255, 0), 4)
        for punto in puntos:
            cv2.circle(visualizacion, tuple(punto), 8, (255, 0, 0), -1)

    if analisis_celdas is not None and compuesta_unida is not None:
        for celda in analisis_celdas["celdas"]:
            cv2.drawContours(visualizacion, [celda["contorno"]], -1, (0, 255, 0), 4)
    if estanque is not None:
        cv2.circle(visualizacion, (int(estanque["centro"][0]), int(estanque["centro"][1])),
                   int(estanque["radio_px"]), (0, 0, 255), 4)

    if isinstance(asociaciones, dict):
        elementos = [
            dato for lista in asociaciones.values() for dato in lista
        ]
    else:
        elementos = asociaciones

    if not curva:
        for linea in interiores:
            p1 = tuple((np.asarray(linea["inicio"]) + np.asarray(origen)).astype(int))
            p2 = tuple((np.asarray(linea["fin"]) + np.asarray(origen)).astype(int))
            cv2.line(visualizacion, p1, p2, (255, 0, 255), 3)
            cv2.putText(visualizacion, linea["tipo"], p1, cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 255), 2)

    for dato in elementos:
        x, y = dato["centro"]
        color = (0, 220, 0) if dato["asociado"] else (0, 140, 255)
        cv2.circle(visualizacion, (int(x), int(y)), 8, (0, 0, 255), -1)
        cv2.putText(
            visualizacion, str(dato["numero"]), (int(x) + 10, int(y) - 8),
            cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2
        )

    _guardar_debug("05_resultado_final.jpg", visualizacion, guardar_debug)

    # Coherencia con el dibujo: cada número escrito junto a un lado debería ser proporcional a la
    # longitud de ese lado en píxeles (el dibujo está aproximadamente a escala). Si las escalas
    # número/píxeles de dos lados difieren mucho, alguna cifra se ha leído mal.
    dispersion = None
    try:
        longitudes = resultado_figura.get("longitudes_lados")
        if isinstance(asociaciones, dict) and longitudes and compuesta_unida is None and not curva:
            escalas = []
            for clave, datos in asociaciones.items():
                if not str(clave).startswith("lado_"):
                    continue
                i = int(str(clave).split("_")[1]) - 1
                if 0 <= i < len(longitudes) and longitudes[i] > 0:
                    for dato in datos:
                        if dato.get("asociado", True) and dato.get("numero") is not None:
                            escalas.append(float(dato["numero"]) / float(longitudes[i]))
            if len(escalas) >= 2 and min(escalas) > 0:
                dispersion = max(escalas) / min(escalas)
    except (ValueError, TypeError, KeyError):
        dispersion = None

    return {
        "calidad": {"dispersion": dispersion},
        "clasificacion": clasificacion,
        "regiones": regiones,
        "numeros": numeros,
        "figura": resultado_figura,
        "curva": curva,
        "vertices": vertices_simplificados,
        "origen_figura": origen,
        "asociaciones": asociaciones,
        "lineas_interiores": interiores,
        "medidas": medidas,
        "objeto_geometrico": objeto,
        "avisos": avisos,
        "imagen_figura": imagen_figura,
        "grosor_trazo": grosor,
        "analisis_celdas": analisis_celdas,
        "anillos": info_agrupamiento.get("anillos", []),
        "estanque": estanque,
        "imagen_poligono": poligono,
        "imagen_resultado": visualizacion,
        "diagnostico_preprocesamiento": diagnostico_preprocesamiento,
        "parametros_agrupamiento": {
            "distancia_maxima_px": distancia_componentes,
            "componentes_minimos_figura": 3,
            "componentes_minimos_recuperacion": 1,
            "componentes_detectados": len(componentes),
            "grupos_detectados": len(agrupaciones),
            "recuperacion_numeros": recuperacion_numeros
        }
    }


# ------------------------------------------------------------------------
# 4. VALIDACIÓN Y REINTENTOS
# ------------------------------------------------------------------------


def _calidad(resultado):
    """0 si la figura no se pudo calcular; si se calculó, más alta cuanto más proporcionales
    sean los números a los lados dibujados."""
    objeto = resultado.get("objeto_geometrico")
    if objeto is None or getattr(objeto, "area", None) is None:
        return 0.0
    d = resultado.get("calidad", {}).get("dispersion")
    return 1.0 + (1.0 / d if d else 0.5)


# ------------------------------------------------------------------------
# 5. API PÚBLICA
# ------------------------------------------------------------------------


def pipeline(imagen, modelo=None, distancia_asociacion=260, guardar_debug=True,
             reintentar=True, max_reintentos=8):
    """
    Ejecuta el pipeline. Si el resultado es imposible (no se puede calcular: un triángulo 3-9-5)
    o sospechoso (los números no son proporcionales a los lados dibujados), se prueban las
    lecturas alternativas de las cifras menos seguras y se queda la que dé una figura calculable
    y coherente con el dibujo. Hasta dos cifras corregidas y max_reintentos ejecuciones extra por
    ronda; solo se reintenta cuando hace falta.
    """
    resultado = _pipeline_base(imagen, modelo, distancia_asociacion, guardar_debug)
    if not reintentar:
        return resultado
    # En la figura en L una corrección parcial da un área errónea que parece válida: no se reintenta.
    if resultado.get("figura", {}).get("subtipo") == "figura_L":
        return resultado

    dispersion = resultado.get("calidad", {}).get("dispersion")
    calidad_base = _calidad(resultado)
    sospechoso = calidad_base == 0.0 or (dispersion is not None and dispersion > 1.8)
    if not sospechoso or not any(n.get("alternativas") for n in resultado["numeros"]):
        return resultado

    mejor, mejor_calidad, forzadas = resultado, calidad_base, {}
    for _ in range(2):
        candidatas = []
        for i, n in enumerate(mejor["numeros"]):
            if i in forzadas or n.get("numero") is None:
                continue
            fuerzas = n.get("fuerza_alternativas") or []
            for alt, fuerza in list(zip(n.get("alternativas") or [], fuerzas))[:2]:
                # solo alternativas que votan los vecinos del KNN (10 por vecino): una que solo
                # gana en otro giro (fuerza 1-2) no es una lectura creíble
                if fuerza >= 10:
                    candidatas.append((n.get("confianza", 1.0), i, alt))
        candidatas.sort(key=lambda t: t[0])

        mejora = None
        for _, i, alt in candidatas[:max_reintentos]:
            prueba = dict(forzadas)
            prueba[i] = alt
            r2 = _pipeline_base(imagen, modelo, distancia_asociacion, False, forzar_cifras=prueba)
            q2 = _calidad(r2)
            d2 = r2.get("calidad", {}).get("dispersion")
            # sin figura calculable cualquier lectura válida mejora; si ya se calculaba, la
            # alternativa debe dejar los números proporcionales (dispersión <= 1.5)
            if q2 > mejor_calidad + 0.1 and (mejor_calidad == 0.0 or d2 is None or d2 <= 1.5):
                if mejora is None or q2 > mejora[0]:
                    mejora = (q2, prueba)
        if mejora is None:
            break
        mejor_calidad, forzadas = mejora
        mejor = _pipeline_base(imagen, modelo, distancia_asociacion, False, forzar_cifras=forzadas)

    if not forzadas:
        return resultado
    if guardar_debug:
        mejor = _pipeline_base(imagen, modelo, distancia_asociacion, True, forzar_cifras=forzadas)
    cambios = ", ".join(f"cifra {i + 1}: {resultado['numeros'][i]['numero']} -> {v}"
                        for i, v in sorted(forzadas.items()))
    mejor["avisos"] = list(mejor["avisos"]) + [
        f"Cifras corregidas con la geometría de la figura ({cambios})."
    ]
    return mejor


def procesar_archivo(ruta_imagen, nombre_salida=None, guardar=True, **opciones):
    """Atajo para ejecutar el pipeline a partir de una ruta de imagen."""
    ruta = Path(ruta_imagen)
    print(f"Leyendo imagen: {ruta}")
    imagen = cv2.imread(str(ruta))
    if imagen is None:
        raise FileNotFoundError(f"No se pudo abrir la imagen: {ruta}")

    resultados = pipeline(imagen, **opciones)
    if guardar:
        nombre = nombre_salida or ruta.stem
        print("Guardando archivos de resultado...")
        rutas = guardar_resultados(
            resultados, resultados.get("imagen_resultado"),
            nombre=nombre, carpeta=str(BASE / "resultados")
        )
        resultados["archivos"] = rutas
    return resultados
