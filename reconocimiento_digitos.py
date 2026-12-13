"""Preparación de recortes y reconocimiento de dígitos mediante el modelo KNN entrenado."""

import cv2
import numpy as np
import joblib
from pathlib import Path

RUTA_MODELO = (
    Path(__file__).parent /
    'entrenamiento' /
    'modelo_digitos.joblib'
)

# ------------------------------------------------------------------------
# 1. NORMALIZACIÓN DE LOS RECORTES
# ------------------------------------------------------------------------


def preparar_digito(imagen):
    # Convertir a escala de grises si es necesario
    if len(imagen.shape) == 3:
        gris = cv2.cvtColor(imagen, cv2.COLOR_BGR2GRAY)
    else:
        gris = imagen.copy()

    # Binarizar
    _, binaria = cv2.threshold(
        gris, 0, 255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    # Asegurar que el trazo sea blanco y el fondo negro
    if np.mean(binaria) > 127:
        binaria = cv2.bitwise_not(binaria)

    # Eliminar ruido
    binaria = eliminar_ruido_digito(binaria)

    # Encontrar los píxeles del número
    puntos = cv2.findNonZero(binaria)

    if puntos is None:
        return np.zeros((1, 784), dtype=np.float32)

    # Recortar el número
    x, y, ancho, alto = cv2.boundingRect(puntos)
    recorte = binaria[y:y+alto, x:x+ancho]

    # Redimensionar manteniendo las proporciones
    escala = 20 / max(ancho, alto)

    nuevo_ancho = max(1, round(ancho * escala))
    nuevo_alto = max(1, round(alto * escala))

    reducido = cv2.resize(
        recorte,
        (nuevo_ancho, nuevo_alto),
        interpolation=cv2.INTER_AREA
    )

    # Centrar en una imagen de 28x28
    resultado = np.zeros((28, 28), dtype=np.uint8)

    x_inicio = (28 - nuevo_ancho) // 2
    y_inicio = (28 - nuevo_alto) // 2

    resultado[
        y_inicio:y_inicio+nuevo_alto,
        x_inicio:x_inicio+nuevo_ancho
    ] = reducido

    # Poner todos los pixeles que no son negros en blanco
    umbral = 10
    resultado = np.where(resultado > umbral, 255, 0).astype(np.uint8)

    return resultado.astype(np.float32).reshape(1, 784) / 255.0

# ------------------------------------------------------------------------
# 2. SEPARACIÓN DE CIFRAS (UTILIDAD AUXILIAR)
# ------------------------------------------------------------------------


def separar_digitos(binaria):

    # Cerrar pequeñas interrupciones en los trazos
    kernel = np.ones((2, 2), np.uint8)

    procesada = cv2.morphologyEx(
        binaria,
        cv2.MORPH_CLOSE,
        kernel
    )

    num, etiquetas, estadisticas, centroides = \
        cv2.connectedComponentsWithStats(procesada)

    digitos = []

    for i in range(1, num):

        x, y, ancho, alto, area = estadisticas[i]

        # Eliminar componentes demasiado pequeños
        if area < 60:
            continue

        if ancho < 8 or alto < 12:
            continue

        if ancho / alto > 2.0:
            continue

        if alto / ancho > 4.0:
            continue

        # Eliminar componentes excesivamente grandes
        if alto > binaria.shape[0] * 0.5:
            continue

        if ancho > binaria.shape[1] * 0.5:
            continue

        recorte = procesada[y:y+alto, x:x+ancho]

        digitos.append({
            'imagen': recorte,
            'posicion': (x, y, ancho, alto)
        })

    digitos.sort(key=lambda d: d['posicion'][0])

    return digitos

def cargar_modelo():
    return joblib.load(RUTA_MODELO)


def reconocer_digitos(digitos, modelo):

    reconocidos = []

    for digito in digitos:

        entrada = preparar_digito(digito['imagen'])

        if entrada is None:
            continue

        prediccion = modelo.predict(entrada)[0]

        reconocidos.append({
            'valor': int(prediccion),
            'posicion': digito['posicion']
        })

    return reconocidos

# ------------------------------------------------------------------------
# 3. AJUSTES DE ORIENTACIÓN Y GROSOR
# ------------------------------------------------------------------------


def _rotar(recorte, angulo):
    """Gira un recorte binario (trazo = 255) 'angulo' grados sin perder los bordes."""
    if angulo == 0:
        return recorte
    h, w = recorte.shape
    diag = int(np.ceil(np.hypot(h, w))) + 4
    lienzo = np.zeros((diag, diag), np.uint8)
    y0, x0 = (diag - h) // 2, (diag - w) // 2
    lienzo[y0:y0 + h, x0:x0 + w] = recorte
    M = cv2.getRotationMatrix2D((diag / 2, diag / 2), angulo, 1.0)
    return cv2.warpAffine(lienzo, M, (diag, diag), flags=cv2.INTER_LINEAR)


def adelgazar(recorte, objetivo=0.11):
    """
    Reduce el trazo de una cifra hasta ~11 % de su tamaño (el de MNIST). Las cifras de las
    fotos son bastante más gruesas y, al reducirlas a 20 px, se empastan y se confunden.
    """
    pts = cv2.findNonZero(recorte)
    if pts is None:
        return recorte
    x, y, w, h = cv2.boundingRect(pts)
    recorte = cv2.copyMakeBorder(recorte[y:y + h, x:x + w], 3, 3, 3, 3, cv2.BORDER_CONSTANT, value=0)
    dt = cv2.distanceTransform(recorte, cv2.DIST_L2, 3)
    valores = dt[dt > 0]
    if valores.size == 0:
        return recorte
    k = int(round(4 * np.median(valores) - objetivo * max(w, h)))
    if k >= 2:
        recorte = cv2.erode(recorte, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k | 1, k | 1)))
    return recorte


ANGULOS = (0, 90, -90, 30, -30, 60, -60, 180)


# ------------------------------------------------------------------------
# 4. CLASIFICACIÓN CON KNN
# ------------------------------------------------------------------------


def reconocer_cifra_con_alternativas(recorte, modelo, angulos=ANGULOS):
    """
    Como reconocer_cifra(), pero devuelve además las lecturas ALTERNATIVAS de la cifra (las
    otras cifras que votan entre los vecinos en el mejor giro y las que ganan en otros giros),
    ordenadas de más a menos probable. Sirven para corregir una cifra cuando la geometría de la
    figura demuestra que la lectura principal es imposible (un 4 leído como 9 en un triángulo).
    Devuelve (valor, confianza, giro, alternativas).
    """
    entradas, usados = [], []
    for angulo in angulos:
        entrada = preparar_digito(adelgazar(_rotar(recorte, angulo)))
        if np.count_nonzero(entrada) >= 5:
            entradas.append(entrada[0])
            usados.append(angulo)
    if not entradas:
        reconocer_cifra_con_alternativas.ultima_fuerza = []
        return None, 0.0, 0, []

    distancias, indices = modelo.kneighbors(np.array(entradas))
    etiquetas = modelo.classes_[np.searchsorted(modelo.classes_, modelo._y[indices])] \
        if modelo._y.dtype != modelo.classes_.dtype else modelo.classes_[modelo._y[indices]]

    mejor, mejor_puntuacion, mejor_fila = (None, 0.0, 0), -9.0, 0
    ganadoras = {}
    for fila, angulo in enumerate(usados):
        valores, cuentas = np.unique(etiquetas[fila], return_counts=True)
        confianza = float(cuentas.max()) / etiquetas.shape[1]
        valor = int(valores[np.argmax(cuentas)])
        puntuacion = 1.0 / (1.0 + float(distancias[fila].mean())) - 0.01 * abs(angulo) / 90.0
        ganadoras[valor] = max(ganadoras.get(valor, -9.0), puntuacion)
        if puntuacion > mejor_puntuacion:
            mejor_puntuacion, mejor, mejor_fila = puntuacion, (valor, confianza, angulo), fila

    valor, confianza, angulo = mejor
    candidatas = {}
    valores, cuentas = np.unique(etiquetas[mejor_fila], return_counts=True)
    for v, c in zip(valores, cuentas):
        candidatas[int(v)] = 10.0 * float(c)                 # votos de los vecinos del mejor giro
    for v, p in ganadoras.items():
        candidatas[v] = max(candidatas.get(v, 0.0), 1.0 + p)  # ganadoras en otros giros
    ordenadas = [(v, f) for v, f in sorted(candidatas.items(), key=lambda t: -t[1]) if v != valor][:3]
    alternativas = [v for v, _ in ordenadas]
    # fuerza de cada alternativa: 10 por cada vecino que la vota (0-50); 1-2 si solo gana en otro giro
    reconocer_cifra_con_alternativas.ultima_fuerza = [f for _, f in ordenadas]
    return valor, confianza, angulo, alternativas


def reconocer_cifra(recorte, modelo, angulos=ANGULOS):
    """Devuelve (valor, confianza, giro). Ver reconocer_cifra_con_alternativas()."""
    valor, confianza, angulo, _ = reconocer_cifra_con_alternativas(recorte, modelo, angulos)
    return valor, confianza, angulo


def reconocer_regiones(regiones, modelo, confianza_minima=0.45, probar_rotaciones=True):
    """Reconoce una única cifra por cada región extraída.

    No intenta separar decimales ni secuencias de varias cifras: cada recorte
    corresponde a una anotación numérica individual del conjunto de datos.
    Con probar_rotaciones=True (por defecto) se prueban varios giros del recorte y se
    adelgaza el trazo; con False se usa el procedimiento original (sin giros).
    """
    resultados = []
    for region in regiones:
        giro = 0
        alternativas, fuerza = [], []
        if probar_rotaciones and hasattr(modelo, "kneighbors"):
            valor, confianza, giro, alternativas = reconocer_cifra_con_alternativas(region["imagen"], modelo)
            fuerza = list(getattr(reconocer_cifra_con_alternativas, "ultima_fuerza", []))
            if valor is not None and confianza < confianza_minima:
                valor = None
        else:
            entrada = preparar_digito(region["imagen"])
            if np.count_nonzero(entrada) < 5:
                valor, confianza = None, 0.0
            elif hasattr(modelo, "predict_proba"):
                probabilidades = modelo.predict_proba(entrada)[0]
                indice = int(np.argmax(probabilidades))
                valor = int(modelo.classes_[indice])
                confianza = float(probabilidades[indice])
                if confianza < confianza_minima:
                    valor = None
            else:
                valor = int(modelo.predict(entrada)[0])
                confianza = 1.0

        resultados.append({
            "numero": valor,
            "digitos": [valor] if valor is not None else [],
            "confianza": float(confianza),
            "giro": int(giro),
            "alternativas": [int(v) for v in alternativas],
            "fuerza_alternativas": [float(f) for f in fuerza],
            "posicion": tuple(map(int, region["posicion"]))
        })
    return resultados

# ------------------------------------------------------------------------
# 5. HERRAMIENTAS DE DIAGNÓSTICO
# ------------------------------------------------------------------------


def visualizar_digitos_preparados(regiones):

    imagenes = []

    for region in regiones:
        digito = preparar_digito(region["imagen"])
        digito = digito.reshape(28, 28)

        # Ampliar para poder observarlo
        digito = cv2.resize(
            digito,
            (280, 280),
            interpolation=cv2.INTER_NEAREST
        )

        imagenes.append(digito)

    resultado = np.hstack(imagenes)

    cv2.imshow("Digitos preparados para KNN", resultado)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

def analizar_prediccion(digito, modelo):
    distancias, indices = modelo.kneighbors(digito)

    etiquetas = modelo._y[indices[0]]

    print("Predicción:", modelo.predict(digito)[0])
    print("Vecinos más cercanos:")

    for etiqueta, distancia in zip(etiquetas, distancias[0]):
        print(f"  Dígito: {etiqueta} | Distancia: {distancia:.3f}")

def eliminar_ruido_digito(imagen, proporcion=0.02):
    import cv2
    import numpy as np

    # Detectar componentes conectados
    cantidad, etiquetas, estadisticas, centroides = (
        cv2.connectedComponentsWithStats(
            imagen,
            connectivity=8
        )
    )

    resultado = np.zeros_like(imagen)

    if cantidad <= 1:
        return resultado

    # Obtener el tamaño del componente más grande
    areas = estadisticas[1:, cv2.CC_STAT_AREA]
    area_maxima = np.max(areas)

    # Conservar los componentes suficientemente grandes
    for i in range(1, cantidad):
        area = estadisticas[i, cv2.CC_STAT_AREA]

        if area >= area_maxima * proporcion:
            resultado[etiquetas == i] = 255

    return resultado

def consultar_vecinos(digito, modelo):
    distancias, indices = modelo.kneighbors(
        digito,
        n_neighbors=10
    )

    etiquetas = modelo._y[indices[0]]

    for i in range(10):
        print(
            f"Vecino {i+1}: "
            f"Clase {etiquetas[i]} | "
            f"Distancia {distancias[0][i]:.4f}"
        )

def visualizar_vecinos(digito, modelo):
    import cv2
    import numpy as np

    distancias, indices = modelo.kneighbors(
        digito,
        n_neighbors=10
    )

    # Obtener las imágenes originales del entrenamiento
    imagenes = modelo._fit_X[indices[0]]

    for i, imagen in enumerate(imagenes):
        imagen = (imagen.reshape(28, 28) * 255).astype(
            np.uint8
        )

        imagen = cv2.resize(
            imagen,
            (280, 280),
            interpolation=cv2.INTER_NEAREST
        )

        cv2.imshow(
            f"Vecino {i+1} - Clase {modelo._y[indices[0][i]]}",
            imagen
        )

    cv2.waitKey(0)
    cv2.destroyAllWindows()

# ------------------------------------------------------------------------
# 6. PREPARACIÓN DE EJEMPLOS DE ENTRENAMIENTO
# ------------------------------------------------------------------------


def preparar_imagen_entrenamiento(imagen):
    """Usa el mismo binarizado y centrado 28x28 que la fase de inferencia."""
    return preparar_digito(imagen)
