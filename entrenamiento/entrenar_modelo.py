"""Entrena el KNN con MNIST local y, opcionalmente, cifras propias.

Estructura de ejemplos personalizados:
    entrenamiento/digitos_personalizados/0/*.png
    entrenamiento/digitos_personalizados/1/*.png
    ...
    entrenamiento/digitos_personalizados/9/*.png

Cada archivo debe contener una sola cifra. Puede ser una fotografía recortada;
no hace falta redimensionarla ni binarizarla manualmente.
"""

from pathlib import Path
import argparse
import json
import sys

import cv2
import joblib
import numpy as np
from scipy.io import arff
from sklearn.metrics import accuracy_score, classification_report
from sklearn.neighbors import KNeighborsClassifier

BASE = Path(__file__).resolve().parents[1]
RUTA_MNIST = BASE / "datasets" / "MNIST" / "mnist_784.arff"
RUTA_MODELO = Path(__file__).resolve().parent / "modelo_digitos.joblib"
RUTA_METRICAS = Path(__file__).resolve().parent / "metricas_entrenamiento.json"
RUTA_PERSONALIZADOS = Path(__file__).resolve().parent / "digitos_personalizados"
sys.path.insert(0, str(BASE))
from reconocimiento_digitos import preparar_imagen_entrenamiento  # noqa: E402


ANGULOS_AUMENTO = (-90, -45, -25, -12, 12, 25, 45, 90)


# ------------------------------------------------------------------------
# 1. CARGA Y NORMALIZACIÓN DE MNIST
# ------------------------------------------------------------------------


def cargar_mnist(ruta=RUTA_MNIST):
    """Carga el ARFF local; no descarga nada de Internet."""
    if not ruta.exists():
        raise FileNotFoundError(f"No se encuentra el dataset MNIST: {ruta}")

    print(f"Leyendo MNIST local: {ruta}")
    datos, _ = arff.loadarff(str(ruta))
    nombres = list(datos.dtype.names)
    nombre_clase = "class" if "class" in nombres else nombres[-1]
    nombres_pixeles = [n for n in nombres if n != nombre_clase]
    if len(nombres_pixeles) != 784:
        raise ValueError(
            f"Se esperaban 784 píxeles por imagen y se han encontrado {len(nombres_pixeles)}."
        )

    X = np.column_stack([datos[n] for n in nombres_pixeles]).astype(np.uint8)
    etiquetas = datos[nombre_clase]
    y = np.asarray([
        int(v.decode("ascii") if isinstance(v, (bytes, bytearray)) else v)
        for v in etiquetas
    ], dtype=np.int64)
    return X.reshape(-1, 28, 28), y


def normalizar_mnist(imagenes):
    """Normaliza MNIST con la misma función que se usa al reconocer fotografías."""
    resultado = np.empty((len(imagenes), 784), dtype=np.float32)
    for i, imagen in enumerate(imagenes):
        resultado[i] = preparar_imagen_entrenamiento(imagen)[0]
        if (i + 1) % 10000 == 0:
            print(f"  Normalizadas {i + 1}/{len(imagenes)} imágenes")
    return resultado


# ------------------------------------------------------------------------
# 2. AUMENTO DE DATOS
# ------------------------------------------------------------------------


def transformar_rotacion(imagen, angulo, dx=0, dy=0):
    matriz = cv2.getRotationMatrix2D((13.5, 13.5), float(angulo), 1.0)
    matriz[0, 2] += dx
    matriz[1, 2] += dy
    return cv2.warpAffine(
        imagen, matriz, (28, 28),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0
    )


def aumentar_mnist(X, y, cantidad, semilla=42):
    """Añade rotaciones pequeñas, medias y de 45/90 grados, sin 180 grados."""
    if cantidad <= 0:
        return np.empty((0, 784), np.float32), np.empty((0,), np.int64)
    rng = np.random.default_rng(semilla)
    indices = rng.choice(len(X), size=min(cantidad, len(X)), replace=False)
    aumentadas = np.empty((len(indices), 784), dtype=np.float32)
    for j, indice in enumerate(indices):
        imagen = (X[indice].reshape(28, 28) * 255).astype(np.uint8)
        angulo = float(rng.choice(ANGULOS_AUMENTO))
        dx, dy = rng.integers(-2, 3, size=2)
        transformada = transformar_rotacion(imagen, angulo, int(dx), int(dy))
        aumentadas[j] = preparar_imagen_entrenamiento(transformada)[0]
    return aumentadas, y[indices].copy()


# ------------------------------------------------------------------------
# 3. CARGA DE CIFRAS PROPIAS
# ------------------------------------------------------------------------


def cargar_personalizados(carpeta=RUTA_PERSONALIZADOS):
    """Carga recortes etiquetados por subcarpeta 0..9."""
    imagenes, etiquetas, archivos = [], [], []
    if not carpeta.exists():
        return np.empty((0, 784), np.float32), np.empty((0,), np.int64), archivos

    extensiones = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
    for etiqueta in range(10):
        directorio = carpeta / str(etiqueta)
        if not directorio.exists():
            continue
        for ruta in sorted(directorio.iterdir()):
            if ruta.suffix.lower() not in extensiones:
                continue
            imagen = cv2.imread(str(ruta), cv2.IMREAD_UNCHANGED)
            if imagen is None:
                print(f"  Aviso: no se pudo leer {ruta.name}")
                continue
            entrada = preparar_imagen_entrenamiento(imagen)
            if np.count_nonzero(entrada) < 5:
                print(f"  Aviso: recorte vacío o ilegible: {ruta.name}")
                continue
            imagenes.append(entrada[0])
            etiquetas.append(etiqueta)
            archivos.append(str(ruta.relative_to(carpeta)))

    if not imagenes:
        return np.empty((0, 784), np.float32), np.empty((0,), np.int64), archivos
    return np.asarray(imagenes, np.float32), np.asarray(etiquetas, np.int64), archivos


def aumentar_personalizados(X, y, variantes=4, semilla=123):
    """Genera variantes moderadas de cada recorte para evitar memorizarlo literal."""
    if len(X) == 0 or variantes <= 0:
        return np.empty((0, 784), np.float32), np.empty((0,), np.int64)
    rng = np.random.default_rng(semilla)
    nuevas, etiquetas = [], []
    for imagen, etiqueta in zip(X, y):
        base = (imagen.reshape(28, 28) * 255).astype(np.uint8)
        for _ in range(variantes):
            angulo = float(rng.uniform(-12, 12))
            dx, dy = rng.integers(-2, 3, size=2)
            transformada = transformar_rotacion(base, angulo, int(dx), int(dy))
            nuevas.append(preparar_imagen_entrenamiento(transformada)[0])
            etiquetas.append(etiqueta)
    return np.asarray(nuevas, np.float32), np.asarray(etiquetas, np.int64)


# ------------------------------------------------------------------------
# 4. ENTRENAMIENTO Y EVALUACIÓN
# ------------------------------------------------------------------------


def entrenar_modelo(cantidad_rotadas=12000, carpeta_personalizados=RUTA_PERSONALIZADOS,
                    vecinos=5):
    imagenes, etiquetas = cargar_mnist()
    if len(imagenes) < 61000:
        raise ValueError(
            f"MNIST debería contener 70.000 imágenes; se han encontrado {len(imagenes)}."
        )

    # El ARFF de MNIST conserva el orden oficial: 60.000 train y 10.000 test.
    X_train = normalizar_mnist(imagenes[:60000])
    y_train = etiquetas[:60000]
    X_test = normalizar_mnist(imagenes[60000:])
    y_test = etiquetas[60000:]

    print("Generando ejemplos MNIST rotados...")
    X_rotadas, y_rotadas = aumentar_mnist(
        X_train, y_train, cantidad_rotadas
    )

    print(f"Buscando recortes personalizados en: {carpeta_personalizados}")
    X_propios, y_propios, archivos_propios = cargar_personalizados(
        Path(carpeta_personalizados)
    )
    X_propios_aug, y_propios_aug = aumentar_personalizados(X_propios, y_propios)

    X_final = np.concatenate([X_train, X_rotadas, X_propios, X_propios_aug]).astype(np.float32)
    y_final = np.concatenate([y_train, y_rotadas, y_propios, y_propios_aug]).astype(np.int64)

    print(f"MNIST entrenamiento: {len(X_train)}")
    print(f"Variantes rotadas: {len(X_rotadas)}")
    print(f"Recortes propios: {len(X_propios)}")
    print(f"Variantes de recortes propios: {len(X_propios_aug)}")
    print(f"Total de muestras: {len(X_final)}")

    modelo = KNeighborsClassifier(
        n_neighbors=vecinos,
        weights="distance",
        metric="euclidean",
        algorithm="brute",
        n_jobs=-1
    )
    print("Entrenando KNN...")
    modelo.fit(X_final, y_final)

    print("Evaluando con las 10.000 imágenes oficiales de test...")
    predicciones = modelo.predict(X_test)
    accuracy = float(accuracy_score(y_test, predicciones))
    print(f"Exactitud MNIST test: {accuracy:.4f}")
    print(classification_report(y_test, predicciones, digits=4))

    RUTA_MODELO.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(modelo, RUTA_MODELO, compress=1)
    metricas = {
        "modelo": "KNeighborsClassifier",
        "n_neighbors": vecinos,
        "weights": "distance",
        "mnist_local": str(RUTA_MNIST.relative_to(BASE)),
        "muestras_mnist_entrenamiento": int(len(X_train)),
        "muestras_rotadas": int(len(X_rotadas)),
        "muestras_personalizadas": int(len(X_propios)),
        "variantes_personalizadas": int(len(X_propios_aug)),
        "exactitud_mnist_test": accuracy,
        "rotaciones_grados": list(ANGULOS_AUMENTO),
        "archivos_personalizados": archivos_propios
    }
    RUTA_METRICAS.write_text(
        json.dumps(metricas, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Modelo guardado en: {RUTA_MODELO}")
    print(f"Métricas guardadas en: {RUTA_METRICAS}")
    return modelo, metricas


# ------------------------------------------------------------------------
# 5. EJECUCIÓN DESDE CONSOLA
# ------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(description="Entrena el KNN de dígitos con MNIST local.")
    parser.add_argument("--rotadas", type=int, default=12000,
                        help="Número de muestras MNIST aumentadas con rotaciones (0 desactiva).")
    parser.add_argument("--personalizados", type=Path, default=RUTA_PERSONALIZADOS,
                        help="Carpeta con subcarpetas 0..9 y recortes propios.")
    parser.add_argument("--vecinos", type=int, default=5,
                        help="Número de vecinos del KNN.")
    args = parser.parse_args()
    entrenar_modelo(args.rotadas, args.personalizados, args.vecinos)


if __name__ == "__main__":
    main()
