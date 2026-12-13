"""Recorta cifras de TUS fotos y las guarda en digitos_personalizados/0..9 para entrenar.

El etiquetado es automático y prudente. De cada foto se sabe qué cifras contiene (columna
'medidas' del CSV). Si es una sola, todos los recortes valen esa cifra; si son pocas (hasta 3),
cada recorte se etiqueta con la cifra esperada a la que más se parece y solo se acepta si
gana con claridad. Se descartan las fotos con demasiados recortes (restos de cuadrícula o de
ruido) y los recortes de tamaño incoherente con el resto.

Cada recorte se endereza (se prueba cada giro y se elige el que más se parece a esa cifra),
se adelgaza igual que se hace al reconocer y se guarda como PNG.

Por defecto solo se usan las fotos con split == "ajuste", para poder evaluar después con las
de "test" sin haberlas visto.

Uso (desde la carpeta del proyecto):
    python entrenamiento/extraer_digitos_propios.py
    python entrenamiento/entrenar_modelo.py
"""
from pathlib import Path
import argparse
import csv
import re
import sys

import cv2
import numpy as np

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))

from pipeline import pipeline  # noqa: E402
from reconocimiento_digitos import (  # noqa: E402
    ANGULOS, _rotar, adelgazar, cargar_modelo, preparar_digito
)


# ------------------------------------------------------------------------
# 1. ETIQUETADO Y SELECCIÓN DE RECORTES
# ------------------------------------------------------------------------


def cifras_esperadas(medidas):
    """Cifras (0-9) que aparecen en el campo medidas, ignorando los nombres de las claves."""
    limpio = re.sub(r"[A-Za-z_]+[0-9]*=", " ", medidas)
    return {int(n) for n in re.findall(r"[0-9]+", limpio) if int(n) <= 9}


# ------------------------------------------------------------------------
# 2. COMPARACIÓN DE ORIENTACIONES
# ------------------------------------------------------------------------


def distancia_a_clase(recorte, X_clase):
    """(distancia mínima, recorte enderezado) probando todos los giros."""
    mejor, mejor_d = None, np.inf
    for angulo in ANGULOS:
        girado = adelgazar(_rotar(recorte, angulo))
        entrada = preparar_digito(girado)
        if np.count_nonzero(entrada) < 5:
            continue
        d = float(np.min(np.linalg.norm(X_clase - entrada, axis=1)))
        if d < mejor_d:
            mejor, mejor_d = girado, d
    return mejor_d, mejor


def recortes_plausibles(regiones):
    """Descarta recortes vacíos o de tamaño incoherente con el resto de la foto."""
    validos = [r for r in regiones if np.count_nonzero(r["imagen"]) >= 50]
    if len(validos) < 1 or len(validos) > 8:
        return []
    lados = np.array([max(r["imagen"].shape) for r in validos], dtype=float)
    mediana = float(np.median(lados))
    return [r for r, l in zip(validos, lados) if 0.6 * mediana <= l <= 1.6 * mediana]


# ------------------------------------------------------------------------
# 3. EJECUCIÓN Y GUARDADO DE RECORTES
# ------------------------------------------------------------------------


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=Path, default=BASE / "datasets" / "Imagenes" / "imagenes_info.csv")
    ap.add_argument("--imagenes", type=Path, default=BASE / "datasets" / "Imagenes")
    ap.add_argument("--split", default="ajuste", help="solo filas con este valor en la columna split")
    ap.add_argument("--salida", type=Path, default=BASE / "entrenamiento" / "digitos_personalizados")
    args = ap.parse_args()

    modelo = cargar_modelo()
    etiquetas_modelo = modelo.classes_[modelo._y] if modelo._y.dtype != modelo.classes_.dtype else modelo._y

    with open(args.csv, encoding="utf-8-sig") as f:
        filas = [r for r in csv.DictReader(f, delimiter=";") if r.get("archivo")]

    guardados = 0
    por_cifra = {}
    X_por_clase = {c: modelo._fit_X[etiquetas_modelo == c] for c in range(10)}
    for fila in filas:
        if args.split and fila.get("split") != args.split:
            continue
        cifras = sorted(cifras_esperadas(fila.get("medidas", "")))
        if not 1 <= len(cifras) <= 3:
            continue
        imagen = cv2.imread(str(args.imagenes / fila["archivo"]))
        if imagen is None:
            continue

        import io, contextlib
        with contextlib.redirect_stdout(io.StringIO()):
            resultado = pipeline(imagen, modelo=modelo, guardar_debug=False)

        regiones = recortes_plausibles(resultado.get("regiones", []))
        if not regiones:
            print(f"{fila['archivo']}: descartada (recortes no fiables)")
            continue

        usados = 0
        for k, region in enumerate(regiones):
            recorte = region["imagen"]
            puntuaciones = sorted(
                (distancia_a_clase(recorte, X_por_clase[c]) + (c,) for c in cifras),
                key=lambda t: t[0]
            )
            mejor_d, imagen_recta, etiqueta = puntuaciones[0]
            if imagen_recta is None:
                continue
            if len(cifras) > 1:
                segunda = puntuaciones[1][0]
                if mejor_d > 0.85 * segunda:          # no gana con claridad: ambiguo
                    continue
            carpeta = args.salida / str(etiqueta)
            carpeta.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(carpeta / f"auto_{Path(fila['archivo']).stem}_{k}.png"), imagen_recta)
            guardados += 1
            usados += 1
            por_cifra[etiqueta] = por_cifra.get(etiqueta, 0) + 1
        print(f"{fila['archivo']}: cifras {cifras}, {len(regiones)} recortes, {usados} guardados")
    print("Por cifra:", dict(sorted(por_cifra.items())))

    print(f"\nRecortes guardados: {guardados} en {args.salida}")


if __name__ == "__main__":
    main()
