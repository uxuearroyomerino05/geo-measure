"""Evalúa el pipeline contra la verdad terreno del CSV de imágenes.

Para cada foto del CSV ejecuta el pipeline y compara:
  - tipo de figura          (los triángulos se agrupan: isósceles, escaleno... = triángulo)
  - área y perímetro        (acierto si el error relativo es <= --tolerancia, 3 % por defecto)

Uso (desde la carpeta del proyecto):
    python evaluar.py                      # todas las fotos del CSV
    python evaluar.py --split test         # solo las de test
    python evaluar.py --nivel A B          # solo figuras simples y con elementos auxiliares
    python evaluar.py --ids F001 F002      # solo esas fotos

Escribe resultados/evaluacion.csv con una fila por foto y muestra un resumen por tipo.
Las figuras compuestas (nivel C) no las calcula todavía el pipeline: aparecen con 0 aciertos.
"""
from collections import Counter
from pathlib import Path
import argparse
import contextlib
import csv
import io
import time

import cv2

from pipeline import pipeline
from reconocimiento_digitos import cargar_modelo

BASE = Path(__file__).resolve().parent


# ------------------------------------------------------------------------
# 1. COMPARACIÓN DE RESULTADOS
# ------------------------------------------------------------------------


def tipo_base(tipo):
    tipo = str(tipo) if tipo is not None else ""
    return "triangulo" if tipo.startswith("triangulo") else tipo


def acierta(calculado, esperado, tolerancia):
    if calculado is None or esperado in ("", None):
        return False
    esperado = float(esperado)
    return abs(float(calculado) - esperado) <= tolerancia * max(abs(esperado), 1e-9)


# ------------------------------------------------------------------------
# 2. EJECUCIÓN DE LA EVALUACIÓN
# ------------------------------------------------------------------------


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=Path, default=BASE / "datasets" / "Imagenes" / "imagenes_info.csv")
    ap.add_argument("--imagenes", type=Path, default=BASE / "datasets" / "Imagenes")
    ap.add_argument("--split", default=None, help="ajuste o test")
    ap.add_argument("--nivel", nargs="*", default=None, help="A, B y/o C")
    ap.add_argument("--ids", nargs="*", default=None)
    ap.add_argument("--tolerancia", type=float, default=0.03)
    ap.add_argument("--salida", type=Path, default=BASE / "resultados" / "evaluacion.csv")
    args = ap.parse_args()

    with open(args.csv, encoding="utf-8-sig") as f:
        filas = [r for r in csv.DictReader(f, delimiter=";") if r.get("archivo")]
    if args.split:
        filas = [r for r in filas if r.get("split") == args.split]
    if args.nivel:
        filas = [r for r in filas if r.get("nivel") in args.nivel]
    if args.ids:
        filas = [r for r in filas if r.get("id") in args.ids]

    modelo = cargar_modelo()
    salida, total = [], Counter()
    aciertos = {"tipo": Counter(), "calculado": Counter(), "area": Counter(), "perimetro": Counter()}

    for n, fila in enumerate(filas, 1):
        tipo_esp = fila["tipo"]
        t0 = time.time()
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                r = pipeline(cv2.imread(str(args.imagenes / fila["archivo"])),
                             modelo=modelo, guardar_debug=False)
            objeto = r["objeto_geometrico"]
            tipo = r["figura"].get("tipo")
            area = None if objeto is None else objeto.area
            perimetro = None if objeto is None else objeto.perimetro
            numeros = [x.get("numero") for x in r["numeros"]]
            error = ""
        except Exception as e:                                   # una foto rota no para el resto
            tipo, area, perimetro, numeros, error = None, None, None, [], repr(e)

        esperado_tipo = "triangulo" if tipo_esp.startswith("triangulo") else tipo_esp
        ok_tipo = tipo_base(tipo) == esperado_tipo
        ok_area = acierta(area, fila["area"], args.tolerancia)
        ok_perim = acierta(perimetro, fila["perimetro"], args.tolerancia) if fila["perimetro"] else None

        total[tipo_esp] += 1
        aciertos["tipo"][tipo_esp] += ok_tipo
        aciertos["calculado"][tipo_esp] += area is not None
        aciertos["area"][tipo_esp] += ok_area
        aciertos["perimetro"][tipo_esp] += bool(ok_perim)
        salida.append({
            "id": fila["id"], "archivo": fila["archivo"], "split": fila.get("split", ""),
            "nivel": fila.get("nivel", ""), "tipo_esperado": tipo_esp, "tipo_detectado": tipo,
            "numeros": numeros, "area_esperada": fila["area"], "area": area,
            "perimetro_esperado": fila["perimetro"], "perimetro": perimetro,
            "tipo_ok": ok_tipo, "area_ok": ok_area, "perimetro_ok": ok_perim, "error": error,
            "segundos": round(time.time() - t0, 1),
        })
        print(f"[{n}/{len(filas)}] {fila['id']} {tipo_esp:<20} -> {str(tipo):<22} area ok: {ok_area}")

    args.salida.parent.mkdir(parents=True, exist_ok=True)
    with open(args.salida, "w", newline="", encoding="utf-8-sig") as f:
        if salida:
            w = csv.DictWriter(f, fieldnames=list(salida[0]), delimiter=";")
            w.writeheader()
            w.writerows(salida)

    print(f"\n{'tipo':<22}{'n':>3}{'tipo ok':>9}{'calculado':>11}{'area ok':>9}{'perim ok':>10}")
    for tipo in sorted(total):
        print(f"{tipo:<22}{total[tipo]:>3}{aciertos['tipo'][tipo]:>9}{aciertos['calculado'][tipo]:>11}"
              f"{aciertos['area'][tipo]:>9}{aciertos['perimetro'][tipo]:>10}")
    print(f"{'TOTAL':<22}{sum(total.values()):>3}{sum(aciertos['tipo'].values()):>9}"
          f"{sum(aciertos['calculado'].values()):>11}{sum(aciertos['area'].values()):>9}"
          f"{sum(aciertos['perimetro'].values()):>10}")
    print(f"\nResultados guardados en {args.salida}")


if __name__ == "__main__":
    main()
