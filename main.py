"""Punto de entrada: python main.py [ruta_imagen]."""

import argparse

try:
    from .pipeline import procesar_archivo, BASE
except ImportError:
    from pipeline import procesar_archivo, BASE


def main():
    parser = argparse.ArgumentParser(
        description="Reconocimiento de figuras geométricas y sus medidas."
    )

    # Cuadrado: IMG_20261024_190809.jpg
    # Cuadrado girado con cuadricula: IMG_20261024_194301.jpg
    # Rectangulo girado: IMG_20261024_190845.jpg 
    # Rombo: IMG_20261024_190912.jpg
    # Circulo: IMG_20261025_173931.jpg
    # Medio Circulo: IMG_20261025_172804.jpg, IMG_20261025_174219.jpg, IMG_20261024_194110.jpg
    # Romboide mal clasificado: IMG_20261024_190842.jpg, IMG_20261024_194052.jpg, IMG_20261024_194126.jpg
    # Romboide mal reconocido: IMG_20261024_194328.jpg, IMG_20261024_194248.jpg, IMG_20261024_191054.jpg

    parser.add_argument(
        "imagen", nargs="?",
        default=str(BASE / "datasets" / "Imagenes" / "IMG_20261024_190809.jpg"),
        help="Ruta de la imagen que se desea analizar."
    )
    parser.add_argument(
        "--nombre", default=None,
        help="Nombre base de los archivos de salida."
    )
    parser.add_argument(
        "--sin-debug", action="store_true",
        help="No guardar las imágenes intermedias de depuración."
    )
    args = parser.parse_args()

    resultados = procesar_archivo(
        args.imagen,
        nombre_salida=args.nombre,
        guardar=True,
        guardar_debug=not args.sin_debug
    )

    print("\n--- RESULTADO FINAL ---")
    print("Figura:", resultados["figura"].get("tipo"))
    print("Números reconocidos:")
    for numero in resultados["numeros"]:
        print(
            f"  {numero.get('numero')} | "
            f"confianza={numero.get('confianza', 0):.2%} | "
            f"posición={numero.get('posicion')}"
        )
    print("Medidas utilizadas:", resultados["medidas"])
    print("Parámetros de agrupamiento:", resultados.get("parametros_agrupamiento", {}))
    if resultados["objeto_geometrico"] is not None:
        print("Cálculos:", resultados["objeto_geometrico"].propiedades())
    else:
        print("Cálculos: no disponibles con las medidas reconocidas.")
    for aviso in resultados["avisos"]:
        print("Aviso:", aviso)
    print("Archivos:", resultados.get("archivos"))


if __name__ == "__main__":
    main()
