"""Exportación de resultados del pipeline a JSON e imagen."""

import json
from pathlib import Path
import re
import cv2
import numpy as np


# ------------------------------------------------------------------------
# 1. PREPARACIÓN Y SERIALIZACIÓN
# ------------------------------------------------------------------------


def _nombre_detallado(resultados, nombre):
    figura = resultados.get("figura") or {}
    tipo = figura.get("tipo") or "desconocida"
    numeros = [
        str(dato["numero"])
        for dato in resultados.get("numeros", [])
        if dato.get("numero") is not None
    ]
    detalles = [str(tipo)]
    if numeros:
        detalles.append("numeros-" + "-".join(numeros))
    sufijo = "_".join(
        re.sub(r"[^A-Za-z0-9.-]+", "-", detalle).strip("-")
        for detalle in detalles
    )
    return f"{nombre}_{sufijo}"


def _crear_resultado_detallado(resultados):
    figura = resultados.get("figura") or {}
    objeto = resultados.get("objeto_geometrico")
    propiedades = objeto.propiedades() if objeto is not None else {}
    parametros_figura = {
        clave: valor for clave, valor in figura.items() if clave != "tipo"
    }
    numeros = [
        {
            "valor": dato.get("numero"),
            "parametros": {
                clave: valor for clave, valor in dato.items() if clave != "numero"
            }
        }
        for dato in resultados.get("numeros", [])
    ]
    return _serializar({
        "figura": {
            "tipo": figura.get("tipo"),
            "parametros": parametros_figura
        },
        "numeros": numeros,
        "calculos": {
            "parametros": resultados.get("medidas", {}),
            "area": propiedades.get("area"),
            "diametro": propiedades.get(
                "diametro", figura.get("diametro_px")
            )
        }
    })


def _serializar(valor):
    if isinstance(valor, dict):
        return {str(k): _serializar(v) for k, v in valor.items()}
    if isinstance(valor, (list, tuple)):
        return [_serializar(v) for v in valor]
    if isinstance(valor, np.ndarray):
        # Las matrices de imagen se guardan como JPG aparte, no como miles
        # de listas de píxeles dentro del JSON.
        return {"forma": list(valor.shape), "tipo_dato": str(valor.dtype)}
    if isinstance(valor, np.generic):
        return valor.item()
    if hasattr(valor, "propiedades"):
        return _serializar(valor.propiedades())
    if isinstance(valor, (str, int, float, bool)) or valor is None:
        return valor
    return str(valor)


# ------------------------------------------------------------------------
# 2. EXPORTACIÓN DE RESULTADOS
# ------------------------------------------------------------------------


def guardar_resultados(resultados, imagen, nombre="resultado", carpeta="resultados"):
    """Guarda los resultados completos, un resumen y la visualización."""
    destino = Path(carpeta)
    destino.mkdir(parents=True, exist_ok=True)

    datos = _serializar(resultados)
    nombre = _nombre_detallado(resultados, nombre)
    ruta_json = destino / f"{nombre}.json"
    ruta_json_detalle = destino / f"{nombre}_detalle.json"
    ruta_imagen = destino / f"{nombre}.jpg"

    with ruta_json.open("w", encoding="utf-8") as archivo:
        json.dump(datos, archivo, indent=4, ensure_ascii=False, allow_nan=False)

    with ruta_json_detalle.open("w", encoding="utf-8") as archivo:
        json.dump(
            _crear_resultado_detallado(resultados),
            archivo, indent=4, ensure_ascii=False, allow_nan=False
        )

    if imagen is not None:
        if not cv2.imwrite(str(ruta_imagen), imagen):
            raise IOError(f"No se pudo guardar la imagen: {ruta_imagen}")

    return {
        "json": str(ruta_json),
        "json_detalle": str(ruta_json_detalle),
        "imagen": str(ruta_imagen)
    }
