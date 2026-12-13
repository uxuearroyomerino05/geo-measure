"""Construcción de los objetos geométricos a partir de medidas reconocidas."""

try:
    from .figuras import (
        Rectangulo, Cuadrado, Triangulo, Romboide, Trapecio,
        Rombo, Circulo, Semicirculo, Compuesta
    )
except ImportError:
    from figuras import (
        Rectangulo, Cuadrado, Triangulo, Romboide, Trapecio,
        Rombo, Circulo, Semicirculo, Compuesta
    )


def crear_figura(tipo, medidas):
    """Crea y calcula una figura. Las claves de medidas dependen del tipo."""
    tipo = str(tipo).lower()

    if tipo in ("rectangulo", "rectangle"):
        figura = Rectangulo(medidas["ancho"], medidas["alto"])
    elif tipo == "cuadrado":
        figura = Cuadrado(medidas["lado"])
    elif tipo.startswith("triangulo"):
        if all(k in medidas for k in ("lado_a", "lado_b", "lado_c")):
            figura = Triangulo(
                lado_a=medidas["lado_a"],
                lado_b=medidas["lado_b"],
                lado_c=medidas["lado_c"]
            )
        elif "cateto1" in medidas and "cateto2" in medidas:
            figura = Triangulo(
                cateto1=medidas["cateto1"],
                cateto2=medidas["cateto2"]
            )
        elif "base" in medidas and "altura" in medidas:
            figura = Triangulo(
                base=medidas["base"],
                altura=medidas["altura"],
                t=medidas.get("t", 0.5)
            )
        else:
            raise ValueError("El triángulo necesita tres lados, dos catetos o base y altura.")
    elif tipo in ("romboide", "paralelogramo"):
        figura = Romboide(
            medidas["base"], medidas["altura"],
            t=medidas.get("t"), lado=medidas.get("lado")
        )
    elif tipo == "trapecio":
        figura = Trapecio(
            medidas["base1"], medidas["base2"], medidas["altura"],
            t=medidas.get("t", 0.5)
        )
    elif tipo == "rombo":
        figura = Rombo(medidas["diagonal1"], medidas["diagonal2"])
    elif tipo == "circulo":
        figura = Circulo(radio=medidas.get("radio"), diametro=medidas.get("diametro"))
    elif tipo == "semicirculo":
        figura = Semicirculo(radio=medidas.get("radio"), diametro=medidas.get("diametro"))
    else:
        raise ValueError(f"Figura no reconocida o todavía no calculable: {tipo}")

    return figura.calcular()
