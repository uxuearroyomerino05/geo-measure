"""
Figuras geometricas: una clase por figura (y una sola para las compuestas).

Cada clase:
  - se inicializa con los valores dados (los que no se dan se dejan en None),
  - rellena el resto de propiedades con funciones auxiliares (_rellenar),
  - implementa calcular_area() y calcular_perimetro(); calcular() guarda ambos.

Convenciones:
  - Triangulo con base y altura, y trapecio: simetricos por defecto (t = 0.5).
  - Romboide (antes 'paralelogramo'): sin t ni lado oblicuo, perimetro = None (solo area).
  - Compuesta: perimetro EXTERIOR = suma de perimetros - 2 * cada tramo compartido.
    Tramo compartido entre dos valores escritos = el menor de los dos.
"""
import math


# ---------------------------------------------------------------------------
# Funciones auxiliares
# ---------------------------------------------------------------------------
def calc_hipotenusa(c1, c2): return math.hypot(c1, c2)

def calc_cateto(hip, otro): return math.sqrt(hip ** 2 - otro ** 2)

def calc_heron(a, b, c):
    s = (a + b + c) / 2
    v = s * (s - a) * (s - b) * (s - c)
    return math.sqrt(v) if v >= 0 else None

def calc_lado_oblicuo(desplazamiento, altura): return math.hypot(desplazamiento, altura)


# ---------------------------------------------------------------------------
# Clase base
# ---------------------------------------------------------------------------
class Figura:
    def __init__(self):
        self.tipo = 'figura'
        self.estimado = False        # True si algun lado se dedujo (no estaba escrito)
        self.area = None
        self.perimetro = None

    def calcular_area(self): raise NotImplementedError
    def calcular_perimetro(self): raise NotImplementedError

    def calcular(self):
        self.area = self.calcular_area()
        self.perimetro = self.calcular_perimetro()
        return self

    def propiedades(self):
        return {k: v for k, v in vars(self).items() if not k.startswith('_')}

    def __repr__(self):
        return f'{type(self).__name__}({self.propiedades()})'


# ---------------------------------------------------------------------------
# Figuras simples
# ---------------------------------------------------------------------------
class Rectangulo(Figura):
    def __init__(self, ancho, alto):
        super().__init__()
        self.tipo = 'rectangulo'
        self.ancho = ancho
        self.alto = alto
        self.diagonal = calc_hipotenusa(ancho, alto)

    def calcular_area(self): return self.ancho * self.alto
    def calcular_perimetro(self): return 2 * (self.ancho + self.alto)


class Cuadrado(Figura):
    def __init__(self, lado):
        super().__init__()
        self.tipo = 'cuadrado'
        self.lado = lado
        self.diagonal = calc_hipotenusa(lado, lado)

    def calcular_area(self): return self.lado ** 2
    def calcular_perimetro(self): return 4 * self.lado


class Triangulo(Figura):
    """Un unico triangulo con todas las propiedades. Segun los datos dados:
       - cateto1 + cateto2 (o un cateto + hipotenusa) -> triangulo rectangulo
       - base + altura (t = posicion del pie de la altura, 0.5 = en el medio)
       - lado_a + lado_b + lado_c
    """
    def __init__(self, lado_a=None, lado_b=None, lado_c=None, base=None, altura=None,
                 cateto1=None, cateto2=None, hipotenusa=None, t=0.5):
        super().__init__()
        self.tipo = 'triangulo'
        self.lado_a, self.lado_b, self.lado_c = lado_a, lado_b, lado_c
        self.base, self.altura, self.t = base, altura, t
        self.cateto1, self.cateto2, self.hipotenusa = cateto1, cateto2, hipotenusa
        self.lado1 = None            # lados oblicuos deducidos (modo base + altura)
        self.lado2 = None
        self._rellenar()

    def _rellenar(self):
        if self.cateto2 is None and self.cateto1 is not None and self.hipotenusa is not None:
            self.cateto2 = calc_cateto(self.hipotenusa, self.cateto1)
        if self.cateto1 is None and self.cateto2 is not None and self.hipotenusa is not None:
            self.cateto1 = calc_cateto(self.hipotenusa, self.cateto2)
        if self.cateto1 is not None and self.cateto2 is not None:
            self.tipo = 'triangulo_rectangulo'
            self.hipotenusa = calc_hipotenusa(self.cateto1, self.cateto2)
        elif self.base is not None and self.altura is not None:
            self.tipo = 'triangulo_altura'
            self.estimado = True
            self.lado1 = calc_lado_oblicuo(self.t * self.base, self.altura)
            self.lado2 = calc_lado_oblicuo((1 - self.t) * self.base, self.altura)

    def _tres_lados(self):
        return None not in (self.lado_a, self.lado_b, self.lado_c)

    def calcular_area(self):
        if self.cateto1 is not None and self.cateto2 is not None:
            return self.cateto1 * self.cateto2 / 2
        if self.base is not None and self.altura is not None:
            return self.base * self.altura / 2
        if self._tres_lados():
            return calc_heron(self.lado_a, self.lado_b, self.lado_c)
        return None

    def calcular_perimetro(self):
        if self.cateto1 is not None and self.cateto2 is not None:
            return self.cateto1 + self.cateto2 + self.hipotenusa
        if self.base is not None and self.altura is not None:
            return self.base + self.lado1 + self.lado2
        if self._tres_lados():
            return self.lado_a + self.lado_b + self.lado_c
        return None


class Romboide(Figura):
    """
    Romboide: lados opuestos iguales y paralelos, lados contiguos distintos y ángulos no rectos.
    base + altura. Para el perimetro hace falta t (desplazamiento / base) o el lado oblicuo.
    """
    def __init__(self, base, altura, t=None, lado=None):
        super().__init__()
        self.tipo = 'romboide'
        self.estimado = True
        self.base, self.altura, self.t, self.lado = base, altura, t, lado
        self.desplazamiento = None
        self._rellenar()

    def _rellenar(self):
        if self.lado is not None:
            self.desplazamiento = calc_cateto(self.lado, self.altura)
            self.t = self.desplazamiento / self.base
        elif self.t is not None:
            self.desplazamiento = self.t * self.base
            self.lado = calc_lado_oblicuo(self.desplazamiento, self.altura)

    def calcular_area(self): return self.base * self.altura

    def calcular_perimetro(self):
        return None if self.lado is None else 2 * (self.base + self.lado)


Paralelogramo = Romboide      # nombre anterior, por compatibilidad


class Trapecio(Figura):
    def __init__(self, base1, base2, altura, t=0.5):
        super().__init__()
        self.tipo = 'trapecio'
        self.estimado = True
        self.base_mayor, self.base_menor = max(base1, base2), min(base1, base2)
        self.altura, self.t = altura, t                  # t=0.5 isosceles, t=0 rectangulo
        diferencia = self.base_mayor - self.base_menor
        self.lado1 = calc_lado_oblicuo(t * diferencia, altura)
        self.lado2 = calc_lado_oblicuo((1 - t) * diferencia, altura)

    def calcular_area(self): return (self.base_mayor + self.base_menor) * self.altura / 2

    def calcular_perimetro(self):
        return self.base_mayor + self.base_menor + self.lado1 + self.lado2


class Rombo(Figura):
    def __init__(self, diagonal1, diagonal2):            # diagonales completas, de punta a punta
        super().__init__()
        self.tipo = 'rombo'
        self.diagonal1, self.diagonal2 = diagonal1, diagonal2
        self.lado = calc_hipotenusa(diagonal1 / 2, diagonal2 / 2)

    def calcular_area(self): return self.diagonal1 * self.diagonal2 / 2
    def calcular_perimetro(self): return 4 * self.lado


class Circulo(Figura):
    def __init__(self, radio=None, diametro=None):
        super().__init__()
        self.tipo = 'circulo'
        self.radio = radio if radio is not None else diametro / 2
        self.diametro = diametro if diametro is not None else 2 * radio

    def calcular_area(self): return math.pi * self.radio ** 2
    def calcular_perimetro(self): return 2 * math.pi * self.radio


class Semicirculo(Figura):
    def __init__(self, diametro=None, radio=None):
        super().__init__()
        self.tipo = 'semicirculo'
        self.diametro = diametro if diametro is not None else 2 * radio
        self.radio = radio if radio is not None else diametro / 2
        self.arco = math.pi * self.radio

    def calcular_area(self): return math.pi * self.radio ** 2 / 2
    def calcular_perimetro(self): return self.diametro + self.arco     # incluye el diametro


# ---------------------------------------------------------------------------
# Figura compuesta (una sola clase)
# ---------------------------------------------------------------------------
class Compuesta(Figura):
    """
    figuras            lista de figuras (simples) que la forman
    restar             True: las figuras[1:] son huecos y se restan de figuras[0]
                       (el perimetro es el exterior, el de figuras[0])
    lado_coincide      True: las figuras comparten uno o mas tramos
    lados_compartidos  lista de pares (valor escrito en una figura, valor escrito en la otra),
                       uno por cada tramo compartido
    lados_verificados  propiedad calculada: True si en todos los pares los dos valores coinciden
    tramos_compartidos propiedad calculada: longitud de cada tramo (el menor de cada par)
    """
    def __init__(self, figuras, restar=False, lado_coincide=False, lados_compartidos=None):
        super().__init__()
        self.tipo = 'compuesta'
        self.figuras = list(figuras)
        self.restar = restar
        self.lado_coincide = lado_coincide
        self.lados_compartidos = list(lados_compartidos or [])
        self.lados_verificados = None
        self.tramos_compartidos = []
        self._rellenar()

    def _rellenar(self):
        self.estimado = any(f.estimado for f in self.figuras)
        if self.lado_coincide and not self.restar:
            self.lados_verificados = all(a == b for a, b in self.lados_compartidos)
            self.tramos_compartidos = [min(a, b) for a, b in self.lados_compartidos]

    def calcular(self):
        for f in self.figuras:
            f.calcular()
        return super().calcular()

    def calcular_area(self):
        areas = [f.area for f in self.figuras]
        if None in areas:
            return None
        return areas[0] - sum(areas[1:]) if self.restar else sum(areas)

    def calcular_perimetro(self):
        pers = [f.perimetro for f in self.figuras]
        if None in pers:
            return None
        if self.restar:
            return pers[0]
        return sum(pers) - 2 * sum(self.tramos_compartidos)
