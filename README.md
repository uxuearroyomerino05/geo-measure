# GeoMeasure — Hand-Drawn Geometric Figure Recognition and Measurement

[English](#english) | [Español](#español)

---

# English

## 1. Description

GeoMeasure is a university project developed for the **Computer Vision Fundamentals** course. It processes photographs of hand-drawn geometric figures to recognize their shapes, identify the numbers indicating their measurements, and associate them with the corresponding sides or elements.

Based on this information, the system reconstructs the figures and calculates their area and perimeter whenever sufficient measurements are available.

It recognizes simple figures, figures with auxiliary elements, and compositions made up of several figures.

## 2. Technologies

- **Python:** programming language.
- **OpenCV:** image processing and analysis.
- **NumPy:** numerical operations and matrix handling.
- **scikit-learn:** training and use of the KNN classifier.
- **SciPy:** loading the MNIST dataset.
- **Joblib:** saving and loading the trained model.

## 3. Installation and execution

Python and the dependencies listed in `requirements.txt` are required.

From the project's root directory, run:

```bash
pip install -r requirements.txt
```

To process an image:

```bash
python main.py
```

By default, the following image is processed:

```text
datasets/Imagenes/IMG_20261024_190809.jpg
```

Another image can also be specified:

```bash
python main.py datasets/Imagenes/IMG_20261025_172804.jpg
```

Additional options:

```bash
python main.py path/to/image.jpg --nombre prueba
python main.py path/to/image.jpg --sin-debug
```

- `--nombre`: base name for the generated files.
- `--sin-debug`: prevents intermediate processing images from being saved.

The trained KNN model is automatically loaded from `entrenamiento/modelo_digitos.joblib`.

## 4. Model training

The model is trained using the `entrenamiento/entrenar_modelo.py` script and the MNIST dataset included in `datasets/MNIST/`.

To train it again:

```bash
python entrenamiento/entrenar_modelo.py
```

Training uses 60,000 MNIST images, adds 12,000 rotated examples by default, and evaluates the model using the official 10,000-image test set.

Custom handwritten digits can also be included. To do so, save images containing a single digit in the folder corresponding to its label:

```text
entrenamiento/digitos_personalizados/
    0/
    1/
    2/
    ...
    9/
```

PNG, JPG, JPEG, BMP, TIFF, and WEBP images are supported. There is no need to resize or binarize them manually.

Training generates the following files:

- `entrenamiento/modelo_digitos.joblib`: trained KNN model.
- `entrenamiento/metricas_entrenamiento.json`: training metrics and configuration.

## 5. Project structure

- `main.py`: program entry point.
- `pipeline.py`: coordinates the different processing stages.
- `procesamiento_imagen.py`: image preprocessing and binarization.
- `agrupamiento_componentes.py`: component grouping and separation.
- `reconocimiento_digitos.py`: digit recognition using KNN.
- `reconocimiento_figuras.py`: geometric figure identification and reconstruction.
- `asociacion.py`: association of numbers and measurements with figure elements.
- `figuras.py`: geometric classes and properties.
- `compuestas.py`: handling of composite figures.
- `calculos.py`: geometric operations and calculations.
- `guardar_resultados.py`: saving results.
- `evaluar.py`: system evaluation by comparing results with expected values.
- `entrenamiento/`: model, metrics, and training scripts.
- `datasets/`: datasets and photographs used.
- `resultados/`: execution and evaluation results.

## 6. Results

When an image is processed, the system generates:

- A JSON file containing the recognized figure, detected numbers, measurements, and available calculations.
- An image showing the recognition result and detected annotations.
- Intermediate debugging images, unless `--sin-debug` is used.

The evaluation results included in the project are located in `resultados/`, both for the complete set of 78 photographs and for the 50-photograph test set.

## 7. Evaluation

The system can be evaluated automatically using `evaluar.py`, which compares the program's output with the expected values defined in `datasets/Imagenes/imagenes_info.csv`.

To evaluate all 78 photographs:

```bash
python evaluar.py --salida resultados/evaluacion_todas.csv
```

To evaluate only the 50 photographs in the test set:

```bash
python evaluar.py --split test --salida resultados/evaluacion_test.csv
```

The evaluation checks:

- **Classification:** whether the detected figure type matches the expected one. The different triangle classes are grouped as triangles.
- **Area:** a calculation is considered correct when the relative error is 3% or less.
- **Perimeter:** the same 3% tolerance criterion is used.

At the end, a summary of the results by figure type is displayed, and a CSV file containing the individual result for each photograph is generated.

The script also allows the tolerance to be changed or specific levels and identifiers to be selected through its arguments.

## 8. Limitations

Recognition depends on photograph quality, lighting, stroke thickness, and the separation between numbers and lines.

There are also difficulties with some auxiliary lines, digits close to figures, and certain geometric compositions. Perspective correction is not generalized to all photographs.

When the recognized measurements are insufficient or inconsistent, the system may be unable to calculate the area or perimeter.

---

# Español

## 1. Descripción

**GeoMeasure** es un proyecto universitario realizado para la asignatura **Fundamentos de la Visión por Computador**. El proyecto procesa fotografías de figuras geométricas dibujadas a mano para reconocer sus formas, identificar los números que indican sus medidas y asociarlos a los lados o elementos correspondientes.

A partir de esta información, el sistema reconstruye las figuras y calcula su área y perímetro cuando dispone de medidas suficientes.

Se reconocen figuras simples, figuras con elementos auxiliares y composiciones de varias figuras.

## 2. Tecnologías utilizadas

- **Python:** lenguaje de programación.
- **OpenCV:** procesamiento y análisis de imágenes.
- **NumPy:** operaciones numéricas y tratamiento de matrices.
- **scikit-learn:** entrenamiento y utilización del clasificador KNN.
- **SciPy:** lectura del conjunto de datos MNIST.
- **Joblib:** almacenamiento y carga del modelo entrenado.

## 3. Instalación y ejecución

Se necesita Python y las dependencias indicadas en `requirements.txt`.

Desde la carpeta principal del proyecto, ejecutar:

```bash
pip install -r requirements.txt
```

Para procesar una imagen:

```bash
python main.py
```

Por defecto, se procesa:

```text
datasets/Imagenes/IMG_20261024_190809.jpg
```

También se puede indicar otra imagen:

```bash
python main.py datasets/Imagenes/IMG_20261025_172804.jpg
```

Opciones adicionales:

```bash
python main.py ruta/imagen.jpg --nombre prueba
python main.py ruta/imagen.jpg --sin-debug
```

- `--nombre`: nombre base de los archivos generados.
- `--sin-debug`: evita guardar las imágenes intermedias del procesamiento.

El modelo KNN entrenado se carga automáticamente desde `entrenamiento/modelo_digitos.joblib`.

## 4. Entrenamiento del modelo

El modelo se entrena mediante el script `entrenamiento/entrenar_modelo.py`, utilizando el conjunto de datos MNIST incluido en `datasets/MNIST/`.

Para volver a entrenarlo:

```bash
python entrenamiento/entrenar_modelo.py
```

El entrenamiento utiliza 60.000 imágenes de MNIST, añade por defecto 12.000 ejemplos con rotaciones y evalúa el modelo con las 10.000 imágenes oficiales de test.

También permite incorporar cifras personalizadas. Para ello, deben guardarse imágenes de una sola cifra en la carpeta correspondiente a su etiqueta:

```text
entrenamiento/digitos_personalizados/
    0/
    1/
    2/
    ...
    9/
```

Se admiten imágenes PNG, JPG, JPEG, BMP, TIFF y WEBP. No es necesario redimensionarlas ni binarizarlas manualmente.

El entrenamiento genera los siguientes archivos:

- `entrenamiento/modelo_digitos.joblib`: modelo KNN entrenado.
- `entrenamiento/metricas_entrenamiento.json`: métricas y configuración del entrenamiento.

## 5. Estructura del proyecto

- `main.py`: punto de entrada del programa.
- `pipeline.py`: coordina las distintas fases del procesamiento.
- `procesamiento_imagen.py`: preprocesamiento y binarización.
- `agrupamiento_componentes.py`: agrupamiento y separación de componentes.
- `reconocimiento_digitos.py`: reconocimiento de números mediante KNN.
- `reconocimiento_figuras.py`: identificación y reconstrucción geométrica.
- `asociacion.py`: asociación de números y medidas a los elementos de las figuras.
- `figuras.py`: clases y propiedades geométricas.
- `compuestas.py`: tratamiento de figuras compuestas.
- `calculos.py`: operaciones y cálculos geométricos.
- `guardar_resultados.py`: almacenamiento de resultados.
- `evaluar.py`: evaluación del sistema mediante comparación con los valores esperados.
- `entrenamiento/`: modelo, métricas y scripts relacionados con el entrenamiento.
- `datasets/`: conjuntos de datos y fotografías utilizadas.
- `resultados/`: resultados de ejecución y evaluación.

## 6. Resultados

Al procesar una imagen se generan:

- Un archivo JSON con la figura reconocida, los números, las medidas y los cálculos disponibles.
- Una imagen con el resultado del reconocimiento y las anotaciones detectadas.
- Imágenes intermedias de depuración, salvo que se utilice `--sin-debug`.

Los resultados de evaluación incluidos en el proyecto se encuentran en `resultados/`, tanto para el conjunto completo de 78 fotografías como para el conjunto de test de 50 fotografías.

## 7. Evaluación

El sistema puede evaluarse automáticamente mediante `evaluar.py`, que compara los resultados obtenidos por el programa con los valores esperados definidos en `datasets/Imagenes/imagenes_info.csv`.

Para evaluar las 78 fotografías:

```bash
python evaluar.py --salida resultados/evaluacion_todas.csv
```

Para evaluar únicamente las 50 fotografías del conjunto de test:

```bash
python evaluar.py --split test --salida resultados/evaluacion_test.csv
```

La evaluación comprueba:

- **Clasificación:** si el tipo de figura detectado coincide con el esperado. Las distintas clases de triángulos se agrupan como triángulos.
- **Área:** se considera correcto el cálculo cuando el error relativo es igual o inferior al 3 %.
- **Perímetro:** se utiliza el mismo criterio de tolerancia del 3 %.

Al finalizar, se muestra un resumen de los resultados por tipo de figura y se genera un archivo CSV con el resultado individual de cada fotografía.

El script también permite modificar la tolerancia o seleccionar determinados niveles e identificadores mediante sus argumentos.

## 8. Limitaciones

El reconocimiento depende de la calidad de las fotografías, la iluminación, el grosor de los trazos y la separación entre números y líneas.

También existen dificultades con algunas líneas auxiliares, cifras próximas a las figuras y determinadas composiciones geométricas. La corrección de perspectiva no se generaliza a todas las fotografías.

Cuando las medidas reconocidas no son suficientes o coherentes, el sistema puede no calcular el área o el perímetro.
