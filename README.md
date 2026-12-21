# Tinta · Lectura óptica de etiquetas

Prototipo de apoyo a la transcripción de inventarios (línea D, comercio). Reconoce **códigos numéricos de una línea con cifras separadas**, no letras ni códigos de barras. La mesa de lectura admite dibujo, imágenes locales y diez ejemplos reales. Las imágenes no salen del navegador.

## Abrir la demostración

En Windows con Python instalado, abre **Abrir Tinta.cmd**. Alternativa multiplataforma:

```sh
python -m http.server 8765 --bind 127.0.0.1 --directory web
```

Visita http://127.0.0.1:8765. No hacen falta claves, conexión externa ni entrenamiento para la demo: TensorFlow.js y los pesos están incluidos. Para fotos, recorta la fila de cifras oscuras sobre fondo blanco y evita sombras. El lector siempre elige entre diez clases; su puntuación no garantiza que la entrada sea un número.

## Datos y arquitectura

[UCI Optical Recognition of Handwritten Digits](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits), E. Alpaydin y C. Kaynak, DOI 10.24432/C50P49. Imágenes reales reducidas a 64 densidades de tinta de 0 a 16. Las particiones oficiales separan escritores: 3823 registros de desarrollo y 1797 de prueba. No se inventan píxeles ni etiquetas ausentes: una fila inválida se rechaza. Los datos no contienen fechas.

```mermaid
flowchart LR
 U[UCI train y test] --> I[HTTP concurrente con reintentos]
 I --> V[Contrato Pydantic]
 V --> P[Pandas y NumPy → Parquet]
 P --> M[PyTorch: MLP 64 → 96 → 48 → 10]
 M --> C[Checkpoint por pérdida de validación]
 C --> W[Pesos densos transpuestos]
 W --> J[TensorFlow.js local]
 D[Dibujo o foto] --> N[Detección de trazos conectados y normalización por cifra] --> J
 J --> R[Clase y diez probabilidades]
```

## Reproducir el proyecto

Desde la raíz, con Conda instalado:

```sh
conda env create -f environment.yml
conda activate ia_proyecto_final
python diagnostico.py > diagnostico.json
python -m src.ingesta.cliente_api
python -m src.procesamiento.etl_pipeline
python -m src.modelos.entrenamiento
python -m pytest --cov=src --cov-report=term-missing --cov-fail-under=85
python -m mypy src --ignore-missing-imports
```

Sin Conda: crea un entorno virtual Python 3.12 e instala las dependencias con `python -m pip install -r requirements.txt`. No se requieren variables de entorno. La descarga sí necesita acceso a UCI. La suite usa diez registros reales pequeños incluidos en el repositorio y no requiere red.

## Evaluación y defensa

Se reserva el 15 % del entrenamiento para validación con semilla fija. AdamW y dropout reducen el sobreajuste; se conserva el mínimo de pérdida de validación, no la última época. La interfaz compara las dos curvas: si la pérdida de entrenamiento baja pero la validación empeora, seguir entrenando no mejora la generalización. La partición oficial de prueba no selecciona los pesos. La precisión mostrada corresponde a UCI, **no** a fotos de etiquetas comerciales; validar ese uso exige medir con imágenes reales de la tienda.

Para la defensa: muestra la descarga y validación, compara una muestra conocida con un dibujo propio, interpreta las barras, explica la selección de época y ejecuta la suite con cobertura. La inferencia replica las tres capas con las matrices del checkpoint, ReLU entre capas y softmax al final. Los tensores temporales se liberan con tf.tidy y los pesos al cerrar la página.

## Variante ajustada con fotos

**Fuente de las imágenes:** Mauro José Pacchiotti (2023). [Handwritten Numbers (HN), versión 1](https://data.mendeley.com/datasets/b9v9x5pk96/1). Mendeley Data, DOI: [10.17632/b9v9x5pk96.1](https://doi.org/10.17632/b9v9x5pk96.1). Licencia: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

En la mesa de lectura elige «Ajustado con fotos». Para reproducirla, extrae el RAR en data/handwritten_numbers_v1 y, después de entrenar el modelo UCI, ejecuta:

    python -m src.modelos.entrenar_fotos

El CSV contiene las transcripciones por orden de identificador. Se separan archivos antes de recortar cifras; las copias byte a byte comparten partición. No se conoce la identidad de los escritores. Se omiten del ajuste las filas cuya segmentación no coincide en longitud con la etiqueta, pero se contabilizan como errores en la prueba de código completo. Las correcciones del navegador son independientes para cada variante.


**Lectura de fotos actualizada.** En el navegador se agrupan los píxeles conectados, se filtran motas y se buscan estrechamientos en trazos anchos para separar cifras unidas. Si falla, pulsa «Marcar separaciones» y toca entre cada par de cifras de la foto. «Volver a automático» descarta las marcas. El 66,1 % corresponde al experimento original, no a una nueva evaluación de este separador.
