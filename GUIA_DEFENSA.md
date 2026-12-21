# Tinta · Guía de estudio y defensa

La idea clave para tu defensa es esta: **Tinta aprende en Python, pero reconoce los números en el navegador**. Durante el entrenamiento ve miles de dígitos cuya respuesta correcta ya conoce. Cuando tú dibujas un número, ya no necesita esa respuesta: aplica lo aprendido y calcula qué dígito encaja mejor con tu trazo.

## 1. Qué problema resuelve y qué no

El reconocimiento de dígitos de inventario es una propuesta propia dentro del ámbito del comercio (línea D), no un ejemplo literal del enunciado.

Tinta es un **clasificador de imágenes**. Separa los trazos conectados de una fila numérica y, para cada cifra, elige una de diez clases: `0, 1, 2, …, 9`. Su aplicación propuesta es ayudar a una persona a transcribir cifras de inventario.

Una forma rigurosa de presentarlo sería: *«He desarrollado un prototipo que transcribe códigos numéricos clasificando cada cifra por separado. Lo he evaluado con escritura manuscrita real de UCI y propongo aplicarlo a etiquetas de inventario»*. No digas que lee etiquetas completas ni que alcanza un 96 % en una tienda: ninguna de esas dos cosas se ha demostrado.

## 2. De dónde salen los datos y cómo se preparan

El proyecto usa **UCI Optical Recognition of Handwritten Digits**. Cada registro contiene 64 valores y una etiqueta. Los 64 valores forman una cuadrícula de **8 × 8**: cada celda mide cuánta tinta hay en esa zona, de **0** (sin tinta) a **16** (máxima densidad). La etiqueta es el número que escribió la persona. Como la respuesta correcta está disponible durante el aprendizaje, se llama **aprendizaje supervisado**.

| Conjunto | Imágenes | Para qué se utiliza |
|---|---:|---|
| Entrenamiento | 3.250 | Ajustar los pesos de la red. |
| Validación | 573 | Elegir qué versión de los pesos conservar. |
| Prueba | 1.797 | Medir el rendimiento del modelo elegido, sin ajustarlo. |
| **Total** | **5.620** | Imágenes manuscritas reales. |

UCI proporciona dos particiones oficiales, con **escritores distintos entre desarrollo y prueba**. De las 3.823 imágenes de desarrollo, el programa reserva aleatoriamente un 15 % para validación, con semilla `42`. Esta separación interna es por imagen, no por escritor. **La prueba oficial no se utiliza para elegir la mejor época.**

El recorrido de los datos es el siguiente:

1. **Descarga.** El [cliente de ingesta](./src/ingesta/cliente_api.py) descarga las dos particiones concurrentemente con HTTPX y `asyncio.gather`. Ante un límite de peticiones, un fallo de servidor o un error de transporte, reintenta con esperas crecientes. Un `404` no se reintenta: esperar no arregla una dirección incorrecta.
2. **Validación.** El [contrato Pydantic](./src/ingesta/esquemas.py) comprueba que hay exactamente 64 densidades, que están entre 0 y 16 y que la etiqueta está entre 0 y 9. Una imagen con 63 valores se rechaza; no se inventa el píxel que falta.
3. **Transformación.** El [proceso ETL](./src/procesamiento/etl_pipeline.py) lee las filas mediante un generador, construye tablas con Pandas, identifica las particiones y guarda el resultado en Parquet. También calcula con NumPy una medida de la intensidad global de cada imagen y la media por clase en la partición de desarrollo. **Son datos descriptivos: la red no recibe esas medias ni la etiqueta como entrada.**
4. **Normalización.** Antes de entrenar, cada densidad se divide por 16. Así, `0 → 0`, `8 → 0,5` y `16 → 1`. Se conservan las diferencias de intensidad, pero la red trabaja con entradas en una escala común.

## 3. Qué capas tiene la red neuronal

La [arquitectura](./src/modelos/arquitectura.py) es un **perceptrón multicapa**, o **MLP**, implementado en PyTorch. No es una red convolucional ni utiliza un modelo preentrenado. Tiene **dos capas ocultas con pesos y una capa de salida con pesos**.

| Etapa | Dimensiones | Qué hace |
|---|---:|---|
| Entrada | 64 | Recibe las 64 densidades en orden de lectura, de izquierda a derecha y de arriba abajo. |
| Capa densa 1 + ReLU | 64 → 96 | Cada neurona combina las 64 entradas con sus propios pesos. ReLU deja pasar los valores positivos y convierte los negativos en cero. |
| Dropout | 96 → 96 | Durante el entrenamiento anula al azar el 12 % de las activaciones, para reducir la dependencia de unas pocas neuronas. Al reconocer imágenes se desactiva. |
| Capa densa 2 + ReLU | 96 → 48 | Combina las señales de la primera capa para distinguir configuraciones de trazos. |
| Capa densa de salida | 48 → 10 | Produce diez puntuaciones brutas, llamadas *logits*: una por dígito. |
| Softmax en el navegador | 10 → 10 | Convierte las puntuaciones en diez valores que suman 1. La interfaz muestra el mayor y las barras de las diez clases. |

**¿Qué aprende exactamente?** Cada capa densa calcula una suma ponderada más un sesgo. En total se ajustan **11.386 parámetros**: `(64×96 + 96) + (96×48 + 48) + (48×10 + 10)`. ReLU y dropout no añaden parámetros entrenables.

**¿Por qué usar un MLP?** Las imágenes ya llegan reducidas a 64 valores y el problema solo tiene diez clases. Un MLP es una elección sencilla, rápida y fácil de ejecutar en el navegador. La contrapartida es que depende bastante de la posición del trazo: desplazar o recortar mal un dígito cambia qué entradas se activan. Por eso importa el encuadre.

## 4. Cómo se entrena, paso a paso

El [bucle de entrenamiento](./src/modelos/entrenamiento.py) parte de pesos inicializados sin conocimiento previo de los dígitos. Utiliza **65 épocas**, lotes de **64 imágenes**, orden mezclado y el optimizador **AdamW** con tasa de aprendizaje **0,002**. Una *época* es una pasada completa por las imágenes de entrenamiento; un *lote* es el grupo que se usa para una actualización.

Imagina que en un lote entra un **3**, pero la red da más puntuación al **8**. Esto es lo que ocurre:

1. **Se limpian los gradientes anteriores** con `zero_grad()`. Si no se hiciera, PyTorch acumularía también los del lote anterior.
2. **Se calculan las predicciones.** Las imágenes pasan por la red y se obtienen diez puntuaciones por imagen. Con un lote completo, la forma cambia de `(64, 64)` a `(64, 10)`: el primer 64 es el número de imágenes y el segundo, en la entrada, es el número de densidades por imagen.
3. **Se mide el error** con entropía cruzada, `CrossEntropyLoss`. No solo mira si ganó el 3 o el 8: penaliza que la red haya dado poco peso a la respuesta correcta. Recibe los *logits* directamente, por eso no hay que aplicar softmax antes en PyTorch.
4. **Se calcula cómo corregir los pesos** con `backward()`. La retropropagación calcula cuánto influye cada parámetro en la pérdida del lote.
5. **Se actualizan los pesos** con `step()`. AdamW utiliza esos gradientes para modificar los parámetros. No se guarda una regla «si ves este dibujo, responde 3»; se ajusta una función compartida por todos los dibujos.
6. **Al final de cada época se valida.** La red pasa a modo evaluación, desactiva dropout y calcula la pérdida sobre las 573 imágenes reservadas **sin actualizar pesos**. Si mejora el mínimo anterior, guarda una copia de los pesos, llamada *checkpoint*.

### Por qué se eligió la época 31 y no la 65

Estos son valores reales del [historial de evaluación](./web/modelo/evaluacion.json). **Menor pérdida es mejor.**

| Época | Pérdida de entrenamiento | Pérdida de validación |
|---:|---:|---:|
| 1 | 1,7567 | 0,8538 |
| **31** | **0,0354** | **0,0673** |
| 65 | 0,0104 | 0,0837 |

Esta tabla te da uno de los mejores argumentos para la defensa: **en la época 65 la red ajusta mejor los ejemplos que estudió, pero obtiene peor pérdida de validación que en la 31**. Es una señal de sobreajuste. El programa termina las 65 épocas y recupera los pesos de la 31. Técnicamente, hace **selección del mejor checkpoint**, no parada temprana.

Solo después se evalúa sobre la prueba oficial: **1.727 aciertos, 70 errores y un 96,1 % de exactitud**. Ese porcentaje es la proporción de imágenes de prueba bien clasificadas. No es lo mismo que el porcentaje que aparece al lado de un dibujo individual.

## 5. Qué ocurre cuando dibujas o subes una foto

La [lógica del navegador](./web/app.js) hace la **inferencia**: usa los pesos ya aprendidos, sin volver a entrenar.

1. Dibujas en el lienzo o cargas una imagen. Una foto se ajusta al lienzo manteniendo sus proporciones.
2. El programa busca tinta oscura, agrupa los píxeles conectados de izquierda a derecha y centra cada cifra. Si no encuentra tinta, no da una predicción.
3. Reduce cada cifra a **8 × 8 densidades normalizadas**. Este paso conecta dos mundos: tú dibujas a gran tamaño, pero la red solo entiende 64 números. Las muestras UCI de la galería ya tienen esas 64 densidades y no necesitan volver a recortarse.
4. TensorFlow.js aplica **los mismos pesos entrenados en PyTorch**. Al exportarlos se transponen las matrices porque las dos implementaciones organizan la multiplicación de manera distinta; no se entrena una segunda red.
5. La interfaz concatena las cifras como texto (conserva los ceros iniciales) y muestra la puntuación por posición; para una sola cifra muestra las diez clases. Las operaciones temporales se ejecutan dentro de `tf.tidy()` para no acumular tensores a medida que haces más lecturas. **La foto no se envía al servidor:** el servidor entrega la aplicación y los pesos; el navegador hace el cálculo.

**Límite importante:** si dibujas una letra, la red también intentará elegir entre 0 y 9. Detecta un lienzo vacío, pero **no tiene una clase «esto no es un número»**. Incluso una puntuación alta puede ser errónea fuera de los datos con los que se evaluó.

## 6. Cómo demostrarlo ante el profesor

| Tiempo | Qué mostrar | Qué explicar |
|---|---|---|
| 0–2 min | [Abrir Tinta](http://127.0.0.1:8765) y seleccionar una muestra UCI. | «La entrada es una imagen y la salida es una de diez clases. Estas barras son las puntuaciones del modelo, no diez decisiones distintas». |
| 2–4 min | Dibujar el mismo número a mano y comparar las barras. | «La muestra del archivo ya está en 8 × 8; mi dibujo necesita recorte, centrado y reducción. No tienen por qué dar la misma puntuación». |
| 4–7 min | Enseñar el diagrama del [README](./README.md) y la arquitectura. | Seguir un ejemplo desde sus 64 densidades hasta sus diez puntuaciones. Explicar por qué hay ReLU y por qué dropout se desactiva durante la demo. |
| 7–10 min | Mostrar las curvas y comparar las épocas 31 y 65. | Explicar con los valores reales por qué el último modelo no fue el elegido y por qué el test se reservó hasta el final. |
| 10–12 min | Ejecutar las pruebas desde el entorno del proyecto. | Mostrar que se comprueban datos inválidos, comportamiento HTTP aislado, formas de tensores, valores finitos y reproducibilidad. |
| 12–13 min | Probar una letra o un número mal encuadrado. | Enseñar un límite real. Si falla con tu letra, no invalida el resultado en UCI: demuestra que las condiciones de uso también importan. |

Para enseñar las [pruebas](./tests/test_pipeline.py) en tu equipo Windows, desde la raíz del proyecto:

```powershell
.\.ia\Scripts\python.exe -m pytest -q --cov=src --cov-report=term-missing --cov-fail-under=85
```

La ejecución verificada dio **11 pruebas superadas y un 97,48 % de cobertura del código Python de producción**. No confundas ese dato con el 96,1 %: **la cobertura mide qué código se ejecutó durante las pruebas; la exactitud mide cuántos dígitos acertó la red**.

## 7. Preguntas que conviene saber responder

| Si te preguntan… | La respuesta esencial es… |
|---|---|
| **¿Por qué necesitas validación y prueba?** | Uso validación para tomar una decisión: qué pesos conservar. Si también usara prueba para decidir, ya no sería una medición independiente. |
| **¿El modelo aprende de lo que dibujo en directo?** | Dibujar o cargar una foto solo hace inferencia. Al pulsar **Aprender corrección**, sí se ajusta la última capa con la respuesta indicada. |
| **¿Por qué no hay softmax en la última capa de PyTorch?** | Porque la entropía cruzada espera puntuaciones brutas. En el navegador sí aplico softmax para presentar las diez clases como porcentajes. |
| **¿Un 99,9 % en pantalla significa que la predicción es correcta con certeza?** | No. Es la puntuación que asigna el modelo entre sus diez opciones; no se ha demostrado que esté calibrada para fotos reales. |
| **¿Cumple literalmente todo el bloque de ingesta del enunciado?** | La ingesta descarga dos ficheros oficiales mediante HTTP asíncrono con reintentos. **No hay una API complementaria de enriquecimiento**, ni fechas que parsear, ni imputación estadística de nulos. No afirmaría haber implementado esas partes. |
| **¿Cuál sería la mejora más importante para usarlo en una tienda?** | Antes de cambiar la red, recogería una prueba independiente con fotos reales de etiquetas, iluminación y escritores variados. Mediría los errores por dígito y determinaría cuándo pedir revisión humana. También mediría el porcentaje de códigos completos correctos: si dos cifras se tocan, el separador puede tratarlas como una sola. |

Si recuerdas una sola frase para cerrar, que sea esta: **«Entrené con 3.250 imágenes, elegí los pesos con otras 573 y medí el resultado en 1.797 imágenes de prueba. El navegador ejecuta esos mismos pesos. El 96,1 % demuestra rendimiento en UCI, no todavía en una tienda»**.

## 8. Aprendizaje con correcciones

Si la lectura muestra 65 pero la imagen dice 45, introduce **45** en «Código correcto» y pulsa **Aprender corrección**. El primer recorte recibe la etiqueta 4 y el segundo la etiqueta 5. La longitud debe coincidir con los segmentos: una etiqueta no indica dónde cortar dos cifras que se tocan.

Las dos capas ocultas siguen extrayendo los mismos rasgos. En el navegador se reajustan los pesos y sesgos de la última capa mediante descenso de gradiente sobre la entropía cruzada (100 pasos, tasa 0,035). Se parte de los pesos originales y se repasan todas las correcciones y diez ejemplos de referencia de la galería. Volver a etiquetar el mismo recorte actualiza su etiqueta, sin duplicarlo. El código vuelve a pasar por la red; no se sustituye la predicción por el texto introducido.

Solo se guardan las cuadrículas normalizadas y sus etiquetas en el almacenamiento local de ese navegador. Al volver, se reconstruye la capa personalizada. No cambia el checkpoint de Python ni se envían fotos. La mejora en otras etiquetas no está garantizada: hay que medirla en imágenes nuevas; las cifras de exactitud UCI corresponden al modelo base, no al personalizado.

## 9. Segundo experimento: ajuste con imágenes numeradas

El modelo opcional «Ajustado con fotos» parte del checkpoint UCI y reajusta toda la red. De 10.000 imágenes, se asignaron 7.177 al entrenamiento, 1.407 a validación y 1.416 a prueba. Se entrenó con las 5.108 filas que permitieron alinear segmentos y etiquetas (8.682 cifras). No se entrenó para separar trazos unidos: la evaluación original utilizó separación por columnas.

En la misma prueba de 1.416 códigos, el modelo UCI acertó 332 completos y el ajustado 936. La métrica exige acertar todas las posiciones y la longitud: no es comparable al 96,1 % por dígito aislado en UCI. La división es por archivo, no por escritor.

**Fuente de las imágenes:** Mauro José Pacchiotti (2023). [Handwritten Numbers (HN), versión 1](https://data.mendeley.com/datasets/b9v9x5pk96/1). Mendeley Data, DOI: [10.17632/b9v9x5pk96.1](https://doi.org/10.17632/b9v9x5pk96.1). Licencia: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

Las 10.000 imágenes contienen números manuscritos de una a tres cifras extraídos de documentos públicos, no de etiquetas de inventario. Los valores van de 0 a 303; algunos son mucho más frecuentes y otros no tienen muestras. El autor advierte de posibles errores de etiquetado semiautomático. Por tanto, el 66,1 % mide el acierto en la partición de prueba de HN, no en etiquetas reales de almacén.


**Lectura de fotos actualizada.** En el navegador se agrupan los píxeles conectados, se filtran motas y se buscan estrechamientos en trazos anchos para separar cifras unidas. Si falla, pulsa «Marcar separaciones» y toca entre cada par de cifras de la foto. «Volver a automático» descarta las marcas. El 66,1 % corresponde al experimento original, no a una nueva evaluación de este separador.
