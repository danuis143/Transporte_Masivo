# Actividad 5 - Inteligencia Artificial | Aprendizaje supervisado

**Proyecto:** Sistema inteligente de rutas para transporte masivo: predicción académica de demoras.
**Institución:** Corporación Universitaria Iberoamericana.
**Asignatura:** Inteligencia Artificial.
**Base del proyecto:** continuación del ejercicio previo sobre una red didáctica de 15 estaciones, 17 enlaces, reglas y búsqueda A*/Dijkstra.

> **Advertencia:** todos los tiempos, conexiones y viajes de esta entrega son simulados y de propósito académico. Los nombres de algunas estaciones se usan como referencia. NO corresponden a datos operativos de TransMilenio, NO representan una ruta oficial y NO pueden utilizarse para planificar un viaje real.

## Objetivo

Aprender, a partir de observaciones etiquetadas de manera simulada, a predecir si un viaje hipotético tendrá una **demora alta** (10 minutos o más), usando un **árbol de decisión de clasificación**. La etapa anterior buscaba rutas; ahora se complementa con un componente supervisado que estima el riesgo de demora en escenarios ficticios.

## Archivos

- `data/red_referencia_academica.csv`: 17 enlaces hipotéticos entre 15 estaciones de la red didáctica.
- `data/viajes_simulados.csv`: 1.500 registros etiquetados, ficticios, reproducibles.
- `src/generar_datos.py`: genera los datos desde una semilla fija (42).
- `src/modelo.py`: procesa variables, divide entrenamiento/prueba, valida con 5 particiones y entrena el árbol.
- `entrenar.py`: ejecuta el entrenamiento y escribe archivos en `resultados/`.
- `predecir.py`: muestra predicción para un escenario introducido en terminal.
- `tests/test_modelo.py`: 12 pruebas unitarias.
- `resultados/`: métricas, reporte, imagen del árbol, matriz de confusión, reglas y modelo guardado.
- `docs/Descripcion_datos.pdf`: definición de campos, fuentes, generación y metodología.
- `docs/Mapa_conceptual.pdf`: mapa conceptual del proyecto; también se incluye PNG y archivo DOT editable.

## Requisitos

Python 3.11 o superior recomendado, conexión a Internet para la primera instalación de las bibliotecas (pandas, NumPy, scikit-learn, matplotlib y joblib).

### Ejecución desde la raíz del proyecto

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python -m src.generar_datos
python entrenar.py
python predecir.py --origen "Portal 80" --destino "Las Aguas" --hora 18 --dia 2 --lluvia 1 --congestion alta --pasajeros 130 --transbordos 2 --duracion 56
python -m unittest discover -s tests -v
```

**Importante:** `predecir.py` necesita que antes se ejecute `entrenar.py`. El formato joblib es para uso local; no se deben abrir modelos descargados de fuentes desconocidas.

## Método

1. Se generan observaciones ficticias con estaciones de la red académica, horario, día, lluvia, congestión, estimación de pasajeros, transbordos y minutos base.
2. El generador calcula una **demora simulada** con reglas probabilísticas y ruido. Etiqueta `demora_alta=1` cuando la demora calculada es de al menos 10 minutos; en caso contrario, 0.
3. Se utilizan como predictores solo los datos hipotéticamente disponibles antes del viaje. `id_viaje`, `demora_min_simulada` y la etiqueta no forman parte de los predictores.
4. División estratificada aleatoria: 80% entrenamiento y 20% prueba, semilla 42. Validación cruzada estratificada de 5 folds solamente dentro del conjunto de entrenamiento.
5. Preprocesamiento `OneHotEncoder` para columnas categóricas y árbol `DecisionTreeClassifier(max_depth=5, min_samples_leaf=18, class_weight='balanced', random_state=42)`.
6. Métricas: exactitud, precisión, sensibilidad (recall), F1 y matriz de confusión.

**Los resultados solo muestran si el modelo aprende la lógica de los datos simulados; no demuestran precisión en viajes reales.** La división aleatoria podría resultar optimista frente a una validación por fechas con datos de operación real.

## Fuentes reales útiles en una fase posterior (NO utilizadas para entrenar)

- TransMilenio S. A., Portal de datos abiertos: https://validaciones.datosabiertos.transmilenio.gov.co/index.html
- Datos Abiertos Bogotá, Validaciones Diarias SITP: https://datosabiertos.bogota.gov.co/dataset/validaciones-diarias-sitp
- Datos Abiertos Bogotá, recursos de TransMilenio: https://datosabiertos.bogota.gov.co/organization/transmilenio

Para estimar **demoras reales** se requerirían etiquetas reales por viaje, programaciones de servicio, tiempos de llegada observados y variables meteorológicas correctamente alineadas por fecha y lugar. La afluencia agregada por sí sola no permite conocer una demora por viaje.


## Referencias (APA 7)

Palma Méndez, J. T. (2008). *Inteligencia artificial: métodos, técnicas y aplicaciones*. McGraw-Hill España.

Scikit-learn developers. (s. f.). *DecisionTreeClassifier*. https://scikit-learn.org/stable/modules/generated/sklearn.tree.DecisionTreeClassifier.html

TransMilenio S. A. (s. f.). *Datos abiertos*. https://validaciones.datosabiertos.transmilenio.gov.co/index.html

Datos Abiertos Bogotá. (s. f.). *Validaciones diarias SITP*. https://datosabiertos.bogota.gov.co/dataset/validaciones-diarias-sitp
