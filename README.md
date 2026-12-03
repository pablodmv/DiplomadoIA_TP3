# TP3 – Análisis de sentimiento en tweets

Diplomatura en Inteligencia Artificial – Universidad de Palermo.

Clasificación de la polaridad de tweets (negativo / neutral / positivo) comparando cuatro alternativas sobre el mismo
conjunto de test:

1. **Naive Bayes** con bolsa de palabras (BoW)
2. **Regresión Logística** con TF-IDF
3. **TextBlob** (modelo preentrenado)
4. **LLM** (DeepSeek, vía API)

## Datos

Dataset Sentiment140 (Go, Bhayani & Huang, 2009), provisto en la consigna:
https://docs.google.com/file/d/0B04GJPshIjmPRnZManQwWEdTZjg/edit?resourcekey=0-betyQkEmWZgp8z0DFxWsHw

- `training.1600000.processed.noemoticon.csv`: 1.600.000 tweets negativos (0) y positivos (4). Las etiquetas se
  asignaron automáticamente según los emoticones del tweet, que luego se eliminaron del texto.
- `testdata.manual.2009.06.14.csv`: 498 tweets etiquetados a mano, con tres clases (0, 2 y 4).

Los CSV no se incluyen en el repositorio por su tamaño: hay que descargarlos y copiarlos en `data/raw/`.

## Estructura

```
TP3/
├── data/
│   ├── raw/                  # CSV originales (no versionados) y consigna
│   └── processed/            # train/val/test procesados (se generan con el 03) y respuestas del LLM
├── models/                   # vectorizadores y modelos entrenados, resultados de validación
├── notebooks/
│   ├── 01_lectura_y_discovery.ipynb
│   ├── 02_eda.ipynb
│   ├── 03_preprocesamiento.ipynb
│   ├── 04_entrenamiento_y_optimizacion.ipynb
│   └── 05_evaluacion_y_comparacion.ipynb
├── requirements.txt
└── README.md
```

| Notebook | Contenido |
|---|---|
| 01 – Discovery | Estructura, nulos, duplicados, IDs con etiquetas contradictorias, orden por clase, fechas, usuarios, solapamiento train/test |
| 02 – EDA | Distribución de clases, longitud, elementos del tweet según polaridad (negaciones, menciones, signos), palabras frecuentes, usuarios, queries del test |
| 03 – Preprocesamiento | Eliminación de contradicciones y duplicados, split 80/20 estratificado, limpieza de texto y lematización con spaCy |
| 04 – Entrenamiento | Naive Bayes (BoW) y Regresión Logística (TF-IDF): baseline como en clase y optimización en validación |
| 05 – Evaluación | Comparación de las cuatro alternativas sobre los 498 tweets del test |

## Decisiones principales

- Se eliminan los textos con etiqueta contradictoria (8.675 filas) y los duplicados (17.003), y se quitan de train los
  tweets presentes en test. Se usa el dataset completo: 1.574.320 tweets.
- Split 80/20 estratificado y aleatorio (el archivo original está ordenado por clase). El test oficial se reserva
  para la comparación final.
- Limpieza de texto: decodificación de entidades HTML, menciones y URLs reemplazadas por `usuario` y `url`,
  emoticones reemplazados por tokens (`emoheart`, `emocry`…), lematización con spaCy y eliminación de stopwords
  **conservando las negaciones**, que en el EDA fueron el elemento que más diferenciaba las clases.
- TextBlob y el LLM se aplican sobre el texto original; los modelos entrenados, sobre el texto limpio.

## Resultados

**Validación** (314.680 tweets, solo negativos y positivos):

| Modelo | Accuracy |
|---|---|
| Naive Bayes, baseline (200 palabras) | 71,8% |
| Naive Bayes optimizado (vocabulario completo + bigramas) | 78,5% |
| Regresión Logística, baseline (200 palabras) | 72,4% |
| Regresión Logística optimizada (vocabulario completo + bigramas) | 80,3% |

**Test** (498 tweets):

| Método | Accuracy 3 clases | Accuracy sin neutrales (359) |
|---|---|---|
| Naive Bayes (BoW) | 58,4% | **81,1%** |
| Regresión Logística (TF-IDF) | 57,8% | 80,2% |
| TextBlob | 65,1% | 64,1% |
| LLM (DeepSeek) | **80,9%** | 74,9% |

- Con las tres clases, el LLM es el mejor: es el único que reconoce bien los tweets neutrales. Los modelos entrenados
  no pueden predecir neutral, porque el dataset de entrenamiento no tiene esa clase.
- Sin los neutrales, los modelos entrenados superan al LLM, que clasifica como neutrales 80 tweets positivos o
  negativos. Cuando el LLM sí elige positivo o negativo, acierta en más del 95% de los casos.

El detalle y las limitaciones están en las conclusiones del notebook 05.

## Cómo ejecutar

1. Instalar dependencias:
   ```bash
   pip install -r requirements.txt
   ```
2. Copiar los CSV del dataset en `data/raw/`.
3. Para el LLM, crear un archivo `.env` en la raíz con la clave de la API (no se incluye en el repositorio):
   ```
   DEEPSEEK_API_KEY=...
   ```
   Las respuestas del LLM ya están guardadas en `data/processed/llm_test.csv`, así que el notebook 05 se puede
   ejecutar sin clave.
4. Ejecutar los notebooks en orden, del 01 al 05. La lematización del 03 tarda unos 4 minutos.
