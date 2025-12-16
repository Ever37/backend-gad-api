# 🧠 Informe de Inteligencia Artificial: Generador Aumentado de Descripciones (GAD)

Este documento detalla el funcionamiento interno del backend del sistema GAD, explicando paso a paso el flujo de procesamiento de datos y los algoritmos de Inteligencia Artificial utilizados para enriquecer la información de los productos.

## 1. Flujo General de Procesamiento

El proceso se inicia cuando un usuario sube un archivo (CSV o Excel) a través del endpoint `/procesar-catalogo`. A partir de ahí, el sistema ejecuta una secuencia de pasos orquestados para transformar los datos básicos del producto en descripciones de marketing atractivas.

1.  **Recepción y Lectura del Archivo**:

    - El servidor FastAPI recibe el archivo.
    - Se valida que el formato sea `.csv`, `.xls` o `.xlsx`.
    - El contenido del archivo se carga en un **DataFrame de Pandas**, que es una estructura de datos tabular optimizada para la manipulación y el análisis.

2.  **Preprocesamiento y Limpieza de Datos**:

    - **Validación de Columnas**: Se verifica la existencia de la columna `Nombre`. Si no se encuentra, el sistema busca inteligentemente columnas con nombres similares (ej. "producto", "product name") para asegurar la compatibilidad.
    - **Limpieza de Texto**: Se aplica la función `limpiar_texto` a la columna `Nombre` para eliminar espacios en blanco innecesarios y estandarizar los datos.
    - **Ingeniería de Características (Feature Engineering)**:
      - **Extracción de Medidas**: Se utiliza la función `extraer_medidas` para identificar y aislar dimensiones (ej. `88x198x19`) y unidades (ej. `200g`) del nombre del producto. Esto se hace mediante **expresiones regulares (RegEx)**.
      - **Extracción de Palabras Clave**: Aquí entra el primer componente de IA. Se invoca a `generar_keywords_tfidf` para analizar todos los nombres de productos y extraer las palabras clave más relevantes para cada uno.

3.  **Generación de Descripciones (Concurrente)**:

    - El sistema itera sobre cada fila del DataFrame.
    - Para cada producto, se crea una "tarea" asíncrona que llamará a un modelo de lenguaje grande (LLM).
    - Se utiliza `asyncio.gather` y `httpx.AsyncClient` para ejecutar todas estas tareas en paralelo. Esto mejora drásticamente el rendimiento, ya que en lugar de esperar a que una descripción se genere para empezar con la siguiente, se solicitan todas a la vez.

4.  **Ensamblaje y Respuesta**:
    - Una vez que todas las descripciones han sido generadas, se consolidan los resultados.
    - Se construye una respuesta en formato JSON que contiene el nombre del producto, las palabras clave detectadas y la nueva descripción generada por la IA.
    - Esta respuesta se envía de vuelta al cliente (frontend).

---

## 2. Componentes de Inteligencia Artificial

El núcleo del sistema GAD se basa en dos técnicas de IA complementarias: una para el **análisis y extracción de información** (TF-IDF) y otra para la **generación de lenguaje natural** (LLM).

### a) Algoritmo 1: Extracción de Keywords con TF-IDF

En el archivo `utils.py`, la función `generar_keywords_tfidf` implementa el algoritmo **TF-IDF (Term Frequency-Inverse Document Frequency)**.

- **¿Qué es?**: TF-IDF es un algoritmo clásico de Procesamiento de Lenguaje Natural (NLP) que se utiliza para medir la importancia de una palabra dentro de un documento en relación con una colección de documentos (llamada "corpus").

- **¿Cómo funciona aquí?**:

  1.  **Corpus**: La colección completa de nombres de productos del archivo subido se considera el corpus.
  2.  **Documento**: Cada nombre de producto individual es un "documento".
  3.  **Term Frequency (TF)**: Calcula la frecuencia con la que aparece una palabra en un nombre de producto. Una palabra que aparece mucho tiene un TF alto.
  4.  **Inverse Document Frequency (IDF)**: Mide cuán rara o común es una palabra en todo el catálogo. Las palabras muy comunes (como "de", "la", "y", que se conocen como _stop words_) obtienen un valor de IDF bajo, mientras que las palabras más específicas (como "lavanda", "resorte", "modular") obtienen un valor alto.
  5.  **Puntuación Final**: La puntuación TF-IDF de una palabra es el producto de su TF y su IDF. Esto da como resultado una puntuación alta para las palabras que son frecuentes en un nombre de producto específico pero raras en el resto del catálogo.

- **Implementación**:
  - Se utiliza la clase `TfidfVectorizer` de la librería `scikit-learn`, un estándar en el mundo de Machine Learning.
  - Se configuran parámetros como `ngram_range=(1, 2)` para que considere no solo palabras individuales ("lavanda") sino también pares de palabras ("lavanda provenzal"), lo que captura mejor el contexto.
  - El resultado es una lista de las 3 palabras clave con la puntuación TF-IDF más alta para cada producto, que se convierten en un input crucial para el siguiente paso.

### b) Algoritmo 2: Generación de Descripciones con un LLM (Ollama)

El segundo y más potente componente de IA es el **Modelo de Lenguaje Grande (LLM)**, al que se accede a través de **Ollama**. Esto se gestiona en el archivo `services.py`.

- **¿Qué es?**: Ollama es una herramienta que permite ejecutar modelos de lenguaje grandes (como Llama 3, Aya, etc.) de forma local. Estos modelos están entrenados en vastas cantidades de texto y son capaces de comprender y generar lenguaje humano con una coherencia y creatividad sorprendentes.

- **¿Cómo funciona aquí?**:

  1.  **Prompt Engineering**: La clave para obtener buenos resultados de un LLM es el "prompt" (la instrucción que se le da). En la función `llamar_ollama_async`, se construye un prompt muy detallado y estructurado. Este proceso se conoce como **Ingeniería de Prompts (Prompt Engineering)**.
  2.  **Contexto del Prompt**: El prompt le da al modelo un rol (`"Eres un copywriter experto"`) y le proporciona toda la información relevante de manera organizada:
      - `PRODUCTO`: El nombre limpio.
      - `KEYWORDS`: Las palabras clave extraídas por TF-IDF.
      - `MEDIDAS`: Las dimensiones extraídas.
      - `DATOS`: Atributos adicionales como categoría, material, etc.
  3.  **Instrucciones Precisas**: El prompt incluye una lista de reglas muy específicas que el modelo debe seguir:
      - Tono y estilo del lenguaje (Español de Argentina).
      - Límite de palabras.
      - Foco en el lenguaje sensorial y la experiencia del usuario.
      - Prohibiciones claras (no repetir el nombre, no usar frases genéricas).
      - Ejemplos de "buen" y "mal" resultado (**Few-Shot Learning**), que ayudan al modelo a entender mejor el formato de salida deseado.
  4.  **Llamada a la API**: Se realiza una petición HTTP POST a la API de Ollama (`http://localhost:11434/api/generate`) enviando el prompt y el modelo a utilizar (`aya:8b`).
  5.  **Inferencia**: El modelo `aya:8b` procesa el prompt, "entiende" la petición y genera una descripción de producto que intenta cumplir con todas las reglas y utilizar toda la información proporcionada.

- **Implementación**:
  - Se utiliza la librería `httpx` para realizar las llamadas a la API de forma asíncrona, lo que permite la ejecución concurrente mencionada anteriormente.
  - Se incluye un manejo de errores robusto para capturar problemas de red o fallos en la generación.

## 3. Conclusión

El sistema GAD combina de manera efectiva una técnica de **NLP clásica (TF-IDF)** para la extracción de características relevantes con el poder de un **Modelo de Lenguaje Generativo moderno (LLM)** para la creación de contenido. Este enfoque híbrido permite transformar datos estructurados y poco descriptivos en textos de marketing ricos, persuasivos y optimizados, todo de manera automatizada y escalable.
