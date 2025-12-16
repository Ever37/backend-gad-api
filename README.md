# 🧠 Backend - Generador Aumentado de Descripciones (GAD)

Este es el motor de inteligencia artificial del sistema GAD. Se encarga de procesar archivos CSV/Excel, realizar ingeniería de características (Keywords/Medidas) y comunicarse con un modelo de lenguaje local (Ollama) para generar descripciones de productos optimizadas.

## 📋 Requisitos Previos

1.  **Python 3.9+** instalado.
2.  **Ollama** instalado y ejecutándose localmente.
    - Descargar: [ollama.com](https://ollama.com)
    - Modelo necesario: `aya:8b` (o el que definas en el código).
    - Comando para descargar modelo: `ollama pull aya:8b`

## 🚀 Instalación

1.  **Clonar el repositorio** (o navegar a esta carpeta):

    ```bash
    cd backend-generador
    ```

2.  **Crear un entorno virtual** (Recomendado):

    ```bash
    # Windows
    python -m venv venv
    .\venv\Scripts\activate

    # Mac/Linux
    python3 -m venv venv
    source venv/bin/activate
    ```

3.  **Instalar dependencias**:
    ```bash
    pip install -r requirements.txt
    ```

## 🛠️ Ejecución

1.  Asegúrate de que **Ollama** esté corriendo en segundo plano (puedes verificarlo entrando a `http://localhost:11434` en tu navegador; debería decir "Ollama is running").

2.  Levanta el servidor de la API:

    ```bash
    uvicorn main:app --reload
    ```

3.  El backend estará disponible en: `http://localhost:8000`
    - **Documentación Interactiva (Swagger):** `http://localhost:8000/docs`

## 🔌 Endpoints Principales

- `GET /`: Verifica si la API está activa.
- `POST /procesar-catalogo`:
  - **Input:** Archivo `.csv` o `.xlsx` (Multipart Form Data).
  - **Output:** JSON con lista de productos, descripciones generadas y keywords detectadas.

## 📦 Estructura del Proyecto

- `main.py`: Código principal de la API (FastAPI).
- `requirements.txt`: Lista de librerías necesarias.
