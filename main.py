from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import pandas as pd
import io
import asyncio
import httpx

from utils import limpiar_texto, extraer_medidas, generar_keywords_tfidf
from services import llamar_ollama_async

app = FastAPI(title="API Generador de Descripciones")

# Configurar CORS para permitir que tu Next.js se conecte
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # En producción, cambia esto por la URL de tu frontend
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.post("/procesar-catalogo")
async def procesar_catalogo(file: UploadFile = File(...)):
    """Recibe CSV/Excel, procesa y devuelve JSON con descripciones."""
    
    # 1. Leer archivo
    contents = await file.read()
    try:
        if file.filename.endswith('.csv'):
            df = pd.read_csv(io.BytesIO(contents))
        elif file.filename.endswith(('.xls', '.xlsx')):
            df = pd.read_excel(io.BytesIO(contents))
        else:
            raise HTTPException(400, "Formato no soportado. Usa CSV o Excel.")
    except Exception as e:
        raise HTTPException(400, f"Error leyendo archivo: {str(e)}")

    # Validar columna clave
    if 'Nombre' not in df.columns:
        # Intenta buscar una columna similar si 'Nombre' no existe
        posibles = [c for c in df.columns if 'nombre' in c.lower() or 'product' in c.lower()]
        if posibles:
            df.rename(columns={posibles[0]: 'Nombre'}, inplace=True)
        else:
            raise HTTPException(400, "El archivo debe tener una columna 'Nombre' o similar.")

    # 2. Preprocesamiento
    df['texto_limpio'] = df['Nombre'].apply(limpiar_texto)
    df = df[df['texto_limpio'] != ""]
    
    # Extraer medidas
    # (Si tienes columna 'Medidas' úsala, si no, extráela del nombre)
    if 'Medidas' not in df.columns:
        df['medidas_final'] = df['texto_limpio'].apply(extraer_medidas)
    else:
        df['medidas_final'] = df['Medidas'].fillna('') + " " + df['texto_limpio'].apply(extraer_medidas)

    # Extraer Keywords (Batch)
    df['keywords_ia'] = generar_keywords_tfidf(df)

    # 3. Generación Concurrente
    tasks = []
    # Usamos un cliente httpx para reutilizar conexiones (mejor rendimiento)
    async with httpx.AsyncClient() as client:
        # Limitamos a 5 para prueba rápida, quita el .head(5) para producción
        for index, row in df.head(5).iterrows():
            # Recopilar atributos extra dinámicamente
            extras = []
            for col in ['Categoría nivel 1', 'Linea', 'Sensación', 'Material']:
                if col in df.columns and pd.notna(row.get(col)):
                    extras.append(f"{col}: {row[col]}")
            
            # Creamos una tarea para cada producto y la añadimos a la lista
            task = llamar_ollama_async(
                client=client,
                producto=row['texto_limpio'],
                keywords=row['keywords_ia'],
                medidas=row['medidas_final'],
                atributos_extra=", ".join(extras)
            )
            tasks.append(task)
        
        # Ejecutamos todas las tareas concurrentemente
        descripciones_generadas = await asyncio.gather(*tasks)

    # 4. Ensamblar resultados
    resultados = []
    for (index, row), desc in zip(df.head(5).iterrows(), descripciones_generadas):
        resultados.append({
            "id": str(row.get('N°', index)),
            "nombre": row['texto_limpio'],
            "descripcion_ia": desc,
            "keywords_detectadas": row['keywords_ia']
        })

    return {"status": "ok", "data": resultados}

@app.get("/")
def home():
    return {"mensaje": "API de Generación de Descripciones Activa"}