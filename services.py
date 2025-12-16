import requests
import httpx

def llamar_ollama(producto, keywords, medidas, atributos_extra):
    """Llama a la API de Ollama para generar una descripción de producto."""
    prompt = f"""Eres un copywriter experto. Escribe UNA descripción para este producto:
    PRODUCTO: {producto}
    KEYWORDS: {keywords}
    MEDIDAS: {medidas}
    DATOS: {atributos_extra}
    
    INSTRUCCIONES:
    - Varía las frases de inicio: No empieces siempre igual.
    - Idioma: Español de Argentina (latinoamericano). Usa términos como "vos" en lugar de "tú", "placard" en vez de "armario", etc.
    - Máximo 80 palabras.
    - Tono persuasivo y sensorial.
    - NO repitas el nombre del producto al inicio.
    - Incluye las medidas si existen.

    Devuelve solo la descripción generada, sin saludos ni despedidas.
    No uses: Aquí hay una descripción para el producto , ni nada por el estilo.

    Ejemplo de descripciones consideradas buenas:
    1. "El sofá modular Copenhague es la pieza central que tu sala de estar necesita. Con su tapizado en lino de alta resistencia y cojines de pluma, ofrece un confort inigualable. Su diseño versátil te permite adaptarlo a tu espacio, creando un ambiente moderno y acogedor para tus momentos de relax."

    2. "Este top único, estampado y combinado, es la prenda casual perfecta para levantar tu guardarropa. Un top con estilo, con mangas ranglan en contraste que te va a hacer destacar del resto. ¡Ahora viene con mangas 3/4, lo que lo hace ideal para la media estación (primavera y otoño)! ¡Es súper fácil de usar para cualquier ocasión, de día o de noche!"
    
    3. "Kaiak Aero Masculino es una fragancia moderna que encapsula la sensación revitalizante del encuentro del viento con el agua del mar. Una explosión refrescante de notas tónicas combinadas con la potencia de notas verdes, como el enebro y el ruibarbo.
    Características:
    • Familia olfativa: aromático.
    • Ocasión: día a día, para salir."
    """
    
    url = "http://localhost:11434/api/generate"
    payload = {
        "model": "aya:8b", # Asegúrate de tener este modelo o usa "llama3"
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": 0.7}
    }
    
    try:
        response = requests.post(url, json=payload, timeout=300) # Aumentado a 5 minutos
        return response.json().get('response', '').strip()
    except Exception as e:
        return f"Error generando: {str(e)}"

async def llamar_ollama_async(client, producto, keywords, medidas, atributos_extra):
    """Versión asíncrona de llamar_ollama usando httpx."""
    prompt = f"""Eres un copywriter experto. Escribe UNA descripción para este producto:
    PRODUCTO: {producto}
    KEYWORDS: {keywords}
    MEDIDAS: {medidas}
    DATOS: {atributos_extra}
    
    INSTRUCCIONES:
    - Varía las frases de inicio: No empieces siempre igual.
    - Idioma: Español de Argentina (latinoamericano). Usa términos como "vos" en lugar de "tú", "placard" en vez de "armario", etc.
    - Máximo 80 palabras.
    - Tono persuasivo y sensorial.
    - NO repitas el nombre del producto al inicio.
    - Incluye las medidas si existen.

    Devuelve solo la descripción generada, sin saludos ni despedidas.
    No uses: Aquí hay una descripción para el producto , ni nada por el estilo.

    Ejemplo de descripciones consideradas buenas:
    1. "El sofá modular Copenhague es la pieza central que tu sala de estar necesita. Con su tapizado en lino de alta resistencia y cojines de pluma, ofrece un confort inigualable. Su diseño versátil te permite adaptarlo a tu espacio, creando un ambiente moderno y acogedor para tus momentos de relax."

    2. "Este top único, estampado y combinado, es la prenda casual perfecta para levantar tu guardarropa. Un top con estilo, con mangas ranglan en contraste que te va a hacer destacar del resto. ¡Ahora viene con mangas 3/4, lo que lo hace ideal para la media estación (primavera y otoño)! ¡Es súper fácil de usar para cualquier ocasión, de día o de noche!"
    
    3. "Kaiak Aero Masculino es una fragancia moderna que encapsula la sensación revitalizante del encuentro del viento con el agua del mar. Una explosión refrescante de notas tónicas combinadas con la potencia de notas verdes, como el enebro y el ruibarbo.
    Características:
    • Familia olfativa: aromático.
    • Ocasión: día a día, para salir."
    """
    
    url = "http://localhost:11434/api/generate"
    payload = {
        "model": "aya:8b",
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": 0.7}
    }
    
    try:
        # Usamos el cliente httpx asíncrono que nos pasan como parámetro
        response = await client.post(url, json=payload, timeout=300)
        response.raise_for_status()  # Lanza un error si la respuesta no es 2xx
        return response.json().get('response', '').strip()
    except httpx.RequestError as exc:
        return f"Error de red generando: {exc}"
    except Exception as exc:
        return f"Error inesperado generando: {exc}"