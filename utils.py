import re
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
import numpy as np

def limpiar_texto(texto):
    """Limpia y estandariza el texto de entrada."""
    return str(texto).strip() if pd.notna(texto) else ""

def extraer_medidas(texto):
    """Extrae medidas (ej: 88x198x19) y unidades (ej: 100ml) del texto."""
    if not texto: return ""
    patron_medidas = r'(\d+\s*x\s*\d+(?:\s*x\s*\d+)?)'
    patron_unidades = r'(\d+\s*(?:ml|g|gr|kg|cm|mm))'
    
    medidas = re.findall(patron_medidas, texto.lower())
    unidades = re.findall(patron_unidades, texto.lower())
    
    todas = [re.sub(r'\s+', '', m) for m in medidas] + unidades
    return ", ".join(todas) if todas else ""

def generar_keywords_tfidf(df):
    """Genera keywords para todo el dataframe usando TF-IDF."""
    stop_words_es = [
        'de', 'la', 'que', 'el', 'en', 'y', 'a', 'los', 'del', 'se', 'las', 'por', 'un', 'una',
        'para', 'con', 'no', 'lo', 'como', 'más', 'o', 'pero', 'sus', 'le', 'ha', 'me', 'si',
        'sin', 'sobre', 'este', 'esta', 'cuando', 'he', 'mi', 'ya', 'cual', 'quien', 'han',
        'les', 'son', 'su', 'unos', 'unas', 'es', 'al', 'o', 'que', 'es', 'para', 'con',
        'el', 'la', 'los', 'las', 'un', 'una', 'unos', 'unas', 'y', 'o', 'pero', 'más',
        'este', 'esta', 'estos', 'estas', 'ese', 'esa', 'esos', 'esas', 'aquel', 'aquella',
        'aquellos', 'aquellas', 'mi', 'mis', 'tu', 'tus', 'su', 'sus', 'nuestro', 'nuestra',
        'nuestros', 'nuestras', 'vuestro', 'vuestra', 'vuestros', 'vuestras', 'mío', 'mía',
        'míos', 'mías', 'tuyo', 'tuya', 'tuyos', 'tuyas', 'suyo', 'suya', 'suyos', 'suyas',
        'mismo', 'misma', 'mismos', 'mismas', 'otro', 'otra', 'otros', 'otras', 'todo', 'toda',
        'todos', 'todas', 'mucho', 'mucha', 'muchos', 'muchas', 'poco', 'poca', 'pocos', 'pocas',
        'demasiado', 'demasiada', 'demasiados', 'demasiadas', 'tanto', 'tanta', 'tantos', 'tantas',
        'tan', 'tal', 'tales', 'cualquier', 'cualesquiera', 'quien', 'quienes', 'que', 'cuyo',
        'cuya', 'cuyos', 'cuyas', 'donde', 'como', 'cuando', 'cuanto', 'cuanta', 'cuantos', 'cuantas',
        'antes', 'después', 'durante', 'mientras', 'entre', 'mediante', 'sin', 'bajo', 'hacia',
        'hasta', 'desde', 'de', 'en', 'entre', 'hacia', 'hasta', 'para', 'por', 'según', 'sin',
        'sobre', 'tras', 'tras', 'durante', 'mediante', 'versus', 'vía', 'se', 'de', 'a', 'en',
        'y', 'es', 'son', 'ha', 'han', 'he', 'has', 'hay', 'estoy', 'estás', 'está', 'estamos',
        'estáis', 'están', 'fui', 'fuiste', 'fue', 'fuimos', 'fuisteis', 'fueron', 'soy', 'eres',
        'es', 'somos', 'sois', 'son', 'seré', 'serás', 'será', 'seremos', 'seréis', 'serán',
        'era', 'eras', 'era', 'éramos', 'erais', 'eran', 'había', 'habías', 'había', 'habíamos',
        'habíais', 'habían', 'habré', 'habrás', 'habrá', 'habremos', 'habréis', 'habrán', 'esto',
        'aquello', 'no', 'sí', 'si', 'más', 'menos', 'ni', 'solo', 'solamente', 'entonces',
        'luego', 'así', 'además', 'incluso', 'también', 'tampoco', 'siempre', 'nunca', 'jamás',
        'quizá', 'quizás', 'tal vez', 'acaso', 'aproximadamente', 'apenas', 'casi', 'pronto',
        'tarde', 'hoy', 'ayer', 'mañana', 'mientras', 'ya', 'todavía', 'aún', 'siempre', 'nunca',
        'aquí', 'allí', 'allá', 'acá', 'cerca', 'lejos', 'arriba', 'abajo', 'delante',
        'detrás', 'encima', 'debajo', 'dentro', 'fuera', 'junto', 'alrededor', 'donde',
        'adonde', 'cómo', 'cuándo', 'cuánto', 'por qué', 'para qué', 'mientras', 'aunque',
        'pues', 'porque', 'si', 'con que', 'así que', 'sin embargo', 'no obstante',
        'por consiguiente', 'por lo tanto', 'además', 'inclusive', 'incluso', 'más', 'aún',
        'ni', 'tampoco', 'ya que', 'dado que', 'puesto que', 'visto que', 'como', 'según',
        'conforme', 'mientras', 'cuando', 'apenas', 'apenas', 'en cuanto', 'tan pronto como',
        'luego que', 'después que', 'siempre que', 'antes que', 'hasta que', 'mientras', 'apenas',
        'aún', 'todavía', 'ya', 'entonces', 'ahora', 'hoy', 'ayer', 'mañana', 'pasado mañana',
        'anteayer', 'anoche', 'enseguida', 'luego', 'pronto', 'siempre', 'nunca', 'jamás',
        'quizá', 'quizás', 'tal vez', 'acaso', 'ciertamente', 'efectivamente', 'obviamente',
        'sin duda', 'seguramente', 'verdaderamente', 'bien', 'mal', 'así', 'aprisa', 'despacio',
        'adrede', 'aposta', 'incluso', 'además', 'aparte', 'solo', 'solamente', 'únicamente',
        'también', 'tampoco', 'muy', 'mucho', 'más', 'menos', 'tan', 'tanto', 'algo', 'nada',
        'casi', 'a penas', 'apenas', 'donde', 'adonde', 'como', 'cuanto', 'cuando', 'a menos que'
    ]
    
    try:
        tfidf = TfidfVectorizer(
            max_features=100,
            ngram_range=(1, 2),
            stop_words=stop_words_es,
            min_df=1,
            token_pattern=r'(?u)\b[a-záéíóúñ]{3,}\b'
        )
        matrix = tfidf.fit_transform(df['texto_limpio'])
        feature_names = tfidf.get_feature_names_out()
        
        keywords_list = []
        for i in range(len(df)):
            scores = matrix[i].toarray()[0]
            top_indices = np.argsort(scores)[::-1][:3] # Top 3
            top_kw = [feature_names[j] for j in top_indices if scores[j] > 0]
            keywords_list.append(", ".join(top_kw))
            
        return keywords_list
    except Exception as e:
        print(f"Error TF-IDF: {e}")
        return [""] * len(df)