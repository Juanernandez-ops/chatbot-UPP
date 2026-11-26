# ingesta.py
import fitz  # PyMuPDF
import chromadb
from sentence_transformers import SentenceTransformer
import os

def extraer_texto(ruta):
    if ruta.endswith(".txt"):
        with open(ruta, "r", encoding="utf-8") as f:
            return f.read()
    elif ruta.endswith(".pdf"):
        doc = fitz.open(ruta)
        texto = ""
        for pagina in doc:
            texto += pagina.get_text("text") + "\n"
        doc.close()
        return texto
    return ""

def dividir_en_chunks(texto, tamano=1200, solapamiento=200):
    chunks = []
    inicio = 0
    while inicio < len(texto):
        fin = inicio + tamano
        if fin < len(texto):
            # Buscamos el último punto o salto de línea para no cortar oraciones
            ultimo_punto = texto.rfind('.', inicio, fin)
            ultimo_salto = texto.rfind('\n', inicio, fin)
            corte = max(ultimo_punto, ultimo_salto)
            if corte > inicio:
                fin = corte + 1
                
        chunk = texto[inicio:fin].strip()
        if len(chunk) > 50:
            chunks.append(chunk)
        inicio = fin - solapamiento
    return chunks

def construir_base_vectorial(carpeta_data="data", ruta_db="./chroma_db"):
    # Buscar todos los .txt y .pdf en la carpeta data
    documentos = [f for f in os.listdir(carpeta_data) if f.endswith(('.txt', '.pdf'))]
    
    if not documentos:
        print("❌ No se encontraron archivos .txt o .pdf en la carpeta data/.")
        return
        
    print(f"1. Se encontraron {len(documentos)} documentos para procesar.")
    chunks_totales = []
    
    for doc in documentos:
        ruta_completa = os.path.join(carpeta_data, doc)
        print(f"   - Leyendo: {doc}")
        texto = extraer_texto(ruta_completa)
        chunks = dividir_en_chunks(texto)
        for c in chunks:
            chunks_totales.append({"texto": c, "fuente": doc})
            
    print(f"2. Total de fragmentos generados: {len(chunks_totales)}")
    
    print("3. Generando vectores (esto puede tardar un poco)...")
    modelo = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')
    textos = [c["texto"] for c in chunks_totales]
    embeddings = modelo.encode(textos, show_progress_bar=True).tolist()
    
    print("4. Guardando en la base de datos vectorial...")
    cliente = chromadb.PersistentClient(path=ruta_db)
    try:
        cliente.delete_collection("reglamento_upp")
    except:
        pass
    coleccion = cliente.create_collection("reglamento_upp")
    
    ids = [f"chunk_{i}" for i in range(len(textos))]
    metadatos = [{"fuente": c["fuente"], "chunk": i} for i, c in enumerate(chunks_totales)]
    
    lote = 100
    for i in range(0, len(textos), lote):
        coleccion.add(
            ids=ids[i:i+lote],
            documents=textos[i:i+lote],
            embeddings=embeddings[i:i+lote],
            metadatas=metadatos[i:i+lote]
        )
    print("✅ ¡Base de conocimiento creada con éxito! Ya puedes usar el chatbot.")

if __name__ == "__main__":
    construir_base_vectorial("data")