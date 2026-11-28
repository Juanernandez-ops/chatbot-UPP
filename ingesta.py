# ingesta.py
import os
import re
import fitz  # PyMuPDF
import chromadb
from sentence_transformers import SentenceTransformer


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


def limpiar_texto(texto):
    texto = texto.replace("\r\n", "\n").replace("\r", "\n")
    texto = re.sub(r"[ \t]+", " ", texto)
    texto = re.sub(r"\n{3,}", "\n\n", texto)
    return texto.strip()


def dividir_en_chunks(texto, tamano=650, solapamiento=100):
    """Divide respetando encabezados normativos (ARTÍCULO, CAPÍTULO, Política, Caso, Pregunta)."""
    texto = limpiar_texto(texto)
    patron = (
        r"\n(?=(?:ART[ÍI]CULO\s+\d+|CAP[ÍI]TULO\s+[IVXLC]+|"
        r"Pol[íi]tica\s+\d+|Caso\s+\d+|\d+\.\s+¿|¿))"
    )
    bloques = re.split(patron, texto)
    chunks = []
    buffer = ""

    for bloque in bloques:
        bloque = bloque.strip()
        if not bloque:
            continue

        if len(buffer) + len(bloque) + 2 <= tamano:
            buffer = f"{buffer}\n\n{bloque}".strip()
            continue

        if len(buffer) > 50:
            chunks.append(buffer)
            buffer = ""

        if len(bloque) <= tamano:
            buffer = bloque
        else:
            # Subdividir bloques largos con protección contra bucles infinitos
            inicio = 0
            longitud = len(bloque)
            while inicio < longitud:
                fin = min(inicio + tamano, longitud)
                if fin < longitud:
                    corte = max(
                        bloque.rfind(".", inicio, fin),
                        bloque.rfind("\n", inicio, fin),
                    )
                    if corte > inicio + int(tamano * 0.4):
                        fin = corte + 1

                sub = bloque[inicio:fin].strip()
                if len(sub) > 50:
                    chunks.append(sub)

                if fin >= longitud:
                    break
                inicio = max(fin - solapamiento, inicio + 1)

    if len(buffer) > 50:
        chunks.append(buffer)

    return chunks


def construir_base_vectorial(carpeta_data="data", ruta_db="./chroma_db"):
    if not os.path.isdir(carpeta_data):
        print(f"❌ No existe la carpeta '{carpeta_data}'.")
        return

    documentos = sorted(
        f for f in os.listdir(carpeta_data) if f.endswith((".txt", ".pdf"))
    )
    if not documentos:
        print(f"❌ No se encontraron archivos .txt o .pdf en '{carpeta_data}/'.")
        return

    print(f"1. Se encontraron {len(documentos)} documentos para procesar:")
    chunks_totales = []

    for doc in documentos:
        ruta_completa = os.path.join(carpeta_data, doc)
        texto = extraer_texto(ruta_completa)
        chunks = dividir_en_chunks(texto)
        print(f"   - {doc}: {len(chunks)} fragmentos")
        for c in chunks:
            chunks_totales.append({"texto": c, "fuente": doc})

    print(f"2. Total de fragmentos generados: {len(chunks_totales)}")

    print("3. Generando embeddings...")
    modelo = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
    textos = [c["texto"] for c in chunks_totales]
    embeddings = modelo.encode(
        textos,
        show_progress_bar=True,
        normalize_embeddings=True,
    ).tolist()

    print("4. Guardando en ChromaDB (espacio COSINE)...")
    cliente = chromadb.PersistentClient(path=ruta_db)
    try:
        cliente.delete_collection("reglamento_upp")
    except Exception:
        pass

    coleccion = cliente.create_collection(
        name="reglamento_upp",
        metadata={"hnsw:space": "cosine"},
    )

    ids = [f"chunk_{i}" for i in range(len(textos))]
    metadatos = [
        {"fuente": c["fuente"], "chunk": i} for i, c in enumerate(chunks_totales)
    ]

    lote = 100
    for i in range(0, len(textos), lote):
        coleccion.add(
            ids=ids[i : i + lote],
            documents=textos[i : i + lote],
            embeddings=embeddings[i : i + lote],
            metadatas=metadatos[i : i + lote],
        )

    print(f"✅ Base vectorial creada con éxito: {coleccion.count()} fragmentos (hnsw:space=cosine).")


if __name__ == "__main__":
    construir_base_vectorial("data", "./chroma_db")