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


def dividir_en_chunks(texto, tamano=850, solapamiento=120):
    """Divide respetando artículos, capítulos y glosario, sin cortar palabras ni definiciones."""
    texto = limpiar_texto(texto)
    patron = (
        r"\n(?=(?:ART[ÍI]CULO\s+(?:\d+|PRIMERO|SEGUNDO|TERCERO)|"
        r"CAP[ÍI]TULO\s+[IVXLC]+|T[ÍI]TULO\s+[A-ZÁÉÍÓÚ]+|"
        r"TRANSITORIOS|ANEXO:\s*GLOSARIO|GLOSARIO|"
        r"Pol[íi]tica\s+\d+|Caso\s+\d+|\d+\.\s+¿|¿))"
    )
    bloques = re.split(patron, texto)
    chunks = []
    buffer = ""
    seccion_actual = ""

    def agregar_chunk(contenido):
        contenido = contenido.strip()
        if len(contenido) <= 50:
            return
        if seccion_actual and seccion_actual.lower() not in contenido.lower():
            contenido = f"[{seccion_actual}]\n{contenido}"
        chunks.append(contenido)

    for bloque in bloques:
        bloque = bloque.strip()
        if not bloque:
            continue

        primera_linea = bloque.splitlines()[0].strip()
        if re.match(r"^(?:ANEXO:\s*GLOSARIO|GLOSARIO)\b", primera_linea, re.IGNORECASE):
            if buffer:
                agregar_chunk(buffer)
                buffer = ""
            seccion_actual = "GLOSARIO"
        elif re.match(r"^(?:CAP[ÍI]TULO\s+[IVXLC]+|TRANSITORIOS)\b", primera_linea, re.IGNORECASE):
            if buffer:
                agregar_chunk(buffer)
                buffer = ""
            seccion_actual = primera_linea[:110]

        if len(buffer) + len(bloque) + 2 <= tamano:
            buffer = f"{buffer}\n\n{bloque}".strip()
            continue

        if buffer:
            agregar_chunk(buffer)
            buffer = ""

        if len(bloque) <= tamano:
            buffer = bloque
        else:
            inicio = 0
            longitud = len(bloque)
            while inicio < longitud:
                fin = min(inicio + tamano, longitud)
                if fin < longitud:
                    min_corte = inicio + int(tamano * 0.4)
                    corte = bloque.rfind("\n", min_corte, fin)
                    if corte == -1:
                        corte = bloque.rfind(".", min_corte, fin)
                    if corte == -1:
                        corte = bloque.rfind(" ", min_corte, fin)
                    if corte != -1:
                        fin = corte + 1

                agregar_chunk(bloque[inicio:fin])

                if fin >= longitud:
                    break

                if bloque[fin - 1] == "\n":
                    inicio = fin
                else:
                    nuevo_inicio = max(fin - solapamiento, inicio + 1)
                    espacio = bloque.find(" ", nuevo_inicio, fin)
                    if espacio != -1:
                        nuevo_inicio = espacio + 1
                    inicio = nuevo_inicio if nuevo_inicio > inicio else fin

    if buffer:
        agregar_chunk(buffer)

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