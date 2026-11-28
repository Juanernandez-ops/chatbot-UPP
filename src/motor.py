# src/motor.py
import json
import os
import chromadb
from dotenv import load_dotenv
from google import genai
from google.genai import types
from sentence_transformers import SentenceTransformer, util

load_dotenv()


class MotorChatbot:
    def __init__(
        self,
        ruta_faq="data/faq.json",
        ruta_db="./chroma_db",
        umbral_faq=0.80,
        umbral_pdf=0.46,
        top_k=5,
    ):
        self.umbral_faq = umbral_faq
        self.umbral_pdf = umbral_pdf
        self.top_k = top_k
        self.modelo = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")

        api_key = os.getenv("GEMINI_API_KEY", "").strip()
        self.api_key_configurada = bool(api_key)
        if not self.api_key_configurada:
            print("❌ ADVERTENCIA CRÍTICA: GEMINI_API_KEY no está configurada.")

        # v1beta es obligatorio para system_instruction en gemini-2.5-flash; timeout 25s
        self.cliente_ia = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(timeout=25000, api_version="v1beta"),
        )

        modelo_principal = os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip()
        modelo_respaldo = os.getenv("GEMINI_FALLBACK_MODEL", "gemini-2.5-flash-lite").strip()

        if modelo_principal == "gemini-3.8-flash":
            print("⚠️ ADVERTENCIA: GEMINI_MODEL en entorno apunta a 'gemini-3.8-flash' (solo 20 req/día en Free Tier).")

        self.modelos_ia = list(dict.fromkeys([m for m in [modelo_principal, modelo_respaldo] if m]))
        self.modelos_agotados = set()

        self.faq = self._cargar_faq(ruta_faq)
        self.variantes = []
        self.respuestas = []
        self.temas = []
        self._construir_indice()

        self.chroma_space = "desconocido"
        print("🔍 Iniciando conexión con la base de datos...")
        try:
            ruta_absoluta_db = os.path.abspath(ruta_db)
            self.cliente = chromadb.PersistentClient(path=ruta_absoluta_db)
            self.coleccion = self.cliente.get_collection("reglamento_upp")
            self.chroma_space = (self.coleccion.metadata or {}).get("hnsw:space", "l2")
            print(
                f"✅ Base de datos conectada. Documentos disponibles: {self.coleccion.count()} "
                f"| espacio={self.chroma_space}"
            )
            if self.chroma_space != "cosine":
                print("⚠️ ADVERTENCIA: chroma_db no usa espacio 'cosine'. Ejecuta 'python ingesta.py' y sube chroma_db/.")
            self.pdf_disponible = True
        except Exception as e:
            print(f"❌ ERROR al conectar con la base: {e}")
            self.pdf_disponible = False

    def estado_salud(self):
        return {
            "status": "ok" if (self.pdf_disponible and self.api_key_configurada) else "degraded",
            "api_key_configurada": self.api_key_configurada,
            "modelos_configurados": self.modelos_ia,
            "modelos_agotados": sorted(self.modelos_agotados),
            "faq_variantes": len(self.variantes),
            "chroma_disponible": self.pdf_disponible,
            "chroma_docs": self.coleccion.count() if self.pdf_disponible else 0,
            "chroma_space": self.chroma_space,
            "umbral_faq": self.umbral_faq,
            "umbral_pdf": self.umbral_pdf,
            "top_k": self.top_k,
        }

    def _cargar_faq(self, ruta):
        with open(ruta, "r", encoding="utf-8") as f:
            return json.load(f)

    def _construir_indice(self):
        for item in self.faq:
            for variante in item["variantes"]:
                self.variantes.append(variante)
                self.respuestas.append(item["respuesta"])
                self.temas.append(item.get("categoria", "General"))
        self.embeddings = self.modelo.encode(
            self.variantes,
            convert_to_tensor=True,
            normalize_embeddings=True,
        )

    def _buscar_en_faq(self, pregunta):
        emb = self.modelo.encode(
            pregunta,
            convert_to_tensor=True,
            normalize_embeddings=True,
        )
        similitudes = util.cos_sim(emb, self.embeddings)[0]
        idx = similitudes.argmax().item()
        score = similitudes[idx].item()

        if score >= self.umbral_faq:
            return {
                "respuesta": self.respuestas[idx],
                "similitud": round(score, 3),
                "tema": self.temas[idx],
                "fuente": "FAQ Rápido",
                "modelo": "FAQ",
            }
        return None

    def _contextualizar_consulta(self, pregunta, historial):
        """En preguntas cortas o de seguimiento, agrega la última pregunta del alumno para mejorar la búsqueda RAG."""
        if not historial:
            return pregunta

        palabras = pregunta.split()
        p_lower = pregunta.lower()
        pistas_seguimiento = (
            "eso", "esto", "esa", "ese", "lo ", "la ", "dura", "pasa si",
            "entonces", "cuanto", "cuánto", "como", "cómo", "y si", "apruebo",
        )
        es_seguimiento = len(palabras) <= 6 or any(p in p_lower for p in pistas_seguimiento)
        if not es_seguimiento:
            return pregunta

        for msg in reversed(historial):
            if msg.get("role") == "user" and msg.get("content"):
                return f"{msg['content']} {pregunta}"
        return pregunta

    def _llamar_ia(self, prompt_sistema, prompt_usuario):
        """Llama a Gemini con respaldo automático y circuit-breaker ante cuota diaria agotada."""
        ultimo_error = None
        for modelo_nombre in self.modelos_ia:
            if modelo_nombre in self.modelos_agotados:
                continue
            try:
                respuesta = self.cliente_ia.models.generate_content(
                    model=modelo_nombre,
                    contents=prompt_usuario,
                    config=types.GenerateContentConfig(
                        system_instruction=prompt_sistema,
                        temperature=0.1,
                        max_output_tokens=450,
                    ),
                )
                if respuesta and respuesta.text:
                    return respuesta.text.strip(), modelo_nombre
            except Exception as e:
                ultimo_error = e
                msg = str(e)
                print(f"❌ Error con Gemini ({modelo_nombre}): {msg}")
                if "RESOURCE_EXHAUSTED" in msg and "PerDay" in msg:
                    print(f"⛔ Marcando {modelo_nombre} como agotado por el resto del día.")
                    self.modelos_agotados.add(modelo_nombre)

        raise ultimo_error if ultimo_error else RuntimeError("No hay modelos de Gemini disponibles")

    def _buscar_en_documentos(self, pregunta, historial):
        if not self.pdf_disponible:
            return None

        consulta_busqueda = self._contextualizar_consulta(pregunta, historial)
        emb_pregunta = self.modelo.encode(
            consulta_busqueda,
            normalize_embeddings=True,
        )

        resultados = self.coleccion.query(
            query_embeddings=[emb_pregunta.tolist()],
            n_results=self.top_k,
            include=["documents", "distances"],
        )

        docs = resultados.get("documents", [[]])[0]
        dists = resultados.get("distances", [[]])[0]
        if not docs:
            return None

        candidatos = []
        for doc, dist in zip(docs, dists):
            if self.chroma_space == "cosine":
                sim = max(0.0, min(1.0, 1.0 - float(dist)))
            else:
                emb_doc = self.modelo.encode(doc, normalize_embeddings=True)
                sim = float(util.cos_sim(emb_pregunta, emb_doc).item())
            candidatos.append((sim, doc))

        candidatos.sort(key=lambda x: x[0], reverse=True)
        mejor_similitud, mejor_documento = candidatos[0]

        if mejor_similitud < self.umbral_pdf:
            return None

        fragmentos_relevantes = [
            doc for sim, doc in candidatos if sim >= (self.umbral_pdf - 0.05)
        ][: self.top_k]
        contexto_reglamento = "\n\n---\n\n".join(fragmentos_relevantes)

        print(f"🤖 Generando respuesta con IA (RAG top-{len(fragmentos_relevantes)}, sim={mejor_similitud:.3f})...")

        prompt_sistema = (
            "Eres el asistente académico oficial de la Universidad Politécnica de Pachuca (UPP). "
            "Responde de forma clara, precisa y amigable usando EXCLUSIVAMENTE los fragmentos del reglamento proporcionados. "
            "Cita el artículo o política cuando aparezca en el texto. "
            "Si la pregunta es sobre otra universidad, temas personales del SIIUPP o no está respondida en los fragmentos, "
            "indica amablemente que no cuentas con esa información y sugiere acudir a Control Escolar o a la Coordinación Académica. "
            "Nunca inventes datos, cifras ni artículos."
        )

        contexto_historial = ""
        for msg in (historial or [])[-4:]:
            rol = "Alumno" if msg.get("role") == "user" else "Asistente"
            contexto_historial += f"{rol}: {msg.get('content', '')}\n"

        prompt_usuario = (
            f"Historial reciente:\n{contexto_historial or 'Sin historial previo.'}\n\n"
            f"Fragmentos oficiales de la UPP:\n{contexto_reglamento}\n\n"
            f"Pregunta actual del alumno: {pregunta}"
        )

        try:
            texto_final, modelo_usado = self._llamar_ia(prompt_sistema, prompt_usuario)
            print(f"✅ Respuesta generada con {modelo_usado}")
            return {
                "respuesta": texto_final,
                "similitud": round(mejor_similitud, 3),
                "tema": "Respuesta Inteligente",
                "fuente": "Reglamento Oficial",
                "modelo": modelo_usado,
            }
        except Exception:
            print("⚠️ IA falló en todos los modelos. Usando Plan B (texto crudo)...")
            texto_respaldo = (
                mejor_documento[:800] + "..."
                if len(mejor_documento) > 800
                else mejor_documento
            )
            return {
                "respuesta": f"**Información encontrada en el reglamento:**\n\n{texto_respaldo}",
                "similitud": round(mejor_similitud, 3),
                "tema": "Reglamento (Texto Directo)",
                "fuente": "Reglamento Oficial",
                "modelo": "Plan B",
            }

    def responder(self, pregunta_usuario, historial=None):
        historial = historial or []

        # 1. FAQ rápido
        res_faq = self._buscar_en_faq(pregunta_usuario)
        if res_faq:
            return res_faq

        # 2. RAG sobre reglamento y documentos de tutorías (con contextualización de historial)
        res_doc = self._buscar_en_documentos(pregunta_usuario, historial)
        if res_doc:
            return res_doc

        # 3. Fuera de dominio / sin coincidencia
        return {
            "respuesta": (
                "No encontré información específica sobre esa consulta en el reglamento vigente. "
                "Te recomiendo contactar a Control Escolar o a tu Coordinación Académica."
            ),
            "similitud": 0.0,
            "tema": "Sin coincidencia",
            "fuente": "Ninguna",
            "modelo": "N/A",
        }