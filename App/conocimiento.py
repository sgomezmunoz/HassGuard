"""Base de conocimiento del agente de enfermedades del aguacate (RAG con arnés).

Adapta el arnés de `Taller_MNIST/Proyecto_Local/agentes.py` a varios documentos: todos los
PDF de `documentos/` (AGROSAVIA, ICA, IICA, Tamayo 2007 y los que suba el usuario) se
indexan en una sola colección de Chroma (distancia coseno) que se guarda en
`indices_conocimiento/`, junto con un manifiesto JSON con el sha256 de cada PDF indexado.
Así cada documento se procesa una sola vez y los siguientes arranques cargan el índice.

El modelo solo responde con lo que dicen los documentos y cita archivo y página; si la
respuesta no está, contesta que no tiene información (tres filtros deterministas).

Requisitos (LangChain 0.3; `langchain.chains` falla en Python 3.14, usar 3.12/3.13):
    pip install "langchain>=0.3,<0.4" "langchain-community>=0.3,<0.4" \
        "langchain-ollama>=0.2,<0.4" chromadb pypdf
y Ollama corriendo (por defecto en http://localhost:11434) con los modelos:
    ollama pull qwen2.5:1.5b
    ollama pull nomic-embed-text
Importar este módulo solo requiere gradio: LangChain se importa al usarlo.
"""
import functools
import hashlib
import json
import os
import re
import shutil
import threading
import traceback
import unicodedata
import urllib.request
from types import SimpleNamespace

import gradio as gr


def _url_ollama():
    url = os.environ.get("OLLAMA_BASE_URL") or os.environ.get("OLLAMA_HOST") or "localhost:11434"
    if url.startswith("0.0.0.0"):
        url = url.replace("0.0.0.0", "localhost", 1)  # OLLAMA_HOST suele ser la IP de escucha
    return url if url.startswith("http") else f"http://{url}"


OLLAMA_URL = _url_ollama()
MODELO_EMBEDDINGS = "nomic-embed-text"
MODELO_RAG = "qwen2.5:1.5b"  # llama3.2:1b responde "no hay información" a todo con este arnés
CARPETA = os.path.dirname(os.path.abspath(__file__))
CARPETA_DOCUMENTOS = os.path.join(CARPETA, "documentos")
CARPETA_INDICE = os.path.join(CARPETA, "indices_conocimiento")
MANIFIESTO = os.path.join(CARPETA_INDICE, "manifiesto.json")
COLECCION = "conocimiento_aguacate"
TAMANO_FRAGMENTO = 1000
SOLAPAMIENTO = 150
MIN_CARACTERES = 200   # fragmentos más cortos (títulos, índices, portadas) no se indexan
VERSION_INDICE = 2     # subirla al cambiar cómo se fragmenta: el índice viejo se reconstruye
LOTE = 16              # fragmentos por llamada a los embeddings (para la barra de progreso)
K_CANDIDATOS = 12      # fragmentos que se piden a Chroma por similitud
K_FRAGMENTOS = 5       # fragmentos que pasan al contexto tras reordenar
# Arnés (harness) del RAG: umbrales calibrados con nomic-embed-text y distancia coseno
# Medido con 16 preguntas del tema (máx. 0,356) y 14 ajenas (mín. 0,332): las distribuciones se
# solapan en preguntas agrícolas generales (tomate, café, fotosíntesis), así que el umbral solo
# corta lo claramente ajeno sin rechazar preguntas del tema; lo demás lo frenan los filtros 2 y 3.
UMBRAL_DISTANCIA = 0.38   # fragmento más cercano más lejos que esto => fuera del tema
MIN_TERMINOS = 0.5        # fracción de términos de la pregunta que deben aparecer en el contexto
MIN_SOPORTE = 0.7         # fracción de términos de la respuesta respaldados por el contexto
SIN_INFORMACION = "No tengo información sobre esto en los documentos cargados."
DESCRIPCION_INICIAL = "Documento público inicial (AGROSAVIA / ICA / IICA)."
PAQUETES = ('python -m pip install "langchain>=0.3,<0.4" "langchain-community>=0.3,<0.4" '
            '"langchain-ollama>=0.2,<0.4" chromadb pypdf')

# Índice cargado (la app es local y de un solo usuario)
_estado = {"chroma": None, "indexando": False, "error_indexado": None}
# Un solo escritor a la vez sobre Chroma y el manifiesto: el indexado al arrancar corre en
# un hilo y puede coincidir con "Indexar documentos" o "Agregar PDF" desde la interfaz.
_bloqueo_indice = threading.RLock()


def con_errores(fn):
    """Convierte cualquier error en un mensaje visible en la web."""
    @functools.wraps(fn)  # conserva la firma para que Gradio inyecte gr.Progress
    def envoltura(*args):
        try:
            return fn(*args)
        except gr.Error:
            raise
        except ImportError as e:
            raise gr.Error(f"Falta instalar paquetes de LangChain ({e.name}). Ejecutá: {PAQUETES}")
        except Exception as e:
            traceback.print_exc()
            raise gr.Error(f"{type(e).__name__}: {e}")
    return envoltura


# ------------------------------------------------------------
# 1. Conexión con Ollama
# ------------------------------------------------------------
def modelos_ollama(timeout=3):
    """Lista los modelos instalados en Ollama (falla si Ollama no responde)."""
    with urllib.request.urlopen(f"{OLLAMA_URL}/api/tags", timeout=timeout) as respuesta:
        return [m["name"] for m in json.load(respuesta)["models"]]


def verificar_conexion():
    try:
        modelos = modelos_ollama()
    except Exception as e:
        return (f"❌ No se pudo conectar con Ollama en `{OLLAMA_URL}` ({e}). "
                "Abrí una terminal y ejecutá `ollama serve`.", gr.update())
    chat = [m for m in modelos if "embed" not in m]
    faltan = [m for m in (MODELO_RAG, MODELO_EMBEDDINGS)
              if m not in modelos and f"{m}:latest" not in modelos]
    aviso = f"\n\n⚠️ Faltan modelos: {', '.join(f'`ollama pull {m}`' for m in faltan)}" if faltan else ""
    valor = MODELO_RAG if MODELO_RAG in chat else (chat[0] if chat else None)
    return (f"✅ Ollama conectado en `{OLLAMA_URL}`. Modelos: {', '.join(modelos)}{aviso}",
            gr.update(choices=chat, value=valor))


MAX_TOKENS_RESPUESTA = 450


def crear_llm(modelo, temperatura=0.1):
    from langchain_ollama import ChatOllama
    # num_predict limita la respuesta: con contexto largo los modelos chicos a veces entran en
    # un bucle de repetición y generan sin fin (se observó una consulta colgada 25 min).
    return ChatOllama(model=modelo or MODELO_RAG, temperature=temperatura, base_url=OLLAMA_URL,
                      num_predict=MAX_TOKENS_RESPUESTA, repeat_penalty=1.15)


def crear_embeddings():
    from langchain_ollama import OllamaEmbeddings
    return OllamaEmbeddings(model=MODELO_EMBEDDINGS, base_url=OLLAMA_URL)


# ------------------------------------------------------------
# 2. Índice persistente de varios documentos
# ------------------------------------------------------------
def _huella(ruta):
    """sha256 del PDF: identifica el documento aunque cambie de nombre."""
    h = hashlib.sha256()
    with open(ruta, "rb") as f:
        for bloque in iter(lambda: f.read(1 << 20), b""):
            h.update(bloque)
    return h.hexdigest()


def leer_manifiesto():
    """{sha256: {"nombre", "descripcion", "paginas", "fragmentos"}} de los PDF ya indexados.
    Un manifiesto de otra versión del índice cuenta como vacío (hay que reindexar)."""
    if not os.path.exists(MANIFIESTO):
        return {}
    with open(MANIFIESTO, encoding="utf-8") as f:
        datos = json.load(f)
    if datos.get("version") != VERSION_INDICE:
        return {}
    return datos["documentos"]


def _guardar_manifiesto(manifiesto):
    os.makedirs(CARPETA_INDICE, exist_ok=True)
    temporal = MANIFIESTO + ".tmp"
    with open(temporal, "w", encoding="utf-8") as f:
        json.dump({"version": VERSION_INDICE, "documentos": manifiesto}, f, ensure_ascii=False, indent=2)
    os.replace(temporal, MANIFIESTO)  # escritura atómica: nunca queda un JSON a medias


def _abrir_indice():
    """Abre (o crea) la colección de Chroma en disco; se reutiliza mientras viva la app.
    Si la colección tiene datos que el manifiesto no respalda (versión vieja o manifiesto
    perdido), se vacía para reconstruirla desde cero."""
    if _estado["chroma"] is not None:
        return _estado["chroma"]
    with _bloqueo_indice:
        if _estado["chroma"] is not None:  # otro hilo lo abrió mientras esperábamos
            return _estado["chroma"]
        from langchain_community.vectorstores import Chroma
        os.makedirs(CARPETA_INDICE, exist_ok=True)

        def abrir():
            return Chroma(collection_name=COLECCION, embedding_function=crear_embeddings(),
                          persist_directory=CARPETA_INDICE,
                          collection_metadata={"hnsw:space": "cosine"})

        chroma = abrir()
        if not leer_manifiesto() and chroma._collection.count() > 0:
            chroma.delete_collection()
            chroma = abrir()
            _guardar_manifiesto({})
        _estado["chroma"] = chroma
    return _estado["chroma"]


def _fragmentar(ruta, nombre):
    """Lee el PDF y lo parte en fragmentos con metadatos `source` (nombre) y `page`."""
    from langchain_community.document_loaders import PyPDFLoader
    from langchain.text_splitter import RecursiveCharacterTextSplitter

    paginas = PyPDFLoader(ruta).load()  # un Document por página
    fragmentos = RecursiveCharacterTextSplitter(
        chunk_size=TAMANO_FRAGMENTO, chunk_overlap=SOLAPAMIENTO
    ).split_documents(paginas)
    # Los fragmentos cortos (títulos de capítulo, índices) quedan muy cerca de cualquier
    # pregunta sobre aguacate y desplazan a los fragmentos con contenido: se descartan.
    fragmentos = [d for d in fragmentos if len(d.page_content.strip()) >= MIN_CARACTERES]
    for d in fragmentos:
        d.metadata = {"source": nombre, "page": int(d.metadata.get("page", 0))}
    return paginas, fragmentos


def _indexar_pdf(ruta, huella, fragmentos, avance):
    """Calcula los embeddings por lotes (en CPU ~0,6 s por fragmento). Los ids son fijos
    (huella + número), así que si se interrumpe y se repite no quedan duplicados."""
    chroma = _abrir_indice()
    for i in range(0, len(fragmentos), LOTE):
        avance(i, len(fragmentos))
        lote = fragmentos[i:i + LOTE]
        chroma.add_documents(lote, ids=[f"{huella[:16]}_{i + j}" for j in range(len(lote))])


def _sin_progreso(*args, **kwargs):
    pass


def listar_documentos():
    """Markdown con los documentos indexados."""
    manifiesto = leer_manifiesto()
    aviso = ""
    if _estado["indexando"]:
        aviso = ("⏳ **Indexando los documentos en segundo plano** (la primera vez tarda unos 8 "
                 "minutos en CPU). Recargá la página para ver el avance.\n\n")
    elif _estado["error_indexado"]:
        aviso = (f"⚠️ No se pudieron indexar los documentos automáticamente: {_estado['error_indexado']}. "
                 "Revisá que Ollama esté corriendo y apretá **Indexar documentos**.\n\n")
    if not manifiesto:
        return aviso + "Todavía no hay documentos indexados."
    filas = [f"- **{d['nombre']}** · {d['paginas']} páginas, {d['fragmentos']} fragmentos · *{d['descripcion']}*"
             for d in sorted(manifiesto.values(), key=lambda d: d["nombre"].lower())]
    return aviso + f"📚 **{len(filas)} documentos indexados:**\n\n" + "\n".join(filas)


def iniciar_indexado_inicial():
    """Al arrancar la app, indexa en un hilo los PDF de `documentos/` que falten (los 7
    originales vienen en el repo). Si el índice ya está calculado, solo lo carga del disco.
    Un fallo (p. ej. Ollama apagado) no detiene la app: se muestra en la lista de documentos."""
    def tarea():
        _estado["indexando"], _estado["error_indexado"] = True, None
        try:
            indexar_documentos()
        except Exception as error:
            _estado["error_indexado"] = str(error) or type(error).__name__
            traceback.print_exc()
        finally:
            _estado["indexando"] = False

    hilo = threading.Thread(target=tarea, name="indexado-inicial", daemon=True)
    hilo.start()
    return hilo


def indexar_documentos(progreso=None):
    """Indexa cada PDF de `documentos/` que no esté en el manifiesto y carga el índice
    existente. `progreso(fraccion, desc=...)` es opcional (p. ej. gr.Progress)."""
    with _bloqueo_indice:
        return _indexar_documentos(progreso)


def _indexar_documentos(progreso):
    progreso = progreso or _sin_progreso
    os.makedirs(CARPETA_DOCUMENTOS, exist_ok=True)
    manifiesto = leer_manifiesto()
    pendientes = []
    for nombre in sorted(os.listdir(CARPETA_DOCUMENTOS)):
        ruta = os.path.join(CARPETA_DOCUMENTOS, nombre)
        if nombre.lower().endswith(".pdf") and os.path.isfile(ruta):
            huella = _huella(ruta)
            if huella not in manifiesto and huella not in {h for h, _, _ in pendientes}:
                pendientes.append((huella, nombre, ruta))

    _abrir_indice()  # carga el índice del disco aunque no haya nada nuevo
    if not pendientes:
        _estado["error_indexado"] = None  # un reintento exitoso borra el error del arranque
        progreso(1.0, desc="Índice ya calculado: cargado del disco")
        return listar_documentos()

    nuevos, sin_texto = [], []
    for n, (huella, nombre, ruta) in enumerate(pendientes):
        progreso(n / len(pendientes), desc=f"Leyendo {nombre}")
        paginas, fragmentos = _fragmentar(ruta, nombre)
        if not fragmentos:
            sin_texto.append(nombre)
            continue

        def avance(i, total, n=n, nombre=nombre):
            progreso((n + i / total) / len(pendientes),
                     desc=f"{nombre} ({n + 1}/{len(pendientes)}): {i}/{total} fragmentos")

        _indexar_pdf(ruta, huella, fragmentos, avance)
        # El manifiesto se actualiza al terminar cada PDF: si se corta, solo se repite ese.
        manifiesto[huella] = {"nombre": nombre, "descripcion": DESCRIPCION_INICIAL,
                              "paginas": len(paginas), "fragmentos": len(fragmentos)}
        _guardar_manifiesto(manifiesto)
        nuevos.append(nombre)
    _estado["error_indexado"] = None
    progreso(1.0, desc="Índice actualizado")
    aviso = (f"\n\n⚠️ Sin texto extraíble (¿escaneados?): {', '.join(sin_texto)}" if sin_texto else "")
    return f"✅ Indexados ahora: {', '.join(nuevos) or 'ninguno'}.{aviso}\n\n{listar_documentos()}"


def agregar_pdf(archivo, descripcion, progreso=gr.Progress()):
    """Sube un PDF nuevo a `documentos/` (con descripción obligatoria) y lo indexa."""
    if not descripcion or not descripcion.strip():
        raise gr.Error("La descripción no puede estar vacía: escribí para qué sirve el documento.")
    if archivo is None:
        raise gr.Error("Subí un archivo PDF.")
    ruta = archivo if isinstance(archivo, str) else archivo.name
    if not ruta.lower().endswith(".pdf"):
        raise gr.Error("El archivo no es un PDF válido. Subí solo archivos .pdf.")

    with _bloqueo_indice:
        return _agregar_pdf(ruta, descripcion, progreso)


def _agregar_pdf(ruta, descripcion, progreso):
    nombre = os.path.basename(ruta)
    huella = _huella(ruta)
    manifiesto = leer_manifiesto()
    if huella in manifiesto:
        return f"ℹ️ Ese PDF ya estaba indexado como **{manifiesto[huella]['nombre']}**.\n\n{listar_documentos()}"
    destino = os.path.join(CARPETA_DOCUMENTOS, nombre)
    if os.path.exists(destino) and _huella(destino) != huella:
        raise gr.Error(f"Ya existe otro documento llamado {nombre}. Renombrá el PDF y volvé a subirlo.")

    progreso(0, desc=f"Leyendo {nombre}")
    paginas, fragmentos = _fragmentar(ruta, nombre)
    if not fragmentos:
        raise gr.Error("No se pudo extraer texto del PDF (¿es una imagen escaneada?).")
    os.makedirs(CARPETA_DOCUMENTOS, exist_ok=True)
    if os.path.abspath(ruta) != os.path.abspath(destino):
        shutil.copyfile(ruta, destino)
    _indexar_pdf(destino, huella, fragmentos,
                 lambda i, total: progreso(i / total, desc=f"Calculando embeddings: {i}/{total} fragmentos"))
    manifiesto[huella] = {"nombre": nombre, "descripcion": descripcion.strip(),
                          "paginas": len(paginas), "fragmentos": len(fragmentos)}
    _guardar_manifiesto(manifiesto)
    return (f"✅ **{nombre}** agregado: {len(paginas)} páginas → {len(fragmentos)} fragmentos.\n\n"
            f"Descripción: *{descripcion.strip()}*\n\n{listar_documentos()}")


def indexar_desde_interfaz(progreso=gr.Progress()):
    return indexar_documentos(progreso)


# ------------------------------------------------------------
# 3. RAG con arnés: solo responde lo que está en los documentos
# ------------------------------------------------------------
# Un modelo pequeño no obedece de forma fiable "responde solo con el documento". Por eso el
# arnés no depende del prompt: filtros deterministas rodean al modelo. Antes, se piden
# K_CANDIDATOS fragmentos y se reordenan para que pasen primero los que nombran el tema.
#   0. Cultivo: si la pregunta nombra otro cultivo (café, papa...), se rechaza sin buscar;
#      los manuales mencionan otros cultivos de pasada y el modelo respondería con eso.
#   1. Distancia: si ni el fragmento más cercano se parece a la pregunta, se rechaza.
#   2. Términos: los términos clave de la pregunta deben aparecer en los fragmentos
#      recuperados (rechaza temas cercanos pero ausentes de los documentos).
#   2b. Términos distintivos: cada término que nombra el tema concreto (p. ej. "boeremia",
#      sin las palabras genéricas del dominio) debe aparecer en los fragmentos.
#   3. Soporte: los términos de la respuesta deben estar en los fragmentos; si el modelo
#      agregó datos propios, se descarta su respuesta.
PALABRAS_VACIAS = set(
    "que es un una el la los las de del en y a para por con como cual cuales cuanto cuantos "
    "cuantas quien quienes se su sus lo al o e son tiene tienen hay dice dicen sobre acerca "
    "funciona sirve significa define establece segun ser esta este esto estos estas".split()
)
# Palabras del dominio que casi cualquier pregunta trae y no identifican el tema (filtro 2b)
TERMINOS_GENERICOS = set(
    "aguacate aguacates hass cultivo cultivos controla controlar control maneja manejar manejo "
    "combate combatir trata tratar tratamiento enfermedad enfermedades planta plantas arbol "
    "arboles hoja hojas fruto frutos recomienda recomendaciones sintomas causa causada "
    "previene prevenir prevencion evita evitar aplica aplicar hace hacer debe deben usa usar "
    "puede pueden recomendable mejor".split()
)
PROMPT_RAG = """Responde la PREGUNTA usando SOLO el CONTEXTO. No agregues datos que no estén en el contexto.
Reglas:
- La respuesta debe tratar EXACTAMENTE de la enfermedad, plaga o tema que nombra la PREGUNTA.
- El CONTEXTO puede traer fragmentos sobre otras plagas o enfermedades: IGNÓRALOS y no mezcles
  su información (por ejemplo, no atribuyas a una enfermedad el agente causal o el manejo de otra).
- Si ningún fragmento habla de ese tema, o no dice lo que se pregunta, responde exactamente:
  NO_HAY_INFORMACION

CONTEXTO:
{contexto}

PREGUNTA: {pregunta}

RESPUESTA:"""


def _normalizar(texto):
    """Minúsculas, sin tildes ni signos: para comparar texto de forma tolerante."""
    texto = unicodedata.normalize("NFD", texto.lower())
    texto = "".join(c for c in texto if unicodedata.category(c) != "Mn")
    return re.sub(r"[^a-z0-9]+", " ", texto).strip()


def _terminos(texto, min_largo=3):
    return [w for w in _normalizar(texto).split() if w not in PALABRAS_VACIAS and len(w) >= min_largo]


def _fraccion_en_contexto(texto, contexto, min_largo=3):
    """Fracción de términos de `texto` que aparecen (por raíz de 5 letras) en `contexto`."""
    terminos, base = _terminos(texto, min_largo), _normalizar(contexto)
    if not terminos:
        return None
    return sum(1 for w in terminos if w[:5] in base) / len(terminos)


def cita(doc):
    """"archivo.pdf, página N" (PyPDF numera las páginas desde 0)."""
    nombre = os.path.basename(str(doc.metadata.get("source", "documento")))
    return f"{nombre}, página {int(doc.metadata.get('page', 0)) + 1}"


def mostrar_fragmentos(docs):
    return "\n\n".join(f"**[{cita(d)}]** {d.page_content[:500]}…" for d in docs)


def terminos_distintivos(pregunta):
    """Términos de la pregunta que nombran el tema concreto (sin palabras vacías ni genéricas
    del dominio): p. ej. "boeremia" en "¿Cómo se controla la Boeremia del aguacate?"."""
    return list(dict.fromkeys(w for w in _terminos(pregunta) if w not in TERMINOS_GENERICOS))


# Nombres del mismo hongo: los documentos colombianos usan el nombre anterior del género
# (Phomopsis es la fase asexual de Diaporthe). Un término cuenta como presente si aparece
# él o un sinónimo.
SINONIMOS = {"diaporthe": ("phomopsis",), "phomopsis": ("diaporthe",)}


def _contiene(termino, texto_normalizado):
    # misma raíz de 5 letras que el filtro 2, o la de algún sinónimo
    return any(t[:5] in texto_normalizado for t in (termino, *SINONIMOS.get(termino, ())))


# Raíces que indican que un fragmento habla de manejo (desempatan entre fragmentos del tema)
RAICES_MANEJO = ("manej", "contro", "fungic", "aplic", "aspers", "poda", "cobre", "recomien")


def reordenar(encontrados, distintivos, k=K_FRAGMENTOS):
    """Pone primero los fragmentos con más términos distintivos; a igualdad, los que más
    nombran el tema y su manejo; luego el más cercano. Se queda con `k`. Los embeddings solos traen fragmentos genéricos sobre aguacate."""
    def menciones(doc):
        base = _normalizar(doc.page_content)
        return (sum(1 for w in distintivos if _contiene(w, base)),
                sum(base.count(w[:5]) for w in distintivos) + sum(base.count(r) for r in RAICES_MANEJO))

    def clave(par):
        doc, distancia = par
        presentes, veces = menciones(doc)
        return (-presentes, -veces, distancia)
    ordenados = sorted(encontrados, key=clave)
    # Si hay al menos 2 fragmentos que nombran el tema, el contexto es solo de esos: los
    # fragmentos sobre otras plagas confunden a un modelo pequeño (mezcla agentes y manejos).
    con_tema = [par for par in ordenados if menciones(par[0])[0]]
    return (con_tema if len(con_tema) >= 2 else ordenados)[:k]


def extracto_textual(docs, distintivos, maximo=2):
    """Respuesta de respaldo sin modelo: los fragmentos que nombran el tema, textuales y citados."""
    if not distintivos:
        return ""
    elegidos = [d for d in docs if all(_contiene(w, _normalizar(d.page_content)) for w in distintivos)][:maximo]
    if not elegidos:
        return ""
    partes = [f"> {' '.join(d.page_content.split())}\n>\n> — *{cita(d)}*" for d in elegidos]
    return ("📄 **Extracto textual de los documentos** (el modelo no logró resumirlos sin agregar "
            "datos propios, así que se muestra el texto original):\n\n" + "\n\n".join(partes))


def busqueda_lexica(chroma, distintivos, ya, k=K_FRAGMENTOS):
    """Búsqueda por palabras en toda la colección para los términos distintivos que los
    candidatos por embeddings no traen (p. ej. "roña": nomic-embed-text la confunde con
    otros temas). Devuelve pares (documento, distancia) con distancia 1.0 (no aplica)."""
    obtener = getattr(chroma, "get", None)
    if obtener is None or not distintivos:
        return []
    datos = obtener(include=["documents", "metadatas"])
    vistos = {d.page_content for d, _ in ya}
    extra = []
    for texto, meta in zip(datos.get("documents") or [], datos.get("metadatas") or []):
        if texto in vistos:
            continue
        base = _normalizar(texto)
        aciertos = sum(1 for w in distintivos if _contiene(w, base))
        if aciertos:
            extra.append((aciertos, SimpleNamespace(page_content=texto, metadata=meta or {})))
    extra.sort(key=lambda par: -par[0])
    return [(doc, 1.0) for _, doc in extra[:k]]


# Cultivos distintos del aguacate (normalizados, palabra completa): "papa" no rechaza "papel"
CULTIVOS_AJENOS = set(
    "cafe cafeto cafetal papa papas tomate tomates maiz arroz cacao platano banano cana frijol "
    "soya trigo cebada citricos limon mandarina mango fresa uchuva mora lulo "
    "pino pinos palma cebolla zanahoria lechuga yuca algodon tabaco vid uva manzana pera durazno".split()
)


def cultivos_ajenos(pregunta):
    """Cultivos distintos del aguacate que nombra la pregunta (palabras completas)."""
    return list(dict.fromkeys(w for w in _normalizar(pregunta).split() if w in CULTIVOS_AJENOS))


def rag_con_arnes(pregunta, llm, chroma, umbral=UMBRAL_DISTANCIA):
    """Devuelve (respuesta, detalle, aceptada). Pura lógica: no depende de Gradio."""
    ajenos = cultivos_ajenos(pregunta)
    if ajenos:
        return SIN_INFORMACION, (f"🛑 Filtro 0 (cultivo): la pregunta trata de "
                                 f"{', '.join(f'«{c}»' for c in ajenos)}, no del aguacate."), False
    candidatos = chroma.similarity_search_with_score(pregunta, k=K_CANDIDATOS)
    if not candidatos:
        return SIN_INFORMACION, "🛑 No hay documentos indexados.", False
    distancia = min(d for _, d in candidatos)  # el filtro 1 usa la mejor distancia sin reordenar
    distintivos = terminos_distintivos(pregunta)
    # Búsqueda léxica si menos de 2 candidatos nombran el tema (con uno solo, el contexto se
    # llena de fragmentos sobre otros temas y el modelo los mezcla).
    con_tema = sum(1 for d, _ in candidatos
                   if any(_contiene(w, _normalizar(d.page_content)) for w in distintivos))
    if distancia <= umbral and distintivos and con_tema < 2:
        candidatos = candidatos + busqueda_lexica(chroma, distintivos, candidatos, k=K_CANDIDATOS * 3)
    docs = [d for d, _ in reordenar(candidatos, distintivos)]
    fuentes = mostrar_fragmentos(docs)
    if distancia > umbral:
        return SIN_INFORMACION, (f"🛑 Filtro 1 (distancia): el fragmento más cercano está a "
                                 f"{distancia:.2f} > {umbral:.2f}; la pregunta no trata de los documentos."), False
    contexto = "\n\n".join(d.page_content for d in docs)

    # Filtro 2 solo cuando la pregunta no nombra un tema concreto; si lo nombra, el filtro 2b
    # (más estricto sobre el tema) lo reemplaza y las palabras genéricas no cuentan.
    cobertura = _fraccion_en_contexto(pregunta, contexto)
    if not distintivos and cobertura is not None and cobertura < MIN_TERMINOS:
        return SIN_INFORMACION, (f"🛑 Filtro 2 (términos): solo {cobertura:.0%} de los términos de la "
                                 f"pregunta aparecen en los fragmentos recuperados.\n\n{fuentes}"), False

    base = _normalizar(contexto)
    ausentes = [w for w in distintivos if not _contiene(w, base)]
    if ausentes:
        return SIN_INFORMACION, (f"🛑 Filtro 2b (términos distintivos): los fragmentos recuperados no "
                                 f"mencionan {', '.join(f'«{w}»' for w in ausentes)}; los documentos no "
                                 f"tratan ese tema.\n\n{fuentes}"), False

    crudo = llm.invoke(PROMPT_RAG.format(contexto=contexto, pregunta=pregunta)).content.strip()
    if "NO_HAY_INFORMACION" in crudo.upper().replace(" ", "_") or not crudo:
        return SIN_INFORMACION, (f"🛑 El modelo indicó que el contexto no contiene la respuesta. Si el dato sí "
                                 f"está en los documentos, el modelo puede ser demasiado pequeño para el "
                                 f"arnés: probá `{MODELO_RAG}`.\n\n{fuentes}"), False

    # Respuestas cortas o simbólicas: términos de 2 letras; sin términos, se exige que el
    # texto completo aparezca en el contexto.
    soporte = _fraccion_en_contexto(crudo, contexto, min_largo=2)
    if soporte is None:
        soporte = 1.0 if _normalizar(crudo) in _normalizar(contexto) else 0.0
    if soporte < MIN_SOPORTE:
        rechazo = (f"🛑 Filtro 3 (soporte): solo {soporte:.0%} de los términos de la respuesta "
                   f"del modelo están en los documentos, así que se descartó.")
        extracto = extracto_textual(docs, distintivos)
        if extracto:  # los documentos sí tratan el tema: se muestran tal cual, sin el modelo
            return extracto, f"{rechazo} Se muestra el texto original de los fragmentos.\n\n{fuentes}", True
        return SIN_INFORMACION, f"{rechazo}\n\n{fuentes}", False
    citas = list(dict.fromkeys(cita(d) for d in docs))  # sin repetidos, en orden de cercanía
    return crudo, (f"✅ Distancia {distancia:.2f} · términos {cobertura if cobertura is not None else 1:.0%} · "
                   f"soporte {soporte:.0%}\n\n📄 Fuentes: {'; '.join(citas)}\n\n{fuentes}"), True


def pregunta_tratamiento(enfermedad):
    """Pregunta que el agente hace a la base de conocimiento tras un diagnóstico."""
    return f"¿Cómo se maneja y controla la {enfermedad} en el cultivo de aguacate?"


def consultar(pregunta, modelo=None):
    """(respuesta, detalle, aceptada) usando el índice persistente (lo indexa si hace falta)."""
    if _estado["chroma"] is None or not leer_manifiesto():
        indexar_documentos()
    llm = crear_llm(modelo or MODELO_RAG, temperatura=0)
    return rag_con_arnes(pregunta.strip(), llm, _abrir_indice())


def responder(pregunta, modelo):
    if not pregunta or not pregunta.strip():
        raise gr.Error("Escribí una pregunta.")
    respuesta, detalle, _ = consultar(pregunta, modelo)
    return respuesta, detalle


# ------------------------------------------------------------
# 4. Interfaz
# ------------------------------------------------------------
def construir_pestana_conocimiento():
    """Crea la pestaña "Base de conocimiento". Debe llamarse dentro de `with gr.Tabs():`.
    No importa LangChain ni bloquea al iniciar: todo se carga al usarlo."""
    import estilo
    with gr.Tab("Base de conocimiento"):
        with gr.Row(equal_height=False):
            with gr.Column(scale=1, elem_classes="hg-card"):
                gr.HTML(estilo.titulo("Conexión y documentos", "Ollama + LangChain sobre los PDF de documentos/"))
                gr.Markdown(
                    "1. **Verificá la conexión** con Ollama.\n"
                    "2. **Indexá los documentos** de `documentos/` (la primera vez tarda varios minutos; "
                    "después se carga del disco).\n"
                    "3. Opcional: **subí más PDF** con su descripción (obligatoria).\n"
                    "4. **Preguntá**: el asistente responde **solo** con lo que dicen los documentos y cita "
                    "archivo y página; si la respuesta no está, contesta que no tiene información."
                )
                with gr.Row():
                    btn_conexion = gr.Button("Verificar conexión")
                    btn_indexar = gr.Button("Indexar documentos", variant="primary")
                estado_conexion = gr.Markdown()
                modelo_rag = gr.Dropdown([MODELO_RAG], value=MODELO_RAG,
                                         label="Modelo para responder (recomendado: qwen2.5:1.5b)",
                                         allow_custom_value=True)
            with gr.Column(scale=1, elem_classes="hg-card"):
                gr.HTML(estilo.titulo("Documentos indexados"))
                documentos = gr.Markdown(listar_documentos)  # se recalcula al abrir/recargar la página
            with gr.Column(scale=1, elem_classes="hg-card"):
                gr.HTML(estilo.titulo("Agregar PDF", "La descripción es obligatoria"))
                pdf = gr.File(label="PDF adicional", file_types=[".pdf"])
                descripcion = gr.Textbox(label="Descripción del documento (obligatoria)",
                                         placeholder="Ej.: guía de manejo de la roña del aguacate")
                btn_pdf = gr.Button("Agregar documento")

        with gr.Column(elem_classes="hg-card"):
            gr.HTML(estilo.titulo("Preguntar a los documentos", "Responde solo con los documentos y cita archivo y página"))
            with gr.Row(equal_height=True):
                pregunta = gr.Textbox(label="Pregunta sobre los documentos", scale=5,
                                      placeholder="Ej.: ¿Cómo se maneja la antracnosis del aguacate?")
                btn_preguntar = gr.Button("Preguntar", variant="primary", scale=1)
            respuesta = gr.Markdown(label="Respuesta")
            with gr.Accordion("Verificación del arnés y fragmentos usados", open=False):
                contexto = gr.Markdown()

        btn_conexion.click(verificar_conexion, None, [estado_conexion, modelo_rag])
        btn_indexar.click(con_errores(indexar_desde_interfaz), None, documentos)
        btn_pdf.click(con_errores(agregar_pdf), [pdf, descripcion], documentos)
        btn_preguntar.click(con_errores(responder), [pregunta, modelo_rag], [respuesta, contexto])
