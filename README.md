# 🥑 HassGuard

Agente local que **detecta enfermedades del aguacate Hass en una foto** y **recomienda cómo manejarlas** según documentos técnicos (AGROSAVIA, ICA, IICA), junto con los **insumos con registro ICA** autorizados para el cultivo.

Proyecto final de **Teoría de Aprendizaje de Máquina (TAM)**. Parte del cuaderno base *AgroIA* (`referencia/`), que diagnosticaba con Gemini en la nube; aquí el diagnóstico lo hace una **CNN entrenada por nosotros** y el conocimiento sale de un **RAG local** con Ollama.

## Cómo funciona

```
foto ──► CNN (hoja o fruto) ──► enfermedad + confianza
                                   │
                                   ▼
             RAG con arnés sobre PDFs ──► manejo recomendado + citas (documento, página)
                                   │
                                   ▼
          registro ICA (Excel) ──► productos para aguacate con esos ingredientes activos
```

| Pestaña | Qué hace |
|---|---|
| **Diagnóstico** | Foto → CNN → manejo según los documentos → insumos ICA (fungicidas) |
| **Base de conocimiento** | Preguntas libres sobre los documentos; subir PDFs nuevos (libros, manuales) |
| **Dashboard ICA** | Analítica de los plaguicidas con registro ICA para aguacate: toxicidad, empresas, clases, filtro por clase |
| **Insumos para aguacate** | Los 180 productos con registro ICA que incluyen aguacate |

## Modelos de visión (transfer learning)

MobileNetV2 preentrenada en ImageNet: primero se entrena solo la cabeza nueva (10 épocas) y luego se ajusta **toda la red** con tasa de aprendizaje baja (1e-5, hasta 25 épocas, parada temprana con paciencia 5). Clases desbalanceadas compensadas con pesos por clase. Código: `App/entrenar_cnn.py`.

| Modelo | Datos | Clases | Exactitud (prueba) | F1 macro |
|---|---|---|---|---|
| Frutos | 3.983 fotos (569 frutos), U. Chapingo + 73 fotos reales solo en train | antracnosis, roña, sano | **85,0 %** | 0,85 |
| Hojas | 2.097 fotos, 13 fincas del Valle del Cauca | sana, peca (*Pseudocercospora*), *Boeremia*, *Diaporthe/Cladosporium*, peca + alga | **79,0 %** | 0,76 |

Matrices de confusión: `App/modelos/cnn_frutos_matriz.png`, `App/modelos/cnn_hojas_matriz.png`. Métricas completas por clase e historial de entrenamiento en `App/modelos/cnn_*_metricas.json`.

Decisiones de preparación (`App/preparar_datos.py`):
- **Frutos sin fuga de datos:** las 3.983 imágenes son 7 versiones (rotaciones/espejos) de 569 frutos; "Avocado 0001", "0570" y "1139" son el mismo. La división train/val/test (70/15/15) se hace **por fruto**, así ninguna fruta aparece en entrenamiento y prueba a la vez. Con división aleatoria la exactitud saldría inflada.
- **Fotos reales de frutos:** el dataset de Kaggle tiene frutos chicos, casi todos verdes, sobre fondo blanco. Con fotos reales de Hass sano (de cerca, maduro, con fondo) el modelo original decía "roña" con 92-100 % de confianza, porque la piel granulosa de cerca se parece a la costra de la roña. Se sumaron **solo a train** 67 fotos reales de Hass sano (3 frutos fotografiados desde varios ángulos + 17 de internet) y 6 de antracnosis (`datos/frutos_extra/`). Con solo fotos sanas el modelo aprendía un atajo ("foto real = sano") y dejaba pasar la antracnosis real; las fotos reales de antracnosis lo corrigieron en gran parte.
- **Hojas recortadas:** en las fotos originales (3264×2448) la hoja ocupa ~5 %; se recorta un cuadrado alrededor de la hoja con la máscara de segmentación del dataset antes de reducir a 224×224.

Experimentos para elegir el modelo (selección por exactitud de **validación**; la de prueba se reporta una sola vez):

| Variante | Frutos val / prueba | Hojas val / prueba |
|---|---|---|
| MobileNetV2, ajuste de las últimas 40 capas | 0,804 / 0,839 | 0,806 / 0,724 |
| EfficientNetB0, ajuste de 100 capas | 0,761 / 0,799 | — |
| Promedio MobileNetV2 + EfficientNetB0 | 0,787 / 0,824 | — |
| MobileNetV2 + TTA (giros y espejos al predecir) | 0,811 / 0,826 | — |
| MobileNetV2, ajuste de toda la red | 0,827 / 0,849 | **0,838 / 0,790** |
| + 50 fotos reales sanas (3 frutos) | 0,806 / 0,847 | — |
| + 67 fotos reales sanas | 0,821 / 0,857 | — |
| **+ 67 sanas + 6 antracnosis reales (elegido para frutos)** | **0,819 / 0,850** | — |

En el test de Kaggle las cuatro variantes de MobileNetV2 completa son equivalentes (±1 % es ruido con 602 fotos). Lo que decide es un **banco aparte de 11 fotos reales** que no se usaron para entrenar (`datos/fotos_reales/`, `App/evaluar_fotos.py`):

| Frutos, fotos reales | Sanos (5) | Antracnosis (5) | Roña (1) | Total |
|---|---|---|---|---|
| Modelo original | 0/5 | 2/5 | 1/1 | 3/11 |
| + 67 sanas | 5/5 | 0/5 | 1/1 | 6/11 |
| **+ 67 sanas + 6 antracnosis (elegido)** | **5/5** | **3/5** | **1/1** | **9/11** |

## Base de conocimiento (RAG con arnés)

"Entrenar con documentos" se hace con **RAG**, no con *fine-tuning*: los PDFs se parten en fragmentos, se convierten en embeddings (`nomic-embed-text`) y se guardan en Chroma; ante una pregunta se recuperan los fragmentos relevantes y el modelo (`qwen2.5:1.5b`) responde **solo** con ellos. Agregar un libro nuevo es subir el PDF: no hay que reentrenar nada.

Un modelo de 1,5 B parámetros no obedece de forma fiable "responde solo con el documento", así que filtros deterministas lo rodean (`App/conocimiento.py`):

0. **Cultivo:** si la pregunta nombra otro cultivo (café, papa, tomate…), se responde "no tengo información" sin consultar al modelo: los manuales mencionan otros cultivos de pasada.
1. **Distancia:** si ni el fragmento más cercano se parece a la pregunta (> 0,38), se rechaza (ej. "¿capital de Francia?").
2. **Términos distintivos:** el tema concreto (ej. "boeremia") o un sinónimo (*Diaporthe* = *Phomopsis*) debe aparecer en los fragmentos; si no, "no tengo información". Si los embeddings no lo traen, se busca por palabra en toda la colección.
3. **Soporte:** los términos de la respuesta deben estar en los fragmentos; si el modelo agregó datos propios, se descarta y se muestra el **extracto textual** de los documentos con su cita.

Documentos incluidos en `App/documentos/` (publicaciones técnicas públicas, incluidas en el repo con fines académicos y con su fuente citada; `descargar_documentos.py` las vuelve a bajar si faltan). Los PDF que sube cada usuario desde la app no se suben al repo:

| Documento | Fuente |
|---|---|
| Reconocimiento de las principales limitantes fitosanitarias del aguacate Hass (2023) | AGROSAVIA |
| Enfermedades en el cultivo del aguacate Hass en Antioquia | AGROSAVIA |
| Prácticas de manejo sostenible para el cultivo de aguacate | AGROSAVIA |
| Manejo fitosanitario del aguacate Hass – temporada invernal (2012) | ICA |
| Prevenga y maneje la pudrición radical por *Phytophthora cinnamomi* (2016) | ICA |
| Enfermedades del aguacate – Tamayo (2007), Revista Politécnica | Tamayo Molano |
| Manual de plagas y enfermedades del aguacate Hass en Guatemala | IICA |
| Identificación de los agentes causales de las principales patologías del aguacate de Colombia (2021): *Phomopsis* (= *Diaporthe*) en la pudrición peduncular | Gutiérrez-Marín y Sánchez-Bedoya, VI Congreso Latinoamericano del Aguacate |

## Registro ICA (ETL)

`App/ica.py` limpia `PUBLICACION-BD_RN-RF-4.xlsx` (registro nacional de plaguicidas químicos): une las dos hojas con encabezados distintos, normaliza categorías toxicológicas mal escritas (`lll` → III, `1A` → IA), clases de producto con erratas (`HERBCIDA`, `FUGICIDA`, `INSECTICIDA – ACARICIDA`) y cultivos con y sin tilde. Resultado: 2.921 registros en `App/datos_ica/base_ica_limpia.csv`, 180 autorizados para aguacate.

## Instalación y uso (Windows, Python 3.12)

```powershell
cd App
py -3.12 -m pip install -r requirements.txt
ollama pull qwen2.5:1.5b
ollama pull nomic-embed-text
py -3.12 HASSGUARD.py          # abre http://127.0.0.1:7860
```

Al arrancar, la app indexa sola en segundo plano los documentos que falten (la primera vez, unos 8 minutos en CPU; después carga el índice del disco en segundos). El avance se ve en **Base de conocimiento** al recargar la página; si Ollama no estaba corriendo, avisa ahí y se puede reintentar con **Indexar documentos**.

Reentrenar los modelos (opcional; los `.keras` ya están en `App/modelos/`):

```powershell
# datasets en datos/ (no se suben al repo):
#   datos/hass/dataset_HASS/  ← Mendeley 10.17632/kb8gkdpggh (dataset_HASS.rar, 4,5 GB)
#   datos/frutos/             ← kaggle datasets download camposfe1/clasifiacin-de-enfermedades-del-aguacatero --unzip
py -3.12 preparar_datos.py
py -3.12 entrenar_cnn.py hojas frutos     # ~45 min en CPU
```

Tests: `py -3.12 -m pytest -q tests`

Fotos reales de frutos (opcional): las imágenes de `datos/frutos_extra/<clase>/` (p. ej. Hass maduro de cerca, que el dataset no tiene) se suman **solo a train** con `py -3.12 preparar_datos.py extras`. Para medir con fotos reales que no se usaron para entrenar, ponelas en `datos/fotos_reales/<clase>/` y corré `py -3.12 evaluar_fotos.py --modelos <carpeta del modelo>`.

Filtro "¿es aguacate?": las CNN siempre eligen una de sus clases, así que una foto sin aguacate (p. ej. un rostro) salía "roña 100 %". Antes del diagnóstico, `filtro_aguacate.py` compara la imagen con descripciones de texto usando CLIP zero-shot (`openai/clip-vit-base-patch32`, ~600 MB que se descargan la primera vez; necesita `torch` y `transformers`). Si la probabilidad sumada de las descripciones de aguacate (hoja o fruto) es menor a 0,8, la app muestra "La imagen no contiene un aguacate" y no diagnostica ni busca tratamiento. Medición con `py -3.12 evaluar_filtro.py --por-clase 40` (imágenes sin aguacate en `datos/no_aguacate/`: rostros, personas, animales, objetos, otras frutas):

| Grupo | Resultado | Prob. de aguacate |
|---|---|---|
| Hojas (test) | 188/188 aceptadas | 0,95-1,00 |
| Frutos (test) | 120/120 aceptadas | 0,98-1,00 |
| Fotos reales | 11/11 aceptadas | 0,99-1,00 |
| Sin aguacate | 16/16 rechazadas | 0,00-0,11 |

Sin `torch`/`transformers` instalados el filtro se desactiva solo (aviso en la consola) y la app vuelve a diagnosticar cualquier imagen; la primera vez necesita internet para bajar el modelo.

Límite: no se midió con hojas o frutos de otras plantas parecidas (p. ej. hojas de otros árboles); el filtro decide "parece aguacate", no la especie exacta.

Medir el RAG con un banco fijo de preguntas (respuestas esperadas y ajenas) y comparar modelos de Ollama: `py -3.12 evaluar_rag.py --modelos qwen2.5:1.5b qwen2.5:3b` (aciertos, palabras clave y segundos por pregunta).

## Limitaciones

- El resultado es una **sospecha visual**: las etiquetas de ambos datasets se asignaron a simple vista, sin confirmación de laboratorio. Confirmá con un ingeniero agrónomo antes de aplicar cualquier producto.
- **Frutos:** el banco de fotos reales es chico (11 fotos) y tiene una sola de roña real, y no se sumaron fotos reales de roña al entrenamiento: con roña fotografiada de cerca y con fondo el modelo está poco medido. La antracnosis es la clase más difícil (recall 0,74 en el test de Kaggle; 3/5 en fotos reales): el error típico es un fruto enfermo clasificado como sano. Las fotos reales agregadas son de internet y fotos propias, etiquetadas a simple vista.
- **Hojas:** clases asociadas a fincas concretas (p. ej. *Boeremia* solo en Roldanillo y Trujillo); el modelo puede aprender rasgos del lugar además de la enfermedad. "Peca + alga" es la clase más débil (F1 0,62).
- **Boeremia** no aparece en ninguna publicación técnica sobre aguacate (la etiqueta del dataset es visual): el agente responde "no tengo información" y muestra una nota que lo explica y sugiere confirmar con un agrónomo. **Diaporthe** aparece con su nombre anterior, *Phomopsis* (el arnés trata ambos nombres como sinónimos), pero como pudrición peduncular del fruto y sin recomendaciones de manejo; *Cladosporium* no aparece.
- El modelo de lenguaje de 1,5 B a veces mezcla información de otra plaga al resumir (observado con antracnosis); por eso se muestran siempre las fuentes y los insumos se limitan a fungicidas. Medido con `evaluar_rag.py` (15 preguntas, CPU): `qwen2.5:1.5b` acierta 13/15 en ~28 s por pregunta y `qwen2.5:3b` 12/15 en ~45 s (rechaza la mancha de alga), así que se mantiene el de 1,5 B por defecto; el 3b se puede elegir en el desplegable.

## Datos y créditos

- Hojas: Rivadeneira-Bolaños, F. E. et al. *Hass Avocado Leaf Image and Segmentation Mask Dataset from Valle del Cauca, Colombia*. Mendeley Data, DOI 10.17632/kb8gkdpggh.1
- Frutos: Campos-Ferreira, U. E. *Clasificación de enfermedades del aguacatero*. Kaggle (camposfe1), Universidad Autónoma Chapingo.
- Registro de plaguicidas: Instituto Colombiano Agropecuario (ICA).
