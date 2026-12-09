"""Filtro previo: ¿la foto muestra un aguacate (hoja o fruto)?

Las CNN de detector.py solo conocen sus clases y siempre eligen una: una foto de un rostro sale
"roña 100 %". Antes del diagnóstico se compara la imagen con descripciones de texto usando CLIP
zero-shot (openai/clip-vit-base-patch32, sin entrenamiento propio). Si la probabilidad sumada de
las descripciones de aguacate no llega a UMBRAL, la imagen se rechaza y no se diagnostica.
"""
import os
import warnings

MODELO_CLIP = "openai/clip-vit-base-patch32"
UMBRAL = 0.8
MENSAJE = "La imagen no contiene un aguacate. Subí una foto de una hoja o de un fruto de aguacate."

# (descripción en inglés para CLIP, ¿es aguacate?)
ETIQUETAS = [
    ("a photo of an avocado leaf", True),
    ("a photo of a diseased avocado leaf with spots", True),
    ("a photo of an avocado fruit", True),
    ("a close-up photo of the skin of an avocado fruit", True),
    ("a photo of a Hass avocado", True),
    ("a photo of a human face", False),
    ("a photo of a person", False),
    ("a photo of people playing a sport", False),
    ("a photo of an animal", False),
    ("a photo of a vehicle", False),
    ("a photo of a building or a room", False),
    ("a screenshot or a document with text", False),
    ("a photo of food on a plate", False),
    ("a photo of other fruits such as apples, bananas, grapes or oranges", False),
    ("a photo of a landscape", False),
]

_cache = {}


def decidir(probs, umbral=UMBRAL):
    """probs: probabilidades alineadas con ETIQUETAS → {"aguacate": bool, "prob_aguacate": float}."""
    if len(probs) != len(ETIQUETAS):
        raise ValueError(f"Se esperaban {len(ETIQUETAS)} probabilidades, llegaron {len(probs)}.")
    prob = float(sum(p for p, (_, es) in zip(probs, ETIQUETAS) if es))
    return {"aguacate": prob >= umbral - 1e-9, "prob_aguacate": prob}


def _cargar():
    if "clip" not in _cache:
        os.environ.setdefault("USE_TF", "0")  # transformers: usar PyTorch aunque TensorFlow esté instalado
        from transformers import CLIPModel, CLIPProcessor
        _cache["clip"] = (CLIPModel.from_pretrained(MODELO_CLIP).eval(), CLIPProcessor.from_pretrained(MODELO_CLIP))
    return _cache["clip"]


def probabilidades(imagen):
    """Probabilidad de cada descripción de ETIQUETAS para una imagen PIL."""
    import torch
    from PIL import ImageOps
    modelo, procesador = _cargar()
    imagen = ImageOps.exif_transpose(imagen).convert("RGB")
    entrada = procesador(text=[t for t, _ in ETIQUETAS], images=imagen, return_tensors="pt", padding=True)
    with torch.no_grad():
        logits = modelo(**entrada).logits_per_image[0]
    return logits.softmax(dim=-1).tolist()


def revisar(imagen):
    """Decide si la imagen es de aguacate. Sin torch/transformers instalados deja pasar la imagen
    (con un aviso) para no bloquear la app."""
    try:
        probs = probabilidades(imagen)
    except ImportError as error:
        warnings.warn(f"Filtro de aguacate desactivado ({error}); instalá requirements.txt.")
        return {"aguacate": True, "prob_aguacate": None}
    return decidir(probs)
