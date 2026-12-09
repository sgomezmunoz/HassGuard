"""Prepara los datasets de hojas y frutos para entrenar las CNN.

Entrada (carpeta datos/, no se sube al repositorio):
  - datos/hass/dataset_HASS/      Hojas Hass, Valle del Cauca (Mendeley 10.17632/kb8gkdpggh)
  - datos/frutos/                 Frutos, U. Chapingo (Kaggle camposfe1/clasifiacin-de-enfermedades-del-aguacatero)

Salida: datos/procesado/{hojas,frutos}/{train,val,test}/<clase>/*.jpg en 224x224.

Decisiones:
  - Hojas: la hoja ocupa ~5 % de la foto (3264x2448), así que se recorta con la máscara
    de segmentación del dataset a un cuadrado alrededor de la hoja antes de reducirla.
  - Frutos: las 3983 imágenes son 7 versiones (rotaciones/espejos) de 569 frutos;
    "Avocado 0001", "0570" y "1139" son el mismo fruto. La división en train/val/test se
    hace por fruto (grupo) para que una misma fruta no aparezca en entrenamiento y prueba.
  - Frutos extra (datos/frutos_extra/<clase>/): fotos reales (Hass maduro, de cerca) que el
    dataset no tiene. Son pocas vistas de pocos frutos, así que van solo a train; se miden
    aparte con fotos reales de otros frutos (evaluar_fotos.py).

Uso:  python preparar_datos.py          (hojas y frutos; los extra también)
      python preparar_datos.py extras   (solo agrega los frutos extra a train)
"""
import csv
import os
import random
import re
from collections import defaultdict

import numpy as np

CARPETA = os.path.dirname(os.path.abspath(__file__))
DATOS = os.path.join(os.path.dirname(CARPETA), "datos")
HOJAS = os.path.join(DATOS, "hass", "dataset_HASS")
FRUTOS = os.path.join(DATOS, "frutos")
FRUTOS_EXTRA = os.path.join(DATOS, "frutos_extra")
SALIDA = os.path.join(DATOS, "procesado")
TAMANO = 224
FRUTOS_ORIGINALES = 569

CLASES_HOJAS = {  # etiqueta del metadato -> carpeta
    "healthy": "sana",
    "pecosa_pseudocercospora": "pecosa",
    "boeremia": "boeremia",
    "diaporthe_cladosporium": "diaporthe_cladosporium",
    "mixed": "pecosa_y_alga",
}
CLASES_FRUTOS = {"Healthy": "sano", "Scab": "rona", "Anthracnose": "antracnosis"}


def grupo_fruto(nombre):
    """Número de fruto original (0..568) a partir de 'Avocado NNNN.jpg'."""
    numero = int(re.search(r"(\d+)", os.path.basename(nombre)).group(1))
    return (numero - 1) % FRUTOS_ORIGINALES


def dividir_por_grupos(grupos, clases, val=0.15, test=0.15, semilla=42):
    """Asigna 'train'/'val'/'test' a cada muestra; todas las de un grupo van juntas.
    Se estratifica por clase: los grupos de cada clase se reparten en las proporciones."""
    clase_de_grupo = {}
    for g, c in zip(grupos, clases):
        clase_de_grupo.setdefault(g, c)
    por_clase = defaultdict(list)
    for g, c in clase_de_grupo.items():
        por_clase[c].append(g)
    rng = random.Random(semilla)
    destino = {}
    for c in sorted(por_clase, key=str):
        lista = sorted(por_clase[c], key=str)
        rng.shuffle(lista)
        n_test = max(1, round(len(lista) * test))
        n_val = max(1, round(len(lista) * val))
        for i, g in enumerate(lista):
            destino[g] = "test" if i < n_test else "val" if i < n_test + n_val else "train"
    return [destino[g] for g in grupos]


def caja_mascara(mascara, margen=0.1):
    """Caja (izq, arriba, der, abajo) de la región True, ampliada en `margen` y recortada
    a los bordes de la imagen. None si la máscara está vacía."""
    filas = np.flatnonzero(mascara.any(axis=1))
    columnas = np.flatnonzero(mascara.any(axis=0))
    if not len(filas):
        return None
    arriba, abajo = filas[0], filas[-1] + 1
    izq, der = columnas[0], columnas[-1] + 1
    mx, my = round((der - izq) * margen), round((abajo - arriba) * margen)
    alto, ancho = mascara.shape
    return (int(max(0, izq - mx)), int(max(0, arriba - my)), int(min(ancho, der + mx)), int(min(alto, abajo + my)))


def _cuadrado(caja, ancho, alto):
    """Expande la caja a un cuadrado centrado (sin salir de la imagen) para no deformar la hoja."""
    izq, arriba, der, abajo = caja
    lado = min(max(der - izq, abajo - arriba), ancho, alto)
    cx, cy = (izq + der) // 2, (arriba + abajo) // 2
    izq = min(max(0, cx - lado // 2), ancho - lado)
    arriba = min(max(0, cy - lado // 2), alto - lado)
    return (izq, arriba, izq + lado, arriba + lado)


def _guardar(imagen, conjunto, tipo, clase, nombre):
    carpeta = os.path.join(SALIDA, tipo, conjunto, clase)
    os.makedirs(carpeta, exist_ok=True)
    imagen.convert("RGB").resize((TAMANO, TAMANO)).save(os.path.join(carpeta, nombre), quality=92)


def _ruta_hoja(relativa):
    """El metadato omite 'conventional_camera/' en las rutas de la clase mixed."""
    for prefijo in ("", "conventional_camera", "Android_aplication"):
        ruta = os.path.join(HOJAS, prefijo, relativa)
        if os.path.exists(ruta):
            return ruta
    raise FileNotFoundError(os.path.join(HOJAS, relativa))


def preparar_hojas():
    import pandas as pd
    from PIL import Image, ImageOps

    meta = pd.read_excel(os.path.join(HOJAS, "dataset_metadata.xlsx"))
    meta["clase"] = meta["phytosanitary_labels"].map(
        lambda e: "mixed" if ";" in str(e) else str(e).strip().lower()).map(CLASES_HOJAS)
    meta = meta.dropna(subset=["clase"]).reset_index(drop=True)
    conjuntos = dividir_por_grupos(list(meta["image_id"]), list(meta["clase"]))
    for i, fila in meta.iterrows():
        destino = os.path.join(SALIDA, "hojas", conjuntos[i], fila["clase"], f"{fila['image_id']}.jpg")
        if os.path.exists(destino):  # permite retomar una corrida interrumpida
            continue
        imagen = ImageOps.exif_transpose(Image.open(_ruta_hoja(fila["image_path"])))
        mascara = np.asarray(Image.open(_ruta_hoja(fila["mask_path"])).convert("L")) > 127
        caja = caja_mascara(mascara) if mascara.shape == (imagen.height, imagen.width) else None
        if caja:
            imagen = imagen.crop(_cuadrado(caja, imagen.width, imagen.height))
        _guardar(imagen, conjuntos[i], "hojas", fila["clase"], f"{fila['image_id']}.jpg")
        if i % 200 == 0:
            print(f"hojas {i}/{len(meta)}", flush=True)
    return meta.assign(conjunto=conjuntos).groupby(["conjunto", "clase"]).size()


def preparar_frutos():
    from PIL import Image

    carpeta = os.path.join(FRUTOS, "Aguacates sin fondo entrenamiento", "Aguacates sin fondo entrenamiento")
    with open(os.path.join(FRUTOS, "Avocado labels 1.csv"), encoding="latin-1") as f:
        filas = [(r["Identification"].strip(), CLASES_FRUTOS[r["Condition"].strip()]) for r in csv.DictReader(f)]
    grupos = [grupo_fruto(n) for n, _ in filas]
    conjuntos = dividir_por_grupos(grupos, [c for _, c in filas])
    conteo = defaultdict(int)
    for (nombre, clase), conjunto in zip(filas, conjuntos):
        _guardar(Image.open(os.path.join(carpeta, f"{nombre}.jpg")), conjunto, "frutos", clase, f"{nombre}.jpg")
        conteo[(conjunto, clase)] += 1
    return dict(sorted(conteo.items()))


EXTENSIONES = (".jpg", ".jpeg", ".png", ".webp")


def preparar_extras(origen=FRUTOS_EXTRA, salida=SALIDA):
    """Copia las fotos de `origen/<clase>/` a `salida/frutos/train/<clase>/extra_<nombre>.jpg`
    con el mismo preprocesamiento que la app (orientación EXIF, recorte cuadrado central,
    224x224). Devuelve {clase: cantidad}."""
    from PIL import Image, ImageOps

    conteo = {}
    for clase in sorted(os.listdir(origen)) if os.path.isdir(origen) else []:
        carpeta = os.path.join(origen, clase)
        if not os.path.isdir(carpeta):
            continue
        destino = os.path.join(salida, "frutos", "train", clase)
        os.makedirs(destino, exist_ok=True)
        for nombre in sorted(os.listdir(carpeta)):
            if not nombre.lower().endswith(EXTENSIONES):
                continue
            imagen = ImageOps.exif_transpose(Image.open(os.path.join(carpeta, nombre))).convert("RGB")
            lado = min(imagen.size)
            izq, arriba = (imagen.width - lado) // 2, (imagen.height - lado) // 2
            imagen = imagen.crop((izq, arriba, izq + lado, arriba + lado)).resize((TAMANO, TAMANO))
            base = os.path.splitext(nombre)[0]
            imagen.save(os.path.join(destino, f"extra_{base}.jpg"), quality=92)
            conteo[clase] = conteo.get(clase, 0) + 1
    return conteo


if __name__ == "__main__":
    import sys
    if sys.argv[1:] != ["extras"]:
        print(preparar_frutos())
        print(preparar_hojas())
    print(preparar_extras())
