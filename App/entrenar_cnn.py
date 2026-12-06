"""Entrena las CNN de HassGuard con transfer learning (MobileNetV2 preentrenada en ImageNet).

Requiere haber corrido antes `python preparar_datos.py` (crea datos/procesado/).

Uso:
    python entrenar_cnn.py hojas
    python entrenar_cnn.py frutos

Dos fases:
  1. Extractor congelado: solo se entrena la cabeza nueva (pooling + dropout + softmax).
  2. Ajuste fino: se descongelan las últimas capas de MobileNetV2 con tasa de aprendizaje baja.
Las clases desbalanceadas se compensan con pesos por clase. Se guarda en modelos/:
  cnn_<tipo>.keras, cnn_<tipo>_clases.json, cnn_<tipo>_metricas.json y la matriz de confusión.
"""
import json
import os
import sys
import time

import numpy as np

CARPETA = os.path.dirname(os.path.abspath(__file__))
PROCESADO = os.path.join(os.path.dirname(CARPETA), "datos", "procesado")
MODELOS = os.path.join(CARPETA, "modelos")
TAMANO = 224
LOTE = 32
EPOCAS_CABEZA = 10
EPOCAS_AJUSTE = 25  # con 8 la exactitud de validación seguía subiendo
CAPAS_AJUSTE = 154  # toda MobileNetV2 (154 capas): con solo 40 la exactitud de validación era menor
SEMILLA = 42


def cargar(tipo, conjunto, mezclar):
    import tensorflow as tf
    return tf.keras.utils.image_dataset_from_directory(
        os.path.join(PROCESADO, tipo, conjunto), image_size=(TAMANO, TAMANO), batch_size=LOTE,
        label_mode="int", shuffle=mezclar, seed=SEMILLA)


# Redes base disponibles. EfficientNet trae su propio preprocesamiento (espera píxeles 0-255);
# MobileNetV2 espera [-1, 1].
ARQUITECTURAS = {
    "mobilenetv2": ("MobileNetV2", True),
    "efficientnetb0": ("EfficientNetB0", False),
    "efficientnetv2b0": ("EfficientNetV2B0", False),
}


def construir_modelo(n_clases, arquitectura="mobilenetv2"):
    import tensorflow as tf
    from tensorflow.keras import layers

    clase, reescalar = ARQUITECTURAS[arquitectura]
    base = getattr(tf.keras.applications, clase)(input_shape=(TAMANO, TAMANO, 3), include_top=False, weights="imagenet")
    base.trainable = False
    aumento = tf.keras.Sequential([
        layers.RandomFlip("horizontal_and_vertical"),
        layers.RandomRotation(0.2),
        layers.RandomZoom(0.15),
        layers.RandomContrast(0.2),
    ], name="aumento_datos")
    entrada = layers.Input((TAMANO, TAMANO, 3))
    x = aumento(entrada)
    if reescalar:
        x = layers.Rescaling(1 / 127.5, offset=-1)(x)  # preprocesamiento de MobileNetV2: [-1, 1]
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    salida = layers.Dense(n_clases, activation="softmax")(x)
    return tf.keras.Model(entrada, salida), base


def pesos_por_clase(ds, n_clases):
    etiquetas = np.concatenate([y.numpy() for _, y in ds])
    conteo = np.bincount(etiquetas, minlength=n_clases)
    return {i: len(etiquetas) / (n_clases * c) for i, c in enumerate(conteo)}


def matriz_confusion_png(matriz, clases, ruta, titulo):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.imshow(matriz, cmap="Greens")
    ax.set_xticks(range(len(clases)), clases, rotation=35, ha="right")
    ax.set_yticks(range(len(clases)), clases)
    for i in range(len(clases)):
        for j in range(len(clases)):
            ax.text(j, i, int(matriz[i, j]), ha="center", va="center",
                    color="white" if matriz[i, j] > matriz.max() / 2 else "black")
    ax.set_xlabel("Predicción")
    ax.set_ylabel("Real")
    ax.set_title(titulo)
    fig.tight_layout()
    fig.savefig(ruta, dpi=120)
    plt.close(fig)


def entrenar(tipo, arquitectura="mobilenetv2", carpeta=MODELOS, capas_ajuste=CAPAS_AJUSTE):
    import tensorflow as tf
    from sklearn.metrics import classification_report, confusion_matrix

    tf.keras.utils.set_random_seed(SEMILLA)
    entrenamiento, validacion, prueba = (cargar(tipo, c, c == "train") for c in ("train", "val", "test"))
    clases = entrenamiento.class_names
    pesos = pesos_por_clase(entrenamiento, len(clases))
    autotune = tf.data.AUTOTUNE
    entrenamiento, validacion = entrenamiento.prefetch(autotune), validacion.prefetch(autotune)

    modelo, base = construir_modelo(len(clases), arquitectura)
    parar = tf.keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=5, restore_best_weights=True)
    inicio = time.time()

    modelo.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    h1 = modelo.fit(entrenamiento, validation_data=validacion, epochs=EPOCAS_CABEZA, class_weight=pesos, callbacks=[parar])

    base.trainable = True
    for capa in base.layers[:-capas_ajuste]:
        capa.trainable = False
    for capa in base.layers:  # BatchNorm congelado: estadísticas de ImageNet
        if isinstance(capa, tf.keras.layers.BatchNormalization):
            capa.trainable = False
    modelo.compile(optimizer=tf.keras.optimizers.Adam(1e-5), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    h2 = modelo.fit(entrenamiento, validation_data=validacion, epochs=EPOCAS_AJUSTE, class_weight=pesos, callbacks=[parar])
    duracion = time.time() - inicio

    reales = np.concatenate([y.numpy() for _, y in prueba])
    predichas = np.argmax(modelo.predict(prueba, verbose=0), axis=1)
    matriz = confusion_matrix(reales, predichas, labels=range(len(clases)))
    reporte = classification_report(reales, predichas, labels=range(len(clases)), target_names=clases,
                                     output_dict=True, zero_division=0)
    print(classification_report(reales, predichas, labels=range(len(clases)), target_names=clases, zero_division=0))

    os.makedirs(carpeta, exist_ok=True)
    modelo.save(os.path.join(carpeta, f"cnn_{tipo}.keras"))
    with open(os.path.join(carpeta, f"cnn_{tipo}_clases.json"), "w", encoding="utf-8") as f:
        json.dump(clases, f, ensure_ascii=False)
    historial = {k: [float(v) for v in h1.history[k] + h2.history[k]] for k in h1.history}
    metricas = {
        "exactitud_prueba": float(reporte["accuracy"]),
        "f1_macro_prueba": float(reporte["macro avg"]["f1-score"]),
        "por_clase": {c: {k: float(reporte[c][k]) for k in ("precision", "recall", "f1-score", "support")} for c in clases},
        "matriz_confusion": matriz.tolist(),
        "muestras": {"prueba": int(len(reales))},
        "epocas": {"cabeza": len(h1.history["loss"]), "ajuste": len(h2.history["loss"])},
        "duracion_s": round(duracion),
        "arquitectura": arquitectura,
        "capas_ajuste": capas_ajuste,
        "mejor_exactitud_validacion": float(max(h1.history["val_accuracy"] + h2.history["val_accuracy"])),
        "historial": historial,
    }
    with open(os.path.join(carpeta, f"cnn_{tipo}_metricas.json"), "w", encoding="utf-8") as f:
        json.dump(metricas, f, ensure_ascii=False, indent=1)
    matriz_confusion_png(matriz, clases, os.path.join(carpeta, f"cnn_{tipo}_matriz.png"),
                         f"CNN {tipo}: exactitud {reporte['accuracy']:.1%} en prueba")
    print(f"{tipo}: exactitud {reporte['accuracy']:.3f}, F1 macro {reporte['macro avg']['f1-score']:.3f}, {duracion:.0f} s")
    return metricas


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Entrena las CNN de HassGuard")
    parser.add_argument("tipos", nargs="*", default=["hojas", "frutos"], choices=["hojas", "frutos"])
    parser.add_argument("--arquitectura", default="mobilenetv2", choices=sorted(ARQUITECTURAS))
    parser.add_argument("--capas-ajuste", type=int, default=CAPAS_AJUSTE,
                        help="últimas capas de la red base que se reentrenan en la fase 2")
    parser.add_argument("--salida", default=MODELOS, help="carpeta donde se guardan modelo y métricas")
    args = parser.parse_args()
    for tipo in args.tipos:
        entrenar(tipo, args.arquitectura, args.salida, args.capas_ajuste)
