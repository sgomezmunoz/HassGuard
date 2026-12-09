"""Mide el filtro "¿es aguacate?" (filtro_aguacate.py) sobre carpetas de imágenes.

Grupos con aguacate (deberían aceptarse): test de hojas y frutos (datos/procesado/<tipo>/test) y
el banco de fotos reales (datos/fotos_reales). Grupo sin aguacate (debería rechazarse):
datos/no_aguacate/ (rostros, personas, animales, objetos). Uso:

    py -3.12 evaluar_filtro.py [--por-clase N] [--umbral U]
"""
import argparse
import os
import random

CARPETA = os.path.dirname(os.path.abspath(__file__))
DATOS = os.path.join(CARPETA, "..", "datos")
EXTENSIONES = (".jpg", ".jpeg", ".png", ".webp", ".bmp")


def imagenes(carpeta):
    return sorted(os.path.join(r, f) for r, _, fs in os.walk(carpeta) for f in fs if f.lower().endswith(EXTENSIONES))


def grupos(por_clase, semilla=0):
    """{grupo: (rutas, se_espera_aguacate)}; de cada clase de test toma hasta `por_clase` al azar."""
    azar = random.Random(semilla)
    salida = {}
    for tipo in ("hojas", "frutos"):
        test = os.path.join(DATOS, "procesado", tipo, "test")
        rutas = []
        for clase in sorted(os.listdir(test)) if os.path.isdir(test) else []:
            todas = imagenes(os.path.join(test, clase))
            rutas += azar.sample(todas, min(por_clase, len(todas)))
        salida[f"{tipo} (test)"] = (rutas, True)
    salida["fotos reales"] = (imagenes(os.path.join(DATOS, "fotos_reales")), True)
    salida["sin aguacate"] = (imagenes(os.path.join(DATOS, "no_aguacate")), False)
    return salida


def resumir(probs, esperado, umbral):
    """probs: probabilidades de aguacate de un grupo → (aciertos, total, mínima, máxima)."""
    aciertos = sum((p >= umbral) == esperado for p in probs)
    return aciertos, len(probs), min(probs, default=None), max(probs, default=None)


def main():
    import filtro_aguacate
    from PIL import Image
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--por-clase", type=int, default=20)
    parser.add_argument("--umbral", type=float, default=filtro_aguacate.UMBRAL)
    args = parser.parse_args()
    for nombre, (rutas, esperado) in grupos(args.por_clase).items():
        probs = []
        for ruta in rutas:
            p = filtro_aguacate.decidir(filtro_aguacate.probabilidades(Image.open(ruta)))["prob_aguacate"]
            probs.append(p)
            if (p >= args.umbral) != esperado:
                print(f"  falla {os.path.relpath(ruta, DATOS)}: prob. aguacate {p:.2f}")
        aciertos, total, minima, maxima = resumir(probs, esperado, args.umbral)
        if total:
            print(f"{nombre}: {aciertos}/{total} {'aceptadas' if esperado else 'rechazadas'} "
                  f"(prob. aguacate {minima:.2f}-{maxima:.2f})")


if __name__ == "__main__":
    main()
