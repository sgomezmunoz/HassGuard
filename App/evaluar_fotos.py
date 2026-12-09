"""Mide el modelo de frutos con fotos reales que NO se usaron para entrenar.

El test del dataset de Kaggle tiene frutos chicos sobre fondo blanco; las fotos reales (de cerca,
Hass maduro, con fondo) se comportan distinto. Este script clasifica cada foto de
`<carpeta>/<clase>/` con el modelo de `--modelos` y muestra aciertos por clase.
Uso:
    py -3.12 evaluar_fotos.py                                  # ../datos/fotos_reales, modelos/
    py -3.12 evaluar_fotos.py --modelos modelos_candidato
"""
import argparse
import os

CARPETA = os.path.dirname(os.path.abspath(__file__))
EXTENSIONES = (".jpg", ".jpeg", ".png", ".webp")


def listar(carpeta):
    """[(ruta, clase)] de las imágenes de `carpeta/<clase>/`, ordenadas por clase y nombre."""
    fotos = []
    for clase in sorted(os.listdir(carpeta)):
        sub = os.path.join(carpeta, clase)
        if os.path.isdir(sub):
            fotos += [(os.path.join(sub, n), clase) for n in sorted(os.listdir(sub))
                      if n.lower().endswith(EXTENSIONES)]
    return fotos


def resumir(filas):
    """{clase: (aciertos, total), ..., "total": (aciertos, total)}."""
    resumen = {}
    for f in filas:
        bien, total = resumen.get(f["real"], (0, 0))
        resumen[f["real"]] = (bien + (f["prediccion"] == f["real"]), total + 1)
    aciertos = sum(b for b, _ in resumen.values())
    return {**dict(sorted(resumen.items())), "total": (aciertos, len(filas))}


def evaluar(carpeta, modelos):
    import detector
    from PIL import Image
    detector.MODELOS = modelos
    detector._cache.clear()
    filas = []
    for ruta, clase in listar(carpeta):
        r = detector.diagnosticar(Image.open(ruta), "frutos")
        filas.append({"foto": os.path.basename(ruta), "real": clase, "prediccion": r["clase"],
                      "confianza": r["confianza"]})
        marca = "✅" if r["clase"] == clase else "❌"
        print(f"{marca} {clase:12} → {r['clase']:12} {r['confianza']:6.1%}  {os.path.basename(ruta)}")
    return filas


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--carpeta", default=os.path.join(CARPETA, "..", "datos", "fotos_reales"))
    parser.add_argument("--modelos", default=os.path.join(CARPETA, "modelos"))
    args = parser.parse_args()
    filas = evaluar(args.carpeta, os.path.abspath(args.modelos))
    print()
    for clase, (bien, total) in resumir(filas).items():
        print(f"{clase:12} {bien}/{total}")


if __name__ == "__main__":
    main()
