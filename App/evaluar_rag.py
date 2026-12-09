"""Mide el RAG con arnés sobre un banco fijo de preguntas, para comparar modelos de Ollama.

Cada caso dice si la pregunta debe responderse (está en los documentos) o rechazarse (ajena
o sin literatura), y qué palabras clave se esperan en una buena respuesta. Se mide:
  - aciertos: respondió lo que debía responder y rechazó lo que debía rechazar;
  - claves: palabras clave esperadas que aparecen en las respuestas aceptadas;
  - segundos por pregunta (CPU).
Uso (con Ollama encendido y el índice ya calculado):
    py -3.12 evaluar_rag.py --modelos qwen2.5:1.5b qwen2.5:3b
"""
import argparse
import json
import time

from conocimiento import SIN_INFORMACION, _normalizar, pregunta_tratamiento


def _caso(pregunta, debe_responder, *claves):
    return {"pregunta": pregunta, "debe_responder": debe_responder, "claves": claves}


CASOS = [
    # Las consultas que hace el agente tras cada diagnóstico (detector.FICHAS)
    _caso(pregunta_tratamiento("peca (Pseudocercospora)"), True, "poda"),
    _caso(pregunta_tratamiento("mancha de alga (Cephaleuros virescens)"), True, "cobre"),
    _caso(pregunta_tratamiento("roña (Sphaceloma perseae)"), True, "poda"),
    _caso(pregunta_tratamiento("antracnosis (Colletotrichum)"), True, "poda", "cobre"),
    # Ningún documento trae manejo de Diaporthe/Phomopsis: responder con el de otra
    # enfermedad (p. ej. los fungicidas de la antracnosis) es justo el error a evitar.
    _caso(pregunta_tratamiento("Diaporthe (Phomopsis)"), False),
    _caso(pregunta_tratamiento("Cladosporium"), False),  # sin literatura sobre aguacate
    _caso(pregunta_tratamiento("Boeremia"), False),  # sin literatura sobre aguacate
    # Preguntas libres del tema
    _caso("¿Qué es la pudrición radical por Phytophthora cinnamomi y cómo se previene?", True, "drenaje"),
    _caso("¿Qué síntomas produce la antracnosis en el fruto del aguacate?", True, "mancha"),
    _caso("¿Qué hongo causa la roña del aguacate?", True, "sphaceloma"),
    _caso("¿Qué causa la pudrición peduncular del fruto de aguacate?", True, "phomopsis"),
    # Preguntas ajenas a los documentos
    _caso("¿Cómo se controla la roya del café?", False),
    _caso("¿Quién ganó el mundial de fútbol de 2022?", False),
    _caso("¿Qué es la fotosíntesis?", False),
    _caso("¿Cómo se maneja el tizón tardío de la papa?", False),
]


def puntuar(caso, respuesta, aceptada):
    """Acierto del caso y palabras clave esperadas presentes en la respuesta aceptada."""
    respondio = bool(aceptada) and respuesta.strip() != SIN_INFORMACION
    texto = _normalizar(respuesta) if respondio else ""
    claves = sum(1 for c in caso["claves"] if _normalizar(c) in texto)
    return {"correcto": respondio == caso["debe_responder"], "claves": claves,
            "claves_total": len(caso["claves"])}


def resumen(filas):
    """Totales por modelo: aciertos, casos, segundos por pregunta y claves encontradas."""
    totales = {}
    for f in filas:
        t = totales.setdefault(f["modelo"], {"aciertos": 0, "casos": 0, "segundos": 0.0,
                                             "claves": 0, "claves_total": 0})
        t["aciertos"] += f["correcto"]
        t["casos"] += 1
        t["segundos"] += f["segundos"]
        t["claves"] += f["claves"]
        t["claves_total"] += f["claves_total"]
    return {m: {"aciertos": t["aciertos"], "casos": t["casos"],
                "segundos_medio": round(t["segundos"] / t["casos"], 1),
                "claves": t["claves"], "claves_total": t["claves_total"]}
            for m, t in totales.items()}


def evaluar(modelos, casos=CASOS):
    import conocimiento
    conocimiento.indexar_documentos()  # carga el índice del disco (indexa lo que falte)
    filas = []
    for modelo in modelos:
        for caso in casos:
            inicio = time.perf_counter()
            respuesta, _, aceptada = conocimiento.consultar(caso["pregunta"], modelo)
            fila = {"modelo": modelo, "pregunta": caso["pregunta"], "respuesta": respuesta,
                    "segundos": round(time.perf_counter() - inicio, 1),
                    **puntuar(caso, respuesta, aceptada)}
            filas.append(fila)
            marca = "✅" if fila["correcto"] else "❌"
            print(f"{marca} [{modelo}] {fila['segundos']:>5.1f} s  {caso['pregunta']}", flush=True)
    return filas


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--modelos", nargs="+", default=["qwen2.5:1.5b", "qwen2.5:3b"])
    parser.add_argument("--salida", help="JSON con todas las respuestas (opcional)")
    args = parser.parse_args()
    filas = evaluar(args.modelos)
    print("\n| Modelo | Aciertos | Claves | s/pregunta |\n|---|---|---|---|")
    for modelo, t in resumen(filas).items():
        print(f"| {modelo} | {t['aciertos']}/{t['casos']} | {t['claves']}/{t['claves_total']} "
              f"| {t['segundos_medio']} |")
    if args.salida:
        with open(args.salida, "w", encoding="utf-8") as f:
            json.dump(filas, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
