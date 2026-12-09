import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import evaluar_fotos as ev  # noqa: E402


def test_listar_toma_la_clase_de_la_carpeta_y_solo_imagenes(tmp_path):
    for clase, nombre in (("sano", "a.png"), ("sano", "b.JPG"), ("rona", "c.jpeg"), ("rona", "notas.txt")):
        (tmp_path / clase).mkdir(exist_ok=True)
        (tmp_path / clase / nombre).write_bytes(b"x")
    fotos = [(os.path.basename(r), c) for r, c in ev.listar(str(tmp_path))]
    assert fotos == [("c.jpeg", "rona"), ("a.png", "sano"), ("b.JPG", "sano")]


def test_resumir_cuenta_aciertos_por_clase_y_total():
    filas = [{"real": "sano", "prediccion": "rona"}, {"real": "sano", "prediccion": "sano"},
             {"real": "rona", "prediccion": "rona"}]
    assert ev.resumir(filas) == {"rona": (1, 1), "sano": (1, 2), "total": (2, 3)}
