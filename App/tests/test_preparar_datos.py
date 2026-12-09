import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import preparar_datos as pd_  # noqa: E402


def test_grupo_fruto_une_original_con_sus_aumentos():
    # 3983 = 7 x 569: "Avocado 0001", "0570" and "1139" are the same fruit
    assert pd_.grupo_fruto("Avocado 0001.jpg") == pd_.grupo_fruto("Avocado 0570.jpg") == pd_.grupo_fruto("Avocado 1139.jpg")
    assert pd_.grupo_fruto("Avocado 0001.jpg") != pd_.grupo_fruto("Avocado 0002.jpg")


def test_division_por_grupos_no_mezcla_un_grupo_entre_conjuntos():
    grupos = [i % 50 for i in range(350)]
    clases = [g % 3 for g in grupos]
    conjuntos = pd_.dividir_por_grupos(grupos, clases, val=0.15, test=0.15, semilla=0)
    por_grupo = {}
    for g, c in zip(grupos, conjuntos):
        por_grupo.setdefault(g, set()).add(c)
    assert all(len(s) == 1 for s in por_grupo.values())
    assert set(conjuntos) == {"train", "val", "test"}
    # every class appears in every split
    for nombre in ("train", "val", "test"):
        assert {c for c, s in zip(clases, conjuntos) if s == nombre} == {0, 1, 2}


def test_caja_de_mascara_con_margen_y_limites():
    mascara = np.zeros((100, 200), dtype=bool)
    mascara[40:60, 50:150] = True
    assert pd_.caja_mascara(mascara, margen=0.1) == (40, 38, 160, 62)
    mascara[:] = False
    mascara[0:10, 0:10] = True
    assert pd_.caja_mascara(mascara, margen=0.5) == (0, 0, 15, 15)
    assert pd_.caja_mascara(np.zeros((10, 10), dtype=bool)) is None


def test_las_fotos_extra_van_solo_a_train_recortadas_a_224(tmp_path):
    from PIL import Image
    origen, salida = tmp_path / "extra", tmp_path / "procesado"
    (origen / "sano").mkdir(parents=True)
    Image.new("RGB", (300, 200), "green").save(origen / "sano" / "negro1_01.jpg")
    (origen / "sano" / "notas.txt").write_text("no es imagen")
    conteo = pd_.preparar_extras(str(origen), str(salida))
    assert conteo == {"sano": 1}
    destino = salida / "frutos" / "train" / "sano" / "extra_negro1_01.jpg"
    assert Image.open(destino).size == (224, 224)
    assert sorted(p.name for p in (salida / "frutos").iterdir()) == ["train"]
