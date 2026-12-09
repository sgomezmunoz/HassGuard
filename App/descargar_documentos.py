"""Descarga los documentos públicos de la base de conocimiento a documentos/.

Los 8 PDF ya vienen en el repositorio (publicaciones públicas, con su fuente citada en el
README); este script solo los vuelve a bajar de sus fuentes oficiales si alguno falta.
Uso:  python descargar_documentos.py
"""
import os
import urllib.request

CARPETA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "documentos")

DOCUMENTOS = {
    "agrosavia_limitantes_fitosanitarias_hass.pdf":
        "https://repository.agrosavia.co/server/api/core/bitstreams/05caee0c-4e3c-489b-9637-c40e89e9cfde/content",
    "agrosavia_enfermedades_hass_antioquia.pdf":
        "https://repository.agrosavia.co/server/api/core/bitstreams/b09eba8a-17f1-48b0-8e0e-5ac6113cbc94/content",
    "agrosavia_practicas_manejo_sostenible.pdf":
        "https://repository.agrosavia.co/server/api/core/bitstreams/2c204520-311e-4dea-992e-e437af1d2b7a/content",
    "ica_manejo_fitosanitario_hass_invernal.pdf":
        "https://www.ica.gov.co/getattachment/4b5b9b6f-ecfc-46e1-b9ca-b35cc1cefee2/-",
    "ica_pudricion_radical_phytophthora.pdf":
        "https://www.ica.gov.co/getattachment/41201ed4-e8b1-4503-b25c-92de40f5d2f4/Prevenga-y-maneje-la-pudricion-del-aguacate-causad.pdf",
    "tamayo_2007_enfermedades_aguacate.pdf":
        "https://www.cienciared.com.ar/ra/usr/37/444/tamayom.pdf",
    "iica_manual_plagas_enfermedades_hass_guatemala.pdf":
        "https://cria.iica.int/system/files/files/2025-03/Manual%20Aguacate-REV-FINAL-22-En-2020.pdf",
    "gutierrez_2021_agentes_causales_aguacate_colombia.pdf":
        "http://avocadosource.com/Journals/Memorias_VCLA/2021/Memorias_VI_CLA_2021_PG_237-245.pdf",
}


def descargar():
    os.makedirs(CARPETA, exist_ok=True)
    for nombre, url in DOCUMENTOS.items():
        destino = os.path.join(CARPETA, nombre)
        if os.path.exists(destino):
            print(f"ya existe: {nombre}")
            continue
        pedido = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(pedido, timeout=60) as respuesta:
            datos = respuesta.read()
        if not datos.startswith(b"%PDF"):
            print(f"⚠️ {nombre}: la fuente no devolvió un PDF ({url})")
            continue
        with open(destino, "wb") as f:
            f.write(datos)
        print(f"descargado: {nombre} ({len(datos) // 1024} KB)")


if __name__ == "__main__":
    descargar()
