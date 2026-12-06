"""Estilo visual de HassGuard: tablero oscuro con tarjetas translúcidas (tema, CSS, JS y
fragmentos HTML puros). Las funciones HTML no dependen de Gradio y se prueban en
tests/test_interfaz.py.
"""
import html
import json
import os
import re

CARPETA = os.path.dirname(os.path.abspath(__file__))
MODELOS = os.path.join(CARPETA, "modelos")

FONDO = "#0b141d"
TARJETA = "#121e29"
BORDE = "rgba(255,255,255,0.07)"
TEXTO = "#e6eef5"
TENUE = "#8aa0b2"
TEAL, LIMA, AZUL, AMBAR = "#5ee6d0", "#b5f26b", "#6aa8ff", "#f5b85b"
PALETA = [TEAL, LIMA, AZUL]


def esc(texto):
    return html.escape(str(texto), quote=True)


def porcentaje(valor):
    return f"{valor:.0%}" if valor is not None else "—"


# ---------------------------------------------------------------- datos del encabezado

def cargar_metricas(carpeta=MODELOS):
    """Exactitud de prueba de cada CNN; None si el archivo falta o no se puede leer."""
    metricas = {}
    for tipo in ("frutos", "hojas"):
        try:
            with open(os.path.join(carpeta, f"cnn_{tipo}_metricas.json"), encoding="utf-8") as f:
                metricas[tipo] = float(json.load(f)["exactitud_prueba"])
        except (OSError, ValueError, KeyError, TypeError):
            metricas[tipo] = None
    return metricas


# ---------------------------------------------------------------- fragmentos HTML

def titulo(texto, subtitulo=""):
    sub = f'<div class="hg-card-sub">{esc(subtitulo)}</div>' if subtitulo else ""
    return f'<div class="hg-card-title">{esc(texto)}</div>{sub}'


def anillo(valor, color=TEAL, tamano=128, grosor=11, texto=None):
    """Indicador circular SVG (valor entre 0 y 1)."""
    valor = min(max(float(valor), 0.0), 1.0)
    radio = (tamano - grosor) / 2
    circunferencia = 2 * 3.141592653589793 * radio
    centro = tamano / 2
    texto = texto if texto is not None else porcentaje(valor)
    return (f'<svg class="hg-ring" width="{tamano}" height="{tamano}" viewBox="0 0 {tamano} {tamano}">'
            f'<circle cx="{centro}" cy="{centro}" r="{radio:.1f}" fill="none" stroke="rgba(255,255,255,0.08)" '
            f'stroke-width="{grosor}"/>'
            f'<circle cx="{centro}" cy="{centro}" r="{radio:.1f}" fill="none" stroke="{color}" stroke-width="{grosor}" '
            f'stroke-linecap="round" stroke-dasharray="{circunferencia * valor:.1f} {circunferencia:.1f}" '
            f'transform="rotate(-90 {centro} {centro})"/>'
            f'<text x="50%" y="50%" text-anchor="middle" dominant-baseline="central" fill="{TEXTO}" '
            f'font-size="{tamano // 5}" font-weight="700">{esc(texto)}</text></svg>')


def carriles(filas):
    """Barras horizontales tipo "lanes": filas = [(etiqueta, valor 0-1)], % a la derecha."""
    partes = []
    for i, (etiqueta, valor) in enumerate(filas):
        color = PALETA[i % len(PALETA)]
        ancho = min(max(float(valor), 0.0), 1.0) * 100
        partes.append(
            f'<div class="hg-lane"><span class="hg-lane-label">{esc(etiqueta)}</span>'
            f'<div class="hg-lane-track"><div class="hg-lane-bar" style="width:{ancho:.1f}%;'
            f'background:{color};box-shadow:0 0 12px {color}55"></div></div>'
            f'<span class="hg-lane-value">{porcentaje(valor)}</span></div>')
    return '<div class="hg-lanes">' + "".join(partes) + "</div>"


def kpis_html(items):
    """Bloques KPI: items = [(etiqueta, valor, nota)]."""
    bloques = "".join(
        f'<div class="hg-kpi"><div class="hg-kpi-label">{esc(e)}</div>'
        f'<div class="hg-kpi-value" style="color:{PALETA[i % len(PALETA)]}">{esc(v)}</div>'
        f'<div class="hg-kpi-note">{esc(n)}</div></div>'
        for i, (e, v, n) in enumerate(items))
    return f'<div class="hg-kpis">{bloques}</div>'


def encabezado_html(metricas):
    """Barra superior: título, subtítulo y chips con la exactitud de prueba de cada CNN."""
    chips = "".join(
        f'<div class="hg-chip"><span class="hg-chip-dot" style="background:{color}"></span>'
        f'<span class="hg-chip-label">CNN {nombre}</span>'
        f'<span class="hg-chip-value">{porcentaje(metricas.get(tipo))}</span></div>'
        for tipo, nombre, color in (("hojas", "hojas", TEAL), ("frutos", "frutos", LIMA)))
    return ('<div class="hg-header"><div class="hg-brand"><div class="hg-logo">🥑</div><div>'
            '<div class="hg-title">HassGuard</div>'
            '<div class="hg-subtitle">Detección de enfermedades del aguacate Hass · manejo según documentos · '
            'insumos ICA</div></div></div>'
            f'<div class="hg-chips"><span class="hg-chips-caption">Exactitud en prueba</span>{chips}</div></div>')


LINEA_FUENTES = re.compile(r"📄 Fuentes: (.+)")
CITA = re.compile(r"(.+), página (\d+)$")


def citas_aceptadas(detalle):
    """[(archivo, página)] de las líneas "📄 Fuentes: a.pdf, página 3; …" que deja el arnés
    cuando acepta una respuesta (los fragmentos rechazados no se citan)."""
    citas = []
    for linea in LINEA_FUENTES.findall(detalle or ""):
        for parte in linea.split("; "):
            coincide = CITA.match(parte.strip())
            if coincide:
                citas.append((coincide.group(1).strip(), int(coincide.group(2))))
    return list(dict.fromkeys(citas))


def fuentes_html(detalle):
    """Lista tipo "stream" con una fila por documento y página citados en el detalle del arnés."""
    citas = citas_aceptadas(detalle)
    if not citas:
        return '<div class="hg-empty">Sin fuentes citadas para este diagnóstico.</div>'
    filas = []
    for i, (doc, pag) in enumerate(citas):
        color = PALETA[i % len(PALETA)]
        filas.append(
            f'<div class="hg-stream-row"><span class="hg-stream-icon" style="background:{color}22;'
            f'color:{color};border-color:{color}66">📄</span>'
            f'<span class="hg-stream-name" title="{esc(doc)}">{esc(doc)}</span>'
            f'<span class="hg-stream-meta">página {pag}</span></div>')
    return '<div class="hg-stream">' + "".join(filas) + "</div>"


def vacio(texto):
    return f'<div class="hg-empty">{esc(texto)}</div>'


# ---------------------------------------------------------------- tema, CSS y JS

def tema():
    """Tema oscuro (mismos valores en modo claro y oscuro: el tablero siempre es oscuro)."""
    import gradio as gr
    valores = {
        "body_background_fill": FONDO, "background_fill_primary": TARJETA,
        "background_fill_secondary": "#0f1a24", "block_background_fill": TARJETA,
        "block_border_color": BORDE, "block_border_width": "1px", "block_radius": "18px",
        "block_shadow": "0 10px 30px rgba(0,0,0,0.35)", "block_label_background_fill": "transparent",
        "block_label_text_color": TENUE, "block_title_text_color": TENUE, "block_label_border_color": BORDE,
        "body_text_color": TEXTO, "body_text_color_subdued": TENUE, "border_color_primary": BORDE,
        "border_color_accent": TEAL, "color_accent": TEAL, "color_accent_soft": "rgba(94,230,208,0.12)",
        "input_background_fill": "#0e1822", "input_border_color": BORDE, "input_radius": "12px",
        "input_background_fill_focus": "#0e1822", "input_border_color_focus": TEAL,
        "button_primary_background_fill": f"linear-gradient(90deg, {TEAL}, {LIMA})",
        "button_primary_background_fill_hover": f"linear-gradient(90deg, {LIMA}, {TEAL})",
        "button_primary_text_color": FONDO, "button_primary_border_color": "transparent",
        "button_secondary_background_fill": "#182735", "button_secondary_background_fill_hover": "#1f3242",
        "button_secondary_text_color": TEXTO, "button_secondary_border_color": BORDE,
        "button_large_radius": "12px", "button_medium_radius": "12px", "button_small_radius": "10px",
        "table_even_background_fill": "#0f1a24", "table_odd_background_fill": "#132130",
        "table_border_color": BORDE, "table_row_focus": "rgba(94,230,208,0.10)",
        "checkbox_label_background_fill": "#0e1822", "checkbox_label_background_fill_selected": "rgba(94,230,208,0.15)",
        "checkbox_label_border_color": BORDE, "checkbox_label_text_color": TEXTO,
        "checkbox_label_text_color_selected": TEAL, "checkbox_background_color": "#0e1822",
        "checkbox_background_color_selected": TEAL, "checkbox_border_color": TENUE,
        "panel_background_fill": TARJETA, "panel_border_color": BORDE,
        "link_text_color": AZUL, "link_text_color_hover": TEAL, "link_text_color_visited": AZUL,
        "code_background_fill": "#0e1822", "shadow_drop": "none", "shadow_spread": "0px",
        "loader_color": TEAL, "slider_color": TEAL,
    }
    import inspect
    admitidos = inspect.signature(gr.themes.Base.set).parameters
    valores = {k: v for k, v in valores.items() if k in admitidos}
    valores.update({f"{k}_dark": v for k, v in list(valores.items()) if f"{k}_dark" in admitidos})
    return gr.themes.Base(primary_hue="teal", secondary_hue="lime", neutral_hue="slate",
                          font=["Inter", "Segoe UI", "system-ui", "sans-serif"]).set(**valores)


# Fuerza el modo oscuro de Gradio aunque el navegador esté en modo claro.
JS = "() => { document.body.classList.add('dark'); document.documentElement.style.colorScheme = 'dark'; }"

CSS = f"""
:root, .dark {{ color-scheme: dark; }}
html, body {{ background:{FONDO} !important; }}
body, gradio-app, .gradio-container {{
  background: radial-gradient(1200px 600px at 15% -10%, #15283a 0%, {FONDO} 55%) {FONDO} fixed !important;
  min-height:100vh;
}}
.gradio-container {{ max-width: 1440px !important; margin: 0 auto !important; padding: 18px 22px !important; }}
footer {{ opacity: .45; }}

/* ---------- encabezado ---------- */
.hg-header {{ display:flex; align-items:center; justify-content:space-between; gap:18px; flex-wrap:wrap;
  padding:16px 22px; border-radius:20px; background:linear-gradient(180deg,#152330,#111c26);
  border:1px solid {BORDE}; box-shadow:0 10px 30px rgba(0,0,0,.35); }}
.hg-brand {{ display:flex; align-items:center; gap:14px; }}
.hg-logo {{ width:46px; height:46px; border-radius:50%; display:grid; place-items:center; font-size:24px;
  border:2px solid {TEAL}; box-shadow:0 0 18px rgba(94,230,208,.35); background:#0e1822; }}
.hg-title {{ font-size:22px; font-weight:800; color:{TEXTO}; letter-spacing:.3px; }}
.hg-subtitle {{ font-size:12.5px; color:{TENUE}; margin-top:2px; }}
.hg-chips {{ display:flex; align-items:center; gap:10px; flex-wrap:wrap; }}
.hg-chips-caption {{ font-size:11px; color:{TENUE}; text-transform:uppercase; letter-spacing:.8px; }}
.hg-chip {{ display:flex; align-items:center; gap:8px; padding:7px 14px; border-radius:999px;
  background:#0e1822; border:1px solid {BORDE}; }}
.hg-chip-dot {{ width:8px; height:8px; border-radius:50%; box-shadow:0 0 8px currentColor; }}
.hg-chip-label {{ font-size:12px; color:{TENUE}; }}
.hg-chip-value {{ font-size:15px; font-weight:800; color:{TEXTO}; }}

/* ---------- navegación: barra lateral con píldoras ---------- */
#hg-nav {{ display:grid !important; grid-template-columns: 220px minmax(0, 1fr); column-gap:18px; align-items:start;
  margin-top:14px; }}
#hg-nav > .tab-wrapper {{ grid-column:1; grid-row:1 / span 20; position:sticky; top:14px; height:auto !important;
  border:none !important; padding:0 !important; }}
#hg-nav > .tabitem, #hg-nav > [role="tabpanel"] {{ grid-column:2; grid-row:1; border:none !important;
  background:transparent !important; padding:0 !important; margin:0 !important; }}
#hg-nav .tab-container[role="tablist"] {{ display:flex !important; flex-direction:column; align-items:stretch; gap:6px;
  height:auto !important; padding:12px 10px !important; border-radius:20px; overflow:visible !important;
  background:linear-gradient(180deg,#152330,#111c26); border:1px solid {BORDE} !important;
  box-shadow:0 10px 30px rgba(0,0,0,.35); }}
#hg-nav .tab-container[role="tablist"]::before {{ content:"MENÚ"; font-size:10.5px; letter-spacing:1.2px; color:{TENUE};
  padding:2px 12px 8px; }}
#hg-nav button[role="tab"] {{ display:flex !important; align-items:center; gap:10px; width:100%; text-align:left;
  justify-content:flex-start; border-radius:14px !important; padding:11px 14px !important; height:auto !important;
  color:{TENUE} !important; border:1px solid transparent !important; background:transparent; font-weight:600;
  white-space:normal; }}
#hg-nav button[role="tab"]:hover {{ background:rgba(255,255,255,.04); color:{TEXTO} !important; }}
#hg-nav button[role="tab"]::before {{ width:28px; height:28px; flex:none; border-radius:50%; display:grid; place-items:center;
  font-size:14px; background:#0e1822; border:1px solid {BORDE}; }}
#hg-nav button[role="tab"]:nth-of-type(1)::before {{ content:"🩺"; }}
#hg-nav button[role="tab"]:nth-of-type(2)::before {{ content:"📚"; }}
#hg-nav button[role="tab"]:nth-of-type(3)::before {{ content:"📊"; }}
#hg-nav button[role="tab"]:nth-of-type(4)::before {{ content:"🧪"; }}
#hg-nav button[role="tab"].selected, #hg-nav button[role="tab"][aria-selected="true"] {{
  background:rgba(94,230,208,.12) !important; color:{TEAL} !important; border-color:rgba(94,230,208,.35) !important; }}
#hg-nav button[role="tab"].selected::after, #hg-nav button[role="tab"][aria-selected="true"]::after {{ display:none !important; }}
#hg-nav .overflow-menu {{ display:none !important; }}
@media (max-width: 900px) {{
  #hg-nav {{ grid-template-columns: 1fr; }}
  #hg-nav > .tab-wrapper {{ grid-row:auto; position:static; }}
  #hg-nav > .tabitem, #hg-nav > [role="tabpanel"] {{ grid-row:auto; }}
  #hg-nav .tab-container[role="tablist"] {{ flex-direction:row; flex-wrap:wrap; }}
}}

/* ---------- tarjetas ---------- */
.hg-card {{ background:linear-gradient(180deg,rgba(21,35,48,.92),rgba(16,27,37,.92)) !important;
  border:1px solid {BORDE} !important; border-radius:20px !important; padding:16px 18px !important;
  box-shadow:0 10px 30px rgba(0,0,0,.35), inset 0 1px 0 rgba(255,255,255,.04) !important; gap:12px !important; }}
.hg-card .block, .hg-card .form {{ background:transparent !important; box-shadow:none !important; }}
.hg-card .block {{ border-color:{BORDE} !important; }}
.hg-card-title {{ font-size:15px; font-weight:700; color:{TEXTO}; }}
.hg-card-sub {{ font-size:12px; color:{TENUE}; margin-top:2px; }}
.hg-empty {{ color:{TENUE}; font-size:13px; padding:14px; border:1px dashed {BORDE}; border-radius:14px; text-align:center; }}
.hg-note {{ font-size:12px; color:{TENUE}; }}
.hg-card .prose, .hg-card .md {{ font-size:14px; padding:0 6px !important; overflow:visible !important; }}

/* ---------- diagnóstico ---------- */
.hg-diag {{ display:flex; gap:18px; align-items:center; flex-wrap:wrap; }}
.hg-diag-info {{ flex:1; min-width:180px; }}
.hg-diag-name {{ font-size:20px; font-weight:800; color:{TEXTO}; }}
.hg-diag-agent {{ font-size:13px; color:{TENUE}; margin-top:4px; }}
.hg-tag {{ display:inline-block; margin-top:10px; padding:4px 10px; border-radius:999px; font-size:11.5px;
  font-weight:700; letter-spacing:.4px; }}
.hg-warning {{ margin-top:12px; padding:10px 12px; border-radius:12px; font-size:12.5px; color:{AMBAR};
  background:rgba(245,184,91,.08); border:1px solid rgba(245,184,91,.35); }}
.hg-disclaimer {{ margin-top:12px; font-size:12px; color:{TENUE}; font-style:italic; }}
.hg-ring {{ filter: drop-shadow(0 0 10px rgba(94,230,208,.25)); }}

/* ---------- carriles ---------- */
.hg-lanes {{ display:flex; flex-direction:column; gap:16px; padding:6px 2px; }}
.hg-lane {{ display:grid; grid-template-columns: minmax(90px, 34%) 1fr 48px; align-items:center; gap:12px; }}
.hg-lane-label {{ font-size:12.5px; color:{TENUE}; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }}
.hg-lane-track {{ height:9px; border-radius:999px; background:rgba(255,255,255,.07); overflow:hidden; }}
.hg-lane-bar {{ height:100%; border-radius:999px; }}
.hg-lane-value {{ font-size:13px; font-weight:700; color:{TEXTO}; text-align:right; }}

/* ---------- stream ---------- */
.hg-stream {{ display:flex; flex-direction:column; gap:10px; }}
.hg-stream-row {{ display:flex; align-items:center; gap:12px; padding:8px 10px; border-radius:14px;
  background:rgba(255,255,255,.025); border:1px solid {BORDE}; }}
.hg-stream-icon {{ width:32px; height:32px; flex:none; border-radius:50%; display:grid; place-items:center;
  font-size:14px; border:1px solid; }}
.hg-stream-name {{ flex:1; font-size:13px; color:{TEXTO}; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }}
.hg-stream-meta {{ font-size:12px; font-weight:700; color:{TENUE}; white-space:nowrap; }}

/* ---------- KPI ---------- */
.hg-kpis {{ display:grid; grid-template-columns:repeat(auto-fit, minmax(150px, 1fr)); gap:12px; }}
.hg-kpi {{ padding:14px 16px; border-radius:16px; background:linear-gradient(180deg,#152330,#111c26);
  border:1px solid {BORDE}; box-shadow:0 8px 22px rgba(0,0,0,.3); }}
.hg-kpi-label {{ font-size:11px; color:{TENUE}; text-transform:uppercase; letter-spacing:.8px; }}
.hg-kpi-value {{ font-size:26px; font-weight:800; margin-top:4px; }}
.hg-kpi-note {{ font-size:12px; color:{TENUE}; }}

/* ---------- tablas y gráficos ---------- */
.hg-card table {{ font-size:12.5px; }}
.hg-card .plot-container, .hg-plot, .hg-plot .block, .hg-card .hg-plot {{ background:transparent !important;
  border:none !important; box-shadow:none !important; }}
"""
