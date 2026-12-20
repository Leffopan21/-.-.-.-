# -*- coding: utf-8 -*-
"""
app_antissa.py — Ψηφιακή Πλατφόρμα Μηχανικού Σχεδιασμού ΕΕΛ
Άντισσα – Τζίθρα – Κάμπος – Γαββαθάς – Λιώτα (Δήμος Δυτικής Λέσβου, 1.000 ΙΚ)
ΑΠΘ — Τμήμα Μηχανολόγων Μηχανικών — Μάθημα Τ.Ε.Ν.Υ.Α. (2025–2026)
Εκπόνηση: Ελευθέριος Π. | Διδάσκων: Β. Διαμαντής
"""
import html
import inspect
import json
import math
import os
import re
import urllib.request
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

import eel_engine

# ------------------------------------------------------------------------------
# Plotly 7+ (MapLibre Scattermap) & Streamlit 1.45+ Compatibility
# ------------------------------------------------------------------------------
_HAS_SCATTERMAP = hasattr(go, "Scattermap")
ScatterMapTrace = go.Scattermap if _HAS_SCATTERMAP else go.Scattermapbox
_MAP_LAYOUT_KEY = "map" if _HAS_SCATTERMAP else "mapbox"


def _width_kwargs(fn):
    """Uses modern width='stretch' on newer Streamlit, falls back cleanly on older versions."""
    params = inspect.signature(fn).parameters
    if "width" in params:
        return {"width": "stretch"}
    return {"use_container_width": True}


def show_plotly(fig):
    st.plotly_chart(fig, **_width_kwargs(st.plotly_chart))



_SPEC_SUB_RE = re.compile(r"(?:NO[₃3]_(denit|e)|NH[₄4]_(e)|NOx_(nit))")
_GEN_SUB_RE  = re.compile(r"(?<!\w)([A-Za-zΑ-Ωα-ωΔΣ·]+)_([A-Za-zΑ-Ωα-ω0-9]+(?:,[A-Za-zΑ-Ωα-ω0-9]+)*)")


_GREEK_UPPER_MAP = str.maketrans(
    "αβγδεζηθικλμνξοπρσςτυφχψωάέήίόύώϊϋΐΰΆΈΉΊΌΎΏ",
    "ΑΒΓΔΕΖΗΘΙΚΛΜΝΞΟΠΡΣΣΤΥΦΧΨΩΑΕΗΙΟΥΩΪΫΪΫΑΕΗΙΟΥΩ",
)


def greek_upper(text: str) -> str:
    """Μετατρέπει ελληνικά σε κεφαλαία ΧΩΡΙΣ τόνους (διατηρώντας διαλυτικά και μονάδες όπως kWp)."""
    return str(text).translate(_GREEK_UPPER_MAP)


def fmt_sub_html(text: str) -> str:
    """Escapes text safely and renders engineering '_' indices as real HTML <sub> subscripts."""
    esc = html.escape(str(text))
    def _repl_spec(m):
        full = m.group(0)
        if full.startswith("NOx_"):
            return f"NO<sub>x,{m.group(3)}</sub>"
        if full.startswith("NO"):
            return f"NO<sub>3,{m.group(1)}</sub>"
        if full.startswith("NH"):
            return f"NH<sub>4,{m.group(2)}</sub>"
        return full
    esc = _SPEC_SUB_RE.sub(_repl_spec, esc)
    esc = _GEN_SUB_RE.sub(r"\1<sub>\2</sub>", esc)
    return esc

def render_table(headers, rows, right_cols=None, badge_cols=None, link_cols=None, highlight_last=False, col_widths=None):
    """Renders a crisp, full-width, wrap-friendly HTML engineering table (ZERO horizontal scrollbar)."""
    right_cols = set(right_cols or [])
    badge_cols = set(badge_cols or [])
    link_cols = set(link_cols or [])
    col_widths = col_widths or []

    ths = ""
    for i, h in enumerate(headers):
        al = "right" if i in right_cols else ("center" if (i in badge_cols or i in link_cols) else "left")
        w_style = f"width:{col_widths[i]};" if i < len(col_widths) and col_widths[i] else ""
        ths += f'<th style="text-align:{al};{w_style}">{fmt_sub_html(h)}</th>'

    trs = ""
    n_rows = len(rows)
    for r_idx, row in enumerate(rows):
        row_cls = "tot-row" if (highlight_last and r_idx == n_rows - 1) else ("alt-row" if r_idx % 2 == 1 else "")
        tds = ""
        for c_idx, val in enumerate(row):
            al = "right" if c_idx in right_cols else ("center" if (c_idx in badge_cols or c_idx in link_cols) else "left")
            if c_idx in link_cols and isinstance(val, tuple) and len(val) == 2:
                lbl_l, url_l = val
                if url_l:
                    cell_html = (
                        f'<a href="{html.escape(url_l, quote=True)}" target="_blank" rel="noopener noreferrer" '
                        f'style="color:#1B4F72;text-decoration:underline;font-weight:600;">{html.escape(lbl_l)}</a>'
                    )
                else:
                    cell_html = f'<span style="color:#616E7C;font-style:italic;">{html.escape(lbl_l)}</span>'
            else:
                s = str(val)
                if c_idx in badge_cols:
                    u = s.upper()
                    if "PASS" in u or "ΕΠΙΛΕΓΜ" in u or "ΒΕΛΤΙΣΤ" in u:
                        cell_html = f'<span class="badge pass">{html.escape(s)}</span>'
                    elif "FAIL" in u or "ΑΠΟΡΡΙΠΤ" in u or "ΑΣΥΜΦΟΡ" in u:
                        cell_html = f'<span class="badge fail">{html.escape(s)}</span>'
                    elif "WARN" in u or "CHECK" in u or "ΔΥΣΚΟΛ" in u:
                        cell_html = f'<span class="badge warn">{html.escape(s)}</span>'
                    else:
                        cell_html = html.escape(s)
                else:
                    cell_html = fmt_sub_html(s)
            tds += f'<td style="text-align:{al};">{cell_html}</td>'
        trs += f'<tr class="{row_cls}">{tds}</tr>'

    st.markdown(
        f'<table class="eng-table"><thead><tr>{ths}</tr></thead><tbody>{trs}</tbody></table>',
        unsafe_allow_html=True,
    )


def haversine_m(lat1, lon1, lat2, lon2):
    """Γεωδαιτική απόσταση σε μέτρα μεταξύ δύο σημείων (lat, lon)."""
    r_earth = 6371000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    return 2.0 * r_earth * math.asin(math.sqrt(a))


def polyline_length_km(lats, lons):
    tot = 0.0
    for i in range(len(lats) - 1):
        tot += haversine_m(lats[i], lons[i], lats[i + 1], lons[i + 1])
    return tot / 1000.0


def find_first_merge_point(lats_branch, lons_branch, lats_main, lons_main, tol_m=50.0):
    """
    Εντοπίζει τον ακριβή πρώτο κόμβο όπου ο κλάδος (π.χ. Υπάρχουσα ΕΕΛ → Κάμπος)
    συναντά τον κύριο επαρχιακό άξονα (Άντισσα → Κάμπος / Διασταύρωση Γαββαθά),
    ώστε ο αγωγός με αντλία να σταματά ΑΚΡΙΒΩΣ στη διασταύρωση και μετά να είναι 100% φυσική ροή.
    """
    for i in range(len(lats_branch)):
        blat, blon = lats_branch[i], lons_branch[i]
        for j in range(len(lats_main)):
            if haversine_m(blat, blon, lats_main[j], lons_main[j]) <= tol_m:
                p_lats = lats_branch[:i] + [lats_main[j]]
                p_lons = lons_branch[:i] + [lons_main[j]]
                return p_lats, p_lons, (lats_main[j], lons_main[j]), True
    return lats_branch, lons_branch, (lats_branch[-1], lons_branch[-1]), False


@st.cache_data(ttl=86400, show_spinner=False)
def fetch_road_route(waypoints_tuple, attach_endpoints=True):
    """
    Fetches real road-following polyline from OpenStreetMap (OSRM public router)
    so sewer pipelines follow the existing provincial/rural road network
    and seamlessly attach to the exact origin/destination pins.
    Falls back gracefully to straight waypoints if offline.
    """
    coords_str = ";".join(f"{lon:.6f},{lat:.6f}" for lat, lon in waypoints_tuple)
    url = f"https://router.project-osrm.org/route/v1/driving/{coords_str}?overview=full&geometries=geojson"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "EEL-Antissa-AUTh-TENYA/2.2"})
        with urllib.request.urlopen(req, timeout=4.5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        if data.get("code") == "Ok" and data.get("routes"):
            geom = data["routes"][0]["geometry"]["coordinates"]
            lats = [pt[1] for pt in geom]
            lons = [pt[0] for pt in geom]
            if attach_endpoints and lats:
                if haversine_m(lats[0], lons[0], waypoints_tuple[0][0], waypoints_tuple[0][1]) > 5.0:
                    lats = [waypoints_tuple[0][0]] + lats
                    lons = [waypoints_tuple[0][1]] + lons
                if haversine_m(lats[-1], lons[-1], waypoints_tuple[-1][0], waypoints_tuple[-1][1]) > 5.0:
                    lats = lats + [waypoints_tuple[-1][0]]
                    lons = lons + [waypoints_tuple[-1][1]]
            dist_km = polyline_length_km(lats, lons)
            return lats, lons, dist_km, True
    except Exception:
        pass
    lats = [pt[0] for pt in waypoints_tuple]
    lons = [pt[1] for pt in waypoints_tuple]
    return lats, lons, polyline_length_km(lats, lons), False


# ------------------------------------------------------------------------------
# Exact Verified GPS Coordinates (DMS -> Decimal Degrees)
# ------------------------------------------------------------------------------
COORDS = {
    "antissa":    (39.233514, 25.979961),  # 39°14'00.65"N 25°58'47.86"E
    "existing":   (39.238678, 25.996506),  # 39°14'19.24"N 25°59'47.42"E (Υπάρχουσα ΕΕΛ Βούλγαρη)
    "tzithra":    (39.230303, 25.996422),  # 39°13'49.09"N 25°59'47.12"E
    "liota":      (39.269944, 25.966997),  # 39°16'11.80"N 25°58'01.19"E
    "gavvathas":  (39.282844, 25.972875),  # 39°16'58.24"N 25°58'22.35"E
    "kampos":     (39.269475, 25.988131),  # 39°16'10.11"N 25°59'17.27"E (Κάμπος / Κύρια Διασταύρωση)
    "new_site":   (39.274442, 25.999017),  # 39°16'27.99"N 25°59'56.46"E (Νέα Θέση Α – υφιστάμενο κτίριο νερού)
    "reservoir":  (39.272700, 26.002200),  # Παραπλεύρως Νέας Θέσης Α (~300 m) για Ταμιευτήρα 18.000 m³ & MAR
    "lapsarna":   (39.280853, 25.920522),  # 39°16′51,07″N 25°55′13,88″E (Παραλία Λαψάρνων – Εκτός, Αρχαιολ. Χώρος)
    "pedino":     (39.265478, 25.933514),  # 39°15′55,72″N 25°56′00,65″E (Πεδινό – Εκτός λεκάνης, 10 κάτοικοι)
    "moni":       (39.222500, 25.948000),  # Μονή Υψηλού (Εκτός – +510 m)
}

# ------------------------------------------------------------------------------
# Page Configuration & Clean Engineering CSS
# ------------------------------------------------------------------------------
st.set_page_config(
    page_title="ΕΕΛ Άντισσας–Γαββαθά | Μελέτη Σχεδιασμού 1.000 ΙΚ (Τ.Ε.Ν.Υ.Α.)",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
  .block-container { padding-top: 1.8rem !important; padding-bottom: 2.5rem; max-width: 1420px; }
  header[data-testid="stHeader"] { background: transparent !important; border-bottom: none !important; }
  [data-testid="stToolbar"], [data-testid="stDecoration"], #MainMenu, footer { display: none !important; }

  /* Executive Masthead */
  .masthead {
    background: linear-gradient(135deg, #0F2942 0%, #1B4366 65%, #1E5631 100%);
    color: #FFFFFF;
    padding: 1.15rem 1.55rem;
    border-radius: 8px;
    margin-bottom: 0.95rem;
    box-shadow: 0 2px 10px rgba(15,41,66,0.12);
  }
  .masthead-kicker { font-size: 0.75rem; letter-spacing: 0.09em; color: #B7D4E8; font-weight: 600; margin-bottom: 0.2rem; }
  .masthead-title  { font-size: 1.46rem; font-weight: 700; margin: 0; line-height: 1.25; }
  .masthead-sub    { font-size: 0.85rem; color: #DCE8F2; margin-top: 0.28rem; }

  /* KPI Cards */
  .kpi-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 0.8rem; margin: 0.45rem 0 0.85rem 0; }
  .kpi-card {
    background: #FFFFFF;
    border: 1px solid #DCE3EA;
    border-left: 4px solid #0F2942;
    border-radius: 6px;
    padding: 0.78rem 0.95rem;
    box-shadow: 0 1px 3px rgba(15,41,66,0.05);
  }
  .kpi-card.green { border-left-color: #1E6F50; }
  .kpi-card.amber { border-left-color: #B7791F; }
  .kpi-card.red   { border-left-color: #B83227; }
  .kpi-label { font-size: 0.72rem; letter-spacing: 0.04em; color: #52606D; font-weight: 700; }
  .kpi-value { font-size: 1.40rem; font-weight: 700; color: #0F2942; margin: 0.14rem 0; font-variant-numeric: tabular-nums; }
  .kpi-note  { font-size: 0.76rem; color: #616E7C; line-height: 1.3; }

  /* Colored Navigation Grid Buttons (4 top + 3 bottom, NO scrolling) */
  .nav-wrap-title {
    font-size: 0.78rem;
    font-weight: 700;
    letter-spacing: 0.06em;
    color: #52606D;
    margin: 0.5rem 0 0.35rem 0;
  }
  div.stButton > button[kind="secondary"] {
    background: #EDF4FB;
    color: #0F2942;
    border: 1.5px solid #B7CFE5;
    border-radius: 8px;
    font-weight: 600;
    font-size: 0.88rem;
    padding: 0.58rem 0.75rem;
    transition: all 0.16s ease;
    box-shadow: 0 1px 2px rgba(15,41,66,0.05);
  }
  div.stButton > button[kind="secondary"]:hover {
    background: #D9E8F7;
    border-color: #1B4366;
    color: #0F2942;
    transform: translateY(-1px);
  }
  div.stButton > button[kind="primary"] {
    background: linear-gradient(135deg, #0F2942 0%, #1E6F50 100%);
    color: #FFFFFF;
    border: 1.5px solid #0F2942;
    border-radius: 8px;
    font-weight: 700;
    font-size: 0.88rem;
    padding: 0.58rem 0.75rem;
    box-shadow: 0 3px 8px rgba(15,41,66,0.18);
  }

  /* Section Titles */
  .sec-title {
    font-size: 1.08rem;
    font-weight: 700;
    color: #0F2942;
    border-bottom: 2px solid #0F2942;
    padding-bottom: 0.25rem;
    margin-top: 1.15rem;
    margin-bottom: 0.75rem;
  }

  /* Technical Callouts */
  .tech-note {
    background: #F4F7FA;
    border-left: 4px solid #1B4366;
    padding: 0.82rem 1.05rem;
    border-radius: 0 6px 6px 0;
    font-size: 0.88rem;
    color: #1F2933;
    margin: 0.65rem 0 0.9rem 0;
    line-height: 1.52;
  }
  .tech-note.olive { background: #F1F8F5; border-left-color: #1E6F50; }
  .tech-note.warn  { background: #FEF8EC; border-left-color: #B7791F; }

  /* Full-Width Engineering Tables (No Horizontal Scroll) */
  table.eng-table {
    width: 100%;
    border-collapse: collapse;
    font-size: 0.86rem;
    margin: 0.35rem 0 1.05rem 0;
    background: #FFFFFF;
    border: 1px solid #D9E2EC;
    border-radius: 6px;
    overflow: hidden;
    table-layout: auto;
  }
  table.eng-table thead th {
    background: #1B4366;
    color: #FFFFFF;
    font-weight: 600;
    padding: 0.55rem 0.75rem;
    border-bottom: 2px solid #0F2942;
    white-space: normal;
  }
  table.eng-table tbody td {
    padding: 0.5rem 0.75rem;
    border-bottom: 1px solid #E4E9F0;
    color: #1F2933;
    vertical-align: middle;
    word-wrap: break-word;
    white-space: normal;
    line-height: 1.38;
  }
  table.eng-table tbody tr.alt-row { background: #F8FAFC; }
  table.eng-table tbody tr.tot-row { background: #E6EEF5; font-weight: 700; border-top: 2px solid #0F2942; }
  table.eng-table tbody tr.tot-row td { color: #0F2942; }

  /* Status Badges */
  .badge {
    display: inline-block;
    padding: 0.18rem 0.52rem;
    border-radius: 4px;
    font-weight: 700;
    font-size: 0.76rem;
    letter-spacing: 0.02em;
    white-space: nowrap;
  }
  .badge.pass { background: #E6F4EA; color: #137333; border: 1px solid #B7DFC2; }
  .badge.fail { background: #FCE8E6; color: #A50E0E; border: 1px solid #F5C2BE; }
  .badge.warn { background: #FEF3C7; color: #92400E; border: 1px solid #FCD34D; }

  /* 2-Column Compact Map Legend (Left: Pipelines | Right: Sites & Settlements) */
  .map-legend-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 1.0rem;
    background: #FFFFFF;
    border: 1px solid #D9E2EC;
    border-radius: 8px;
    padding: 0.75rem 1.05rem;
    margin: 0.45rem 0 0.7rem 0;
    font-size: 0.82rem;
    color: #1F2933;
  }
  .map-legend-col h4 {
    margin: 0 0 0.4rem 0;
    font-size: 0.80rem;
    letter-spacing: 0.05em;
    color: #0F2942;
    border-bottom: 1.5px solid #DCE3EA;
    padding-bottom: 0.22rem;
  }
  .leg-item {
    display: flex;
    align-items: center;
    gap: 0.5rem;
    margin: 0.26rem 0;
    line-height: 1.3;
  }
  .leg-line {
    display: inline-block;
    width: 24px;
    height: 4px;
    border-radius: 2px;
    flex-shrink: 0;
  }
  .leg-dot {
    display: inline-block;
    width: 11px;
    height: 11px;
    border-radius: 50%;
    flex-shrink: 0;
    margin: 0 6px;
  }
  @media (max-width: 820px) { .map-legend-grid { grid-template-columns: 1fr; } }
  sub { font-size: 0.74em; line-height: 0; position: relative; vertical-align: baseline; bottom: -0.22em; }
  @media (max-width: 960px) { .kpi-grid { grid-template-columns: repeat(2, 1fr); } }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

HERE = os.path.dirname(os.path.abspath(__file__))

@st.cache_data
def load_json(name):
    with open(os.path.join(HERE, name), encoding="utf-8") as fh:
        return json.load(fh)

CFG = load_json("antissa_eel_config.json")
ECON_BASE = load_json("antissa_eel_economics.json")

# Fixed base design (1000 PE, v2 optimized)
BASE_DESIGN = eel_engine.design_wwtp(PE=1000.0, T_ww=20.0)
FIXED_VOLS_V2 = BASE_DESIGN["fixed_volumes_export"]

def fmt_gr(val, dec=1):
    s = f"{val:,.{dec}f}"
    return s.replace(",", "_").replace(".", ",").replace("_", ".")

def kpi_html(cards):
    items = ""
    for cls, lbl, val, note in cards:
        items += f'<div class="kpi-card {cls}"><div class="kpi-label">{fmt_sub_html(greek_upper(lbl))}</div><div class="kpi-value">{fmt_sub_html(val)}</div><div class="kpi-note">{fmt_sub_html(note)}</div></div>'
    return f'<div class="kpi-grid">{items}</div>'

# ------------------------------------------------------------------------------
# Sidebar Controls — Synchronized Preset State
# ------------------------------------------------------------------------------
PRESETS = {
    "Σχεδιασμός Βάσης (1.000 ΙΚ, 20°C)": (1000, 20.0, False),
    "Χειμώνας 2026 – Μόνιμοι (808 ΙΚ, 12°C)": (808, 12.0, False),
    "Ρεαλιστική Αιχμή Αυγούστου (1.143 ΙΚ, 24°C)": (1143, 24.0, False),
    "Δημογραφική Πτώση 2040 (550 ΙΚ, 12°C)": (550, 12.0, True),
    "Ακραία Αιχμή Δεκαπενταυγούστου (1.425 ΙΚ, 25°C)": (1425, 25.0, False),
    "Προσαρμοσμένες Παράμετροι": (1000, 20.0, False),
}

if "scenario_preset" not in st.session_state:
    st.session_state.scenario_preset = "Σχεδιασμός Βάσης (1.000 ΙΚ, 20°C)"
if "pe_sim" not in st.session_state:
    st.session_state.pe_sim = 1000
if "t_sim" not in st.session_state:
    st.session_state.t_sim = 20.0
if "modular_half" not in st.session_state:
    st.session_state.modular_half = False
if "active_section" not in st.session_state:
    st.session_state.active_section = 0


def _on_preset_change():
    sel = st.session_state.scenario_preset
    if sel != "Προσαρμοσμένες Παράμετροι":
        p, t, m = PRESETS[sel]
        st.session_state.pe_sim = p
        st.session_state.t_sim = float(t)
        st.session_state.modular_half = m


with st.sidebar:
    st.markdown("### Παράμετροι Προσομοίωσης")
    scenario_preset = st.selectbox(
        "Προεπιλεγμένο Σενάριο",
        list(PRESETS.keys()),
        key="scenario_preset",
        on_change=_on_preset_change,
    )
    lock = scenario_preset != "Προσαρμοσμένες Παράμετροι"

    PE_sim = st.slider("Ισοδύναμος Πληθυσμός (ΙΚ)", 300, 1700, step=10, key="pe_sim", disabled=lock)
    T_sim = st.slider("Θερμοκρασία Λυμάτων T (°C)", 10.0, 28.0, step=0.5, key="t_sim", disabled=lock)
    modular_half = st.toggle(
        "Λειτουργία Modular 1/2 Γραμμών (94,5 m³)",
        key="modular_half",
        disabled=lock,
        help="Ενεργοποιείται μόνο σε χειμερινή/δημογραφική υποφόρτιση (<700 ΙΚ). Για 1.000 ΙΚ λειτουργούν 2/2 γραμμές (189 m³).",
    )
    if modular_half and PE_sim > 700:
        st.warning("Προσοχή: Η λειτουργία 1/2 γραμμών (94,5 m³) προορίζεται μόνο για υποφόρτιση <700 ΙΚ!")

    st.divider()
    st.markdown("### Παράμετροι Επαναχρησιμοποίησης")
    olive_need = st.slider("Αρδευτική Ανάγκη Ελαιώνα (m³/στρ.·έτος)", 140, 280, 200, step=10)
    res_cap = st.slider("Χωρητικότητα Ταμιευτήρα (m³)", 6000, 26000, 18000, step=1000)

    st.divider()
    st.markdown("### Οικονομικές Παράμετροι")
    espa_grant = st.slider("Επιδότηση ΕΣΠΑ (%)", 0, 100, 85, step=5)
    p_elec = st.slider("Τιμή Ηλεκτρικής Ενέργειας (€/kWh)", 0.14, 0.35, 0.22, step=0.01)

    st.divider()
    st.caption(
        "Εκπόνηση: Ελευθέριος Π.\n"
        "ΑΠΘ · Τμήμα Μηχανολόγων Μηχανικών\n"
        "Μάθημα: Τ.Ε.Ν.Υ.Α. (2025–2026)\n"
        "Διδάσκων: Β. Διαμαντής\n"
        "ΚΥΑ 145116/2011 · Οδηγία (ΕΕ) 2024/3019"
    )

# Compute current simulation on the fixed constructed v2 plant (1 or 2 lanes)
fvol_active = dict(FIXED_VOLS_V2)
if modular_half:
    fvol_active["V_anox"] = FIXED_VOLS_V2["V_anox"] / 2.0
    fvol_active["V_aer"] = FIXED_VOLS_V2["V_aer"] / 2.0
    fvol_active["N_diff"] = 17
else:
    fvol_active["N_diff"] = 34

SIM = eel_engine.design_wwtp(
    PE=float(PE_sim),
    T_ww=float(T_sim),
    olive_need_m3_str=float(olive_need),
    reservoir_cap_m3=float(res_cap),
    fixed_volumes=fvol_active,
)

# ------------------------------------------------------------------------------
# Top Executive Masthead
# ------------------------------------------------------------------------------
st.markdown(
    """
    <div class="masthead">
      <div class="masthead-kicker">ΜΕΛΕΤΗ ΒΑΣΙΚΟΥ ΣΧΕΔΙΑΣΜΟΥ ΕΕΛ • ΜΑΘΗΜΑ Τ.Ε.Ν.Υ.Α. (ΑΠΘ) • ΔΗΜΟΣ ΔΥΤΙΚΗΣ ΛΕΣΒΟΥ (EL14)</div>
      <h1 class="masthead-title">Άντισσα – Τζίθρα – Κάμπος – Γαββαθάς – Λιώτα (1.000 ΙΚ)</h1>
      <div class="masthead-sub">
        Παρατεταμένος Αερισμός 2×50% (MLE) • Χλωρίωση NaOCl • Στάγδην Άρδευση Ελαιώνων & Χειμερινός Εμπλουτισμός MAR • Φ/Β Net-Billing 25 kWp
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# Top Live KPI Strip
n_pass = sum(1 for v in SIM["checks"].values() if v)
n_tot = len(SIM["checks"])
status_cls = "green" if n_pass == n_tot else ("amber" if n_pass >= n_tot - 2 else "red")
st.markdown(
    kpi_html([
        ("navy", "Μέση / Αιχμή Παροχής", f"{fmt_gr(SIM['flows']['Q_avg_d'],0)} m³/d",
         f"Αιχμή: {fmt_gr(SIM['flows']['Q_peak_h'],1)} m³/h • {PE_sim:,} ΙΚ ({'1/2 γραμμές' if modular_half else '2/2 γραμμές'})".replace(",", ".")),
        (status_cls, "Συμμόρφωση ΚΥΑ & M&E", f"{n_pass} / {n_tot} PASS",
         f"TN_e = {fmt_gr(SIM['biological']['TN_e_mgL'],1)} mg/L (≤15) • C·t_peak = {fmt_gr(SIM['disinfection']['Ct_peak'],1)}"),
        ("green", "Κάλυψη Ελαιώνα & MAR", f"{fmt_gr(SIM['reuse_balance']['olive_stremmata'],0)} στρ.",
         f"~{fmt_gr(SIM['reuse_balance']['olive_trees'],0)} ελαιόδεντρα • MAR: {fmt_gr(SIM['reuse_balance']['V_MAR_yr'],0)} m³/έτος"),
        ("amber", "Εξοικονόμηση Ενέργειας VFD", f"{fmt_gr(SIM['aeration']['vfd_savings_pct'],1)} %",
         f"Φυσητήρας: {fmt_gr(SIM['aeration']['E_24h_vfd_kWh'],1)} έναντι {fmt_gr(SIM['aeration']['E_24h_const_kWh'],1)} kWh/d"),
    ]),
    unsafe_allow_html=True,
)

# ------------------------------------------------------------------------------
# 8 Colored Navigation Buttons — Perfectly Symmetric 4 + 4 Grid (NO Scrolling)
# ------------------------------------------------------------------------------
NAV_ITEMS = [
    (0, "1. Χάρτης & Αγωγοί"),
    (1, "2. Χωροθέτηση & Πληθυσμός"),
    (2, "3. Διαστασιολόγηση & 14 Έλεγχοι"),
    (3, "4. Υδραυλικό & 24ωρο VFD"),
    (4, "5. Διπλό Stress Test"),
    (5, "6. Ταμιευτήρας & MAR"),
    (6, "7. Οικονομικά, ΑΠΕ & LCC"),
    (7, "8. Εξοπλισμός, SCADA & Gantt"),
]

st.markdown('<div class="nav-wrap-title">ΕΠΙΛΟΓΗ ΕΝΟΤΗΤΑΣ ΜΕΛΕΤΗΣ (ΟΛΕΣ ΑΜΕΣΑ ΟΡΑΤΕΣ — ΧΩΡΙΣ ΟΡΙΖΟΝΤΙΟ SCROLL)</div>', unsafe_allow_html=True)

_btn_w = _width_kwargs(st.button)
row1_cols = st.columns(4, gap="small")
for i in range(4):
    idx, lbl = NAV_ITEMS[i]
    with row1_cols[i]:
        if st.button(lbl, key=f"nav_btn_{idx}", type="primary" if st.session_state.active_section == idx else "secondary", **_btn_w):
            st.session_state.active_section = idx
            st.rerun()

row2_cols = st.columns(4, gap="small")
for i in range(4):
    idx, lbl = NAV_ITEMS[4 + i]
    with row2_cols[i]:
        if st.button(lbl, key=f"nav_btn_{idx}", type="primary" if st.session_state.active_section == idx else "secondary", **_btn_w):
            st.session_state.active_section = idx
            st.rerun()

sec = st.session_state.active_section

# Common design summary rows (used in Section 3 and CSV export in Section 7)
b, a, cl, dis, sl = SIM["biological"], SIM["aeration"], SIM["clarifier"], SIM["disinfection"], SIM["sludge"]
des_rows = [
    ["Προεπεξεργασία", "Περιστροφικό κόσκινο 3 mm (D=0,6 m, L=1,5 m) + Bypass + Αμμοσυλλέκτης 0,96 m³", f"t_grit = {fmt_gr(SIM['grit']['t_actual_min'],1)} min [2–5] • Q_air = 42 m³/h", "PASS" if 2 <= SIM['grit']['t_actual_min'] <= 8 else "CHECK"],
    ["Βιολογική (MLE 2×50%)", f"V_anox = {fmt_gr(b['V_anox'],1)} m³ + V_aer = {fmt_gr(b['V_aer'],1)} m³ (Σύνολο {fmt_gr(b['V_bio'],1)} m³, H=3,5 m)", f"OLR = {fmt_gr(b['OLR_bio'],3)} [0,1–0,3] • F/M = {fmt_gr(b['FM_vss'],3)} • SRT = {fmt_gr(b['SRT_d'],1)} d • MLSS = {fmt_gr(b['MLSS'],2)}", "PASS" if SIM["checks"]["OLR_ok"] and SIM["checks"]["SRT_ok"] else "WARN"],
    ["Απομάκρυνση Αζώτου", f"Προ-απονιτροποίηση MLE (IR = 250%, RAS = 100%), SF_nit = {fmt_gr(b['SF_nit'],2)}", f"TN_e = {fmt_gr(b['TN_e_mgL'],1)} mg/L ≤ 15,0 mg/L (ΚΥΑ Πίν. 1α)", "PASS" if SIM["checks"]["TN_limit_15_ok"] else "FAIL"],
    ["Αερισμός & Φυσητήρας", f"1+1 FPZ K06-TD (4,0 kW, 370 mbar, VFD+DO) + {fvol_active['N_diff']} δίσκοι EPDM Ø346 mm", f"OD_max = {fmt_gr(a['O2_max']['od_net'],1)} kgO₂/d • P_max = {fmt_gr(a['O2_max']['P_kW'],2)} kW • q_diff = {fmt_gr(a['q_diff_avg'],2)}–{fmt_gr(a['q_diff_max'],2)} m³/h", "PASS" if a["q_diff_avg"] >= 2.0 else "WARN"],
    ["Δευτεροβάθμια Καθίζηση", f"Κυκλική D = {fmt_gr(cl['D'],1)} m, H = {fmt_gr(cl['H'],1)} m (A = {fmt_gr(cl['A'],1)} m², V = {fmt_gr(cl['V'],1)} m³)", f"SOR_peak = {fmt_gr(cl['SOR_peak_notes'],1)} ≤ 32 m³/m²·d • SLR_peak = {fmt_gr(cl['SLR_peak'],2)} ≤ 7 kg/m²·h", "PASS" if SIM["checks"]["SOR_peak_ok"] and SIM["checks"]["SLR_peak_ok"] else "FAIL"],
    ["Απολύμανση NaOCl (Οριστική)", f"Μαίανδρος 6 καναλιών V = {fmt_gr(dis['V_chl'],1)} m³ (L/W = {fmt_gr(dis['LW_ratio'],1)} ≥ 40)", f"t_peak = {fmt_gr(dis['t_peak_min'],1)} min ≥ 30 • C·t_peak = {fmt_gr(dis['Ct_peak'],1)} ≥ 30 • C_res = 0,85 mg/L (<1,0 FAO 29)", "PASS" if SIM["checks"]["Chl_Ct_ok"] else "FAIL"],
    ["Γραμμή Ιλύος", "Παχυντής Ø2,0 m (0,8% → 2,5% DS) + 4 Στεγασμένες Ηλιακές Κλίνες 80 m²", f"WAS = {fmt_gr(b['dX_WAS_kgd'],1)} kg/d → Αφυδ. ιλύς 30% DS: {fmt_gr(sl['cake_t_yr'],1)} t/έτος (Συγκομποστοποίηση)", "PASS"],
]

# ==============================================================================
# SECTION 0: INTERACTIVE ROAD-FOLLOWING MAP & GRAVITY vs PUMPED EXPLANATION
# ==============================================================================
if sec == 0:
    st.markdown('<div class="sec-title">Διαδραστικός Χάρτης Ακριβών Θέσεων & Χάραξης Αγωγών (Οδικό Δίκτυο Δυτικής Λέσβου)</div>', unsafe_allow_html=True)

    _map_styles = ["open-street-map", "carto-positron"] + (["satellite-streets"] if _HAS_SCATTERMAP else [])
    _style_labels = {
        "open-street-map": "OpenStreetMap (Οδικό / Τοπογραφικό)",
        "carto-positron": "Carto Light (Καθαρό)",
        "satellite-streets": "Δορυφορικός (Satellite)",
    }
    map_style = st.radio("Υπόβαθρο Χάρτη", _map_styles, horizontal=True, format_func=lambda x: _style_labels.get(x, x))

    # Real road-following routes split cleanly at exact road junctions!
    # 1) PUMPED (Red — uphill ONLY): Gavvathas (+4 m) -> Διασταύρωση Κάμπου (+45 m)
    lat_ga_up, lon_ga_up, d_ga_up, ok_osm = fetch_road_route((COORDS["gavvathas"], COORDS["kampos"]))
    # 2) GRAVITY (Blue — downhill natural flow): Antissa (+280 m) -> Διασταύρωση Κάμπου (+45 m)
    lat_an_k, lon_an_k, d_an_k, _ = fetch_road_route((COORDS["antissa"], COORDS["kampos"]))
    # 3) GRAVITY (Blue — downhill natural flow): Liota (+85 m) -> Διασταύρωση Κάμπου (+45 m)
    lat_li_k, lon_li_k, d_li_k, _ = fetch_road_route((COORDS["liota"], COORDS["kampos"]))
    # 4) COMMON MAIN AFTER JUNCTION (Bold Blue — 100% NATURAL GRAVITY FLOW!): Διασταύρωση Κάμπου (+45 m) -> Νέα ΕΕΛ Θέση Α (+28 m)
    lat_k_eel, lon_k_eel, d_k_eel, _ = fetch_road_route((COORDS["kampos"], COORDS["new_site"]))
    # 5) TZITHRA -> EXISTING WWTP (Gravity downhill +108 m -> +80 m)
    lat_tz_ex, lon_tz_ex, d_tz_ex, _ = fetch_road_route((COORDS["tzithra"], COORDS["existing"]))
    # 6) PUMPED (Red — uphill ONLY): Existing WWTP (+80 m) -> Διασταύρωση Γαββαθά (exact merge point on Antissa–Kampos/Gavvathas road!)
    lat_ex_raw, lon_ex_raw, _, _ = fetch_road_route((COORDS["existing"], COORDS["kampos"]))
    lat_ex_up, lon_ex_up, junc_gav_pt, merged_ok = find_first_merge_point(lat_ex_raw, lon_ex_raw, lat_an_k, lon_an_k, tol_m=55.0)
    d_ex_up = polyline_length_km(lat_ex_up, lon_ex_up)
    # 7) DIRECT INTERNAL GRAVITY REUSE PIPE (Green): Νέα ΕΕΛ -> Ταμιευτήρας & MAR (~335 m, direct pin-to-pin!)
    lat_re = [COORDS["new_site"][0], COORDS["reservoir"][0]]
    lon_re = [COORDS["new_site"][1], COORDS["reservoir"][1]]
    d_re_m = haversine_m(COORDS["new_site"][0], COORDS["new_site"][1], COORDS["reservoir"][0], COORDS["reservoir"][1])

    fig_map = go.Figure()

    # Pumped uphill segment 1 (RED): Gavvathas -> Διασταύρωση Κάμπου
    fig_map.add_trace(ScatterMapTrace(
        lat=lat_ga_up, lon=lon_ga_up, mode="lines",
        line=dict(width=4.5, color="#C0392B"),
        name=f"Αγωγός με Αντλία (ανηφόρα): Γαββαθάς (+4m) → Διαστ. Κάμπου ({d_ga_up:.1f} km)",
        hoverinfo="name",
    ))

    # Pumped uphill segment 2 (RED): Existing WWTP -> Διασταύρωση Γαββαθά (then 100% gravity!)
    fig_map.add_trace(ScatterMapTrace(
        lat=lat_ex_up, lon=lon_ex_up, mode="lines",
        line=dict(width=4.5, color="#E74C3C"),
        name=f"Αγωγός με Αντλία (ανηφόρα): Υπάρχουσα ΕΕΛ → Διαστ. Γαββαθά ({d_ex_up:.1f} km)",
        hoverinfo="name",
    ))

    # Natural gravity segments (BLUE)
    fig_map.add_trace(ScatterMapTrace(
        lat=lat_an_k, lon=lon_an_k, mode="lines",
        line=dict(width=4, color="#1F618D"),
        name=f"Φυσική Ροή (βαρύτητα): Άντισσα (+280m) → Διαστ. Γαββαθά → Κάμπος ({d_an_k:.1f} km)",
        hoverinfo="name",
    ))
    fig_map.add_trace(ScatterMapTrace(
        lat=lat_li_k, lon=lon_li_k, mode="lines",
        line=dict(width=4, color="#2E86C1"),
        name=f"Φυσική Ροή (βαρύτητα): Λιώτα (+85m) → Διαστ. Κάμπου ({d_li_k:.1f} km)",
        hoverinfo="name",
    ))
    fig_map.add_trace(ScatterMapTrace(
        lat=lat_tz_ex, lon=lon_tz_ex, mode="lines",
        line=dict(width=3.5, color="#3498DB"),
        name=f"Φυσική Ροή (βαρύτητα): Τζίθρα (+108m) → Υπάρχουσα ΕΕΛ (+80m) ({d_tz_ex:.1f} km)",
        hoverinfo="name",
    ))
    fig_map.add_trace(ScatterMapTrace(
        lat=lat_k_eel, lon=lon_k_eel, mode="lines",
        line=dict(width=6.5, color="#0B5394"),
        name=f"Κοινός Αγωγός ΜΕΤΑ τις Διασταυρώσεις (100% Φυσική Ροή → Νέα ΕΕΛ, {d_k_eel:.1f} km)",
        hoverinfo="name",
    ))

    # Direct pin-to-pin Reuse pipe (GREEN) — NO road detour!
    fig_map.add_trace(ScatterMapTrace(
        lat=lat_re, lon=lon_re, mode="lines",
        line=dict(width=5.5, color="#1E8449"),
        name=f"Αγωγός Επαναχρησιμοποίησης (φυσική ροή ~{d_re_m:.0f} m): Νέα ΕΕΛ → Ταμιευτήρας & MAR",
        hoverinfo="name",
    ))

    # Show exact Gavvathas Junction marker if distinct (>150 m) from Kampos Junction
    show_junc_gav = merged_ok and haversine_m(junc_gav_pt[0], junc_gav_pt[1], COORDS["kampos"][0], COORDS["kampos"][1]) > 150.0
    if show_junc_gav:
        fig_map.add_trace(ScatterMapTrace(
            lat=[junc_gav_pt[0]], lon=[junc_gav_pt[1]],
            mode="markers+text",
            marker=dict(size=12, color="#C0392B"),
            text=["Διαστ. Γαββαθά"],
            textposition="middle left",
            hovertemplate="<b>Διασταύρωση Γαββαθά</b><br>Εδώ εκβάλλει ο αγωγός με αντλία από την Υπάρχουσα ΕΕΛ Βούλγαρη.<br><b>Από εδώ και πέρα: 100% ΦΥΣΙΚΗ ΡΟΗ (βαρύτητα) προς Κάμπο & Νέα ΕΕΛ!</b><extra></extra>",
            name="Διασταύρωση Γαββαθά",
        ))

    # Served settlements with concise non-colliding text positions
    served_pts = [
        ("Άντισσα", COORDS["antissa"][0], COORDS["antissa"][1], 706, 280, "100% φυσική ροή (βαρύτητα) κατά μήκος οδικού άξονα", "middle left"),
        ("Τζίθρα", COORDS["tzithra"][0], COORDS["tzithra"][1], 4, 108, "Φυσική ροή προς Υπάρχουσα ΕΕΛ & αντλία έως Διαστ. Γαββαθά", "bottom right"),
        ("Λιώτα", COORDS["liota"][0], COORDS["liota"][1], 9, 85, "100% φυσική ροή (βαρύτητα) προς Διασταύρωση Κάμπου", "middle left"),
        ("Γαββαθάς", COORDS["gavvathas"][0], COORDS["gavvathas"][1], 59, 4, "Αντλιοστάσιο στην ανηφόρα έως Διαστ. Κάμπου → μετά φυσική ροή", "top left"),
    ]
    for nm, lt, ln, pop21, elv, desc, tpos in served_pts:
        fig_map.add_trace(ScatterMapTrace(
            lat=[lt], lon=[ln], mode="markers+text",
            marker=dict(size=13, color="#0F2942"),
            text=[nm], textposition=tpos,
            hovertemplate=f"<b>{nm}</b><br>Μόνιμοι 2021: {pop21}<br>Υψόμετρο: +{elv} m<br>{desc}<extra></extra>",
            name=nm,
        ))

    # Dedicated highlight pin for Διασταύρωση Κάμπου
    fig_map.add_trace(ScatterMapTrace(
        lat=[COORDS["kampos"][0]], lon=[COORDS["kampos"][1]],
        mode="markers+text",
        marker=dict(size=14, color="#0B5394"),
        text=["Κάμπος"],
        textposition="bottom left",
        hovertemplate="<b>Κάμπος — Κύρια Διασταύρωση (+45 m)</b><br>Μόνιμοι 2021: 30<br>Εδώ εκβάλλει ο αγωγός με αντλία του Γαββαθά.<br><b>Από εδώ και πέρα: 100% ΦΥΣΙΚΗ ΡΟΗ (βαρύτητα) προς τη Νέα ΕΕΛ!</b><extra></extra>",
        name="Διασταύρωση Κάμπου",
    ))

    # Candidate New Site A, Reservoir & Existing WWTP (concise non-overlapping labels)
    special_sites = [
        ("Νέα ΕΕΛ (Θέση Α)", "ΝΕΑ ΘΕΣΗ Α – ΕΕΛ Κάμπου (υφιστ. κτίριο νερού)", COORDS["new_site"][0], COORDS["new_site"][1], "#1E8449", 17, "top left",
         "39°16'27.99\"N 25°59'56.46\"E • Υφιστάμενο κτίριο/υποδομή νερού, δρόμος & ρεύμα • Δίπλα σε ελαιώνες"),
        ("Ταμιευτήρας / MAR", "Ταμιευτήρας 18.000 m³ & Λεκάνη MAR", COORDS["reservoir"][0], COORDS["reservoir"][1], "#117864", 14, "bottom center",
         "Άρδευση 195 στρ. ελαιώνα + 7.130 m³/έτος χειμερινός εμπλουτισμός MAR"),
        ("Υπάρχ. ΕΕΛ", "Υπάρχουσα ΕΕΛ Άντισσας (Βούλγαρης)", COORDS["existing"][0], COORDS["existing"][1], "#D35400", 14, "middle right",
         "39°14'19.24\"N 25°59'47.42\"E • Πλημμυρική ζώνη Βούλγαρη • Πιλοτικό HYDROUSA"),
    ]
    for short_lbl, nm, lt, ln, col, sz, tpos, desc in special_sites:
        fig_map.add_trace(ScatterMapTrace(
            lat=[lt], lon=[ln], mode="markers+text",
            marker=dict(size=sz, color=col),
            text=[short_lbl], textposition=tpos,
            hovertemplate=f"<b>{nm}</b><br>{desc}<extra></extra>",
            name=nm,
        ))

    # Excluded settlements (Article 4)
    excl_pts = [
        ("Παραλία Λαψάρνων", "Παραλία Λαψάρνων (Εκτός – Αρχαιολ. Χώρος)", COORDS["lapsarna"][0], COORDS["lapsarna"][1], "top center", "39°16′51,07″N 25°55′13,88″E • 6,8 km από ΕΕΛ, αρχαιολογικός χώρος, 0 μόνιμοι → Στεγανοί βόθροι"),
        ("Πεδινό", "Πεδινό (Εκτός λεκάνης – Άρθρο 4)", COORDS["pedino"][0], COORDS["pedino"][1], "bottom center", "39°15′55,72″N 25°56′00,65″E • 5,7 km από ΕΕΛ, 10 μόνιμοι, εκτός υδρολογικής λεκάνης → Αυτόνομα συστήματα"),
        ("Μονή Υψηλού", "Μονή Υψηλού (Εκτός – +510 m)", COORDS["moni"][0], COORDS["moni"][1], "bottom center", "5 μόνιμοι, +510 m, εκτός λεκάνης → Αυτόνομο σύστημα Άρθρου 4"),
    ]
    for slbl, fnm, lt, ln, tpos, desc in excl_pts:
        fig_map.add_trace(ScatterMapTrace(
            lat=[lt], lon=[ln], mode="markers+text",
            marker=dict(size=11, color="#7F8C8D"),
            text=[slbl], textposition=tpos,
            hovertemplate=f"<b>{fnm}</b><br>{desc}<extra></extra>",
            name=fnm,
        ))

    fig_map.update_layout(
        **{_MAP_LAYOUT_KEY: dict(style=map_style, center=dict(lat=39.256, lon=25.968), zoom=11.20)},
        margin=dict(l=0, r=0, t=4, b=4),
        height=540,
        showlegend=False,
    )
    show_plotly(fig_map)

    # Clean 2-Column Legend below the Map (Left: Pipelines | Right: Points & Infrastructure)
    st.markdown(
        f"""
        <div class="map-legend-grid">
          <div class="map-legend-col">
            <h4>ΑΓΩΓΟΙ ΣΥΛΛΟΓΗΣ &amp; ΕΠΑΝΑΧΡΗΣΙΜΟΠΟΙΗΣΗΣ</h4>
            <div class="leg-item"><span class="leg-line" style="background:#C0392B;"></span><span>Αγωγός με Αντλία (ανηφόρα): Γαββαθάς (+4 m) → Διαστ. Κάμπου ({d_ga_up:.1f} km)</span></div>
            <div class="leg-item"><span class="leg-line" style="background:#E74C3C;"></span><span>Αγωγός με Αντλία (ανηφόρα): Υπάρχουσα ΕΕΛ → Διαστ. Γαββαθά ({d_ex_up:.1f} km)</span></div>
            <div class="leg-item"><span class="leg-line" style="background:#1F618D;"></span><span>Φυσική Ροή (βαρύτητα): Άντισσα (+280 m) → Διαστ. Γαββαθά → Κάμπος ({d_an_k:.1f} km)</span></div>
            <div class="leg-item"><span class="leg-line" style="background:#2E86C1;"></span><span>Φυσική Ροή (βαρύτητα): Λιώτα (+85 m) → Διαστ. Κάμπου ({d_li_k:.1f} km)</span></div>
            <div class="leg-item"><span class="leg-line" style="background:#3498DB;"></span><span>Φυσική Ροή (βαρύτητα): Τζίθρα (+108 m) → Υπάρχουσα ΕΕΛ (+80 m) ({d_tz_ex:.1f} km)</span></div>
            <div class="leg-item"><span class="leg-line" style="background:#0B5394;height:6px;"></span><span><b>Κοινός Αγωγός ΜΕΤΑ τις Διασταυρώσεις</b> (100% Φυσική Ροή → Νέα ΕΕΛ, {d_k_eel:.1f} km)</span></div>
            <div class="leg-item"><span class="leg-line" style="background:#1E8449;height:5px;"></span><span>Αγωγός Επαναχρησιμοποίησης (φυσική ροή ~{d_re_m:.0f} m): Νέα ΕΕΛ → Ταμιευτήρας &amp; MAR</span></div>
          </div>
          <div class="map-legend-col">
            <h4>ΟΙΚΙΣΜΟΙ, ΚΟΜΒΟΙ &amp; ΥΠΟΔΟΜΕΣ ΕΕΛ</h4>
            <div class="leg-item"><span class="leg-dot" style="background:#0F2942;"></span><span>Εξυπηρετούμενοι Οικισμοί (Άντισσα, Τζίθρα, Λιώτα, Γαββαθάς)</span></div>
            <div class="leg-item"><span class="leg-dot" style="background:#C0392B;"></span><span>Διασταύρωση Γαββαθά (Τέλος Άντλησης Υπάρχ. ΕΕΛ → Φυσική Ροή)</span></div>
            <div class="leg-item"><span class="leg-dot" style="background:#0B5394;"></span><span>Διασταύρωση Κάμπου (+45 m · Μετάβαση σε 100% Φυσική Ροή)</span></div>
            <div class="leg-item"><span class="leg-dot" style="background:#1E8449;"></span><span><b>Νέα Θέση Α – ΕΕΛ Κάμπου</b> (υφιστ. κτίριο νερού, +28 m · 4,55/5)</span></div>
            <div class="leg-item"><span class="leg-dot" style="background:#117864;"></span><span>Ταμιευτήρας 18.000 m³ &amp; Λεκάνη MAR (400 m²)</span></div>
            <div class="leg-item"><span class="leg-dot" style="background:#D35400;"></span><span>Υπάρχουσα ΕΕΛ Άντισσας (Βούλγαρης, +80 m · 3,15/5)</span></div>
            <div class="leg-item"><span class="leg-dot" style="background:#7F8C8D;"></span><span>Εξαιρούμενοι Οικισμοί Άρθρου 4 (Παραλία Λαψάρνων, Πεδινό, Μονή Υψηλού)</span></div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if ok_osm:
        st.caption("Χάραξη αγωγών: Πραγματικό οδικό δίκτυο OpenStreetMap (OSRM) με βάση τις ακριβείς συντεταγμένες GPS των οικισμών και της νέας θέσης ΕΕΛ.")

    st.markdown(
        '<div class="tech-note olive"><b>Σύνδρομο N.I.M.B.Y. & Υφιστάμενη ΕΕΛ Βούλγαρη:</b> '
        'Η μεταφορά στον χαμηλό Κάμπο (+28 m) απομακρύνει την ΕΕΛ >400 m από σπίτια & την τουριστική παραλία του Γαββαθά, '
        'αποφεύγει την πλημμυρική τρωτότητα του Βούλγαρη, αξιοποιεί τη θετική εμπειρία του πιλοτικού <b>HYDROUSA</b> και μετατρέπει '
        'τους ελαιοπαραγωγούς σε συμμάχους (νερό με 0,25 €/m³). Προβλέπονται <b>διαπλάτυνση οδού πρόσβασης (≥4,5–5 m)</b> για ασφαλή διέλευση βυτιοφόρου, '
        'έλεγχος ζώνης υγειονομικής προστασίας (<b>Π.Δ. 51/2007</b>) σε περίπτωση ενεργής υδρευτικής γεώτρησης στη Θέση Α, καθώς και υποχρεωτική '
        'προεπεξεργασία στην πηγή με <b>τακτικούς/αιφνιδιαστικούς ελέγχους ΔΕΥΑΛ στο φρεάτιο σύνδεσης του Τυροκομείου Θυμέλης</b> (Άρθρο 14 Οδηγίας 2024/3019).</div>',
        unsafe_allow_html=True,
    )

# ==============================================================================
# SECTION 1: ELEVATION PROFILE, MULTICRITERIA & BOTTOM-UP AUGUST POPULATION
# ==============================================================================
elif sec == 1:
    st.markdown('<div class="sec-title">1. Κατά Μήκος Υψομετρική Τομή Όλων των Οικισμών (Φυσική Ροή vs Ανύψωση έως τις Διασταυρώσεις)</div>', unsafe_allow_html=True)

    fig_el = go.Figure()
    d_main = [0.0, 1.5, 2.7, 4.5, 5.8, 6.2, 8.0]
    e_main = [280, 175, 105, 45,  28,  26,  4]

    # Terrain fill
    fig_el.add_trace(go.Scatter(
        x=d_main, y=e_main, fill="tozeroy", fillcolor="rgba(210,190,160,0.30)",
        line=dict(color="#6D4C41", width=1.8), name="Ανάγλυφο κύριου άξονα",
    ))
    # Main gravity trunk: Antissa -> Drop MH -> Gavvathas Junc -> Kampos Junc -> New Site A
    fig_el.add_trace(go.Scatter(
        x=d_main[:5], y=e_main[:5], mode="lines+markers",
        line=dict(color="#1F618D", width=4.5), marker=dict(size=10),
        name="Φυσική ροή κύριου άξονα (Άντισσα → Κάμπος → Νέα ΕΕΛ)",
    ))
    # Tributary 1 (Gravity): Tzithra (+108 m) -> Existing WWTP (+80 m)  &  Tributary 2 (Gravity): Liota (+85 m) -> Kampos (+45 m)
    fig_el.add_trace(go.Scatter(
        x=[0.8, 1.9, None, 3.65, 4.5], y=[108, 80, None, 85, 45], mode="lines+markers",
        line=dict(color="#2E86C1", width=3.4), marker=dict(size=9),
        name="Φυσική ροή κλάδων (Τζίθρα → Υπάρχ. ΕΕΛ & Λιώτα → Κάμπος)",
    ))
    # Pumped uphill branches: Existing WWTP (+80 m) -> Gavvathas Junc (+105 m)  &  Gavvathas (+4 m) -> Kampos (+45 m)
    fig_el.add_trace(go.Scatter(
        x=[1.9, 2.7, None, 8.0, 4.5], y=[80, 105, None, 4, 45], mode="lines+markers",
        line=dict(color="#C0392B", width=3.2, dash="dash"), marker=dict(size=9),
        name="Αγωγός με αντλία (Υπάρχ. ΕΕΛ → Διαστ. Γαββαθά & Γαββαθάς → Κάμπος)",
    ))
    # Reuse gravity pipe: New Site A (+28 m) -> Reservoir/MAR (+26 m)
    fig_el.add_trace(go.Scatter(
        x=d_main[4:6], y=e_main[4:6], mode="lines+markers",
        line=dict(color="#1E8449", width=4.8), marker=dict(size=10),
        name="Φυσική ροή προς Ταμιευτήρα / MAR",
    ))

    # Data-coordinate anchored annotations (axref='x', ayref='y') -> ZERO overlap on any screen size!
    el_annots = [
        (0.0,  280, "Άντισσα (+280 m)",              0.85, 312),
        (1.5,  175, "Φρεάτια Πτώσης (+175 m)",        2.35, 228),
        (0.8,  108, "Τζίθρα (+108 m)",                0.45, 50),
        (1.9,  80,  "Υπάρχ. ΕΕΛ Βούλγαρη (+80 m)",    2.15, 22),
        (2.7,  105, "Διαστ. Γαββαθά (+105 m)",        3.25, 168),
        (3.65, 85,  "Λιώτα (+85 m)",                  4.20, 128),
        (4.5,  45,  "Διαστ. Κάμπου (+45 m)<br>Έναρξη 100% Φυσικής Ροής", 5.35, 200),
        (5.8,  28,  "ΝΕΑ ΕΕΛ Θέση Α (+28 m)",         6.25, 122),
        (6.2,  26,  "Ταμιευτήρας (+26 m)",            7.05, 74),
        (8.0,  4,   "Γαββαθάς (+4 m)",                7.65, 34),
    ]
    for x0, y0, txt, tx, ty in el_annots:
        fig_el.add_annotation(
            x=x0, y=y0, text=f"<b>{txt}</b>", showarrow=True, arrowhead=2, arrowsize=0.9,
            arrowcolor="#334E68", ax=tx, ay=ty, axref="x", ayref="y",
            bgcolor="rgba(255,255,255,0.94)", bordercolor="#BCCCDC", borderwidth=1, borderpad=3,
            font=dict(size=11, color="#0F2942"),
        )
    fig_el.update_layout(
        height=460,
        margin=dict(l=55, r=30, t=75, b=55),
        xaxis=dict(title="Ενδεικτική απόσταση κατά μήκος συστήματος αγωγών (km)", range=[-0.4, 8.55]),
        yaxis=dict(title="Υψόμετρο (m Υ.Θ.)", range=[0, 345]),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5, font=dict(size=11)),
    )
    show_plotly(fig_el)

    st.markdown('<div class="sec-title">2. Πολυκριτηριακή Αξιολόγηση 3 Υποψήφιων Θέσεων Χωροθέτησης</div>', unsafe_allow_html=True)
    render_table(
        ["Κριτήριο Αξιολόγησης (Βάρος)", "Θέση Α: Κάμπος – Κτίριο Νερού (+28 m)", "Θέση Β: Υφιστ. Βούλγαρης (+80 m)", "Θέση Γ: Γαββαθάς (+5 m)"],
        [
            ["Φυσική βαρυτική συλλογή (25%)", "4,5", "3,0", "5,0"],
            ["Εγγύτητα σε ελαιώνες άρδευσης & αλλουβιακό MAR (25%)", "5,0", "2,5", "3,5"],
            ["Απόσταση από τουρισμό / οικισμούς & αποφυγή NIMBY (20%)", "4,5", "4,0", "1,5"],
            ["Χώρος Ταμιευτήρα 18.000 m³ & Πλημμυρική Ασφάλεια (15%)", "5,0", "2,0", "2,0"],
            ["Κόστος γης / Υφιστάμενη υποδομή (15%)", "3,5", "4,5", "2,0"],
            ["ΣΤΑΘΜΙΣΜΕΝΗ ΒΑΘΜΟΛΟΓΙΑ (max 5,00)", "4,55 (Επιλεγμένη)", "3,15", "3,03"],
        ],
        right_cols={1, 2, 3},
        highlight_last=True,
        col_widths=["43%", "21%", "18%", "18%"],
    )

    st.markdown('<div class="sec-title">3. Ρεαλιστική Bottom-Up Εκτίμηση Θερινής Αιχμής Αυγούστου</div>', unsafe_allow_html=True)
    render_table(
        ["Συνιστώσα Θερινού Πληθυσμού", "ΙΚ", "Παροχή (m³/d)", "Τεκμηρίωση / Πηγή"],
        [
            ["Μόνιμος πληθυσμός 5 οικισμών (ΕΛΣΤΑΤ 2021)", "808", "121,2", "Άντισσα 706, Γαββαθάς 59, Κάμπος 30, Λιώτα 9, Τζίθρα 4 (−29,7% vs 2011)"],
            ["Ετεροδημότες & εξοχικές κατοικίες (Ιούλιος–Αύγουστος)", "140", "21,0", "Εποχική επιστροφή σε Άντισσα, Κάμπο και Τζίθρα"],
            ["Τουριστικά καταλύματα & ταβέρνες Γαββαθά", "85", "12,8", "Παραθαλάσσια τουριστική ζώνη Γαββαθά"],
            ["2 νέα καταστήματα εστίασης / αναψυχής", "45", "6,8", "2 × 90 πελάτες/ημ × 0,25 ΙΚ/πελάτη (Metcalf & Eddy 2003)"],
            ["Glamping 5* στη Λιώτα (22 σκηνές + πισίνες/χαμάμ)", "65", "9,8", "Πραγματική τουριστική επένδυση στην περιοχή Λιώτας"],
            ["ΣΥΝΟΛΟ ΡΕΑΛΙΣΤΙΚΗΣ ΑΙΧΜΗΣ ΑΥΓΟΥΣΤΟΥ", "1.143", "171,5", "Καλύπτεται 100% από την οριστική ΕΕΛ (όριο αντοχής 1.425 ΙΚ → +282 ΙΚ περιθώριο)"],
        ],
        right_cols={1, 2},
        highlight_last=True,
        col_widths=["34%", "10%", "14%", "42%"],
    )

# ==============================================================================
# SECTION 2: UNIT DESIGN SUMMARY & FULL 14 COMPLIANCE CHECKS
# ==============================================================================
elif sec == 2:
    st.markdown('<div class="sec-title">1. Συνοπτικός Πίνακας Διαστασιολόγησης Μονάδων ΕΕΛ (Οριστικός Σχεδιασμός)</div>', unsafe_allow_html=True)
    render_table(
        ["Μονάδα Επεξεργασίας", "Διαστάσεις / Εξοπλισμός", "Δείκτες Λειτουργίας", "Έλεγχος"],
        des_rows,
        badge_cols={3},
        col_widths=["18%", "35%", "37%", "10%"],
    )

    st.markdown(f'<div class="sec-title">2. Αναλυτικός Έλεγχος των 14 Κριτηρίων Συμμόρφωσης ({n_pass} / {n_tot} PASS)</div>', unsafe_allow_html=True)
    ck = SIM["checks"]
    check_detail_rows = [
        ["1. Ογκομετρική φόρτιση βιολογικής (OLR)", f"{fmt_gr(b['OLR_bio'],3)} kgBOD/m³·d", "0,10 – 0,30 kgBOD/m³·d", "PASS" if ck["OLR_ok"] else "FAIL"],
        ["2. Ειδική φόρτιση βιομάζας (F/M ως VSS)", f"{fmt_gr(b['FM_vss'],3)} kgBOD/kgVSS·d", "0,04 – 0,10 d⁻¹", "PASS" if ck["FM_ok"] else "FAIL"],
        ["3. Συγκέντρωση ενεργού ιλύος (MLSS)", f"{fmt_gr(b['MLSS'],2)} kg/m³", "2,0 – 5,0 kg/m³", "PASS" if ck["MLSS_ok"] else "FAIL"],
        ["4. Χρόνος παραμονής ιλύος (SRT)", f"{fmt_gr(b['SRT_d'],1)} d", "20 – 40 d (σταθεροποίηση)", "PASS" if ck["SRT_ok"] else "FAIL"],
        ["5. Ασφάλεια νιτροποίησης (SF_nit)", f"{fmt_gr(b['SF_nit'],2)}", "≥ 1,50 (SRT_aer / SRT_min)", "PASS" if ck["Nitrification_ok"] else "FAIL"],
        ["6. Ολικό Άζωτο Εκροής (TN_e)", f"{fmt_gr(b['TN_e_mgL'],1)} mg/L", "≤ 15,0 mg/L (ΚΥΑ Πίν. 1α)", "PASS" if ck["TN_limit_15_ok"] else "FAIL"],
        ["7. Επάρκεια άνθρακα προ-απονιτροποίησης", "BOD₅ / NO₃_denit ≥ 4,5", "Χωρίς προσθήκη μεθανόλης", "PASS" if ck["Carbon_denit_ok"] else "FAIL"],
        ["8. Επιφανειακή φόρτιση καθίζησης (SOR_peak)", f"{fmt_gr(cl['SOR_peak_notes'],1)} m³/m²·d", "≤ 32,0 m³/m²·d (EA)", "PASS" if ck["SOR_peak_ok"] else "FAIL"],
        ["9. Φόρτιση στερεών καθίζησης (SLR_peak)", f"{fmt_gr(cl['SLR_peak'],2)} kg/m²·h", "≤ 7,0 kg/m²·h (EA)", "PASS" if ck["SLR_peak_ok"] else "FAIL"],
        ["10. Χρόνος επαφής χλωρίωσης (t_peak)", f"{fmt_gr(dis['t_peak_min'],1)} min", "≥ 30,0 min (ΚΥΑ Πίν. 1γ)", "PASS" if ck["Chl_t_ok"] else "FAIL"],
        ["11. Γινόμενο απολύμανσης αιχμής (C·t_peak)", f"{fmt_gr(dis['Ct_peak'],1)} mg·min/L", "≥ 30,0 mg·min/L (ΚΥΑ)", "PASS" if ck["Chl_Ct_ok"] else "FAIL"],
        ["12. Λόγος μήκους/πλάτους μαιάνδρου (L/W)", f"{fmt_gr(dis['LW_ratio'],1)}", "≥ 40,0 (εμβολοειδής ροή)", "PASS" if ck["Chl_LW_ok"] else "FAIL"],
        ["13. Υπολειμματικό χλώριο άρδευσης (C_res)", f"{fmt_gr(dis['C_res_mgL'],2)} mg/L", "≤ 1,0 mg/L (FAO Paper 29)", "PASS" if ck["Chl_FAO_safe"] else "FAIL"],
        ["14. Εναλλακτική UV (δόση τέλους ζωής)", f"{fmt_gr(dis['UV_dose'],0)} mW·s/cm²", "≥ 70 mW·s/cm² (UVT ≤ 50%)", "PASS" if ck["UV_ok"] else "FAIL"],
    ]
    render_table(
        ["Κριτήριο Ελέγχου", "Τρέχουσα Τιμή", "Όριο ΚΥΑ 145116 / M&E 2003", "Έλεγχος"],
        check_detail_rows,
        right_cols={1},
        badge_cols={3},
        col_widths=["38%", "22%", "28%", "12%"],
    )

# ==============================================================================
# SECTION 3: HYDRAULIC PROFILE & 24h VFD BLOWER SIMULATION
# ==============================================================================
elif sec == 3:
    st.markdown('<div class="sec-title">1. Υδραυλικό Προφίλ ΕΕΛ (100% Φυσική Ροή εντός Εγκατάστασης, Σh<sub>L</sub> = 2,30 m)</div>', unsafe_allow_html=True)
    hp = SIM["hydraulic_profile"]
    u_short = [
        "Φρεάτιο\nΕισόδου", "Κόσκινο /\nΕσχάρωση", "Αεριζόμενος\nΑμμοσυλλέκτης",
        "Προ-Ανοξική\n(MLE)", "Παρατεταμένος\nΑερισμός", "Δευτεροβάθμια\nΚαθίζηση",
        "Δεξαμενή\nΧλωρίωσης", "Ταμιευτήρας /\nΈξοδος",
    ]
    wse = [x["wse_m"] for x in hp]
    bot = [x["bottom_m"] for x in hp]
    fig_hp = go.Figure()
    fig_hp.add_trace(go.Scatter(x=u_short, y=bot, mode="lines+markers",
                                line=dict(color="#616E7C", dash="dash", width=2), marker=dict(size=7),
                                name="Στάθμη Πυθμένα Δεξαμενών (m)"))
    fig_hp.add_trace(go.Scatter(x=u_short, y=wse, fill="tonexty", fillcolor="rgba(41,128,185,0.25)",
                                mode="lines+markers+text", text=[f"+{w:.2f} m" for w in wse], textposition="top center",
                                textfont=dict(size=11, color="#0F2942"),
                                line=dict(color="#0F2942", width=3), marker=dict(size=9),
                                name="Υδραυλική Γραμμή WSE (m Υ.Θ.)"))
    fig_hp.add_hline(y=28.0, line_dash="dashdot", line_color="#1E6F50", line_width=2)
    fig_hp.add_annotation(
        x=u_short[0], y=28.0, text="Στάθμη Εδάφους (+28,00 m)", showarrow=False,
        xanchor="left", yanchor="top", yshift=-4, font=dict(size=11, color="#1E6F50"),
        bgcolor="rgba(255,255,255,0.88)",
    )
    fig_hp.update_layout(
        height=410,
        margin=dict(l=55, r=25, t=45, b=65),
        yaxis=dict(title="Υψόμετρο (m Υ.Θ.)", range=[22.2, 31.2]),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5, font=dict(size=11)),
    )
    show_plotly(fig_hp)

    st.markdown(
        '<div class="tech-note"><b>Υδραυλική Επαλήθευση 100% Φυσικής Ροής:</b> Ο συλλεκτήρας Κάμπου (1,6 km, κλίση 0,80–0,88%) '
        'τροφοδοτεί φυσικά το φρεάτιο εισόδου (+29,60 m), οι εσωτερικές συνδέσεις DN160–200 έχουν απώλειες μόλις 1–3 cm, '
        'ενώ ο αγωγός εξόδου προς τον Ταμιευτήρα (336 m, <b>HDPE DN160</b>) παρουσιάζει ολικές απώλειες <b>0,24 m ≤ 0,45 m (PASS)</b>.</div>',
        unsafe_allow_html=True,
    )

    st.markdown('<div class="sec-title">2. 24ωρη Υδρογραφική Παροχή & Ισχύς Φυσητήρα FPZ K06-TD (VFD + Αισθητήρας DO)</div>', unsafe_allow_html=True)
    fig_vfd = make_subplots(specs=[[{"secondary_y": True}]])
    hrs = [f"{h:02d}:00" for h in a["hours"]]
    fig_vfd.add_trace(go.Bar(x=hrs, y=a["Q_24h"], name="Ωριαία Παροχή Q(t) [m³/h]", marker_color="rgba(31,97,141,0.26)"), secondary_y=True)
    fig_vfd.add_trace(go.Scatter(x=hrs, y=a["P_24h_const"], mode="lines", line=dict(color="#B83227", dash="dash", width=2.5),
                                 name=f"Χωρίς VFD ({fmt_gr(a['E_24h_const_kWh'],1)} kWh/d)"), secondary_y=False)
    fig_vfd.add_trace(go.Scatter(x=hrs, y=a["P_24h_vfd"], mode="lines+markers", line=dict(color="#1E6F50", width=3),
                                 marker=dict(size=7),
                                 name=f"Με VFD+DO ({fmt_gr(a['E_24h_vfd_kWh'],1)} kWh/d • Εξοικ. {fmt_gr(a['vfd_savings_pct'],1)}%)"), secondary_y=False)
    fig_vfd.update_layout(
        height=410,
        margin=dict(l=55, r=55, t=45, b=55),
        xaxis=dict(title="Ώρα ημέρας (00:00 – 23:00)", dtick=2),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5, font=dict(size=11)),
    )
    fig_vfd.update_yaxes(title_text="Ισχύς Φυσητήρα (kW)", secondary_y=False, range=[0, max(5.2, max(a["P_24h_vfd"]) * 1.22)])
    fig_vfd.update_yaxes(title_text="Ωριαία Παροχή Εισόδου (m³/h)", secondary_y=True, range=[0, max(16.0, max(a["Q_24h"]) * 1.28)])
    show_plotly(fig_vfd)

# ==============================================================================
# SECTION 4: DUAL STRESS TEST (FORWARD v1 vs v2 + REVERSE 2x50% MODULAR)
# ==============================================================================
elif sec == 4:
    st.markdown('<div class="sec-title">1. Εμπρόσθιο Stress Test Υπερφόρτισης (500–1.800 ΙΚ) — Αρχικός vs Οριστικός Σχεδιασμός</div>', unsafe_allow_html=True)

    pe_f = np.linspace(500, 1800, 40)
    fvol_v1 = dict(FIXED_VOLS_V2); fvol_v1.update({"W_chl": 0.50, "L_channel": 3.40})
    sor_f, olr_f, ct_v1, ct_v2 = [], [], [], []
    for p in pe_f:
        te = 12.0 if p <= 850 else (20.0 if p <= 1050 else 24.5)
        r2 = eel_engine.design_wwtp(PE=float(p), T_ww=te, fixed_volumes=FIXED_VOLS_V2)
        r1 = eel_engine.design_wwtp(PE=float(p), T_ww=te, fixed_volumes=fvol_v1)
        sor_f.append(r2["clarifier"]["SOR_peak_notes"] / 32.0 * 100)
        olr_f.append(r2["biological"]["OLR_bio"] / 0.30 * 100)
        ct_v1.append(30.0 / r1["disinfection"]["Ct_peak"] * 100)
        ct_v2.append(30.0 / r2["disinfection"]["Ct_peak"] * 100)

    fig_fs = go.Figure()
    fig_fs.add_vrect(x0=500, x1=1425, fillcolor="rgba(30,111,80,0.08)", line_width=0)
    fig_fs.add_vrect(x0=1425, x1=1800, fillcolor="rgba(184,50,39,0.09)", line_width=0)
    fig_fs.add_trace(go.Scatter(x=pe_f, y=ct_v1, name="Αρχική Χλωρίωση (10,2 m³ — όριο 1.110 ΙΚ)", line=dict(color="#E67E22", dash="dot", width=2.5)))
    fig_fs.add_trace(go.Scatter(x=pe_f, y=ct_v2, name="Οριστική Χλωρίωση (13,1 m³ — όριο 1.425 ΙΚ)", line=dict(color="#B83227", dash="dash", width=3.0)))
    fig_fs.add_trace(go.Scatter(x=pe_f, y=sor_f, name="Δευτ. Καθίζηση SOR<sub>peak</sub> (% ορίου 32)", line=dict(color="#0F2942", width=2.8)))
    fig_fs.add_trace(go.Scatter(x=pe_f, y=olr_f, name="Βιολογική OLR (% ορίου 0,30)", line=dict(color="#1E6F50", width=2.8)))
    fig_fs.add_hline(y=100, line_color="#111111", line_dash="dot", line_width=1.8)
    fig_fs.add_vline(x=1143, line_color="#6C3483", line_dash="dashdot", line_width=1.8)

    fig_fs.add_annotation(x=820, y=158, text="<b>Ζώνη Πλήρους Συμμόρφωσης (≤ 1.425 ΙΚ)</b>", showarrow=False, font=dict(size=11, color="#137333"), bgcolor="rgba(255,255,255,0.85)")
    fig_fs.add_annotation(x=1610, y=158, text="<b>Υπερφόρτιση (> 1.425 ΙΚ)</b>", showarrow=False, font=dict(size=11, color="#A50E0E"), bgcolor="rgba(255,255,255,0.85)")
    fig_fs.add_annotation(x=1143, y=42, text="<b>Αύγουστος: 1.143 ΙΚ</b>", showarrow=False, xshift=58, font=dict(size=11, color="#6C3483"), bgcolor="rgba(255,255,255,0.92)", bordercolor="#6C3483", borderwidth=1)
    fig_fs.add_annotation(x=540, y=104, text="Όριο 100% Σχεδιασμού", showarrow=False, xanchor="left", font=dict(size=10, color="#111111"))

    fig_fs.update_layout(
        height=440,
        margin=dict(l=55, r=25, t=60, b=55),
        xaxis=dict(title="Ισοδύναμος Πληθυσμός (ΙΚ)", range=[500, 1800]),
        yaxis=dict(title="Εκμετάλλευση Ορίου (%)", range=[25, 168]),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5, font=dict(size=11)),
    )
    show_plotly(fig_fs)

    st.markdown('<div class="sec-title">2. Ανάποδο Stress Test Υποφόρτισης (Χειμώνας T = 12°C, 250–1.000 ΙΚ) — Ενιαία vs Modular 2×50%</div>', unsafe_allow_html=True)
    pe_r = np.linspace(250, 1000, 31)
    fvol_h = dict(FIXED_VOLS_V2); fvol_h.update({"V_anox": FIXED_VOLS_V2["V_anox"]/2, "V_aer": FIXED_VOLS_V2["V_aer"]/2, "N_diff": 17})
    olr_1, olr_2, qd_1, qd_2 = [], [], [], []
    for p in pe_r:
        r1 = eel_engine.design_wwtp(PE=float(p), T_ww=12.0, fixed_volumes=FIXED_VOLS_V2)
        r2 = eel_engine.design_wwtp(PE=float(p), T_ww=12.0, fixed_volumes=fvol_h)
        olr_1.append(r1["biological"]["OLR_bio"]); olr_2.append(r2["biological"]["OLR_bio"])
        qd_1.append(r1["aeration"]["q_diff_avg"]); qd_2.append(r2["aeration"]["q_diff_avg"])

    f_r1 = go.Figure()
    f_r1.add_hrect(y0=0.10, y1=0.30, fillcolor="rgba(30,111,80,0.09)", line_width=0)
    f_r1.add_trace(go.Scatter(x=pe_r, y=olr_1, name="Ενιαία Δεξαμενή (189 m³)", line=dict(color="#B83227", width=2.8)))
    f_r1.add_trace(go.Scatter(x=pe_r, y=olr_2, name="Modular 1/2 Γραμμών (94,5 m³)", line=dict(color="#1E6F50", width=3.0, dash="dash")))
    f_r1.add_hline(y=0.10, line_color="#B83227", line_dash="dot", line_width=1.8)
    f_r1.add_annotation(x=980, y=0.10, text="Ελάχιστο OLR = 0,10 kg/m³·d", showarrow=False, xanchor="right", yshift=10, font=dict(size=10, color="#B83227"))
    f_r1.add_annotation(x=620, y=0.28, text="Βέλτιστη ζώνη M&E (0,10 – 0,30)", showarrow=False, font=dict(size=11, color="#137333"))
    f_r1.update_layout(
        height=360,
        margin=dict(l=60, r=25, t=55, b=50),
        title=dict(text="Α. Οργανική Φόρτιση OLR (kg BOD₅ / m³·d)", x=0.0, font=dict(size=13, color="#0F2942")),
        xaxis_title="Πληθυσμός (ΙΚ)", yaxis=dict(title="OLR (kg BOD₅/m³·d)", range=[0.03, 0.36]),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0, font=dict(size=11)),
    )
    show_plotly(f_r1)

    f_r2 = go.Figure()
    f_r2.add_hrect(y0=0, y1=2.0, fillcolor="rgba(184,50,39,0.09)", line_width=0)
    f_r2.add_trace(go.Scatter(x=pe_r, y=qd_1, name="34 Διαχυτήρες (100% — 2 γραμμές)", line=dict(color="#B83227", width=2.8)))
    f_r2.add_trace(go.Scatter(x=pe_r, y=qd_2, name="17 Διαχυτήρες (Modular 1/2 γραμμής)", line=dict(color="#1E6F50", width=3.0, dash="dash")))
    f_r2.add_hline(y=2.0, line_color="#B83227", line_dash="dot", line_width=1.8)
    f_r2.add_annotation(x=980, y=2.0, text="Ελάχιστο όριο διαχυτήρα (2,0 m³/h — κίνδυνος έμφραξης)", showarrow=False, xanchor="right", yshift=-14, font=dict(size=10, color="#A50E0E"))
    f_r2.update_layout(
        height=360,
        margin=dict(l=60, r=25, t=55, b=50),
        title=dict(text="Β. Παροχή Αέρα ανά Διαχυτήρα EPDM Ø346 mm (Σχ. 6 Εκφώνησης)", x=0.0, font=dict(size=13, color="#0F2942")),
        xaxis_title="Πληθυσμός (ΙΚ)", yaxis=dict(title="m³/h ανά δίσκο", range=[0.5, 5.6]),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0, font=dict(size=11)),
    )
    show_plotly(f_r2)

# ==============================================================================
# SECTION 5: 12-MONTH OLIVE GROVE, RESERVOIR & MAR BALANCE
# ==============================================================================
elif sec == 5:
    rb = SIM["reuse_balance"]
    st.markdown('<div class="sec-title">1. 12μηνο Υδατικό & Αγρονομικό Ισοζύγιο (Άρθρα 4 & 5 ΚΥΑ 145116/2011)</div>', unsafe_allow_html=True)

    fig_rb = make_subplots(specs=[[{"secondary_y": True}]])
    fig_rb.add_trace(go.Bar(x=rb["months"], y=rb["Q_eff_m3_m"], name="Παραγωγή ΕΕΛ (m³/μήνα)", marker_color="#0F2942"), secondary_y=False)
    fig_rb.add_trace(go.Bar(x=rb["months"], y=rb["V_irr_demand_m"], name=f"Άρδευση Ελαιώνα ({fmt_gr(rb['olive_stremmata'],0)} στρ.)", marker_color="#1E6F50"), secondary_y=False)
    fig_rb.add_trace(go.Bar(x=rb["months"], y=rb["mar_m3"], name=f"Εμπλουτισμός MAR ({fmt_gr(rb['V_MAR_yr'],0)} m³/έτος)", marker_color="#D97706"), secondary_y=False)
    fig_rb.add_trace(go.Scatter(x=rb["months"], y=rb["storage_m3"], mode="lines+markers", line=dict(color="#6C3483", width=3.2),
                                marker=dict(size=8), name="Απόθεμα Ταμιευτήρα (m³)"), secondary_y=True)
    fig_rb.add_hline(y=0.10 * res_cap, line_dash="dot", line_color="#6C3483", line_width=1.8, secondary_y=True)
    fig_rb.add_annotation(
        x="Δεκ", y=0.10 * res_cap, yref="y2", text=f"Ασφάλεια 10% ({fmt_gr(0.10*res_cap,0)} m³)",
        showarrow=False, xanchor="right", yshift=11, font=dict(size=10, color="#6C3483"),
        bgcolor="rgba(255,255,255,0.88)",
    )
    ymax_st = max(20000, int((res_cap * 1.15 + 4999) // 5000 * 5000))
    fig_rb.update_layout(
        height=440,
        barmode="group",
        margin=dict(l=55, r=60, t=55, b=45),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5, font=dict(size=11)),
    )
    fig_rb.update_yaxes(title_text="Μηνιαίος Όγκος Νερού (m³)", secondary_y=False)
    fig_rb.update_yaxes(title_text="Απόθεμα Ταμιευτήρα (m³)", secondary_y=True, range=[0, ymax_st], dtick=5000)
    show_plotly(fig_rb)

    st.markdown(
        f'<div class="tech-note olive"><b>Αγρονομικά & Υδρογεωλογικά Αποτελέσματα:</b><br>'
        f'• Ετήσιο ανακτημένο νερό: <b>{fmt_gr(rb["V_eff_yr"],0)} m³/έτος</b> • '
        f'Καλυπτόμενος ελαιώνας (0 m³ έλλειμμα > 10% ασφάλεια): <b>{fmt_gr(rb["olive_stremmata"],1)} στρέμματα (~{fmt_gr(rb["olive_trees"],0)} δέντρα)</b><br>'
        f'• Δωρεάν λίπανση αζώτου: <b>{fmt_gr(rb["N_supplied_kg_str"],2)} kg N/στρέμμα</b> (~33–35% αναγκών ελιάς, μηδενική νιτρορύπανση) • '
        f'Υπολειμματικό Cl₂: <b>0,85 mg/L</b> εξόδου → <b>0,2–0,5 mg/L</b> στους σταλλάκτες (<1,0 mg/L FAO Paper 29)<br>'
        f'• Χειμερινός εμπλουτισμός MAR: <b>{fmt_gr(rb["V_MAR_yr"],0)} m³/έτος</b> σε λεκάνη <b>{fmt_gr(rb["A_MAR_m2"],0)} m²</b> (Άρθρο 5 παρ. 2β χωρίς UF · ανάσχεση υφαλμύρινσης Ghyben–Herzberg z = 40·h)</div>',
        unsafe_allow_html=True,
    )

    st.markdown('<div class="sec-title">2. Πίνακας Ευαισθησίας Αρδευόμενων Στρεμμάτων Ελαιώνα (4 Πληθυσμοί × 3 Αρδευτικές Ανάγκες)</div>', unsafe_allow_html=True)
    pe_s = [650, 808, 1000, 1200]
    sens_rows = []
    for p_v, p_lb in zip(pe_s, ["Πτώση 2040 (650 ΙΚ)", "Μόνιμοι 2021 (808 ΙΚ)", "Βάση Σχεδιασμού (1.000 ΙΚ)", "Θερινός Τουρισμός (1.200 ΙΚ)"]):
        r_vals = [p_lb]
        for nd in (150, 200, 260):
            rr = eel_engine.design_wwtp(PE=p_v, olive_need_m3_str=nd, reservoir_cap_m3=res_cap, fixed_volumes=FIXED_VOLS_V2)
            r_vals.append(f"{rr['reuse_balance']['olive_stremmata']:.0f} στρ.")
        sens_rows.append(r_vals)
    render_table(
        ["Δημογραφικό Σενάριο", "Ελλειμματική (150 m³/στρ.)", "Βάση Λέσβου (200 m³/στρ.)", "Κλιμ. Αλλαγή +30% (260 m³/στρ.)"],
        sens_rows,
        right_cols={1, 2, 3},
        col_widths=["34%", "22%", "22%", "22%"],
    )

# ==============================================================================
# SECTION 6: ECONOMICS 2026, PV vs WIND vs MICRO-HYDRO, TZITHRA LCC & EXPORT
# ==============================================================================
elif sec == 6:
    st.markdown('<div class="sec-title">1. Χρηματοοικονομική Σύνοψη Έργου (Τιμές 2026)</div>', unsafe_allow_html=True)

    E_yr = ECON_BASE["E_yr_tot"]
    V_out = ECON_BASE["V_out_yr"]
    e_cost_no_pv = E_yr * p_elec
    pv_save = ECON_BASE["PV_yield_yr"] * p_elec * 0.78
    opex_no_pv = (ECON_BASE["OPEX_no_PV"] - ECON_BASE["E_yr_tot"] * 0.22) + e_cost_no_pv
    opex_pv = opex_no_pv - pv_save
    crf = 0.04 * (1.04**25) / (1.04**25 - 1.0)
    cap_wwtp_reuse = ECON_BASE["CAPEX_WWTP"] + ECON_BASE["CAPEX_REUSE"]
    lcoe_water = (cap_wwtp_reuse * (1.0 - espa_grant / 100.0) * crf + opex_pv) / V_out

    st.markdown(
        kpi_html([
            ("navy", "Συνολικό CAPEX Έργου", f"{fmt_gr(ECON_BASE['CAPEX_TOTAL'],0)} €",
             "ΕΕΛ: 666.400 € • Επαναχρ./ΦΒ: 292.500 € • Δίκτυα: 622.000 €"),
            ("green", "Καθαρό OPEX (με Φ/Β 25 kWp)", f"{fmt_gr(opex_pv,0)} €/έτος",
             f"{fmt_gr(opex_pv/V_out,2)} €/m³ (χωρίς Φ/Β: {fmt_gr(opex_no_pv/V_out,2)} €/m³)"),
            ("amber", f"Συνολικό Κόστος (ΕΣΠΑ {espa_grant}%)", f"{fmt_gr(lcoe_water,2)} €/m³",
             "Ανάκτηση 0,5–1,0 €/m³ vs Αφαλάτωση 0,7–2,0 €/m³"),
            ("green", "Απόσβεση Φ/Β 25 kWp", f"{fmt_gr(27500.0/max(pv_save-350,1),1)} έτη",
             "Κάλυψη 92,6% ενέργειας • Εξοικονόμηση ~22 t CO₂/έτος"),
        ]),
        unsafe_allow_html=True,
    )

    V_in = V_out / 0.97
    rev_sewer = V_in * 0.65
    rev_irr = 39062.5 * 0.25
    rev_tot = rev_sewer + rev_irr
    surplus_yr = rev_tot - opex_pv
    cov_opex_pct = (rev_tot / max(opex_pv, 1.0)) * 100.0
    st.markdown(
        f'<div class="tech-note olive"><b>Οικονομική Αυτοτέλεια ΔΕΥΑΛ (Ζωντανός Υπολογισμός):</b> '
        f'Συνολικά προβλεπόμενα έσοδα <b>{fmt_gr(rev_tot,0)} €/έτος</b> (τέλη αποχέτευσης 0,65 €/m³: {fmt_gr(rev_sewer,0)} € + '
        f'πώληση ανακτημένου αρδευτικού νερού 0,25 €/m³: {fmt_gr(rev_irr,0)} €) → '
        f'<b>Καθαρό ετήσιο πλεόνασμα {("+" if surplus_yr>=0 else "")}{fmt_gr(surplus_yr,0)} €/έτος ({fmt_gr(cov_opex_pct,0)}% κάλυψη OPEX)</b>. '
        f'Το ανακτημένο νερό διανέμεται σε ξεχωριστό ιώδες δίκτυο (ποτέ ανάμειξη με πόσιμο) και είναι άμεσα ανταγωνιστικό έναντι '
        f'κόστους άντλησης ιδιωτικών γεωτρήσεων (0,15–0,35 €/m³ + αποτροπή υφαλμύρινσης & δωρεάν 2,62 kg N/στρ.).</div>',
        unsafe_allow_html=True,
    )

    st.markdown(f'<div class="sec-title">2. Τεχνοοικονομική Σύγκριση 5 Εναλλακτικών ΑΠΕ (Ζήτηση = 44.530 kWh/έτος, Τιμή = {fmt_gr(p_elec,2)} €/kWh)</div>', unsafe_allow_html=True)
    pv_net = 41250 * p_elec * 0.78 - 350
    w1_net = 14892 * p_elec * 0.88 - 900
    w2_net = 24528 * p_elec * 0.88 - 900
    hy_net = (29700 * 0.78 + 7446 * 0.88) * p_elec - 750
    mh_net = 3400 * p_elec * 0.93 - 250
    render_table(
        ["Εναλλακτική Τεχνολογία ΑΠΕ", "CAPEX (€)", "Παραγωγή (kWh/yr)", "Κάλυψη (%)", "Καθαρό Όφελος (€/yr)", "Απόσβεση (έτη)", "Αξιολόγηση"],
        [
            ["1. Φ/Β Net-Billing 25 kWp (12 kWp στέγες + 13 kWp επίγεια)", "27.500 €", "41.250", "92,6%", f"{fmt_gr(pv_net,0)} €", f"{fmt_gr(27500/max(pv_net,1),1)} έτη", "ΕΠΙΛΕΓΜΕΝΗ"],
            ["2. Μικρή Ανεμογεννήτρια 10 kW (Κάμπος +28 m, v = 5,0 m/s)", "42.000 €", "14.892", "33,4%", f"{fmt_gr(w1_net,0)} €", f"{fmt_gr(42000/max(w1_net,1),1)} έτη", "ΑΠΟΡΡΙΠΤΕΤΑΙ"],
            ["3. Μικρή Ανεμογεννήτρια 10 kW (Λόφος, v = 6,5 m/s)", "42.000 €", "24.528", "55,1%", f"{fmt_gr(w2_net,0)} €", f"{fmt_gr(42000/max(w2_net,1),1)} έτη", "ΑΠΟΡΡΙΠΤΕΤΑΙ"],
            ["4. Υβριδικό (18 kWp Φ/Β + 5 kW Ανεμογεννήτρια)", "43.800 €", "37.146", "83,4%", f"{fmt_gr(hy_net,0)} €", f"{fmt_gr(43800/max(hy_net,1),1)} έτη", "ΑΠΟΡΡΙΠΤΕΤΑΙ"],
            ["5. Μικροϋδροηλεκτρικό (Q = 1,74 L/s, H = 20–50 m)", "25.000 €", "3.400", "7,6%", f"{fmt_gr(mh_net,0)} €", f"{fmt_gr(25000/max(mh_net,1),1)} έτη", "ΑΠΟΡΡΙΠΤΕΤΑΙ"],
        ],
        right_cols={1, 2, 3, 4, 5},
        badge_cols={6},
        col_widths=["35%", "10%", "12%", "9%", "12%", "10%", "12%"],
    )

    st.markdown(
        '<div class="tech-note"><b>Σκόπιμη Επιλογή Διασυνδεδεμένου Συστήματος Net-Billing (Αδήριτη Κάλυψη 24/365):</b> '
        'Παρότι το Φ/Β σύστημα των 25 kWp καλύπτει ετησίως το 92,6% της ζήτησης, <b>δεν επιλέγεται πλήρης ενεργειακή αυτονόμηση (off-grid)</b>. '
        'Η αδιάλειπτη λειτουργία 24/365 της βιολογικής βαθμίδας εκτός δικτύου θα απαιτούσε >45–50 kWp Φ/Β, μπαταρίες λιθίου ≥350–450 kWh '
        'και εφεδρικό Η/Ζ (εκτοξεύοντας το κόστος από 27.500 € σε >180.000–220.000 €). Η διασύνδεση ΔΕΔΔΗΕ + UPS 3 kVA για PLC/SCADA '
        'εξασφαλίζει μέγιστη αξιοπιστία με απόσβεση μόλις 4,1 έτη.</div>',
        unsafe_allow_html=True,
    )

    st.markdown('<div class="sec-title">3. Ανάλυση Κύκλου Ζωής (LCC 25ετίας, i = 4%) Κλάδου Τζίθρας (0,5 km)</div>', unsafe_allow_html=True)
    render_table(
        ["Εναλλακτική Εξυπηρέτησης Τζίθρας", "CAPEX", "OPEX / έτος", "EAC (25 έτη)", "Αξιολόγηση"],
        [
            ["1. Σύνδεση με ΕΕΛ (Κλάδος 0,5 km + μικρό αντλιοστάσιο)", "67.000 €", "1.216 €", "5.505 €/έτος", "ΕΠΙΛΕΓΜΕΝΗ (−32% vs βυτιοφόρο)"],
            ["2. Σύνδεση με ΕΕΛ (Βαρυτικός κλάδος 0,5 km)", "60.000 €", "300 €", "4.141 €/έτος", "ΒΕΛΤΙΣΤΗ (αν επιτρέπει το ανάγλυφο)"],
            ["3. Αδιαπέραστοι στεγανοί βόθροι (6 σπίτια) + Βυτιοφόρο", "27.000 €", "6.388 €", "8.116 €/έτος", "ΑΣΥΜΦΟΡΟ OPEX εκκενώσεων"],
            ["4. Αυτόνομες οικιακές μονάδες (6 × 5 ΙΚ)", "30.000 €", "2.400 €", "4.320 €/έτος", "ΔΥΣΚΟΛΟΣ έλεγχος Άρθρου 4"],
        ],
        right_cols={1, 2, 3},
        badge_cols={4},
        col_widths=["36%", "11%", "12%", "14%", "27%"],
    )

    export_df = pd.DataFrame(des_rows, columns=["Μονάδα", "Διαστάσεις", "Δείκτες", "Έλεγχος"])
    st.download_button(
        "Λήψη Σύνοψης Τρέχοντος Σεναρίου (CSV)",
        export_df.to_csv(index=False).encode("utf-8-sig"),
        file_name=f"EEL_Antissa_{PE_sim}PE.csv",
        mime="text/csv",
    )

# ==============================================================================
# SECTION 7: SELECTED H/M EQUIPMENT (APPENDIX A), SCADA IP68 & 24-MONTH GANTT
# ==============================================================================
elif sec == 7:
    st.markdown('<div class="sec-title">1. Επιλεγμένος Βιομηχανικός Η/Μ Εξοπλισμός, Αυτοματισμοί & Φ/Β (Ενδεικτικές Τιμές 2026)</div>', unsafe_allow_html=True)

    eq_rows = [
        ["HUBER SE (Γερμανία)", "Περιστροφικό Κόσκινο 3 mm — ROTAMAT® Ro1", "AISI 316L, D=0,60 m, L=1,50 m, πλύση/συμπίεση + εσχάρα bypass 10 mm", "24.000 €",
         ("huber-se.com/rotamat-ro1", "https://www.huber-se.com/products/detail/huber-fine-screen-rotamat-ro1/")],
        ["Aqseptence / Noggerath®", "Αεριζόμενος Αμμοσυλλέκτης — Noggerath® TOP", "AISI 304/316 (2,0×0,8×0,6 m, 0,96 m³, t=3,69 min), κοχλίας άμμου, Qair=42 m³/h", "24.000 €",
         ("passavant-geiger.com", "https://www.passavant-geiger.com/en/product/noggerath-combined-units-top-top-f")],
        ["FPZ S.p.A. (Ιταλία)", "Φυσητήρες Πλευρικού Καναλιού — SCL K06-TD (1+1)", "4,0 kW (IE3, oil-free, 370 mbar, 130,5 Nm³/h) + φυσητήρας αμμοσυλλέκτη 0,75 kW", "11.500 €",
         ("fpz.com/blowers", "https://www.fpz.com/side-channel-blowers/")],
        ["Jäger Umwelt-Technik", "Δίσκοι Διαχύτες EPDM — JETFLEX® HD 340 (34 τεμ.)", "2×17 δίσκοι Ø346 mm (Modular 2×50%), εύρος 2–10 Nm³/h, συλλέκτες AISI 316L/PP", "12.500 €",
         ("jaeger-envirotech.com (PDF)", "https://jaeger-envirotech.com/wp-content/uploads/dokumente/JetFlex%C2%AE-HD-340-DE-2025.pdf")],
        ["Xylem — Flygt (Ελλάδα)", "Αναδευτήρες & Αντλίες Λυμάτων — Flygt N-3000", "2 αναδευτήρες προ-ανοξικής (0,75 kW), RAS/IR/WAS (1+1) & αντλιοστ. Γαββαθά/Τζίθρας", "62.000 €*",
         ("xylem.com/el-gr/flygt", "https://www.xylem.com/el-gr/products--services/pumps-packaged-pump-systems/pumps/submersible-pumps/wastewater-pumps/n-technology-pumps/")],
        ["ProMinent GmbH", "Σταθμός Δοσομέτρησης NaOCl — DULCODOS® (1+1)", "2 δοσομετρικές αντλίες μεμβράνης (NaOCl 12,5%, 6,43 L/d), δεξαμενή 500 L + λεκάνη 110%", "12.000 €",
         ("prominent.com/dulcodos", "https://www.prominent.com/en/Products/Products/Metering-Systems/Metering-Systems-for-Liquids/p-dulcodos-panel-dswc.html")],
        ["Ελληνικές Μεταλλικές Κατασκ.", "Γέφυρα Ξέστρας Ø5,5 m & Μηχανισμός Παχυντή Ø2,0 m", "Περιστρεφόμενη γέφυρα καθίζησης (AISI 304, V-notch) & αργόστροφος αναδευτήρας παχυντή", "58.000 €",
         ("Ειδική κατασκευή (RFQ)", None)],
        ["Siemens AG (Ελλάδα)", "Κεντρικός Έλεγχος — SIMATIC S7-1200 + HMI 10″", "PLC S7-1200, HMI 10″, 4G/SMS WinCC SCADA στη ΔΕΥΑΛ, UPS 3 kVA & ηλεκτρ. πίνακας", "18.500 €",
         ("siemens.com/s7-1200", "https://www.siemens.com/en-us/products/simatic/s7-1200-g2/")],
        ["Danfoss A/S (Ελλάδα)", "Μετατροπέας Συχνότητας — VLT® AQUA Drive FC 202", "4,0 kW (1+1, IP55), ενσωματωμένο PID για DO = 2,0 mg/L (−24,5%) & air flexing", "4.500 €",
         ("danfoss.com/fc-202", "https://www.danfoss.com/en/products/dds/low-voltage-drives/vlt-drives/vlt-aqua-drive-fc-202/")],
        ["Endress+Hauser", "Promag W 400 (2×), pH/ORP CPS11E & Cerabar", "2 ηλεκτρομαγν. παροχόμετρα IP68, Memosens pH/ORP (ανοξική/τυρόγαλα) & πίεση αέρα", "14.500 €",
         ("endress.com/promag-w400", "https://www.endress.com/en/field-instruments-overview/flow-measurement-product-overview/electromagnetic-flowmeter-promag-w400-5w4c")],
        ["Hach (Ευρώπη)", "Αναλυτές IP68 — LDO2 sc, Solitax sc & CL17sc", "Οπτικός αισθητήρας DO, MLSS με υαλοκαθαριστήρα & online DPD χλωρίου (ΚΥΑ Άρ. 12)", "13.500 €",
         ("hach.com/cl17sc (PDF)", "https://cdn.hach.com/7FYZVWYB/at/8fxxnw8q83mmx8r8tj3tbbw/DOC0535335300-CL17sc-Analyser.pdf")],
        ["VEGA Grieshaber KG", "Ραντάρ Στάθμης 80 GHz — VEGAPULS C 21 (3×)", "Ανέπαφη μέτρηση (±2 mm, IP68) ταμιευτήρα 18.000 m³ (προστασία 10%) & αντλιοστασίων", "4.000 €",
         ("vega.com/vegapuls", "https://www.vega.com/en/products/product-catalog/level/radar/vegapuls")],
        ["AZUD (Ισπανία / Ελλάδα)", "Αυτοκαθαριζόμενο Φίλτρο — HELIX AUTOMATIC 200", "Φίλτρανση δίσκων 130 μm (120 mesh) με αυτόματη έκπλυση ΔP για προστασία σταλλακτών", "8.500 €",
         ("azud.com/helix-200", "https://azud.com/en/productos/azud-helix-automatic-200/")],
        ["SMA Solar Technology", "Φ/Β Net-Billing 25 kWp — Sunny Tripower X 25", "Τριφασικός inverter 25 kW (3 MPPT, Modbus) + 44 πλαίσια 570 Wp (41.250 kWh/έτος)", "27.500 €",
         ("sma.de/tripower-x-25", "https://www.sma.de/en/products/solar-inverters/sunny-tripower-x-25")],
    ]
    render_table(
        ["Κατασκευαστής", "Μοντέλο / Σύστημα", "Συνοπτικές Προδιαγραφές", "Ενδ. Τιμή", "Επίσημος Σύνδεσμος"],
        eq_rows,
        right_cols={3},
        link_cols={4},
        col_widths=["17%", "23%", "36%", "9%", "15%"],
    )
    st.caption("*Το ποσό Xylem–Flygt επιμερίζεται σε 40.000 € (αναδευτήρες/RAS/IR), 8.000 € (WAS) και 14.000 € (αντλιοστάσια Γαββαθά/Τζίθρας), σε 100% συμφωνία με τον Πίνακα CAPEX (1,58 εκ. €).")

    st.markdown('<div class="sec-title">2. Κύριοι Βρόχοι SCADA IP68 & Πρωτόκολλο 4 Επιπέδων Πρόληψης Έμφραξης</div>', unsafe_allow_html=True)
    render_table(
        ["Επίπεδο / Βρόχος Ελέγχου", "Όργανο / Μηχανισμός", "Setpoint / Συχνότητα", "Ασφαλιστική Δικλείδα (Failsafe)"],
        [
            ["1. Προεπεξεργασία (Κόσκινο 3 mm)", "Διαφορικός αισθητήρας Δh + backwash", "Αυτόματη πλύση ανά Δh ή 30 min", "Χειροκίνητη εσχάρα bypass (b=10 mm) σε υπερχείλιση"],
            ["2. Αερισμός & Δίσκοι EPDM", "Hach LDO2 sc + Danfoss VFD FC 202", "PID σε DO = 2,0 mg/L • air flexing 10 min/εβδ.", "Κατώτατο όριο VFD 45% (q_diff ≥ 2,0) · alarm ΔP > 400 mbar"],
            ["3. Χλωρίωση NaOCl (ΚΥΑ Άρ. 12)", "E+H Promag W 400 + Hach CL17sc (DPD)", "Flow-paced + PID σε C_res = 0,85 mg/L", "Αυτόματο κλείσιμο βάνας εκροής αν C_res <0,50 ή >1,00 mg/L"],
            ["4. Έλεγχος Πηγής (Άρθρο 14)", "E+H Memosens pH/ORP + έλεγχοι ΔΕΥΑΛ", "Συνεχής παρακολούθηση (alarm pH < 6,5)", "Άμεσο SMS alarm για τυρόγαλα + δειγματοληψία φρεατίου"],
            ["5. Άρδευση & Λεκάνη MAR", "Φίλτρο AZUD 130 μm + ραντάρ VEGA + 2 πιεζ.", "Κύκλοι MAR 7d διαβροχή / 7d ξήρανση", "Stop αντλιών < 1.800 m³ (10% ασφάλεια) · απόξεση άμμου/έτος"],
        ],
        col_widths=["22%", "24%", "24%", "30%"],
    )

    st.markdown('<div class="sec-title">3. Χρονοδιάγραμμα Υλοποίησης Έργου (Διάγραμμα Gantt — 24 Μήνες, Εντός Προθεσμίας 2035)</div>', unsafe_allow_html=True)
    gantt_phases = [
        ("Φάση 6: Δοκιμαστική Λειτουργία, Εκπαίδευση & Άδεια ΚΥΑ 145116", 21, 3, "#1E6F50", "Μήνες 22–24"),
        ("Φάση 5: Η/Μ Εξοπλισμός, PLC/SCADA (VFD) & Φ/Β 25 kWp",           16, 5, "#D97706", "Μήνες 17–21"),
        ("Φάση 4: Δίκτυα Συλλογής (5 Οικισμοί) & Ιώδες Αρδευτικό",          9, 9, "#2E86C1", "Μήνες 10–18"),
        ("Φάση 3: Πολιτικά Έργα ΕΕΛ, Ταμιευτήρας 18.000 m³ & MAR",          8, 10, "#1B4366", "Μήνες 9–18"),
        ("Φάση 2: Ένταξη ΕΣΠΑ (ΠΕΠ Β. Αιγαίου) & Δημοπράτηση",              3, 5, "#B7791F", "Μήνες 4–8"),
        ("Φάση 1: Οριστικές Μελέτες, ΜΠΕ & Υδρογεωλογική MAR",              0, 4, "#0F2942", "Μήνες 1–4"),
    ]
    fig_g = go.Figure()
    for ph_lbl, st_m, dur_m, col_g, txt_g in gantt_phases:
        fig_g.add_trace(go.Bar(
            y=[ph_lbl], x=[dur_m], base=[st_m], orientation="h",
            marker=dict(color=col_g, line=dict(color="white", width=1.2)),
            text=[f"<b>{txt_g}</b>"], textposition="inside", insidetextanchor="middle",
            textfont=dict(color="white", size=11),
            hovertemplate=f"<b>{ph_lbl}</b><br>{txt_g} (Διάρκεια: {dur_m} μήνες)<extra></extra>",
            showlegend=False,
        ))
    fig_g.update_layout(
        height=350,
        margin=dict(l=15, r=20, t=20, b=45),
        xaxis=dict(title="Μήνες Υλοποίησης (Σύνολο: 24 Μήνες)", range=[0, 24.5], dtick=2, tickprefix="M"),
        yaxis=dict(automargin=True),
        plot_bgcolor="#FAFBFD",
    )
    show_plotly(fig_g)
