"""
Unboxing Data – Dashboard Analitik Ulasan iPhone 15 128GB Pink (Shopee)
Kelompok 2 · Pengantar Sains Data

Jalankan dengan: streamlit run streamlit_app.py
Data bawaan dibaca dari: data/ShopeeClean_final.xlsx
"""
import base64
import html
import re
import time
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import statsmodels.api as sm
import streamlit as st
from scipy.stats import spearmanr
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

st.set_page_config(
    page_title="Unboxing Data · Dashboard Ulasan",
    page_icon="📱",
    layout="wide",
    initial_sidebar_state="expanded",
)
ss = st.session_state

# =============================================================================
# DESIGN TOKENS
# =============================================================================
BRAND = "#D81B60"        # magenta identitas
INK = "#1F1F24"          # charcoal
INK2 = "#4A4A55"
MUTED = "#80808C"
LINE = "#ECECF0"
PALE = "#FDF0F5"         # pale pink
NEUTRAL = "#B9B9C3"      # pembanding (gaya emphasis)
SOFT = "#F2C1D4"         # batang non-sorotan
# Kategori ulasan bersifat ordinal (lebih banyak teks = lebih gelap) – ramp satu hue, lolos validator.
C_DETAIL, C_SINGKAT, C_TANPA = "#9C0F4C", "#D81B60", "#EE8DB3"
WARNA_KAT = {"Detail": C_DETAIL, "Singkat": C_SINGKAT, "Tanpa teks": C_TANPA}
URUTAN_KAT = ["Detail", "Singkat", "Tanpa teks"]
FONT_PLOT = "Plus Jakarta Sans, Source Sans, Inter, Segoe UI, Arial, sans-serif"
PLOT_CFG = {"displayModeBar": False, "responsive": True}

DATA_PATH = Path(__file__).parent / "data" / "ShopeeClean_final.xlsx"
ASPEK = {"Kinerja_Produk": "Kinerja", "Fitur_Terbaik": "Fitur", "Sepadan_Harga": "Harga"}
BULAN = ["Jan", "Feb", "Mar", "Apr", "Mei", "Jun", "Jul", "Agu", "Sep", "Okt", "Nov", "Des"]
SEED = 42  # seed pembagian data latih/uji

# =============================================================================
# DATA KELOMPOK
# =============================================================================
KELOMPOK = "Kelompok 2"
MATA_KULIAH = "Pengantar Sains Data"
TIM = [
    dict(nama="Arifatu Dzikra", nim="M0401241003", peran="Peran", tugas="Tuliskan kontribusi anggota di sini.", foto=""),
    dict(nama="Raymond Edbert", nim="M0401241067", peran="Peran", tugas="Tuliskan kontribusi anggota di sini.", foto=""),
    dict(nama="Cahya Raras Mitayani", nim="M0401241084", peran="Peran", tugas="Tuliskan kontribusi anggota di sini.", foto=""),
    dict(nama="Rahma Annisa", nim="M0401241092", peran="Peran", tugas="Tuliskan kontribusi anggota di sini.", foto=""),
    dict(nama="Sintya Sulis Setyawati", nim="M0401241140", peran="Peran", tugas="Tuliskan kontribusi anggota di sini.", foto=""),
    dict(nama="Reva Yulita Sari", nim="X1004261008", peran="Peran", tugas="Tuliskan kontribusi anggota di sini.", foto=""),
]

# Stopwords: kata sambung & kata umum yang tidak membawa makna topik (hasil sama dengan laporan R).
STOPWORDS = set("""
dan di nya dengan banget ini hp juga tapi ga yg ya bgt ke sudah tidak bisa untuk aku an udah pas aja
sama karna dari yang jadi tp karena gak lagi sekali dgn mau jg sih buat selalu cuma pake setelah udh
was the and is it to of for in my a i so tapi saya kak kakak min admin itu ada2 ada-ada lah dong deh kok
nih tuh kan pun lebih masih belum akan bakal biar kalau kalo klo trus terus juga jga sdh blm krn krna
dr dlm dalam pada oleh atau sebagai bahwa agar supaya hanya cuman cmn kali2 bgt2 bgtt bngt bngtt
utk tuk sm smpe deg sy gw gue aq ak km kamu dia mereka kita kami kalian nya2 jd jdi lg lgi trs
""".split())
STOPWORDS -= {"ada", "kali", "sampe"}

# Ikon garis (24px, stroke) untuk kartu & chip
ICONS = {
    "box": '<path d="m3 8 9-5 9 5-9 5-9-5Zm0 0v9l9 5 9-5V8M12 13v9M7.5 5.5l9 5"/>',
    "message": '<path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/>',
    "text": '<path d="M17 6H3M21 12H3M15 18H3"/>',
    "ruler": '<path d="M21.3 15.3a2.4 2.4 0 0 1 0 3.4l-2.6 2.6a2.4 2.4 0 0 1-3.4 0L2.7 8.7a2.4 2.4 0 0 1 0-3.4l2.6-2.6a2.4 2.4 0 0 1 3.4 0Z"/><path d="m14.5 12.5 2-2M11.5 9.5l2-2M8.5 6.5l2-2M17.5 15.5l2-2"/>',
    "columns": '<rect x="3" y="3" width="18" height="18" rx="2"/><path d="M9 3v18M15 3v18"/>',
    "database": '<ellipse cx="12" cy="5" rx="9" ry="3"/><path d="M3 5v14a9 3 0 0 0 18 0V5"/><path d="M3 12a9 3 0 0 0 18 0"/>',
    "trash": '<path d="M3 6h18M19 6v14a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V6M8 6V4a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2v2"/>',
    "percent": '<path d="M19 5 5 19"/><circle cx="6.5" cy="6.5" r="2.5"/><circle cx="17.5" cy="17.5" r="2.5"/>',
    "star": '<path d="m12 2 3.1 6.3 6.9 1-5 4.9 1.2 6.8L12 17.8 5.8 21l1.2-6.8-5-4.9 6.9-1z"/>',
    "target": '<circle cx="12" cy="12" r="10"/><circle cx="12" cy="12" r="6"/><circle cx="12" cy="12" r="2"/>',
    "check": '<path d="M20 6 9 17l-5-5"/>',
    "bulb": '<path d="M9 18h6M10 22h4M15.1 14c.2-1 .7-1.7 1.4-2.5A4.7 4.7 0 0 0 18 8 6 6 0 0 0 6 8c0 1 .2 2.2 1.5 3.5.7.7 1.3 1.5 1.4 2.5"/>',
    "search": '<circle cx="11" cy="11" r="8"/><path d="m21 21-4.3-4.3"/>',
    "store": '<path d="m2 7 2-4h16l2 4M2 7v2a3 3 0 0 0 6 0 3 3 0 0 0 6 0 3 3 0 0 0 6 0V7M4 12v9h16v-9M10 21v-5h4v5"/>',
    "user": '<circle cx="12" cy="8" r="4"/><path d="M4 21a8 8 0 0 1 16 0"/>',
    "alert": '<path d="M12 9v4M12 17h.01"/><path d="M10.3 3.9 1.8 18a2 2 0 0 0 1.7 3h17a2 2 0 0 0 1.7-3L13.7 3.9a2 2 0 0 0-3.4 0z"/>',
    "calendar": '<rect x="3" y="4" width="18" height="18" rx="2"/><path d="M16 2v4M8 2v4M3 10h18"/>',
    "phone": '<rect x="5" y="2" width="14" height="20" rx="2"/><path d="M12 18h.01"/>',
    "trend": '<path d="m22 7-8.5 8.5-5-5L2 17"/><path d="M16 7h6v6"/>',
    "heart": '<path d="M19 14c1.5-1.5 3-3.2 3-5.5A5.5 5.5 0 0 0 16.5 3c-1.8 0-3 .5-4.5 2-1.5-1.5-2.7-2-4.5-2A5.5 5.5 0 0 0 2 8.5c0 2.3 1.5 4 3 5.5l7 7z"/>',
    "branch": '<circle cx="6" cy="6" r="3"/><circle cx="6" cy="18" r="3"/><circle cx="18" cy="8" r="3"/><path d="M6 9v6M18 11c0 4-6 3-9.5 6"/>',
    "filter": '<path d="M22 3H2l8 9.5V19l4 2v-8.5z"/>',
    "layers": '<path d="m12 2 10 5-10 5L2 7z"/><path d="m2 17 10 5 10-5M2 12l10 5 10-5"/>',
    "book": '<path d="M4 19.5A2.5 2.5 0 0 1 6.5 17H20V3H6.5A2.5 2.5 0 0 0 4 5.5z"/><path d="M4 19.5V21h16"/>',
    "clock": '<circle cx="12" cy="12" r="10"/><path d="M12 6v6l4 2"/>',
    "mouse": '<rect x="6" y="3" width="12" height="18" rx="6"/><path d="M12 7v4"/>',
    "sliders": '<path d="M4 21v-7M4 10V3M12 21v-9M12 8V3M20 21v-5M20 12V3M1 14h6M9 8h6M17 16h6"/>',
}

# Foto produk Apple iPhone 15 Pink, katalog Digimap Indonesia.
FOTO_PRODUK = (
    "data:image/jpeg;base64,"
    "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"
    "ef68f//Z"
)


def icon(name, size=18):
    return (
        f'<svg width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        f'aria-hidden="true" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">{ICONS[name]}</svg>'
    )


# =============================================================================
# CSS
# =============================================================================
st.html("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Instrument+Serif&family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');
:root {
    --brand:#D81B60; --ink:#1F1F24; --ink2:#4A4A55; --muted:#80808C; --line:#ECECF0; --pale:#FDF0F5;
    --font:'Plus Jakarta Sans','Source Sans','Source Sans Pro',Inter,system-ui,-apple-system,'Segoe UI',sans-serif;
}
.stApp {background:#FAFAFA;}
[data-testid="stMainMenu"],[data-testid="stAppDeployButton"],footer,[data-testid="stDecoration"] {display:none!important;}
header[data-testid="stHeader"] {background:transparent;}
.block-container,[data-testid="stMainBlockContainer"] {max-width:1450px; padding:2.9rem clamp(1.4rem,3vw,3rem) 3.8rem;}
.ud,.ud * {box-sizing:border-box;font-family:var(--font);}
.ud svg {flex:none;vertical-align:middle;}
.ud h1,.ud h2,.ud h3,.ud p {margin:0;padding:0;}
.ud-eyebrow,.ud-kicker,.ud-side-lbl {
    color:var(--brand);font-size:.69rem;letter-spacing:.11em;font-weight:800;text-transform:uppercase;
}
.ud-h1,.ud-hero .h {font-size:clamp(1.65rem,2.6vw,2.5rem);color:var(--ink);line-height:1.15;font-weight:800;letter-spacing:-.045em;}
.ud-head {padding:8px 0 2px;}
.ud-head .ud-h1 {margin:.42rem 0;}
.ud-head .ud-lead,.ud-lead {max-width:84ch;color:var(--ink2);font-size:.91rem;line-height:1.65;}
.ud-lead b {font-weight:650;}
.hl {color:var(--brand);font-weight:750;}

/* Identitas dan navigasi sidebar */
section[data-testid="stSidebar"] {background:#fff;border-right:1px solid var(--line);}
section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] {padding-top:.3rem;}
.ud-brand {display:flex;align-items:center;gap:11px;margin:0;}
.ud-brand .logo {display:grid;place-items:center;flex:none;width:39px;height:39px;border-radius:12px;background:var(--brand);color:white;}
.ud-brand .n {font-size:1.05rem;line-height:1.25;letter-spacing:-.045em;color:var(--ink);font-weight:800;}
.ud-brand .s {color:var(--ink2);font-size:.72rem;line-height:1.5;}
.ud-side-lbl {color:var(--ink2);margin:12px 0 4px;}
section[data-testid="stSidebar"] [role="radiogroup"] {width:100%;gap:4px;}
section[data-testid="stSidebar"] [role="radiogroup"] > div {width:100%;}
section[data-testid="stSidebar"] label:has(input[type="radio"]),
section[data-testid="stSidebar"] [data-testid="stRadioOption"] {box-sizing:border-box;width:100%;padding:8px 10px;margin:0;border-radius:8px;cursor:pointer;}
section[data-testid="stSidebar"] label:has(input[type="radio"]):hover {background:#F4F4F6;}
section[data-testid="stSidebar"] label:has(input[type="radio"]:checked),
section[data-testid="stSidebar"] [data-selected="true"][data-testid="stRadioOption"] {background:var(--pale);box-shadow:inset 3px 0 var(--brand);}
section[data-testid="stSidebar"] label:has(input[type="radio"]:focus-visible) {outline:2px solid var(--brand);outline-offset:2px;}
section[data-testid="stSidebar"] label:has(input[type="radio"]) p {font-size:.86rem;color:var(--ink2);line-height:1.4;}
section[data-testid="stSidebar"] label:has(input[type="radio"]:checked) p {color:#9C0F4C;font-weight:750;}
section[data-testid="stSidebar"] [data-testid="stRadioOption"] > div:first-child:not(:has(p)) {position:absolute;opacity:0;width:1px;}
section[data-testid="stSidebar"] [data-testid="stButton"] button {justify-content:flex-start;}
.ud-side-context {display:flex;gap:10px;align-items:center;background:#FAFAFA;border:1px solid var(--line);padding:12px;border-radius:11px;color:var(--ink2);margin-top:8px;}
.ud-side-context small,.ud-side-foot {color:var(--ink2);font-size:.73rem;line-height:1.55;}
.ud-side-context b {display:block;color:var(--ink);font-size:.86rem;}
.ud-side-foot {padding:3px 0 8px;}

.ud-top,.ud-intro-top {display:flex;align-items:center;justify-content:space-between;gap:14px;flex-wrap:wrap;padding:2px 0 12px;border-bottom:1px solid var(--line);}
.ud-top .crumb {display:flex;gap:8px;align-items:center;color:var(--ink2);font-size:.78rem;}
.ud-top .crumb b {color:var(--ink);}
.ud-top .crumb svg {color:var(--brand);}
.ud-top .crumb span {color:var(--muted);}
.ud-chips {display:flex;align-items:center;gap:6px;flex-wrap:wrap;}
.ud-chip {display:inline-flex;align-items:center;gap:6px;padding:4px 9px;border:1px solid var(--line);border-radius:6px;background:#fff;color:var(--ink2);font-size:.72rem;line-height:1.35;font-weight:600;}
.ud-chip svg {color:var(--brand);}
.ud-chip.strong {color:var(--ink);background:#F4F4F6;}
.ud-flow {display:flex;align-items:center;flex-wrap:wrap;gap:9px;}
.ud-flow .s {font-size:.77rem;font-weight:600;display:flex;align-items:center;gap:6px;color:var(--ink2);}
.ud-flow .n {height:20px;width:20px;border-radius:50%;display:grid;place-items:center;background:#F4F4F6;font-size:.68rem;font-weight:750;}
.ud-flow .s.cur {color:#9C0F4C;}
.ud-flow .s.cur .n {background:var(--brand);color:white;}
.ud-flow .s.done .n {background:var(--pale);color:#9C0F4C;}
.ud-flow .ln {width:22px;height:1px;background:var(--line);}

/* Sampul produk */
.ud-cover {display:grid;grid-template-columns:minmax(0,1fr) 31%;position:relative;overflow:hidden;border:1px solid var(--line);border-radius:20px;background:white;isolation:isolate;}
.ud-cover .copy {display:flex;flex-direction:column;align-items:flex-start;justify-content:center;padding:23px clamp(18px,2.2vw,32px);position:relative;z-index:1;}
.ud-kicker {display:flex;gap:8px;align-items:center;color:#9C0F4C;}
.ud-kicker .line {width:22px;height:2px;background:var(--brand);}
.ud-cover h1 {color:var(--ink);font-size:clamp(2.15rem,3.35vw,3.65rem);font-weight:800;line-height:1.08;letter-spacing:-.055em;margin:7px 0 9px;}
.ud-cover h1 em {font-family:'Instrument Serif','Source Serif','Source Serif Pro',Georgia,'Times New Roman',serif;font-weight:400;color:var(--brand);letter-spacing:-.06em;}
.ud-cover .desc {color:var(--ink2);font-size:.89rem;line-height:1.6;max-width:64ch;}
.ud-shot {position:relative;min-height:148px;overflow:hidden;isolation:isolate;clip-path:polygon(11% 0,100% 0,100% 100%,0 100%);
    background:repeating-radial-gradient(circle at 57% 65%,transparent 0 34px,rgba(216,27,96,.12) 34px 35px,transparent 35px 58px),var(--pale);}
.ud-shot img {position:absolute;display:block;max-width:none!important;width:260px;height:auto;left:52%;top:48%;transform:translate(-50%,-47%) rotate(-9deg);mix-blend-mode:multiply;}
.ud-cover.intro .copy {padding-block:32px;}
.ud-cover.intro .ud-shot {min-height:188px;}
.ud-cover.intro .ud-shot img {width:316px;}

/* Kartu untuk angka dan grafik */
div[class*="st-key-card_"] {background:white;border:1px solid var(--line);border-radius:16px;padding:17px 20px 13px;min-width:0;}
.ud-ch {display:flex;align-items:flex-start;justify-content:space-between;gap:10px;}
.ud-ch .t {margin:0;font-weight:750;font-size:1.05rem;letter-spacing:-.03em;line-height:1.35;color:var(--ink);}
.ud-ch .s {font-size:.79rem;color:var(--ink2);line-height:1.55;margin-top:3px;}
.ud-ch .b {border:1px solid var(--line);border-radius:6px;padding:3px 8px;font-size:.68rem;font-weight:700;line-height:1.35;color:var(--ink2);text-align:center;}
.ud-kpis {display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px;}
.ud-kpi {min-width:0;display:flex;flex-direction:column;align-items:stretch;border-radius:14px;border:1px solid var(--line);background:white;padding:14px 16px 13px;}
.ud-kpi.accent {border-color:#F2C1D4;background:var(--pale);}
.ud-kpi .top {display:flex;justify-content:space-between;align-items:center;gap:6px;}
.ud-kpi .lbl {color:var(--ink2);font-size:.78rem;font-weight:650;line-height:1.4;}
.ud-kpi .ic {width:25px;height:25px;display:grid;place-items:center;border-radius:7px;background:#F4F4F6;color:var(--ink2);flex:none;}
.ud-kpi.accent .ic {color:var(--brand);background:white;}
.ud-kpi .val {margin:5px 0 3px;color:var(--ink);font-size:clamp(1.7rem,2.25vw,2.4rem);font-weight:800;letter-spacing:-.055em;line-height:1.16;font-variant-numeric:tabular-nums;overflow-wrap:anywhere;}
.ud-kpi.accent .val {color:#9C0F4C;}
.ud-kpi .val small {font-size:.75rem;font-weight:600;color:var(--ink2);letter-spacing:0;margin-left:.27em;}
.ud-kpi .val .arr {font-size:.7em;color:var(--muted);padding:0 .12em;}
.ud-kpi .note {font-size:.73rem;color:var(--ink2);line-height:1.46;}
.ud-delta {display:inline-block;font-weight:700;color:#9C0F4C;margin-right:4px;}
.ud-donut {width:clamp(115px,11vw,150px);aspect-ratio:1;margin:8px auto 12px;display:grid;place-items:center;border-radius:50%;}
.ud-donut .hole {width:73%;aspect-ratio:1;background:#fff;border-radius:50%;display:grid;place-content:center;text-align:center;}
.ud-donut strong {color:var(--ink);font-size:clamp(1.65rem,2.05vw,2.1rem);letter-spacing:-.06em;line-height:1.05;font-weight:800;}
.ud-donut small {color:var(--ink2);font-size:.7rem;margin-top:4px;}
.ud-cat-note {font-size:.73rem;color:var(--ink2);line-height:1.55;margin:12px 0 1px;padding-top:9px;border-top:1px solid var(--line);}
.ud-cap {display:flex;align-items:baseline;gap:10px;margin:12px 0 1px;}
.ud-cap h2 {color:var(--ink);font-size:1.2rem;font-weight:750;letter-spacing:-.04em;}
.ud-cap > span {color:var(--ink2);font-size:.78rem;font-weight:550;}

.st-key-panel_filter [data-testid="stExpander"] details {border:1px solid var(--line);border-radius:10px;background:white;}
.st-key-panel_filter [data-testid="stExpander"] summary {color:var(--ink2);font-size:.83rem;}
.st-key-panel_filter [data-testid="stExpander"] summary p {font-size:.81rem;font-weight:650;}
.st-key-panel_filter label p {font-size:.78rem;font-weight:650;}
[data-testid="stButtonGroup"] > div:has(> button) {flex-wrap:wrap!important;row-gap:4px;}
[data-testid="stBaseButton-primary"],[data-testid="stButton"] button[kind="primary"] {background:var(--brand)!important;border-color:var(--brand)!important;color:#fff!important;}
[data-testid="stBaseButton-primary"]:hover,[data-testid="stButton"] button[kind="primary"]:hover {background:#9C0F4C!important;}
[data-testid="stBaseButton-pillsActive"],[data-testid="stBaseButton-segmentedControlActive"],
[data-testid="stButtonGroup"] button[aria-pressed="true"] {background:var(--pale)!important;border-color:#F2C1D4!important;color:#9C0F4C!important;}
.stApp :focus-visible {outline-color:var(--brand);}
[data-testid="stButton"] button {border-radius:9px;}
[data-testid="stExpander"] details {border-color:var(--line);background:#fff;}
.st-key-intro_actions {margin-bottom:4px;}
.st-key-chart_trend_controls [data-testid="stButton"] button p {font-size:.8rem;}
.st-key-overview_charts [data-testid="stColumn"] {min-width:0;}
.st-key-overview_charts .st-key-card_tren,.st-key-overview_charts .st-key-card_komposisi {height:100%;}

@media (min-width:780px) and (max-width:1199px) {
    .ud-kpi {padding:12px;}
    .ud-cover h1 {font-size:clamp(1.9rem,3.2vw,2.6rem);}
}
@media (max-width:1050px) {
    .ud-kpis {grid-template-columns:repeat(2,minmax(0,1fr));}
}
@media (max-width:780px) {
    .block-container,[data-testid="stMainBlockContainer"] {padding:3.6rem 1rem 2.4rem;}
    .ud-cover .copy {padding:18px;}
    .ud-cover.intro .copy {padding:21px 18px;}
    .ud-cover .ud-shot img {width:210px;}
    .ud-cover .ud-shot {min-height:135px;}
    .ud-intro-top {gap:10px;}
    .ud-cover h1 {font-size:clamp(1.8rem,5.9vw,2.6rem);}
    .ud-flow {gap:6px;} .ud-flow .ln {width:12px;}
    div[class*="st-key-card_"] {padding:15px;}
    .ud-top {gap:8px;}
}
@media (max-width:520px) {
    .ud-cover {grid-template-columns:minmax(0,1fr) 23%;border-radius:14px;}
    .ud-cover .copy {padding:16px 10px 16px 14px;}
    .ud-cover .ud-shot img {width:180px;left:81%;}
    .ud-cover .desc {font-size:.78rem;line-height:1.45;}
    .ud-kpis {gap:8px;}
    .ud-kpi {border-radius:11px;padding:11px;}
    .ud-kpi .lbl,.ud-kpi .note {font-size:.71rem;}
    .ud-kpi .ic {width:20px;height:20px;}
    .ud-kpi .ic svg {width:14px;height:14px;}
    .ud-kpi .val {font-size:1.6rem;}
    .ud-kicker,.ud-side-lbl {font-size:.61rem;}
    .ud-flow .s {font-size:.71rem;}
    .ud-chip {font-size:.68rem;}
}
@media (max-width:355px) {
    .ud-kpi .ic {display:none;}
    .ud-cover.intro .copy {padding:16px 10px 16px 14px;}
}
@media (prefers-reduced-motion:reduce) {
    .ud * {transition:none!important;}
}
/* ---------- finding & insight ---------- */
.ud-finding{display:flex;gap:16px;align-items:flex-start;background:#fff;border:1px solid var(--line);border-left:4px solid var(--brand);border-radius:14px;padding:16px 20px;margin:2px 0 18px;}
.ud-finding .tag{flex:none;font-size:.66rem;font-weight:800;letter-spacing:.1em;color:var(--brand);background:var(--pale);padding:5px 10px;border-radius:999px;text-transform:uppercase;margin-top:3px;}
.ud-finding .txt{font-size:1.03rem;color:var(--ink);line-height:1.6;font-weight:500;}
@media (max-width:640px){.ud-finding{flex-direction:column;gap:8px;}}
.ud-insight{display:flex;gap:14px;background:var(--pale);border-radius:14px;padding:16px 18px;margin:2px 0 16px;}
.ud-insight .ic{flex:none;width:34px;height:34px;border-radius:10px;background:#fff;color:var(--brand);display:grid;place-items:center;}
.ud-insight .lbl{font-size:.68rem;font-weight:800;letter-spacing:.1em;color:var(--brand);text-transform:uppercase;margin-bottom:4px;}
.ud-insight .ttl{font-weight:700;color:var(--ink);margin-bottom:4px;font-size:.98rem;}
.ud-insight .body{color:var(--ink2);font-size:.92rem;line-height:1.65;}
.ud-insight .body b{color:var(--ink);}

/* ---------- misc components ---------- */
.bdg{display:inline-flex;align-items:center;gap:6px;padding:3px 10px 3px 8px;border-radius:999px;background:#F4F4F6;font-size:.73rem;font-weight:600;color:var(--ink2);white-space:nowrap;}
.bdg i{width:8px;height:8px;border-radius:50%;display:inline-block;}
.ud-quote{background:#FAFAFB;border:1px solid var(--line);border-radius:12px;padding:16px 18px;color:var(--ink);line-height:1.7;font-size:.92rem;}
.ud-quote .meta{margin-top:12px;display:flex;gap:10px;align-items:center;flex-wrap:wrap;font-size:.77rem;color:var(--muted);}
.ud-empty{border:1.5px dashed #E2E2E8;border-radius:12px;padding:26px 18px;text-align:center;color:var(--muted);font-size:.87rem;}
.ud-empty svg{color:#C9C9D1;margin-bottom:6px;}
mark{background:#FBD3E2;color:var(--ink);border-radius:3px;padding:0 2px;}
.ud-split{display:flex;height:14px;border-radius:999px;overflow:hidden;gap:2px;margin:12px 0 14px;}
.ud-split div{height:100%;}
.ud-leg{display:grid;gap:8px;}
.ud-leg .r{display:grid;grid-template-columns:auto 1fr auto auto;gap:10px;align-items:center;font-size:.86rem;color:var(--ink2);}
.ud-leg .r i{width:10px;height:10px;border-radius:3px;display:inline-block;}
.ud-leg .r .n{font-weight:700;color:var(--ink);font-variant-numeric:tabular-nums;text-align:right;}
.ud-leg .r .p{color:var(--muted);font-variant-numeric:tabular-nums;width:52px;text-align:right;}
.ud-big{font-size:clamp(2.3rem,3.6vw,3.1rem);font-weight:800;letter-spacing:-.03em;color:var(--brand);line-height:1;}
.ud-big small{font-size:1rem;color:var(--muted);font-weight:600;letter-spacing:0;margin-left:6px;}
.ud-rank{display:grid;gap:10px;margin-top:6px;}
.ud-rank .r{display:grid;grid-template-columns:64px 1fr 36px;gap:10px;align-items:center;font-size:.84rem;color:var(--ink2);}
.ud-rank .bar{height:8px;border-radius:999px;background:#F4F4F6;overflow:hidden;}
.ud-rank .bar div{height:100%;background:var(--brand);border-radius:999px;}
.ud-rank .n{font-weight:700;color:var(--ink);text-align:right;font-variant-numeric:tabular-nums;}
.ud-gauge{position:relative;height:12px;background:#F4F4F6;border-radius:999px;margin:16px 0 26px;}
.ud-gauge .f{position:absolute;left:0;top:0;bottom:0;background:var(--brand);border-radius:999px;}
.ud-gauge .m{position:absolute;left:50%;top:-5px;bottom:-5px;width:2px;background:var(--ink);}
.ud-gauge .ml{position:absolute;left:50%;top:18px;transform:translateX(-50%);font-size:.7rem;color:var(--muted);white-space:nowrap;}
.ud-cloud{display:flex;flex-wrap:wrap;justify-content:center;align-items:center;gap:2px 14px;padding:12px 4px 10px;line-height:1.12;min-height:330px;}
.ud-cloud span{cursor:default;border-radius:6px;padding:0 3px;letter-spacing:-.01em;}
.ud-cloud span.on{background:var(--pale);outline:1.5px solid var(--brand);}

/* ---------- grids ---------- */
.ud-grid{display:grid;grid-template-columns:repeat(var(--cols,3),minmax(0,1fr));gap:12px;margin-bottom:14px;}
@media (max-width:1000px){.ud-grid{--cols:2!important;}}
@media (max-width:560px){.ud-grid{--cols:1!important;}}
.ud-tile{background:#fff;border:1px solid var(--line);border-radius:16px;padding:18px;min-width:0;}
.ud-tile .k{font-size:.68rem;font-weight:800;letter-spacing:.11em;color:var(--brand);text-transform:uppercase;margin-bottom:8px;display:flex;gap:8px;align-items:center;}
.ud-tile .h{font-weight:700;color:var(--ink);font-size:.98rem;margin-bottom:4px;}
.ud-tile .d{color:var(--muted);font-size:.85rem;line-height:1.6;}
.ud-tile .d b{color:var(--ink2);}
.ud-tile .ic{width:38px;height:38px;border-radius:11px;background:var(--pale);color:var(--brand);display:grid;place-items:center;margin-bottom:12px;}
.ud-pipe{display:grid;grid-template-columns:repeat(6,minmax(0,1fr));gap:10px;margin:8px 0 6px;}
@media (max-width:1100px){.ud-pipe{grid-template-columns:repeat(3,minmax(0,1fr));}}
@media (max-width:560px){.ud-pipe{grid-template-columns:repeat(2,minmax(0,1fr));}}
.ud-pipe .st{background:#FAFAFB;border:1px solid var(--line);border-radius:12px;padding:14px;}
.ud-pipe .no{width:28px;height:28px;border-radius:50%;background:#fff;border:1.5px solid var(--brand);color:var(--brand);font-weight:800;font-size:.74rem;display:grid;place-items:center;margin-bottom:10px;}
.ud-pipe .t{font-weight:700;font-size:.9rem;color:var(--ink);margin-bottom:3px;}
.ud-pipe .d{font-size:.78rem;color:var(--muted);line-height:1.5;}
.ud-pipe .st.res{background:var(--ink);border-color:var(--ink);}
.ud-pipe .st.res .t{color:#fff;} .ud-pipe .st.res .d{color:#C9C9D1;}
.ud-pipe .st.res .no{background:var(--brand);color:#fff;border-color:var(--brand);}
.ud-tags{display:flex;flex-wrap:wrap;gap:6px;margin:10px 0 6px;}
.ud-tags span{font-size:.74rem;font-weight:600;padding:4px 10px;border-radius:999px;background:var(--pale);color:#9C0F4C;}
.ud-tags.gray span{background:#F4F4F6;color:var(--ink2);text-decoration:line-through;text-decoration-color:#C9C9D1;}
.ud-meta{display:grid;grid-template-columns:auto 1fr;gap:8px 16px;font-size:.83rem;margin:4px 0 6px;}
.ud-meta dt{color:var(--muted);} .ud-meta dd{margin:0;color:var(--ink);font-weight:600;}
.ud-hero{padding:6px 0 4px;}
.ud-hero .h{font-size:clamp(2rem,3.5vw,2.9rem);font-weight:800;letter-spacing:-.035em;line-height:1.1;color:var(--ink);margin:.5rem 0 .8rem;}
.ud-hero .h span{color:var(--brand);}
.ud-dark{background:var(--ink);border-radius:18px;padding:24px 26px;margin:4px 0 16px;display:flex;gap:18px;}
.ud-dark .ic{flex:none;width:42px;height:42px;border-radius:12px;background:var(--brand);color:#fff;display:grid;place-items:center;}
.ud-dark .k{font-size:.68rem;font-weight:800;letter-spacing:.12em;color:#F48FB1;text-transform:uppercase;margin-bottom:6px;}
.ud-dark .x{color:#EDEDF2;font-size:1.04rem;line-height:1.7;font-weight:500;}
@media (max-width:640px){.ud-dark{flex-direction:column;}}
.ud-find .v{font-size:clamp(1.7rem,2.4vw,2.2rem);font-weight:800;letter-spacing:-.03em;color:var(--ink);line-height:1.1;margin:4px 0 10px;white-space:nowrap;}
.ud-find .v small{font-size:.9rem;color:var(--muted);font-weight:600;margin:0 4px;}
.ud-find.accent .v{color:var(--brand);}
.ud-find .top{display:flex;justify-content:space-between;align-items:center;}
.ud-find .no{font-size:.72rem;font-weight:800;color:var(--brand);background:var(--pale);border-radius:8px;padding:3px 8px;}
.ud-find .src{font-size:.7rem;color:var(--muted);font-weight:600;}

/* ---------- table ---------- */
.ud-tbl-wrap{overflow-x:auto;border:1px solid var(--line);border-radius:12px;margin:6px 0 4px;}
table.ud-tbl{width:100%;border-collapse:separate;border-spacing:0;font-size:.86rem;min-width:640px;margin:0!important;border:none!important;}
table.ud-tbl th,table.ud-tbl td{border:none!important;}
table.ud-tbl thead th{border-bottom:1px solid var(--line)!important;background:#FAFAFB;color:var(--muted);font-size:.68rem;letter-spacing:.08em;text-transform:uppercase;font-weight:700;padding:11px 14px;border-bottom:1px solid var(--line);text-align:left;white-space:nowrap;}
table.ud-tbl tbody td{border-bottom:1px solid #F3F3F6!important;padding:13px 14px;border-bottom:1px solid #F3F3F6;vertical-align:top;color:#2A2A33;line-height:1.6;}
table.ud-tbl tbody tr:nth-child(even) td{background:#FCFCFD;}
table.ud-tbl tbody tr:hover td{background:#FDF5F8;}
table.ud-tbl tbody tr:last-child td{border-bottom:none!important;}
.ud-tbl-wrap .stMarkdown, .ud-tbl-wrap p{margin:0;}
table.ud-tbl .num{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap;}
table.ud-tbl .dt{white-space:nowrap;color:var(--ink2);font-weight:500;}
table.ud-tbl .best{font-weight:800;color:var(--brand);}
table.ud-tbl td.mdl{font-weight:600;color:var(--ink);}

/* spec strip */
.ud-spec{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));background:#fff;border:1px solid var(--line);border-radius:14px;margin-bottom:12px;}
.ud-spec > div{padding:12px 16px;border-left:1px solid var(--line);min-width:0;}
.ud-spec > div:first-child{border-left:none;}
.ud-spec .k{font-size:.66rem;font-weight:800;letter-spacing:.1em;color:var(--brand);text-transform:uppercase;display:flex;gap:6px;align-items:center;margin-bottom:4px;}
.ud-spec .d{font-size:.82rem;color:var(--ink2);line-height:1.5;}
@media (max-width:1000px){.ud-spec{grid-template-columns:repeat(2,minmax(0,1fr));} .ud-spec > div:nth-child(3){border-left:none;} .ud-spec > div:nth-child(n+3){border-top:1px solid var(--line);}}
.clamp3{display:-webkit-box;-webkit-line-clamp:3;-webkit-box-orient:vertical;overflow:hidden;}
.ud-topic{display:grid;gap:9px;}
.ud-topic .r{display:grid;grid-template-columns:minmax(0,1.3fr) minmax(0,1fr) 44px;gap:10px;align-items:center;font-size:.82rem;color:var(--ink2);}
.ud-topic .r.on{color:var(--brand);font-weight:700;}
.ud-topic .bar{height:8px;border-radius:999px;background:#F4F4F6;overflow:hidden;}
.ud-topic .bar div{height:100%;background:#F2B8CE;border-radius:999px;}
.ud-topic .r.on .bar div{background:var(--brand);}
.ud-topic .n{text-align:right;font-weight:700;color:var(--ink);font-variant-numeric:tabular-nums;}
.ud-cloud.compact{min-height:0;gap:2px 12px;padding:6px 0 10px;}

/* Identitas tim & komponen */
.ud-team {display:grid;grid-template-columns:repeat(var(--cols,3),minmax(0,1fr));gap:12px;}
.ud-member {min-width:0;padding:18px 16px;border:1px solid var(--line);border-radius:14px;background:white;}
.ud-member .av {width:48px;height:48px;display:grid;place-items:center;border-radius:50%;background:var(--pale);color:#9C0F4C;overflow:hidden;font-weight:800;font-size:1.04rem;margin-bottom:12px;}
.ud-member .av img {width:100%;height:100%;object-fit:cover;}
.ud-member .nm {font-size:.96rem;letter-spacing:-.025em;font-weight:750;color:var(--ink);overflow-wrap:anywhere;}
.ud-member .nim,.ud-member .task {color:var(--ink2);font-size:.77rem;line-height:1.55;margin-top:2px;}
.ud-member .role {display:inline-block;margin:7px 0 4px;padding:3px 7px;background:var(--pale);border-radius:5px;color:#9C0F4C;font-size:.71rem;font-weight:700;}
.ud-insight {border:1px solid #F2C1D4;}
.ud-finding {display:block;border-left:3px solid var(--brand);padding:17px 20px;margin:0 0 8px;}
.ud-finding .tag {display:block;border-radius:0;padding:0;margin:0 0 8px;background:none;color:#9C0F4C;}
.ud-finding .txt {font-size:.95rem;line-height:1.65;}
.ud-leg {gap:0;}
.ud-leg .r {padding:7px 0;border-top:1px solid var(--line);}
.ud-leg .r:first-child {border:0;}
.ud-leg .r .p {color:var(--ink2);}
.ud-rank .r {grid-template-columns:75px 1fr 40px;}
.ud-rank .r:not(:first-child) .bar div {background:#F2C1D4;}
.ud-rank .r:first-child .n {color:#9C0F4C;}
.ud-tbl thead th {color:var(--ink2)!important;}
.ud-quote {border-top:2px solid #F2C1D4;}
.ud-spec .d {line-height:1.55;}
.st-key-card_tren [data-testid="stElementContainer"]:has(> [data-testid="stEmpty"]) {display:none;}
@media (max-width:1000px) {.ud-team {grid-template-columns:repeat(2,minmax(0,1fr));}}
@media (max-width:520px) {
    .ud-member {padding:14px;}
    .ud-team {gap:8px;}
    .ud-member .av {width:36px;height:36px;margin-bottom:7px;}
    .ud-ch .t {font-size:.98rem;}
    .ud-tile,.ud-insight {padding:13px;}
    .ud-find .v {white-space:normal;}
}

.ud-cover h1,.ud-h1,.ud-ch h2 {padding:0!important;}
.ud-cover h1 em {font-family:'Instrument Serif','Source Serif','Source Serif Pro',Georgia,'Times New Roman','Source Sans','Source Sans Pro',sans-serif;font-style:normal;font-weight:500;display:inline-block;transform:skewX(-6deg);transform-origin:left bottom;}
.ud-cover,.ud-top,.ud-intro-top {margin-bottom:12px;}
.ud-kpis,.ud-team {margin-bottom:16px;}
.ud-team {margin-top:6px;}
.st-key-overview_charts {margin-bottom:12px;}
.st-key-intro_actions {margin:4px 0 10px;max-width:620px;}
section[data-testid="stSidebar"] [data-testid="stRadioOption"] > div:has([data-testid="stMarkdownContainer"]) > div:first-child:not([data-testid="stMarkdownContainer"]) {display:none;}
[data-testid="stButtonGroup"] [data-selected="true"],[data-testid="stButtonGroup"] [aria-checked="true"] {color:#9C0F4C!important;border-color:#F2C1D4!important;background:var(--pale)!important;}
.st-key-card_komposisi .ud-leg {gap:1px;}
@media (min-width:1100px) {
    .st-key-card_komposisi .ud-donut {width:164px;margin:15px auto 16px;}
    .st-key-card_komposisi .ud-leg .r {padding:10px 0;}
}
@media (max-width:1100px) {
    .st-key-overview_charts [data-testid="stHorizontalBlock"]:has(.st-key-card_komposisi) {flex-direction:column;gap:14px;}
    .st-key-overview_charts [data-testid="stHorizontalBlock"]:has(.st-key-card_komposisi) > [data-testid="stColumn"] {width:100%!important;flex:0 0 auto!important;}
}
@media (max-width:760px) {
    [data-testid="stMain"] [data-testid="stHorizontalBlock"] {flex-direction:column;gap:10px;}
    [data-testid="stMain"] [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {width:100%!important;flex:0 0 auto!important;}
    .st-key-chart_trend_controls [data-testid="stHorizontalBlock"] {flex-direction:row!important;align-items:center;}
    [data-testid="stMain"] .st-key-chart_trend_controls [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {width:auto!important;flex:1 1 0px!important;}
    .st-key-card_tren .ud-ch {margin-bottom:6px;}
    .ud-ch .s {line-height:1.4;}
    .ud-leg .r .p {width:auto;}
}
</style>
""")


# =============================================================================
# HELPER
# =============================================================================
def md(s):
    """Render HTML (baris diratakan agar markdown tidak menganggapnya blok kode)."""
    st.markdown(re.sub(r"\n\s*", " ", s).strip(), unsafe_allow_html=True)


def fnum(x, d=0):
    """Format angka gaya Indonesia: 1.234,5"""
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "–"
    s = f"{x:,.{d}f}"
    return s.replace(",", "X").replace(".", ",").replace("X", ".")


def tgl(ts):
    return f"{ts.day} {BULAN[ts.month - 1]} {ts.year}"


def bulan_label(periods):
    return [f"{BULAN[p.month - 1]} {str(p.year)[2:]}" for p in periods]


def esc(s):
    return html.escape(str(s))


def badge(kat):
    return f'<span class="bdg"><i style="background:{WARNA_KAT[kat]}"></i>{kat}</span>'


def sampul(konteks, judul_html, deskripsi, intro=False):
    kelas = " intro" if intro else ""
    md(
        f'<section class="ud ud-cover{kelas}"><div class="copy"><div class="ud-kicker"><span class="line"></span>'
        f'{esc(konteks)}</div><h1>{judul_html}</h1><p class="desc">{deskripsi}</p></div>'
        f'<div class="ud-shot"><img src="{FOTO_PRODUK}" alt="iPhone 15 Pink, tampak depan dan belakang" '
        f'title="Foto produk · Digimap Indonesia"></div></section>'
    )


def judul(no, eyebrow, title, lead):
    md(
        f'<div class="ud ud-head"><div class="ud-eyebrow">{no} · {eyebrow}</div><h1 class="ud-h1">{title}</h1>'
        f'<div class="ud-lead">{lead}</div></div>'
    )
    if HAL[IDX][4]:
        filter_bar()


def temuan(teks):
    md(f'<div class="ud ud-finding"><div class="tag">Temuan utama</div><div class="txt">{teks}</div></div>')


def insight(body, label="Apa artinya", title=None, ic="bulb"):
    t = f'<div class="ttl">{title}</div>' if title else ""
    md(
        f'<div class="ud ud-insight"><div class="ic">{icon(ic)}</div><div><div class="lbl">{label}</div>{t}'
        f'<div class="body">{body}</div></div></div>'
    )


def kpis(items):
    """items: list of dict(label, value, unit, note, ic, accent)"""
    cards = ""
    for it in items:
        cls = "ud-kpi accent" if it.get("accent") else "ud-kpi"
        unit = f'<small>{it["unit"]}</small>' if it.get("unit") else ""
        cards += (
            f'<div class="{cls}"><div class="top"><div class="lbl">{it["label"]}</div>'
            f'<div class="ic">{icon(it.get("ic", "star"))}</div></div>'
            f'<div class="val">{it["value"]}{unit}</div><div class="note">{it.get("note", "")}</div></div>'
        )
    md(f'<div class="ud ud-kpis">{cards}</div>')


def ch(title, sub="", badge_txt=None):
    b = f'<div class="b">{badge_txt}</div>' if badge_txt else ""
    s = f'<div class="s">{sub}</div>' if sub else ""
    md(f'<div class="ud ud-ch"><div><h2 class="t">{title}</h2>{s}</div>{b}</div>')


@contextmanager
def card(key, title=None, sub="", badge_txt=None):
    c = st.container(key=f"card_{key}")
    with c:
        if title:
            ch(title, sub, badge_txt)
        yield c


def quote(r, kata=None):
    teks = esc(r.Ulasan_Clean)
    if kata:
        teks = re.sub(rf"\b({re.escape(kata)})\b", r"<mark>\1</mark>", teks)
    return (
        f'<div class="ud ud-quote">“{teks}”<div class="meta">{badge(r.Kategori)}'
        f'<span>{tgl(r.Waktu_Ulasan)}</span><span>·</span><span>{fnum(r.Suka)} suka</span><span>·</span>'
        f'<span>{int(r.Panjang)} karakter</span></div></div>'
    )


def kosong_box(teks, ic="mouse"):
    return f'<div class="ud ud-empty">{icon(ic, 26)}<br>{teks}</div>'


def style(fig, h=320, legend=False, hbar=False, top=None):
    fig.update_layout(
        template="plotly_white",
        height=h,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=FONT_PLOT, size=12, color=INK2),
        margin=dict(l=4, r=14, t=top if top is not None else (44 if legend else 14), b=6),
        showlegend=legend,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0,
            traceorder="normal",
            font=dict(size=12, color=INK2),
            itemclick=False,
            itemdoubleclick=False,
        ),
        hoverlabel=dict(bgcolor=INK, bordercolor=INK, font=dict(family=FONT_PLOT, color="#FFFFFF", size=12)),
        bargap=0.3,
        barcornerradius=4,
        dragmode=False,
        separators=",.",
    )
    ax = dict(
        zeroline=False,
        ticks="",
        tickfont=dict(color=MUTED, size=11),
        title_font=dict(color=MUTED, size=12),
        automargin=True,
        fixedrange=True,
    )
    if hbar:
        fig.update_xaxes(showgrid=False, showline=False, **ax)
        fig.update_yaxes(showgrid=False, showline=False, **ax)
    else:
        fig.update_xaxes(showgrid=False, showline=True, linecolor="#E2E2E8", **ax)
        fig.update_yaxes(showgrid=True, gridcolor="#F1F1F4", showline=False, **ax)
    return fig


def show(fig, key=None, **kw):
    return st.plotly_chart(fig, width="stretch", config=PLOT_CFG, key=key, **kw)


def sel_points(key):
    try:
        return ss[key].selection.points or []
    except (KeyError, AttributeError):
        return []


# =============================================================================
# DATA
# =============================================================================
def cari_file_data():
    """Cari file Excel di beberapa lokasi umum (folder data/, folder aplikasi, folder kerja)."""
    base = Path(__file__).parent
    for p in [
        DATA_PATH,
        base / "ShopeeClean_final.xlsx",
        Path.cwd() / "data" / "ShopeeClean_final.xlsx",
        Path.cwd() / "ShopeeClean_final.xlsx",
    ]:
        if p.exists():
            return p
    for folder in {base, base / "data", Path.cwd(), Path.cwd() / "data"}:
        if folder.exists():
            for p in sorted(folder.glob("*.xlsx")):
                if "shopee" in p.name.lower():
                    return p
    return None


@st.cache_data
def load_data(sumber):
    d = pd.read_excel(sumber)
    d["Respon_Penjual"] = d["Respon_Penjual"].str.replace("_x000D_", "", regex=False)
    d["Ada_Teks"] = d["Ulasan_Clean"].notna()
    d["Panjang"] = d["Ulasan_Clean"].str.len()
    d["Suka"] = d["Jumlah_Suka"].fillna(0).astype(int)  # kosong = belum disukai
    d["Tahun"] = d["Waktu_Ulasan"].dt.year
    d["Bulan"] = d["Waktu_Ulasan"].dt.to_period("M")
    for col, nama in ASPEK.items():
        d[f"Isi_{nama}"] = d[col].notna().astype(int)
    d["Jumlah_Aspek"] = d[[f"Isi_{n}" for n in ASPEK.values()]].sum(axis=1)
    d["Kata"] = d["Ulasan_Clean"].fillna("").str.split()
    return d


def kategori(d, ambang):
    return np.where(~d["Ada_Teks"], "Tanpa teks", np.where(d["Panjang"] >= ambang, "Detail", "Singkat"))


_path = cari_file_data()
if _path is not None:
    df_all = load_data(str(_path))
else:
    sampul(
        f"{KELOMPOK} · {MATA_KULIAH}",
        "Unboxing <em>Data</em>",
        "Dashboard analitik ulasan iPhone 15 Pink 128 GB di Shopee.",
        intro=True,
    )
    with card("unggah", "Buka data ulasan", "Pilih berkas Excel hasil pembersihan untuk membuka dashboard."):
        _up = st.file_uploader("Unggah ShopeeClean_final.xlsx", type=["xlsx"])
        st.caption("Untuk memuat otomatis saat aplikasi dibuka, simpan berkas di data/ShopeeClean_final.xlsx.")
    if _up is None:
        st.stop()
    df_all = load_data(_up)

df_all = df_all.copy()
MEDIAN = float(df_all.loc[df_all["Ada_Teks"], "Panjang"].median())
if "ambang" not in ss:
    ss.ambang = int(MEDIAN)
df_all["Kategori"] = kategori(df_all, ss.ambang)
ALL_MONTHS = pd.period_range(df_all["Bulan"].min(), df_all["Bulan"].max(), freq="M")
DMIN, DMAX = df_all["Waktu_Ulasan"].min().date(), df_all["Waktu_Ulasan"].max().date()
TAHUN_OPS = sorted(int(t) for t in df_all["Tahun"].unique())

# =============================================================================
# ALUR APLIKASI:  1) Tim kami  →  2) Kenali data  →  3) Dashboard analisis
# =============================================================================
TAHAP = [("tim", "Tim kami"), ("data", "Kenali data"), ("dashboard", "Dashboard analisis")]
HAL = [
    ("overview", "01", "Overview", ":material/insights:", True),
    ("waktu", "02", "Waktu & Panjang", ":material/schedule:", True),
    ("isi", "03", "Isi Ulasan", ":material/forum:", True),
    ("model", "04", "Model Prediksi", ":material/model_training:", False),
    ("insight", "05", "Insight & Rekomendasi", ":material/lightbulb:", False),
    ("cari", "06", "Cari Ulasan", ":material/manage_search:", True),
]
KEYS = [h[0] for h in HAL]
INFO = {h[0]: h for h in HAL}

ss.setdefault("tahap", "tim")
ss.setdefault("halaman", KEYS[0])
ss.setdefault("f_dari", DMIN)
ss.setdefault("f_sampai", DMAX)
ss.setdefault("f_tahun", TAHUN_OPS)
ss.setdefault("f_kat", URUTAN_KAT)


def ke_tahap(t):
    ss.tahap = t


def go_to(k):
    ss.halaman = k
    ss.tahap = "dashboard"


def _sync_nav():
    ss.halaman = ss._nav


def reset_filter():
    ss.f_dari, ss.f_sampai, ss.f_tahun, ss.f_kat = DMIN, DMAX, TAHUN_OPS, URUTAN_KAT


def _sync(k):
    """Salin nilai widget filter (_f_*) ke state permanen (f_*), agar filter tidak hilang saat pindah halaman."""
    ss[k] = ss["_" + k]


# Sidebar selalu aktif agar pembaca bisa melompat langsung ke bagian mana pun saat presentasi
with st.sidebar:
    md(
        f'<div class="ud ud-brand"><div class="logo">{icon("box", 23)}</div><div><div class="n">Unboxing Data</div>'
        f'<div class="s">{MATA_KULIAH}<br>{KELOMPOK}</div></div></div>'
    )
    md('<div class="ud ud-side-lbl">Pengantar</div>')
    st.button(
        "1 · Tim kami",
        icon=":material/groups:",
        type="primary" if ss.tahap == "tim" else "secondary",
        on_click=ke_tahap,
        args=("tim",),
        width="stretch",
        key="sb_tim",
    )
    st.button(
        "2 · Kenali data",
        icon=":material/dataset:",
        type="primary" if ss.tahap == "data" else "secondary",
        on_click=ke_tahap,
        args=("data",),
        width="stretch",
        key="sb_data",
    )
    st.divider()
    md('<div class="ud ud-side-lbl">3 · Dashboard analisis</div>')
    if ss.tahap == "dashboard":
        ss._nav = ss.halaman
        st.radio(
            "Navigasi",
            KEYS,
            key="_nav",
            on_change=_sync_nav,
            label_visibility="collapsed",
            format_func=lambda k: f"{INFO[k][3]}  {INFO[k][1]} · {INFO[k][2]}",
        )
    else:
        for k in KEYS:
            st.button(
                f"{INFO[k][1]} · {INFO[k][2]}",
                icon=INFO[k][3],
                on_click=go_to,
                args=(k,),
                width="stretch",
                key=f"sb_jump_{k}",
            )
    md(
        f'<div class="ud ud-side-context">{icon("ruler", 19)}<div><small>Ambang kategori Detail</small>'
        f'<b>{ss.ambang} karakter</b></div></div>'
    )
    md('<div class="ud ud-side-foot">Atur ambang di menu 02 · Waktu &amp; Panjang.</div>')

_a, _b = ss.f_dari or DMIN, ss.f_sampai or DMAX
if _a > _b:
    _a, _b = _b, _a
T0, T1 = pd.Timestamp(_a), pd.Timestamp(_b) + pd.Timedelta(days=1)
df = df_all[
    (df_all["Waktu_Ulasan"] >= T0)
    & (df_all["Waktu_Ulasan"] < T1)
    & df_all["Tahun"].isin(ss.f_tahun)
    & df_all["Kategori"].isin(ss.f_kat)
].copy()
dft = df[df["Ada_Teks"]]  # ulasan berteks (terfilter)
IDX = KEYS.index(ss.halaman) if ss.halaman in KEYS else 0


def chip(ic, teks, strong=False):
    return f'<span class="ud-chip{" strong" if strong else ""}">{icon(ic, 14)}{teks}</span>'


def filter_bar():
    """Kontrol filter global yang tetap sinkron antar halaman."""
    for k in ("f_dari", "f_sampai", "f_tahun", "f_kat"):
        ss["_" + k] = ss[k]
    with st.container(key="panel_filter"):
        with st.expander(f"Atur filter  ·  {tgl(T0)} – {tgl(T1 - pd.Timedelta(days=1))}", icon=":material/tune:"):
            a, b = st.columns(2, gap="small")
            a.date_input(
                "Dari tanggal",
                min_value=DMIN,
                max_value=DMAX,
                key="_f_dari",
                format="DD/MM/YYYY",
                on_change=_sync,
                args=("f_dari",),
            )
            b.date_input(
                "Sampai tanggal",
                min_value=DMIN,
                max_value=DMAX,
                key="_f_sampai",
                format="DD/MM/YYYY",
                on_change=_sync,
                args=("f_sampai",),
            )
            c, d = st.columns(2, gap="small")
            c.pills("Tahun", TAHUN_OPS, selection_mode="multi", key="_f_tahun", on_change=_sync, args=("f_tahun",))
            d.pills(
                "Kategori ulasan",
                URUTAN_KAT,
                selection_mode="multi",
                key="_f_kat",
                on_change=_sync,
                args=("f_kat",),
            )
            st.button("Reset filter", icon=":material/restart_alt:", on_click=reset_filter, key="btn_reset")


def topbar():
    _, _, nama, _, filtered = HAL[IDX]
    if filtered:
        semua = (
            sorted(ss.f_tahun) == TAHUN_OPS
            and set(ss.f_kat) == set(URUTAN_KAT)
            and T0.date() == DMIN
            and (T1 - pd.Timedelta(days=1)).date() == DMAX
        )
        chips = chip("filter", "Semua data" if semua else "Filter aktif")
        if not semua:
            chips += chip("message", f"{fnum(len(df))} dari {fnum(len(df_all))} ulasan", strong=True)
    else:
        chips = chip("database", "Seluruh data penelitian")
    md(
        f'<div class="ud ud-top"><div class="crumb">{icon("layers", 16)} Analisis ulasan '
        f'<span>/</span><b>{nama}</b></div><div class="ud-chips">{chips}</div></div>'
    )


def nav_bawah():
    st.write("")
    a, _, b = st.columns([1, 1.2, 1])
    if IDX > 0:
        p = HAL[IDX - 1]
        a.button(
            f"{p[1]} · {p[2]}",
            icon=":material/arrow_back:",
            on_click=go_to,
            args=(p[0],),
            width="stretch",
            key="nav_prev",
        )
    else:
        a.button(
            "Kenali data",
            icon=":material/arrow_back:",
            on_click=ke_tahap,
            args=("data",),
            width="stretch",
            key="nav_prev",
        )
    if IDX < len(HAL) - 1:
        n = HAL[IDX + 1]
        b.button(
            f"{n[1]} · {n[2]}",
            icon=":material/arrow_forward:",
            icon_position="right",
            type="primary",
            on_click=go_to,
            args=(n[0],),
            width="stretch",
            key="nav_next",
        )


def butuh_data():
    if df.empty:
        md(
            kosong_box(
                "Tidak ada ulasan yang cocok. Buka <b>Atur filter</b> untuk memperluas pilihan atau klik <b>Reset filter</b>.",
                "filter",
            )
        )
        nav_bawah()
        st.stop()


# =============================================================================
# PENGANTAR: kepala halaman & penunjuk tahap
# =============================================================================
def kepala_pengantar(aktif):
    idx = [t[0] for t in TAHAP].index(aktif)
    langkah = ""
    for i, (k, nm) in enumerate(TAHAP):
        cls = "cur" if i == idx else ("done" if i < idx else "")
        langkah += (
            f'<div class="s {cls}"><span class="n">{"✓" if i < idx else i + 1}</span><span class="l">{nm}</span></div>'
            + ('<div class="ln"></div>' if i < len(TAHAP) - 1 else "")
        )
    md(
        f'<div class="ud ud-intro-top"><div class="ud-brand" style="margin:0"><div class="logo">{icon("box", 23)}</div>'
        f'<div><div class="n">Unboxing Data</div><div class="s">{KELOMPOK} · {MATA_KULIAH}</div></div></div>'
        f'<div class="ud-flow">{langkah}</div></div>'
    )


def _foto_html(m):
    path = (m.get("foto") or "").strip()
    if path:
        p = Path(path) if Path(path).is_absolute() else Path(__file__).parent / path
        if p.exists():
            mime = "image/png" if p.suffix.lower() == ".png" else "image/jpeg"
            return f'<img src="data:{mime};base64,{base64.b64encode(p.read_bytes()).decode()}" alt="{esc(m["nama"])}">'
    inisial = "".join(w[0] for w in m["nama"].split()[:2]).upper() or "?"
    return esc(inisial)


# =============================================================================
# TAHAP 1 · TIM KAMI
# =============================================================================
def hal_tim():
    kepala_pengantar("tim")
    n = len(df_all)
    sampul(
        f"{KELOMPOK} · {MATA_KULIAH}",
        "Tim di balik <em>Unboxing Data</em>",
        f"Kami menelusuri <b>{fnum(n)} ulasan</b> iPhone 15 Pink 128 GB di Shopee untuk melihat "
        "kapan pembeli menulis, apa yang mereka bahas, dan seberapa baik panjang ulasan dapat diprediksi.",
        intro=True,
    )
    with st.container(key="intro_actions"):
        a, b = st.columns(2, gap="small")
        a.button(
            "Kenali datanya",
            icon=":material/arrow_forward:",
            icon_position="right",
            type="primary",
            on_click=ke_tahap,
            args=("data",),
            width="stretch",
            key="ke_data",
        )
        b.button(
            "Langsung ke Overview",
            icon=":material/insights:",
            on_click=go_to,
            args=("overview",),
            width="stretch",
            key="tim_overview",
        )

    md(f'<div class="ud ud-cap"><h2>Anggota kelompok</h2><span>{len(TIM)} anggota</span></div>')
    kartu = []
    for anggota in TIM:
        nama = anggota["nama"]
        belum_diisi = re.fullmatch(r"Nama Anggota (\d+)", nama)
        if belum_diisi:
            nama = f"Anggota {belum_diisi[1]}"
        avatar = icon("user", 24) if belum_diisi and not anggota.get("foto") else _foto_html(anggota)
        rincian = "".join(
            f'<div class="{cls}">{esc(anggota[k])}</div>'
            for k, cls, bawaan in [
                ("nim", "nim", "NIM anggota"),
                ("peran", "role", "Peran"),
                ("tugas", "task", "Tuliskan kontribusi anggota di sini."),
            ]
            if anggota.get(k) and anggota[k] != bawaan
        )
        kartu.append(f'<div class="ud-member"><div class="av">{avatar}</div><div class="nm">{esc(nama)}</div>{rincian}</div>')
    kol = len(TIM) if len(TIM) <= 4 else int(np.ceil(len(TIM) / 2))
    if kartu:
        md(f'<div class="ud ud-team" style="--cols:{kol}">{"".join(kartu)}</div>')
    proyek = [
        ("phone", "Objek", "Apple iPhone 15 128 GB Pink"),
        ("store", "Platform", "Shopee Indonesia"),
        ("calendar", "Periode ulasan", f"{tgl(df_all['Waktu_Ulasan'].min())} – {tgl(df_all['Waktu_Ulasan'].max())}"),
        ("sliders", "Alat analisis", "R · Python Streamlit"),
    ]
    md(
        '<div class="ud ud-spec">'
        + "".join(f'<div><div class="k">{icon(i, 13)}{k}</div><div class="d">{t}</div></div>' for i, k, t in proyek)
        + "</div>"
    )


# =============================================================================
# TAHAP 2 · KENALI DATA  (seluruh data)
# =============================================================================
KAMUS = [
    ("Waktu_Ulasan", "Tanggal", "Tanggal ulasan ditulis"),
    ("Kinerja_Produk", "Teks", "Isian aspek kinerja produk (opsional)"),
    ("Fitur_Terbaik", "Teks", "Isian aspek fitur terbaik (opsional)"),
    ("Sepadan_Harga", "Teks", "Isian aspek kesepadanan harga (opsional)"),
    ("Jumlah_Suka", "Angka", "Jumlah pengguna yang menyukai ulasan; kosong = 0"),
    ("Ulasan_Clean", "Teks", "Teks ulasan setelah dibersihkan"),
    ("Token_Ulasan", "Teks", "Ulasan dipecah menjadi token kata"),
    ("Respon_Penjual", "Teks", "Balasan penjual terhadap ulasan"),
]


def hal_kenali_data():
    kepala_pengantar("data")
    n, nt = len(df_all), int(df_all["Ada_Teks"].sum())
    left, right = st.columns([1.55, 1], gap="large")
    with left:
        md(
            f'<div class="ud ud-hero" style="margin-top:22px"><div class="ud-eyebrow">Langkah 2 · Kenali data</div>'
            f'<div class="h">{fnum(n)} ulasan pembeli, <span>apa yang mereka pedulikan?</span></div>'
            f'<div class="ud-lead">Kami mengumpulkan ulasan iPhone 15 128GB Pink di Shopee yang ditulis antara '
            f'<b>{tgl(df_all["Waktu_Ulasan"].min())}</b> dan <b>{tgl(df_all["Waktu_Ulasan"].max())}</b>, lalu '
            f'membersihkannya di R. Halaman ini menjelaskan <b>data apa yang dipakai</b> sebelum masuk ke analisis.</div></div>'
        )
        temuan(
            f"<span class='hl'>1.000</span> baris mentah menjadi <span class='hl'>{fnum(n)}</span> baris bersih "
            f"setelah <span class='hl'>{1000 - n}</span> duplikat dihapus; seluruh <span class='hl'>{nt}</span> "
            "ulasan berteks tetap utuh."
        )
    with right:
        md('<div style="height:22px"></div>')
        with card("meta", "Profil data", "Tujuan, objek, sumber, dan metode"):
            md(
                '<div class="ud" style="color:#4A4A55;line-height:1.6;font-size:.86rem;padding:6px 0 10px;'
                'border-bottom:1px solid #ECECF0;margin-bottom:10px"><b style="color:#D81B60">Tujuan:</b> memahami '
                'bagaimana konsumen menilai iPhone 15 Pink di Shopee, dan bagaimana aspek penilaian (kinerja, fitur, '
                'kesepadanan harga) berkaitan dengan karakteristik ulasan yang ditulis.</div>'
            )
            md(
                '<dl class="ud ud-meta"><dt>Produk</dt><dd>Apple iPhone 15 128GB Pink</dd>'
                '<dt>Platform</dt><dd>Shopee Indonesia</dd>'
                '<dt>Sumber</dt><dd>ipb.link/sumber-psd-kel2</dd>'
                '<dt>Pengumpulan</dt><dd>Web scraping · Instant Data Scraper</dd>'
                '<dt>Unit observasi</dt><dd>1 baris = 1 ulasan</dd>'
                '<dt>Pengolahan</dt><dd>Pembersihan &amp; analisis di R</dd></dl>'
            )
    kpis(
        [
            dict(
                label="Ulasan bersih",
                value=fnum(n),
                note=f"dari <b>1.000</b> baris · <b>{1000 - n}</b> duplikat dihapus",
                ic="message",
                accent=True,
            ),
            dict(label="Ulasan berisi teks", value=fnum(nt), note=f"<b>{fnum(nt / n * 100, 1)}%</b> dari seluruh ulasan", ic="text"),
            dict(label="Variabel inti", value='20<span class="arr">→</span>8', note="setelah seleksi variabel", ic="columns"),
            dict(
                label="Median panjang ulasan",
                value=fnum(MEDIAN),
                unit="karakter",
                note="batas ulasan Detail dan Singkat",
                ic="ruler",
            ),
        ]
    )

    t1, t2, t3, t4 = st.tabs(
        [
            ":material/menu_book: Kamus variabel",
            ":material/table_rows: Contoh data",
            ":material/account_tree: Alur pembersihan",
            ":material/rule: Kelengkapan & seleksi",
        ]
    )
    with t1:
        terisi = {v: df_all[v].notna().mean() * 100 for v, _, _ in KAMUS}
        md(
            '<div class="ud ud-tbl-wrap"><table class="ud-tbl"><thead><tr><th>Variabel</th><th>Tipe</th>'
            '<th>Keterangan</th><th class="num">Terisi</th></tr></thead><tbody>'
            + "".join(
                f'<tr><td class="mdl">{v}</td><td><span class="bdg">{t}</span></td><td>{k}</td>'
                f'<td class="num">{fnum(terisi[v], 1)}%</td></tr>'
                for v, t, k in KAMUS
            )
            + "</tbody></table></div>"
        )
    with t2:
        kol = ["Waktu_Ulasan", "Kinerja_Produk", "Fitur_Terbaik", "Sepadan_Harga", "Jumlah_Suka", "Ulasan_Clean"]
        isi = ""
        for r in df_all[kol].head(6).itertuples(index=False):
            sel = []
            for c_, v in zip(kol, r):
                if pd.isna(v):
                    sel.append('<td style="color:#B9B9C3">kosong</td>')
                elif c_ == "Waktu_Ulasan":
                    sel.append(f"<td class='dt'>{tgl(v)}</td>")
                elif c_ == "Jumlah_Suka":
                    sel.append(f"<td class='num'>{fnum(v)}</td>")
                elif c_ == "Ulasan_Clean":
                    sel.append(f"<td style='min-width:300px'><div class='clamp3' title='{esc(v)}'>{esc(v)}</div></td>")
                else:
                    sel.append(f"<td>{esc(v)}</td>")
            isi += "<tr>" + "".join(sel) + "</tr>"
        md(
            '<div class="ud" style="font-size:.82rem;color:#80808C;margin:2px 0 8px">Enam baris pertama data bersih '
            "(Token_Ulasan dan Respon_Penjual tidak ditampilkan). Sel “kosong” berarti pembeli tidak mengisinya.</div>"
        )
        md(
            '<div class="ud ud-tbl-wrap"><table class="ud-tbl"><thead><tr><th>Waktu_Ulasan</th><th>Kinerja_Produk</th>'
            '<th>Fitur_Terbaik</th><th>Sepadan_Harga</th><th class="num">Jumlah_Suka</th><th>Ulasan_Clean</th></tr>'
            f"</thead><tbody>{isi}</tbody></table></div>"
        )
    with t3:
        langkah = [
            ("1", "Scraping", "1.000 ulasan × 20 variabel dari Shopee"),
            ("2", "Pisah aspek", "Label &amp; nilai aspek menjadi 3 kolom: kinerja, fitur, harga"),
            ("3", "Waktu &amp; suka", "Tanggal diseragamkan; “5,7RB” jadi angka; “Membantu?” jadi kosong"),
            ("4", "Bersihkan teks", "Hapus emoji, simbol, spasi berlebih; buat token kata"),
            ("5", "Hapus duplikat", "70 baris ganda dibuang dengan distinct()"),
            ("✓", "Data bersih", f"{n} baris × 8 variabel siap dianalisis"),
        ]
        md(
            '<div class="ud" style="font-size:.82rem;color:#80808C;margin:2px 0 4px">Dikerjakan di R dengan readxl, '
            "dplyr, stringr, dan lubridate</div>"
        )
        md(
            '<div class="ud ud-pipe">'
            + "".join(
                f'<div class="st{" res" if no == "✓" else ""}"><div class="no">{no}</div><div class="t">{t}</div>'
                f'<div class="d">{d}</div></div>'
                for no, t, d in langkah
            )
            + "</div>"
        )
    with t4:
        a, b = st.columns([1.35, 1], gap="medium")
        with a:
            with card(
                "lengkap",
                "Kelengkapan tiap variabel",
                "Persentase baris kosong pada data bersih",
                badge_txt="Sorotan: > 50% kosong",
            ):
                cols = ["Fitur_Terbaik", "Sepadan_Harga", "Jumlah_Suka", "Kinerja_Produk", "Ulasan_Clean", "Waktu_Ulasan"]
                miss = df_all[cols].isna().mean() * 100
                fig = go.Figure(
                    go.Bar(
                        x=miss.values,
                        y=miss.index,
                        orientation="h",
                        cliponaxis=False,
                        marker_color=[BRAND if v > 50 else SOFT for v in miss.values],
                        text=[f"{fnum(v, 1)}%" for v in miss.values],
                        textposition="outside",
                        textfont=dict(color=INK, size=12),
                        hovertemplate="%{y}: %{x:.1f}% kosong<extra></extra>",
                    )
                )
                fig.update_xaxes(range=[0, 112], visible=False)
                fig.update_yaxes(autorange="reversed", tickfont=dict(color=INK2, size=12))
                show(style(fig, 270, hbar=True))
        with b:
            with card("seleksi", "Seleksi variabel", "Metode filtering · uji Chi-Square · kriteria p-value < 0,05"):
                keep = [v for v, _, _ in KAMUS]
                drop = ["URL & foto profil", "Username", "Label aspek 1–3", "Foto & video ulasan", "Durasi video"]
                md(
                    f'<div class="ud" style="padding:6px 0 4px"><div style="display:flex;align-items:baseline;gap:8px">'
                    f'<span class="ud-big" style="font-size:2rem">8</span><b style="color:#1F1F24">dipertahankan</b></div>'
                    f'<div class="ud-tags">{"".join(f"<span>{v}</span>" for v in keep)}</div>'
                    f'<div style="display:flex;align-items:baseline;gap:8px;margin-top:18px">'
                    f'<span class="ud-big" style="font-size:2rem;color:#80808C">12</span><b style="color:#1F1F24">dihapus</b></div>'
                    f'<div class="ud-tags gray">{"".join(f"<span>{esc(v)}</span>" for v in drop)}</div></div>'
                )
    st.write("")
    insight(
        "Aspek fitur dan harga hampir selalu kosong, jadi analisis aspek lebih bertumpu pada aspek kinerja. "
        "Kosong pada <b>Jumlah_Suka</b> berarti ulasan belum disukai siapa pun dan dibaca sebagai 0. "
        "<b>Token_Ulasan</b> identik dengan Ulasan_Clean; <b>Respon_Penjual</b> tidak dimuat di dashboard."
    )

    with card(
        "cara",
        "Sebelum masuk: cara membaca dashboard",
        "Dashboard berisi 6 halaman analisis yang disusun sebagai alur cerita: pola → isi → model → kesimpulan",
    ):
        tiles = [
            ("filter", "Filter", "Persempit data", "Filter tanggal, tahun, dan kategori ada di bagian atas halaman 01, 02, 03, dan 06."),
            ("mouse", "Klik", "Jelajahi grafik", "Klik titik sebar, batang tahun, batang kata, atau topik untuk membaca dan memfilter."),
            ("sliders", "Simulasi", "Uji asumsi", "Geser ambang Detail, putar tren per tahun, dan coba kalkulator model."),
            ("search", "Sumber", "Cek ulasan asli", "Setiap angka dihitung langsung dari data bersih dan bisa ditelusuri di halaman Cari Ulasan."),
        ]
        md(
            '<div class="ud ud-grid" style="--cols:4;margin:8px 0 4px">'
            + "".join(
                f'<div class="ud-tile" style="padding:14px;background:#FAFAFB"><div class="k">{icon(i, 14)}{k}</div>'
                f'<div class="h" style="font-size:.9rem">{h}</div><div class="d" style="font-size:.8rem">{d}</div></div>'
                for i, k, h, d in tiles
            )
            + "</div>"
        )
    st.write("")
    a, _, b = st.columns([1, 1.2, 1])
    a.button("Tim kami", icon=":material/arrow_back:", on_click=ke_tahap, args=("tim",), width="stretch", key="ke_tim")
    b.button(
        "Masuk ke dashboard analisis",
        icon=":material/arrow_forward:",
        icon_position="right",
        type="primary",
        on_click=go_to,
        args=(ss.halaman,),
        width="stretch",
        key="ke_dashboard",
    )


# =============================================================================
# 01 · OVERVIEW  (terfilter)
# =============================================================================
def grafik_tren(d, mode, sorot=None):
    g = (
        d.groupby("Bulan")
        .agg(
            n=("Kategori", "size"),
            det=("Kategori", lambda s: (s == "Detail").sum()),
            teks=("Ada_Teks", "sum"),
        )
        .reindex(ALL_MONTHS, fill_value=0)
    )
    if sorot is not None:
        g.loc[[p for p in g.index if p.year != sorot]] = np.nan
    if mode == "Jumlah":
        y, sfx, ht = g["n"], "", "<b>%{x}</b><br>%{y:.0f} ulasan<extra></extra>"
    else:
        y = g["det"] / g["teks"].replace(0, np.nan) * 100
        sfx, ht = "%", "<b>%{x}</b><br>%{y:.1f}% Detail dari ulasan berteks<extra></extra>"
    x = bulan_label(g.index)
    fig = go.Figure(
        go.Scatter(
            x=x,
            y=y,
            mode="lines+markers",
            line=dict(color=BRAND, width=2.5, shape="linear"),
            marker=dict(size=7, color=BRAND, line=dict(color="#FFFFFF", width=2)),
            fill="tozeroy",
            fillcolor="rgba(216,27,96,.08)",
            hovertemplate=ht,
            connectgaps=False,
        )
    )

    # Anotasi konteks kalender belanja / rilis produk jika bulan tersebut ada di sumbu X
    momen_konteks = {
        "Okt 23": "Rilis resmi ID",
        "Nov 23": "Promo 11.11",
        "Des 23": "Harbolnas 12.12",
        "Nov 24": "Promo 11.11",
        "Des 24": "Harbolnas 12.12",
    }
    for bln_kode, label_momen in momen_konteks.items():
        if bln_kode in x:
            idx_m = x.index(bln_kode)
            fig.add_vline(x=idx_m, line=dict(color="#E2E2E8", width=1, dash="dot"))
            fig.add_annotation(
                x=bln_kode,
                y=0.03,
                yref="paper",
                text=label_momen,
                showarrow=False,
                font=dict(size=10, color=MUTED),
                textangle=-90,
                xshift=-8,
                yanchor="bottom",
            )

    if y.notna().any():
        i = int(np.nanargmax(y.values))
        val = fnum(y.iloc[i], 0 if mode == "Jumlah" else 1)
        fig.add_scatter(
            x=[x[i]],
            y=[y.iloc[i]],
            mode="markers",
            hoverinfo="skip",
            marker=dict(size=14, color="#FFFFFF", line=dict(color=BRAND, width=3)),
        )
        fig.add_annotation(
            x=x[i],
            y=y.iloc[i],
            text=f"<b>Puncak · {x[i]}</b> · {val}{sfx}",
            showarrow=False,
            yshift=22,
            font=dict(color=INK, size=12),
            bgcolor="#FFFFFF",
            bordercolor=LINE,
            borderpad=5,
            borderwidth=1,
        )
    fig.update_yaxes(ticksuffix=sfx, rangemode="tozero")
    fig.update_xaxes(categoryorder="array", categoryarray=x, nticks=12, range=[-0.6, len(x) - 0.4])
    return style(fig, 320, top=34)


def hal_overview():
    sampul(
        "Shopee Indonesia · 128 GB",
        "Ulasan iPhone 15 <em>Pink</em>",
        "Berapa banyak pembeli yang menulis teks, dan kapan ulasan paling ramai?",
    )
    filter_bar()
    butuh_data()
    n, nt = len(df), int(df["Ada_Teks"].sum())
    per_bulan = df.groupby("Bulan").size()
    puncak, npuncak = per_bulan.idxmax(), int(per_bulan.max())
    asp = {nm: int(df[f"Isi_{nm}"].sum()) for nm in ASPEK.values()}
    kpis(
        [
            dict(label="Total ulasan", value=fnum(n), note="dalam pilihan filter", ic="message", accent=True),
            dict(
                label="Menulis teks",
                value=fnum(nt / n * 100, 1),
                unit="%",
                note=f"<b>{fnum(nt)}</b> ulasan berisi teks",
                ic="text",
            ),
            dict(
                label="Median panjang",
                value=fnum(dft["Panjang"].median(), 1) if nt else "–",
                unit="karakter",
                note="dari ulasan berteks",
                ic="ruler",
            ),
            dict(
                label="Isi aspek kinerja",
                value=str(asp["Kinerja"]),
                note=f"Fitur <b>{asp['Fitur']}</b> · Harga <b>{asp['Harga']}</b>",
                ic="star",
            ),
        ]
    )

    with st.container(key="overview_charts"):
        tren, komposisi = st.columns([1.65, 1], gap="medium")
        with tren:
            with card("tren", "Tren ulasan per bulan", "Volume ulasan atau persentase Detail dari ulasan berteks"):
                with st.container(key="chart_trend_controls"):
                    a, b = st.columns([1.1, 1], gap="small", vertical_alignment="center")
                    mode = (
                        a.segmented_control(
                            "Tampilan",
                            ["Jumlah", "% Detail"],
                            default="Jumlah",
                            key="tren_mode",
                            label_visibility="collapsed",
                        )
                        or "Jumlah"
                    )
                    putar = b.button("Putar per tahun", icon=":material/play_arrow:", key="putar_tren")
                ket, slot = st.empty(), st.empty()
                if putar:
                    for th in sorted(df["Tahun"].unique()):
                        ket.markdown(
                            f"<span class='bdg'><i style='background:{BRAND}'></i>Menampilkan {th}</span>",
                            unsafe_allow_html=True,
                        )
                        slot.plotly_chart(grafik_tren(df, mode, th), width="stretch", config=PLOT_CFG, key=f"tren_{th}")
                        time.sleep(1.3)
                ket.empty()
                slot.plotly_chart(grafik_tren(df, mode), width="stretch", config=PLOT_CFG, key="tren_all")
        with komposisi:
            with card("komposisi", "Komposisi ulasan", "Porsi tiap kategori dari seluruh ulasan terpilih"):
                cnt = df["Kategori"].value_counts()
                batas = 0
                ruas, baris = [], []
                for kat in URUTAN_KAT:
                    jumlah = int(cnt.get(kat, 0))
                    warna = WARNA_KAT[kat]
                    ruas.append(f"{warna} {100 * batas / n:.4f}% {100 * (batas + jumlah) / n:.4f}%")
                    batas += jumlah
                    baris.append(
                        f'<div class="r"><i style="background:{warna}"></i><span>{kat}</span>'
                        f'<span class="n">{fnum(jumlah)}</span><span class="p">{fnum(jumlah / n * 100, 1)}%</span></div>'
                    )
                md(
                    f'<div class="ud"><div class="ud-donut" aria-hidden="true" style="background:conic-gradient({", ".join(ruas)})">'
                    f'<div class="hole"><strong>{fnum(n)}</strong><small>ulasan</small></div></div>'
                    f'<div class="ud-leg">{"".join(baris)}</div>'
                    f'<div class="ud-cat-note"><b>Detail</b> ≥ {ss.ambang} karakter. '
                    f"<b>Singkat</b> memiliki teks di bawah ambang itu.</div></div>"
                )

    kiri, kanan = st.columns([1.25, 1], gap="medium")
    with kiri:
        with card("top_bulan", "5 bulan tersibuk", "Urutan berdasarkan jumlah ulasan pada periode terpilih"):
            top5 = per_bulan.sort_values(ascending=False).head(5)
            md(
                '<div class="ud ud-rank" style="padding:6px 0 10px">'
                + "".join(
                    f'<div class="r"><span>{BULAN[p.month - 1]} {p.year}</span><div class="bar"><div style="width:{v / top5.max() * 100:.1f}%"></div></div>'
                    f'<span class="n">{v}</span></div>'
                    for p, v in top5.items()
                )
                + "</div>"
            )
    with kanan:
        temuan(
            f"Dari <span class='hl'>{fnum(n)}</span> ulasan, <span class='hl'>{fnum(nt / n * 100, 1)}%</span> "
            f"menulis teks. Bulan tersibuk adalah <span class='hl'>{BULAN[puncak.month - 1]} {puncak.year}</span> "
            f"dengan <span class='hl'>{npuncak}</span> ulasan."
        )
    insight(
        "Sebagian besar pembeli mau menulis ulasan, jadi teks ulasan cukup kaya untuk dianalisis. Lonjakan "
        "ulasan pada bulan tertentu berkaitan erat dengan periode promo besar (seperti 11.11 dan 12.12), bukan perubahan "
        "produk. Aspek kinerja jauh lebih sering diisi daripada fitur dan harga."
    )


# =============================================================================
# 02 · WAKTU & PANJANG  (terfilter)
# =============================================================================
def tabel_ulasan(d, kata=None, clamp=False):
    rows = ""
    for r in d.itertuples():
        teks = esc(r.Ulasan_Clean)
        if kata:
            for k in kata:
                teks = re.sub(rf"({re.escape(k)})", r"<mark>\1</mark>", teks)
        if clamp:
            teks = f"<div class='clamp3' title='{esc(r.Ulasan_Clean)}'>{teks}</div>"
        rows += (
            f"<tr><td class='dt'>{tgl(r.Waktu_Ulasan)}</td><td style='min-width:320px'>{teks}</td>"
            f"<td>{badge(r.Kategori)}</td><td class='num'>{int(r.Panjang)}</td><td class='num'><b>{fnum(r.Suka)}</b></td></tr>"
        )
    md(
        f"<div class='ud ud-tbl-wrap'><table class='ud-tbl'><thead><tr><th>Tanggal</th><th>Isi ulasan</th>"
        f"<th>Kategori</th><th class='num'>Panjang</th><th class='num'>Suka</th></tr></thead><tbody>{rows}</tbody></table></div>"
    )


def _set_ambang():
    ss.ambang = ss._ambang


def _klik_tahun():
    pts = sel_points("komp_tahun")
    if pts:
        try:
            ss.f_tahun = [int(pts[0]["y"])]
        except (KeyError, ValueError, TypeError):
            pass


def stacked_h(ct, key=None, h=240, on_select=None):
    fig = go.Figure()
    for k in URUTAN_KAT:
        if k in ct:
            fig.add_bar(
                y=ct.index.astype(str),
                x=ct[k],
                name=k,
                orientation="h",
                marker_color=WARNA_KAT[k],
                marker_line=dict(color="#FFFFFF", width=2),
                text=[f"{v:.0f}%" if v >= 7 else "" for v in ct[k]],
                textposition="inside",
                insidetextanchor="middle",
                textfont=dict(color=INK if k == "Tanpa teks" else "#FFFFFF", size=12),
                hovertemplate="<b>%{y}</b> · " + k + ": %{x:.1f}%<extra></extra>",
            )
    fig.update_layout(barmode="stack", barcornerradius=0, bargap=0.35)
    fig.update_yaxes(autorange="reversed", tickfont=dict(color=INK2, size=12))
    fig.update_xaxes(range=[0, 100], visible=False)
    style(fig, h, legend=True, hbar=True)
    fig.update_layout(barcornerradius=0)
    if on_select:
        return show(fig, key=key, on_select=on_select, selection_mode="points")
    return show(fig, key=key)


def hal_waktu():
    judul(
        "02",
        "Waktu & Panjang",
        "Apakah ulasan makin singkat, dan apakah yang panjang lebih disukai?",
        "<b>Apa yang dianalisis:</b> komposisi ulasan Detail, Singkat, dan Tanpa teks dari waktu ke waktu, "
        "serta hubungan panjang ulasan dengan jumlah suka.",
    )

    with card("ambang"):
        a, b = st.columns([1.5, 1], gap="large", vertical_alignment="center")
        with a:
            ch(
                "Ambang ulasan Detail",
                f"Ulasan berteks dengan panjang ≥ ambang disebut <b>Detail</b>, sisanya "
                f"<b>Singkat</b>. Laporan R memakai median data, yaitu <b>{int(MEDIAN)} karakter</b>. Geser untuk "
                "menguji seberapa sensitif hasilnya.",
            )
            if "_ambang" not in ss:
                ss._ambang = ss.ambang
            st.slider("Ambang (karakter)", 20, 300, key="_ambang", on_change=_set_ambang, format="%d karakter")
        if df.empty:
            nd = ns = 0
        else:
            nd, ns = int((dft["Kategori"] == "Detail").sum()), int((dft["Kategori"] == "Singkat").sum())
        with b:
            tot = max(nd + ns, 1)
            md(
                f'<div class="ud" style="padding:6px 0"><div style="display:grid;grid-template-columns:1fr 1fr;gap:14px">'
                f'<div><div style="font-size:.8rem;color:#80808C;font-weight:600">Ulasan Detail</div>'
                f'<div class="ud-big" style="font-size:2.1rem;color:{C_DETAIL}">{nd}</div></div>'
                f'<div><div style="font-size:.8rem;color:#80808C;font-weight:600">Ulasan Singkat</div>'
                f'<div class="ud-big" style="font-size:2.1rem;color:{INK}">{ns}</div></div></div>'
                f'<div class="ud-split" style="margin:12px 0 4px"><div style="width:{nd / tot * 100:.1f}%;background:{C_DETAIL}"></div>'
                f'<div style="width:{ns / tot * 100:.1f}%;background:{C_SINGKAT}"></div></div>'
                f'<div style="font-size:.76rem;color:#80808C">{fnum(nd / tot * 100, 1)}% Detail · {fnum(ns / tot * 100, 1)}% Singkat</div></div>'
            )
    butuh_data()

    pdet = nd / max(nd + ns, 1) * 100
    m = dft[dft["Jumlah_Suka"].notna()]
    rho = spearmanr(m["Panjang"], m["Jumlah_Suka"]).statistic if len(m) > 2 else np.nan
    kuat = ("lemah" if abs(rho) < 0.3 else "sedang" if abs(rho) < 0.5 else "kuat") if not np.isnan(rho) else "–"
    arah = "positif" if rho > 0 else "negatif"
    temuan(
        f"Pada ambang <span class='hl'>{ss.ambang}</span> karakter, <span class='hl'>{fnum(pdet, 1)}%</span> "
        f"ulasan berteks tergolong Detail. Terlepas dari ambang, panjang ulasan dan jumlah suka berkorelasi "
        f"<span class='hl'>{arah} {kuat}</span> (ρ = <span class='hl'>{fnum(rho, 2)}</span>)."
    )

    a, b = st.columns([1.7, 1], gap="medium")
    with a:
        with card("bulanan", "Ulasan per bulan menurut kategori", "Kolom bertumpuk · arahkan kursor untuk detail"):
            ct = pd.crosstab(df["Bulan"], df["Kategori"]).reindex(ALL_MONTHS, fill_value=0)
            x = bulan_label(ct.index)
            fig = go.Figure()
            for k in URUTAN_KAT:
                if k in ct:
                    fig.add_bar(
                        x=x,
                        y=ct[k],
                        name=k,
                        marker_color=WARNA_KAT[k],
                        marker_line=dict(color="#FFFFFF", width=1),
                        hovertemplate="<b>%{x}</b> · " + k + ": %{y}<extra></extra>",
                    )
            fig.update_layout(barmode="stack", bargap=0.25)
            fig.update_xaxes(categoryorder="array", categoryarray=x, nticks=8, range=[-0.7, len(x) - 0.3])
            show(style(fig, 310, legend=True))
    with b:
        with card("per_tahun", "Komposisi per tahun", "Klik batang tahun untuk memfilter dashboard ke tahun itu"):
            ct = pd.crosstab(df["Tahun"], df["Kategori"], normalize="index") * 100
            stacked_h(ct, key="komp_tahun", h=310, on_select=_klik_tahun)
    st.write("")

    a, b = st.columns([1.75, 1], gap="medium")
    with a:
        with card("sebar"):
            h1, h2 = st.columns([3, 1.1], vertical_alignment="center")
            with h1:
                ch(
                    "Panjang ulasan vs jumlah suka",
                    "Setiap titik = satu ulasan. Makin ke <b>kanan</b> makin panjang, makin ke <b>atas</b> makin banyak "
                    "disukai. <b>Klik titik</b> untuk membaca ulasannya. Titik banyak menumpuk di bawah? Aktifkan "
                    "<b>Skala log</b>.",
                )
            log = h2.toggle(
                "Skala log",
                key="sebar_log",
                help="Skala log meregangkan nilai suka yang kecil (1–100) agar titik-titiknya tidak menumpuk di bawah.",
            )
            fig = go.Figure()
            for k in ["Singkat", "Detail"]:
                s = m[m["Kategori"] == k]
                fig.add_scatter(
                    x=s["Panjang"],
                    y=s["Jumlah_Suka"],
                    mode="markers",
                    name=k,
                    marker=dict(color=WARNA_KAT[k], size=9, opacity=0.8, line=dict(color="#FFFFFF", width=1.5)),
                    customdata=s.index,
                    hovertemplate="<b>%{x} karakter</b> · %{y:,.0f} suka<br><i>klik untuk membaca</i><extra>"
                    + k
                    + "</extra>",
                )
            if ss.ambang <= 720:
                fig.add_vline(x=ss.ambang, line=dict(color=INK, width=1, dash="dot"))
                fig.add_annotation(
                    x=ss.ambang,
                    y=1,
                    yref="paper",
                    text=f"batas Detail ({ss.ambang} karakter)",
                    showarrow=False,
                    xanchor="left",
                    xshift=4,
                    font=dict(size=11, color=MUTED),
                )
            if log:
                fig.update_yaxes(
                    type="log",
                    title="jumlah suka (skala log)",
                    tickvals=[1, 10, 100, 1000, 10000],
                    ticktext=["1", "10", "100", "1.000", "10.000"],
                )
            else:
                fig.update_yaxes(title="jumlah suka", rangemode="tozero", tickformat=",d")
            fig.update_xaxes(title="panjang ulasan (karakter)", rangemode="tozero")
            fig.update_layout(hovermode="closest")
            ev = show(style(fig, 380, legend=True), key="scatter_suka", on_select="rerun", selection_mode="points")
    with b:
        with card("baca", "Ulasan terpilih", "Klik titik pada grafik di samping"):
            pts = (ev or {}).get("selection", {}).get("points", []) if ev else []
            if pts and "customdata" in pts[0]:
                cd = pts[0]["customdata"]
                cd = cd[0] if isinstance(cd, (list, tuple)) else cd
                md(quote(df_all.loc[int(cd)]))
            else:
                md(kosong_box("Belum ada titik yang dipilih.<br>Klik salah satu titik untuk membaca ulasan aslinya."))
            md(
                f'<div class="ud" style="margin:14px 0 6px;padding-top:12px;border-top:1px solid #ECECF0">'
                f'<div style="font-size:.8rem;color:#80808C;font-weight:600">Korelasi Spearman</div>'
                f'<div class="ud-big" style="font-size:2.1rem">ρ = {fnum(rho, 2)}</div>'
                f'<div style="font-size:.8rem;color:#80808C;margin-top:4px">{arah} {kuat} · n = <b style="color:#4A4A55">{len(m)}</b> ulasan</div>'
                f'<div style="font-size:.76rem;color:#80808C;margin-top:8px;line-height:1.5">Dihitung dari panjang asli '
                f'(karakter) dan jumlah suka, jadi <b style="color:#4A4A55">tidak berubah saat ambang digeser</b>. '
                f"Nilainya berubah bila filter tanggal, tahun, atau kategori diubah.</div></div>"
            )

    insight(
        "Ulasan yang lebih panjang cenderung mendapat lebih banyak suka. Namun ulasan dengan suka tertinggi "
        "kebanyakan berasal dari awal rilis, sehingga lama tayang ikut berperan. <b>Korelasi ini bukan "
        "sebab-akibat.</b>",
        title=f"Korelasi Spearman ρ = {fnum(rho, 2)} (n = {len(m)})",
    )

    with card(
        "top_suka",
        "Ulasan paling banyak disukai",
        "Perhatikan tanggalnya: sebagian besar dari masa awal rilis · teks lengkap ada di halaman Cari Ulasan",
        badge_txt="Top 6",
    ):
        tabel_ulasan(dft.sort_values("Suka", ascending=False).head(6), clamp=True)


# =============================================================================
# 03 · ISI ULASAN  (terfilter)
# =============================================================================
def hitung_kata(series_kata):
    return Counter(w for ws in series_kata for w in ws if w not in STOPWORDS and len(w) > 1)


TOPIK = {
    "semua": ("Semua topik", ":material/apps:", []),
    "kirim": (
        "Pengiriman & Kemasan",
        ":material/local_shipping:",
        "pengiriman pengirimannya kirim dikirim sampai sampe nyampe datang tiba diterima mendarat paket "
        "paketnya packing packingnya packaging kemasan bubble wrap kardus dus kurir ekspedisi cepat cepet "
        "aman selamat rapi rapih lama telat".split(),
    ),
    "kualitas": (
        "Kualitas & Keaslian",
        ":material/verified:",
        "ori original asli ibox garansi resmi segel mulus lecet penyok cacat rusak baru berfungsi normal "
        "kualitas kamera baterai batre warna warnanya pink cantik bagus imei layar".split(),
    ),
    "puas": (
        "Kepuasan & Kepercayaan",
        ":material/favorite:",
        "puas mantap mantul suka senang seneng terimakasih makasih thanks thank amanah terpercaya recommended "
        "alhamdulillah semoga awet seller toko admin ramah respon fast ragu takut kecewa".split(),
    ),
    "harga": (
        "Harga & Promo",
        ":material/sell:",
        "harga murah diskon promo cashback voucher worth sepadan payday mahal potongan gratis ongkir".split(),
    ),
}


def awan_html(freq, kata_on, n=36):
    """Awan kata ringkas: kata diurutkan dari yang paling sering, ukuran = frekuensi."""
    items = freq.most_common(n)
    if not items:
        return ""
    mx, mn = np.sqrt(items[0][1]), np.sqrt(items[-1][1])
    spans = []
    for i, (w, c) in enumerate(items):
        t = (np.sqrt(c) - mn) / (mx - mn + 1e-9)
        size = 0.8 + t * 1.25
        color = C_DETAIL if i < 3 else (BRAND if i < 12 else "#E77BA5")
        cls = ' class="on"' if w == kata_on else ""
        spans.append(
            f'<span{cls} title="{esc(w)}: {c} kali" style="font-size:{size:.2f}rem;color:{color};'
            f'font-weight:{800 if i < 12 else 600}">{esc(w)}</span>'
        )
    return f'<div class="ud ud-cloud compact">{"".join(spans)}</div>'


def _sync_topik():
    ss.topik = ss._topik or "semua"


def _pilih_pill():
    v = ss.get("pill_kata")
    if v:
        ss.kata_lacak = v
        ss.input_kata = ""


def _ketik_kata():
    v = (ss.get("input_kata") or "").strip().lower()
    if v:
        ss.kata_lacak = v


def _klik_kata():
    pts = sel_points("bar_kata")
    if pts and pts[0].get("y"):
        ss.kata_lacak = str(pts[0]["y"])
        ss.input_kata = ""


def hal_isi():
    judul(
        "03",
        "Isi Ulasan",
        "Apa yang paling sering dibicarakan pembeli?",
        "<b>Apa yang dianalisis:</b> frekuensi kata setelah stopwords dibuang, topik yang dibahas, tren kata "
        "tertentu, dan aspek penilaian yang diisi pembeli.",
    )
    butuh_data()
    if dft.empty:
        md(kosong_box("Filter saat ini tidak menyisakan ulasan berteks.<br>Tambahkan kategori Detail atau Singkat.", "filter"))
        nav_bawah()
        st.stop()
    ss.setdefault("kata_lacak", "aman")
    ss.setdefault("topik", "semua")
    ss.setdefault("input_kata", "")

    freq_all = hitung_kata(dft["Kata"])
    top_all = freq_all.most_common(1)[0]
    temuan(
        f"Kata yang paling sering muncul adalah “<span class='hl'>{top_all[0]}</span>” "
        f"(<span class='hl'>{top_all[1]}</span> kali). Pembeli lebih menyoroti pengiriman, kondisi barang, "
        "dan keaslian daripada fitur teknis."
    )

    # ---------- filter topik ----------
    ss._topik = ss.topik
    st.pills(
        "Filter topik · berlaku untuk analisis kata di bawah",
        list(TOPIK),
        key="_topik",
        on_change=_sync_topik,
        format_func=lambda k: f"{TOPIK[k][1]} {TOPIK[k][0]}",
    )
    topik = ss.topik
    nama_t, _, kw = TOPIK[topik]
    if topik == "semua":
        sub = dft
        freq = freq_all
    else:
        kws = set(kw)
        sub = dft[dft["Kata"].apply(lambda ws: bool(kws.intersection(ws)))]
        freq = Counter(w for ws in sub["Kata"] for w in ws if w in kws)
    top = freq.most_common(12)
    if not top:
        md(kosong_box("Tidak ada ulasan dengan topik ini pada filter saat ini.", "search"))
        return
    kata_top = [w for w, _ in top]
    if ss.get("_topik_prev") != topik:
        ss._topik_prev = topik
        if topik != "semua" or ss.kata_lacak not in kata_top:
            ss.kata_lacak = kata_top[0]
    kata = ss.kata_lacak
    ada = dft["Kata"].apply(lambda ws: kata in ws)
    k = int(ada.sum())

    # ---------- bar chart + panel kata ----------
    a, b = st.columns([1.3, 1], gap="medium")
    with a:
        judul_bar = "12 kata paling sering muncul" if topik == "semua" else f"12 kata kunci teratas · {nama_t}"
        with card(
            "top15",
            judul_bar,
            "Klik batang grafik atau tag di samping untuk melihat ulasan dengan kata itu",
            badge_txt=f"{len(sub)} dari {len(dft)} ulasan",
        ):
            w, v = zip(*top)
            warna = [BRAND if x == kata else SOFT for x in w] if kata in w else [BRAND] * len(w)
            fig = go.Figure(
                go.Bar(
                    x=v,
                    y=w,
                    orientation="h",
                    text=v,
                    textposition="outside",
                    cliponaxis=False,
                    textfont=dict(color=INK, size=11),
                    marker_color=warna,
                    hovertemplate="<b>%{y}</b>: %{x} kali<br><i>klik untuk melihat ulasan</i><extra></extra>",
                )
            )
            fig.update_yaxes(autorange="reversed", tickfont=dict(color=INK2, size=12))
            fig.update_xaxes(range=[0, max(v) * 1.15], visible=False)
            style(fig, 372, hbar=True)
            fig.update_layout(bargap=0.22)
            show(fig, key="bar_kata", on_select=_klik_kata, selection_mode="points")
    with b:
        with card("kata"):
            md(
                f'<div class="ud" style="display:flex;justify-content:space-between;align-items:flex-end;gap:10px;padding:2px 0 8px">'
                f'<div><div style="font-size:.78rem;color:#80808C;font-weight:600">Kata terpilih</div>'
                f'<div style="font-size:1.5rem;font-weight:800;color:#1F1F24;line-height:1.2">“{esc(kata)}”</div></div>'
                f'<div style="text-align:right"><div class="ud-big" style="font-size:1.9rem">{fnum(k / len(dft) * 100, 1)}%</div>'
                f'<div style="font-size:.76rem;color:#80808C">{k} dari {len(dft)} ulasan berteks</div></div></div>'
            )
            ss.pill_kata = kata if kata in kata_top else None
            st.pills("Tag kata", kata_top, key="pill_kata", on_change=_pilih_pill, label_visibility="collapsed")
            st.text_input(
                "Cari kata lain",
                key="input_kata",
                on_change=_ketik_kata,
                label_visibility="collapsed",
                placeholder="Cari kata lain, lalu Enter…",
                icon=":material/search:",
            )
            if k:
                c1, c2 = st.columns([2.2, 1], vertical_alignment="center")
                c1.markdown(
                    "<div class='ud' style='font-size:.8rem;font-weight:700;color:#4A4A55'>Contoh ulasan</div>",
                    unsafe_allow_html=True,
                )
                acak = c2.button("Acak", icon=":material/shuffle:", width="stretch", key="acak_ulasan")
                if acak or ss.get("_kata") != kata or ss.get("_contoh") not in dft[ada].index:
                    ss._kata = kata
                    ss._contoh = int(np.random.choice(dft[ada].index))
                md(quote(df_all.loc[ss._contoh], kata))
            else:
                md(kosong_box("Kata ini tidak muncul pada ulasan yang terfilter.", "search"))
    st.write("")

    # ---------- tren kata + cakupan topik ----------
    a, b = st.columns([1.7, 1], gap="medium")
    with a:
        with card("lacak", f"Tren “{esc(kata)}” per bulan", "Persentase ulasan berteks yang memuat kata tersebut"):
            g = dft.assign(ada=ada).groupby("Bulan")["ada"].mean().reindex(ALL_MONTHS) * 100
            x = bulan_label(g.index)
            fig = go.Figure(
                go.Scatter(
                    x=x,
                    y=g.fillna(0),
                    mode="lines+markers",
                    line=dict(color=BRAND, width=2.5),
                    marker=dict(size=6, color=BRAND, line=dict(color="#FFFFFF", width=1.5)),
                    fill="tozeroy",
                    fillcolor="rgba(216,27,96,.07)",
                    hovertemplate="<b>%{x}</b><br>%{y:.1f}% ulasan memuat “" + esc(kata) + "”<extra></extra>",
                )
            )
            fig.update_yaxes(ticksuffix="%", rangemode="tozero")
            fig.update_xaxes(categoryorder="array", categoryarray=x, nticks=8, range=[-0.6, len(x) - 0.4])
            show(style(fig, 250))
    with b:
        with card("cakupan", "Topik yang dibahas", "% ulasan berteks yang memuat ≥1 kata kunci topik"):
            rows = ""
            for key_t, (nm, _, kws_t) in TOPIK.items():
                if key_t == "semua":
                    continue
                s_kw = set(kws_t)
                p = dft["Kata"].apply(lambda ws: bool(s_kw.intersection(ws))).mean() * 100
                on = " on" if key_t == topik else ""
                rows += (
                    f'<div class="r{on}"><span>{nm}</span><div class="bar"><div style="width:{p:.1f}%"></div></div>'
                    f'<span class="n">{fnum(p, 0)}%</span></div>'
                )
            md(
                f'<div class="ud ud-topic" style="padding:8px 0 6px">{rows}</div>'
                f'<div class="ud" style="font-size:.74rem;color:#80808C;line-height:1.5;padding-bottom:8px">Satu ulasan bisa '
                f"membahas lebih dari satu topik. Topik ditentukan dari daftar kata kunci (lihat di bawah).</div>"
            )
    with st.expander("Awan kata & daftar kata kunci topik", icon=":material/cloud:"):
        c1, c2 = st.columns([1.3, 1], gap="large")
        with c1:
            md(
                '<div class="ud" style="font-size:.8rem;color:#80808C;font-weight:600">Awan kata '
                f'({"semua topik" if topik == "semua" else nama_t}) · ukuran = frekuensi</div>'
            )
            md(awan_html(freq, kata))
        with c2:
            md(
                '<div class="ud" style="font-size:.84rem;color:#4A4A55;line-height:1.65">'
                + "".join(
                    f'<p style="margin:0 0 8px"><b style="color:#1F1F24">{nm}:</b> {", ".join(kws_t)}</p>'
                    for key_t, (nm, _, kws_t) in TOPIK.items()
                    if key_t != "semua"
                )
                + "</div>"
            )

    insight(
        "Gunakan filter topik dan pelacak kata untuk melihat apakah topik tertentu, misalnya keaslian "
        "(“ibox”, “original”) atau kondisi barang (“lecet”, “mulus”), makin sering atau makin jarang dibahas.",
        label="Kata yang dilacak",
        ic="search",
        title=f"“{esc(kata)}” muncul di {k} dari {len(dft)} ulasan berteks ({fnum(k / len(dft) * 100, 1)}%).",
    )

    # ---------- aspek: tiga grafik dalam satu baris ----------
    isi = df["Jumlah_Aspek"] > 0

    def _p(mask, num):
        return (num[mask].mean() * 100) if mask.any() else np.nan

    v = [
        _p(isi, df["Ada_Teks"]),
        _p(isi & df["Ada_Teks"], df["Kategori"] == "Detail"),
        _p(~isi, df["Ada_Teks"]),
        _p(~isi & df["Ada_Teks"], df["Kategori"] == "Detail"),
    ]
    a, b, c = st.columns(3, gap="medium")
    with a:
        with card("aspek", "Aspek yang diisi", "Jumlah ulasan yang mengisi tiap aspek"):
            asp = pd.Series({nm: int(df[f"Isi_{nm}"].sum()) for nm in ASPEK.values()}).sort_values(ascending=False)
            fig = go.Figure(
                go.Bar(
                    x=asp.values,
                    y=asp.index,
                    orientation="h",
                    cliponaxis=False,
                    marker_color=BRAND,
                    textfont=dict(color=INK, size=12),
                    text=[f"<b>{v_}</b> ({fnum(v_ / len(df) * 100, 1)}%)" for v_ in asp.values],
                    textposition="outside",
                    hovertemplate="%{y}: %{x} ulasan<extra></extra>",
                )
            )
            fig.update_yaxes(autorange="reversed", tickfont=dict(color=INK2, size=12))
            fig.update_xaxes(range=[0, max(asp.max(), 1) * 1.6], visible=False)
            show(style(fig, 260, hbar=True))
    with b:
        with card("per_aspek", "Kategori menurut jumlah aspek", "Komposisi 100% per kelompok"):
            grp = df["Jumlah_Aspek"].map({0: "0 aspek", 1: "1 aspek"}).fillna("2–3 aspek")
            ct = pd.crosstab(grp, df["Kategori"], normalize="index") * 100
            stacked_h(ct, key="komp_aspek", h=260)
    with c:
        with card("pengisi", "Pengisi aspek vs bukan", "% menulis teks dan % Detail (dari berteks)"):
            xcat = ["Menulis teks", "Detail"]
            fig = go.Figure()
            for nama, vals, col in [("Mengisi ≥1 aspek", [v[0], v[1]], BRAND), ("Tidak mengisi", [v[2], v[3]], NEUTRAL)]:
                fig.add_bar(
                    x=xcat,
                    y=vals,
                    name=nama,
                    marker_color=col,
                    cliponaxis=False,
                    text=[f"{fnum(x_, 1)}%" for x_ in vals],
                    textposition="outside",
                    textfont=dict(color=INK, size=11),
                    hovertemplate="%{x} · " + nama + ": %{y:.1f}%<extra></extra>",
                )
            fig.update_layout(barmode="group", bargroupgap=0.08, bargap=0.3)
            fig.update_yaxes(range=[0, 100], ticksuffix="%")
            show(style(fig, 260, legend=True))
    insight(
        f"Pengisi aspek menulis teks <b>{fnum(v[0], 1)}%</b> vs <b>{fnum(v[2], 1)}%</b> pada yang tidak "
        f"mengisi. Di antara yang berteks, porsi Detail-nya <b>{fnum(v[1], 1)}%</b> vs <b>{fnum(v[3], 1)}%</b>. "
        "Mengisi aspek jauh lebih berkaitan dengan <b>mau menulis atau tidak</b> daripada dengan "
        "<b>seberapa panjang</b> tulisannya."
    )


# =============================================================================
# 04 · MODEL PREDIKSI  (seluruh data, ambang = median)
# =============================================================================
FITUR = ["Isi_Kinerja", "Isi_Fitur", "Isi_Harga", "Th_2024", "Th_2025", "Th_2026"]
NAMA_FITUR = [
    "Isi aspek kinerja",
    "Isi aspek fitur",
    "Isi aspek harga",
    "Tahun 2024 (vs 2023)",
    "Tahun 2025 (vs 2023)",
    "Tahun 2026 (vs 2023)",
]


@st.cache_resource
def latih_model():
    d = df_all[df_all["Ada_Teks"]].copy()
    d["y"] = (d["Panjang"] >= MEDIAN).astype(int)  # 1 = Detail
    for th in (2024, 2025, 2026):
        d[f"Th_{th}"] = (d["Tahun"] == th).astype(int)
    X, y = d[FITUR].astype(float), d["y"]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, stratify=y, random_state=SEED)

    logit = sm.Logit(ytr, sm.add_constant(Xtr)).fit(disp=0)
    p_lr = logit.predict(sm.add_constant(Xte, has_constant="add"))
    pred_lr = (p_lr >= 0.5).astype(int)

    tree = DecisionTreeClassifier(max_depth=3, random_state=SEED).fit(Xtr, ytr)
    pred_dt = tree.predict(Xte)

    def skor(pred):
        return dict(
            Akurasi=accuracy_score(yte, pred) * 100,
            Presisi=precision_score(yte, pred, zero_division=0) * 100,
            Recall=recall_score(yte, pred) * 100,
            F1=f1_score(yte, pred) * 100,
        )

    logit_full = sm.Logit(y, sm.add_constant(X)).fit(disp=0)
    ci = logit_full.conf_int()
    orr = pd.DataFrame(
        {"OR": np.exp(logit_full.params), "lo": np.exp(ci[0]), "hi": np.exp(ci[1]), "p": logit_full.pvalues}
    ).drop("const")
    return dict(
        logit=logit_full,
        orr=orr,
        n_tr=len(ytr),
        n_te=len(yte),
        mayoritas=max(yte.mean(), 1 - yte.mean()) * 100,
        skor_lr=skor(pred_lr),
        skor_dt=skor(pred_dt),
        cm_lr=confusion_matrix(yte, pred_lr, labels=[1, 0]),
        cm_dt=confusion_matrix(yte, pred_dt, labels=[1, 0]),
    )


def plot_cm(cm, judul_cm, key):
    with card(key, f"Confusion matrix · {judul_cm}", "Data uji · diagonal = tebakan benar (% dari baris aktual)"):
        fig = go.Figure(
            go.Heatmap(
                z=cm,
                x=["Ditebak Detail", "Ditebak Singkat"],
                y=["Aktual Detail", "Aktual Singkat"],
                colorscale=[[0, "#FCE7EF"], [1, "#C2185B"]],
                showscale=False,
                xgap=6,
                ygap=6,
                hovertemplate="%{y} · %{x}: <b>%{z}</b> ulasan<extra></extra>",
            )
        )
        mid = (cm.max() + cm.min()) / 2
        row_sums = cm.sum(axis=1)
        for i, row in enumerate(cm):
            for j, val in enumerate(row):
                pct = (val / row_sums[i] * 100) if row_sums[i] > 0 else 0
                status = "Benar" if i == j else "Salah"
                fig.add_annotation(
                    x=j,
                    y=i,
                    text=f"<b>{val}</b> ({fnum(pct, 0)}%)<br><span style='font-size:11px;opacity:.85'>{status}</span>",
                    showarrow=False,
                    font=dict(size=18, color="#FFFFFF" if val > mid else INK),
                )
        fig.update_yaxes(autorange="reversed", tickfont=dict(color=INK2, size=12))
        fig.update_xaxes(side="top", tickfont=dict(color=INK2, size=12))
        style(fig, 270, hbar=True, top=30)
        show(fig)


def hal_model():
    judul(
        "04",
        "Model Prediksi",
        "Bisakah panjang ulasan diprediksi?",
        "<b>Apa yang dianalisis:</b> klasifikasi ulasan berteks menjadi Detail atau Singkat berdasarkan aspek "
        "yang diisi dan tahun ulasan. Model dilatih sekali dengan ambang = median data dan tidak terpengaruh filter.",
    )
    M = latih_model()
    s, sd = M["skor_lr"], M["skor_dt"]
    gap = s["Akurasi"] - M["mayoritas"]
    temuan(
        f"Regresi logistik mencapai akurasi <span class='hl'>{fnum(s['Akurasi'], 1)}%</span>, hanya unggul "
        f"<span class='hl'>+{fnum(gap, 1)} poin</span> di atas tebakan mayoritas (<span class='hl'>{fnum(M['mayoritas'], 1)}%</span>). "
        "Ini adalah <b>temuan negatif yang bermakna</b>: aspek dan tahun bukan penentu kuat panjang ulasan."
    )
    spec = [
        ("target", "Target", f"<b>Detail vs Singkat</b> · {M['n_tr']} data latih, {M['n_te']} data uji (70/30, stratified)"),
        ("layers", "Fitur", "Isi aspek kinerja, fitur, harga, dan tahun ulasan (2023 sebagai acuan)"),
        ("branch", "Metode", "Regresi logistik (utama) dan decision tree kedalaman 3 (pembanding)"),
        ("alert", "Tidak dipakai", "Panjang dan kata ulasan, karena target dibuat dari panjang teks (mencegah data leakage)"),
    ]
    md(
        '<div class="ud ud-spec">'
        + "".join(f'<div><div class="k">{icon(i, 13)}{k}</div><div class="d">{t}</div></div>' for i, k, t in spec)
        + "</div>"
    )
    kpis(
        [
            dict(
                label="Akurasi",
                value=fnum(s["Akurasi"], 1),
                unit="%",
                ic="target",
                accent=True,
                note=f'<span class="ud-delta">+{fnum(gap, 1)} poin</span>vs tebakan mayoritas <b>{fnum(M["mayoritas"], 1)}%</b>',
            ),
            dict(label="Presisi", value=fnum(s["Presisi"], 1), unit="%", note="tebakan Detail yang benar", ic="check"),
            dict(label="Recall", value=fnum(s["Recall"], 1), unit="%", note="ulasan Detail yang tertangkap", ic="search"),
            dict(label="F1-score", value=fnum(s["F1"], 1), unit="%", note="keseimbangan presisi &amp; recall", ic="sliders"),
        ]
    )

    a, b = st.columns([1.5, 1], gap="medium")
    with a:
        with card(
            "or",
            "Pengaruh tiap fitur (odds ratio)",
            "Titik = odds ratio · garis = selang kepercayaan 95% · garis putus = 1 (tidak berpengaruh) · "
            "titik kosong = tidak signifikan",
        ):
            o = M["orr"].copy()
            o.index = NAMA_FITUR
            fig = go.Figure()
            for nm, r in o.iterrows():
                sig = r.p < 0.05
                fig.add_scatter(
                    x=[r.lo, r.hi],
                    y=[nm, nm],
                    mode="lines",
                    line=dict(color=SOFT, width=4),
                    hoverinfo="skip",
                    showlegend=False,
                )
                fig.add_scatter(
                    x=[r.OR],
                    y=[nm],
                    mode="markers",
                    showlegend=False,
                    marker=dict(size=13, color=BRAND if sig else "#FFFFFF", line=dict(color=BRAND, width=2.5)),
                    hovertemplate=f"<b>{nm}</b><br>OR = {fnum(r.OR, 2)}<br>95% CI {fnum(r.lo, 2)}–{fnum(r.hi, 2)}"
                    f"<br>p = {fnum(r.p, 3)}<extra></extra>",
                )
            fig.add_vline(x=1, line=dict(color=INK2, width=1, dash="dash"))
            lo_ax, hi_ax = min(o["lo"].min(), 0.25) * 0.85, max(o["hi"].max(), 8) * 1.15
            fig.update_xaxes(
                type="log",
                range=[np.log10(lo_ax), np.log10(hi_ax)],
                tickvals=[0.25, 0.5, 1, 2, 4, 8],
                ticktext=["0,25", "0,5", "1", "2", "4", "8"],
                showgrid=True,
                gridcolor="#F1F1F4",
            )
            fig.update_yaxes(autorange="reversed", showgrid=False, tickfont=dict(color=INK2, size=12))
            show(style(fig, 330))
            k = o.iloc[0]
            md(
                f'<div class="ud" style="font-size:.82rem;color:#80808C;padding:0 0 8px">Odds ratio isi aspek kinerja = '
                f'<b style="color:{BRAND}">{fnum(k.OR, 2)}</b> (95% CI {fnum(k.lo, 2)}–{fnum(k.hi, 2)}, p = {fnum(k.p, 3)}): '
                f'<b style="color:#1F1F24">{"signifikan" if k.p < .05 else "tidak signifikan"}</b> pada α = 0,05.</div>'
            )
    with b:
        with card("sim", "Simulasi prediksi", "Pilih karakteristik pembeli untuk melihat peluang ulasan Detail"):
            t1 = st.toggle("Mengisi aspek kinerja", key="sim_k")
            t2 = st.toggle("Mengisi aspek fitur terbaik", key="sim_f")
            t3 = st.toggle("Mengisi aspek sepadan harga", key="sim_h")
            th = st.segmented_control("Tahun ulasan", [2023, 2024, 2025, 2026], default=2025, key="sim_th") or 2025
            x = pd.DataFrame(
                [[1, int(t1), int(t2), int(t3), int(th == 2024), int(th == 2025), int(th == 2026)]],
                columns=["const"] + FITUR,
            )
            p = float(M["logit"].predict(x)[0]) * 100
            tebak = "Detail" if p >= 50 else "Singkat"
            md(
                f'<div class="ud" style="padding:10px 0 4px"><div style="font-size:.8rem;color:#80808C;font-weight:600">'
                f'Peluang tergolong Detail</div><div class="ud-big" style="font-size:3rem">{fnum(p, 1)}%</div>'
                f'<div class="ud-gauge"><div class="f" style="width:{p:.1f}%"></div><div class="m"></div>'
                f'<div class="ml">batas 50%</div></div>'
                f'<div style="font-size:.86rem;color:#4A4A55">Model menebak: {badge(tebak)}</div></div>'
            )

    a, b = st.columns(2, gap="medium")
    with a:
        plot_cm(M["cm_lr"], "regresi logistik", "cm_lr")
    with b:
        plot_cm(M["cm_dt"], "decision tree", "cm_dt")
    st.write("")

    with card("banding", "Perbandingan model", "Persen, pada data uji · nilai terbaik per kolom ditandai"):
        best = {m: max(s[m], sd[m]) for m in s}
        rows = ""
        for nama, sk in [("Regresi logistik", s), ("Decision tree", sd)]:
            cells = "".join(f'<td class="num{" best" if sk[m] == best[m] else ""}">{fnum(sk[m], 1)}</td>' for m in s)
            rows += f'<tr><td class="mdl">{nama}</td>{cells}</tr>'
        md(
            '<div class="ud ud-tbl-wrap" style="margin-bottom:10px"><table class="ud-tbl" style="min-width:480px">'
            '<thead><tr><th>Model</th><th class="num">Akurasi</th><th class="num">Presisi</th><th class="num">Recall</th>'
            f'<th class="num">F1</th></tr></thead><tbody>{rows}</tbody></table></div>'
        )
    st.write("")
    insight(
        "Kedua model hanya sedikit lebih baik daripada menebak kelas terbanyak, dan selang kepercayaan odds ratio "
        "semua fitur memotong 1. Artinya, mengisi aspek atau tahun ulasan tidak cukup untuk menebak apakah "
        "seseorang akan menulis ulasan panjang. Faktor lain, seperti isi pengalaman subjektif pembeli atau adanya "
        "kendala pengiriman, kemungkinan jauh lebih menentukan.",
        title="Mengapa akurasi rendah di sini tetap informatif?",
    )


# =============================================================================
# 05 · INSIGHT & REKOMENDASI  (seluruh data)
# =============================================================================
def hal_insight():
    judul(
        "05",
        "Insight & Rekomendasi",
        "Enam temuan utama dan apa yang perlu dilakukan",
        "Rangkuman dari seluruh analisis, disusun dari temuan ke tindakan.",
    )
    d = df_all.copy()
    d["Kategori"] = kategori(d, MEDIAN)
    n, nt = len(d), int(d["Ada_Teks"].sum())
    kata, jml = hitung_kata(d.loc[d["Ada_Teks"], "Kata"]).most_common(1)[0]
    asp = {nm: int(d[f"Isi_{nm}"].sum()) for nm in ASPEK.values()}
    dt = d[d["Ada_Teks"]]
    pdet = dt.groupby("Tahun")["Kategori"].apply(lambda s: (s == "Detail").mean() * 100)
    isi = d["Jumlah_Aspek"] > 0
    M = latih_model()
    find = [
        (
            f"{fnum(nt / n * 100, 1)}%",
            "Mayoritas mau bercerita",
            f"{nt} dari {n} pembeli menulis ulasan teks, bukan sekadar memberi penilaian.",
            True,
            "01",
        ),
        (
            f"“{kata}”",
            "Rasa aman nomor satu",
            f"Kata terbanyak ({jml}×), disusul “alhamdulillah” dan “beli”: pembeli menyoroti pengiriman, kondisi "
            "barang, dan keaslian.",
            False,
            "03",
        ),
        (
            f"{asp['Kinerja']}<small>vs</small>{asp['Harga']}",
            "Kinerja paling dinilai",
            f"Aspek harga ({asp['Harga']}) dan fitur ({asp['Fitur']}) jarang diisi pembeli.",
            False,
            "01",
        ),
        (
            f"{fnum(pdet.iloc[0], 1)}%<small>→</small>{fnum(pdet.iloc[-1], 1)}%",
            f"Ulasan Detail makin jarang ({pdet.index[0]} → {pdet.index[-1]})",
            f"Persentase dihitung dari ulasan berteks. Pembeli awal ({pdet.index[0]}) menulis lebih panjang; ulasan "
            "populer juga berasal dari masa awal rilis.",
            False,
            "01–02",
        ),
        (
            f"{fnum(d.loc[isi, 'Ada_Teks'].mean() * 100, 1)}%<small>vs</small>{fnum(d.loc[~isi, 'Ada_Teks'].mean() * 100, 1)}%",
            "Pengisi aspek lebih rajin menulis",
            "Pembeli yang mengisi aspek jauh lebih sering menulis teks; soal panjang tulisan, bedanya jauh lebih kecil.",
            False,
            "03",
        ),
        (
            f"{fnum(M['skor_lr']['Akurasi'], 1)}%",
            "Panjang ulasan sulit ditebak",
            f"Akurasi model hanya sedikit di atas tebakan mayoritas ({fnum(M['mayoritas'], 1)}%): aspek dan tahun bukan "
            "penentu panjang ulasan.",
            False,
            "04",
        ),
    ]
    md(
        '<div class="ud ud-grid" style="--cols:3">'
        + "".join(
            f'<div class="ud-tile ud-find{" accent" if acc else ""}"><div class="top"><span class="no">{i + 1:02d}</span>'
            f'<span class="src">Halaman {src}</span></div><div class="v" style="margin-top:12px">{v}</div>'
            f'<div class="h">{j}</div><div class="d">{t}</div></div>'
            for i, (v, j, t, acc, src) in enumerate(find)
        )
        + "</div>"
    )

    md(
        f'<div class="ud ud-dark"><div class="ic">{icon("check", 22)}</div><div><div class="k">Kesimpulan</div>'
        '<div class="x">Pembeli iPhone 15 Pink di Shopee lebih peduli pada <b>pengalaman membeli</b> (pengiriman aman, '
        'barang mulus, original iBox) daripada spesifikasi. Pembeli yang mengisi aspek penilaian lebih sering menulis '
        'ulasan, dan ulasan yang lebih panjang cenderung lebih banyak disukai. Namun panjang ulasan itu sendiri '
        '<b>hampir tidak bisa ditebak</b> dari aspek yang diisi atau tahun ulasan.</div></div></div>'
    )

    md('<div class="ud ud-eyebrow" style="margin:10px 0 10px">Rekomendasi</div>')
    rek = [
        (
            "store",
            "Untuk penjual",
            [
                "Tonjolkan packaging aman dan jaminan original iBox di deskripsi produk.",
                "Ajak pembeli mengisi aspek penilaian: mereka yang mengisi lebih sering menulis ulasan.",
            ],
        ),
        (
            "user",
            "Untuk calon pembeli",
            [
                "Ulasan dengan suka tertinggi umumnya ulasan lama; baca juga ulasan terbaru.",
                "Gunakan halaman Cari Ulasan untuk mengecek kata “ibox” atau “segel”.",
            ],
        ),
        (
            "search",
            "Untuk analisis lanjutan",
            [
                "Scrape ulang dengan rating bintang agar kepuasan bisa diukur langsung.",
                "Tambahkan analisis sentimen dan fitur teks untuk model yang lebih kuat.",
            ],
        ),
    ]
    md(
        '<div class="ud ud-grid" style="--cols:3">'
        + "".join(
            f'<div class="ud-tile"><div class="ic">{icon(i, 19)}</div><div class="h">{j}</div>'
            f'<ul style="margin:6px 0 0;padding-left:18px;color:#4A4A55;font-size:.87rem;line-height:1.65">'
            f'{"".join(f"<li>{x}</li>" for x in items)}</ul></div>'
            for i, j, items in rek
        )
        + "</div>"
    )

    insight(
        "Data tidak memuat rating bintang; jumlah suka dipengaruhi lama ulasan tayang; fitur model terbatas pada "
        "pengisian aspek dan tahun; ambang Detail (median) adalah pilihan analis, bukan batas baku.",
        label="Keterbatasan",
        ic="alert",
    )
    with st.expander("Definisi istilah", icon=":material/menu_book:"):
        defs = [
            ("Ulasan Detail", f"Ulasan berteks dengan panjang ≥ ambang (default median = {int(MEDIAN)} karakter)."),
            ("Ulasan Singkat", "Ulasan berteks dengan panjang &lt; ambang."),
            ("Tanpa teks", "Pembeli hanya memberi penilaian tanpa menulis ulasan."),
            ("Aspek", "Isian opsional Shopee: kinerja produk, fitur terbaik, sepadan harga."),
            ("Korelasi Spearman (ρ)", "Ukuran kekuatan hubungan monoton dua variabel (−1 sampai 1)."),
            ("Odds ratio", "Kelipatan peluang (odds) ulasan Detail bila fitur bernilai 1; 1 berarti tidak berpengaruh."),
            ("Tebakan mayoritas", "Akurasi bila model selalu menebak kelas terbanyak."),
        ]
        md(
            '<div class="ud ud-tbl-wrap"><table class="ud-tbl"><thead><tr><th>Istilah</th><th>Definisi</th></tr></thead>'
            "<tbody>"
            + "".join(f'<tr><td class="mdl" style="white-space:nowrap">{a}</td><td>{b}</td></tr>' for a, b in defs)
            + "</tbody></table></div>"
        )


# =============================================================================
# 06 · CARI ULASAN  (terfilter)
# =============================================================================
PRESET_CARI = {
    "Keaslian (ibox, ori, segel)": "ibox, ori, original, segel, garansi",
    "Kondisi Paket (mulus, penyok, lecet)": "mulus, penyok, lecet, bubble, kardus",
    "Baterai & Layar": "baterai, batre, layar, kamera",
    "Keluhan & Kendala": "kecewa, rusak, lama, telat, cacat",
}


def _reset_hal():
    ss.hal_cari = 1


def _pilih_preset_cari():
    p = ss.get("preset_cari")
    if p and p in PRESET_CARI:
        ss.q_cari = PRESET_CARI[p]
    else:
        ss.q_cari = ""
    ss.hal_cari = 1


def hal_cari():
    judul(
        "06",
        "Lampiran",
        "Cari ulasan asli",
        "Telusuri teks ulasan berdasarkan kata kunci. Filter tanggal, tahun, dan kategori di bagian atas tetap berlaku.",
    )
    butuh_data()
    with card("cari"):
        st.pills(
            "Cek cepat topik populer:",
            list(PRESET_CARI.keys()),
            key="preset_cari",
            on_change=_pilih_preset_cari,
        )
        a, b, c = st.columns([2.4, 1.2, 0.8], vertical_alignment="bottom")
        q = a.text_input(
            "Kata kunci",
            placeholder="ibox, garansi, lecet…  (pisahkan dengan koma)",
            icon=":material/search:",
            key="q_cari",
            on_change=_reset_hal,
        )
        urut = b.selectbox(
            "Urutkan",
            ["Suka terbanyak", "Terbaru", "Terlama", "Terpanjang", "Terpendek"],
            key="urut_cari",
            on_change=_reset_hal,
        )
        per = c.selectbox("Baris", [10, 20, 50], key="per_cari", on_change=_reset_hal)
        d = dft
        kws = [k.strip().lower() for k in q.split(",") if k.strip()]
        if kws:
            d = d[d["Ulasan_Clean"].apply(lambda s: any(k in s for k in kws))]
        kol, asc = {
            "Suka terbanyak": ("Suka", False),
            "Terbaru": ("Waktu_Ulasan", False),
            "Terlama": ("Waktu_Ulasan", True),
            "Terpanjang": ("Panjang", False),
            "Terpendek": ("Panjang", True),
        }[urut]
        d = d.sort_values(kol, ascending=asc)
        n_hal = max(1, int(np.ceil(len(d) / per)))
        if ss.get("hal_cari", 1) > n_hal:
            ss.hal_cari = 1
        cnt = Counter(d["Kategori"])
        pecah = "".join(
            f'<span class="bdg"><i style="background:{WARNA_KAT[k]}"></i>{k} · {cnt.get(k, 0)}</span>'
            for k in ["Detail", "Singkat"]
        )
        md(
            f'<div class="ud" style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;margin:6px 0 4px">'
            f'<div style="font-size:.92rem;color:#4A4A55"><b class="hl" style="font-size:1.05rem">{len(d)}</b> ulasan cocok</div>'
            f'<div class="ud-chips">{pecah}</div></div>'
        )
        if d.empty:
            md(kosong_box("Tidak ada ulasan yang memuat kata kunci tersebut.", "search"))
        else:
            hal = ss.get("hal_cari", 1)
            mulai = (hal - 1) * per
            tabel_ulasan(d.iloc[mulai : mulai + per], kws)
            p1, p2, p3 = st.columns([2.2, 0.9, 1.1], vertical_alignment="center")
            p1.caption(
                f"Menampilkan {mulai + 1}–{min(mulai + per, len(d))} dari {len(d)} ulasan · "
                f"halaman {hal} dari {n_hal}"
            )
            p2.number_input("Halaman", 1, n_hal, step=1, key="hal_cari", label_visibility="collapsed")
            p3.download_button(
                "Unduh CSV",
                d[["Waktu_Ulasan", "Ulasan_Clean", "Kategori", "Panjang", "Suka"]].to_csv(index=False),
                "hasil_cari_ulasan.csv",
                "text/csv",
                icon=":material/download:",
                width="stretch",
            )


# =============================================================================
# RENDER
# =============================================================================
if ss.tahap == "tim":
    hal_tim()
elif ss.tahap == "data":
    hal_kenali_data()
else:
    topbar()
    {
        "overview": hal_overview,
        "waktu": hal_waktu,
        "isi": hal_isi,
        "model": hal_model,
        "insight": hal_insight,
        "cari": hal_cari,
    }[HAL[IDX][0]]()
    nav_bawah()
