"""
Unboxing Data – Dashboard Analitik Ulasan iPhone 15 128GB Pink (Shopee)
Kelompok 2 · Pengantar Sains Data

Jalankan:  streamlit run streamlit_app.py
"""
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

st.set_page_config(page_title="Unboxing Data · Dashboard Ulasan", page_icon="📱", layout="wide",
                   initial_sidebar_state="expanded")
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
FONT_PLOT = "Plus Jakarta Sans, Inter, Segoe UI, Arial, sans-serif"
PLOT_CFG = {"displayModeBar": False, "responsive": True}

DATA_PATH = Path(__file__).parent / "data" / "ShopeeClean_final.xlsx"
ASPEK = {"Kinerja_Produk": "Kinerja", "Fitur_Terbaik": "Fitur", "Sepadan_Harga": "Harga"}
BULAN = ["Jan", "Feb", "Mar", "Apr", "Mei", "Jun", "Jul", "Agu", "Sep", "Okt", "Nov", "Des"]
SEED = 42  # seed pembagian data latih/uji

# =============================================================================
# DATA KELOMPOK — EDIT DI SINI
# Isi nama, NIM, peran, dan kontribusi tiap anggota. Tambah/hapus baris sesuai jumlah anggota.
# "foto" opsional: simpan foto di repo (mis. foto/budi.jpg) lalu tulis path-nya; kosongkan ("") untuk inisial.
# =============================================================================
KELOMPOK = "Kelompok 2"
MATA_KULIAH = "Pengantar Sains Data"
TIM = [
    dict(nama="Nama Anggota 1", nim="NIM anggota", peran="Peran", tugas="Tuliskan kontribusi anggota di sini.", foto=""),
    dict(nama="Nama Anggota 2", nim="NIM anggota", peran="Peran", tugas="Tuliskan kontribusi anggota di sini.", foto=""),
    dict(nama="Nama Anggota 3", nim="NIM anggota", peran="Peran", tugas="Tuliskan kontribusi anggota di sini.", foto=""),
    dict(nama="Nama Anggota 4", nim="NIM anggota", peran="Peran", tugas="Tuliskan kontribusi anggota di sini.", foto=""),
    dict(nama="Nama Anggota 5", nim="NIM anggota", peran="Peran", tugas="Tuliskan kontribusi anggota di sini.", foto=""),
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


def icon(name, size=18):
    return (f'<svg width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
            f'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">{ICONS[name]}</svg>')


# =============================================================================
# CSS
# =============================================================================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');
:root{--brand:#D81B60;--ink:#1F1F24;--ink2:#4A4A55;--muted:#80808C;--line:#ECECF0;--pale:#FDF0F5;
      --font:'Plus Jakarta Sans',Inter,system-ui,-apple-system,'Segoe UI',sans-serif;}
.stApp{background:#FAFAFA;}
[data-testid="stMainMenu"],[data-testid="stAppDeployButton"],footer,[data-testid="stDecoration"]{display:none!important;}
header[data-testid="stHeader"]{background:transparent;}
.block-container,[data-testid="stMainBlockContainer"]{padding:1.4rem 2.2rem 3rem;max-width:1380px;}
@media (max-width:640px){.block-container,[data-testid="stMainBlockContainer"]{padding:3.2rem 1rem 2rem;}}

/* ---------- sidebar ---------- */
section[data-testid="stSidebar"]{border-right:1px solid var(--line);}
section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"]{padding-top:.6rem;}
.ud-brand{display:flex;gap:12px;align-items:center;margin:0 0 18px;}
.ud-brand .logo{width:40px;height:40px;border-radius:12px;background:var(--brand);color:#fff;display:grid;place-items:center;flex:none;}
.ud-brand .n{font-weight:800;font-size:1.08rem;color:var(--ink);letter-spacing:-.01em;line-height:1.2;}
.ud-brand .s{font-size:.74rem;color:var(--muted);line-height:1.35;}
.ud-side-lbl{font-size:.68rem;font-weight:800;letter-spacing:.12em;color:#A4A4AE;text-transform:uppercase;margin:6px 0 6px 2px;}
section[data-testid="stSidebar"] [role="radiogroup"]{gap:2px;width:100%;}
section[data-testid="stSidebar"] [role="radiogroup"] > div{width:100%;}
section[data-testid="stSidebar"] [data-testid="stRadioOption"]{width:100%;margin:0;padding:9px 12px;border-radius:10px;transition:background .15s;}
section[data-testid="stSidebar"] [data-testid="stRadioOption"] > div > div:first-child{display:none;}
section[data-testid="stSidebar"] [data-testid="stRadioOption"] p{font-size:.88rem;font-weight:500;color:var(--ink2);}
section[data-testid="stSidebar"] [data-testid="stRadioOption"] p span[role="img"]{margin-right:6px;color:#9A9AA6;font-size:1.15rem;}
section[data-testid="stSidebar"] [data-testid="stRadioOption"]:hover{background:#F6F6F8;}
section[data-testid="stSidebar"] [data-testid="stRadioOption"][data-selected="true"]{background:var(--pale);}
section[data-testid="stSidebar"] [data-testid="stRadioOption"][data-selected="true"] p,
section[data-testid="stSidebar"] [data-testid="stRadioOption"][data-selected="true"] p span[role="img"]{color:var(--brand);font-weight:700;}
section[data-testid="stSidebar"] [data-testid="stDateInput"] input{font-size:.82rem;padding-left:10px;padding-right:4px;}
.ud-side-foot{font-size:.74rem;color:#A4A4AE;margin-top:8px;line-height:1.5;}

/* ---------- typography ---------- */
.ud, .ud *{font-family:var(--font);}
.ud-eyebrow{font-size:.72rem;font-weight:800;letter-spacing:.12em;text-transform:uppercase;color:var(--brand);}
.ud-h1{font-size:clamp(1.55rem,2.3vw,2.1rem);font-weight:800;letter-spacing:-.025em;color:var(--ink);line-height:1.2;margin:.35rem 0 .45rem;}
.ud-lead{color:var(--muted);font-size:.96rem;max-width:900px;line-height:1.65;}
.ud-head{margin-bottom:16px;}
.ud-lead b{color:var(--ink2);font-weight:600;}
.hl{color:var(--brand);font-weight:700;}

/* ---------- topbar ---------- */
.ud-top{display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:10px;}
.ud-top .crumb{font-size:.82rem;color:var(--muted);}
.ud-top .crumb b{color:var(--ink);font-weight:700;}
.ud-top .crumb span{margin:0 6px;color:#C9C9D1;}
.ud-chips{display:flex;gap:6px;flex-wrap:wrap;}
.ud-chip{display:inline-flex;align-items:center;gap:6px;background:#fff;border:1px solid var(--line);border-radius:999px;padding:5px 11px;font-size:.75rem;color:var(--ink2);font-weight:600;white-space:nowrap;}
.ud-chip svg{color:var(--brand);}
.ud-chip.strong{background:var(--ink);border-color:var(--ink);color:#fff;}
.ud-chip.strong svg{color:#F48FB1;}
.ud-steps{display:grid;grid-template-columns:repeat(8,1fr);gap:6px;margin:12px 0 22px;}
.ud-steps div{height:4px;border-radius:4px;background:#E7E7EC;}
.ud-steps div.done{background:#F2B8CE;}
.ud-steps div.cur{background:var(--brand);}

/* ---------- cards ---------- */
div[class*="st-key-card_"]{background:#fff;border:1px solid var(--line);border-radius:16px;padding:18px 20px 12px;box-shadow:0 1px 2px rgba(20,20,30,.03);}
.ud-ch{display:flex;justify-content:space-between;align-items:flex-start;gap:12px;margin-bottom:2px;}
.ud-ch .t{font-size:1.02rem;font-weight:700;color:var(--ink);letter-spacing:-.01em;}
.ud-ch .s{font-size:.8rem;color:var(--muted);margin-top:2px;line-height:1.5;}
.ud-ch .b{flex:none;font-size:.72rem;font-weight:700;color:var(--ink2);background:#F4F4F6;border-radius:999px;padding:4px 10px;white-space:nowrap;}

/* ---------- KPI ---------- */
.ud-kpis{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px;margin:0 0 14px;}
@media (max-width:1000px){.ud-kpis{grid-template-columns:repeat(2,minmax(0,1fr));}}
@media (max-width:520px){.ud-kpis{grid-template-columns:1fr;}}
.ud-kpi{background:#fff;border:1px solid var(--line);border-radius:14px;padding:13px 16px 12px;min-width:0;}
.ud-kpi .top{display:flex;justify-content:space-between;align-items:center;gap:8px;}
.ud-kpi .lbl{font-size:.8rem;font-weight:600;color:var(--muted);}
.ud-kpi .ic{width:32px;height:32px;border-radius:10px;background:#F4F4F6;color:var(--ink2);display:grid;place-items:center;flex:none;}
.ud-kpi.accent .ic{background:var(--pale);color:var(--brand);}
.ud-kpi .val{font-size:clamp(1.45rem,1.9vw,1.95rem);font-weight:800;letter-spacing:-.025em;color:var(--ink);margin:4px 0 2px;line-height:1.1;font-variant-numeric:tabular-nums;white-space:nowrap;}
.ud-kpi.accent .val{color:var(--brand);}
.ud-kpi .val small{font-size:.9rem;font-weight:600;color:var(--muted);margin-left:3px;letter-spacing:0;}
.ud-kpi .val .arr{color:#C9C9D1;font-weight:600;margin:0 4px;}
.ud-kpi .note{font-size:.79rem;color:var(--muted);line-height:1.45;}
.ud-kpi .note b{color:var(--ink2);}
.ud-delta{display:inline-block;font-size:.72rem;font-weight:700;border-radius:999px;padding:2px 8px;background:var(--pale);color:var(--brand);margin-right:4px;}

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

/* filter bar */
div.st-key-card_filterbar{padding:10px 16px 12px!important;margin-bottom:4px;}
div.st-key-card_filterbar label p{font-size:.74rem!important;font-weight:700;color:var(--muted)!important;text-transform:uppercase;letter-spacing:.06em;}
div.st-key-card_filterbar [data-testid="stDateInput"] input{font-size:.8rem;padding-left:8px;padding-right:0;}
div.st-key-card_filterbar [data-testid="stButtonGroup"] button{min-height:32px;padding:0 10px;}
div.st-key-card_filterbar [data-testid="stButtonGroup"] button p{font-size:.8rem;}
[data-testid="stButtonGroup"] > div:has(> button){flex-wrap:wrap!important;overflow:visible!important;row-gap:6px;}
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
/* pengantar: tim & kenali data */
.ud-intro-top{display:flex;justify-content:space-between;align-items:center;gap:16px;flex-wrap:wrap;padding:2px 0 14px;border-bottom:1px solid var(--line);}
.ud-flow{display:flex;align-items:center;gap:10px;flex-wrap:wrap;}
.ud-flow .s{display:flex;align-items:center;gap:8px;font-size:.82rem;font-weight:600;color:var(--muted);white-space:nowrap;}
.ud-flow .n{width:26px;height:26px;border-radius:50%;border:1.5px solid #D9D9E0;background:#fff;display:grid;place-items:center;font-size:.74rem;font-weight:800;color:var(--muted);}
.ud-flow .s.cur{color:var(--ink);} .ud-flow .s.cur .n{background:var(--brand);border-color:var(--brand);color:#fff;}
.ud-flow .s.done{color:var(--ink2);} .ud-flow .s.done .n{background:var(--pale);border-color:#F2B8CE;color:var(--brand);}
.ud-flow .ln{width:40px;height:2px;background:#E7E7EC;border-radius:2px;}
@media (max-width:640px){.ud-flow .ln{width:14px;} .ud-flow .s .l{font-size:.74rem;}}
.ud-team{display:grid;grid-template-columns:repeat(var(--cols,5),minmax(0,1fr));gap:14px;margin:0 0 16px;}
@media (max-width:1000px){.ud-team{grid-template-columns:repeat(2,minmax(0,1fr));}}
@media (max-width:520px){.ud-team{grid-template-columns:repeat(2,minmax(0,1fr));gap:10px;} .ud-member{padding:16px 10px 14px;}
 .ud-member .av{width:60px;height:60px;font-size:1.15rem;margin-bottom:10px;} .ud-member .task{font-size:.74rem;}}
.ud-member{background:#fff;border:1px solid var(--line);border-radius:18px;padding:22px 16px 18px;text-align:center;min-width:0;transition:transform .15s,box-shadow .15s,border-color .15s;}
.ud-member:hover{transform:translateY(-2px);box-shadow:0 10px 26px rgba(216,27,96,.08);border-color:#F2C1D4;}
.ud-member .av{width:84px;height:84px;border-radius:50%;margin:0 auto 14px;display:grid;place-items:center;background:linear-gradient(135deg,#F48FB1,#D81B60 60%,#9C0F4C);color:#fff;font-weight:800;font-size:1.55rem;letter-spacing:.02em;overflow:hidden;box-shadow:0 0 0 4px var(--pale);}
.ud-member .av img{width:100%;height:100%;object-fit:cover;}
.ud-member .nm{font-weight:800;color:var(--ink);font-size:1rem;line-height:1.3;overflow-wrap:anywhere;}
.ud-member .nim{font-size:.78rem;color:var(--muted);margin:3px 0 10px;font-variant-numeric:tabular-nums;}
.ud-member .role{display:inline-block;font-size:.72rem;font-weight:700;color:#9C0F4C;background:var(--pale);border-radius:999px;padding:4px 10px;margin-bottom:10px;}
.ud-member .task{font-size:.8rem;color:var(--muted);line-height:1.55;}
/* widgets */
[data-testid="stExpander"] details{border-radius:14px;border-color:var(--line);background:#fff;}
div[data-testid="stSegmentedControl"]{margin-bottom:0;}
</style>
""", unsafe_allow_html=True)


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


def judul(no, eyebrow, title, lead):
    md(f'<div class="ud ud-head"><div class="ud-eyebrow">{no} · {eyebrow}</div><div class="ud-h1">{title}</div>'
       f'<div class="ud-lead">{lead}</div></div>')


def temuan(teks):
    md(f'<div class="ud ud-finding"><div class="tag">Temuan utama</div><div class="txt">{teks}</div></div>')


def insight(body, label="Apa artinya", title=None, ic="bulb"):
    t = f'<div class="ttl">{title}</div>' if title else ""
    md(f'<div class="ud ud-insight"><div class="ic">{icon(ic)}</div><div><div class="lbl">{label}</div>{t}'
       f'<div class="body">{body}</div></div></div>')


def kpis(items):
    """items: list of dict(label, value, unit, note, ic, accent)"""
    cards = ""
    for it in items:
        cls = "ud-kpi accent" if it.get("accent") else "ud-kpi"
        unit = f'<small>{it["unit"]}</small>' if it.get("unit") else ""
        cards += (f'<div class="{cls}"><div class="top"><div class="lbl">{it["label"]}</div>'
                  f'<div class="ic">{icon(it.get("ic", "star"))}</div></div>'
                  f'<div class="val">{it["value"]}{unit}</div><div class="note">{it.get("note", "")}</div></div>')
    md(f'<div class="ud ud-kpis">{cards}</div>')


def ch(title, sub="", badge_txt=None):
    b = f'<div class="b">{badge_txt}</div>' if badge_txt else ""
    s = f'<div class="s">{sub}</div>' if sub else ""
    md(f'<div class="ud ud-ch"><div><div class="t">{title}</div>{s}</div>{b}</div>')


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
    return (f'<div class="ud ud-quote">“{teks}”<div class="meta">{badge(r.Kategori)}'
            f'<span>{tgl(r.Waktu_Ulasan)}</span><span>·</span><span>{fnum(r.Suka)} suka</span><span>·</span>'
            f'<span>{int(r.Panjang)} karakter</span></div></div>')


def kosong_box(teks, ic="mouse"):
    return f'<div class="ud ud-empty">{icon(ic, 26)}<br>{teks}</div>'


def style(fig, h=320, legend=False, hbar=False, top=None):
    fig.update_layout(
        template="plotly_white", height=h, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=FONT_PLOT, size=12, color=INK2),
        margin=dict(l=4, r=14, t=top if top is not None else (44 if legend else 14), b=6),
        showlegend=legend,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, traceorder="normal",
                    font=dict(size=12, color=INK2), itemclick=False, itemdoubleclick=False),
        hoverlabel=dict(bgcolor=INK, bordercolor=INK, font=dict(family=FONT_PLOT, color="#FFFFFF", size=12)),
        bargap=.3, barcornerradius=4, dragmode=False, separators=",.",
    )
    ax = dict(zeroline=False, ticks="", tickfont=dict(color=MUTED, size=11),
              title_font=dict(color=MUTED, size=12), automargin=True, fixedrange=True)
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
    for p in [DATA_PATH, base / "ShopeeClean_final.xlsx", Path.cwd() / "data" / "ShopeeClean_final.xlsx",
              Path.cwd() / "ShopeeClean_final.xlsx"]:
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
    st.warning("File data **ShopeeClean_final.xlsx** tidak ditemukan di repo. Unggah file Excel-nya di bawah, "
               "atau simpan file itu di repo GitHub agar dimuat otomatis.")
    _up = st.file_uploader("Unggah ShopeeClean_final.xlsx", type=["xlsx"])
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


if ss.tahap == "dashboard":
    with st.sidebar:
        md(f'<div class="ud ud-brand"><div class="logo">{icon("phone", 20)}</div><div><div class="n">Unboxing Data</div>'
           f'<div class="s">Ulasan iPhone 15 128GB Pink · Shopee</div></div></div>')
        md('<div class="ud ud-side-lbl">Menu analisis</div>')
        ss._nav = ss.halaman
        st.radio("Navigasi", KEYS, key="_nav", on_change=_sync_nav, label_visibility="collapsed",
                 format_func=lambda k: f"{INFO[k][3]}  {INFO[k][1]} · {INFO[k][2]}")
        st.divider()
        md('<div class="ud ud-side-lbl">Pengantar</div>')
        st.button("Tim kami", icon=":material/groups:", on_click=ke_tahap, args=("tim",), width="stretch", key="sb_tim")
        st.button("Kenali data", icon=":material/dataset:", on_click=ke_tahap, args=("data",), width="stretch",
                  key="sb_data")
        md(f'<div class="ud ud-side-foot" style="margin-top:14px">Filter data ada di bagian atas halaman 01, 02, 03, '
           f'dan 06.<br>Ambang Detail saat ini: <b>{ss.ambang} karakter</b> (atur di halaman 02).'
           f'<br><br>{KELOMPOK} · {MATA_KULIAH}</div>')

_a, _b = ss.f_dari or DMIN, ss.f_sampai or DMAX
if _a > _b:
    _a, _b = _b, _a
T0, T1 = pd.Timestamp(_a), pd.Timestamp(_b) + pd.Timedelta(days=1)
df = df_all[(df_all["Waktu_Ulasan"] >= T0) & (df_all["Waktu_Ulasan"] < T1)
            & df_all["Tahun"].isin(ss.f_tahun) & df_all["Kategori"].isin(ss.f_kat)].copy()
dft = df[df["Ada_Teks"]]  # ulasan berteks (terfilter)
IDX = KEYS.index(ss.halaman) if ss.halaman in KEYS else 0


def chip(ic, teks, strong=False):
    return f'<span class="ud-chip{" strong" if strong else ""}">{icon(ic, 14)}{teks}</span>'


def filter_bar():
    """Filter global dalam satu baris di atas halaman."""
    for k in ("f_dari", "f_sampai", "f_tahun", "f_kat"):
        ss["_" + k] = ss[k]
    with st.container(key="card_filterbar"):
        c = st.columns([1.15, 1.15, 1.65, 1.6, .3], gap="small", vertical_alignment="bottom")
        c[0].date_input("Dari tanggal", min_value=DMIN, max_value=DMAX, key="_f_dari", format="DD/MM/YYYY",
                        on_change=_sync, args=("f_dari",))
        c[1].date_input("Sampai tanggal", min_value=DMIN, max_value=DMAX, key="_f_sampai", format="DD/MM/YYYY",
                        on_change=_sync, args=("f_sampai",))
        c[2].pills("Tahun", TAHUN_OPS, selection_mode="multi", key="_f_tahun", on_change=_sync, args=("f_tahun",))
        c[3].pills("Kategori ulasan", URUTAN_KAT, selection_mode="multi", key="_f_kat", on_change=_sync,
                   args=("f_kat",))
        c[4].button("", icon=":material/restart_alt:", help="Reset semua filter", on_click=reset_filter,
                    key="btn_reset", width="stretch")


def topbar():
    k, no, nama, _, filtered = HAL[IDX]
    steps = "".join(f'<div class="{"cur" if j == IDX else ("done" if j < IDX else "")}" title="{HAL[j][1]} · {HAL[j][2]}"></div>'
                    for j in range(len(HAL)))
    if filtered:
        semua = (sorted(ss.f_tahun) == TAHUN_OPS and set(ss.f_kat) == set(URUTAN_KAT)
                 and T0.date() == DMIN and (T1 - pd.Timedelta(days=1)).date() == DMAX)
        chips = (chip("filter", "Tanpa filter" if semua else "Filter aktif")
                 + chip("message", f"{fnum(len(df))} dari {fnum(len(df_all))} ulasan", strong=True))
    else:
        chips = chip("database", "Seluruh data · tidak terpengaruh filter")
    md(f'<div class="ud"><div class="ud-top"><div class="crumb">Dashboard<span>/</span><b>{no} · {nama}</b>'
       f'<span>·</span>halaman {IDX + 1} dari {len(HAL)}</div><div class="ud-chips">{chips}</div></div>'
       f'<div class="ud-steps" style="grid-template-columns:repeat({len(HAL)},1fr)">{steps}</div></div>')
    if filtered:
        filter_bar()


def nav_bawah():
    st.write("")
    a, _, b = st.columns([1, 1.2, 1])
    if IDX > 0:
        p = HAL[IDX - 1]
        a.button(f"{p[1]} · {p[2]}", icon=":material/arrow_back:", on_click=go_to, args=(p[0],),
                 width="stretch", key="nav_prev")
    else:
        a.button("Kenali data", icon=":material/arrow_back:", on_click=ke_tahap, args=("data",),
                 width="stretch", key="nav_prev")
    if IDX < len(HAL) - 1:
        n = HAL[IDX + 1]
        b.button(f"{n[1]} · {n[2]}", icon=":material/arrow_forward:", icon_position="right", type="primary",
                 on_click=go_to, args=(n[0],), width="stretch", key="nav_next")


def butuh_data():
    if df.empty:
        md(kosong_box("Tidak ada ulasan yang cocok dengan filter.<br>Longgarkan filter di atas atau klik "
                      "tombol <b>reset</b> (↻).", "filter"))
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
        langkah += (f'<div class="s {cls}"><span class="n">{"✓" if i < idx else i + 1}</span><span class="l">{nm}</span></div>'
                    + ('<div class="ln"></div>' if i < len(TAHAP) - 1 else ""))
    md(f'<div class="ud ud-intro-top"><div class="ud-brand" style="margin:0"><div class="logo">{icon("phone", 20)}</div>'
       f'<div><div class="n">Unboxing Data</div><div class="s">{KELOMPOK} · {MATA_KULIAH}</div></div></div>'
       f'<div class="ud-flow">{langkah}</div></div>')


def _foto_html(m):
    path = (m.get("foto") or "").strip()
    if path:
        p = Path(path) if Path(path).is_absolute() else Path(__file__).parent / path
        if p.exists():
            import base64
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
    md(f'<div class="ud ud-hero" style="text-align:center;max-width:820px;margin:34px auto 26px">'
       f'<div class="ud-eyebrow">{KELOMPOK} · {MATA_KULIAH}</div>'
       f'<div class="h">Tim di balik <span>Unboxing Data</span></div>'
       f'<div class="ud-lead" style="margin:0 auto">Kami menganalisis <b>{fnum(n)} ulasan</b> iPhone 15 128GB Pink '
       f'di Shopee untuk memahami apa yang benar-benar dipedulikan pembeli: siapa yang menulis ulasan, kapan, '
       f'apa isinya, dan apakah panjang ulasan bisa diprediksi.</div></div>')
    kartu = "".join(
        f'<div class="ud-member"><div class="av">{_foto_html(m)}</div><div class="nm">{esc(m["nama"])}</div>'
        f'<div class="nim">{esc(m["nim"])}</div><div class="role">{esc(m["peran"])}</div>'
        f'<div class="task">{esc(m["tugas"])}</div></div>' for m in TIM)
    kol = len(TIM) if len(TIM) <= 5 else int(np.ceil(len(TIM) / 2))
    md(f'<div class="ud ud-team" style="--cols:{kol}">{kartu}</div>')
    proyek = [("phone", "Objek", "Apple iPhone 15 128GB Pink"), ("store", "Platform", "Shopee Indonesia"),
              ("calendar", "Periode ulasan", f"{tgl(df_all['Waktu_Ulasan'].min())} – {tgl(df_all['Waktu_Ulasan'].max())}"),
              ("sliders", "Alat", "R (pembersihan & analisis) · Python Streamlit (dashboard)")]
    md('<div class="ud ud-spec" style="margin-top:6px">' + "".join(
        f'<div><div class="k">{icon(i, 13)}{k}</div><div class="d">{t}</div></div>' for i, k, t in proyek) + '</div>')
    st.write("")
    _, b, _ = st.columns([1, 1.1, 1])
    b.button("Lanjut: kenali datanya", icon=":material/arrow_forward:", icon_position="right", type="primary",
             on_click=ke_tahap, args=("data",), width="stretch", key="ke_data")


# =============================================================================
# TAHAP 2 · KENALI DATA  (seluruh data)
# =============================================================================
KAMUS = [("Waktu_Ulasan", "Tanggal", "Tanggal ulasan ditulis"),
         ("Kinerja_Produk", "Teks", "Isian aspek kinerja produk (opsional)"),
         ("Fitur_Terbaik", "Teks", "Isian aspek fitur terbaik (opsional)"),
         ("Sepadan_Harga", "Teks", "Isian aspek kesepadanan harga (opsional)"),
         ("Jumlah_Suka", "Angka", "Jumlah pengguna yang menyukai ulasan; kosong = 0"),
         ("Ulasan_Clean", "Teks", "Teks ulasan setelah dibersihkan"),
         ("Token_Ulasan", "Teks", "Ulasan dipecah menjadi token kata"),
         ("Respon_Penjual", "Teks", "Balasan penjual terhadap ulasan")]


def hal_kenali_data():
    kepala_pengantar("data")
    n, nt = len(df_all), int(df_all["Ada_Teks"].sum())
    left, right = st.columns([1.55, 1], gap="large")
    with left:
        md(f'<div class="ud ud-hero" style="margin-top:22px"><div class="ud-eyebrow">Langkah 2 · Kenali data</div>'
           f'<div class="h">{fnum(n)} ulasan pembeli, <span>apa yang mereka pedulikan?</span></div>'
           f'<div class="ud-lead">Kami mengumpulkan ulasan iPhone 15 128GB Pink di Shopee yang ditulis antara '
           f'<b>{tgl(df_all["Waktu_Ulasan"].min())}</b> dan <b>{tgl(df_all["Waktu_Ulasan"].max())}</b>, lalu '
           f'membersihkannya di R. Halaman ini menjelaskan <b>data apa yang dipakai</b> sebelum masuk ke analisis.</div></div>')
        temuan(f"<span class='hl'>1.000</span> baris mentah menjadi <span class='hl'>{fnum(n)}</span> baris bersih "
               f"setelah <span class='hl'>{1000 - n}</span> duplikat dihapus; seluruh <span class='hl'>{nt}</span> "
               "ulasan berteks tetap utuh.")
    with right:
        md('<div style="height:22px"></div>')
        with card("meta", "Profil data", "Tujuan, objek, sumber, dan metode"):
            md('<div class="ud" style="color:#4A4A55;line-height:1.6;font-size:.86rem;padding:6px 0 10px;'
               'border-bottom:1px solid #ECECF0;margin-bottom:10px"><b style="color:#D81B60">Tujuan:</b> memahami '
               'bagaimana konsumen menilai iPhone 15 Pink di Shopee, dan bagaimana aspek penilaian (kinerja, fitur, '
               'kesepadanan harga) berkaitan dengan karakteristik ulasan yang ditulis.</div>')
            md('<dl class="ud ud-meta"><dt>Produk</dt><dd>Apple iPhone 15 128GB Pink</dd>'
               '<dt>Platform</dt><dd>Shopee Indonesia</dd>'
               '<dt>Sumber</dt><dd>ipb.link/sumber-psd-kel2</dd>'
               '<dt>Pengumpulan</dt><dd>Web scraping · Instant Data Scraper</dd>'
               '<dt>Unit observasi</dt><dd>1 baris = 1 ulasan</dd>'
               '<dt>Pengolahan</dt><dd>Pembersihan &amp; analisis di R</dd></dl>')
    kpis([
        dict(label="Ulasan bersih", value=fnum(n), note=f"dari <b>1.000</b> baris · <b>{1000 - n}</b> duplikat dihapus",
             ic="message", accent=True),
        dict(label="Ulasan berisi teks", value=fnum(nt), note=f"<b>{fnum(nt / n * 100, 1)}%</b> dari seluruh ulasan", ic="text"),
        dict(label="Variabel inti", value='20<span class="arr">→</span>8', note="setelah seleksi variabel", ic="columns"),
        dict(label="Median panjang ulasan", value=fnum(MEDIAN), unit="karakter", note="batas ulasan Detail dan Singkat", ic="ruler"),
    ])

    t1, t2, t3, t4 = st.tabs([":material/menu_book: Kamus variabel", ":material/table_rows: Contoh data",
                              ":material/account_tree: Alur pembersihan", ":material/rule: Kelengkapan & seleksi"])
    with t1:
        terisi = {v: df_all[v].notna().mean() * 100 for v, _, _ in KAMUS}
        md('<div class="ud ud-tbl-wrap"><table class="ud-tbl"><thead><tr><th>Variabel</th><th>Tipe</th>'
           '<th>Keterangan</th><th class="num">Terisi</th></tr></thead><tbody>' + "".join(
               f'<tr><td class="mdl">{v}</td><td><span class="bdg">{t}</span></td><td>{k}</td>'
               f'<td class="num">{fnum(terisi[v], 1)}%</td></tr>' for v, t, k in KAMUS) + '</tbody></table></div>')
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
        md('<div class="ud" style="font-size:.82rem;color:#80808C;margin:2px 0 8px">Enam baris pertama data bersih '
           '(Token_Ulasan dan Respon_Penjual tidak ditampilkan). Sel “kosong” berarti pembeli tidak mengisinya.</div>')
        md('<div class="ud ud-tbl-wrap"><table class="ud-tbl"><thead><tr><th>Waktu_Ulasan</th><th>Kinerja_Produk</th>'
           '<th>Fitur_Terbaik</th><th>Sepadan_Harga</th><th class="num">Jumlah_Suka</th><th>Ulasan_Clean</th></tr>'
           f'</thead><tbody>{isi}</tbody></table></div>')
    with t3:
        langkah = [("1", "Scraping", "1.000 ulasan × 20 variabel dari Shopee"),
                   ("2", "Pisah aspek", "Label &amp; nilai aspek menjadi 3 kolom: kinerja, fitur, harga"),
                   ("3", "Waktu &amp; suka", "Tanggal diseragamkan; “5,7RB” jadi angka; “Membantu?” jadi kosong"),
                   ("4", "Bersihkan teks", "Hapus emoji, simbol, spasi berlebih; buat token kata"),
                   ("5", "Hapus duplikat", "70 baris ganda dibuang dengan distinct()"),
                   ("✓", "Data bersih", f"{n} baris × 8 variabel siap dianalisis")]
        md('<div class="ud" style="font-size:.82rem;color:#80808C;margin:2px 0 4px">Dikerjakan di R dengan readxl, '
           'dplyr, stringr, dan lubridate</div>')
        md('<div class="ud ud-pipe">' + "".join(
            f'<div class="st{" res" if no == "✓" else ""}"><div class="no">{no}</div><div class="t">{t}</div>'
            f'<div class="d">{d}</div></div>' for no, t, d in langkah) + '</div>')
    with t4:
        a, b = st.columns([1.35, 1], gap="medium")
        with a:
            with card("lengkap", "Kelengkapan tiap variabel", "Persentase baris kosong pada data bersih",
                      badge_txt="Sorotan: > 50% kosong"):
                cols = ["Fitur_Terbaik", "Sepadan_Harga", "Jumlah_Suka", "Kinerja_Produk", "Ulasan_Clean", "Waktu_Ulasan"]
                miss = (df_all[cols].isna().mean() * 100)
                fig = go.Figure(go.Bar(
                    x=miss.values, y=miss.index, orientation="h", cliponaxis=False,
                    marker_color=[BRAND if v > 50 else SOFT for v in miss.values],
                    text=[f"{fnum(v, 1)}%" for v in miss.values], textposition="outside",
                    textfont=dict(color=INK, size=12), hovertemplate="%{y}: %{x:.1f}% kosong<extra></extra>"))
                fig.update_xaxes(range=[0, 112], visible=False)
                fig.update_yaxes(autorange="reversed", tickfont=dict(color=INK2, size=12))
                show(style(fig, 270, hbar=True))
        with b:
            with card("seleksi", "Seleksi variabel", "Metode filtering · uji Chi-Square · kriteria p-value < 0,05"):
                keep = [v for v, _, _ in KAMUS]
                drop = ["URL & foto profil", "Username", "Label aspek 1–3", "Foto & video ulasan", "Durasi video"]
                md(f'<div class="ud" style="padding:6px 0 4px"><div style="display:flex;align-items:baseline;gap:8px">'
                   f'<span class="ud-big" style="font-size:2rem">8</span><b style="color:#1F1F24">dipertahankan</b></div>'
                   f'<div class="ud-tags">{"".join(f"<span>{v}</span>" for v in keep)}</div>'
                   f'<div style="display:flex;align-items:baseline;gap:8px;margin-top:18px">'
                   f'<span class="ud-big" style="font-size:2rem;color:#80808C">12</span><b style="color:#1F1F24">dihapus</b></div>'
                   f'<div class="ud-tags gray">{"".join(f"<span>{esc(v)}</span>" for v in drop)}</div></div>')
    st.write("")
    insight("Aspek fitur dan harga hampir selalu kosong, jadi analisis aspek lebih bertumpu pada aspek kinerja. "
            "Kosong pada <b>Jumlah_Suka</b> berarti ulasan belum disukai siapa pun dan dibaca sebagai 0. "
            "<b>Token_Ulasan</b> identik dengan Ulasan_Clean; <b>Respon_Penjual</b> tidak dimuat di dashboard.")

    with card("cara", "Sebelum masuk: cara membaca dashboard",
              "Dashboard berisi 6 halaman analisis yang disusun sebagai alur cerita: pola → isi → model → kesimpulan"):
        tiles = [("filter", "Filter", "Persempit data", "Filter tanggal, tahun, dan kategori ada di bagian atas halaman 01, 02, 03, dan 06."),
                 ("mouse", "Klik", "Jelajahi grafik", "Klik titik sebar, batang tahun, batang kata, atau topik untuk membaca dan memfilter."),
                 ("sliders", "Simulasi", "Uji asumsi", "Geser ambang Detail, putar tren per tahun, dan coba kalkulator model."),
                 ("search", "Sumber", "Cek ulasan asli", "Setiap angka dihitung langsung dari data bersih dan bisa ditelusuri di halaman Cari Ulasan.")]
        md('<div class="ud ud-grid" style="--cols:4;margin:8px 0 4px">' + "".join(
            f'<div class="ud-tile" style="padding:14px;background:#FAFAFB"><div class="k">{icon(i, 14)}{k}</div>'
            f'<div class="h" style="font-size:.9rem">{h}</div><div class="d" style="font-size:.8rem">{d}</div></div>'
            for i, k, h, d in tiles) + '</div>')
    st.write("")
    a, _, b = st.columns([1, 1.2, 1])
    a.button("Tim kami", icon=":material/arrow_back:", on_click=ke_tahap, args=("tim",), width="stretch", key="ke_tim")
    b.button("Masuk ke dashboard analisis", icon=":material/arrow_forward:", icon_position="right", type="primary",
             on_click=go_to, args=(ss.halaman,), width="stretch", key="ke_dashboard")


# =============================================================================
# 01 · OVERVIEW  (terfilter)
# =============================================================================
def grafik_tren(d, mode, sorot=None):
    g = d.groupby("Bulan").agg(n=("Kategori", "size"),
                               det=("Kategori", lambda s: (s == "Detail").sum()),
                               teks=("Ada_Teks", "sum")).reindex(ALL_MONTHS, fill_value=0)
    if sorot is not None:
        g.loc[[p for p in g.index if p.year != sorot]] = np.nan
    if mode == "Jumlah":
        y, sfx, ht = g["n"], "", "<b>%{x}</b><br>%{y:.0f} ulasan<extra></extra>"
    else:
        y = g["det"] / g["teks"].replace(0, np.nan) * 100
        sfx, ht = "%", "<b>%{x}</b><br>%{y:.1f}% Detail dari ulasan berteks<extra></extra>"
    x = bulan_label(g.index)
    fig = go.Figure(go.Scatter(
        x=x, y=y, mode="lines+markers", line=dict(color=BRAND, width=2.5, shape="linear"),
        marker=dict(size=7, color=BRAND, line=dict(color="#FFFFFF", width=2)),
        fill="tozeroy", fillcolor="rgba(216,27,96,.08)", hovertemplate=ht, connectgaps=False))
    if y.notna().any():
        i = int(np.nanargmax(y.values))
        val = fnum(y.iloc[i], 0 if mode == "Jumlah" else 1)
        fig.add_scatter(x=[x[i]], y=[y.iloc[i]], mode="markers", hoverinfo="skip",
                        marker=dict(size=14, color="#FFFFFF", line=dict(color=BRAND, width=3)))
        fig.add_annotation(x=x[i], y=y.iloc[i], text=f"<b>Puncak · {x[i]}</b> · {val}{sfx}", showarrow=False,
                           yshift=22, font=dict(color=INK, size=12), bgcolor="#FFFFFF", bordercolor=LINE,
                           borderpad=5, borderwidth=1)
    fig.update_yaxes(ticksuffix=sfx, rangemode="tozero")
    fig.update_xaxes(categoryorder="array", categoryarray=x, nticks=12, range=[-0.6, len(x) - 0.4])
    return style(fig, 320, top=34)


def hal_overview():
    judul("01", "Overview", "Siapa yang menulis ulasan, dan kapan?",
          "<b>Apa yang dianalisis:</b> volume ulasan, proporsi pembeli yang menulis teks, dan pola waktu ulasan "
          "sesuai filter yang dipilih.")
    butuh_data()
    n, nt = len(df), int(df["Ada_Teks"].sum())
    per_bulan = df.groupby("Bulan").size()
    puncak, npuncak = per_bulan.idxmax(), int(per_bulan.max())
    temuan(f"Dari <span class='hl'>{fnum(n)}</span> ulasan, <span class='hl'>{fnum(nt / n * 100, 1)}%</span> "
           f"menulis teks. Bulan tersibuk adalah <span class='hl'>{BULAN[puncak.month - 1]} {puncak.year}</span> "
           f"dengan <span class='hl'>{npuncak}</span> ulasan.")
    asp = {nm: int(df[f"Isi_{nm}"].sum()) for nm in ASPEK.values()}
    kpis([
        dict(label="Total ulasan", value=fnum(n), note="sesuai filter aktif", ic="message", accent=True),
        dict(label="Menulis teks", value=fnum(nt / n * 100, 1), unit="%", note=f"<b>{nt}</b> pembeli menulis ulasan", ic="text"),
        dict(label="Median panjang", value=fnum(dft["Panjang"].median(), 1) if nt else "–", unit="karakter",
             note="pada ulasan berteks", ic="ruler"),
        dict(label="Isi aspek kinerja", value=str(asp["Kinerja"]), note=f"vs fitur <b>{asp['Fitur']}</b> dan harga <b>{asp['Harga']}</b>", ic="star"),
    ])

    with card("tren"):
        h1, h2, h3 = st.columns([2.2, 1.3, 1.1], vertical_alignment="center")
        with h1:
            ch("Tren ulasan per bulan", "Arahkan kursor ke titik untuk melihat detail per bulan")
        mode = h2.segmented_control("Tampilan", ["Jumlah", "% Detail"], default="Jumlah", key="tren_mode",
                                    label_visibility="collapsed") or "Jumlah"
        putar = h3.button("Putar per tahun", icon=":material/play_arrow:", type="primary", width="stretch")
        ket, slot = st.empty(), st.empty()
        if putar:
            for th in sorted(df["Tahun"].unique()):
                ket.markdown(f"<span class='bdg'><i style='background:{BRAND}'></i>Menampilkan {th}</span>",
                             unsafe_allow_html=True)
                slot.plotly_chart(grafik_tren(df, mode, th), width="stretch", config=PLOT_CFG, key=f"tren_{th}")
                time.sleep(1.3)
        ket.empty()
        slot.plotly_chart(grafik_tren(df, mode), width="stretch", config=PLOT_CFG, key="tren_all")
    st.write("")

    a, b = st.columns([1.25, 1], gap="medium")
    with a:
        with card("komposisi", "Menulis teks vs hanya menilai", "Komposisi ulasan menurut kategori panjang"):
            cnt = df["Kategori"].value_counts()
            segs = "".join(f'<div style="width:{cnt.get(k, 0) / n * 100:.2f}%;background:{WARNA_KAT[k]}" '
                           f'title="{k}: {cnt.get(k, 0)}"></div>' for k in URUTAN_KAT if cnt.get(k, 0))
            leg = "".join(f'<div class="r"><i style="background:{WARNA_KAT[k]}"></i><span>{k}</span>'
                          f'<span class="n">{cnt.get(k, 0)}</span><span class="p">{fnum(cnt.get(k, 0) / n * 100, 1)}%</span></div>'
                          for k in URUTAN_KAT)
            md(f'<div class="ud" style="padding:8px 0 10px"><div class="ud-big">{fnum(nt / n * 100, 1)}%'
               f'<small>menulis teks</small></div><div class="ud-split">{segs}</div><div class="ud-leg">{leg}</div>'
               f'<div style="font-size:.78rem;color:#80808C;margin-top:12px">Detail = berteks ≥ {ss.ambang} karakter · '
               f'Singkat = berteks &lt; {ss.ambang} karakter</div></div>')
    with b:
        with card("top_bulan", "5 bulan tersibuk", "Jumlah ulasan per bulan, sesuai filter"):
            top5 = per_bulan.sort_values(ascending=False).head(5)
            md('<div class="ud ud-rank" style="padding:6px 0 10px">' + "".join(
                f'<div class="r"><span>{BULAN[p.month - 1]} {p.year}</span><div class="bar"><div style="width:{v / top5.max() * 100:.1f}%"></div></div>'
                f'<span class="n">{v}</span></div>' for p, v in top5.items()) + '</div>')
    insight("Sebagian besar pembeli mau menulis ulasan, jadi teks ulasan cukup kaya untuk dianalisis. Lonjakan "
            "ulasan pada bulan tertentu kemungkinan terkait periode promo atau penjualan besar, bukan perubahan "
            "produk. Aspek kinerja jauh lebih sering diisi daripada fitur dan harga.")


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
        rows += (f"<tr><td class='dt'>{tgl(r.Waktu_Ulasan)}</td><td style='min-width:320px'>{teks}</td>"
                 f"<td>{badge(r.Kategori)}</td><td class='num'>{int(r.Panjang)}</td><td class='num'><b>{fnum(r.Suka)}</b></td></tr>")
    md(f"<div class='ud ud-tbl-wrap'><table class='ud-tbl'><thead><tr><th>Tanggal</th><th>Isi ulasan</th>"
       f"<th>Kategori</th><th class='num'>Panjang</th><th class='num'>Suka</th></tr></thead><tbody>{rows}</tbody></table></div>")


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
            fig.add_bar(y=ct.index.astype(str), x=ct[k], name=k, orientation="h", marker_color=WARNA_KAT[k],
                        marker_line=dict(color="#FFFFFF", width=2),
                        text=[f"{v:.0f}%" if v >= 7 else "" for v in ct[k]], textposition="inside",
                        insidetextanchor="middle",
                        textfont=dict(color=INK if k == "Tanpa teks" else "#FFFFFF", size=12),
                        hovertemplate="<b>%{y}</b> · " + k + ": %{x:.1f}%<extra></extra>")
    fig.update_layout(barmode="stack", barcornerradius=0, bargap=.35)
    fig.update_yaxes(autorange="reversed", tickfont=dict(color=INK2, size=12))
    fig.update_xaxes(range=[0, 100], visible=False)
    style(fig, h, legend=True, hbar=True)
    fig.update_layout(barcornerradius=0)
    if on_select:
        return show(fig, key=key, on_select=on_select, selection_mode="points")
    return show(fig, key=key)


def hal_waktu():
    judul("02", "Waktu & Panjang", "Apakah ulasan makin singkat, dan apakah yang panjang lebih disukai?",
          "<b>Apa yang dianalisis:</b> komposisi ulasan Detail, Singkat, dan Tanpa teks dari waktu ke waktu, "
          "serta hubungan panjang ulasan dengan jumlah suka.")

    with card("ambang"):
        a, b = st.columns([1.5, 1], gap="large", vertical_alignment="center")
        with a:
            ch("Ambang ulasan Detail", f"Ulasan berteks dengan panjang ≥ ambang disebut <b>Detail</b>, sisanya "
               f"<b>Singkat</b>. Laporan R memakai median data, yaitu <b>{int(MEDIAN)} karakter</b>. Geser untuk "
               "menguji seberapa sensitif hasilnya.")
            if "_ambang" not in ss:
                ss._ambang = ss.ambang
            st.slider("Ambang (karakter)", 20, 300, key="_ambang", on_change=_set_ambang, format="%d karakter")
        if df.empty:
            nd = ns = 0
        else:
            nd, ns = int((dft["Kategori"] == "Detail").sum()), int((dft["Kategori"] == "Singkat").sum())
        with b:
            tot = max(nd + ns, 1)
            md(f'<div class="ud" style="padding:6px 0"><div style="display:grid;grid-template-columns:1fr 1fr;gap:14px">'
               f'<div><div style="font-size:.8rem;color:#80808C;font-weight:600">Ulasan Detail</div>'
               f'<div class="ud-big" style="font-size:2.1rem;color:{C_DETAIL}">{nd}</div></div>'
               f'<div><div style="font-size:.8rem;color:#80808C;font-weight:600">Ulasan Singkat</div>'
               f'<div class="ud-big" style="font-size:2.1rem;color:{INK}">{ns}</div></div></div>'
               f'<div class="ud-split" style="margin:12px 0 4px"><div style="width:{nd / tot * 100:.1f}%;background:{C_DETAIL}"></div>'
               f'<div style="width:{ns / tot * 100:.1f}%;background:{C_SINGKAT}"></div></div>'
               f'<div style="font-size:.76rem;color:#80808C">{fnum(nd / tot * 100, 1)}% Detail · {fnum(ns / tot * 100, 1)}% Singkat</div></div>')
    butuh_data()

    pdet = nd / max(nd + ns, 1) * 100
    m = dft[dft["Jumlah_Suka"].notna()]
    rho = spearmanr(m["Panjang"], m["Jumlah_Suka"]).statistic if len(m) > 2 else np.nan
    kuat = ("lemah" if abs(rho) < .3 else "sedang" if abs(rho) < .5 else "kuat") if not np.isnan(rho) else "–"
    arah = "positif" if rho > 0 else "negatif"
    temuan(f"Pada ambang <span class='hl'>{ss.ambang}</span> karakter, <span class='hl'>{fnum(pdet, 1)}%</span> "
           f"ulasan berteks tergolong Detail. Terlepas dari ambang, panjang ulasan dan jumlah suka berkorelasi "
           f"<span class='hl'>{arah} {kuat}</span> (ρ = <span class='hl'>{fnum(rho, 2)}</span>).")

    a, b = st.columns([1.7, 1], gap="medium")
    with a:
        with card("bulanan", "Ulasan per bulan menurut kategori", "Kolom bertumpuk · arahkan kursor untuk detail"):
            ct = pd.crosstab(df["Bulan"], df["Kategori"]).reindex(ALL_MONTHS, fill_value=0)
            x = bulan_label(ct.index)
            fig = go.Figure()
            for k in URUTAN_KAT:
                if k in ct:
                    fig.add_bar(x=x, y=ct[k], name=k, marker_color=WARNA_KAT[k], marker_line=dict(color="#FFFFFF", width=1),
                                hovertemplate="<b>%{x}</b> · " + k + ": %{y}<extra></extra>")
            fig.update_layout(barmode="stack", bargap=.25)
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
                ch("Panjang ulasan vs jumlah suka",
                   "Setiap titik = satu ulasan. Makin ke <b>kanan</b> makin panjang, makin ke <b>atas</b> makin banyak "
                   "disukai. <b>Klik titik</b> untuk membaca ulasannya. Titik banyak menumpuk di bawah? Aktifkan "
                   "<b>Skala log</b>.")
            log = h2.toggle("Skala log", key="sebar_log",
                            help="Skala log meregangkan nilai suka yang kecil (1–100) agar titik-titiknya tidak menumpuk di bawah.")
            fig = go.Figure()
            for k in ["Singkat", "Detail"]:
                s = m[m["Kategori"] == k]
                fig.add_scatter(x=s["Panjang"], y=s["Jumlah_Suka"], mode="markers", name=k,
                                marker=dict(color=WARNA_KAT[k], size=9, opacity=.8, line=dict(color="#FFFFFF", width=1.5)),
                                customdata=s.index,
                                hovertemplate="<b>%{x} karakter</b> · %{y:,.0f} suka<br><i>klik untuk membaca</i><extra>" + k + "</extra>")
            if ss.ambang <= 720:
                fig.add_vline(x=ss.ambang, line=dict(color=INK, width=1, dash="dot"))
                fig.add_annotation(x=ss.ambang, y=1, yref="paper", text=f"batas Detail ({ss.ambang} karakter)",
                                   showarrow=False, xanchor="left", xshift=4, font=dict(size=11, color=MUTED))
            if log:
                fig.update_yaxes(type="log", title="jumlah suka (skala log)", tickvals=[1, 10, 100, 1000, 10000],
                                 ticktext=["1", "10", "100", "1.000", "10.000"])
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
            md(f'<div class="ud" style="margin:14px 0 6px;padding-top:12px;border-top:1px solid #ECECF0">'
               f'<div style="font-size:.8rem;color:#80808C;font-weight:600">Korelasi Spearman</div>'
               f'<div class="ud-big" style="font-size:2.1rem">ρ = {fnum(rho, 2)}</div>'
               f'<div style="font-size:.8rem;color:#80808C;margin-top:4px">{arah} {kuat} · n = <b style="color:#4A4A55">{len(m)}</b> ulasan</div>'
               f'<div style="font-size:.76rem;color:#80808C;margin-top:8px;line-height:1.5">Dihitung dari panjang asli '
               f'(karakter) dan jumlah suka, jadi <b style="color:#4A4A55">tidak berubah saat ambang digeser</b>. '
               f'Nilainya berubah bila filter tanggal, tahun, atau kategori diubah.</div></div>')

    insight("Ulasan yang lebih panjang cenderung mendapat lebih banyak suka. Namun ulasan dengan suka tertinggi "
            "kebanyakan berasal dari awal rilis, sehingga lama tayang ikut berperan. <b>Korelasi ini bukan "
            "sebab-akibat.</b>", title=f"Korelasi Spearman ρ = {fnum(rho, 2)} (n = {len(m)})")

    with card("top_suka", "Ulasan paling banyak disukai",
              "Perhatikan tanggalnya: sebagian besar dari masa awal rilis · teks lengkap ada di halaman Cari Ulasan",
              badge_txt="Top 6"):
        tabel_ulasan(dft.sort_values("Suka", ascending=False).head(6), clamp=True)


# =============================================================================
# 03 · ISI ULASAN  (terfilter)
# =============================================================================


def hitung_kata(series_kata):
    return Counter(w for ws in series_kata for w in ws if w not in STOPWORDS and len(w) > 1)


# Topik = kelompok kata kunci (ditentukan analis, ditampilkan apa adanya di dashboard).
TOPIK = {
    "semua": ("Semua topik", ":material/apps:", []),
    "kirim": ("Pengiriman & Kemasan", ":material/local_shipping:",
              "pengiriman pengirimannya kirim dikirim sampai sampe nyampe datang tiba diterima mendarat paket "
              "paketnya packing packingnya packaging kemasan bubble wrap kardus dus kurir ekspedisi cepat cepet "
              "aman selamat rapi rapih lama telat".split()),
    "kualitas": ("Kualitas & Keaslian", ":material/verified:",
                 "ori original asli ibox garansi resmi segel mulus lecet penyok cacat rusak baru berfungsi normal "
                 "kualitas kamera baterai batre warna warnanya pink cantik bagus imei layar".split()),
    "puas": ("Kepuasan & Kepercayaan", ":material/favorite:",
             "puas mantap mantul suka senang seneng terimakasih makasih thanks thank amanah terpercaya recommended "
             "alhamdulillah semoga awet seller toko admin ramah respon fast ragu takut kecewa".split()),
    "harga": ("Harga & Promo", ":material/sell:",
              "harga murah diskon promo cashback voucher worth sepadan payday mahal potongan gratis ongkir".split()),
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
        size = .8 + t * 1.25
        color = C_DETAIL if i < 3 else (BRAND if i < 12 else "#E77BA5")
        cls = ' class="on"' if w == kata_on else ""
        spans.append(f'<span{cls} title="{esc(w)}: {c} kali" style="font-size:{size:.2f}rem;color:{color};'
                     f'font-weight:{800 if i < 12 else 600}">{esc(w)}</span>')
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
    judul("03", "Isi Ulasan", "Apa yang paling sering dibicarakan pembeli?",
          "<b>Apa yang dianalisis:</b> frekuensi kata setelah stopwords dibuang, topik yang dibahas, tren kata "
          "tertentu, dan aspek penilaian yang diisi pembeli.")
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
    temuan(f"Kata yang paling sering muncul adalah “<span class='hl'>{top_all[0]}</span>” "
           f"(<span class='hl'>{top_all[1]}</span> kali). Pembeli lebih menyoroti pengiriman, kondisi barang, "
           "dan keaslian daripada fitur teknis.")

    # ---------- filter topik ----------
    ss._topik = ss.topik
    st.pills("Filter topik · berlaku untuk analisis kata di bawah", list(TOPIK), key="_topik", on_change=_sync_topik,
             format_func=lambda k: f"{TOPIK[k][1]} {TOPIK[k][0]}")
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
    if ss.get("_topik_prev") != topik:          # ganti topik → lacak kata teratas topik itu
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
        with card("top15", judul_bar, "Klik batang grafik atau tag di samping untuk melihat ulasan dengan kata itu",
                  badge_txt=f"{len(sub)} dari {len(dft)} ulasan"):
            w, v = zip(*top)
            warna = [BRAND if x == kata else SOFT for x in w] if kata in w else [BRAND] * len(w)
            fig = go.Figure(go.Bar(x=v, y=w, orientation="h", text=v, textposition="outside", cliponaxis=False,
                                   textfont=dict(color=INK, size=11), marker_color=warna,
                                   hovertemplate="<b>%{y}</b>: %{x} kali<br><i>klik untuk melihat ulasan</i><extra></extra>"))
            fig.update_yaxes(autorange="reversed", tickfont=dict(color=INK2, size=12))
            fig.update_xaxes(range=[0, max(v) * 1.15], visible=False)
            style(fig, 372, hbar=True)
            fig.update_layout(bargap=.22)
            show(fig, key="bar_kata", on_select=_klik_kata, selection_mode="points")
    with b:
        with card("kata"):
            md(f'<div class="ud" style="display:flex;justify-content:space-between;align-items:flex-end;gap:10px;padding:2px 0 8px">'
               f'<div><div style="font-size:.78rem;color:#80808C;font-weight:600">Kata terpilih</div>'
               f'<div style="font-size:1.5rem;font-weight:800;color:#1F1F24;line-height:1.2">“{esc(kata)}”</div></div>'
               f'<div style="text-align:right"><div class="ud-big" style="font-size:1.9rem">{fnum(k / len(dft) * 100, 1)}%</div>'
               f'<div style="font-size:.76rem;color:#80808C">{k} dari {len(dft)} ulasan berteks</div></div></div>')
            ss.pill_kata = kata if kata in kata_top else None
            st.pills("Tag kata", kata_top, key="pill_kata", on_change=_pilih_pill, label_visibility="collapsed")
            st.text_input("Cari kata lain", key="input_kata", on_change=_ketik_kata, label_visibility="collapsed",
                          placeholder="Cari kata lain, lalu Enter…", icon=":material/search:")
            if k:
                c1, c2 = st.columns([2.2, 1], vertical_alignment="center")
                c1.markdown("<div class='ud' style='font-size:.8rem;font-weight:700;color:#4A4A55'>Contoh ulasan</div>",
                            unsafe_allow_html=True)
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
            fig = go.Figure(go.Scatter(x=x, y=g.fillna(0), mode="lines+markers", line=dict(color=BRAND, width=2.5),
                                       marker=dict(size=6, color=BRAND, line=dict(color="#FFFFFF", width=1.5)),
                                       fill="tozeroy", fillcolor="rgba(216,27,96,.07)",
                                       hovertemplate="<b>%{x}</b><br>%{y:.1f}% ulasan memuat “" + esc(kata) + "”<extra></extra>"))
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
                rows += (f'<div class="r{on}"><span>{nm}</span><div class="bar"><div style="width:{p:.1f}%"></div></div>'
                         f'<span class="n">{fnum(p, 0)}%</span></div>')
            md(f'<div class="ud ud-topic" style="padding:8px 0 6px">{rows}</div>'
               f'<div class="ud" style="font-size:.74rem;color:#80808C;line-height:1.5;padding-bottom:8px">Satu ulasan bisa '
               f'membahas lebih dari satu topik. Topik ditentukan dari daftar kata kunci (lihat di bawah).</div>')
    with st.expander("Awan kata & daftar kata kunci topik", icon=":material/cloud:"):
        c1, c2 = st.columns([1.3, 1], gap="large")
        with c1:
            md('<div class="ud" style="font-size:.8rem;color:#80808C;font-weight:600">Awan kata '
               f'({"semua topik" if topik == "semua" else nama_t}) · ukuran = frekuensi</div>')
            md(awan_html(freq, kata))
        with c2:
            md('<div class="ud" style="font-size:.84rem;color:#4A4A55;line-height:1.65">' + "".join(
                f'<p style="margin:0 0 8px"><b style="color:#1F1F24">{nm}:</b> {", ".join(kws_t)}</p>'
                for key_t, (nm, _, kws_t) in TOPIK.items() if key_t != "semua") + '</div>')

    insight("Gunakan filter topik dan pelacak kata untuk melihat apakah topik tertentu, misalnya keaslian "
            "(“ibox”, “original”) atau kondisi barang (“lecet”, “mulus”), makin sering atau makin jarang dibahas.",
            label="Kata yang dilacak", ic="search",
            title=f"“{esc(kata)}” muncul di {k} dari {len(dft)} ulasan berteks ({fnum(k / len(dft) * 100, 1)}%).")

    # ---------- aspek: tiga grafik dalam satu baris ----------
    isi = df["Jumlah_Aspek"] > 0

    def _p(mask, num):
        return (num[mask].mean() * 100) if mask.any() else np.nan

    v = [_p(isi, df["Ada_Teks"]), _p(isi & df["Ada_Teks"], df["Kategori"] == "Detail"),
         _p(~isi, df["Ada_Teks"]), _p(~isi & df["Ada_Teks"], df["Kategori"] == "Detail")]
    a, b, c = st.columns(3, gap="medium")
    with a:
        with card("aspek", "Aspek yang diisi", "Jumlah ulasan yang mengisi tiap aspek"):
            asp = pd.Series({nm: int(df[f"Isi_{nm}"].sum()) for nm in ASPEK.values()}).sort_values(ascending=False)
            fig = go.Figure(go.Bar(x=asp.values, y=asp.index, orientation="h", cliponaxis=False,
                                   marker_color=BRAND, textfont=dict(color=INK, size=12),
                                   text=[f"<b>{v_}</b> ({fnum(v_ / len(df) * 100, 1)}%)" for v_ in asp.values],
                                   textposition="outside", hovertemplate="%{y}: %{x} ulasan<extra></extra>"))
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
                fig.add_bar(x=xcat, y=vals, name=nama, marker_color=col, cliponaxis=False,
                            text=[f"{fnum(x_, 1)}%" for x_ in vals], textposition="outside",
                            textfont=dict(color=INK, size=11), hovertemplate="%{x} · " + nama + ": %{y:.1f}%<extra></extra>")
            fig.update_layout(barmode="group", bargroupgap=.08, bargap=.3)
            fig.update_yaxes(range=[0, 100], ticksuffix="%")
            show(style(fig, 260, legend=True))
    insight(f"Pengisi aspek menulis teks <b>{fnum(v[0], 1)}%</b> vs <b>{fnum(v[2], 1)}%</b> pada yang tidak "
            f"mengisi. Di antara yang berteks, porsi Detail-nya <b>{fnum(v[1], 1)}%</b> vs <b>{fnum(v[3], 1)}%</b>. "
            "Mengisi aspek jauh lebih berkaitan dengan <b>mau menulis atau tidak</b> daripada dengan "
            "<b>seberapa panjang</b> tulisannya.")


# =============================================================================
# 04 · MODEL PREDIKSI  (seluruh data, ambang = median)
# =============================================================================
FITUR = ["Isi_Kinerja", "Isi_Fitur", "Isi_Harga", "Th_2024", "Th_2025", "Th_2026"]
NAMA_FITUR = ["Isi aspek kinerja", "Isi aspek fitur", "Isi aspek harga",
              "Tahun 2024 (vs 2023)", "Tahun 2025 (vs 2023)", "Tahun 2026 (vs 2023)"]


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
        return dict(Akurasi=accuracy_score(yte, pred) * 100, Presisi=precision_score(yte, pred, zero_division=0) * 100,
                    Recall=recall_score(yte, pred) * 100, F1=f1_score(yte, pred) * 100)

    # Odds ratio & simulasi memakai model pada seluruh ulasan berteks (sama seperti laporan R);
    # metrik dan confusion matrix memakai model data latih yang diuji pada data uji.
    logit_full = sm.Logit(y, sm.add_constant(X)).fit(disp=0)
    ci = logit_full.conf_int()
    orr = pd.DataFrame({"OR": np.exp(logit_full.params), "lo": np.exp(ci[0]), "hi": np.exp(ci[1]),
                        "p": logit_full.pvalues}).drop("const")
    return dict(
        logit=logit_full, orr=orr, n_tr=len(ytr), n_te=len(yte), mayoritas=max(yte.mean(), 1 - yte.mean()) * 100,
        skor_lr=skor(pred_lr), skor_dt=skor(pred_dt),
        cm_lr=confusion_matrix(yte, pred_lr, labels=[1, 0]), cm_dt=confusion_matrix(yte, pred_dt, labels=[1, 0]),
    )


def plot_cm(cm, judul_cm, key):
    with card(key, f"Confusion matrix · {judul_cm}", "Data uji · diagonal = tebakan benar"):
        fig = go.Figure(go.Heatmap(z=cm, x=["Ditebak Detail", "Ditebak Singkat"], y=["Aktual Detail", "Aktual Singkat"],
                                   colorscale=[[0, "#FCE7EF"], [1, "#C2185B"]], showscale=False, xgap=6, ygap=6,
                                   hovertemplate="%{y} · %{x}: <b>%{z}</b><extra></extra>"))
        mid = (cm.max() + cm.min()) / 2
        for i, row in enumerate(cm):
            for j, val in enumerate(row):
                fig.add_annotation(x=j, y=i, text=f"<b>{val}</b>", showarrow=False,
                                   font=dict(size=24, color="#FFFFFF" if val > mid else INK))
        fig.update_yaxes(autorange="reversed", tickfont=dict(color=INK2, size=12))
        fig.update_xaxes(side="top", tickfont=dict(color=INK2, size=12))
        style(fig, 270, hbar=True, top=30)
        show(fig)


def hal_model():
    judul("04", "Model Prediksi", "Bisakah panjang ulasan diprediksi?",
          "<b>Apa yang dianalisis:</b> klasifikasi ulasan berteks menjadi Detail atau Singkat berdasarkan aspek "
          "yang diisi dan tahun ulasan. Model dilatih sekali dengan ambang = median data dan tidak terpengaruh filter.")
    M = latih_model()
    s, sd = M["skor_lr"], M["skor_dt"]
    temuan(f"Regresi logistik mencapai akurasi <span class='hl'>{fnum(s['Akurasi'], 1)}%</span>, hanya sedikit di "
           f"atas tebakan mayoritas (<span class='hl'>{fnum(M['mayoritas'], 1)}%</span>). Aspek dan tahun bukan "
           "penentu kuat panjang ulasan.")
    spec = [("target", "Target", f"<b>Detail vs Singkat</b> · {M['n_tr']} data latih, {M['n_te']} data uji (70/30, stratified)"),
            ("layers", "Fitur", "Isi aspek kinerja, fitur, harga, dan tahun ulasan (2023 sebagai acuan)"),
            ("branch", "Metode", "Regresi logistik (utama) dan decision tree kedalaman 3 (pembanding)"),
            ("alert", "Tidak dipakai", "Panjang dan kata ulasan, karena target dibuat dari panjang teks (mencegah data leakage)")]
    md('<div class="ud ud-spec">' + "".join(
        f'<div><div class="k">{icon(i, 13)}{k}</div><div class="d">{t}</div></div>' for i, k, t in spec) + '</div>')
    gap = s["Akurasi"] - M["mayoritas"]
    kpis([
        dict(label="Akurasi", value=fnum(s["Akurasi"], 1), unit="%", ic="target", accent=True,
             note=f'<span class="ud-delta">+{fnum(gap, 1)} poin</span>vs tebakan mayoritas <b>{fnum(M["mayoritas"], 1)}%</b>'),
        dict(label="Presisi", value=fnum(s["Presisi"], 1), unit="%", note="tebakan Detail yang benar", ic="check"),
        dict(label="Recall", value=fnum(s["Recall"], 1), unit="%", note="ulasan Detail yang tertangkap", ic="search"),
        dict(label="F1-score", value=fnum(s["F1"], 1), unit="%", note="keseimbangan presisi &amp; recall", ic="sliders"),
    ])

    a, b = st.columns([1.5, 1], gap="medium")
    with a:
        with card("or", "Pengaruh tiap fitur (odds ratio)",
                  "Titik = odds ratio · garis = selang kepercayaan 95% · garis putus = 1 (tidak berpengaruh) · "
                  "titik kosong = tidak signifikan"):
            o = M["orr"].copy()
            o.index = NAMA_FITUR
            fig = go.Figure()
            for nm, r in o.iterrows():
                sig = r.p < 0.05
                fig.add_scatter(x=[r.lo, r.hi], y=[nm, nm], mode="lines", line=dict(color=SOFT, width=4),
                                hoverinfo="skip", showlegend=False)
                fig.add_scatter(x=[r.OR], y=[nm], mode="markers", showlegend=False,
                                marker=dict(size=13, color=BRAND if sig else "#FFFFFF", line=dict(color=BRAND, width=2.5)),
                                hovertemplate=f"<b>{nm}</b><br>OR = {fnum(r.OR, 2)}<br>95% CI {fnum(r.lo, 2)}–{fnum(r.hi, 2)}"
                                              f"<br>p = {fnum(r.p, 3)}<extra></extra>")
            fig.add_vline(x=1, line=dict(color=INK2, width=1, dash="dash"))
            lo_ax, hi_ax = min(o["lo"].min(), .25) * .85, max(o["hi"].max(), 8) * 1.15
            fig.update_xaxes(type="log", range=[np.log10(lo_ax), np.log10(hi_ax)],
                             tickvals=[.25, .5, 1, 2, 4, 8], ticktext=["0,25", "0,5", "1", "2", "4", "8"],
                             showgrid=True, gridcolor="#F1F1F4")
            fig.update_yaxes(autorange="reversed", showgrid=False, tickfont=dict(color=INK2, size=12))
            show(style(fig, 330))
            k = o.iloc[0]
            md(f'<div class="ud" style="font-size:.82rem;color:#80808C;padding:0 0 8px">Odds ratio isi aspek kinerja = '
               f'<b style="color:{BRAND}">{fnum(k.OR, 2)}</b> (95% CI {fnum(k.lo, 2)}–{fnum(k.hi, 2)}, p = {fnum(k.p, 3)}): '
               f'<b style="color:#1F1F24">{"signifikan" if k.p < .05 else "tidak signifikan"}</b> pada α = 0,05.</div>')
    with b:
        with card("sim", "Simulasi prediksi", "Pilih karakteristik pembeli untuk melihat peluang ulasan Detail"):
            t1 = st.toggle("Mengisi aspek kinerja", key="sim_k")
            t2 = st.toggle("Mengisi aspek fitur terbaik", key="sim_f")
            t3 = st.toggle("Mengisi aspek sepadan harga", key="sim_h")
            th = st.segmented_control("Tahun ulasan", [2023, 2024, 2025, 2026], default=2025, key="sim_th") or 2025
            x = pd.DataFrame([[1, int(t1), int(t2), int(t3), int(th == 2024), int(th == 2025), int(th == 2026)]],
                             columns=["const"] + FITUR)
            p = float(M["logit"].predict(x)[0]) * 100
            tebak = "Detail" if p >= 50 else "Singkat"
            md(f'<div class="ud" style="padding:10px 0 4px"><div style="font-size:.8rem;color:#80808C;font-weight:600">'
               f'Peluang tergolong Detail</div><div class="ud-big" style="font-size:3rem">{fnum(p, 1)}%</div>'
               f'<div class="ud-gauge"><div class="f" style="width:{p:.1f}%"></div><div class="m"></div>'
               f'<div class="ml">batas 50%</div></div>'
               f'<div style="font-size:.86rem;color:#4A4A55">Model menebak: {badge(tebak)}</div></div>')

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
        md('<div class="ud ud-tbl-wrap" style="margin-bottom:10px"><table class="ud-tbl" style="min-width:480px">'
           '<thead><tr><th>Model</th><th class="num">Akurasi</th><th class="num">Presisi</th><th class="num">Recall</th>'
           f'<th class="num">F1</th></tr></thead><tbody>{rows}</tbody></table></div>')
    st.write("")
    insight("Kedua model hanya sedikit lebih baik daripada menebak kelas terbanyak, dan selang kepercayaan odds ratio "
            "semua fitur memotong 1. Artinya, mengisi aspek atau tahun ulasan tidak cukup untuk menebak apakah "
            "seseorang akan menulis ulasan panjang. Faktor lain, seperti isi pengalaman pembeli, kemungkinan lebih "
            "menentukan.")


# =============================================================================
# 05 · INSIGHT & REKOMENDASI  (seluruh data)
# =============================================================================
def hal_insight():
    judul("05", "Insight & Rekomendasi", "Enam temuan utama dan apa yang perlu dilakukan",
          "Rangkuman dari seluruh analisis, disusun dari temuan ke tindakan.")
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
        (f"{fnum(nt / n * 100, 1)}%", "Mayoritas mau bercerita",
         f"{nt} dari {n} pembeli menulis ulasan teks, bukan sekadar memberi penilaian.", True, "01"),
        (f"“{kata}”", "Rasa aman nomor satu",
         f"Kata terbanyak ({jml}×), disusul “alhamdulillah” dan “beli”: pembeli menyoroti pengiriman, kondisi "
         "barang, dan keaslian.", False, "03"),
        (f"{asp['Kinerja']}<small>vs</small>{asp['Harga']}", "Kinerja paling dinilai",
         f"Aspek harga ({asp['Harga']}) dan fitur ({asp['Fitur']}) jarang diisi pembeli.", False, "01"),
        (f"{fnum(pdet.iloc[0], 1)}%<small>→</small>{fnum(pdet.iloc[-1], 1)}%",
         f"Ulasan Detail makin jarang ({pdet.index[0]} → {pdet.index[-1]})",
         f"Persentase dihitung dari ulasan berteks. Pembeli awal ({pdet.index[0]}) menulis lebih panjang; ulasan "
         "populer juga berasal dari masa awal rilis.", False, "01–02"),
        (f"{fnum(d.loc[isi, 'Ada_Teks'].mean() * 100, 1)}%<small>vs</small>{fnum(d.loc[~isi, 'Ada_Teks'].mean() * 100, 1)}%",
         "Pengisi aspek lebih rajin menulis",
         "Pembeli yang mengisi aspek jauh lebih sering menulis teks; soal panjang tulisan, bedanya jauh lebih kecil.",
         False, "03"),
        (f"{fnum(M['skor_lr']['Akurasi'], 1)}%", "Panjang ulasan sulit ditebak",
         f"Akurasi model hanya sedikit di atas tebakan mayoritas ({fnum(M['mayoritas'], 1)}%): aspek dan tahun bukan "
         "penentu panjang ulasan.", False, "04"),
    ]
    md('<div class="ud ud-grid" style="--cols:3">' + "".join(
        f'<div class="ud-tile ud-find{" accent" if acc else ""}"><div class="top"><span class="no">{i + 1:02d}</span>'
        f'<span class="src">Halaman {src}</span></div><div class="v" style="margin-top:12px">{v}</div>'
        f'<div class="h">{j}</div><div class="d">{t}</div></div>'
        for i, (v, j, t, acc, src) in enumerate(find)) + '</div>')

    md(f'<div class="ud ud-dark"><div class="ic">{icon("check", 22)}</div><div><div class="k">Kesimpulan</div>'
       '<div class="x">Pembeli iPhone 15 Pink di Shopee lebih peduli pada <b>pengalaman membeli</b> (pengiriman aman, '
       'barang mulus, original iBox) daripada spesifikasi. Pembeli yang mengisi aspek penilaian lebih sering menulis '
       'ulasan, dan ulasan yang lebih panjang cenderung lebih banyak disukai. Namun panjang ulasan itu sendiri '
       '<b>hampir tidak bisa ditebak</b> dari aspek yang diisi atau tahun ulasan.</div></div></div>')

    md('<div class="ud ud-eyebrow" style="margin:10px 0 10px">Rekomendasi</div>')
    rek = [("store", "Untuk penjual", ["Tonjolkan packaging aman dan jaminan original iBox di deskripsi produk.",
                                       "Ajak pembeli mengisi aspek penilaian: mereka yang mengisi lebih sering menulis ulasan."]),
           ("user", "Untuk calon pembeli", ["Ulasan dengan suka tertinggi umumnya ulasan lama; baca juga ulasan terbaru.",
                                            "Gunakan halaman Cari Ulasan untuk mengecek kata “ibox” atau “segel”."]),
           ("search", "Untuk analisis lanjutan", ["Scrape ulang dengan rating bintang agar kepuasan bisa diukur langsung.",
                                                  "Tambahkan analisis sentimen dan fitur teks untuk model yang lebih kuat."])]
    md('<div class="ud ud-grid" style="--cols:3">' + "".join(
        f'<div class="ud-tile"><div class="ic">{icon(i, 19)}</div><div class="h">{j}</div>'
        f'<ul style="margin:6px 0 0;padding-left:18px;color:#4A4A55;font-size:.87rem;line-height:1.65">'
        f'{"".join(f"<li>{x}</li>" for x in items)}</ul></div>' for i, j, items in rek) + '</div>')

    insight("Data tidak memuat rating bintang; jumlah suka dipengaruhi lama ulasan tayang; fitur model terbatas pada "
            "pengisian aspek dan tahun; ambang Detail (median) adalah pilihan analis, bukan batas baku.",
            label="Keterbatasan", ic="alert")
    with st.expander("Definisi istilah", icon=":material/menu_book:"):
        defs = [("Ulasan Detail", f"Ulasan berteks dengan panjang ≥ ambang (default median = {int(MEDIAN)} karakter)."),
                ("Ulasan Singkat", "Ulasan berteks dengan panjang &lt; ambang."),
                ("Tanpa teks", "Pembeli hanya memberi penilaian tanpa menulis ulasan."),
                ("Aspek", "Isian opsional Shopee: kinerja produk, fitur terbaik, sepadan harga."),
                ("Korelasi Spearman (ρ)", "Ukuran kekuatan hubungan monoton dua variabel (−1 sampai 1)."),
                ("Odds ratio", "Kelipatan peluang (odds) ulasan Detail bila fitur bernilai 1; 1 berarti tidak berpengaruh."),
                ("Tebakan mayoritas", "Akurasi bila model selalu menebak kelas terbanyak.")]
        md('<div class="ud ud-tbl-wrap"><table class="ud-tbl"><thead><tr><th>Istilah</th><th>Definisi</th></tr></thead>'
           '<tbody>' + "".join(f'<tr><td class="mdl" style="white-space:nowrap">{a}</td><td>{b}</td></tr>' for a, b in defs)
           + '</tbody></table></div>')


# =============================================================================
# 06 · CARI ULASAN  (terfilter)
# =============================================================================
def _reset_hal():
    ss.hal_cari = 1


def hal_cari():
    judul("06", "Lampiran", "Cari ulasan asli",
          "Telusuri teks ulasan berdasarkan kata kunci. Filter di sidebar tetap berlaku.")
    butuh_data()
    with card("cari"):
        a, b, c = st.columns([2.4, 1.2, .8], vertical_alignment="bottom")
        q = a.text_input("Kata kunci", placeholder="ibox, garansi, lecet…  (pisahkan dengan koma)",
                         icon=":material/search:", key="q_cari", on_change=_reset_hal)
        urut = b.selectbox("Urutkan", ["Suka terbanyak", "Terbaru", "Terlama", "Terpanjang", "Terpendek"],
                           key="urut_cari", on_change=_reset_hal)
        per = c.selectbox("Baris", [10, 20, 50], key="per_cari", on_change=_reset_hal)
        d = dft
        kws = [k.strip().lower() for k in q.split(",") if k.strip()]
        if kws:
            d = d[d["Ulasan_Clean"].apply(lambda s: any(k in s for k in kws))]
        kol, asc = {"Suka terbanyak": ("Suka", False), "Terbaru": ("Waktu_Ulasan", False),
                    "Terlama": ("Waktu_Ulasan", True), "Terpanjang": ("Panjang", False),
                    "Terpendek": ("Panjang", True)}[urut]
        d = d.sort_values(kol, ascending=asc)
        n_hal = max(1, int(np.ceil(len(d) / per)))
        if ss.get("hal_cari", 1) > n_hal:
            ss.hal_cari = 1
        cnt = Counter(d["Kategori"])
        pecah = "".join(f'<span class="bdg"><i style="background:{WARNA_KAT[k]}"></i>{k} · {cnt.get(k, 0)}</span>'
                        for k in ["Detail", "Singkat"])
        md(f'<div class="ud" style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;margin:6px 0 4px">'
           f'<div style="font-size:.92rem;color:#4A4A55"><b class="hl" style="font-size:1.05rem">{len(d)}</b> ulasan cocok</div>'
           f'<div class="ud-chips">{pecah}</div></div>')
        if d.empty:
            md(kosong_box("Tidak ada ulasan yang memuat kata kunci tersebut.", "search"))
        else:
            hal = ss.get("hal_cari", 1)
            mulai = (hal - 1) * per
            tabel_ulasan(d.iloc[mulai:mulai + per], kws)
            p1, p2, p3 = st.columns([2.2, .9, 1.1], vertical_alignment="center")
            p1.caption(f"Menampilkan {mulai + 1}–{min(mulai + per, len(d))} dari {len(d)} ulasan · "
                       f"halaman {hal} dari {n_hal}")
            p2.number_input("Halaman", 1, n_hal, step=1, key="hal_cari", label_visibility="collapsed")
            p3.download_button("Unduh CSV", d[["Waktu_Ulasan", "Ulasan_Clean", "Kategori", "Panjang", "Suka"]].to_csv(index=False),
                               "hasil_cari_ulasan.csv", "text/csv", icon=":material/download:", width="stretch")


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
        "overview": hal_overview, "waktu": hal_waktu, "isi": hal_isi,
        "model": hal_model, "insight": hal_insight, "cari": hal_cari,
    }[HAL[IDX][0]]()
    nav_bawah()
