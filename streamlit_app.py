"""
Unboxing Data – Dashboard Ulasan iPhone 15 128GB Pink (Shopee)
Kelompok 2 · Pengantar Sains Data

Jalankan:  streamlit run app.py
"""
import time
from collections import Counter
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

st.set_page_config(page_title="Unboxing Data", page_icon="📱", layout="wide")

# ----------------------------------------------------------------------------
# Konstanta & gaya
# ----------------------------------------------------------------------------
DATA_PATH = Path(__file__).parent / "data" / "ShopeeClean_final.xlsx"
PINK, PINK_MUDA, ABU = "#D81B60", "#F48FB1", "#C4C4C4"
WARNA_KAT = {"Detail": PINK, "Singkat": PINK_MUDA, "Tanpa teks": ABU}
URUTAN_KAT = ["Detail", "Singkat", "Tanpa teks"]
ASPEK = {"Kinerja_Produk": "Kinerja", "Fitur_Terbaik": "Fitur", "Sepadan_Harga": "Harga"}
BULAN = ["Jan", "Feb", "Mar", "Apr", "Mei", "Jun", "Jul", "Agu", "Sep", "Okt", "Nov", "Des"]
SEED = 42  # seed pembagian data latih/uji

# Stopwords: kata sambung & kata umum yang tidak membawa makna topik.
STOPWORDS = set("""
dan di nya dengan banget ini hp juga tapi ga yg ya bgt ke sudah tidak bisa untuk aku an udah pas aja
sama karna dari yang jadi tp karena gak lagi sekali dgn mau jg sih buat selalu cuma pake setelah udh
was the and is it to of for in my a i so tapi saya kak kakak min admin itu ada2 ada-ada lah dong deh kok
nih tuh kan pun lebih masih belum akan bakal biar kalau kalo klo trus terus juga jga sdh blm krn krna
dr dlm dalam pada oleh atau sebagai bahwa agar supaya hanya cuman cmn kali2 bgt2 bgtt bngt bngtt
utk tuk sm smpe deg sy gw gue aq ak km kamu dia mereka kita kami kalian nya2 jd jdi lg lgi trs
""".split())
STOPWORDS -= {"ada", "kali", "sampe"}  # tetap dihitung, sesuai laporan R

st.markdown(
    f"""
<style>
  .block-container {{padding-top: 3.5rem; max-width: 1100px;}}
  .eyebrow {{color:{PINK}; font-size:.78rem; font-weight:700; letter-spacing:.08em; text-transform:uppercase; margin-bottom:-.4rem}}
  .sub {{color:#777; margin-top:-.6rem; margin-bottom:1rem}}
  .callout {{background:#FCE4EC; border-radius:12px; padding:14px 18px; margin:6px 0 18px 0; line-height:1.55}}
  .callout b.label {{color:{PINK}; font-size:.75rem; letter-spacing:.08em; margin-right:12px}}
  .hl {{color:{PINK}; font-weight:700}}
  .card {{border:1px solid #eee; border-radius:12px; padding:14px 18px; height:100%}}
  .card .k {{color:#777; font-size:.85rem}}
  .card .v {{font-size:2.2rem; font-weight:800; line-height:1.2}}
  .card .v small {{font-size:1rem; color:#888; font-weight:600}}
  .card .d {{color:#888; font-size:.82rem}}
  .badge {{display:inline-block; padding:2px 10px; border-radius:999px; font-size:.75rem; font-weight:600; color:white}}
  .quote {{background:#F7F7F7; border-radius:10px; padding:14px 18px; line-height:1.6}}
  table.rev {{width:100%; border-collapse:collapse; font-size:.9rem}}
  table.rev th {{text-align:left; color:#888; font-weight:600; font-size:.75rem; border-bottom:1px solid #ddd; padding:6px}}
  table.rev td {{border-bottom:1px solid #eee; padding:8px 6px; vertical-align:top}}
</style>
""",
    unsafe_allow_html=True,
)


# ----------------------------------------------------------------------------
# Helper format & komponen
# ----------------------------------------------------------------------------
def fnum(x, d=0):
    """Format angka gaya Indonesia: 1.234,5"""
    s = f"{x:,.{d}f}"
    return s.replace(",", "X").replace(".", ",").replace("X", ".")


def tgl(ts):
    return f"{ts.day} {BULAN[ts.month - 1]} {ts.year}"


def header(no, judul, sub, eyebrow):
    st.markdown(f'<div class="eyebrow">{no} · {eyebrow}</div>', unsafe_allow_html=True)
    st.markdown(f"## {judul}")
    st.markdown(f'<div class="sub">{sub}</div>', unsafe_allow_html=True)


def callout(html, label="TEMUAN UTAMA"):
    st.markdown(f'<div class="callout"><b class="label">{label}</b>{html}</div>', unsafe_allow_html=True)


def card(label, value, desc="", unit="", accent=False):
    color = PINK if accent else "#1A1A1A"
    st.markdown(
        f'<div class="card"><div class="k">{label}</div>'
        f'<div class="v" style="color:{color}">{value}<small>{unit}</small></div>'
        f'<div class="d">{desc}</div></div>',
        unsafe_allow_html=True,
    )


def badge(kat):
    return f'<span class="badge" style="background:{WARNA_KAT[kat]}">{kat}</span>'


def gaya(fig, h=360, legend=True):
    fig.update_layout(
        template="plotly_white",
        height=h,
        margin=dict(l=10, r=10, t=30, b=10),
        legend=dict(orientation="h", y=1.08, x=0, traceorder="normal") if legend else None,
        showlegend=legend,
        font=dict(size=12),
        hoverlabel=dict(bgcolor="white"),
    )
    return fig


def bulan_label(periods):
    return [f"{BULAN[p.month - 1]} {str(p.year)[2:]}" for p in periods]


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
def cari_file_data():
    """Cari file Excel di beberapa lokasi umum (folder data/, folder aplikasi, folder kerja)."""
    base = Path(__file__).parent
    kandidat = [DATA_PATH, base / "ShopeeClean_final.xlsx", Path.cwd() / "data" / "ShopeeClean_final.xlsx",
                Path.cwd() / "ShopeeClean_final.xlsx"]
    for p in kandidat:
        if p.exists():
            return p
    # nama file berbeda? ambil .xlsx pertama yang namanya memuat "shopee"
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
               "atau simpan file itu di folder `data/` pada repo GitHub agar dimuat otomatis.")
    _up = st.file_uploader("Unggah ShopeeClean_final.xlsx", type=["xlsx"])
    if _up is None:
        st.stop()
    df_all = load_data(_up)
MEDIAN = float(df_all.loc[df_all["Ada_Teks"], "Panjang"].median())
if "ambang" not in st.session_state:
    st.session_state.ambang = int(MEDIAN)
df_all["Kategori"] = kategori(df_all, st.session_state.ambang)
ALL_MONTHS = pd.period_range(df_all["Bulan"].min(), df_all["Bulan"].max(), freq="M")

# ----------------------------------------------------------------------------
# Sidebar: navigasi + filter global
# ----------------------------------------------------------------------------
HALAMAN = [
    "01 · Ringkasan Proyek",
    "02 · Data & Preprocessing",
    "03 · Overview",
    "04 · Waktu & Panjang",
    "05 · Isi Ulasan",
    "06 · Model Prediksi",
    "07 · Insight & Rekomendasi",
    "08 · Lampiran: Cari Ulasan",
]
with st.sidebar:
    st.markdown(f"### 📱 Unboxing Data\n<span style='color:#888'>Analisis ulasan iPhone 15 128GB Pink · Shopee</span>",
                unsafe_allow_html=True)
    halaman = st.radio("Halaman", HALAMAN, label_visibility="collapsed")
    st.divider()
    st.markdown("**Filter** · berlaku di halaman 03, 04, 05, 08")
    dmin, dmax = df_all["Waktu_Ulasan"].min().date(), df_all["Waktu_Ulasan"].max().date()
    rentang = st.date_input("Rentang tanggal", (dmin, dmax), min_value=dmin, max_value=dmax)
    tahun_ops = sorted(df_all["Tahun"].unique())
    tahun = st.multiselect("Tahun", tahun_ops, default=tahun_ops)
    kat = st.multiselect("Kategori ulasan", URUTAN_KAT, default=URUTAN_KAT)
    st.caption(f"Ambang Detail: **{st.session_state.ambang} karakter** (ubah di halaman 04)")
    st.divider()
    st.caption("Kelompok 2 · Pengantar Sains Data")

if isinstance(rentang, (tuple, list)) and len(rentang) == 2:
    t0, t1 = pd.Timestamp(rentang[0]), pd.Timestamp(rentang[1]) + pd.Timedelta(days=1)
else:
    t0, t1 = pd.Timestamp(dmin), pd.Timestamp(dmax) + pd.Timedelta(days=1)
df = df_all[
    (df_all["Waktu_Ulasan"] >= t0) & (df_all["Waktu_Ulasan"] < t1)
    & df_all["Tahun"].isin(tahun) & df_all["Kategori"].isin(kat)
].copy()
dft = df[df["Ada_Teks"]]  # ulasan berteks (terfilter)


def kosong():
    if df.empty:
        st.warning("Tidak ada ulasan yang cocok dengan filter. Longgarkan filter di sidebar.")
        st.stop()


# ============================================================================
# 01 · RINGKASAN PROYEK
# ============================================================================
def hal_01():
    n, nt = len(df_all), int(df_all["Ada_Teks"].sum())
    st.markdown(f'<div class="eyebrow">01 · Ringkasan Proyek</div>', unsafe_allow_html=True)
    st.markdown(f"# {fnum(n)} ulasan pembeli, <span style='color:{PINK}'>apa yang mereka pedulikan?</span>",
                unsafe_allow_html=True)
    st.markdown(
        f"Kami mengumpulkan ulasan iPhone 15 128GB Pink di Shopee yang ditulis antara "
        f"**{tgl(df_all['Waktu_Ulasan'].min())}** dan **{tgl(df_all['Waktu_Ulasan'].max())}**, "
        "membersihkannya di R, lalu menganalisis siapa yang menulis, kapan, apa isinya, "
        "dan apakah panjang ulasan bisa diprediksi."
    )
    c = st.columns(4)
    with c[0]: card("Ulasan bersih", fnum(n), "dari <b>1.000</b> baris hasil scraping", accent=True)
    with c[1]: card("Variabel inti", "8", "diseleksi dari <b>20</b> variabel mentah")
    with c[2]: card("Ulasan berisi teks", fnum(nt), f"<b>{fnum(nt / n * 100, 1)}%</b> dari seluruh ulasan")
    with c[3]: card("Median panjang ulasan", fnum(MEDIAN), "batas ulasan Detail dan Singkat", unit=" karakter")
    st.write("")
    a, b, c2 = st.columns(3)
    with a:
        st.markdown(f'<div class="card"><div class="eyebrow">Tujuan</div><br>Memahami bagaimana konsumen menilai '
                    'iPhone 15 Pink di Shopee, dan bagaimana aspek penilaian (kinerja, fitur, kesepadanan harga) '
                    'berkaitan dengan karakteristik ulasan yang ditulis.</div>', unsafe_allow_html=True)
    with b:
        st.markdown('<div class="card"><div class="eyebrow">Objek & Sumber</div><br>Produk: Apple iPhone 15 128GB Pink'
                    '<br>Platform: Shopee Indonesia<br>Tautan: ipb.link/sumber-psd-kel2</div>', unsafe_allow_html=True)
    with c2:
        st.markdown('<div class="card"><div class="eyebrow">Metode Pengumpulan</div><br>Web scraping dengan Instant '
                    'Data Scraper<br>Unit observasi: 1 baris = 1 ulasan<br>Pembersihan & analisis di R</div>',
                    unsafe_allow_html=True)
    st.write("")
    st.markdown("#### Cara membaca dashboard")
    st.caption("Halaman disusun sebagai alur cerita: data → pola → isi → model → kesimpulan")
    c = st.columns(4)
    info = [
        ("FILTER", "Persempit data", "Tanggal, tahun, dan kategori di sidebar mengubah halaman 03, 04, 05, dan 08."),
        ("KLIK", "Jelajahi grafik", "Klik titik pada grafik sebar atau pilih kata untuk membaca ulasan asli."),
        ("SIMULASI", "Uji asumsi", "Geser ambang Detail, putar tren per tahun, dan coba kalkulator model."),
        ("SUMBER", "Cek angka", "Setiap angka dihitung langsung dari file data bersih."),
    ]
    for col, (k, j, t) in zip(c, info):
        with col:
            st.markdown(f'<div class="card"><div class="k">{k}</div><b>{j}</b><div class="d">{t}</div></div>',
                        unsafe_allow_html=True)
    st.write("")
    with st.expander("Kamus 8 variabel inti"):
        st.table(pd.DataFrame({
            "Variabel": ["Waktu_Ulasan", "Kinerja_Produk", "Fitur_Terbaik", "Sepadan_Harga", "Jumlah_Suka",
                         "Ulasan_Clean", "Token_Ulasan", "Respon_Penjual"],
            "Tipe": ["Tanggal", "Teks", "Teks", "Teks", "Angka", "Teks", "Teks", "Teks"],
            "Keterangan": [
                "Tanggal ulasan ditulis",
                "Isian aspek kinerja produk (opsional)",
                "Isian aspek fitur terbaik (opsional)",
                "Isian aspek kesepadanan harga (opsional)",
                "Jumlah pengguna yang menyukai ulasan; kosong = 0",
                "Teks ulasan setelah dibersihkan",
                "Ulasan dipecah menjadi token kata",
                "Balasan penjual terhadap ulasan",
            ],
        }).set_index("Variabel"))


# ============================================================================
# 02 · DATA & PREPROCESSING  (seluruh data)
# ============================================================================
def hal_02():
    header("02", "Dari data mentah ke data siap analisis",
           "Bagaimana hasil scraping dibersihkan, berapa yang tersisa, dan seberapa lengkap tiap variabel. "
           "Halaman ini memakai seluruh data (tidak terpengaruh filter).", "Data & Preprocessing")
    n, nt = len(df_all), int(df_all["Ada_Teks"].sum())
    callout(f"<span class='hl'>1.000</span> baris mentah menjadi <span class='hl'>{fnum(n)}</span> baris bersih "
            f"setelah <span class='hl'>{1000 - n}</span> duplikat dihapus; seluruh <span class='hl'>{nt}</span> "
            "ulasan berteks tetap utuh.")
    c = st.columns(4)
    with c[0]: card("Baris data", f"1.000 → {fnum(n)}", "mentah → bersih")
    with c[1]: card("Variabel", "20 → 8", "setelah seleksi variabel")
    with c[2]: card("Duplikat dihapus", str(1000 - n), "seluruhnya ulasan tanpa teks", accent=True)
    with c[3]: card("Ulasan berteks", str(nt), "tidak ada yang terhapus")

    st.markdown("#### Alur pengolahan data")
    st.caption("Dikerjakan di R dengan readxl, dplyr, stringr, dan lubridate")
    langkah = [
        ("01", "Scraping", "1.000 ulasan × 20 variabel dari Shopee"),
        ("02", "Pisah aspek", "Label & nilai aspek menjadi 3 kolom: kinerja, fitur, harga"),
        ("03", "Waktu & suka", "Tanggal diseragamkan; “5,7RB” jadi angka; “Membantu?” jadi kosong"),
        ("04", "Bersihkan teks", "Hapus emoji, simbol, spasi berlebih; buat token kata"),
        ("05", "Hapus duplikat", "70 baris ganda dibuang dengan distinct()"),
        ("HASIL", "Data bersih", f"{n} baris × 8 variabel"),
    ]
    c = st.columns(6)
    for col, (no, j, t) in zip(c, langkah):
        bg = "#FCE4EC" if no == "HASIL" else "white"
        with col:
            st.markdown(f'<div class="card" style="background:{bg}"><div class="k">{no}</div><b>{j}</b>'
                        f'<div class="d">{t}</div></div>', unsafe_allow_html=True)

    st.markdown("#### Kelengkapan tiap variabel")
    st.caption("Persentase baris kosong pada data bersih")
    cols = ["Fitur_Terbaik", "Sepadan_Harga", "Jumlah_Suka", "Kinerja_Produk", "Ulasan_Clean", "Waktu_Ulasan"]
    miss = (df_all[cols].isna().mean() * 100).sort_values()
    fig = go.Figure(go.Bar(
        x=miss.values, y=miss.index, orientation="h",
        marker_color=[PINK if v > 50 else PINK_MUDA for v in miss.values],
        text=[f"{fnum(v, 1)}%" for v in miss.values], textposition="outside",
        hovertemplate="%{y}: %{x:.1f}% kosong<extra></extra>",
    ))
    fig.update_xaxes(range=[0, 110], ticksuffix="%")
    st.plotly_chart(gaya(fig, 280, legend=False), width="stretch")

    st.markdown("#### Seleksi variabel")
    st.caption("Metode filtering · uji Chi-Square · kriteria p-value < 0,05")
    a, b = st.columns(2)
    with a:
        st.markdown('<div class="card" style="background:#FCE4EC"><b style="color:#D81B60;font-size:1.3rem">8 dipertahankan</b>'
                    '<div class="d">Waktu_Ulasan · Kinerja_Produk · Fitur_Terbaik · Sepadan_Harga · Jumlah_Suka · '
                    'Ulasan_Clean · Token_Ulasan · Respon_Penjual</div></div>', unsafe_allow_html=True)
    with b:
        st.markdown('<div class="card" style="background:#F7F7F7"><b style="font-size:1.3rem">12 dihapus</b>'
                    '<div class="d">URL & foto profil, username, label aspek 1–3, foto & video ulasan, durasi video'
                    '</div></div>', unsafe_allow_html=True)
    st.write("")
    callout("Aspek fitur dan harga hampir selalu kosong, jadi analisis aspek lebih bertumpu pada aspek kinerja. "
            "Kosong pada Jumlah_Suka berarti ulasan belum disukai siapa pun dan dibaca sebagai 0. Token_Ulasan "
            "identik dengan Ulasan_Clean; Respon_Penjual tidak dimuat di dashboard.", "💡 APA ARTINYA")


# ============================================================================
# 03 · OVERVIEW  (terfilter)
# ============================================================================
def grafik_tren(d, mode, sorot=None):
    g = d.groupby("Bulan").agg(n=("Kategori", "size"),
                               det=("Kategori", lambda s: (s == "Detail").sum()),
                               teks=("Ada_Teks", "sum")).reindex(ALL_MONTHS, fill_value=0)
    if sorot is not None:
        g.loc[[p for p in g.index if p.year != sorot]] = np.nan
    if mode == "Jumlah":
        y, sfx, ht = g["n"], "", "%{x}<br><b>%{y:.0f} ulasan</b><extra></extra>"
    else:
        y = g["det"] / g["teks"].replace(0, np.nan) * 100
        sfx, ht = "%", "%{x}<br><b>%{y:.1f}% Detail</b> dari ulasan berteks<extra></extra>"
    x = bulan_label(g.index)
    fig = go.Figure(go.Scatter(x=x, y=y, mode="lines+markers", line=dict(color=PINK, width=2.5),
                               fill="tozeroy", fillcolor="rgba(216,27,96,.10)", hovertemplate=ht,
                               connectgaps=False))
    if y.notna().any():
        i = int(np.nanargmax(y.values))
        fig.add_annotation(x=x[i], y=y.iloc[i], text=f"{x[i]} · {fnum(y.iloc[i], 0 if mode == 'Jumlah' else 1)}{sfx}",
                           showarrow=False, yshift=14)
    fig.update_yaxes(ticksuffix=sfx, rangemode="tozero")
    fig.update_xaxes(categoryorder="array", categoryarray=x, nticks=12)
    return gaya(fig, 340, legend=False)


def hal_03():
    header("03", "Siapa yang menulis ulasan, dan kapan?",
           "Volume ulasan, proporsi pembeli yang menulis teks, dan pola waktu ulasan sesuai filter yang dipilih.",
           "Overview")
    kosong()
    n, nt = len(df), int(df["Ada_Teks"].sum())
    per_bulan = df.groupby("Bulan").size()
    puncak, npuncak = per_bulan.idxmax(), per_bulan.max()
    callout(f"Dari <span class='hl'>{fnum(n)}</span> ulasan, <span class='hl'>{fnum(nt / n * 100, 1)}%</span> menulis "
            f"teks. Bulan tersibuk adalah <span class='hl'>{BULAN[puncak.month - 1]} {puncak.year}</span> dengan "
            f"<span class='hl'>{npuncak}</span> ulasan.")
    asp = {nm: int(df[f"Isi_{nm}"].sum()) for nm in ASPEK.values()}
    c = st.columns(4)
    with c[0]: card("Total ulasan", fnum(n), "sesuai filter aktif", accent=True)
    with c[1]: card("Menulis teks", fnum(nt / n * 100, 1), f"<b>{nt}</b> pembeli menulis ulasan", unit="%")
    with c[2]: card("Median panjang", fnum(dft["Panjang"].median(), 1) if nt else "–", "pada ulasan berteks",
                    unit=" karakter")
    with c[3]: card("Isi aspek kinerja", str(asp["Kinerja"]), f"vs fitur <b>{asp['Fitur']}</b> dan harga <b>{asp['Harga']}</b>")

    st.write("")
    with st.container(border=True):
        a, b, c3 = st.columns([3, 1.4, 1.2])
        a.markdown("#### Tren ulasan per bulan")
        mode = b.segmented_control("Tampilan", ["Jumlah", "% Detail"], default="Jumlah",
                                   label_visibility="collapsed") or "Jumlah"
        putar = c3.button("▶ Putar per tahun", type="primary", width="stretch")
        ket = st.empty()
        slot = st.empty()
        if putar:
            for th in sorted(df["Tahun"].unique()):
                ket.caption(f"Menampilkan **{th}**")
                slot.plotly_chart(grafik_tren(df, mode, th), width="stretch", key=f"tren_{th}")
                time.sleep(1.3)
        ket.caption("Menampilkan **semua tahun** · arahkan kursor untuk detail")
        slot.plotly_chart(grafik_tren(df, mode), width="stretch", key="tren_all")

    with st.container(border=True):
        st.markdown("#### Menulis teks vs hanya menilai")
        st.caption("Ubah filter *Kategori ulasan* di sidebar untuk mempersempit seluruh dashboard")
        fig = go.Figure(go.Pie(labels=["Menulis teks", "Tanpa teks"], values=[nt, n - nt], hole=.62,
                               marker_colors=[PINK, ABU], sort=False, textinfo="none",
                               hovertemplate="%{label}: %{value} (%{percent})<extra></extra>"))
        fig.add_annotation(text=f"<b style='font-size:26px'>{fnum(nt / n * 100, 1)}%</b><br>menulis teks",
                           showarrow=False)
        st.plotly_chart(gaya(fig, 320), width="stretch")

    callout("Sebagian besar pembeli mau menulis ulasan, jadi teks ulasan cukup kaya untuk dianalisis. Lonjakan ulasan "
            "pada bulan tertentu kemungkinan terkait periode promo atau penjualan besar, bukan perubahan produk. "
            "Aspek kinerja jauh lebih sering diisi daripada fitur dan harga.", "💡 APA ARTINYA")


# ============================================================================
# 04 · WAKTU & PANJANG  (terfilter)
# ============================================================================
def tabel_ulasan(d, maks=40):
    rows = "".join(
        f"<tr><td style='white-space:nowrap'>{tgl(r.Waktu_Ulasan)}</td><td>{r.Ulasan_Clean}</td>"
        f"<td>{badge(r.Kategori)}</td><td style='text-align:right'>{int(r.Panjang)}</td>"
        f"<td style='text-align:right'>{fnum(r.Suka)}</td></tr>"
        for r in d.head(maks).itertuples()
    )
    st.markdown(f"<table class='rev'><tr><th>TANGGAL</th><th>ISI ULASAN</th><th>KATEGORI</th>"
                f"<th style='text-align:right'>PANJANG</th><th style='text-align:right'>SUKA</th></tr>{rows}</table>",
                unsafe_allow_html=True)


def hal_04():
    header("04", "Apakah ulasan makin singkat, dan apakah yang panjang lebih disukai?",
           "Komposisi ulasan Detail, Singkat, dan Tanpa Teks dari waktu ke waktu, serta hubungan panjang ulasan "
           "dengan jumlah suka.", "Waktu & Panjang")

    with st.container(border=True):
        a, b = st.columns([2, 1])
        with a:
            st.markdown("#### Ambang ulasan Detail")
            st.caption(f"Ulasan berteks dengan panjang ≥ ambang disebut Detail, sisanya Singkat. Laporan R memakai "
                       f"median data, yaitu **{int(MEDIAN)}** karakter. Geser untuk menguji seberapa sensitif hasilnya.")

            def _set():
                st.session_state.ambang = st.session_state._ambang
            st.slider("Ambang (karakter)", 20, 300, st.session_state.ambang, key="_ambang", on_change=_set)
        kosong()
        with b:
            nd, ns = int((dft["Kategori"] == "Detail").sum()), int((dft["Kategori"] == "Singkat").sum())
            card("Ulasan Detail", str(nd), "", accent=True)
            st.write("")
            card("Ulasan Singkat", str(ns), "")

    pdet = nd / max(nd + ns, 1) * 100
    m = dft[dft["Jumlah_Suka"].notna()]
    rho = spearmanr(m["Panjang"], m["Jumlah_Suka"]).statistic if len(m) > 2 else np.nan
    kuat = ("lemah" if abs(rho) < .3 else "sedang" if abs(rho) < .5 else "kuat") if not np.isnan(rho) else "–"
    arah = "positif" if rho > 0 else "negatif"
    callout(f"Pada ambang <span class='hl'>{st.session_state.ambang}</span> karakter, <span class='hl'>{fnum(pdet, 1)}%"
            f"</span> ulasan berteks tergolong Detail. Panjang ulasan dan jumlah suka berkorelasi "
            f"<span class='hl'>{arah} {kuat}</span> (ρ = <span class='hl'>{fnum(rho, 2)}</span>).")

    with st.container(border=True):
        st.markdown("#### Ulasan per bulan menurut kategori")
        st.caption("Kolom bertumpuk · arahkan kursor untuk detail")
        ct = pd.crosstab(df["Bulan"], df["Kategori"]).reindex(ALL_MONTHS, fill_value=0)
        x = bulan_label(ct.index)
        fig = go.Figure()
        for k in URUTAN_KAT:
            if k in ct:
                fig.add_bar(x=x, y=ct[k], name=k, marker_color=WARNA_KAT[k],
                            hovertemplate="%{x} · " + k + ": %{y}<extra></extra>")
        fig.update_layout(barmode="stack")
        fig.update_xaxes(categoryorder="array", categoryarray=x, nticks=12)
        st.plotly_chart(gaya(fig, 360), width="stretch")

    with st.container(border=True):
        st.markdown("#### Komposisi per tahun")
        ct = pd.crosstab(df["Tahun"], df["Kategori"], normalize="index") * 100
        fig = go.Figure()
        for k in URUTAN_KAT:
            if k in ct:
                fig.add_bar(y=ct.index.astype(str), x=ct[k], name=k, orientation="h", marker_color=WARNA_KAT[k],
                            text=[f"{v:.0f}%" if k == "Detail" else "" for v in ct[k]], textposition="inside",
                            hovertemplate="%{y} · " + k + ": %{x:.1f}%<extra></extra>")
        fig.update_layout(barmode="stack")
        fig.update_yaxes(autorange="reversed")
        fig.update_xaxes(ticksuffix="%", range=[0, 100])
        st.plotly_chart(gaya(fig, 260), width="stretch")

    with st.container(border=True):
        st.markdown("#### Panjang ulasan vs jumlah suka")
        st.caption("Skala log · hanya ulasan berteks yang mendapat suka · **klik titik** untuk membaca ulasan")
        fig = go.Figure()
        for k in ["Singkat", "Detail"]:
            s = m[m["Kategori"] == k]
            fig.add_scatter(x=s["Panjang"], y=s["Jumlah_Suka"], mode="markers", name=k,
                            marker=dict(color=WARNA_KAT[k], size=9, opacity=.8),
                            customdata=s.index, hovertemplate="%{x} karakter · %{y} suka<extra></extra>")
        fig.update_yaxes(type="log", title="jumlah suka", tickvals=[1, 10, 100, 1000, 10000],
                         ticktext=["1", "10", "100", "1.000", "10.000"])
        fig.update_xaxes(title="panjang ulasan (karakter)")
        ev = st.plotly_chart(gaya(fig, 400), width="stretch", on_select="rerun",
                             selection_mode="points", key="scatter_suka")
        pts = (ev or {}).get("selection", {}).get("points", []) if ev else []
        if pts:
            r = df_all.loc[pts[0]["customdata"]]
            st.markdown(f'<div class="quote">“{r.Ulasan_Clean}”<br><br>{badge(r.Kategori)} '
                        f'<span style="color:#888">{tgl(r.Waktu_Ulasan)} · {fnum(r.Suka)} suka · '
                        f'{int(r.Panjang)} karakter</span></div>', unsafe_allow_html=True)
        else:
            st.info("Klik sebuah titik untuk membaca ulasan aslinya.")

    callout(f"<b>Korelasi Spearman ρ = <span class='hl'>{fnum(rho, 2)}</span> (n = <span class='hl'>{len(m)}</span>).</b>"
            "<br>Ulasan yang lebih panjang cenderung mendapat lebih banyak suka. Namun ulasan dengan suka tertinggi "
            "kebanyakan berasal dari awal rilis, sehingga lama tayang ikut berperan. Korelasi ini bukan sebab-akibat.",
            "💡 APA ARTINYA")

    with st.container(border=True):
        st.markdown("#### Ulasan paling banyak disukai")
        st.caption("Perhatikan tanggalnya: sebagian besar dari masa awal rilis")
        tabel_ulasan(dft.sort_values("Suka", ascending=False), 8)


# ============================================================================
# 05 · ISI ULASAN  (terfilter)
# ============================================================================
def hitung_kata(series_kata):
    return Counter(w for ws in series_kata for w in ws if w not in STOPWORDS and len(w) > 1)


@st.cache_data
def awan_kata(freq_items):
    from wordcloud import WordCloud

    def warna(word, font_size, **kw):
        return PINK if font_size > 55 else ("#E5739F" if font_size > 30 else "#F2A7C3")

    wc = WordCloud(width=1000, height=420, background_color="white", max_words=70, prefer_horizontal=1.0,
                   color_func=warna, random_state=7, margin=6).generate_from_frequencies(dict(freq_items))
    return wc.to_array()


def hal_05():
    header("05", "Apa yang paling sering dibicarakan pembeli?",
           "Frekuensi kata setelah stopwords dibuang, tren kata tertentu, dan aspek penilaian yang diisi pembeli.",
           "Isi Ulasan")
    kosong()
    if dft.empty:
        st.warning("Filter saat ini tidak menyisakan ulasan berteks.")
        st.stop()
    freq = hitung_kata(dft["Kata"])
    top = freq.most_common(15)
    callout(f"Kata yang paling sering muncul adalah “<span class='hl'>{top[0][0]}</span>” "
            f"(<span class='hl'>{top[0][1]}</span> kali). Pembeli lebih menyoroti pengiriman, kondisi barang, "
            "dan keaslian daripada fitur teknis.")

    with st.container(border=True):
        st.markdown("#### Awan kata ulasan")
        st.caption("Ukuran = frekuensi")
        try:
            st.image(awan_kata(tuple(freq.most_common(70))), width="stretch")
        except ImportError:
            st.info("Paket `wordcloud` belum terpasang; tambahkan `wordcloud` ke requirements.txt.")

    with st.container(border=True):
        st.markdown("#### 15 kata teratas")
        st.caption("Setelah stopwords dibuang")
        w, v = zip(*top)
        fig = go.Figure(go.Bar(x=v, y=w, orientation="h", text=v, textposition="outside",
                               marker_color=[PINK if i < 3 else PINK_MUDA for i in range(len(w))],
                               hovertemplate="%{y}: %{x} kali<extra></extra>"))
        fig.update_yaxes(autorange="reversed")
        st.plotly_chart(gaya(fig, 430, legend=False), width="stretch")

    with st.container(border=True):
        a, b = st.columns([2, 1])
        a.markdown("#### Pelacak kata")
        a.caption("Persentase ulasan berteks yang memuat kata tersebut, per bulan")
        preset = ["ibox", "original", "aman", "cepat", "garansi", "lecet", "segel", "mulus"]
        pilih = st.pills("Kata cepat", preset, default="lecet", label_visibility="collapsed")
        ketik = b.text_input("KATA", value="", placeholder="ketik kata lain…")
        kata = (ketik.strip().lower() or pilih or "aman")
        ada = dft["Kata"].apply(lambda ws: kata in ws)
        g = dft.assign(ada=ada).groupby("Bulan")["ada"].mean().reindex(ALL_MONTHS) * 100
        x = bulan_label(g.index)
        fig = go.Figure(go.Scatter(x=x, y=g.fillna(0), mode="lines+markers", line=dict(color=PINK, width=2.5),
                                   hovertemplate="%{x}: %{y:.1f}%<extra></extra>"))
        fig.update_yaxes(ticksuffix="%", rangemode="tozero")
        fig.update_xaxes(categoryorder="array", categoryarray=x, nticks=12)
        st.plotly_chart(gaya(fig, 300, legend=False), width="stretch")

    k = int(ada.sum())
    callout(f"<b>“<span class='hl'>{kata}</span>” muncul di <span class='hl'>{k}</span> dari {len(dft)} ulasan berteks "
            f"(<span class='hl'>{fnum(k / len(dft) * 100, 1)}%</span>).</b><br>Gunakan pelacak untuk melihat apakah "
            "topik tertentu, misalnya keaslian (“ibox”, “original”) atau kondisi barang (“lecet”, “mulus”), makin "
            "sering atau makin jarang dibahas.", "🔍 KATA YANG DILACAK")
    if k:
        c1, c2 = st.columns([4, 1])
        c1.markdown("**Contoh ulasan**")
        if c2.button("🔀 Acak", width="stretch") or st.session_state.get("_kata") != kata:
            st.session_state._kata = kata
            st.session_state._contoh = int(np.random.choice(dft[ada].index))
        idx = st.session_state._contoh if st.session_state._contoh in dft[ada].index else dft[ada].index[0]
        r = df_all.loc[idx]
        teks = r.Ulasan_Clean.replace(kata, f"<span class='hl'>{kata}</span>")
        st.markdown(f'<div class="quote">“{teks}”<br><br>{badge(r.Kategori)} <span style="color:#888">'
                    f'{tgl(r.Waktu_Ulasan)} · {fnum(r.Suka)} suka · {int(r.Panjang)} karakter</span></div>',
                    unsafe_allow_html=True)
    st.write("")

    with st.container(border=True):
        st.markdown("#### Aspek yang diisi")
        st.caption("Jumlah ulasan yang mengisi tiap aspek")
        asp = pd.Series({nm: df[f"Isi_{nm}"].sum() for nm in ASPEK.values()}).sort_values(ascending=False)
        fig = go.Figure(go.Bar(x=asp.values, y=asp.index, orientation="h",
                               marker_color=[PINK] + [PINK_MUDA] * 2,
                               text=[f"{v} ({fnum(v / len(df) * 100, 1)}%)" for v in asp.values],
                               textposition="outside"))
        fig.update_yaxes(autorange="reversed")
        fig.update_xaxes(range=[0, asp.max() * 1.25])
        st.plotly_chart(gaya(fig, 220, legend=False), width="stretch")

    with st.container(border=True):
        st.markdown("#### Kategori menurut jumlah aspek")
        st.caption("Komposisi 100%")
        grp = df["Jumlah_Aspek"].map({0: "0 aspek", 1: "1 aspek"}).fillna("2–3 aspek")
        ct = pd.crosstab(grp, df["Kategori"], normalize="index") * 100
        fig = go.Figure()
        for kk in URUTAN_KAT:
            if kk in ct:
                fig.add_bar(y=ct.index, x=ct[kk], name=kk, orientation="h", marker_color=WARNA_KAT[kk],
                            text=[f"{v:.0f}%" if kk == "Detail" else "" for v in ct[kk]], textposition="inside",
                            hovertemplate="%{y} · " + kk + ": %{x:.1f}%<extra></extra>")
        fig.update_layout(barmode="stack")
        fig.update_yaxes(autorange="reversed")
        fig.update_xaxes(ticksuffix="%", range=[0, 100])
        st.plotly_chart(gaya(fig, 240), width="stretch")

    isi = df["Jumlah_Aspek"] > 0
    def _p(mask, num):
        return (num[mask].mean() * 100) if mask.any() else np.nan
    v = [
        _p(isi, df["Ada_Teks"]),
        _p(isi & df["Ada_Teks"], df["Kategori"] == "Detail"),
        _p(~isi, df["Ada_Teks"]),
        _p(~isi & df["Ada_Teks"], df["Kategori"] == "Detail"),
    ]
    with st.container(border=True):
        st.markdown("#### Pengisi aspek vs bukan")
        st.caption("% menulis teks dan % Detail (dari yang berteks)")
        lbl = ["Mengisi ≥1 aspek · menulis teks", "Mengisi ≥1 aspek · Detail (dari berteks)",
               "Tidak mengisi aspek · menulis teks", "Tidak mengisi aspek · Detail (dari berteks)"]
        fig = go.Figure(go.Bar(x=v, y=lbl, orientation="h", marker_color=[PINK, PINK, ABU, ABU],
                               text=[f"{fnum(x, 1)}%" for x in v], textposition="outside"))
        fig.update_yaxes(autorange="reversed")
        fig.update_xaxes(range=[0, 110], ticksuffix="%")
        st.plotly_chart(gaya(fig, 240, legend=False), width="stretch")
    callout(f"Pengisi aspek menulis teks <span class='hl'>{fnum(v[0], 1)}%</span> vs <span class='hl'>{fnum(v[2], 1)}%"
            f"</span> pada yang tidak mengisi. Di antara yang berteks, porsi Detail-nya <span class='hl'>{fnum(v[1], 1)}%"
            f"</span> vs <span class='hl'>{fnum(v[3], 1)}%</span>. Mengisi aspek jauh lebih berkaitan dengan "
            "<b>mau menulis atau tidak</b> daripada dengan <b>seberapa panjang</b> tulisannya.", "💡 APA ARTINYA")


# ============================================================================
# 06 · MODEL PREDIKSI  (seluruh data, ambang = median)
# ============================================================================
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

    # Odds ratio & simulasi memakai model yang dilatih pada seluruh ulasan berteks (sama seperti laporan R);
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


def plot_cm(cm, judul):
    with st.container(border=True):
        st.markdown(f"#### Confusion matrix · {judul}")
        st.caption("Data uji · diagonal = tebakan benar")
        fig = go.Figure(go.Heatmap(z=cm, x=["Ditebak Detail", "Ditebak Singkat"], y=["Aktual Detail", "Aktual Singkat"],
                                   colorscale=[[0, "#FCE4EC"], [1, PINK]], showscale=False, text=cm,
                                   texttemplate="<b>%{text}</b>", textfont=dict(size=22), xgap=6, ygap=6,
                                   hovertemplate="%{y} · %{x}: %{z}<extra></extra>"))
        fig.update_yaxes(autorange="reversed")
        fig.update_xaxes(side="top")
        st.plotly_chart(gaya(fig, 260, legend=False), width="stretch")


def hal_06():
    header("06", "Bisakah panjang ulasan diprediksi?",
           "Klasifikasi ulasan berteks menjadi Detail atau Singkat berdasarkan aspek yang diisi dan tahun ulasan. "
           "Model dilatih sekali dengan ambang = median data dan tidak terpengaruh filter.", "Model Prediksi")
    M = latih_model()
    s, sd = M["skor_lr"], M["skor_dt"]
    callout(f"Regresi logistik mencapai akurasi <span class='hl'>{fnum(s['Akurasi'], 1)}%</span>, dibandingkan tebakan "
            f"mayoritas (<span class='hl'>{fnum(M['mayoritas'], 1)}%</span>). Aspek dan tahun bukan penentu kuat "
            "panjang ulasan.")
    c = st.columns(4)
    info = [("TARGET", f"<b>Detail vs Singkat</b> · {M['n_tr']} data latih, {M['n_te']} data uji (70/30, stratified)"),
            ("FITUR", "Isi aspek kinerja, fitur, harga, dan tahun ulasan (2023 sebagai acuan)"),
            ("METODE", "Regresi logistik (utama) dan decision tree kedalaman 3 (pembanding)"),
            ("TIDAK DIPAKAI", "Panjang dan kata ulasan, karena target dibuat dari panjang teks (mencegah data leakage)")]
    for col, (k, t) in zip(c, info):
        with col:
            st.markdown(f'<div class="card"><div class="eyebrow">{k}</div><br>{t}</div>', unsafe_allow_html=True)
    st.write("")
    c = st.columns(4)
    with c[0]: card("Akurasi", fnum(s["Akurasi"], 1), f"vs tebakan mayoritas <b>{fnum(M['mayoritas'], 1)}%</b>", "%", True)
    with c[1]: card("Presisi", fnum(s["Presisi"], 1), "tebakan Detail yang benar", "%")
    with c[2]: card("Recall", fnum(s["Recall"], 1), "ulasan Detail yang tertangkap", "%")
    with c[3]: card("F1-score", fnum(s["F1"], 1), "keseimbangan presisi & recall", "%")

    st.write("")
    with st.container(border=True):
        st.markdown("#### Pengaruh tiap fitur (odds ratio)")
        st.caption("Titik = odds ratio · garis = selang kepercayaan 95% · garis putus = 1 (tidak berpengaruh) · "
                   "titik kosong = tidak signifikan")
        o = M["orr"].copy()
        o.index = NAMA_FITUR
        fig = go.Figure()
        for nm, r in o.iterrows():
            sig = r.p < 0.05
            fig.add_scatter(x=[r.lo, r.hi], y=[nm, nm], mode="lines", line=dict(color=PINK_MUDA, width=3),
                            hoverinfo="skip", showlegend=False)
            fig.add_scatter(x=[r.OR], y=[nm], mode="markers", showlegend=False,
                            marker=dict(size=13, color=PINK if sig else "white", line=dict(color=PINK, width=2.5)),
                            hovertemplate=f"{nm}<br>OR = {r.OR:.2f} (95% CI {r.lo:.2f}–{r.hi:.2f})<br>p = {r.p:.3f}"
                                          "<extra></extra>")
        fig.add_vline(x=1, line_dash="dash", line_color="#888")
        fig.update_xaxes(type="log", tickvals=[.25, .5, 1, 2, 4, 8])
        fig.update_yaxes(autorange="reversed")
        st.plotly_chart(gaya(fig, 330, legend=False), width="stretch")
        k = o.iloc[0]
        st.caption(f"Odds ratio isi aspek kinerja = **{fnum(k.OR, 2)}** (95% CI {fnum(k.lo, 2)}–{fnum(k.hi, 2)}, "
                   f"p = {fnum(k.p, 3)}): "
                   f"**{'signifikan' if k.p < .05 else 'tidak signifikan'}** pada α = 0,05.")

    with st.container(border=True):
        st.markdown("#### Simulasi prediksi")
        st.caption("Pilih karakteristik pembeli untuk melihat peluang ulasan Detail menurut regresi logistik")
        a = st.checkbox("Mengisi aspek kinerja")
        b = st.checkbox("Mengisi aspek fitur terbaik")
        c3 = st.checkbox("Mengisi aspek sepadan harga")
        th = st.selectbox("Tahun ulasan", [2023, 2024, 2025, 2026], index=2)
        x = pd.DataFrame([[1, int(a), int(b), int(c3), int(th == 2024), int(th == 2025), int(th == 2026)]],
                         columns=["const"] + FITUR)
        p = float(M["logit"].predict(x)[0]) * 100
        st.markdown(f"<div style='font-size:3rem;font-weight:800;color:{PINK}'>{fnum(p, 1)}%</div>",
                    unsafe_allow_html=True)
        st.progress(p / 100)
        st.caption(f"Peluang ulasan ini tergolong Detail. Model menebak: **{'Detail' if p >= 50 else 'Singkat'}** "
                   "(batas 50%).")

    a, b = st.columns(2)
    with a: plot_cm(M["cm_lr"], "regresi logistik")
    with b: plot_cm(M["cm_dt"], "decision tree")

    with st.container(border=True):
        st.markdown("#### Perbandingan model")
        st.caption("Persen, pada data uji")
        tb = pd.DataFrame([s, sd], index=["Regresi logistik", "Decision tree"]).map(lambda v: fnum(v, 1))
        st.table(tb)
    callout("Kedua model hanya sedikit lebih baik daripada menebak kelas terbanyak, dan selang kepercayaan odds ratio "
            "semua fitur memotong 1. Artinya, mengisi aspek atau tahun ulasan tidak cukup untuk menebak apakah "
            "seseorang akan menulis ulasan panjang. Faktor lain, seperti isi pengalaman pembeli, kemungkinan lebih "
            "menentukan.", "💡 APA ARTINYA")


# ============================================================================
# 07 · INSIGHT & REKOMENDASI  (seluruh data)
# ============================================================================
def hal_07():
    header("07", "Enam temuan utama dan apa yang perlu dilakukan",
           "Rangkuman dari seluruh analisis. Halaman ini memakai seluruh data (tidak terpengaruh filter).",
           "Insight & Rekomendasi")
    d = df_all.copy()
    d["Kategori"] = kategori(d, MEDIAN)
    n, nt = len(d), int(d["Ada_Teks"].sum())
    kata, jml = hitung_kata(d.loc[d["Ada_Teks"], "Kata"]).most_common(1)[0]
    asp = {nm: int(d[f"Isi_{nm}"].sum()) for nm in ASPEK.values()}
    dt = d[d["Ada_Teks"]]
    pdet = dt.groupby("Tahun")["Kategori"].apply(lambda s: (s == "Detail").mean() * 100)
    isi = d["Jumlah_Aspek"] > 0
    M = latih_model()
    temuan = [
        (f"{fnum(nt / n * 100, 1)}%", "Mayoritas mau bercerita",
         f"{nt} dari {n} pembeli menulis ulasan teks, bukan sekadar memberi penilaian.", True),
        (f"“{kata}”", "Rasa aman nomor satu",
         f"Kata terbanyak ({jml}×), disusul “alhamdulillah” dan “beli”: pembeli menyoroti pengiriman, kondisi barang, "
         "dan keaslian.", False),
        (f"{asp['Kinerja']} <small>vs</small> {asp['Harga']}", "Kinerja paling dinilai",
         f"Aspek harga ({asp['Harga']}) dan fitur ({asp['Fitur']}) jarang diisi pembeli.", False),
        (f"{fnum(pdet.iloc[0], 1)}% → {fnum(pdet.iloc[-1], 1)}%", f"Porsi ulasan Detail turun {pdet.index[0]} → {pdet.index[-1]}",
         "Early adopter 2023 menulis lebih panjang; ulasan populer juga dari masa awal rilis.", False),
        (f"{fnum(d.loc[isi, 'Ada_Teks'].mean() * 100, 1)}% <small>vs</small> {fnum(d.loc[~isi, 'Ada_Teks'].mean() * 100, 1)}%",
         "Pengisi aspek lebih rajin menulis",
         "Pembeli yang mengisi aspek jauh lebih sering menulis teks; soal panjang tulisan, bedanya jauh lebih kecil.", False),
        (f"{fnum(M['skor_lr']['Akurasi'], 1)}%", "Panjang ulasan sulit ditebak",
         f"Akurasi model hanya sedikit di atas tebakan mayoritas ({fnum(M['mayoritas'], 1)}%): aspek dan tahun bukan "
         "penentu panjang ulasan.", False),
    ]
    for i in range(0, 6, 2):
        cols = st.columns(2)
        for col, (v, j, t, acc) in zip(cols, temuan[i:i + 2]):
            with col:
                st.markdown(f'<div class="card"><div class="v" style="color:{PINK if acc else "#1A1A1A"}">{v}</div>'
                            f'<b>{j}</b><div class="d">{t}</div></div>', unsafe_allow_html=True)
        st.write("")
    callout("<b>Pembeli iPhone 15 Pink di Shopee lebih peduli pada pengalaman membeli (pengiriman aman, barang mulus, "
            "original iBox) daripada spesifikasi. Pembeli yang mengisi aspek penilaian lebih sering menulis ulasan, dan "
            "ulasan yang lebih panjang cenderung lebih banyak disukai. Namun panjang ulasan itu sendiri hampir tidak "
            "bisa ditebak dari aspek yang diisi atau tahun ulasan.</b>", "✓ KESIMPULAN")
    rek = [
        ("🏪 Untuk penjual", "Tonjolkan packaging aman dan jaminan original iBox di deskripsi produk.<br>"
                            "Ajak pembeli mengisi aspek penilaian: mereka yang mengisi lebih sering menulis ulasan."),
        ("👤 Untuk calon pembeli", "Ulasan dengan suka tertinggi umumnya ulasan lama; baca juga ulasan terbaru.<br>"
                                  "Gunakan halaman Cari Ulasan untuk mengecek kata “ibox” atau “segel”."),
        ("🔍 Untuk analisis lanjutan", "Scrape ulang dengan rating bintang agar kepuasan bisa diukur langsung.<br>"
                                      "Tambahkan analisis sentimen dan fitur teks untuk model yang lebih kuat."),
    ]
    for col, (j, t) in zip(st.columns(3), rek):
        with col:
            st.markdown(f'<div class="card"><b>{j}</b><br><br><span class="d" style="font-size:.9rem">{t}</span></div>',
                        unsafe_allow_html=True)
    st.write("")
    callout("Data tidak memuat rating bintang; jumlah suka dipengaruhi lama ulasan tayang; fitur model terbatas pada "
            "pengisian aspek dan tahun; ambang Detail (median) adalah pilihan analis, bukan batas baku.", "KETERBATASAN")
    with st.expander("Definisi istilah"):
        st.markdown(f"""
- **Ulasan Detail** – ulasan berteks dengan panjang ≥ ambang (default median = {int(MEDIAN)} karakter).
- **Ulasan Singkat** – ulasan berteks dengan panjang < ambang.
- **Tanpa teks** – pembeli hanya memberi penilaian tanpa menulis ulasan.
- **Aspek** – isian opsional Shopee: kinerja produk, fitur terbaik, sepadan harga.
- **Korelasi Spearman (ρ)** – ukuran kekuatan hubungan monoton dua variabel (−1 sampai 1).
- **Odds ratio** – kelipatan peluang (odds) ulasan Detail bila fitur bernilai 1; 1 berarti tidak berpengaruh.
- **Tebakan mayoritas** – akurasi bila model selalu menebak kelas terbanyak.
""")


# ============================================================================
# 08 · LAMPIRAN: CARI ULASAN  (terfilter)
# ============================================================================
def hal_08():
    header("08", "Cari ulasan asli", "Telusuri teks ulasan berdasarkan kata kunci. Filter di sidebar tetap berlaku.",
           "Lampiran")
    kosong()
    a, b = st.columns([2, 1])
    q = a.text_input("KATA KUNCI", placeholder="ibox, garansi, lecet…")
    urut = b.selectbox("URUTKAN", ["Suka terbanyak", "Terbaru", "Terlama", "Terpanjang", "Terpendek"])
    d = dft
    if q.strip():
        kws = [k.strip().lower() for k in q.split(",") if k.strip()]
        d = d[d["Ulasan_Clean"].apply(lambda s: any(k in s for k in kws))]
    kol, asc = {"Suka terbanyak": ("Suka", False), "Terbaru": ("Waktu_Ulasan", False), "Terlama": ("Waktu_Ulasan", True),
                "Terpanjang": ("Panjang", False), "Terpendek": ("Panjang", True)}[urut]
    d = d.sort_values(kol, ascending=asc)
    st.markdown(f"<span class='hl'>{len(d)}</span> **ulasan cocok** · menampilkan maksimal 40 ulasan teratas",
                unsafe_allow_html=True)
    tabel_ulasan(d, 40)
    st.download_button("⬇ Unduh hasil (CSV)",
                       d[["Waktu_Ulasan", "Ulasan_Clean", "Kategori", "Panjang", "Suka"]].to_csv(index=False),
                       "hasil_cari_ulasan.csv", "text/csv")


# ----------------------------------------------------------------------------
{
    HALAMAN[0]: hal_01, HALAMAN[1]: hal_02, HALAMAN[2]: hal_03, HALAMAN[3]: hal_04,
    HALAMAN[4]: hal_05, HALAMAN[5]: hal_06, HALAMAN[6]: hal_07, HALAMAN[7]: hal_08,
}[halaman]()
