import streamlit as st
import pandas as pd
import plotly.express as px

st.set_page_config(page_title="Unboxing Data", layout="wide")

@st.cache_data
def baca_data():
    df = pd.read_excel("ShopeeClean_final.xlsx")
    df["Waktu_Ulasan"] = pd.to_datetime(df["Waktu_Ulasan"])
    df["Jumlah_Suka"] = df["Jumlah_Suka"].fillna(0)          # kosong = belum disukai
    df["Ulasan_Clean"] = df["Ulasan_Clean"].fillna("")
    df["panjang"] = df["Ulasan_Clean"].str.len()
    ambang = df.loc[df["panjang"] > 0, "panjang"].median()     # median = 81
    df["kategori"] = "Tanpa Teks"
    df.loc[df["panjang"] > 0, "kategori"] = "Singkat"
    df.loc[df["panjang"] >= ambang, "kategori"] = "Detail"
    return df

df = baca_data()

# ---- Sidebar: filter ----
st.sidebar.header("Filter")
tgl = st.sidebar.date_input("Rentang tanggal",
        (df["Waktu_Ulasan"].min(), df["Waktu_Ulasan"].max()))
kat = st.sidebar.multiselect("Kategori", ["Detail", "Singkat", "Tanpa Teks"],
        default=["Detail", "Singkat", "Tanpa Teks"])

if len(tgl) == 2:   # saat user baru memilih 1 tanggal, tunggu dulu
    f = df[(df["Waktu_Ulasan"].dt.date >= tgl[0]) &
           (df["Waktu_Ulasan"].dt.date <= tgl[1]) &
           (df["kategori"].isin(kat))]
else:
    f = df[df["kategori"].isin(kat)]

# ---- Header ----
st.title("Unboxing Data: Ulasan iPhone 15 Pink di Shopee")
st.caption("Kelompok 2 · Pengantar Sains Data")

# ---- KPI ----
k1, k2, k3 = st.columns(3)
k1.metric("Total ulasan", len(f))
k2.metric("Menulis teks", f"{(f['panjang'] > 0).mean() * 100:.1f}%")
k3.metric("Isi aspek kinerja", f["Kinerja_Produk"].notna().sum())

# ---- Grafik tren ----
tren = (f.groupby([f["Waktu_Ulasan"].dt.to_period("M").astype(str), "kategori"])
          .size().reset_index(name="jumlah"))
tren.columns = ["bulan", "kategori", "jumlah"]
fig = px.bar(tren, x="bulan", y="jumlah", color="kategori",
             color_discrete_map={"Detail": "#D81B60", "Singkat": "#F48FB1",
                                 "Tanpa Teks": "#BDBDBD"})
st.plotly_chart(fig, use_container_width=True)
