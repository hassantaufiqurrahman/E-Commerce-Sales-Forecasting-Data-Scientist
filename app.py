# Import Library
import io
import pickle
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from matplotlib.backends.backend_pdf import PdfPages

st.set_page_config(
    page_title="📊 Ecommerce Sales Forecasting",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
        [data-testid="stSidebar"], [data-testid="collapsedControl"] {
            display: none !important;  /* Menyembunyikan panel sidebar dan tombol buka/tutupnya */
        }
        .block-container {
            padding-top: 2rem;  /* Memberi jarak atas konten utama */
            padding-bottom: 2.5rem;  /* Memberi jarak bawah konten utama */
            max-width: 1280px;  /* Membatasi lebar maksimum agar nyaman dibaca */
        }
        .hero-box {
            background: linear-gradient(135deg, #f8fafc 0%, #eef2ff 100%);  /* Latar gradasi lembut untuk header */
            border: 1px solid #e2e8f0;  /* Garis batas tipis */
            border-radius: 14px;  /* Sudut membulat */
            padding: 1.25rem 1.5rem;  /* Ruang dalam kotak header */
            margin-bottom: 1.25rem;  /* Jarak bawah sebelum elemen berikutnya */
        }
        .hero-title {
            font-size: 1.75rem;  /* Ukuran huruf judul utama */
            font-weight: 700;  /* Ketebalan huruf tebal */
            color: #0f172a;  /* Warna teks gelap */
            margin: 0 0 0.35rem 0;  /* Jarak bawah judul */
        }
        .hero-sub {
            font-size: 0.95rem;  /* Ukuran huruf subjudul */
            color: #475569;  /* Warna teks abu-abu kebiruan */
            margin: 0;  /* Menghapus margin bawaan paragraf */
        }
        .insight-card {
            background-color: #ffffff;  /* Latar putih bersih untuk setiap kartu */
            border: 1px solid #e2e8f0;  /* Garis batas kartu */
            border-radius: 12px;  /* Sudut membulat kartu */
            padding: 1rem 1.15rem 0.75rem 1.15rem;  /* Ruang dalam kartu */
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);  /* Bayangan halus */
            margin-bottom: 1rem;  /* Jarak antar kartu */
        }
        .insight-card-title {
            font-size: 1rem;  /* Ukuran judul di dalam kartu */
            font-weight: 650;  /* Semi-bold */
            color: #1e293b;  /* Warna judul kartu */
            margin-bottom: 0.5rem;  /* Jarak ke isi kartu */
        }
        .rush-pill {
            display: inline-block;  /* Membuat badge tampil sejajar menyamping */
            background-color: #f0fdf4;  /* Latar hijau muda lembut */
            color: #166534;  /* Warna teks hijau tua */
            border: 1px solid #bbf7d0;  /* Garis batas hijau muda */
            border-radius: 999px;  /* Bentuk kapsul/pill */
            padding: 0.3rem 0.75rem;  /* Ruang dalam badge */
            font-size: 0.85rem;  /* Ukuran teks badge */
            font-weight: 600;  /* Huruf agak tebal */
            margin-right: 0.4rem;  /* Jarak antar badge */
            margin-top: 0.35rem;  /* Jarak atas dari grafik */
        }
        div[data-testid="stMetric"] {
            background-color: #ffffff;  /* Latar putih pada kotak metrik */
            border: 1px solid #e2e8f0;  /* Garis batas kotak metrik */
            border-radius: 12px;  /* Sudut membulat */
            padding: 0.85rem 1rem;  /* Ruang dalam kotak metrik */
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);  /* Bayangan halus */
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# Menentukan Variabel-variabel yang Digunakan Dalam Forecasting
HORIZON_DAYS = 21
DEFAULT_PICKLE_PATH = Path("pickle/forecast_base_data.pkl")

DEFAULT_FEATURE_COLS = [
    "Month",
    "Day",
    "DayOfWeek",
    "Is_Weekend",
    "Is_Q4",
    "Is_December",
    "Sin_Month",
    "Cos_Month",
    "Sales_Lag1",
    "Sales_Lag7",
    "Sales_RollMean7",
    "Sales_RollMean14",
]


# Import File Pickle
@st.cache_resource
def load_forecast_bundle(pickle_path: Path):
    if not pickle_path.exists():
        return None, "Model perkiraan belum tersedia."

    with open(pickle_path, "rb") as f:
        bundle = pickle.load(f)

    if isinstance(bundle, dict):
        model = bundle.get("model_xgb") or bundle.get("model")
        features = list(bundle.get("feature_cols") or DEFAULT_FEATURE_COLS)
        return {
            "model_xgb": model,
            "feature_cols": features,
            "cutoff_date": bundle.get("cutoff_date"),
        }, None

    return {
        "model_xgb": bundle,
        "feature_cols": DEFAULT_FEATURE_COLS,
        "cutoff_date": None,
    }, None


# Melakukan Data Cleaning
def clean_transactions(df_raw: pd.DataFrame) -> pd.DataFrame:
    df = df_raw.copy()

    if "Order Date" in df.columns:
        df = df[df["Order Date"] != "Order Date"].copy()
        df["Order Date"] = pd.to_datetime(df["Order Date"], errors="coerce")
        df = df.dropna(subset=["Order Date"]).copy()
        df = df.sort_values("Order Date").set_index("Order Date")
    else:
        df.index = pd.to_datetime(df.index, errors="coerce")
        df = df[~df.index.isna()].sort_index()

    if "Quantity Ordered" in df.columns:
        df["Quantity Ordered"] = pd.to_numeric(df["Quantity Ordered"], errors="coerce")
    if "Price Each" in df.columns:
        df["Price Each"] = pd.to_numeric(df["Price Each"], errors="coerce")

    if "Sales" in df.columns:
        df["Sales"] = pd.to_numeric(df["Sales"], errors="coerce")
        if {"Quantity Ordered", "Price Each"}.issubset(df.columns):
            missing_sales = df["Sales"].isna()
            df.loc[missing_sales, "Sales"] = (
                df.loc[missing_sales, "Quantity Ordered"] * df.loc[missing_sales, "Price Each"]
            )
    elif {"Quantity Ordered", "Price Each"}.issubset(df.columns):
        df["Sales"] = df["Quantity Ordered"] * df["Price Each"]
    else:
        raise ValueError("Kolom 'Sales' atau kombinasi 'Quantity Ordered' & 'Price Each' tidak ditemukan.")

    df = df.dropna(subset=["Sales"]).copy()

    if "Purchase Address" in df.columns:
        df["City"] = df["Purchase Address"].apply(
            lambda x: x.split(",")[1].strip() if isinstance(x, str) and len(x.split(",")) >= 2 else "Unknown"
        )
    elif "City" not in df.columns:
        df["City"] = "Unknown"

    df["Order_Hour"] = df.index.hour
    return df


# Membuat Data Sales Harian
def build_daily_sales(df_tx: pd.DataFrame) -> pd.Series:
    daily = df_tx.groupby(df_tx.index.normalize())["Sales"].sum()
    daily.index = pd.to_datetime(daily.index)
    full_idx = pd.date_range(start=daily.index.min(), end=daily.index.max(), freq="D")
    return daily.reindex(full_idx, fill_value=0.0).astype(float)


# Melakukan Data Preprocessing
def build_calendar_features(dt: pd.Timestamp) -> dict:
    month = int(dt.month)
    day = int(dt.day)
    day_of_week = int(dt.dayofweek)
    return {
        "Month": month,
        "Day": day,
        "DayOfWeek": day_of_week,
        "Is_Weekend": int(day_of_week >= 5),
        "Is_Q4": int(month in (10, 11, 12)),
        "Is_December": int(month == 12),
        "Sin_Month": float(np.sin(2.0 * np.pi * month / 12.0)),
        "Cos_Month": float(np.cos(2.0 * np.pi * month / 12.0)),
    }


# Melakukan Prediksi Berantai (Recursive) Sebanyak "Horizon" Hari ke Depan
def recursive_forecast_21_days(
    model_xgb,
    feature_cols: list,
    daily_sales: pd.Series,
    horizon: int = HORIZON_DAYS,
) -> pd.DataFrame:
    history_values = list(daily_sales.astype(float).values)
    last_date = pd.to_datetime(daily_sales.index.max()).normalize()
    future_dates = pd.date_range(start=last_date + pd.Timedelta(days=1), periods=horizon, freq="D")

    rows = []
    for dt in future_dates:
        n = len(history_values)
        lag_1 = history_values[-1] if n >= 1 else 0.0
        lag_7 = history_values[-7] if n >= 7 else lag_1

        if n >= 7:
            roll_7 = float(np.mean(history_values[-7:]))
        elif n > 0:
            roll_7 = float(np.mean(history_values))
        else:
            roll_7 = 0.0

        if n >= 14:
            roll_14 = float(np.mean(history_values[-14:]))
        elif n > 0:
            roll_14 = float(np.mean(history_values))
        else:
            roll_14 = 0.0

        feat_dict = build_calendar_features(dt)
        feat_dict.update(
            {
                "Sales_Lag1": float(lag_1),
                "Sales_Lag7": float(lag_7),
                "Sales_RollMean7": roll_7,
                "Sales_RollMean14": roll_14,
            }
        )

        X_step = pd.DataFrame([[feat_dict.get(col, 0.0) for col in feature_cols]], columns=feature_cols)
        pred_val = max(0.0, float(model_xgb.predict(X_step)[0]))

        rows.append({"Tanggal": dt, "Prediksi_Sales": pred_val})
        history_values.append(pred_val)

    return pd.DataFrame(rows)


# Persiapan Business Insight
def compute_top_pairs(df_tx: pd.DataFrame, top_n: int = 5) -> pd.DataFrame:
    if not {"Order ID", "Product"}.issubset(df_tx.columns):
        return pd.DataFrame(columns=["Pasangan_Produk", "Jumlah_Order"])

    grouped = df_tx.groupby("Order ID")["Product"].apply(
        lambda s: sorted(set(str(x).strip() for x in s.dropna() if str(x).strip()))
    )
    multi_orders = grouped[grouped.apply(len) >= 2]

    pair_counts = {}
    for items in multi_orders:
        for a, b in combinations(items, 2):
            key = f"{a} + {b}"
            pair_counts[key] = pair_counts.get(key, 0) + 1

    if not pair_counts:
        return pd.DataFrame(columns=["Pasangan_Produk", "Jumlah_Order"])

    df_pairs = pd.DataFrame(
        [{"Pasangan_Produk": k, "Jumlah_Order": v} for k, v in pair_counts.items()]
    )
    return df_pairs.sort_values("Jumlah_Order", ascending=False).head(top_n).reset_index(drop=True)


# Melakukan Business Insight
def build_business_insights(df_tx: pd.DataFrame, total_forecast_21d: float) -> dict:
    df_proj = df_tx.copy()
    total_hist_sales = float(df_proj["Sales"].sum())

    if total_hist_sales > 0:
        df_proj["Projected_Sales_21d"] = (df_proj["Sales"] / total_hist_sales) * total_forecast_21d
    else:
        n_tx = max(len(df_proj), 1)
        df_proj["Projected_Sales_21d"] = total_forecast_21d / n_tx

    if "Product" in df_proj.columns:
        top_products = (
            df_proj.groupby("Product")["Projected_Sales_21d"]
            .sum()
            .sort_values(ascending=False)
            .head(5)
            .reset_index(name="Proyeksi_Revenue_21d")
        )
    else:
        top_products = pd.DataFrame(columns=["Product", "Proyeksi_Revenue_21d"])

    top_pairs = compute_top_pairs(df_proj, top_n=5)

    top_cities = (
        df_proj.groupby("City")["Projected_Sales_21d"]
        .sum()
        .sort_values(ascending=False)
        .head(5)
        .reset_index(name="Proyeksi_Revenue_21d")
    )

    hourly_orders = (
        df_proj.groupby("Order_Hour")
        .size()
        .reindex(range(24), fill_value=0)
        .reset_index(name="Jumlah_Order")
    )
    top_2_hours = hourly_orders.sort_values("Jumlah_Order", ascending=False).head(2)

    return {
        "top_products": top_products,
        "top_pairs": top_pairs,
        "top_cities": top_cities,
        "hourly_orders": hourly_orders,
        "top_2_hours": top_2_hours,
    }


# Membuat Visualisasi Line Chart Hasil Forecasting
def make_forecast_line_fig(df_forecast: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(11, 4.3))  # Membuat canvas grafik garis
    dates = pd.to_datetime(df_forecast["Tanggal"])  # Mengambil daftar tanggal prediksi
    vals = df_forecast["Prediksi_Sales"].astype(float)  # Mengambil nilai prediksi harian

    ax.plot(dates, vals, marker="o", linewidth=2.2, color="#2563eb")  # Menggambar garis tren harian tanpa legenda
    ax.fill_between(dates, vals, 140000, color="#93c5fd", alpha=0.18)  # Mengarsir area di bawah kurva hingga batas bawah sumbu Y

    idx_max = int(vals.idxmax())  # Mencari indeks dengan nilai prediksi tertinggi
    idx_min = int(vals.idxmin())  # Mencari indeks dengan nilai prediksi terendah

    max_date_str = dates.iloc[idx_max].strftime("%Y-%m-%d")  # Format tanggal nilai tertinggi
    min_date_str = dates.iloc[idx_min].strftime("%Y-%m-%d")  # Format tanggal nilai terendah

    ax.scatter([dates.iloc[idx_max]], [vals.iloc[idx_max]], color="#15803d", s=80, zorder=5)  # Menandai titik tertinggi
    ax.annotate(  # Menampilkan nilai dan tanggal pada titik tertinggi
        f"Max ({max_date_str}): ${vals.iloc[idx_max]:,.0f}",
        xy=(dates.iloc[idx_max], vals.iloc[idx_max]),
        xytext=(0, 10),
        textcoords="offset points",
        ha="center",
        fontsize=8.5,
        fontweight="bold",
        color="#15803d",
    )

    ax.scatter([dates.iloc[idx_min]], [vals.iloc[idx_min]], color="#b91c1c", s=80, zorder=5)  # Menandai titik terendah
    ax.annotate(  # Menampilkan nilai dan tanggal pada titik terendah
        f"Min ({min_date_str}): ${vals.iloc[idx_min]:,.0f}",
        xy=(dates.iloc[idx_min], vals.iloc[idx_min]),
        xytext=(0, -16),
        textcoords="offset points",
        ha="center",
        fontsize=8.5,
        fontweight="bold",
        color="#b91c1c",
    )

    ax.set_ylim(140000, 160000)  # Membatasi rentang sumbu Y dari 140.000 sampai 160.000
    ax.set_xlabel("Tanggal", color="#334155")  # Label sumbu X saja (tanpa judul grafik dan tanpa legend)
    ax.set_ylabel("Prediksi Sales ($)", color="#334155")  # Label sumbu Y
    ax.spines["top"].set_visible(False)  # Menyembunyikan garis bingkai atas
    ax.spines["right"].set_visible(False)  # Menyembunyikan garis bingkai kanan
    ax.grid(True, linestyle="--", alpha=0.35)  # Menampilkan garis grid tipis
    plt.xticks(rotation=30, ha="right")  # Memiringkan label tanggal agar tidak bertumpuk
    plt.tight_layout()  # Merapikan tata letak grafik
    return fig


# Membuat Visualisasi Bar Chart Hasil Forecasting dengan Gradasi Hijau
def make_hbar_fig(df_bar: pd.DataFrame, x_col: str, y_col: str, title: str, xlabel: str, is_currency: bool = True):
    fig, ax = plt.subplots(figsize=(8, 3.6))  # Membuat canvas bar chart horizontal
    if df_bar.empty:  # Menangani jika data kosong
        ax.text(0.5, 0.5, "Data tidak tersedia", ha="center", va="center", color="#64748b")
        ax.set_axis_off()
        plt.tight_layout()
        return fig

    # df_bar sudah terurut dari ranking #1 (paling bagus) ke #5; plot_df dibalik agar ranking #1 tampil di baris paling atas
    plot_df = df_bar.iloc[::-1].reset_index(drop=True)
    n_bars = len(plot_df)
    # Gradasi hijau: ranking #1 (terakhir di plot_df) hijau pekat, ranking terakhir (awal plot_df) hijau pudar
    green_palette = ["#bbf7d0", "#86efac", "#4ade80", "#22c55e", "#15803d"]
    if n_bars == 1:
        bar_colors = ["#15803d"]
    else:
        sampled_idx = np.linspace(0, len(green_palette) - 1, n_bars).round().astype(int)
        bar_colors = [green_palette[i] for i in sampled_idx]

    bars = ax.barh(plot_df[y_col].astype(str), plot_df[x_col].astype(float), color=bar_colors, height=0.6)
    ax.set_title(title, fontsize=10.5, fontweight="bold", color="#0f172a")
    ax.set_xlabel(xlabel, color="#334155")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, axis="x", linestyle="--", alpha=0.35)

    max_w = float(plot_df[x_col].astype(float).max()) if not plot_df.empty else 0.0
    if max_w > 0:
        ax.set_xlim(0, max_w * 1.18)

    for bar in bars:
        w = bar.get_width()
        label_txt = f"${w:,.0f}" if is_currency else f"{int(w):,}"
        ax.text(w, bar.get_y() + bar.get_height() / 2, f" {label_txt}", va="center", fontsize=8.5, color="#1e293b")

    plt.tight_layout()
    return fig


# Membuat Visualisasi Line Chart Pola 24 Jam Hasil Forecasting
def make_hourly_fig(hourly_df: pd.DataFrame, top_2_hours: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(10, 3.8))  # Membuat canvas pola 24 jam
    hours = hourly_df["Order_Hour"].astype(int)  # Jam 0-23
    counts = hourly_df["Jumlah_Order"].astype(float)  # Jumlah order per jam

    ax.plot(hours, counts, marker="o", linewidth=2, color="#2563eb", label="Jumlah Order per Jam")  # Kurva 24 jam
    ax.scatter(  # Menyoroti Top 2 Rush Hour dengan warna hijau
        top_2_hours["Order_Hour"],
        top_2_hours["Jumlah_Order"],
        color="#15803d",
        s=90,
        zorder=5,
        label="Top 2 Rush Hour",
    )

    for _, row in top_2_hours.iterrows():  # Memberi label warna hijau pada masing-masing Top 2 Rush Hour
        h = int(row["Order_Hour"])
        c = int(row["Jumlah_Order"])
        ax.annotate(
            f"Jam {h:02d}:00 ({c:,})",
            xy=(h, c),
            xytext=(0, 10),
            textcoords="offset points",
            ha="center",
            fontsize=8.5,
            fontweight="bold",
            color="#15803d",
        )

    ax.set_title("Pola Transaksi 24 Jam & Top 2 Rush Hour", fontsize=10.5, fontweight="bold", color="#0f172a")
    ax.set_xlabel("Jam (0 - 23)", color="#334155")
    ax.set_ylabel("Jumlah Order", color="#334155")
    ax.set_xticks(range(0, 24, 2))
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="best", fontsize=8.5, frameon=True)
    plt.tight_layout()
    return fig


# Menggabungkan Seluruh Hasil Forecasting Menjadi 1 File PDF
def build_combined_pdf(
    df_forecast: pd.DataFrame,
    total_21d: float,
    avg_daily_21d: float,
    last_hist_date: pd.Timestamp,
    insights: dict,
) -> bytes:
    buf = io.BytesIO()
    with PdfPages(buf) as pdf:
        fig_summary = plt.figure(figsize=(8.27, 11.69))
        fig_summary.text(0.08, 0.93, "Laporan Future Sales Forecasting (21 Hari)", fontsize=15, fontweight="bold")
        fig_summary.text(
            0.08,
            0.895,
            f"Tanggal Data Historis Terakhir: {last_hist_date.strftime('%Y-%m-%d')}  |  "
            f"Periode Prediksi: {df_forecast['Tanggal'].min().strftime('%Y-%m-%d')} s.d. {df_forecast['Tanggal'].max().strftime('%Y-%m-%d')}",
            fontsize=9.5,
        )
        fig_summary.text(0.08, 0.85, f"Total Proyeksi Revenue (21 Hari): ${total_21d:,.2f}", fontsize=12, fontweight="bold")
        fig_summary.text(0.08, 0.82, f"Rata-Rata Proyeksi Revenue Harian: ${avg_daily_21d:,.2f}", fontsize=12, fontweight="bold")

        rush_lines = ["Top 2 Rush Hour (berdasarkan jumlah order):"]
        for rank_idx, (_, r) in enumerate(insights["top_2_hours"].iterrows(), start=1):
            rush_lines.append(f"  {rank_idx}. Jam {int(r['Order_Hour']):02d}:00 - {int(r['Jumlah_Order']):,} order")
        fig_summary.text(0.08, 0.75, "\n".join(rush_lines), fontsize=10.5)

        fig_summary.text(
            0.08,
            0.66,
            "Catatan Metodologi:\n"
            "- Prediksi harian 21 hari dijalankan secara recursive menggunakan fitur\n"
            "  kalender, musiman, lag, serta rata-rata bergerak.\n"
            "- Rincian business insight diproyeksikan dari total prediksi 21 hari mengikuti\n"
            "  proporsi nilai transaksi pada file CSV historis yang diunggah.",
            fontsize=9.5,
        )
        pdf.savefig(fig_summary)
        plt.close(fig_summary)

        figs = [
            make_forecast_line_fig(df_forecast),
            make_hbar_fig(
                insights["top_products"],
                "Proyeksi_Revenue_21d",
                "Product",
                "Top 5 Product (Proyeksi 21 Hari)",
                "Proyeksi Revenue ($)",
                is_currency=True,
            ),
            make_hbar_fig(
                insights["top_pairs"],
                "Jumlah_Order",
                "Pasangan_Produk",
                "Top 5 Pasangan Produk (Order >= 2 Item)",
                "Jumlah Order",
                is_currency=False,
            ),
            make_hbar_fig(
                insights["top_cities"],
                "Proyeksi_Revenue_21d",
                "City",
                "Top 5 City (Proyeksi 21 Hari)",
                "Proyeksi Revenue ($)",
                is_currency=True,
            ),
            make_hourly_fig(insights["hourly_orders"], insights["top_2_hours"]),
        ]
        for fg in figs:
            pdf.savefig(fg)
            plt.close(fg)

    buf.seek(0)
    return buf.getvalue()


st.markdown(
    """
    <div class="hero-box">
        <div class="hero-title">Ecommerce Sales Forecasting</div>
        <div class="hero-sub">Proyeksi Penjualan 21 Hari ke Depan Beserta Ringkasan Insight Produk, Kota, dan Jam Transaksi.</div>
    </div>
    """,
    unsafe_allow_html=True,
)

bundle, err_msg = load_forecast_bundle(DEFAULT_PICKLE_PATH)

if err_msg or bundle is None or bundle.get("model_xgb") is None:
    st.error(err_msg or "Model perkiraan tidak valid.")
    st.stop()

uploaded_file = st.file_uploader("Unggah File CSV Transaksi Historis", type=["csv"])

if uploaded_file is None:
    st.info("Silakan unggah file CSV transaksi historis untuk menjalankan forecasting 21 hari ke depan.")
    st.stop()

try:
    df_raw = pd.read_csv(uploaded_file)
    df_tx = clean_transactions(df_raw)
    if df_tx.empty:
        st.warning("Tidak ada data transaksi valid setelah pembersihan.")
        st.stop()

    daily_sales = build_daily_sales(df_tx)
    if len(daily_sales) < 14:
        st.warning(
            f"Panjang deret harian hanya {len(daily_sales)} hari (disarankan minimal 14 hari untuk rata-rata 14 hari). "
            "Prediksi tetap dijalankan dengan fallback rata-rata yang tersedia."
        )

    last_hist_date = daily_sales.index.max()
    df_forecast = recursive_forecast_21_days(
        model_xgb=bundle["model_xgb"],
        feature_cols=bundle["feature_cols"],
        daily_sales=daily_sales,
        horizon=HORIZON_DAYS,
    )

    # Menampilkan Hasil Forecasting
    total_21d = float(df_forecast["Prediksi_Sales"].sum())
    avg_daily_21d = float(df_forecast["Prediksi_Sales"].mean())
    max_row = df_forecast.loc[df_forecast["Prediksi_Sales"].astype(float).idxmax()]
    min_row = df_forecast.loc[df_forecast["Prediksi_Sales"].astype(float).idxmin()]
    insights = build_business_insights(df_tx, total_21d)

    st.success(
        f"Data historis terakhir: **{last_hist_date.strftime('%Y-%m-%d')}** | "
        f"Periode forecasting 21 hari: **{df_forecast['Tanggal'].min().strftime('%Y-%m-%d')}** s.d. "
        f"**{df_forecast['Tanggal'].max().strftime('%Y-%m-%d')}**"
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total Revenue", f"${total_21d:,.2f}")
    m2.metric("Rata-Rata Revenue Harian", f"${avg_daily_21d:,.2f}")
    m3.metric("Forecasting Tertinggi", f"${float(max_row['Prediksi_Sales']):,.2f}")  
    m4.metric("Forecasting Terendah", f"${float(min_row['Prediksi_Sales']):,.2f}")  

    st.markdown("<br>", unsafe_allow_html=True)

    tab_forecast, tab_insight, tab_export = st.tabs(
        ["Grafik Forecasting", "Business Insight", "Unduh Laporan"]
    )

    with tab_forecast:
        st.markdown('<div class="insight-card"><div class="insight-card-title">Grafik Hasil Forecasting</div>', unsafe_allow_html=True)
        fig_line = make_forecast_line_fig(df_forecast)
        st.pyplot(fig_line, use_container_width=True)
        plt.close(fig_line)
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown('<div class="insight-card"><div class="insight-card-title">Tabel Prediksi Penjualan Harian</div>', unsafe_allow_html=True)
        display_forecast = df_forecast.copy()
        display_forecast["Tanggal"] = pd.to_datetime(display_forecast["Tanggal"]).dt.strftime("%Y-%m-%d")
        st.dataframe(
            display_forecast.style.format({"Prediksi_Sales": "${:,.2f}"}),
            use_container_width=True,
            hide_index=True,
        )
        csv_bytes = display_forecast.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Unduh Tabel Hasil Forecasting (CSV)",
            data=csv_bytes,
            file_name="forecast_21_hari_xgboost.csv",
            mime="text/csv",
        )
        st.markdown("</div>", unsafe_allow_html=True)

    with tab_insight:
        ins_col1, ins_col2 = st.columns(2)
        with ins_col1:
            st.markdown('<div class="insight-card"><div class="insight-card-title">Top 5 Product</div>', unsafe_allow_html=True)
            fig_prod = make_hbar_fig(
                insights["top_products"],
                "Proyeksi_Revenue_21d",
                "Product",
                "Top 5 Product",
                "Proyeksi Revenue ($)",
                is_currency=True,
            )
            st.pyplot(fig_prod, use_container_width=True)
            plt.close(fig_prod)
            st.markdown("</div>", unsafe_allow_html=True)

        with ins_col2:
            st.markdown('<div class="insight-card"><div class="insight-card-title">Top 5 Product pairs</div>', unsafe_allow_html=True)
            fig_pair = make_hbar_fig(
                insights["top_pairs"],
                "Jumlah_Order",
                "Pasangan_Produk",
                "Top 5 Pasangan Produk",
                "Jumlah Order",
                is_currency=False,
            )
            st.pyplot(fig_pair, use_container_width=True)
            plt.close(fig_pair)
            st.markdown("</div>", unsafe_allow_html=True)

        ins_col3, ins_col4 = st.columns(2)
        with ins_col3:
            st.markdown('<div class="insight-card"><div class="insight-card-title">Top 5 City</div>', unsafe_allow_html=True)
            fig_city = make_hbar_fig(
                insights["top_cities"],
                "Proyeksi_Revenue_21d",
                "City",
                "Top 5 City",
                "Proyeksi Revenue ($)",
                is_currency=True,
            )
            st.pyplot(fig_city, use_container_width=True)
            plt.close(fig_city)
            st.markdown("</div>", unsafe_allow_html=True)

        with ins_col4:
            st.markdown('<div class="insight-card"><div class="insight-card-title">Daily Sales Trend & Top 2 Rush Hour</div>', unsafe_allow_html=True)
            fig_hour = make_hourly_fig(insights["hourly_orders"], insights["top_2_hours"])
            st.pyplot(fig_hour, use_container_width=True)
            plt.close(fig_hour)

            pills_html = "".join(
                f'<span class="rush-pill">Jam {int(r["Order_Hour"]):02d}:00 · {int(r["Jumlah_Order"]):,} order</span>'
                for _, r in insights["top_2_hours"].iterrows()
            )
            st.markdown(f"<div>{pills_html}</div>", unsafe_allow_html=True)
            st.markdown("</div>", unsafe_allow_html=True)

    with tab_export:
        st.markdown('<div class="insight-card"><div class="insight-card-title">Unduh Laporan Lengkap (1 File PDF)</div>', unsafe_allow_html=True)
        st.write(
            "Laporan PDF mencakup ringkasan proyeksi 21 hari, dua jam tersibuk, "
            "serta seluruh grafik prediksi harian dan business insight."
        )
        pdf_bytes = build_combined_pdf(
            df_forecast=df_forecast,
            total_21d=total_21d,
            avg_daily_21d=avg_daily_21d,
            last_hist_date=last_hist_date,
            insights=insights,
        )
        st.download_button(
            label="Unduh Laporan Lengkap (PDF)",
            data=pdf_bytes,
            file_name="laporan_forecasting_21_hari.pdf",
            mime="application/pdf",
        )
        st.markdown("</div>", unsafe_allow_html=True)

except Exception as exc:
    st.error(f"Terjadi kesalahan saat memproses data: {exc}")