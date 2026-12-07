"""
Bookmatch — Dashboard Streamlit untuk Hybrid Book Recommender (Book-Crossing)

Jalankan:  streamlit run app.py
Prasyarat: folder `artifacts/` hasil notebook `Hybrid_Method_Book_Ratings.ipynb`.
"""
from __future__ import annotations

import html
import re
import textwrap
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from recsys import (
    CF_LABELS,
    SCORE_METHOD_LABELS,
    load_artifacts,
    pretty_country,
    recommend_coldstart,
    recommend_similar,
)

ART_DIR = Path(__file__).parent / "artifacts"

# Palet: kertas krem, tinta, navy (CF), emas (konten), sage, terakota
NAVY, GOLD, SAGE, CLAY, SLATE, MIST = "#172B4D", "#B8863B", "#5E7C6B", "#B5654A", "#8A93A5", "#CFC9BB"
COVER_COLORS = ["#1F3A5F", "#7A3E3E", "#3E5C4B", "#5B4B78", "#8A6A2F", "#2F4F5F", "#6B3F55", "#4A4F57"]
COUNTRY_COLORS = [NAVY, GOLD, SAGE, CLAY, "#5B4B78", "#2F4F5F", SLATE, MIST]

st.set_page_config(
    page_title="Bookmatch · Rekomendasi Buku",
    page_icon="📖",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# =====================================================================
# DESIGN SYSTEM (CSS)
# =====================================================================
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,500;9..144,600;9..144,700&family=Inter:wght@400;500;600&display=swap');
:root{--bg:#F7F5F0;--surface:#FFFFFF;--ink:#14171F;--ink2:#3D4452;--muted:#7A8190;--line:#E6E1D7;
  --navy:#172B4D;--gold:#B8863B;--sage:#5E7C6B;--clay:#B5654A;
  --serif:'Fraunces','Playfair Display',Georgia,'Times New Roman',serif;
  --sans:'Inter',system-ui,-apple-system,'Segoe UI',sans-serif;}
html,body,.stApp{background:var(--bg);color:var(--ink);font-family:var(--sans);}
.stApp *{font-variant-numeric:tabular-nums;}
.block-container{max-width:1240px;padding:1.1rem 2rem 4rem 2rem;}
#MainMenu,footer,[data-testid="stToolbar"],[data-testid="stDecoration"]{visibility:hidden;height:0;}
header[data-testid="stHeader"]{background:transparent;height:0;}
[data-testid="stSidebar"],[data-testid="stSidebarCollapsedControl"]{display:none;}

/* Top bar */
.topbar{display:flex;justify-content:space-between;align-items:center;padding:8px 2px 26px 2px;}
.brand{font-family:var(--serif);font-weight:700;font-size:1.4rem;letter-spacing:-.01em;color:var(--ink);}
.brand i{display:inline-block;width:7px;height:7px;background:var(--gold);border-radius:50%;margin-left:3px;}
.topmeta{font-size:.76rem;color:var(--muted);letter-spacing:.06em;text-transform:uppercase;}

/* Hero */
.hero{display:grid;grid-template-columns:1.05fr 1fr;gap:56px;align-items:end;padding:6px 0 34px 0;
  border-bottom:1px solid var(--line);margin-bottom:10px;}
.eyebrow{font-size:.7rem;letter-spacing:.16em;text-transform:uppercase;color:var(--gold);font-weight:600;}
.hero h1{font-family:var(--serif);font-weight:600;font-size:3.1rem;line-height:1.04;letter-spacing:-.028em;
  margin:14px 0 16px 0;color:var(--ink);padding:0;}
.hero h1 em{font-style:italic;font-weight:500;color:var(--navy);}
.hero p{color:var(--ink2);font-size:1.02rem;line-height:1.65;max-width:500px;margin:0;}
.hero-stats{display:flex;gap:34px;margin-top:28px;}
.hero-stats .hs b{display:block;font-family:var(--serif);font-size:1.7rem;font-weight:600;letter-spacing:-.02em;color:var(--ink);}
.hero-stats .hs span{font-size:.7rem;letter-spacing:.1em;text-transform:uppercase;color:var(--muted);font-weight:600;}
.shelf{display:flex;align-items:flex-end;justify-content:center;gap:4px;padding:0 14px;height:268px;
  border-bottom:8px solid #D8D0BF;box-shadow:0 12px 16px -12px rgba(20,23,31,.28);}
.spine{position:relative;display:flex;align-items:center;justify-content:center;color:#fff;overflow:hidden;
  writing-mode:vertical-rl;text-orientation:mixed;font-family:var(--serif);font-weight:600;font-size:.78rem;
  letter-spacing:.03em;padding:22px 0;border-radius:3px 3px 0 0;white-space:nowrap;
  box-shadow:inset -3px 0 0 rgba(0,0,0,.16),inset 2px 0 0 rgba(255,255,255,.10);}
.spine:before,.spine:after{content:"";position:absolute;left:0;right:0;height:2px;background:rgba(255,255,255,.30);}
.spine:before{top:10px;}.spine:after{bottom:10px;}

/* Section */
.sec{margin:34px 0 14px 0;}
.sec .eyebrow{display:block;margin-bottom:6px;}
.sec h2{font-family:var(--serif);font-weight:600;font-size:1.65rem;letter-spacing:-.02em;margin:0;color:var(--ink);padding:0;}
.sec p{color:var(--muted);font-size:.92rem;margin:6px 0 0 0;max-width:720px;line-height:1.55;}

/* Tabs: navigasi garis bawah */
.stTabs [data-baseweb="tab-list"]{gap:30px;border-bottom:1px solid var(--line);background:transparent;padding:0;}
.stTabs [data-baseweb="tab"]{padding:12px 2px;height:auto;background:transparent;}
.stTabs [data-baseweb="tab"] p{font-size:.95rem;font-weight:500;color:var(--muted);}
.stTabs [aria-selected="true"] p{color:var(--ink);font-weight:600;}
.stTabs [data-baseweb="tab-highlight"]{background-color:var(--gold);height:2px;}
.stTabs [data-baseweb="tab-border"]{background-color:transparent;}

/* Kartu panel (st.container(key="card-...")) */
[class*="st-key-card"]{background:var(--surface);border:1px solid var(--line);border-radius:16px;padding:22px 24px;
  box-shadow:0 1px 2px rgba(20,23,31,.03);}
.ct{font-weight:600;font-size:.95rem;color:var(--ink);}
.cs{color:var(--muted);font-size:.8rem;margin:2px 0 6px 0;}

/* Stat strip */
.stats{display:flex;background:var(--surface);border:1px solid var(--line);border-radius:16px;overflow:hidden;
  box-shadow:0 1px 2px rgba(20,23,31,.03);}
.stat{flex:1;padding:18px 22px;border-right:1px solid var(--line);}
.stat:last-child{border-right:none;}
.stat .l{font-size:.66rem;letter-spacing:.12em;text-transform:uppercase;color:var(--muted);font-weight:600;}
.stat .v{font-family:var(--serif);font-size:1.95rem;font-weight:600;letter-spacing:-.02em;color:var(--ink);line-height:1.15;margin-top:6px;}
.stat .h{font-size:.76rem;color:var(--muted);margin-top:3px;}
.stats.sm .stat{padding:14px 18px;}.stats.sm .v{font-size:1.45rem;}
@media (max-width:820px){.stats{flex-wrap:wrap;}.stat{flex:1 1 44%;border-bottom:1px solid var(--line);}
  .hero{grid-template-columns:1fr;gap:28px;}.shelf{display:none;}.hero h1{font-size:2.3rem;}}

/* Kartu buku */
.bk-grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(156px,1fr));gap:30px 24px;margin-top:10px;}
.bk-card{display:flex;flex-direction:column;transition:transform .18s ease;}
.bk-card:hover{transform:translateY(-4px);}
.bk-cover{position:relative;aspect-ratio:2/3;border-radius:3px 7px 7px 3px;overflow:hidden;
  box-shadow:0 1px 1px rgba(20,23,31,.10),0 14px 22px -10px rgba(20,23,31,.38);}
.bk-cover:after{content:"";position:absolute;inset:0;pointer-events:none;
  background:linear-gradient(90deg,rgba(0,0,0,.22) 0,rgba(255,255,255,.18) 3%,rgba(0,0,0,0) 9%);}
.bk-ph{position:absolute;inset:0;padding:14px 12px 12px 16px;display:flex;flex-direction:column;justify-content:space-between;color:#fff;}
.bk-ph b{font-family:var(--serif);font-weight:600;font-size:.92rem;line-height:1.2;display:-webkit-box;
  -webkit-line-clamp:5;-webkit-box-orient:vertical;overflow:hidden;}
.bk-ph span{font-size:.58rem;letter-spacing:.12em;text-transform:uppercase;opacity:.82;border-top:1px solid rgba(255,255,255,.35);padding-top:7px;}
.bk-img{position:absolute;inset:0;background-size:cover;background-position:center;}
.bk-body{padding-top:13px;}
.bk-no{font-size:.64rem;letter-spacing:.16em;text-transform:uppercase;color:var(--gold);font-weight:600;margin-bottom:5px;}
.bk-title{font-family:var(--serif);font-weight:600;font-size:.98rem;line-height:1.25;color:var(--ink);letter-spacing:-.005em;
  display:-webkit-box;-webkit-line-clamp:2;-webkit-box-orient:vertical;overflow:hidden;min-height:2.5em;}
.bk-author{font-size:.78rem;color:var(--muted);margin-top:4px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;}
.bk-meta{font-size:.74rem;color:var(--ink2);margin-top:7px;display:flex;flex-wrap:wrap;gap:3px 10px;}
.star{color:var(--gold);}
.why{display:flex;align-items:center;gap:7px;font-size:.72rem;color:var(--ink2);font-weight:500;margin-top:10px;}
.why i{width:7px;height:7px;border-radius:50%;display:inline-block;}
.mbar{height:3px;background:#ECE7DC;border-radius:2px;display:flex;overflow:hidden;margin-top:7px;}
.mbar .cf{background:var(--navy);}.mbar .ct2{background:var(--gold);}
.msc{display:flex;justify-content:space-between;font-size:.7rem;color:var(--muted);margin-top:6px;}
.msc b{color:var(--ink);font-weight:600;}
.legend{display:flex;gap:20px;font-size:.78rem;color:var(--ink2);margin:2px 0 4px 0;}
.legend i{display:inline-block;width:14px;height:3px;border-radius:2px;margin-right:7px;vertical-align:middle;}

/* Buku acuan */
.seed{display:flex;gap:24px;background:var(--surface);border:1px solid var(--line);border-radius:16px;padding:20px;
  box-shadow:0 1px 2px rgba(20,23,31,.03);margin-bottom:14px;}
.seed .bk-cover{width:112px;flex:0 0 112px;}
.seed h3{font-family:var(--serif);font-weight:600;font-size:1.55rem;line-height:1.15;letter-spacing:-.02em;margin:8px 0 4px 0;padding:0;color:var(--ink);}
.seed .au{color:var(--ink2);font-size:.95rem;margin-bottom:12px;}
.tag{display:inline-block;border:1px solid var(--line);color:var(--ink2);font-size:.72rem;font-weight:500;
  padding:3px 11px;border-radius:999px;margin:0 6px 6px 0;background:#FBFAF7;}

/* Callout */
.note{background:var(--surface);border:1px solid var(--line);border-left:3px solid var(--gold);border-radius:12px;
  padding:14px 18px;font-size:.92rem;color:var(--ink2);line-height:1.55;margin-bottom:14px;}
.note b{color:var(--ink);}.note.warn{border-left-color:var(--clay);}

/* Daftar peringkat */
.rl{margin-top:8px;}
.rl-row{display:flex;align-items:center;gap:14px;padding:11px 0;border-bottom:1px solid #F0ECE3;}
.rl-row:last-child{border-bottom:none;}
.rl-n{font-family:var(--serif);font-size:1.15rem;font-weight:600;color:var(--gold);width:22px;text-align:center;}
.rl-main{flex:1;min-width:0;}
.rl-t{font-size:.86rem;font-weight:600;color:var(--ink);white-space:nowrap;overflow:hidden;text-overflow:ellipsis;}
.rl-s{font-size:.74rem;color:var(--muted);white-space:nowrap;overflow:hidden;text-overflow:ellipsis;}
.rl-bar{height:3px;background:#EFEBE1;border-radius:2px;margin-top:6px;}
.rl-bar i{display:block;height:100%;border-radius:2px;background:var(--navy);}
.rl-v{font-size:.8rem;font-weight:600;color:var(--ink2);min-width:46px;text-align:right;}

/* Widget Streamlit */
label[data-testid="stWidgetLabel"] p{font-size:.8rem;font-weight:600;color:var(--ink2);}
div[data-baseweb="select"]>div,div[data-baseweb="input"]>div,div[data-baseweb="base-input"]{border-radius:10px;}
div[data-testid="stExpander"]{border:1px solid var(--line);border-radius:12px;background:var(--surface);}
div[data-testid="stExpander"] summary p{font-weight:600;font-size:.9rem;}
.foot{margin-top:56px;padding-top:18px;border-top:1px solid var(--line);color:var(--muted);font-size:.78rem;
  display:flex;justify-content:space-between;flex-wrap:wrap;gap:8px;}
</style>
"""
st.markdown(re.sub(r"\n\s*\n", "\n", CSS), unsafe_allow_html=True)


# =====================================================================
# HELPER
# =====================================================================
def plot(fig):
    """Kompatibel lintas versi Streamlit (use_container_width -> width='stretch')."""
    kw = {"config": {"displayModeBar": False}}
    try:
        st.plotly_chart(fig, width="stretch", **kw)
    except TypeError:
        st.plotly_chart(fig, use_container_width=True, **kw)


def show_df(df, **kw):
    try:
        st.dataframe(df, width="stretch", hide_index=True, **kw)
    except TypeError:
        st.dataframe(df, use_container_width=True, hide_index=True, **kw)


def style_fig(fig, height=320):
    fig.update_layout(
        template="plotly_white",
        height=height,
        margin=dict(l=4, r=4, t=14, b=4),
        font=dict(family="Inter, sans-serif", size=12, color="#3D4452"),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        colorway=COUNTRY_COLORS,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, font=dict(size=11)),
        hoverlabel=dict(bgcolor="#14171F", font=dict(color="#FFFFFF", family="Inter, sans-serif", size=12),
                        bordercolor="#14171F"),
    )
    fig.update_xaxes(showgrid=False, linecolor="#E6E1D7", zeroline=False, ticks="outside", tickcolor="#E6E1D7")
    fig.update_yaxes(gridcolor="#EFEBE1", zeroline=False, linecolor="rgba(0,0,0,0)")
    return fig


def fmt(n) -> str:
    return f"{float(n):,.0f}"


def short(text, n: int = 40) -> str:
    return textwrap.shorten(str(text), width=n, placeholder="…")


def esc(x) -> str:
    return html.escape(str(x), quote=True)


def section(eyebrow: str, title: str, sub: str = ""):
    st.markdown(
        f'<div class="sec"><span class="eyebrow">{esc(eyebrow)}</span><h2>{esc(title)}</h2>'
        + (f"<p>{sub}</p>" if sub else "") + "</div>",
        unsafe_allow_html=True,
    )


def card_title(title: str, sub: str = ""):
    st.markdown(f'<div class="ct">{esc(title)}</div>' + (f'<div class="cs">{sub}</div>' if sub else ""),
                unsafe_allow_html=True)


def stats_strip(items, small=False) -> str:
    """items: [(label, value, hint)] -> strip statistik satu baris."""
    cells = "".join(
        f'<div class="stat"><div class="l">{esc(l)}</div><div class="v">{v}</div>'
        + (f'<div class="h">{h}</div>' if h else "") + "</div>"
        for l, v, h in items
    )
    return f'<div class="stats{" sm" if small else ""}">{cells}</div>'


def rank_list(rows, color=NAVY) -> str:
    """rows: [(judul, subjudul, nilai, teks_nilai)]"""
    mx = max((r[2] for r in rows), default=1) or 1
    out = ['<div class="rl">']
    for i, (t, s, v, vt) in enumerate(rows, 1):
        out.append(
            f'<div class="rl-row"><div class="rl-n">{i}</div><div class="rl-main">'
            f'<div class="rl-t">{esc(t)}</div>' + (f'<div class="rl-s">{esc(s)}</div>' if s else "")
            + f'<div class="rl-bar"><i style="width:{100 * v / mx:.1f}%;background:{color}"></i></div></div>'
            f'<div class="rl-v">{vt}</div></div>'
        )
    out.append("</div>")
    return "".join(out)


def title_color(title: str) -> str:
    return COVER_COLORS[zlib.crc32(str(title).encode("utf-8")) % len(COVER_COLORS)]


def cover_html(title, author, url, overlay="", width_style="") -> str:
    """Sampul: gambar asli bila ada; jika gagal dimuat, sampul tipografis yang dibuat dari judul."""
    url = str(url or "").strip().replace("http://", "https://")
    img = f'<div class="bk-img" style="background-image:url(\'{esc(url)}\')"></div>' if url else ""
    ph = (f'<div class="bk-ph"><b>{esc(short(title, 70))}</b><span>{esc(short(author, 28))}</span></div>')
    return (f'<div class="bk-cover" style="background:{title_color(title)};{width_style}">{ph}{img}{overlay}</div>')


def book_cards(df: pd.DataFrame, kind: str = "plain") -> str:
    """Grid kartu buku. kind: plain | rec (hybrid) | cold (pengguna baru). HTML satu baris (anti code-block)."""
    parts = ['<div class="bk-grid">']
    mx = float(df["Hybrid_Score"].max()) if (kind == "rec" and len(df)) else 1.0
    for r in df.itertuples(index=False):
        d = r._asdict()
        overlay = ""
        no = (f'<div class="bk-no">No. {int(d["Rank"])}</div>'
              if kind in ("rec", "cold") and "Rank" in d else "")
        meta = []
        if pd.notna(d.get("Avg_Rating")):
            meta.append(f'<span><span class="star">★</span> {float(d["Avg_Rating"]):.1f}</span>')
        if pd.notna(d.get("Read_Count")):
            meta.append(f'<span>{fmt(d["Read_Count"])} pembaca</span>')
        if pd.notna(d.get("Year_Of_Publication")) and kind == "plain":
            meta.append(f'<span>{int(d["Year_Of_Publication"])}</span>')
        extra = ""
        if kind == "rec":
            cf_dom = d["CF_Contrib"] >= d["Content_Contrib"]
            why = ("Sering dibaca bersama", NAVY) if cf_dom else ("Mirip secara konten", GOLD)
            w_cf = 100 * d["CF_Contrib"] / mx if mx else 0
            w_ct = 100 * d["Content_Contrib"] / mx if mx else 0
            extra = (f'<div class="why"><i style="background:{why[1]}"></i>{why[0]}</div>'
                     f'<div class="mbar"><div class="cf" style="width:{w_cf:.1f}%"></div>'
                     f'<div class="ct2" style="width:{w_ct:.1f}%"></div></div>'
                     f'<div class="msc"><span>Skor hybrid</span><b>{d["Hybrid_Score"]:.3f}</b></div>')
        elif kind == "cold":
            club = d.get("Source") == "Klaster"
            extra = (f'<div class="why"><i style="background:{SAGE if club else MIST}"></i>'
                     f'{"Favorit klaster" if club else "Populer global"}</div>'
                     f'<div class="msc"><span>{fmt(d.get("N_Rating", 0))} rating</span>'
                     f'<b>★ {float(d.get("Mean_Rating", 0)):.1f}</b></div>')
        parts.append(
            '<div class="bk-card">' + cover_html(d["Book_Title"], d["Book_Author"], d.get("Image_URL_M", ""), overlay)
            + '<div class="bk-body">' + no
            + f'<div class="bk-title" title="{esc(d["Book_Title"])}">{esc(d["Book_Title"])}</div>'
            + f'<div class="bk-author">{esc(d["Book_Author"])}</div>'
            + (f'<div class="bk-meta">{"".join(meta)}</div>' if meta and kind != "cold" else "")
            + extra + "</div></div>"
        )
    parts.append("</div>")
    return "".join(parts)


def spines_html(df: pd.DataFrame, n: int = 10) -> str:
    out = ['<div class="shelf">']
    for t in df.head(n)["Book_Title"]:
        h = zlib.crc32(("h" + t).encode()) % 60 + 196
        w = zlib.crc32(("w" + t).encode()) % 16 + 38
        out.append(f'<div class="spine" style="height:{h}px;width:{w}px;background:{title_color(t)}">{esc(short(t, 24))}</div>')
    out.append("</div>")
    return "".join(out)


@st.cache_resource(show_spinner="Memuat model & data …")
def get_art():
    return load_artifacts(ART_DIR)


# =====================================================================
# LOAD
# =====================================================================
if not (ART_DIR / "config.json").exists():
    st.error(
        "Folder `artifacts/` belum ada. Jalankan notebook `Hybrid_Method_Book_Ratings.ipynb` "
        "sampai bagian *Ekspor artefak*, lalu commit folder `artifacts/` ke repo."
    )
    st.stop()

art = get_art()
books = art.books.copy()
books["Year_Of_Publication"] = pd.to_numeric(books["Year_Of_Publication"], errors="coerce")
stats = art.config["stats"]
params = art.config["params"]
cold = art.cold
T = art.tables
books_by_isbn = books.set_index("ISBN")

# =====================================================================
# HEADER + HERO
# =====================================================================
st.markdown(
    '<div class="topbar"><div class="brand">Bookmatch<i></i></div>'
    '<div class="topmeta">Book-Crossing · Hybrid Recommender</div></div>',
    unsafe_allow_html=True,
)
hero_stats = [
    (fmt(stats["catalog_books"]), "Buku"),
    (fmt(stats["positive_ratings"]), "Rating eksplisit"),
    (fmt(stats["active_users"]), "Pembaca aktif"),
]
st.markdown(
    '<div class="hero"><div>'
    '<span class="eyebrow">Sistem rekomendasi buku</span>'
    "<h1>Temukan bacaan berikutnya yang <em>benar-benar</em> cocok.</h1>"
    "<p>Memadukan kemiripan isi buku dengan kebiasaan membaca ribuan pembaca lain, "
    "dan tetap memberi saran yang relevan bahkan untuk pengguna yang baru bergabung.</p>"
    '<div class="hero-stats">'
    + "".join(f'<div class="hs"><b>{v}</b><span>{l}</span></div>' for v, l in hero_stats)
    + "</div></div>" + spines_html(books.sort_values("Read_Count", ascending=False)) + "</div>",
    unsafe_allow_html=True,
)

tab_over, tab_cat, tab_rec, tab_new, tab_eval = st.tabs(
    ["Ringkasan", "Katalog", "Rekomendasi", "Pengguna Baru", "Evaluasi"]
)

# =====================================================================
# TAB 1 — RINGKASAN
# =====================================================================
with tab_over:
    section("Gambaran data", "Dataset dalam angka",
            "Ringkasan cakupan data yang dipakai model setelah penyaringan pengguna aktif dan buku populer.")
    st.markdown(stats_strip([
        ("Pengguna terdaftar", fmt(stats["total_users"]), "seluruh dataset"),
        ("Pengguna aktif", fmt(stats["active_users"]), f"≥ {params['min_user_ratings']} interaksi"),
        ("Buku di katalog", fmt(stats["catalog_books"]), f"≥ {params['min_book_ratings']} interaksi"),
        ("Rata-rata rating", f"{stats['mean_rating']:.2f}", "skala 1–10, eksplisit"),
        ("Sparsity", f"{100 * stats['sparsity']:.2f}%", "matriks pengguna × buku"),
    ]), unsafe_allow_html=True)

    st.markdown("<div style='height:18px'></div>", unsafe_allow_html=True)
    c1, c2 = st.columns(2, gap="medium")
    with c1:
        with st.container(key="card-rating"):
            card_title("Distribusi rating", "Abu-abu = interaksi implisit (rating 0)")
            rd = T["rating_dist"]
            fig = go.Figure(go.Bar(x=rd["Rating"], y=rd["Count"],
                                   marker_color=[MIST if r == 0 else NAVY for r in rd["Rating"]],
                                   hovertemplate="Rating %{x}<br>%{y:,} interaksi<extra></extra>"))
            fig.update_xaxes(dtick=1)
            plot(style_fig(fig, 270))
    with c2:
        with st.container(key="card-age"):
            card_title("Profil usia pembaca", "Sebaran pengguna per kelompok usia")
            ad = T["age_dist"].copy()
            ad["Kelompok"] = pd.cut(ad["Age"], bins=[0, 12, 17, 24, 34, 44, 54, 64, 100],
                                    labels=["≤12", "13–17", "18–24", "25–34", "35–44", "45–54", "55–64", "65+"])
            ad = ad.groupby("Kelompok", observed=True)["Count"].sum().reset_index()
            fig = go.Figure(go.Bar(x=ad["Kelompok"].astype(str), y=ad["Count"], marker_color=SAGE,
                                   hovertemplate="%{x}<br>%{y:,} pengguna<extra></extra>"))
            plot(style_fig(fig, 270))

    section("Sorotan", "Paling disukai pembaca",
            "Buku dengan rata-rata rating tertinggi di antara buku yang cukup banyak dinilai.")
    thr = max(5, int(books["Rating_Count"].median()))
    fav = books[books["Rating_Count"] >= thr].nlargest(6, ["Avg_Rating", "Rating_Count"])
    st.markdown(book_cards(fav), unsafe_allow_html=True)

    section("Peringkat", "Yang paling banyak dibaca")
    l1, l2, l3 = st.columns(3, gap="medium")
    with l1:
        with st.container(key="card-top-books"):
            card_title("Buku terpopuler", "Berdasarkan jumlah interaksi")
            tb = books.nlargest(8, "Read_Count")
            st.markdown(rank_list([(r.Book_Title, r.Book_Author, r.Read_Count, fmt(r.Read_Count))
                                   for r in tb.itertuples()]), unsafe_allow_html=True)
    with l2:
        with st.container(key="card-top-authors"):
            card_title("Penulis terpopuler", "Total interaksi seluruh bukunya")
            ta = books.groupby("Book_Author")["Read_Count"].sum().nlargest(8)
            st.markdown(rank_list([(a, "", v, fmt(v)) for a, v in ta.items()], GOLD), unsafe_allow_html=True)
    with l3:
        with st.container(key="card-top-countries"):
            card_title("Negara asal pembaca", "Jumlah pengguna terdaftar")
            tc = T["country_dist"].head(8)
            st.markdown(rank_list([(pretty_country(c), "", n, fmt(n)) for c, n in zip(tc["Country"], tc["Count"])],
                                  SAGE), unsafe_allow_html=True)

# =====================================================================
# TAB 2 — KATALOG
# =====================================================================
with tab_cat:
    section("Katalog", "Jelajahi koleksi",
            "Cari berdasarkan judul, penulis, atau penerbit, lalu urutkan sesuai kebutuhan.")
    with st.container(key="card-filter"):
        f1, f2, f3, f4 = st.columns([3, 1.5, 1.6, 1.1])
        q = f1.text_input("Pencarian", placeholder="mis. grisham, penguin, murder …")
        sort_by = f2.selectbox("Urutkan", ["Terpopuler", "Rating tertinggi", "Terbaru", "Judul A–Z"])
        min_reads = f3.slider("Minimal interaksi", 0, int(max(books["Read_Count"].max(), 1)), 0)
        view = f4.radio("Tampilan", ["Kartu", "Tabel"], horizontal=True)

    df = books
    if q.strip():
        pat = q.strip()
        mask = (df["Book_Title"].str.contains(pat, case=False, regex=False)
                | df["Book_Author"].str.contains(pat, case=False, regex=False)
                | df["Publisher"].str.contains(pat, case=False, regex=False))
        df = df[mask]
    df = df[df["Read_Count"] >= min_reads]
    if sort_by == "Terpopuler":
        df = df.sort_values("Read_Count", ascending=False)
    elif sort_by == "Rating tertinggi":
        df = df.sort_values(["Avg_Rating", "Rating_Count"], ascending=False, na_position="last")
    elif sort_by == "Terbaru":
        df = df.sort_values("Year_Of_Publication", ascending=False, na_position="last")
    else:
        df = df.sort_values("Book_Title", key=lambda s: s.str.lower())

    page_size = 12 if view == "Kartu" else 25
    n_pages = max(1, int(np.ceil(len(df) / page_size)))
    st.markdown(f'<div class="cs" style="margin-top:14px">Menampilkan <b>{fmt(len(df))}</b> '
                f'dari {fmt(len(books))} buku</div>', unsafe_allow_html=True)
    if len(df) == 0:
        st.markdown('<div class="note">Tidak ada buku yang cocok dengan filter. Coba kata kunci lain.</div>',
                    unsafe_allow_html=True)
    else:
        page = st.number_input("Halaman", 1, n_pages, 1) if n_pages > 1 else 1
        chunk = df.iloc[(page - 1) * page_size: page * page_size]
        if view == "Kartu":
            st.markdown(book_cards(chunk), unsafe_allow_html=True)
        else:
            tbl = chunk[["Image_URL_M", "Book_Title", "Book_Author", "Publisher", "Year_Of_Publication",
                         "Read_Count", "Avg_Rating"]].copy()
            tbl["Image_URL_M"] = tbl["Image_URL_M"].str.replace("http://", "https://", regex=False)
            show_df(tbl, column_config={
                "Image_URL_M": st.column_config.ImageColumn("Sampul", width="small"),
                "Book_Title": "Judul", "Book_Author": "Penulis", "Publisher": "Penerbit",
                "Year_Of_Publication": st.column_config.NumberColumn("Tahun", format="%d"),
                "Read_Count": st.column_config.NumberColumn("Pembaca", format="%d"),
                "Avg_Rating": st.column_config.ProgressColumn("Rating", min_value=0, max_value=10, format="%.1f"),
            })

# =====================================================================
# TAB 3 — REKOMENDASI HYBRID
# =====================================================================
with tab_rec:
    section("Rekomendasi", "Buku serupa untuk Anda",
            "Pilih satu buku yang Anda sukai. Sistem menggabungkan kemiripan isi dan pola pembaca lain untuk "
            "menyarankan bacaan berikutnya.")
    order = books.sort_values("Read_Count", ascending=False)["ISBN"].tolist()
    label_of = {i: f"{books_by_isbn.at[i, 'Book_Title']} — {books_by_isbn.at[i, 'Book_Author']}" for i in order}

    left, right = st.columns([1, 2.2], gap="large")
    with left:
        with st.container(key="card-ctrl-rec"):
            card_title("Pengaturan")
            seed = st.selectbox("Buku acuan", order, format_func=lambda i: label_of[i],
                                help="Ketik untuk mencari judul atau penulis.")
            cf_type = st.radio("Komponen collaborative filtering", list(CF_LABELS), format_func=CF_LABELS.get,
                               help="Model-based memakai faktor laten SVD; item-based memakai cosine antar buku.")
            auto = st.toggle("Gunakan α optimal hasil tuning", value=True)
            opt_a = art.opt_alpha[cf_type]["alpha"]
            alpha = st.slider("α (bobot CF)", 0.0, 1.0, float(opt_a) if auto else 0.5, 0.05, disabled=auto,
                              help="0 = hanya kemiripan konten · 1 = hanya pola pembaca lain")
            if auto:
                alpha = float(opt_a)
            top_n = st.slider("Jumlah rekomendasi", 3, 18, 6)

    recs = recommend_similar(art, seed, alpha=alpha, cf_type=cf_type, top_n=top_n)
    sb = books_by_isbn.loc[seed]

    with right:
        tags = []
        if sb["Publisher"]:
            tags.append(f'<span class="tag">{esc(sb["Publisher"])}</span>')
        if pd.notna(sb["Year_Of_Publication"]):
            tags.append(f'<span class="tag">{int(sb["Year_Of_Publication"])}</span>')
        tags.append(f'<span class="tag">{fmt(sb["Read_Count"])} pembaca</span>')
        if pd.notna(sb["Avg_Rating"]):
            tags.append(f'<span class="tag"><span class="star">★</span> {float(sb["Avg_Rating"]):.1f}</span>')
        st.markdown(
            '<div class="seed">' + cover_html(sb["Book_Title"], sb["Book_Author"], sb["Image_URL_M"])
            + f'<div><span class="eyebrow">Buku acuan</span><h3>{esc(sb["Book_Title"])}</h3>'
              f'<div class="au">{esc(sb["Book_Author"])}</div>{"".join(tags)}</div></div>',
            unsafe_allow_html=True,
        )
        st.markdown(stats_strip([
            ("Alpha efektif", f"{alpha:.2f}", CF_LABELS[cf_type]),
            ("Bobot CF", f"{100 * alpha:.0f}%", "pola pembaca lain"),
            ("Bobot konten", f"{100 * (1 - alpha):.0f}%", "judul, penulis, penerbit"),
        ], small=True), unsafe_allow_html=True)

    section("Hasil", f"{len(recs)} bacaan yang kemungkinan Anda sukai")
    st.markdown(
        f'<div class="legend"><span><i style="background:{NAVY}"></i>Kontribusi pola pembaca (CF)</span>'
        f'<span><i style="background:{GOLD}"></i>Kontribusi kemiripan konten</span></div>',
        unsafe_allow_html=True,
    )
    st.markdown(book_cards(recs, "rec"), unsafe_allow_html=True)

    with st.expander("Rincian skor dan dekomposisi"):
        det = recs[["Rank", "Book_Title", "Book_Author", "Hybrid_Score", "CF_Score", "Content_Score"]]
        show_df(det, column_config={
            "Rank": "Peringkat", "Book_Title": "Judul", "Book_Author": "Penulis",
            "Hybrid_Score": st.column_config.ProgressColumn("Hybrid", min_value=0, max_value=1, format="%.3f"),
            "CF_Score": st.column_config.NumberColumn("CF", format="%.3f"),
            "Content_Score": st.column_config.NumberColumn("Konten", format="%.3f"),
        })
        ylab = [short(t, 34) for t in recs["Book_Title"]][::-1]
        fig = go.Figure()
        fig.add_bar(y=ylab, x=recs["CF_Contrib"][::-1], orientation="h", name="α · CF", marker_color=NAVY)
        fig.add_bar(y=ylab, x=recs["Content_Contrib"][::-1], orientation="h", name="(1−α) · Konten",
                    marker_color=GOLD)
        fig.update_layout(barmode="stack")
        plot(style_fig(fig, 70 + 34 * len(recs)))

# =====================================================================
# TAB 4 — PENGGUNA BARU (COLD-START)
# =====================================================================
with tab_new:
    section("Pengguna baru", "Rekomendasi tanpa riwayat baca",
            "Belum punya riwayat rating? Cukup isi usia dan negara, lalu kami cocokkan dengan klaster pembaca "
            "yang profilnya mirip.")
    country_opts = list(cold["country_top"]) + ["other"]
    left, right = st.columns([1, 2.2], gap="large")
    with left:
        with st.container(key="card-ctrl-new"):
            card_title("Profil Anda")
            age = st.number_input("Usia", 5, 100, 25)
            country = st.selectbox("Negara", country_opts,
                                   format_func=lambda c: "Negara lain" if c == "other" else pretty_country(c))
            n_new = st.slider("Jumlah rekomendasi", 4, 20, 8, key="n_new")
            with st.expander("Pengaturan lanjutan"):
                method = st.selectbox("Metode skor buku di klaster", list(SCORE_METHOD_LABELS),
                                      index=list(SCORE_METHOD_LABELS).index(cold["method"]),
                                      format_func=SCORE_METHOD_LABELS.get)

    rec_new = recommend_coldstart(art, age, country, top_n=n_new, method=method)
    cl = int(rec_new["Cluster"].iloc[0])
    prof = T["cluster_profiles"].set_index("Cluster")
    ra = prof.at[cl, "Rata_Usia"]

    with right:
        st.markdown(
            f'<div class="note">Profil Anda dipetakan ke <b>Klaster {cl} · {esc(prof.at[cl, "Label"])}</b>. '
            "Rekomendasi diambil dari buku yang paling diminati anggota klaster ini.</div>",
            unsafe_allow_html=True,
        )
        st.markdown(stats_strip([
            ("Anggota klaster", fmt(prof.at[cl, "Jumlah_User"]), "pembaca"),
            ("Rata-rata usia", f"{ra:.0f} th" if pd.notna(ra) else "–", "anggota klaster"),
            ("Negara dominan", pretty_country(prof.at[cl, "Negara_Dominan"]),
             f"{prof.at[cl, 'Persen_Negara_Dominan']:.0f}% anggota"),
        ], small=True), unsafe_allow_html=True)

    section("Hasil", "Bacaan untuk Anda")
    st.markdown(book_cards(rec_new, "cold"), unsafe_allow_html=True)
    if (rec_new["Source"] == "Global").any():
        st.markdown('<div class="cs" style="margin-top:12px">“Populer global” melengkapi daftar karena klaster ini '
                    "memiliki sedikit buku.</div>", unsafe_allow_html=True)

    section("Peta klaster", "Siapa saja pembaca di tiap klaster",
            "Komposisi negara dan rata-rata usia. Klaster Anda ditandai warna navy.")
    c1, c2 = st.columns([1.5, 1], gap="medium")
    cc = T["cluster_country"].copy()
    tot = cc.groupby("Cluster")["Users"].transform("sum")
    cc["Share"] = 100 * cc["Users"] / tot
    cc["Negara"] = np.where(cc["Share"] >= 5, cc["Country"].map(pretty_country), "Lainnya")
    cc = cc.groupby(["Cluster", "Negara"], as_index=False)["Users"].sum()
    cc["ClusterLbl"] = "Klaster " + cc["Cluster"].astype(str)
    with c1:
        with st.container(key="card-cluster-country"):
            card_title("Komposisi negara per klaster")
            fig = px.bar(cc, x="ClusterLbl", y="Users", color="Negara", barmode="relative",
                         color_discrete_sequence=COUNTRY_COLORS)
            fig.update_layout(xaxis_title=None, yaxis_title="Pengguna")
            plot(style_fig(fig, 300))
    pf = T["cluster_profiles"].copy()
    pf["ClusterLbl"] = "Klaster " + pf["Cluster"].astype(str)
    with c2:
        with st.container(key="card-cluster-age"):
            card_title("Rata-rata usia per klaster")
            fig = go.Figure(go.Bar(x=pf["ClusterLbl"], y=pf["Rata_Usia"],
                                   marker_color=[NAVY if c == cl else MIST for c in pf["Cluster"]],
                                   hovertemplate="%{x}<br>%{y:.1f} tahun<extra></extra>"))
            plot(style_fig(fig, 300))
    with st.expander("Tabel profil klaster"):
        show_df(pf[["Cluster", "Label", "Jumlah_User", "Rata_Usia", "Negara_Dominan", "Persen_Negara_Dominan"]]
                .rename(columns={"Jumlah_User": "Jumlah user", "Rata_Usia": "Rata-rata usia",
                                 "Negara_Dominan": "Negara dominan", "Persen_Negara_Dominan": "% negara dominan"}))

# =====================================================================
# TAB 5 — EVALUASI
# =====================================================================
with tab_eval:
    section("Evaluasi", "Seberapa baik model bekerja",
            f"Skenario leave-one-out: satu buku disembunyikan per pengguna, lalu dicek apakah muncul di Top-"
            f"{params['top_k']}. α dipilih pada pengguna <i>tuning</i> ({int(100 * params['tune_fraction'])}%); "
            f"hasil akhir dilaporkan pada pengguna <i>uji</i> yang terpisah "
            f"({params['n_repeats']} ulangan × {params['n_eval_users']} pengguna).")

    tr = T["tune_results"].copy()
    cf_colors = {"model": NAVY, "item": CLAY}
    fig = go.Figure()
    for cf_key in CF_LABELS:
        d = tr[tr["CF"] == cf_key]
        fig.add_trace(go.Scatter(x=d["Alpha"], y=d["HitRate10"], mode="lines+markers", name=CF_LABELS[cf_key],
                                 line=dict(color=cf_colors[cf_key], width=2.5), marker=dict(size=6),
                                 error_y=dict(type="data", array=d["SE"], visible=True, thickness=1,
                                              color=cf_colors[cf_key]),
                                 hovertemplate="α = %{x}<br>Hit Rate = %{y:.4f}<extra></extra>"))
        a = art.opt_alpha[cf_key]["alpha"]
        pt = d[d["Alpha"].round(2) == round(a, 2)]
        fig.add_trace(go.Scatter(x=pt["Alpha"], y=pt["HitRate10"], mode="markers", showlegend=False, hoverinfo="skip",
                                 marker=dict(symbol="star", size=16, color=GOLD, line=dict(color="#fff", width=1.5))))
    fig.update_layout(xaxis_title="α (bobot CF)", yaxis_title=f"Hit Rate@{params['top_k']}")
    c1, c2 = st.columns([2, 1], gap="medium")
    with c1:
        with st.container(key="card-tune"):
            card_title("Tuning α", "Rata-rata ± galat baku pada pengguna tuning · bintang emas = α optimal")
            plot(style_fig(fig, 340))
    with c2:
        with st.container(key="card-opt"):
            card_title("α optimal")
            for cf_key in CF_LABELS:
                a = art.opt_alpha[cf_key]
                st.markdown(stats_strip([(CF_LABELS[cf_key], f"{a['alpha']:.1f}",
                                          f"Hit Rate@{params['top_k']} tuning {a['hit_tune']:.4f}")], small=True),
                            unsafe_allow_html=True)
                st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)
                if a["alpha"] in (0.0, 1.0):
                    st.markdown('<div class="note warn">α* di batas grid: satu komponen mendominasi sepenuhnya.</div>',
                                unsafe_allow_html=True)

    section("Hasil akhir", "Perbandingan metode pada pengguna uji")
    te = T["test_results"].copy()
    te["Kind"] = np.select(
        [te["Method"].str.startswith("Popularitas"), te["Method"].str.startswith("Content"),
         te["Method"].str.startswith("CF only")],
        ["Popularitas global", "Konten saja", "CF saja"], default="Hybrid (α optimal)")
    te["CFlbl"] = te["CF"].map(CF_LABELS)
    fig = px.bar(te, x="Kind", y="HitRate10", color="Kind", facet_col="CFlbl", error_y="SE",
                 category_orders={"Kind": ["Popularitas global", "Konten saja", "CF saja", "Hybrid (α optimal)"]},
                 color_discrete_map={"Popularitas global": MIST, "Konten saja": GOLD, "CF saja": SAGE,
                                     "Hybrid (α optimal)": NAVY})
    fig.update_layout(showlegend=False, yaxis_title=f"Hit Rate@{params['top_k']}")
    fig.for_each_annotation(lambda a: a.update(text=a.text.split("=", 1)[-1]))
    fig.update_xaxes(title=None)
    with st.container(key="card-test"):
        card_title("Hit Rate@10 pada pengguna uji", "Dibandingkan dengan baseline popularitas global")
        plot(style_fig(fig, 340))
    with st.expander("Tabel lengkap"):
        show_df(te[["CFlbl", "Method", "HitRate10", "NDCG10", "SE", "N"]].rename(columns={"CFlbl": "CF"}).round(4))

    section("Pengguna baru", "Klaster vs popularitas global",
            "Apakah daftar per klaster usia dan negara lebih tepat daripada daftar populer yang sama untuk semua?")
    ev = cold["eval"]
    diff = ev["hit_cluster_test"] - ev["hit_global_test"]
    st.markdown(stats_strip([
        ("Klaster terpilih", f"k = {cold['k']}", SCORE_METHOD_LABELS[cold["method"]]),
        ("Hit Rate klaster", f"{ev['hit_cluster_test']:.4f}", "pengguna uji"),
        ("Hit Rate global", f"{ev['hit_global_test']:.4f}", "pengguna uji"),
        ("Selisih", f"{diff:+.4f}", "klaster − global"),
    ]), unsafe_allow_html=True)
    if diff <= 0:
        st.markdown('<div class="note warn" style="margin-top:14px"><b>Catatan jujur:</b> klaster usia dan negara '
                    "belum mengungguli popularitas global pada data uji. Usia dan negara adalah sinyal selera yang "
                    "lemah; fitur tambahan akan membantu bila tersedia.</div>", unsafe_allow_html=True)
    st.markdown("<div style='height:16px'></div>", unsafe_allow_html=True)
    ks, ce = T["k_selection"], T["cold_eval"]
    c1, c2 = st.columns(2, gap="medium")
    with c1:
        with st.container(key="card-sil"):
            card_title("Silhouette vs jumlah klaster")
            fig = go.Figure(go.Scatter(x=ks["k"], y=ks["Silhouette"], mode="lines+markers",
                                       line=dict(color=NAVY, width=2.5)))
            fig.update_layout(xaxis_title="k", yaxis_title="Silhouette", xaxis=dict(dtick=1))
            plot(style_fig(fig, 290))
    with c2:
        with st.container(key="card-khit"):
            card_title("Hit Rate vs jumlah klaster", "Pengguna tuning · garis putus-putus = popularitas global")
            d = ce[(ce["Strategy"] == "cluster") & (ce["Role"] == "tune")]
            fig = go.Figure()
            for m_key, color in zip(SCORE_METHOD_LABELS, [NAVY, GOLD, SAGE]):
                dm = d[d["Method"] == m_key]
                fig.add_trace(go.Scatter(x=dm["k"], y=dm["HitRate10"], mode="lines+markers",
                                         name=SCORE_METHOD_LABELS[m_key], line=dict(color=color, width=2)))
            g = ce[(ce["Strategy"] == "global") & (ce["Role"] == "tune") & (ce["Method"] == cold["method"])]
            if len(g):
                fig.add_hline(y=float(g["HitRate10"].iloc[0]), line_dash="dash", line_color=SLATE)
            fig.update_layout(xaxis_title="k", yaxis_title="Hit Rate@10", xaxis=dict(dtick=1))
            plot(style_fig(fig, 290))

    with st.expander("Metodologi dan keterbatasan"):
        st.markdown(
            f"""
- **Content-based:** TF-IDF atas judul, penulis, dan penerbit; kemiripan cosine.
- **CF item-based:** cosine antar kolom matriks pengguna × buku (rating eksplisit dianggap 1).
- **CF model-based:** SVD terpotong ({params['svd_rank']} faktor), cosine pada vektor laten buku.
- **Hybrid:** `skor = α·CF + (1−α)·Konten`; α dipilih dengan grid 0–1 (langkah 0,1), kriteria Hit Rate@{params['top_k']}.
- **Pengguna baru:** K-Means pada usia (ter-skala) dan one-hot negara; ranking buku per klaster.
- **Keterbatasan:** evaluasi offline dengan satu buku tersembunyi per pengguna; model-based dilatih pada
  feedback positif, bukan memprediksi nilai rating; sampul buku memakai URL lama dari dataset sehingga sebagian
  tidak tampil dan diganti sampul tipografis.
"""
        )

st.markdown(
    '<div class="foot"><span>Bookmatch · Hybrid Book Recommender</span>'
    "<span>Data: Book-Crossing (Ziegler et al., 2005)</span></div>",
    unsafe_allow_html=True,
)
