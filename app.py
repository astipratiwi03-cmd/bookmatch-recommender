"""
BookMatch — Discover Your Next Read
Dashboard Streamlit untuk Hybrid Book Recommender (Book-Crossing).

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
import plotly.graph_objects as go
import streamlit as st

from recsys import (
    CF_LABELS,
    load_artifacts,
    pretty_country,
    recommend_coldstart,
    recommend_similar,
)

ART_DIR = Path(__file__).parent / "artifacts"

BRAND, AMBER, TEAL, INK, GREY = "#3442C4", "#C77F0A", "#009383", "#17172B", "#C9CAD8"
COVER_COLORS = ["#27348B", "#7B2D43", "#0F5D55", "#4B2E70", "#8A5200", "#1D4E6E", "#33354D", "#8C3B22"]
PAGES = ["For You", "Discover", "Similar Books", "My Shelf", "Insights", "Model Lab"]
SCORE_LABELS = {
    "popularity": "Popularity (rating count)",
    "weighted": "Popularity × average rating",
    "bayesian": "Bayesian average rating",
}
MAX_FAVORITES = 5

st.set_page_config(
    page_title="BookMatch — Discover Your Next Read",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# =====================================================================
# DESIGN SYSTEM
# =====================================================================
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,600;12..96,700&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');
:root{--ink:#17172B;--ink2:#46475E;--muted:#6E6F85;--line:#E7E7F0;--soft:#F5F5FA;--brand:#3442C4;
  --deep:#1B1F5E;--amber:#F2A91D;
  --display:'Bricolage Grotesque','Plus Jakarta Sans',system-ui,sans-serif;
  --body:'Plus Jakarta Sans',system-ui,-apple-system,'Segoe UI',sans-serif;}
html,body,.stApp{background:#FFFFFF;color:var(--ink);font-family:var(--body);}
.stApp p,.stApp label,.stApp input,.stApp button{font-family:var(--body);}
.block-container,[data-testid="stMainBlockContainer"]{max-width:1220px;padding:1.4rem 2rem 4rem 2rem;}
#MainMenu,footer,[data-testid="stToolbar"],[data-testid="stDecoration"],[data-testid="stSidebar"],
[data-testid="stSidebarCollapsedControl"]{display:none;}
header[data-testid="stHeader"]{background:transparent;height:0;}

/* Buttons and fields */
.stApp button[data-testid^="stBaseButton"]{border-radius:999px;font-weight:600;min-height:2.4rem;}
.stApp button[data-testid="stBaseButton-secondary"],
.stApp button[data-testid="stBaseButton-secondaryFormSubmit"]{background:#fff;border:1px solid #D6D7E4;color:var(--ink);}
.stApp button[data-testid="stBaseButton-secondary"]:hover,
.stApp button[data-testid="stBaseButton-secondaryFormSubmit"]:hover{border-color:var(--brand);color:var(--brand);}
.stApp button[data-testid="stBaseButton-primary"],
.stApp button[data-testid="stBaseButton-primaryFormSubmit"]{background:var(--brand);border:1px solid var(--brand);color:#fff;}
.stApp button[data-testid^="stBaseButton-primary"] p{color:#fff;}
.stApp button:focus-visible{outline:3px solid var(--amber);outline-offset:2px;}
label[data-testid="stWidgetLabel"] p{font-size:.84rem;font-weight:600;color:var(--ink2);}
div[data-baseweb="select"]>div,div[data-baseweb="input"],div[data-baseweb="base-input"]{border-radius:12px;}
[data-testid="stForm"]{border:0;padding:0;}
[data-testid="stExpander"] details{border:1px solid var(--line);border-radius:14px;}

/* Header and navigation */
.brand{display:flex;align-items:center;gap:10px;font-family:var(--display);font-weight:700;font-size:1.35rem;color:var(--ink);}
.logo{display:inline-flex;align-items:flex-end;gap:2px;height:22px;}
.logo i{width:6px;border-radius:2px 2px 0 0;background:var(--brand);height:22px;}
.logo i:nth-child(2){height:17px;background:var(--amber);}
.logo i:nth-child(3){height:20px;background:#009383;}
.st-key-nav{border-bottom:1px solid var(--line);margin-bottom:8px;}
.st-key-nav [role="radiogroup"]{gap:4px 28px;flex-wrap:wrap;}
.st-key-nav label[data-baseweb="radio"]{margin:0;padding:10px 0;border-bottom:3px solid transparent;cursor:pointer;}
.st-key-nav label[data-baseweb="radio"]>div:first-child{display:none;}
.st-key-nav label[data-baseweb="radio"] p{font-weight:600;color:var(--muted);font-size:.94rem;}
.st-key-nav label[data-baseweb="radio"]:has(input:checked){border-bottom-color:var(--brand);}
.st-key-nav label[data-baseweb="radio"]:has(input:checked) p{color:var(--ink);}
.st-key-nav label[data-baseweb="radio"]:has(input:focus-visible){outline:3px solid var(--amber);}
.st-key-account{align-items:flex-end;}

/* Onboarding */
.welcome{background:var(--deep);border-radius:28px;padding:44px 40px 0 40px;color:#fff;overflow:hidden;min-height:580px;
  display:flex;flex-direction:column;justify-content:space-between;}
.welcome h1{font-family:var(--display);font-size:2.9rem;line-height:1.06;letter-spacing:-.025em;color:#fff;margin:34px 0 14px;padding:0;}
.welcome p{color:#C9CCF2;font-size:1.02rem;line-height:1.65;max-width:420px;margin:0;}
.welcome .brand{color:#fff;}.welcome .logo i:first-child{background:#fff;}
.fan{display:flex;justify-content:center;align-items:flex-end;height:240px;margin-top:30px;}
.fan .bk-cover{width:128px;flex:0 0 128px;margin:0 -12px -22px;transform-origin:bottom center;}
.fan .bk-cover:nth-child(1){transform:rotate(-14deg) translateY(14px);}
.fan .bk-cover:nth-child(2){transform:rotate(-7deg);z-index:1;}
.fan .bk-cover:nth-child(3){transform:translateY(-14px);z-index:2;}
.fan .bk-cover:nth-child(4){transform:rotate(7deg);z-index:1;}
.fan .bk-cover:nth-child(5){transform:rotate(14deg) translateY(14px);}
.st-key-signup{padding:48px 8px 0 28px;}
.steps{display:flex;gap:6px;margin-bottom:10px;}
.steps i{height:5px;width:44px;border-radius:5px;background:var(--line);}
.steps i.on{background:var(--brand);}
.stepno{font-size:.82rem;color:var(--muted);margin-bottom:26px;}
.formhead h2{font-family:var(--display);font-size:2rem;letter-spacing:-.02em;margin:0 0 8px;padding:0;color:var(--ink);}
.formhead p{color:var(--muted);line-height:1.6;margin:0 0 20px;}
.fine{font-size:.78rem;color:var(--muted);line-height:1.55;margin-top:10px;}

/* Headings */
.hello{background:var(--soft);border-radius:24px;padding:34px 38px;margin:14px 0 6px;display:flex;
  justify-content:space-between;align-items:center;gap:30px;flex-wrap:wrap;}
.hello h1{font-family:var(--display);font-size:2.4rem;letter-spacing:-.025em;margin:0 0 8px;padding:0;color:var(--ink);}
.hello p{margin:0;color:var(--ink2);max-width:560px;line-height:1.6;}
.facts{display:flex;gap:36px;}
.facts b{display:block;font-family:var(--display);font-size:1.6rem;color:var(--ink);}
.facts span{font-size:.8rem;color:var(--muted);}
.head{margin:34px 0 14px;}
.head h2{font-family:var(--display);font-size:1.55rem;letter-spacing:-.015em;margin:0;padding:0;color:var(--ink);}
.head p{margin:4px 0 0;color:var(--muted);font-size:.92rem;max-width:700px;line-height:1.55;}

/* Books */
.bk-cover{position:relative;aspect-ratio:2/3;width:100%;max-width:220px;border-radius:4px 10px 10px 4px;overflow:hidden;
  box-shadow:0 16px 24px -14px rgba(23,23,43,.55);}
.bk-cover:after{content:"";position:absolute;inset:0;background:linear-gradient(90deg,rgba(0,0,0,.24),rgba(255,255,255,.16) 4%,transparent 10%);}
.bk-ph{position:absolute;inset:0;padding:14px 12px 12px 16px;display:flex;flex-direction:column;justify-content:space-between;color:#fff;}
.bk-ph b{font-family:var(--display);font-size:.95rem;line-height:1.2;display:-webkit-box;-webkit-line-clamp:5;-webkit-box-orient:vertical;overflow:hidden;}
.bk-ph span{font-size:.68rem;opacity:.85;}
.bk-img{position:absolute;inset:0;background-size:cover;background-position:center;}
.bk-title{font-weight:700;font-size:.9rem;line-height:1.35;margin-top:12px;min-height:2.7em;color:var(--ink);
  display:-webkit-box;-webkit-line-clamp:2;-webkit-box-orient:vertical;overflow:hidden;}
.bk-author,.bk-meta{font-size:.78rem;color:var(--muted);white-space:nowrap;overflow:hidden;text-overflow:ellipsis;}
.bk-meta{margin-top:4px;}.star{color:var(--amber);}
.bk-why{font-size:.74rem;font-weight:600;color:var(--brand);margin-top:6px;}
[class*="st-key-act"]{flex-direction:row;flex-wrap:wrap;gap:6px;margin-bottom:18px;}
[class*="st-key-act"]>div{width:auto!important;flex:0 0 auto;}
[class*="st-key-act"] button{min-height:1.9rem!important;padding:2px 12px;}
[class*="st-key-act"] button p{font-size:.76rem;}

.feature{display:flex;gap:26px;align-items:center;background:var(--soft);border-radius:20px;padding:24px;margin:6px 0;}
.feature .bk-cover{width:120px;flex:0 0 120px;}
.feature h3{font-family:var(--display);font-size:1.6rem;line-height:1.18;margin:0 0 4px;padding:0;color:var(--ink);}
.feature p{margin:0 0 6px;color:var(--ink2);}

/* Panels, stats, ranked lists */
[class*="st-key-panel"]{border:1px solid var(--line);border-radius:18px;padding:20px 22px;}
.pt{font-weight:700;font-size:.98rem;color:var(--ink);}.ps{font-size:.8rem;color:var(--muted);margin-top:2px;}
.stats{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:12px;margin:6px 0 10px;}
.stat{background:var(--soft);border-radius:16px;padding:16px 18px;}
.stat .l{font-size:.8rem;font-weight:600;color:var(--muted);}
.stat .v{font-family:var(--display);font-size:1.75rem;font-weight:700;color:var(--ink);line-height:1.2;margin-top:4px;}
.stat .h{font-size:.76rem;color:var(--muted);}
.row{display:flex;gap:14px;align-items:center;padding:10px 0;border-bottom:1px solid var(--line);}
.row:last-child{border:0;}
.row .n{font-family:var(--display);font-weight:700;color:var(--brand);width:20px;}
.row .m{flex:1;min-width:0;}
.row .t{font-size:.86rem;font-weight:600;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;}
.row .s{font-size:.75rem;color:var(--muted);}
.row .val{font-size:.82rem;font-weight:600;color:var(--ink2);}
.note{background:#FFF7E6;border-radius:14px;padding:14px 18px;font-size:.9rem;line-height:1.6;color:#4D3A0B;margin:10px 0;}
.empty{border:1.5px dashed #D6D7E4;border-radius:18px;padding:40px;text-align:center;color:var(--muted);margin:10px 0 14px;}
.empty b{display:block;color:var(--ink);font-size:1.05rem;margin-bottom:4px;}
.foot{margin-top:56px;padding-top:18px;border-top:1px solid var(--line);color:var(--muted);font-size:.8rem;}

@media (max-width:760px){
  .block-container,[data-testid="stMainBlockContainer"]{padding:1rem 1rem 3rem;}
  .welcome{min-height:0;padding:28px 24px 0;}.welcome h1{font-size:2.1rem;}
  .st-key-signup{padding:16px 0 0;}
  .hello{padding:24px;}.hello h1{font-size:1.8rem;}
  [class*="st-key-shelf"] [data-testid="stHorizontalBlock"]{flex-direction:row;flex-wrap:wrap;}
  [class*="st-key-shelf"] [data-testid="stColumn"]{min-width:calc(50% - 12px)!important;flex:0 0 calc(50% - 12px)!important;}
  .fan{display:none;}.welcome{padding-bottom:28px;}
}
</style>
"""


# =====================================================================
# HELPERS
# =====================================================================
def md(content: str):
    st.markdown(content, unsafe_allow_html=True)


def esc(x) -> str:
    # '$' di-escape agar Streamlit tidak membacanya sebagai rumus LaTeX
    return html.escape(str(x), quote=True).replace("$", "&#36;")


def fmt(n) -> str:
    return f"{float(n):,.0f}"


def short(text, n: int = 40) -> str:
    return textwrap.shorten(str(text), width=n, placeholder="…")


def clean_name(raw: str) -> str:
    """Hanya huruf, angka, spasi, titik, apostrof, dan tanda hubung."""
    name = re.sub(r"[^\w .'\-]|_", "", str(raw))
    return re.sub(r"\s+", " ", name).strip()[:30]


def country_label(c: str) -> str:
    if c == "other":
        return "Other country"
    return "USA" if c == "usa" else pretty_country(c)


def heading(title: str, sub: str = ""):
    md(f'<div class="head"><h2>{esc(title)}</h2>' + (f"<p>{esc(sub)}</p>" if sub else "") + "</div>")


def panel_title(title: str, sub: str = ""):
    md(f'<div class="pt">{esc(title)}</div>' + (f'<div class="ps">{esc(sub)}</div>' if sub else ""))


def stats_grid(items):
    md('<div class="stats">' + "".join(
        f'<div class="stat"><div class="l">{esc(l)}</div><div class="v">{esc(v)}</div>'
        f'<div class="h">{esc(h)}</div></div>' for l, v, h in items) + "</div>")


def ranked_list(rows):
    """rows: [(title, subtitle, value_text)]"""
    md("<div>" + "".join(
        f'<div class="row"><div class="n">{i}</div><div class="m"><div class="t">{esc(t)}</div>'
        + (f'<div class="s">{esc(s)}</div>' if s else "") + f'</div><div class="val">{esc(v)}</div></div>'
        for i, (t, s, v) in enumerate(rows, 1)) + "</div>")


def cover_html(title, author, url) -> str:
    """Sampul asli bila ada; di bawahnya sampul tipografis sebagai cadangan."""
    url = str(url or "").strip().replace("http://", "https://")
    img = f'<div class="bk-img" style="background-image:url(\'{esc(url)}\')"></div>' if url else ""
    color = COVER_COLORS[zlib.crc32(str(title).encode("utf-8")) % len(COVER_COLORS)]
    return (f'<div class="bk-cover" style="background:{color}"><div class="bk-ph">'
            f'<b>{esc(short(title, 60))}</b><span>{esc(short(author, 26))}</span></div>{img}</div>')


# ---------------- actions (callbacks) ----------------
def toggle_save(isbn: str):
    saved = st.session_state.saved
    if isbn in saved:
        saved.remove(isbn)
        st.toast("Removed from My Shelf")
    else:
        saved.append(isbn)
        st.toast("Saved to My Shelf")


def open_similar(isbn: str):
    st.session_state.seed = isbn
    st.session_state.page = "Similar Books"


def go_to(page: str):
    st.session_state.page = page


def edit_profile():
    st.session_state.onboarded = False
    st.session_state.step = 1


def sign_out():
    for key in list(st.session_state.keys()):
        del st.session_state[key]


def shelf(df: pd.DataFrame, key: str, why=None, cols: int = 6):
    """Grid buku dengan tombol Save dan Similar. why: fungsi(row) -> alasan singkat."""
    rows = df.to_dict("records")
    with st.container(key=f"shelf-{key}"):
        for start in range(0, len(rows), cols):
            for col, r in zip(st.columns(cols, gap="medium"), rows[start:start + cols]):
                meta = []
                if pd.notna(r.get("Avg_Rating")):
                    meta.append(f'<span class="star">★</span> {float(r["Avg_Rating"]):.1f}')
                if pd.notna(r.get("Read_Count")):
                    meta.append(f'{fmt(r["Read_Count"])} readers')
                with col:
                    md(cover_html(r["Book_Title"], r["Book_Author"], r.get("Image_URL_M", ""))
                       + f'<div class="bk-title" title="{esc(r["Book_Title"])}">{esc(r["Book_Title"])}</div>'
                       + f'<div class="bk-author">{esc(r["Book_Author"])}</div>'
                       + f'<div class="bk-meta">{"&nbsp;&nbsp; ".join(meta)}</div>'
                       + (f'<div class="bk-why">{esc(why(r))}</div>' if why else ""))
                    isbn = r["ISBN"]
                    with st.container(key=f"act-{key}-{isbn}"):
                        st.button("Saved ✓" if isbn in st.session_state.saved else "Save",
                                  key=f"save-{key}-{isbn}", on_click=toggle_save, args=(isbn,))
                        st.button("Similar", key=f"sim-{key}-{isbn}", on_click=open_similar, args=(isbn,))


def plot(fig, height=300):
    fig.update_layout(
        template="plotly_white", height=height, margin=dict(l=4, r=4, t=16, b=4),
        font=dict(family="Plus Jakarta Sans, sans-serif", size=12, color="#46475E"),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", bargap=0.3,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        hoverlabel=dict(bgcolor=INK, bordercolor=INK, font=dict(color="#fff")),
    )
    fig.update_xaxes(showgrid=False, zeroline=False, linecolor="#D6D7E4")
    fig.update_yaxes(gridcolor="#EEEEF4", zeroline=False)
    st.plotly_chart(fig, config={"displayModeBar": False})


# =====================================================================
# DATA & SESSION
# =====================================================================
@st.cache_resource(show_spinner="Opening the library…")
def get_art():
    return load_artifacts(ART_DIR)


md(re.sub(r"\n\s*\n", "\n", CSS))

if not (ART_DIR / "config.json").exists():
    st.error("Folder `artifacts/` belum ada. Jalankan notebook sampai bagian *Ekspor artefak*, lalu coba lagi.")
    st.stop()

art = get_art()
books = art.books.copy()
books["Year_Of_Publication"] = pd.to_numeric(books["Year_Of_Publication"], errors="coerce")
by_isbn = books.set_index("ISBN", drop=False)
popular = books.sort_values("Read_Count", ascending=False)
stats, params, cold, T = art.config["stats"], art.config["params"], art.cold, art.tables
# Metode CF bawaan dipilih dari skor pengguna tuning (bukan pengguna uji)
BEST_CF = max(art.opt_alpha, key=lambda c: art.opt_alpha[c]["hit_tune"])
COUNTRIES = list(cold["country_top"]) + ["other"]

for k, v in {"onboarded": False, "step": 1, "saved": [], "page": PAGES[0],
             "profile": {"name": "", "age": 22, "country": COUNTRIES[0], "favorites": []}}.items():
    st.session_state.setdefault(k, v)
profile = st.session_state.profile


def book_label(isbn: str) -> str:
    return f"{by_isbn.at[isbn, 'Book_Title']} — {by_isbn.at[isbn, 'Book_Author']}"


def logo_html() -> str:
    return '<div class="brand"><span class="logo"><i></i><i></i><i></i></span>BookMatch</div>'


# =====================================================================
# ONBOARDING (kunjungan pertama)
# =====================================================================
def step_header(step: int, title: str, sub: str):
    bars = "".join(f'<i class="{"on" if i <= step else ""}"></i>' for i in (1, 2, 3))
    md(f'<div class="steps">{bars}</div><div class="stepno">Step {step} of 3</div>'
       f'<div class="formhead"><h2>{esc(title)}</h2><p>{esc(sub)}</p></div>')


def finish_onboarding():
    st.session_state.onboarded = True
    st.session_state.page = PAGES[0]
    st.rerun()


def onboarding():
    left, right = st.columns([1.05, 1], gap="large")
    with left:
        fan = "".join(cover_html(r.Book_Title, r.Book_Author, r.Image_URL_M)
                      for r in popular.head(5).itertuples())
        md('<div class="welcome"><div>' + logo_html()
           + "<h1>Your next favourite book starts here.</h1>"
           + f"<p>Rekomendasi dari {fmt(stats['catalog_books'])} judul, disesuaikan dengan profil dan "
             "selera baca kamu.</p></div>"
           + f'<div class="fan">{fan}</div></div>')

    with right, st.container(key="signup"):
        step = st.session_state.step
        if step == 1:
            step_header(1, "Welcome! What's your name?", "Kami pakai namamu untuk menyapa di halaman utama.")
            with st.form("step1"):
                name = st.text_input("Your name", value="" if profile["name"] == "Guest" else profile["name"], placeholder="e.g. Asti Pratiwi",
                                     max_chars=30)
                go = st.form_submit_button("Continue", type="primary")
            if go:
                if clean_name(name):
                    profile["name"] = clean_name(name)
                    st.session_state.step = 2
                    st.rerun()
                else:
                    st.error("Isi namamu dulu untuk melanjutkan.")
            if st.button("Browse as guest"):
                profile["name"] = "Guest"
                finish_onboarding()
            md('<div class="fine">Tanpa password. Profil hanya tersimpan selama sesi ini dan hilang jika '
               "halaman dimuat ulang.</div>")

        elif step == 2:
            step_header(2, f"Nice to meet you, {profile['name']}.",
                        "Usia dan negara membantu kami mencari pembaca dengan profil yang mirip.")
            with st.form("step2"):
                age = st.number_input("Age", 5, 100, int(profile["age"]))
                country = st.selectbox("Country", COUNTRIES, index=COUNTRIES.index(profile["country"]),
                                       format_func=country_label)
                back_col, next_col = st.columns([1, 2])
                # Tombol utama dideklarasikan lebih dulu agar Enter = Continue
                go = next_col.form_submit_button("Continue", type="primary")
                back = back_col.form_submit_button("Back")
            if go or back:
                profile.update(age=int(age), country=country)
                st.session_state.step = 3 if go else 1
                st.rerun()

        else:
            step_header(3, "Pick books you already love.",
                        f"Opsional, maksimal {MAX_FAVORITES} buku. Makin tepat pilihanmu, makin personal hasilnya.")
            options = popular["ISBN"].head(1500).tolist()
            options += [i for i in profile["favorites"] if i not in options]
            with st.form("step3"):
                favs = st.multiselect("Favourite books", options, default=profile["favorites"],
                                      format_func=book_label, max_selections=MAX_FAVORITES,
                                      placeholder="Search by title or author")
                back_col, next_col = st.columns([1, 2])
                go = next_col.form_submit_button("Show my recommendations", type="primary")
                back = back_col.form_submit_button("Back")
            if go or back:
                profile["favorites"] = list(favs)
                if go:
                    finish_onboarding()
                st.session_state.step = 2
                st.rerun()


# =====================================================================
# PAGE: FOR YOU
# =====================================================================
def page_for_you():
    favs = [i for i in profile["favorites"] if i in by_isbn.index]
    picks = recommend_coldstart(art, profile["age"], profile["country"], top_n=12 + len(favs))
    cluster = int(picks["Cluster"].iloc[0])
    peers = T["cluster_profiles"].set_index("Cluster").loc[cluster]
    picks = picks[~picks["ISBN"].isin(favs)].head(12)
    guest = profile["name"] == "Guest"

    facts = [(fmt(peers["Jumlah_User"]), "readers like you"),
             (str(len(favs)), "favourite books"),
             (str(len(st.session_state.saved)), "saved to shelf")]
    intro = ("Kamu sedang menjelajah sebagai tamu. Buat profil lewat menu di kanan atas agar hasilnya lebih personal."
             if guest else
             f"Pilihan ini disusun untuk pembaca usia {profile['age']} dari "
             f"{country_label(profile['country'])}, ditambah buku favoritmu.")
    md(f'<div class="hello"><div><h1>{"Hello there" if guest else "Hello, " + esc(profile["name"])} 👋</h1>'
       f"<p>{esc(intro)}</p></div><div class='facts'>"
       + "".join(f"<div><b>{v}</b><span>{l}</span></div>" for v, l in facts) + "</div></div>")

    heading("Picked for readers like you",
            "Buku yang paling diminati kelompok pembaca dengan usia dan negara yang mirip denganmu.")
    shelf(picks, "picks")

    for n, isbn in enumerate(favs[:3]):
        similar = recommend_similar(art, isbn, cf_type=BEST_CF, top_n=6 + len(favs))
        similar = similar[~similar["ISBN"].isin(favs)].head(6)
        heading(f"Because you liked {short(by_isbn.at[isbn, 'Book_Title'], 48)}",
                "Gabungan kemiripan isi buku dan kebiasaan pembaca lain.")
        shelf(similar, f"because{n}")

    heading("Popular with all readers", "Paling banyak dibaca di seluruh koleksi.")
    shelf(popular.head(6), "popular")


# =====================================================================
# PAGE: DISCOVER
# =====================================================================
def reset_catalog_page():
    st.session_state.catalog_page = 1


def turn_page(delta: int):
    st.session_state.catalog_page += delta


def page_discover():
    heading("Discover", "Cari judul, penulis, atau penerbit di seluruh koleksi.")
    c1, c2, c3, c4 = st.columns([3, 1.4, 1.2, 1])
    q = c1.text_input("Search", placeholder="Try “Grisham” or “Harry Potter”", on_change=reset_catalog_page)
    sort_by = c2.selectbox("Sort by", ["Most popular", "Highest rated", "Newest", "Title A–Z"],
                           on_change=reset_catalog_page)
    min_ratings = c3.selectbox("Minimum ratings", [0, 5, 10, 25, 50], on_change=reset_catalog_page)
    view = c4.radio("View", ["Grid", "Table"], horizontal=True, on_change=reset_catalog_page)

    df = books
    if q.strip():
        mask = np.zeros(len(df), dtype=bool)
        for col in ("Book_Title", "Book_Author", "Publisher"):
            mask |= df[col].str.contains(q.strip(), case=False, regex=False, na=False).to_numpy()
        df = df[mask]
    df = df[df["Rating_Count"] >= min_ratings]
    if sort_by == "Most popular":
        df = df.sort_values("Read_Count", ascending=False)
    elif sort_by == "Highest rated":
        df = df.sort_values(["Avg_Rating", "Rating_Count"], ascending=False, na_position="last")
    elif sort_by == "Newest":
        df = df.sort_values("Year_Of_Publication", ascending=False, na_position="last")
    else:
        df = df.sort_values("Book_Title", key=lambda s: s.str.lower())

    if df.empty:
        md('<div class="empty"><b>No books found</b>Coba kata kunci lain atau turunkan minimum ratings.</div>')
        return

    size = 18 if view == "Grid" else 25
    n_pages = int(np.ceil(len(df) / size))
    st.session_state.setdefault("catalog_page", 1)
    page = min(max(st.session_state.catalog_page, 1), n_pages)
    st.session_state.catalog_page = page
    st.caption(f"{fmt(len(df))} books found. Page {fmt(page)} of {fmt(n_pages)}.")
    chunk = df.iloc[(page - 1) * size: page * size]

    if view == "Grid":
        shelf(chunk, "catalog")
    else:
        tbl = chunk[["Image_URL_M", "Book_Title", "Book_Author", "Publisher", "Year_Of_Publication",
                     "Read_Count", "Avg_Rating"]].copy()
        tbl["Image_URL_M"] = tbl["Image_URL_M"].str.replace("http://", "https://", regex=False)
        st.dataframe(tbl, hide_index=True, column_config={
            "Image_URL_M": st.column_config.ImageColumn("Cover", width="small"),
            "Book_Title": "Title", "Book_Author": "Author", "Publisher": "Publisher",
            "Year_Of_Publication": st.column_config.NumberColumn("Year", format="%d"),
            "Read_Count": st.column_config.NumberColumn("Readers", format="%d"),
            "Avg_Rating": st.column_config.ProgressColumn("Rating", min_value=0, max_value=10, format="%.1f"),
        })

    prev_col, _, next_col = st.columns([1, 4, 1])
    prev_col.button("Previous", disabled=page <= 1, on_click=turn_page, args=(-1,))
    next_col.button("Next page", disabled=page >= n_pages, on_click=turn_page, args=(1,))


# =====================================================================
# PAGE: SIMILAR BOOKS
# =====================================================================
def page_similar():
    heading("Similar Books", "Pilih satu buku yang kamu suka, lalu temukan bacaan yang sejalan.")
    order = popular["ISBN"].tolist()
    if st.session_state.get("seed") not in by_isbn.index:
        st.session_state.seed = (profile["favorites"] or order)[0]
    seed = st.selectbox("Start from a book", order, key="seed", format_func=book_label)

    with st.expander("Fine-tune the recommendation"):
        c1, c2, c3 = st.columns(3)
        cf_keys = list(CF_LABELS)
        cf_type = c1.radio("Collaborative filtering", cf_keys, index=cf_keys.index(BEST_CF),
                           format_func=CF_LABELS.get)
        best_alpha = float(art.opt_alpha[cf_type]["alpha"])
        auto = c2.toggle("Use the tuned α", value=True)
        alpha = c2.slider("α (weight of reader behaviour)", 0.0, 1.0, best_alpha if auto else 0.5, 0.05,
                          disabled=auto, help="0 = hanya kemiripan isi, 1 = hanya pola pembaca lain")
        if auto:
            alpha = best_alpha
        top_n = c3.slider("Number of books", 6, 18, 12, 6)

    b = by_isbn.loc[seed]
    details = [str(x) for x in (b["Publisher"],) if x]
    if pd.notna(b["Year_Of_Publication"]):
        details.append(str(int(b["Year_Of_Publication"])))
    details.append(f"{fmt(b['Read_Count'])} readers")
    md('<div class="feature">' + cover_html(b["Book_Title"], b["Book_Author"], b["Image_URL_M"])
       + f'<div><h3>{esc(b["Book_Title"])}</h3><p>by {esc(b["Book_Author"])}</p>'
         f'<div class="bk-author">{esc(", ".join(details))}</div></div></div>')

    recs = recommend_similar(art, seed, alpha=alpha, cf_type=cf_type, top_n=top_n)
    heading("You might also like")
    shelf(recs, "similar",
          why=lambda r: "Readers also enjoyed" if r["CF_Contrib"] >= r["Content_Contrib"] else "Similar content")

    with st.expander("How these scores are calculated"):
        st.caption(f"Skor hybrid = α × CF + (1 − α) × Content, dengan α = {alpha:.2f}.")
        st.dataframe(recs[["Rank", "Book_Title", "Hybrid_Score", "CF_Score", "Content_Score"]],
                     hide_index=True, column_config={
                         "Book_Title": "Title",
                         "Hybrid_Score": st.column_config.NumberColumn("Hybrid", format="%.3f"),
                         "CF_Score": st.column_config.NumberColumn("CF", format="%.3f"),
                         "Content_Score": st.column_config.NumberColumn("Content", format="%.3f"),
                     })


# =====================================================================
# PAGE: MY SHELF
# =====================================================================
def page_shelf():
    heading("My Shelf", "Buku yang kamu simpan selama sesi ini.")
    saved = [i for i in st.session_state.saved if i in by_isbn.index]
    if not saved:
        md('<div class="empty"><b>Your shelf is empty</b>Tekan Save pada buku mana pun untuk menyimpannya.</div>')
        st.button("Browse books", type="primary", on_click=go_to, args=("Discover",))
        return
    shelf(by_isbn.loc[saved], "mine")
    export = by_isbn.loc[saved, ["Book_Title", "Book_Author", "ISBN"]]
    st.download_button("Download reading list", export.to_csv(index=False).encode("utf-8"),
                       "my_reading_list.csv", "text/csv")


# =====================================================================
# PAGE: INSIGHTS
# =====================================================================
def page_insights():
    heading("Reading Insights", "Gambaran data Book-Crossing yang dipakai sistem.")
    stats_grid([
        ("Registered users", fmt(stats["total_users"]), "seluruh dataset"),
        ("Active readers", fmt(stats["active_users"]), f"minimal {params['min_user_ratings']} interaksi"),
        ("Books", fmt(stats["catalog_books"]), f"minimal {params['min_book_ratings']} interaksi"),
        ("Average rating", f"{stats['mean_rating']:.2f}", "skala 1–10"),
        ("Matrix sparsity", f"{100 * stats['sparsity']:.2f}%", "pengguna × buku"),
    ])
    c1, c2 = st.columns(2, gap="medium")
    with c1, st.container(key="panel-rating"):
        panel_title("Rating distribution", "Rating 0 (abu-abu) berarti interaksi implisit")
        rd = T["rating_dist"]
        fig = go.Figure(go.Bar(x=rd["Rating"], y=rd["Count"],
                               marker_color=[GREY if r == 0 else BRAND for r in rd["Rating"]],
                               hovertemplate="Rating %{x}<br>%{y:,}<extra></extra>"))
        fig.update_xaxes(dtick=1)
        plot(fig)
    with c2, st.container(key="panel-age"):
        panel_title("Reader age groups", "Jumlah pengguna per kelompok usia")
        ad = T["age_dist"].copy()
        ad["Group"] = pd.cut(ad["Age"], bins=[0, 12, 17, 24, 34, 44, 54, 64, 100],
                             labels=["≤12", "13–17", "18–24", "25–34", "35–44", "45–54", "55–64", "65+"])
        ad = ad.groupby("Group", observed=True)["Count"].sum()
        plot(go.Figure(go.Bar(x=ad.index.astype(str), y=ad.values, marker_color=BRAND,
                              hovertemplate="%{x}<br>%{y:,}<extra></extra>")))

    c1, c2, c3 = st.columns(3, gap="medium")
    with c1, st.container(key="panel-books"):
        panel_title("Most read books")
        ranked_list([(r.Book_Title, r.Book_Author, fmt(r.Read_Count)) for r in popular.head(8).itertuples()])
    with c2, st.container(key="panel-authors"):
        panel_title("Most read authors")
        top = books.groupby("Book_Author")["Read_Count"].sum().nlargest(8)
        ranked_list([(a, "", fmt(v)) for a, v in top.items()])
    with c3, st.container(key="panel-countries"):
        panel_title("Top reader countries")
        ranked_list([(country_label(r.Country), "", fmt(r.Count))
                     for r in T["country_dist"].head(8).itertuples(index=False)])


# =====================================================================
# PAGE: MODEL LAB
# =====================================================================
def page_lab():
    heading("Model Lab", f"Evaluasi leave-one-out: satu buku disembunyikan per pengguna, lalu dicek apakah "
                         f"muncul di Top-{params['top_k']}.")
    metric = f"Hit Rate@{params['top_k']}"
    stats_grid([(f"Best α, {CF_LABELS[c]}", f"{a['alpha']:.1f}", f"{metric} tuning {a['hit_tune']:.4f}")
                for c, a in art.opt_alpha.items()])

    with st.container(key="panel-tune"):
        panel_title("Alpha tuning", "Rata-rata ± standard error pada pengguna tuning")
        fig = go.Figure()
        for cf, color in (("model", BRAND), ("item", AMBER)):
            d = T["tune_results"][T["tune_results"]["CF"] == cf]
            fig.add_scatter(x=d["Alpha"], y=d["HitRate10"], name=CF_LABELS[cf], mode="lines+markers",
                            line=dict(color=color, width=2), marker=dict(size=8),
                            error_y=dict(type="data", array=d["SE"], thickness=1))
        fig.update_layout(xaxis_title="α", yaxis_title=metric)
        plot(fig, 320)

    heading("Final test results", "Diukur pada pengguna uji yang tidak dipakai saat memilih α.")
    te = T["test_results"].copy()
    te["Kind"] = np.select(
        [te["Method"].str.startswith("Popularitas"), te["Method"].str.startswith("Content"),
         te["Method"].str.startswith("CF only")],
        ["Popularity", "Content only", "CF only"], default="Hybrid")
    for col, cf in zip(st.columns(2, gap="medium"), CF_LABELS):
        d = te[te["CF"] == cf].set_index("Kind").reindex(["Popularity", "Content only", "CF only", "Hybrid"])
        with col, st.container(key=f"panel-test-{cf}"):
            panel_title(CF_LABELS[cf], metric)
            fig = go.Figure(go.Bar(x=d.index, y=d["HitRate10"], error_y=dict(type="data", array=d["SE"]),
                                   marker_color=[BRAND if k == "Hybrid" else GREY for k in d.index],
                                   hovertemplate="%{x}<br>%{y:.4f}<extra></extra>"))
            fig.update_yaxes(range=[0, float((te["HitRate10"] + te["SE"]).max()) * 1.1])
            plot(fig, 270)
    hit = te.set_index(["CF", "Kind"])["HitRate10"]
    behind = [CF_LABELS[c] for c in CF_LABELS if hit[(c, "Hybrid")] < hit[(c, "Content only")]]
    if behind:
        md(f'<div class="note"><b>Catatan:</b> pada data uji, hybrid {esc(" dan ".join(behind))} belum '
           "mengungguli Content only. Perhatikan juga standard error sebelum menyimpulkan metode mana yang terbaik."
           "</div>")
    with st.expander("Full results table"):
        st.dataframe(te[["CF", "Kind", "HitRate10", "NDCG10", "SE", "N"]].round(4), hide_index=True)

    heading("New-reader model", "K-Means pada usia dan negara, dibandingkan dengan daftar populer global.")
    ev = cold["eval"]
    stats_grid([
        ("Clusters", f"k = {cold['k']}", SCORE_LABELS[cold["method"]]),
        ("Cluster hit rate", f"{ev['hit_cluster_test']:.4f}", "pengguna uji"),
        ("Global hit rate", f"{ev['hit_global_test']:.4f}", "pengguna uji"),
        ("Difference", f"{ev['hit_cluster_test'] - ev['hit_global_test']:+.4f}", "cluster − global"),
    ])
    if ev["hit_cluster_test"] <= ev["hit_global_test"]:
        md('<div class="note"><b>Catatan:</b> cluster usia dan negara belum mengungguli popularitas global pada '
           "data uji. Keduanya adalah sinyal selera yang lemah.</div>")
    ks, ce = T["k_selection"], T["cold_eval"]
    c1, c2 = st.columns(2, gap="medium")
    with c1, st.container(key="panel-sil"):
        panel_title("Silhouette score by k")
        fig = go.Figure(go.Scatter(x=ks["k"], y=ks["Silhouette"], mode="lines+markers",
                                   line=dict(color=BRAND, width=2), marker=dict(size=8)))
        fig.update_layout(xaxis=dict(dtick=1, title="k"))
        plot(fig)
    with c2, st.container(key="panel-khit"):
        panel_title("Hit rate by k", "Pengguna tuning, garis putus-putus = popularitas global")
        fig = go.Figure()
        for (method, label), color in zip(SCORE_LABELS.items(), (BRAND, AMBER, TEAL)):
            d = ce[(ce["Strategy"] == "cluster") & (ce["Role"] == "tune") & (ce["Method"] == method)]
            fig.add_scatter(x=d["k"], y=d["HitRate10"], name=label, mode="lines+markers",
                            line=dict(color=color, width=2), marker=dict(size=8))
        base = ce[(ce["Strategy"] == "global") & (ce["Role"] == "tune") & (ce["Method"] == cold["method"])]
        if len(base):
            fig.add_hline(y=float(base["HitRate10"].iloc[0]), line_dash="dash", line_color="#8B8CA3")
        fig.update_layout(xaxis=dict(dtick=1, title="k"))
        plot(fig)

    with st.container(key="panel-clusters"):
        panel_title("Reader clusters")
        cp = T["cluster_profiles"]
        st.dataframe(pd.DataFrame({
            "Cluster": cp["Cluster"], "Readers": cp["Jumlah_User"], "Average age": cp["Rata_Usia"],
            "Main country": cp["Negara_Dominan"].map(country_label),
            "Share of main country (%)": cp["Persen_Negara_Dominan"],
        }), hide_index=True)

    with st.expander("Methodology and limitations"):
        st.markdown(f"""
- **Content-based:** TF-IDF atas judul, penulis, dan penerbit, dengan cosine similarity.
- **Collaborative filtering:** item-based (cosine) dan model-based (SVD, {params['svd_rank']} faktor).
- **Hybrid:** `score = α·CF + (1−α)·Content`, α dipilih lewat grid 0–1.
- **New readers:** K-Means pada usia dan one-hot negara, ranking buku per cluster.
- **Limitations:** evaluasi offline, model dilatih pada feedback positif (bukan prediksi nilai rating),
  dan sebagian sampul dari dataset sudah tidak tersedia.
""")


# =====================================================================
# APP
# =====================================================================
if not st.session_state.onboarded:
    onboarding()
    st.stop()

brand_col, account_col = st.columns([5, 1], vertical_alignment="center")
with brand_col:
    md(logo_html())
with account_col, st.container(key="account"):
    with st.popover(profile["name"]):
        st.button("Edit profile", on_click=edit_profile)
        st.button("Sign out", on_click=sign_out)

with st.container(key="nav"):
    st.radio("Navigation", PAGES, key="page", horizontal=True, label_visibility="collapsed")

{
    "For You": page_for_you,
    "Discover": page_discover,
    "Similar Books": page_similar,
    "My Shelf": page_shelf,
    "Insights": page_insights,
    "Model Lab": page_lab,
}[st.session_state.page]()

md('<div class="foot">BookMatch, hybrid book recommender. Data: Book-Crossing (Ziegler et al., 2005).</div>')
