import streamlit as st
import requests
import pickle
import os
import json
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="CineMatch", page_icon="🎬", layout="wide")
 
TMDB_KEY     = "8265bd1679663a7ea12ac168da84d2e8"
POSTER_BASE  = "https://image.tmdb.org/t/p/w500"
FALLBACK     = "https://via.placeholder.com/300x450/0a0a0a/FFD700?text=🎬"
CACHE_FILE   = "mixed_cache.pkl"
REVIEWS_FILE = "reviews.json"
WATCHLIST_FILE = "watchlist.json"

if "dark" not in st.session_state:
    st.session_state.dark = True

# ── Cinema Hall Theme ──────────────────────────────────────────────────────────
GOLD   = "#FFD700"
GOLD2  = "#FFA500"
BG     = "#050505"
BG2    = "#0a0a0a"
CARD   = "#111111"
CARD2  = "#1a1a1a"
TEXT   = "#F5F5F5"
SUB    = "#999999"
BORDER = "#2a2a2a"
GBORDER= "#FFD70033"
RED    = "#e50914"
GREEN  = "#22c55e"

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Cinzel:wght@400;600;700&family=Inter:wght@300;400;500;600;700&display=swap');

*, *::before, *::after {{ box-sizing: border-box; margin: 0; padding: 0; }}

html, body, [class*="css"], .stApp {{
    font-family: 'Inter', sans-serif !important;
    background-color: {BG} !important;
    color: {TEXT} !important;
}}

.stApp {{
    background: radial-gradient(ellipse at top, #1a1200 0%, {BG} 60%) !important;
}}

#MainMenu, footer, header {{ visibility: hidden; }}
.stSelectbox label {{ display: none !important; }}
.block-container {{ padding-top: 0.5rem !important; max-width: 1400px !important; }}

/* ── HERO HEADER ── */
.hero {{
    text-align: center;
    padding: 2.5rem 1rem 2rem;
    border-bottom: 1px solid {GBORDER};
    margin-bottom: 2rem;
    position: relative;
}}
.hero::before {{
    content: '';
    position: absolute;
    top: 0; left: 50%;
    transform: translateX(-50%);
    width: 300px; height: 2px;
    background: linear-gradient(90deg, transparent, {GOLD}, transparent);
}}
.hero-title {{
    font-family: 'Cinzel', serif;
    font-size: 3rem;
    font-weight: 700;
    background: linear-gradient(135deg, {GOLD} 0%, {GOLD2} 50%, {GOLD} 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    letter-spacing: 4px;
    text-shadow: none;
    margin-bottom: 0.4rem;
}}
.hero-sub {{
    font-size: 0.8rem;
    color: {SUB};
    letter-spacing: 6px;
    text-transform: uppercase;
    font-weight: 300;
}}
.gold-line {{
    width: 80px; height: 2px;
    background: linear-gradient(90deg, transparent, {GOLD}, transparent);
    margin: 0.8rem auto 0;
}}

/* ── SEARCH AREA ── */
.search-wrap {{
    background: linear-gradient(135deg, {CARD} 0%, {CARD2} 100%);
    border: 1px solid {GBORDER};
    border-radius: 16px;
    padding: 1.6rem 2rem;
    margin-bottom: 2rem;
    box-shadow: 0 4px 30px rgba(255,215,0,0.05);
}}
.search-label {{
    font-size: 0.75rem;
    letter-spacing: 3px;
    text-transform: uppercase;
    color: {GOLD};
    font-weight: 600;
    margin-bottom: 0.8rem;
}}

/* Selectbox */
div[data-baseweb="select"] > div {{
    background: {BG2} !important;
    border: 1px solid {GBORDER} !important;
    border-radius: 10px !important;
    color: {TEXT} !important;
}}
div[data-baseweb="select"] span {{ color: {TEXT} !important; }}
[data-baseweb="popover"] ul {{ background: {CARD} !important; border: 1px solid {GBORDER} !important; }}
[data-baseweb="option"] {{ background: {CARD} !important; color: {TEXT} !important; }}
[data-baseweb="option"]:hover {{ background: {CARD2} !important; color: {GOLD} !important; }}

/* Buttons */
.stButton > button {{
    background: linear-gradient(135deg, {GOLD} 0%, {GOLD2} 100%) !important;
    color: #000 !important;
    border: none !important;
    border-radius: 10px !important;
    font-weight: 700 !important;
    font-size: 0.9rem !important;
    padding: 0.6rem 1.2rem !important;
    width: 100% !important;
    cursor: pointer !important;
    transition: all 0.3s !important;
    letter-spacing: 1px !important;
    text-transform: uppercase !important;
}}
.stButton > button:hover {{
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 25px rgba(255,215,0,0.4) !important;
}}

/* Theme toggle */
div[data-testid="column"]:last-child .stButton > button {{
    background: {CARD2} !important;
    color: {GOLD} !important;
    border: 1px solid {GBORDER} !important;
    font-size: 1.1rem !important;
    padding: 0.4rem !important;
    letter-spacing: 0 !important;
    text-transform: none !important;
}}

/* ── MOVIE CARD ── */
.mcard {{
    background: linear-gradient(160deg, {CARD} 0%, {CARD2} 100%);
    border: 1px solid {GBORDER};
    border-radius: 14px;
    overflow: hidden;
    transition: all 0.3s ease;
    position: relative;
    height: 100%;
}}
.mcard:hover {{
    transform: translateY(-8px) scale(1.02);
    box-shadow: 0 20px 50px rgba(255,215,0,0.2);
    border-color: {GOLD}88;
}}
.mcard img {{
    width: 100%;
    aspect-ratio: 2/3;
    object-fit: cover;
    display: block;
    transition: filter 0.3s;
}}
.mcard:hover img {{ filter: brightness(1.1); }}

.card-overlay {{
    position: relative;
    padding: 0.9rem;
}}
.card-overlay::before {{
    content: '';
    position: absolute;
    top: -20px; left: 0; right: 0;
    height: 20px;
    background: linear-gradient(to bottom, transparent, {CARD});
}}
.mbadge {{
    display: inline-block;
    background: linear-gradient(135deg, {GOLD}, {GOLD2});
    color: #000;
    font-size: 0.68rem;
    font-weight: 800;
    padding: 3px 10px;
    border-radius: 20px;
    margin-bottom: 6px;
    letter-spacing: 0.5px;
}}
.lang-ta {{
    display: inline-block; background: {RED}22; color: {RED};
    font-size: 0.62rem; font-weight: 700; padding: 2px 6px;
    border-radius: 10px; margin-left: 4px; border: 1px solid {RED}44;
}}
.lang-en {{
    display: inline-block; background: #3b82f622; color: #3b82f6;
    font-size: 0.62rem; font-weight: 700; padding: 2px 6px;
    border-radius: 10px; margin-left: 4px; border: 1px solid #3b82f644;
}}
.mtitle {{
    font-size: 0.9rem;
    font-weight: 700;
    color: {TEXT};
    margin-bottom: 3px;
    line-height: 1.3;
}}
.mmeta {{
    font-size: 0.72rem;
    color: {GOLD}99;
    margin-bottom: 6px;
    font-weight: 500;
}}
.moverview {{
    font-size: 0.72rem;
    color: {SUB};
    line-height: 1.5;
    overflow: hidden;
    display: -webkit-box;
    -webkit-line-clamp: 3;
    -webkit-box-orient: vertical;
    margin-bottom: 8px;
}}
.slinks {{ display: flex; gap: 5px; flex-wrap: wrap; margin-top: 4px; }}
.slink {{
    font-size: 0.67rem; font-weight: 700; padding: 4px 9px;
    border-radius: 6px; text-decoration: none !important;
    color: white !important; letter-spacing: 0.3px;
    transition: opacity 0.2s;
}}
.slink:hover {{ opacity: 0.8; }}
.yt  {{ background: #FF0000; }}
.nf  {{ background: #e50914; }}
.pri {{ background: #00a8e0; }}

/* ── SECTION HEADING ── */
.sec-head {{
    font-family: 'Cinzel', serif;
    font-size: 1.1rem;
    font-weight: 600;
    color: {GOLD};
    letter-spacing: 3px;
    text-transform: uppercase;
    margin: 2rem 0 1.2rem;
}}

/* ── BANNER ── */
.banner {{
    background: linear-gradient(135deg, {GOLD}11, {CARD});
    border: 1px solid {GBORDER};
    border-left: 3px solid {GOLD};
    border-radius: 10px;
    padding: 0.9rem 1.3rem;
    margin-bottom: 1.5rem;
    font-size: 0.9rem;
    color: {TEXT};
}}
.banner b {{ color: {GOLD}; }}

/* ── WATCHLIST ── */
.watchlist-section {{
    background: linear-gradient(135deg, {CARD} 0%, {CARD2} 100%);
    border: 1px solid {GBORDER};
    border-radius: 16px;
    padding: 1.5rem 2rem;
    margin-top: 2rem;
}}
.wl-item {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    background: {BG2};
    border: 1px solid {GBORDER};
    border-radius: 10px;
    padding: 0.8rem 1rem;
    margin-bottom: 0.6rem;
}}
.wl-title {{ font-size: 0.9rem; font-weight: 600; color: {TEXT}; }}
.wl-meta  {{ font-size: 0.75rem; color: {GOLD}99; }}

/* ── REVIEW ── */
.review-wrap {{
    background: linear-gradient(135deg, {CARD} 0%, {CARD2} 100%);
    border: 1px solid {GBORDER};
    border-radius: 16px;
    padding: 1.5rem 2rem;
    margin-top: 2rem;
}}
.review-card {{
    background: {BG2};
    border: 1px solid {GBORDER};
    border-radius: 10px;
    padding: 1rem 1.2rem;
    margin-bottom: 0.8rem;
    border-left: 3px solid {GOLD}66;
}}
.rv-movie {{ font-size: 0.75rem; color: {GOLD}; font-weight: 700; margin-bottom: 4px; }}
.rv-name  {{ font-size: 0.85rem; font-weight: 700; color: {TEXT}; }}
.rv-score {{ font-size: 0.8rem; color: {GOLD}; margin: 3px 0; font-weight: 600; }}
.rv-text  {{ font-size: 0.8rem; color: {SUB}; line-height: 1.5; font-style: italic; }}
.no-item  {{ text-align: center; color: {SUB}; font-size: 0.85rem; padding: 1rem 0; }}
.success-msg {{
    background: {GREEN}15; border: 1px solid {GREEN}44;
    border-radius: 10px; padding: 0.7rem 1rem;
    color: {GREEN}; font-size: 0.85rem; font-weight: 600; margin-top: 0.6rem;
}}

/* Inputs */
.stTextArea textarea, .stTextInput input, .stNumberInput input {{
    background: {BG2} !important; color: {TEXT} !important;
    border: 1px solid {GBORDER} !important; border-radius: 10px !important;
}}
.stTextArea label, .stTextInput label, .stNumberInput label {{
    color: {GOLD} !important; font-weight: 600 !important;
    font-size: 0.75rem !important; letter-spacing: 2px !important;
    text-transform: uppercase !important;
}}
</style>
""", unsafe_allow_html=True)

# ── Helpers ────────────────────────────────────────────────────────────────────
def load_json(f):
    return json.load(open(f)) if os.path.exists(f) else []

def save_json(f, data):
    json.dump(data, open(f, "w"), indent=2)

def load_reviews():   return load_json(REVIEWS_FILE)
def load_watchlist(): return load_json(WATCHLIST_FILE)

def save_review(name, movie, rating, text):
    r = load_reviews()
    r.insert(0, {"name": name, "movie": movie, "rating": rating, "review": text})
    save_json(REVIEWS_FILE, r)

def add_to_watchlist(movie, year, rating, lang):
    wl = load_watchlist()
    if not any(w["movie"] == movie for w in wl):
        wl.insert(0, {"movie": movie, "year": year, "rating": rating, "lang": lang})
        save_json(WATCHLIST_FILE, wl)
        return True
    return False

def remove_from_watchlist(movie):
    wl = [w for w in load_watchlist() if w["movie"] != movie]
    save_json(WATCHLIST_FILE, wl)

# ── Fetch movies ───────────────────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def fetch_movies():
    if os.path.exists(CACHE_FILE):
        return pickle.load(open(CACHE_FILE, "rb"))
    movies, seen = [], set()
    for page in range(1, 16):
        url = (f"https://api.themoviedb.org/3/discover/movie?api_key={TMDB_KEY}"
               f"&with_original_language=ta&sort_by=popularity.desc&vote_count.gte=30&page={page}")
        try:
            for m in requests.get(url, timeout=8).json().get("results", []):
                mid = m["id"]
                if mid in seen: continue
                seen.add(mid)
                movies.append({"id": mid, "title": m.get("title") or m.get("original_title",""),
                    "lang": "ta", "overview": m.get("overview") or "",
                    "genres": " ".join(str(g) for g in m.get("genre_ids",[])),
                    "rating": round(m.get("vote_average",0),1),
                    "year": (m.get("release_date") or "")[:4],
                    "poster": (POSTER_BASE+m["poster_path"]) if m.get("poster_path") else FALLBACK})
        except: continue
    target_eng = int(len(movies)*30/70)
    eng, page = 0, 1
    while eng < target_eng and page <= 20:
        url = (f"https://api.themoviedb.org/3/discover/movie?api_key={TMDB_KEY}"
               f"&with_original_language=en&sort_by=popularity.desc&vote_count.gte=500&page={page}")
        try:
            for m in requests.get(url, timeout=8).json().get("results", []):
                mid = m["id"]
                if mid in seen: continue
                seen.add(mid)
                movies.append({"id": mid, "title": m.get("title") or m.get("original_title",""),
                    "lang": "en", "overview": m.get("overview") or "",
                    "genres": " ".join(str(g) for g in m.get("genre_ids",[])),
                    "rating": round(m.get("vote_average",0),1),
                    "year": (m.get("release_date") or "")[:4],
                    "poster": (POSTER_BASE+m["poster_path"]) if m.get("poster_path") else FALLBACK})
                eng += 1
                if eng >= target_eng: break
        except: pass
        page += 1
    pickle.dump(movies, open(CACHE_FILE,"wb"))
    return movies

@st.cache_data(show_spinner=False)
def get_details(movie_id):
    try:
        d = requests.get(f"https://api.themoviedb.org/3/movie/{movie_id}?api_key={TMDB_KEY}", timeout=6).json()
        genres = ", ".join(g["name"] for g in d.get("genres",[])[:3])
        return genres
    except: return ""

@st.cache_data(show_spinner=False)
def get_trailer(movie_id, title=""):
    try:
        d = requests.get(f"https://api.themoviedb.org/3/movie/{movie_id}/videos?api_key={TMDB_KEY}", timeout=6).json()
        for v in d.get("results",[]):
            if v.get("site") == "YouTube" and v.get("type") in ["Trailer","Teaser"]:
                return f"https://www.youtube.com/watch?v={v['key']}"
    except: pass
    # Fallback — YouTube search for the movie trailer
    q = title.replace(" ", "+")
    return f"https://www.youtube.com/results?search_query={q}+trailer"

@st.cache_data(show_spinner=False)
def build_model(ids, tags):
    cv = CountVectorizer(max_features=5000, stop_words="english")
    v  = cv.fit_transform(list(tags)).toarray()
    return cosine_similarity(v)

def recommend(movies, sim, title):
    idx  = [m["title"] for m in movies].index(title)
    recs = sorted(enumerate(sim[idx]), key=lambda x: x[1], reverse=True)[1:6]
    out  = []
    for i, score in recs:
        m = movies[i]
        out.append({**m, "genres": get_details(m["id"]),
                    "trailer": get_trailer(m["id"], m["title"]),
                    "score": round(score*100,1)})
    return out

def slinks(title, trailer):
    q  = title.replace(" ","+")
    nf = f"https://www.netflix.com/search?q={q}"
    pr = f"https://www.primevideo.com/search/ref=atv_nb_sr?phrase={q}"
    return trailer, nf, pr

# ── Load ───────────────────────────────────────────────────────────────────────
with st.spinner("🎬 Loading Cinema..."):
    all_movies = fetch_movies()
    tags   = tuple(f"{m['overview']} {m['genres']}".lower() for m in all_movies)
    ids    = tuple(m["id"] for m in all_movies)
    sim    = build_model(ids, tags)
titles = [m["title"] for m in all_movies]

# ── HERO ───────────────────────────────────────────────────────────────────────
c1, c2 = st.columns([9,1])
with c1:
    st.markdown("""
    <div class="hero">
        <div class="hero-title">✦ CINEMATCH ✦</div>
        <div class="hero-sub">Your Personal Movie Guide</div>
        <div class="gold-line"></div>
    </div>""", unsafe_allow_html=True)
with c2:
    st.markdown("<br><br><br>", unsafe_allow_html=True)
    if st.button("🌙" if st.session_state.dark else "☀️", key="theme"):
        st.session_state.dark = not st.session_state.dark
        st.rerun()

# ── SEARCH ─────────────────────────────────────────────────────────────────────
st.markdown('<div class="sec-head">🎬 Choose Your Movie</div>', unsafe_allow_html=True)
ca, cb = st.columns([5,1])
with ca:
    selected = st.selectbox("m", titles, index=None,
                            placeholder="Search for a movie... (e.g. Master, Vikram, Avengers)",
                            label_visibility="collapsed")
with cb:
    st.markdown("<br>", unsafe_allow_html=True)
    go = st.button("✦ Discover", use_container_width=True)

# ── RESULTS ────────────────────────────────────────────────────────────────────
if "recs" not in st.session_state:
    st.session_state.recs = []
if "selected_movie" not in st.session_state:
    st.session_state.selected_movie = None

if go:
    if not selected:
        st.warning("Please select a movie first!")
    else:
        with st.spinner("Finding your perfect movies..."):
            st.session_state.recs = recommend(all_movies, sim, selected)
            st.session_state.selected_movie = selected

if st.session_state.recs:
    st.markdown(f'<div class="banner">Showing recommendations for <b>"{st.session_state.selected_movie}"</b></div>',
                unsafe_allow_html=True)
    st.markdown('<div class="sec-head">✦ Top Picks For You</div>', unsafe_allow_html=True)

    cols = st.columns(5)
    for col, r in zip(cols, st.session_state.recs):
        with col:
            # Watchlist button
            wl    = load_watchlist()
            in_wl = any(w["movie"] == r["title"] for w in wl)
            if st.button("★ Saved" if in_wl else "☆ Watchlist", key=f"wl_{r['id']}"):
                if in_wl:
                    remove_from_watchlist(r["title"])
                else:
                    add_to_watchlist(r["title"], r["year"], r["rating"], r["lang"])
                st.rerun()

            # Safe values — strip all HTML special chars
            title_s    = str(r.get("title","")).replace("&","&amp;").replace("<","&lt;").replace(">","&gt;")
            overview_s = str(r.get("overview","")).replace("&","&amp;").replace("<","&lt;").replace(">","&gt;")
            genres_s   = str(r.get("genres","")).replace("&","&amp;").replace("<","&lt;").replace(">","&gt;")
            year_s     = str(r.get("year",""))
            rating_s   = str(r.get("rating",""))
            score_s    = str(r.get("score",""))
            poster_s   = str(r.get("poster", FALLBACK))
            lang       = r.get("lang","")
            trailer    = r.get("trailer") or ""

            lang_tag   = '<span class="lang-ta">Tamil</span>' if lang=="ta" else '<span class="lang-en">English</span>'

            q          = title_s.replace(" ","+")
            nf_url     = f"https://www.netflix.com/search?q={q}"
            pr_url     = f"https://www.primevideo.com/search/ref=atv_nb_sr?phrase={q}"
            yt_btn     = f'<a href="{trailer}" target="_blank" class="slink yt">▶ Trailer</a>' if trailer else ""

            st.markdown(f"""<div class="mcard">
  <img src="{poster_s}" alt="{title_s}"/>
  <div class="card-overlay">
    <div class="mbadge">⭐ {rating_s} &nbsp;•&nbsp; {score_s}% match</div>
    <div class="mtitle">{title_s} {lang_tag}</div>
    <div class="mmeta">{year_s} &nbsp;|&nbsp; {genres_s}</div>
    <div class="moverview">{overview_s}</div>
    <div class="slinks">{yt_btn}<a href="{nf_url}" target="_blank" class="slink nf">Netflix</a><a href="{pr_url}" target="_blank" class="slink pri">Prime</a></div>
  </div>
</div>""", unsafe_allow_html=True)

# ── WATCHLIST ──────────────────────────────────────────────────────────────────
st.markdown('<div class="sec-head">✦ My Watchlist</div>', unsafe_allow_html=True)
wl = load_watchlist()
if not wl:
    st.markdown(f'<div class="no-item">Your watchlist is empty. Add movies from recommendations above!</div>',
                unsafe_allow_html=True)
else:
    for w in wl:
        lang_tag = "🇮🇳 Tamil" if w.get("lang")=="ta" else "🇬🇧 English"
        c1, c2 = st.columns([6,1])
        with c1:
            st.markdown(f"""
            <div class="wl-item">
                <div>
                    <div class="wl-title">🎬 {w['movie']}</div>
                    <div class="wl-meta">{w.get('year','')} &nbsp;|&nbsp; ⭐ {w.get('rating','')} &nbsp;|&nbsp; {lang_tag}</div>
                </div>
            </div>""", unsafe_allow_html=True)
        with c2:
            if st.button("🗑 Remove", key=f"rm_{w['movie']}"):
                remove_from_watchlist(w["movie"])
                st.rerun()

# ── REVIEWS ────────────────────────────────────────────────────────────────────
st.markdown('<div class="sec-head">✦ Movie Reviews</div>', unsafe_allow_html=True)
st.markdown(f'<div style="font-size:0.75rem;letter-spacing:2px;text-transform:uppercase;color:{GOLD};font-weight:600;margin-bottom:1rem">✍ Write a Review</div>', unsafe_allow_html=True)

reviewer_name = st.text_input("Your Name", placeholder="Enter your name...")
review_movie  = st.selectbox("Movie", titles, index=None,
                             placeholder="Choose a movie...", key="review_movie")
star_rating   = st.number_input("Rating (out of 10)", min_value=0.0, max_value=10.0,
                                value=7.0, step=0.5, format="%.1f")
review_text   = st.text_area("Your Review", placeholder="Share your thoughts...", height=90)

if st.button("✦ Submit Review", key="submit_review"):
    if not reviewer_name.strip():
        st.warning("Please enter your name.")
    elif not review_movie:
        st.warning("Please select a movie.")
    elif not review_text.strip():
        st.warning("Please write a review.")
    else:
        save_review(reviewer_name.strip(), review_movie, star_rating, review_text.strip())
        st.markdown('<div class="success-msg">✅ Review submitted!</div>', unsafe_allow_html=True)
        st.rerun()

st.markdown(f'<div style="font-size:0.75rem;letter-spacing:2px;text-transform:uppercase;color:{GOLD};font-weight:600;margin:1.5rem 0 1rem">💬 All Reviews</div>', unsafe_allow_html=True)
reviews = load_reviews()
if not reviews:
    st.markdown('<div class="no-item">No reviews yet. Be the first!</div>', unsafe_allow_html=True)
else:
    for rv in reviews:
        st.markdown(f"""
        <div class="review-card">
            <div class="rv-movie">🎬 {rv['movie']}</div>
            <div class="rv-name">👤 {rv['name']}</div>
            <div class="rv-score">⭐ {rv['rating']}/10</div>
            <div class="rv-text">"{rv['review']}"</div>
        </div>""", unsafe_allow_html=True)
