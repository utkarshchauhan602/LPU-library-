
import streamlit as st
import sqlite3
import pandas as pd
import numpy as np
from datetime import date, datetime, time, timedelta
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

# -------------------- CONFIG --------------------
APP_DIR = Path(__file__).resolve().parent
DB_PATH = APP_DIR / "library_bookings.db"
FLOORS = ["Ground Floor", "Floor 1", "Floor 2", "Floor 3", "Floor 4", "Underground Floor"]
FLOOR_CODES = {"Ground Floor": "G", "Floor 1": "F1", "Floor 2": "F2",
               "Floor 3": "F3", "Floor 4": "F4", "Underground Floor": "B1"}
SEATS_PER_FLOOR = 100
PURPLE = "#5B21B6"

st.set_page_config(page_title="LPU Central Library | A Seat to Study", page_icon="📚",
                   layout="wide", initial_sidebar_state="expanded")

# -------------------- DATABASE --------------------
def db():
    con = sqlite3.connect(DB_PATH, check_same_thread=False)
    con.row_factory = sqlite3.Row
    return con

def init_db():
    with db() as con:
        con.execute("""
        CREATE TABLE IF NOT EXISTS bookings (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            student_id TEXT NOT NULL,
            student_name TEXT NOT NULL,
            floor TEXT NOT NULL,
            seat_no INTEGER NOT NULL,
            booking_date TEXT NOT NULL,
            start_time TEXT NOT NULL,
            end_time TEXT NOT NULL,
            study_mode TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
        """)
        con.execute("CREATE INDEX IF NOT EXISTS idx_booking_slot ON bookings(floor, seat_no, booking_date, start_time, end_time)")

def fetch_bookings():
    with db() as con:
        return pd.read_sql_query("SELECT * FROM bookings ORDER BY booking_date, start_time", con)

def overlap_exists(floor, seat_no, booking_date, start_time, end_time):
    with db() as con:
        row = con.execute("""
            SELECT COUNT(*) FROM bookings
            WHERE floor=? AND seat_no=? AND booking_date=?
              AND start_time < ? AND end_time > ?
        """, (floor, seat_no, booking_date, end_time, start_time)).fetchone()
        return row[0] > 0

def create_booking(student_id, student_name, floor, seat_no, booking_date, start_time, end_time, study_mode):
    with db() as con:
        # Recheck inside the write transaction to avoid most double-booking races.
        con.execute("BEGIN IMMEDIATE")
        conflict = con.execute("""
            SELECT id FROM bookings
            WHERE floor=? AND seat_no=? AND booking_date=?
              AND start_time < ? AND end_time > ?
        """, (floor, seat_no, booking_date, end_time, start_time)).fetchone()
        if conflict:
            return False
        con.execute("""
            INSERT INTO bookings(student_id, student_name, floor, seat_no, booking_date,
                                 start_time, end_time, study_mode, created_at)
            VALUES(?,?,?,?,?,?,?,?,?)
        """, (student_id, student_name, floor, seat_no, booking_date, start_time,
              end_time, study_mode, datetime.now().isoformat(timespec="seconds")))
        return True

def cancel_booking(booking_id, student_id):
    with db() as con:
        cur = con.execute("DELETE FROM bookings WHERE id=? AND student_id=?", (booking_id, student_id))
        return cur.rowcount > 0

init_db()

# -------------------- TF-IDF + REGRESSION-LIKE RECOMMENDER --------------------
# The model classifies a student's natural-language study need into a study mode.
# It uses TF-IDF features and LogisticRegression (a regression-family linear model
# adapted for classification). It is a demo model trained on small synthetic examples.
TRAINING_TEXT = [
    "need complete silence and no disturbance", "quiet place for exam preparation",
    "individual focused study without noise", "silent corner for reading",
    "need to prepare alone for an examination", "peaceful environment and concentration",
    "group project discussion with classmates", "collaborative study with friends",
    "need to talk and work on team assignment", "discussion space for group work",
    "brainstorming with teammates and laptop", "team meeting and collaborative learning",
]
TRAINING_LABELS = ["Quiet", "Quiet", "Quiet", "Quiet", "Quiet", "Quiet",
                   "Collaborative", "Collaborative", "Collaborative",
                   "Collaborative", "Collaborative", "Collaborative"]
@st.cache_resource
def get_recommender():
    model = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), stop_words="english")),
        ("regression", LogisticRegression(max_iter=1000, random_state=42))
    ])
    model.fit(TRAINING_TEXT, TRAINING_LABELS)
    return model
recommender = get_recommender()

def recommend_mode(text):
    if not text.strip():
        return "Quiet", 0.0
    prediction = recommender.predict([text])[0]
    probabilities = recommender.predict_proba([text])[0]
    confidence = float(np.max(probabilities))
    return prediction, confidence

# -------------------- HELPERS --------------------
def seat_id(floor, n):
    return f"{FLOOR_CODES[floor]}-{n:03d}"

def get_slot_bookings(floor, booking_date, start_time, end_time):
    with db() as con:
        rows = con.execute("""
            SELECT seat_no FROM bookings
            WHERE floor=? AND booking_date=? AND start_time < ? AND end_time > ?
        """, (floor, booking_date, end_time, start_time)).fetchall()
    return {r["seat_no"] for r in rows}

def pretty_time(t):
    return datetime.strptime(t, "%H:%M").strftime("%I:%M %p")

# -------------------- THEME --------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Playfair+Display:wght@600;700&display=swap');
:root { --purple:#5b21b6; --deep:#241044; --lav:#f2eafe; }
html, body, [class*="css"] { font-family:'DM Sans',sans-serif; }
.stApp { background: linear-gradient(135deg,#faf7ff 0%,#f5f0ff 48%,#fff 100%); color:#211735; }
header[data-testid="stHeader"] { background:rgba(250,247,255,.85); }
.hero { background:linear-gradient(120deg,#241044,#54208d 62%,#8b5cf6); padding:28px 32px; border-radius:22px; color:white; box-shadow:0 12px 32px #4c1d9540; }
.hero h1 { font-family:'Playfair Display',serif; font-size:34px; margin:0; color:white; }
.hero p { color:#eee4ff; margin:7px 0 0 0; }
.eyebrow { letter-spacing:2px; font-size:11px; font-weight:800; color:#d8b4fe; text-transform:uppercase; }
.metric { background:white; border:1px solid #eadfff; border-radius:16px; padding:16px; box-shadow:0 4px 16px #3b07640c; }
.metric .num { font-size:26px; font-weight:800; color:#4c1d95; }
.metric .cap { font-size:12px; color:#786b8b; }
.section-title { font-family:'Playfair Display',serif; color:#32145a; font-size:25px; font-weight:700; }
.legend { display:flex; gap:18px; flex-wrap:wrap; padding:10px 0 16px; color:#62556f; font-size:13px; }
.dot { display:inline-block; width:11px; height:11px; border-radius:4px; margin-right:6px; vertical-align:middle; }
.seat-grid { display:grid; grid-template-columns:repeat(10,minmax(0,1fr)); gap:7px; padding:14px; background:#fff; border:1px solid #e9ddf7; border-radius:18px; }
.seat { min-height:48px; border-radius:9px; display:flex; align-items:center; justify-content:center; font-size:11px; font-weight:800; border:1px solid; }
.seat-free { background:#ecfdf5; color:#047857; border-color:#a7f3d0; }
.seat-busy { background:#fff1f2; color:#be123c; border-color:#fecdd3; }
.seat-picked { background:#ede9fe; color:#5b21b6; border:2px solid #7c3aed; }
.small-note { color:#796d88; font-size:12px; }
div.stButton > button { border-radius:10px; font-weight:700; }
div[data-testid="stSidebar"] { background:#f2eafe; }
div[data-testid="stSidebar"] .stRadio label { font-weight:600; }
hr { border-color:#eadfff; }
</style>
""", unsafe_allow_html=True)

# -------------------- SIDEBAR --------------------
with st.sidebar:
    st.markdown("## 📚 LPU Central Library")
    st.caption("A Seat to Study · Smart Study Space Finder")
    page = st.radio("Navigate", ["Overview", "Book a Seat", "My Bookings", "Library Insights"], label_visibility="collapsed")
    st.divider()
    st.markdown("**Library layout**")
    st.write("🏛️ 5 above-ground levels")
    st.write("🎬 1 special underground level")
    st.write("💺 100 seats on every level")
    st.caption("Prototype data is stored locally in SQLite.")

# -------------------- HERO + OVERVIEW --------------------
st.markdown("""
<div class="hero">
  <div class="eyebrow">Lovely Professional University · Smart Library Experience</div>
  <h1>Find your seat. Find your focus.</h1>
  <p>Explore six library levels, choose a seat like a theatre booking, and reserve it for the time you need.</p>
</div>
""", unsafe_allow_html=True)

all_bookings = fetch_bookings()
today_str = date.today().isoformat()
active_today = all_bookings[all_bookings["booking_date"] == today_str] if not all_bookings.empty else all_bookings
total_seats = len(FLOORS) * SEATS_PER_FLOOR
reserved_today = active_today["id"].nunique() if not active_today.empty else 0
free_today = total_seats - reserved_today

m1, m2, m3, m4 = st.columns(4)
for col, num, cap in [
    (m1, f"{total_seats:,}", "Total bookable seats"),
    (m2, "6", "Library levels"),
    (m3, "100", "Seats per level"),
    (m4, f"{free_today:,}", "Seats not booked today*"),
]:
    with col:
        st.markdown(f'<div class="metric"><div class="num">{num}</div><div class="cap">{cap}</div></div>', unsafe_allow_html=True)
st.caption("*A seat may still be booked at another time today. Exact availability is checked for your selected time slot.")

if page == "Overview":
    st.markdown('<div class="section-title">Choose your study environment</div>', unsafe_allow_html=True)
    cards = st.columns(3)
    floor_descriptions = [
        ("🏛️", "Ground Floor", "Welcome zone · quick access"),
        ("📖", "Floor 1", "Individual study · reading"),
        ("🤫", "Floor 2", "Quiet focus zone"),
        ("💻", "Floor 3", "Digital study · laptop friendly"),
        ("🤝", "Floor 4", "Collaborative learning"),
        ("🎬", "Underground Floor", "Special theatre-style seating"),
    ]
    for i, (emoji, floor, desc) in enumerate(floor_descriptions):
        with cards[i % 3]:
            st.markdown(f"""
            <div class="metric" style="margin-bottom:12px;min-height:105px">
              <div style="font-size:25px">{emoji}</div>
              <div style="font-weight:800;color:#3b176b">{floor}</div>
              <div class="cap">{desc}</div>
              <div class="small-note">100 numbered seats</div>
            </div>""", unsafe_allow_html=True)
    st.info("Theatre-style seat selection is available on every floor. The underground level is highlighted as a special booking zone.")
    st.markdown("**Built around the design-thinking research in “A Seat to Study”**")
    st.write("This prototype addresses unpredictable seat availability, the 15–20 minutes students may lose searching for a seat, and the need to separate silent study from collaborative work. It includes time-slot visibility, study-mode recommendations, and post-booking tracking.")
    st.markdown("**Quick start:** Open **Book a Seat**, enter your student details, select a date and time range, then choose a green seat.")

elif page == "Book a Seat":
    st.markdown('<div class="section-title">🎟️ Reserve your study seat</div>', unsafe_allow_html=True)
    left, right = st.columns([1, 1.25])
    with left:
        student_id = st.text_input("Student ID", placeholder="e.g. 12345678")
        student_name = st.text_input("Student name", placeholder="Your full name")
        floor = st.selectbox("Select library level", FLOORS, index=5)
        booking_day = st.date_input("Booking date", min_value=date.today(), max_value=date.today()+timedelta(days=14))
        c1, c2 = st.columns(2)
        with c1:
            start = st.time_input("Start time", value=time(9, 0), step=1800)
        with c2:
            end = st.time_input("End time", value=time(11, 0), step=1800)
        study_mode = st.selectbox("Study environment", ["Quiet", "Collaborative", "Flexible"])
        st.markdown("**Need help choosing a zone?**")
        need = st.text_area("Describe your study plan (optional)", placeholder="Example: I need a silent place to prepare for my exams.")
        if need.strip():
            suggested, confidence = recommend_mode(need)
            st.success(f"AI suggestion: **{suggested}** study zone · model confidence {confidence:.0%}")
            st.caption("TF-IDF + Logistic Regression demo trained on small illustrative examples. Treat as a suggestion, not a live campus sensor.")
            if st.button("Use AI suggested study mode"):
                st.session_state["suggested_mode"] = suggested
                st.rerun()
        if "suggested_mode" in st.session_state and st.session_state["suggested_mode"] in ["Quiet", "Collaborative"]:
            study_mode = st.session_state["suggested_mode"]
            st.caption(f"Selected from recommendation: {study_mode}")
        if floor == "Underground Floor":
            st.markdown("🎬 **Special underground theatre zone**")
            st.caption("Seats are displayed as a theatre-style 10 × 10 seating plan.")
    with right:
        st.markdown("**Select a seat**")
        valid_range = end > start
        if not valid_range:
            st.error("End time must be later than start time.")
            occupied = set(range(1, 101))
        else:
            occupied = get_slot_bookings(floor, booking_day.isoformat(), start.strftime("%H:%M"), end.strftime("%H:%M"))
        selected = st.session_state.get("selected_seat")
        if st.session_state.get("selected_floor") != floor:
            selected = None
            st.session_state["selected_seat"] = None
            st.session_state["selected_floor"] = floor
        st.markdown("""
        <div style="text-align:center;background:linear-gradient(90deg,#ede9fe,#f5f3ff);border:1px solid #ddd6fe;padding:8px;border-radius:9px;margin:8px 0 14px;color:#5b21b6;font-weight:800;letter-spacing:2px">▰▰▰ FRONT / READING DESK ▰▰▰</div>
        """, unsafe_allow_html=True)
        st.markdown('<div class="legend"><span><i class="dot" style="background:#ecfdf5;border:1px solid #a7f3d0"></i>Available</span><span><i class="dot" style="background:#fff1f2;border:1px solid #fecdd3"></i>Booked</span><span><i class="dot" style="background:#ede9fe;border:2px solid #7c3aed"></i>Selected</span></div>', unsafe_allow_html=True)
        for row_start in range(1, 101, 10):
            cols = st.columns(10, gap="small")
            for j, seat_no in enumerate(range(row_start, row_start+10)):
                with cols[j]:
                    is_busy = seat_no in occupied
                    label = "×" if is_busy else f"{seat_no:02d}"
                    if is_busy:
                        st.button(label, key=f"busy_{floor}_{seat_no}", disabled=True, use_container_width=True)
                    else:
                        is_selected = selected == seat_no
                        if st.button(("✓ " if is_selected else "") + label,
                                     key=f"seat_{floor}_{seat_no}", use_container_width=True,
                                     type="primary" if is_selected else "secondary"):
                            st.session_state["selected_seat"] = seat_no
                            st.session_state["selected_floor"] = floor
                            st.rerun()
        st.caption(f"Selected seat: **{seat_id(floor, selected) if selected else 'None'}**")
        if st.button("Confirm seat booking", type="primary", use_container_width=True,
                     disabled=not (student_id.strip() and student_name.strip() and selected and valid_range)):
            if booking_day < date.today():
                st.error("Choose today or a future date.")
            else:
                ok = create_booking(student_id.strip(), student_name.strip(), floor, selected,
                                    booking_day.isoformat(), start.strftime("%H:%M"),
                                    end.strftime("%H:%M"), study_mode)
                if ok:
                    st.success(f"Booked {seat_id(floor, selected)} on {booking_day:%d %b %Y}, {pretty_time(start.strftime('%H:%M'))}–{pretty_time(end.strftime('%H:%M'))}.")
                    st.session_state["selected_seat"] = None
                    st.session_state["suggested_mode"] = None
                    st.rerun()
                else:
                    st.error("That seat was just booked for an overlapping time. Please select another seat.")
    st.caption("Booking rules: dates up to 14 days ahead; end time must be after start time; overlapping bookings for the same seat are blocked. This is a local prototype, not connected to LPU identity or library systems.")

elif page == "My Bookings":
    st.markdown('<div class="section-title">My reservations</div>', unsafe_allow_html=True)
    lookup_id = st.text_input("Enter your Student ID to view bookings")
    if lookup_id.strip():
        mine = fetch_bookings()
        mine = mine[mine["student_id"].astype(str) == lookup_id.strip()] if not mine.empty else mine
        if mine.empty:
            st.info("No reservations found for this Student ID.")
        else:
            for _, b in mine.sort_values(["booking_date", "start_time"]).iterrows():
                with st.container(border=True):
                    a, c = st.columns([4, 1])
                    with a:
                        st.markdown(f"**{b['floor']} · Seat {seat_id(b['floor'], int(b['seat_no']))}**")
                        st.write(f"{b['booking_date']} · {pretty_time(b['start_time'])} – {pretty_time(b['end_time'])} · {b['study_mode']}")
                        st.caption(f"Booking reference #{b['id']} · {b['student_name']}")
                    with c:
                        if st.button("Cancel", key=f"cancel_{b['id']}"):
                            if cancel_booking(int(b["id"]), lookup_id.strip()):
                                st.success("Booking cancelled.")
                                st.rerun()
                            else:
                                st.error("Could not cancel this booking.")

elif page == "Library Insights":
    st.markdown('<div class="section-title">📊 Library occupancy insights</div>', unsafe_allow_html=True)
    data = fetch_bookings()
    if data.empty:
        st.info("No bookings yet. Make a demo booking to populate the insights dashboard.")
    else:
        a, b, c = st.columns(3)
        a.metric("Total reservations", len(data))
        b.metric("Unique students", data["student_id"].nunique())
        c.metric("Floors used", data["floor"].nunique())
        by_floor = data.groupby("floor").size().reindex(FLOORS, fill_value=0).rename("Bookings")
        st.markdown("**Bookings by floor**")
        st.bar_chart(by_floor)
        st.markdown("**Study-mode demand**")
        st.bar_chart(data.groupby("study_mode").size().rename("Bookings"))
        st.markdown("**Recent reservations**")
        safe = data[["booking_date", "floor", "seat_no", "study_mode", "start_time", "end_time"]].copy()
        safe["seat"] = safe.apply(lambda r: seat_id(r["floor"], int(r["seat_no"])), axis=1)
        st.dataframe(safe[["booking_date", "floor", "seat", "study_mode", "start_time", "end_time"]].tail(30),
                     use_container_width=True, hide_index=True)
        st.caption("Prototype analytics are based only on bookings made in this local app. They are not official LPU occupancy statistics.")

st.divider()
st.markdown("<div style='text-align:center;color:#857895;font-size:12px'>A Seat to Study · LPU Central Library concept prototype · Built with Streamlit + SQLite + TF-IDF</div>", unsafe_allow_html=True)
