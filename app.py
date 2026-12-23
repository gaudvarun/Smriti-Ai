"""
Smriti AI — Shirt-Pocket Wearable Memory Co-Pilot
Flask backend with SQLite persistence, Gemini 2.5 Flash multimodal RAG,
privacy-by-design ambient observation, geofencing, repeat-question/sundowning
analytics, and printable clinical summary support.
"""

from __future__ import annotations

import base64
import json
import math
import os
import re
import sqlite3
import uuid
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from flask import (
    Flask,
    g,
    jsonify,
    render_template,
    request,
    send_from_directory,
)
from werkzeug.utils import secure_filename

try:
    from google import genai
    from google.genai import types as genai_types
except Exception:  # pragma: no cover - optional runtime degradation
    genai = None
    genai_types = None

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "static" / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp"}
GEMINI_MODEL = "gemini-2.5-flash"
SUNDOWNING_START_HOUR = 16
SUNDOWNING_END_HOUR = 20

app = Flask(__name__)
app.config["SECRET_KEY"] = os.getenv("FLASK_SECRET_KEY", "smriti-dev-secret-change-in-prod")
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024  # 8 MB photo upload limit

raw_db_path = os.getenv("DATABASE_PATH", str(BASE_DIR / "smriti.db"))
DB_PATH = Path(raw_db_path) if os.path.isabs(raw_db_path) else (BASE_DIR / raw_db_path)
DB_PATH.parent.mkdir(parents=True, exist_ok=True)

# Use local system time (or UTC fallback) consistently for timestamps & HH:MM checks.
def now_dt() -> datetime:
    return datetime.now()


def now_iso() -> str:
    return now_dt().strftime("%Y-%m-%dT%H:%M:%S")


def today_str() -> str:
    return now_dt().strftime("%Y-%m-%d")


def is_gemini_configured() -> bool:
    key = (os.getenv("GEMINI_API_KEY") or "").strip()
    if not key or key.lower().startswith("your_") or key == "placeholder":
        return False
    return genai is not None and genai_types is not None


def get_gemini_client():
    if not is_gemini_configured():
        return None
    return genai.Client(api_key=os.getenv("GEMINI_API_KEY").strip())


# ---------------------------------------------------------------------------
# Database Layer (thread-safe per-request SQLite connections)
# ---------------------------------------------------------------------------

def connect_db() -> sqlite3.Connection:
    conn = sqlite3.connect(str(DB_PATH), timeout=15)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.execute("PRAGMA journal_mode = WAL;")
    return conn


def get_db() -> sqlite3.Connection:
    if "db" not in g:
        g.db = connect_db()
    return g.db


@app.teardown_appcontext
def close_db(_exc: BaseException | None) -> None:
    db = g.pop("db", None)
    if db is not None:
        db.close()


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS patient_profile (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    patient_name TEXT NOT NULL,
    preferred_language TEXT NOT NULL DEFAULT 'en',
    age INTEGER NOT NULL DEFAULT 74,
    condition_stage TEXT NOT NULL DEFAULT 'Mild Cognitive Impairment (MCI)',
    home_address TEXT NOT NULL,
    caregiver_name TEXT NOT NULL,
    caregiver_phone TEXT NOT NULL,
    doctor_name TEXT NOT NULL DEFAULT 'Dr. Raghavendra Kulkarni (Neurologist)',
    doctor_phone TEXT NOT NULL DEFAULT '+912025678900',
    blood_group TEXT NOT NULL DEFAULT 'O+',
    allergies TEXT NOT NULL DEFAULT 'None reported',
    medical_notes TEXT NOT NULL DEFAULT '',
    home_lat REAL NOT NULL DEFAULT 18.5196,
    home_lng REAL NOT NULL DEFAULT 73.8358,
    safe_radius_m INTEGER NOT NULL DEFAULT 300,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS memories (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    image_path TEXT NOT NULL,
    title TEXT NOT NULL,
    title_mr TEXT NOT NULL DEFAULT '',
    title_hi TEXT NOT NULL DEFAULT '',
    people TEXT NOT NULL DEFAULT '',
    location TEXT NOT NULL DEFAULT '',
    year_approx TEXT NOT NULL DEFAULT '',
    festival_or_event TEXT NOT NULL DEFAULT '',
    context_note TEXT NOT NULL DEFAULT '',
    story_en TEXT NOT NULL DEFAULT '',
    story_mr TEXT NOT NULL DEFAULT '',
    story_hi TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'pending' CHECK (status IN ('pending', 'approved')),
    comfort_rating INTEGER NOT NULL DEFAULT 3,
    created_at TEXT NOT NULL,
    approved_at TEXT
);

CREATE TABLE IF NOT EXISTS daily_tasks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    title_en TEXT NOT NULL,
    title_mr TEXT NOT NULL DEFAULT '',
    title_hi TEXT NOT NULL DEFAULT '',
    category TEXT NOT NULL DEFAULT 'routine',
    scheduled_time TEXT NOT NULL,
    notes TEXT NOT NULL DEFAULT '',
    is_active INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS task_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    task_id INTEGER NOT NULL,
    log_date TEXT NOT NULL,
    completed INTEGER NOT NULL DEFAULT 0,
    completed_at TEXT,
    UNIQUE(task_id, log_date),
    FOREIGN KEY (task_id) REFERENCES daily_tasks(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS ambient_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT NOT NULL,
    hour_of_day INTEGER NOT NULL,
    summary TEXT NOT NULL,
    people_detected TEXT NOT NULL DEFAULT '',
    location_hint TEXT NOT NULL DEFAULT '',
    speech_excerpt TEXT NOT NULL DEFAULT '',
    mode TEXT NOT NULL DEFAULT 'audio+vision',
    raw_frame_discarded INTEGER NOT NULL DEFAULT 1,
    discarded_at TEXT NOT NULL,
    frame_bytes_seen INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS daily_summaries (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    summary_date TEXT UNIQUE NOT NULL,
    summary_text TEXT NOT NULL,
    people_met TEXT NOT NULL DEFAULT '',
    highlights TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS location_pings (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    latitude REAL NOT NULL,
    longitude REAL NOT NULL,
    accuracy_m REAL,
    battery_pct INTEGER,
    distance_from_home_m REAL NOT NULL DEFAULT 0,
    out_of_zone INTEGER NOT NULL DEFAULT 0,
    source TEXT NOT NULL DEFAULT 'gps',
    recorded_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS question_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    question_text TEXT NOT NULL,
    topic_key TEXT NOT NULL,
    answer_text TEXT NOT NULL DEFAULT '',
    answer_mode TEXT NOT NULL DEFAULT 'proxy',
    language TEXT NOT NULL DEFAULT 'en',
    is_distress INTEGER NOT NULL DEFAULT 0,
    is_repeat_loop INTEGER NOT NULL DEFAULT 0,
    is_sundowning_window INTEGER NOT NULL DEFAULT 0,
    comfort_memory_id INTEGER,
    hour_of_day INTEGER NOT NULL,
    asked_at TEXT NOT NULL,
    FOREIGN KEY (comfort_memory_id) REFERENCES memories(id) ON DELETE SET NULL
);

CREATE TABLE IF NOT EXISTS alerts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    alert_type TEXT NOT NULL,
    severity TEXT NOT NULL DEFAULT 'info',
    message TEXT NOT NULL,
    acknowledged INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL
);
"""


def init_db_and_seed() -> None:
    conn = connect_db()
    try:
        conn.executescript(SCHEMA_SQL)
        profile_exists = conn.execute("SELECT 1 FROM patient_profile WHERE id = 1").fetchone()
        if not profile_exists:
            seed_demo_data(conn)
        conn.commit()
    finally:
        conn.close()


def seed_demo_data(conn: sqlite3.Connection) -> None:
    now = now_dt()
    ts = now.strftime("%Y-%m-%dT%H:%M:%S")
    today = now.strftime("%Y-%m-%d")

    # 1. Patient Profile (Pune, Maharashtra)
    conn.execute(
        """
        INSERT INTO patient_profile (
            id, patient_name, preferred_language, age, condition_stage,
            home_address, caregiver_name, caregiver_phone, doctor_name,
            doctor_phone, blood_group, allergies, medical_notes,
            home_lat, home_lng, safe_radius_m, updated_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            1,
            "Shridhar Deshmukh",
            "mr",
            74,
            "Mild Cognitive Impairment (MCI) — Early Stage",
            "14, Prabhat Road, Lane 6, Deccan Gymkhana, Pune 411004, Maharashtra",
            "Ananya Deshmukh (Daughter)",
            "+919822011223",
            "Dr. Raghavendra Kulkarni (MD, Neurology)",
            "+912025678900",
            "O+",
            "Penicillin; mild lactose sensitivity",
            "Wears Smriti AI in front shirt pocket. Please speak calmly, slowly, and face him when speaking. Enjoys Marathi classical music and evening walks.",
            18.5196,
            73.8358,
            300,
            ts,
        ),
    )

    # 2. Seeded Memories (3 approved + 1 pending for human-in-the-loop gate demo)
    memories = [
        (
            "/static/samples/diwali_1994.jpg",
            "Diwali Evening Courtyard Lamps",
            "दिवाळीतील अंगणातील पणत्या",
            "दिवाली की शाम आंगन के दीये",
            "Shridhar, Sunita, Rohan, Vandana, Baby Riya",
            "Prabhat Road Family Home, Pune",
            "1994",
            "Diwali",
            "Old courtyard house before renovation. Everyone lit clay diyas on the basalt steps together.",
            "You are sitting on the warm stone steps of your Prabhat Road courtyard during Diwali, beside Sunita. Rohan and Vandana are helping little Riya light a clay diya while soft amber lamps glow all around the home.",
            "तुम्ही प्रभात रोडच्या जुन्या वाड्याच्या दगडी पायऱ्यांवर सुनीतासोबत दिवाळीच्या संध्याकाळी बसला आहात. रोहन आणि वंदना छोट्या रियाला पणती लावायला मदत करत आहेत आणि घरभर शांत उबदार प्रकाश पसरला आहे.",
            "आप प्रभात रोड वाले घर के पत्थर के आंगन की सीढ़ियों पर सुनीता के साथ दिवाली की शाम बैठे हैं। रोहन और वंदना छोटी रिया को दीया जलाने में मदद कर रहे हैं और पूरे घर में शांत सुनहरी रोशनी है।",
            "approved",
            5,
            (now - timedelta(days=12)).strftime("%Y-%m-%dT10:15:00"),
            (now - timedelta(days=11)).strftime("%Y-%m-%dT14:30:00"),
        ),
        (
            "/static/samples/garden_walk_2008.jpg",
            "Golden Hour Walk at Saras Baug",
            "सारसबागेतील संध्याकाळची फेरफटका",
            "सारसबाग में शाम की सैर",
            "Shridhar, Sunita",
            "Saras Baug Garden, Pune",
            "2008",
            "Sunday Evening Walk",
            "Their favourite Sunday routine after tea, walking under the old banyan trees.",
            "You and Sunita are taking your peaceful Sunday evening walk under the shaded banyan trees of Saras Baug. Soft golden light falls across the garden path as the two of you smile and talk unhurriedly.",
            "तुम्ही आणि सुनीता रविवारच्या संध्याकाळी सारसबागेतील वडाच्या झाडांच्या सावलीत शांतपणे फेरफटका मारत आहात. बागेच्या वाटेवर कोवळे सोनेरी ऊन पडले आहे आणि तुम्ही दोघे आनंदाने गप्पा मारत आहात.",
            "आप और सुनीता रविवार की शाम सारसबाग के बरगद के पेड़ों की छांव में आराम से टहल रहे हैं। रास्ते पर हल्की सुनहरी धूप है और आप दोनों मुस्कुराते हुए बातें कर रहे हैं।",
            "approved",
            4,
            (now - timedelta(days=9)).strftime("%Y-%m-%dT11:00:00"),
            (now - timedelta(days=9)).strftime("%Y-%m-%dT16:10:00"),
        ),
        (
            "/static/samples/meera_birthday_2019.jpg",
            "Meera's First Birthday Morning",
            "मीराच्या पहिल्या वाढदिवसाची सकाळ",
            "मीरा के पहले जन्मदिन की सुबह",
            "Shridhar, Meera (Granddaughter)",
            "Living Room, Deccan Gymkhana, Pune",
            "2019",
            "Meera's First Birthday",
            "Taken by the sunlit teakwood window with marigold garland in the background.",
            "You are sitting by the bright teakwood window at home, holding your laughing granddaughter Meera on her first birthday. Morning sunlight fills the room with fresh marigold flowers glowing behind you.",
            "तुम्ही घरातील सागवानी खिडकीजवळ उजेडात बसला आहात आणि पहिल्या वाढदिवसाला हसणाऱ्या लाडक्या नातीला — मीराला — कुशीत घेतले आहे. सकाळच्या कोवळ्या उन्हात झेंडूच्या फुलांची माळ छान दिसत आहे.",
            "आप घर की धूप भरी सागौन की खिड़की के पास बैठकर अपनी हँसती हुई पोती मीरा को उसके पहले जन्मदिन पर गोद में लिए हुए हैं। पीछे ताजे गेंदे के फूल और सुबह की शांत रोशनी है।",
            "approved",
            5,
            (now - timedelta(days=6)).strftime("%Y-%m-%dT09:40:00"),
            (now - timedelta(days=5)).strftime("%Y-%m-%dT18:20:00"),
        ),
        (
            "/static/samples/konkan_tea_2015.jpg",
            "Morning Chai in Konkan Veranda",
            "कोकणातील व्हरांड्यातील सकाळचा चहा",
            "कोंकण के बरामदे में सुबह की चाय",
            "Shridhar, Ananya",
            "Alibaug Coastal House, Konkan",
            "2015",
            "Family Coastal Retreat",
            "Pending caregiver verification before showing in patient album. Taken during December trip.",
            "You spent a calm December morning on the red-tiled veranda overlooking coconut palms and the Arabian Sea. Two steel tumblers of warm masala chai steamed softly beside the brass tray.",
            "तुम्ही डिसेंबरची एक शांत सकाळ नारळाच्या झाडांकडे आणि समुद्राकडे पाहणाऱ्या लाल कौलांच्या व्हरांड्यात घालवली. पितळी ताटाशेजारी वाफाळत्या मसाला चहाचे दोन ग्लास ठेवले होते.",
            "आपने दिसंबर की एक शांत सुबह नारियल के पेड़ों और समुद्र के सामने लाल खपरैल वाले बरामदे में बिताई। पीतल की थाली के पास गरम मसाला चाय के दो गिलास रखे थे।",
            "pending",
            4,
            (now - timedelta(hours=5)).strftime("%Y-%m-%dT%H:%M:%S"),
            None,
        ),
    ]
    conn.executemany(
        """
        INSERT INTO memories (
            image_path, title, title_mr, title_hi, people, location,
            year_approx, festival_or_event, context_note,
            story_en, story_mr, story_hi, status, comfort_rating,
            created_at, approved_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        memories,
    )

    # 3. Daily Tasks (7 routines with exact HH:MM and Marathi/Hindi labels)
    tasks = [
        ("Morning BP & Memory Tablet", "सकाळची रक्तदाब व स्मरणशक्तीची गोळी", "सुबह की बीपी और याददाश्त की दवा", "medicine", "08:00", "Take with warm water after a light biscuit."),
        ("Warm Breakfast (Poha / Upma)", "सकाळचा गरम नाश्ता (पोहे / उपमा)", "सुबह का गरम नाश्ता (पोहा / उपमा)", "meal", "08:45", "Sit by the veranda table; Ananya prepares low-salt option."),
        ("Morning Hydration (2 Glasses)", "सकाळचे पाणी (२ ग्लास)", "सुबह का पानी (२ गिलास)", "hydration", "10:30", "Sip slowly; warm water preferred."),
        ("Afternoon Lunch", "दुपारचे जेवण", "दोपहर का भोजन", "meal", "13:00", "Dal-rice, bhakri, and seasonal sabzi."),
        ("Evening Tea & Listening Time", "संध्याकाळचा चहा आणि संगीत", "शाम की चाय और संगीत", "routine", "16:15", "Play Bhimsen Joshi or Abhang playlist to prevent restlessness."),
        ("Short Garden Walk", "बागेतील छोटा फेरफटका", "बगीचे में छोटी सैर", "walk", "17:15", "Accompanied by Ananya or neighbor Joshi Kaka within safe zone."),
        ("Evening Medicine & Warm Milk", "रात्रीची गोळी आणि कोमट दूध", "शाम की दवा और हल्का गरम दूध", "medicine", "20:00", "Before bedtime reading."),
    ]
    task_ids = []
    for t in tasks:
        cur = conn.execute(
            """
            INSERT INTO daily_tasks (title_en, title_mr, title_hi, category, scheduled_time, notes, is_active, created_at)
            VALUES (?, ?, ?, ?, ?, ?, 1, ?)
            """,
            (*t, ts),
        )
        task_ids.append(cur.lastrowid)

    # 4. Task Logs for past 6 days + today (~85% adherence)
    for d_offset in range(6, 0, -1):
        d_str = (now - timedelta(days=d_offset)).strftime("%Y-%m-%d")
        for idx, tid in enumerate(task_ids):
            # Realistic occasional misses (never fake 100%)
            missed = (d_offset == 5 and idx == 5) or (d_offset == 3 and idx == 2) or (d_offset == 2 and idx == 5) or (d_offset == 1 and idx == 2)
            if not missed:
                hh_mm = tasks[idx][4]
                conn.execute(
                    "INSERT INTO task_logs (task_id, log_date, completed, completed_at) VALUES (?, ?, 1, ?)",
                    (tid, d_str, f"{d_str}T{hh_mm}:00"),
                )
    # Today: first 2 tasks completed
    for idx in (0, 1):
        hh_mm = tasks[idx][4]
        conn.execute(
            "INSERT INTO task_logs (task_id, log_date, completed, completed_at) VALUES (?, ?, 1, ?)",
            (task_ids[idx], today, f"{today}T{hh_mm}:00"),
        )

    # 5. Daily Summaries (last 7 days)
    summaries = [
        (6, "Calm morning with Ananya. Recognized old family photo album quickly and enjoyed poha breakfast. One brief question about afternoon walk timing.", "Ananya Deshmukh, Dr. Kulkarni (phone)", "Strong recognition during morning hours"),
        (5, "Very cheerful Diwali memories conversation. Rain kept evening walk indoors; paced briefly in hallway around 5:30 PM before settling with Bhimsen Joshi abhangs.", "Ananya Deshmukh, Meera", "Music calmed late-afternoon restlessness"),
        (4, "Walked 20 minutes around Prabhat Road lane with Joshi Kaka. Good hydration and complete medication adherence.", "Ananya Deshmukh, Joshi Kaka", "Zero repeat loops detected"),
        (3, "Mild confusion about whether lunch was already served around 5:00 PM. Reassured calmly with photo summary and evening tea.", "Ananya Deshmukh, Vandana (video call)", "Video call boosted mood immediately"),
        (2, "Peaceful morning reading newspaper with Ananya. Asked twice about returning to old ancestral house near evening twilight; Whisper-First soothing memory helped.", "Ananya Deshmukh, Sunita", "Diwali memory calmed distress in 2 min"),
        (1, "Good appetite and smooth neurologist check-in call. Slight sundowning spike between 17:00 and 19:00 with repeat questions about dinner.", "Ananya Deshmukh, Dr. Raghavendra Kulkarni, Meera", "Clinical summary prepared for follow-up"),
        (0, "Morning BP & memory tablet completed on time. Enjoyed sunlit breakfast by the veranda and listened to Meera's birthday story.", "Ananya Deshmukh", "Steady morning orientation"),
    ]
    for d_offset, text, ppl, hi in summaries:
        d_str = (now - timedelta(days=d_offset)).strftime("%Y-%m-%d")
        conn.execute(
            "INSERT INTO daily_summaries (summary_date, summary_text, people_met, highlights, created_at) VALUES (?, ?, ?, ?, ?)",
            (d_str, text, ppl, hi, f"{d_str}T21:00:00"),
        )

    # 6. Ambient Logs + Live Privacy Audit Trail (zero raw frames stored)
    ambient_entries = [
        (now - timedelta(hours=3, minutes=20), "Shridhar seated in bright veranda having warm poha breakfast with Ananya. Calm posture, smiling.", "Ananya Deshmukh", "Home Veranda", "Chaha zala ka? Ho, aata poha khaato.", "audio+vision", 14820),
        (now - timedelta(hours=2, minutes=10), "Sitting in living room armchair listening to morning radio news. Room well lit, peaceful environment.", "", "Living Room", "Aaj paus padel ka?", "audio+vision", 13640),
        (now - timedelta(hours=1, minutes=15), "Brief friendly conversation at front gate with neighbor Joshi Kaka discussing morning paper.", "Joshi Kaka", "Front Gate", "Namaskar Kaka, kase aahat?", "audio+vision", 15210),
        (now - timedelta(minutes=38), "Resting quietly near the teakwood window looking at marigold flowers; no signs of agitation.", "", "Living Room Window", "", "audio-only", 0),
        (now - timedelta(minutes=14), "Ananya handed a glass of warm water; reminder acknowledged gently.", "Ananya Deshmukh", "Dining Area", "Dhanyawad beta, paani pyalo.", "audio+vision", 12950),
    ]
    for dt_obj, summary, people, loc, excerpt, mode, b_seen in ambient_entries:
        t_str = dt_obj.strftime("%Y-%m-%dT%H:%M:%S")
        conn.execute(
            """
            INSERT INTO ambient_logs (
                timestamp, hour_of_day, summary, people_detected,
                location_hint, speech_excerpt, mode, raw_frame_discarded,
                discarded_at, frame_bytes_seen
            ) VALUES (?, ?, ?, ?, ?, ?, ?, 1, ?, ?)
            """,
            (t_str, dt_obj.hour, summary, people, loc, excerpt, mode, t_str, b_seen),
        )

    # 7. Location Pings (breadcrumb trail inside Prabhat Road safe zone)
    trail_offsets = [
        (-0.0011, -0.0010, 42, 86, 180),
        (-0.0009, -0.0007, 36, 85, 160),
        (-0.0007, -0.0004, 30, 84, 140),
        (-0.0005, -0.0002, 24, 83, 115),
        (-0.0003, -0.0001, 20, 82, 90),
        (-0.0001, 0.0001, 18, 81, 65),
        (0.0002, 0.0002, 16, 80, 40),
        (0.0001, 0.0001, 15, 79, 20),
        (0.00005, -0.00005, 14, 78, 8),
        (0.0000, 0.0000, 12, 78, 1),
    ]
    for dlat, dlng, acc, batt, mins_ago in trail_offsets:
        lat = 18.5196 + dlat
        lng = 73.8358 + dlng
        dist = haversine_m(18.5196, 73.8358, lat, lng)
        r_time = (now - timedelta(minutes=mins_ago)).strftime("%Y-%m-%dT%H:%M:%S")
        conn.execute(
            """
            INSERT INTO location_pings (
                latitude, longitude, accuracy_m, battery_pct,
                distance_from_home_m, out_of_zone, source, recorded_at
            ) VALUES (?, ?, ?, ?, ?, ?, 'gps', ?)
            """,
            (round(lat, 6), round(lng, 6), acc, batt, round(dist, 1), 1 if dist > 300 else 0, r_time),
        )

    # 8. Question Logs (realistic sundowning cluster 16:00–20:00 + repeat loop demo)
    seed_questions = [
        # Earlier days showing clear late-afternoon / sundowning pattern
        (5, 9, 10, "Did I take my morning tablet?", "medicine", "Yes, you took your morning BP & memory tablet at 8:00 AM.", "proxy", "en", 0, 0, None),
        (5, 17, 15, "मला घरी जायचंय, आपण कुठे आहोत?", "going_home", "तुम्ही सुरक्षित घरीच आहात, प्रभात रोडवर. अनन्या जवळच आहे.", "proxy", "mr", 1, 0, 1),
        (5, 17, 22, "Where is home? I want to go home.", "going_home", "You are safe at your own home on Prabhat Road, Shridhar ji. Ananya is right nearby.", "proxy", "en", 1, 0, 1),
        (5, 17, 27, "मला घरी जायचंय.", "going_home", "आपण घरीच आहोत आणि सुरक्षित आहोत. चला दिवाळीतील जुना फोटो पाहूया.", "proxy", "mr", 1, 1, 1),
        (4, 10, 45, "What time is lunch today?", "meal", "Afternoon lunch is scheduled at 1:00 PM today.", "proxy", "en", 0, 0, None),
        (4, 18, 5, "Who is this little girl in the photo?", "family_person", "That is Meera, your loving granddaughter, smiling on her first birthday.", "helper", "en", 0, 0, 3),
        (3, 16, 40, "आज मी जेवलो का?", "meal", "हो, तुम्ही दुपारी १ वाजता जेवलात. आता संध्याकाळच्या चहाची वेळ झाली आहे.", "proxy", "mr", 0, 0, None),
        (3, 17, 50, "Where is my mother?", "going_home", "You are safe and cared for here at home. Tell me a favourite memory of your mother while we sit warmly.", "proxy", "en", 1, 0, 1),
        (3, 18, 12, "What time is it right now?", "time_date", "It is early evening, around six o'clock. Dinner and warm milk come at eight.", "proxy", "en", 0, 0, None),
        (2, 11, 20, "When is the evening walk?", "walk_routine", "Your garden walk is at 5:15 PM with Ananya or Joshi Kaka.", "proxy", "en", 0, 0, None),
        (2, 17, 30, "मला भीती वाटतेय, बाहेर कोण आहे?", "going_home", "घाबरू नका, तुम्ही अगदी सुरक्षित घरात आहात. अनन्या आतच आहे आणि बाहेर फक्त शांत अंगण आहे.", "proxy", "mr", 1, 0, 1),
        (2, 18, 15, "Have I eaten dinner yet?", "meal", "Not yet — evening medicine and warm milk are at 8:00 PM, and dinner will be ready shortly.", "proxy", "en", 0, 0, None),
        (1, 14, 10, "Is Dr. Kulkarni calling today?", "doctor", "Your neurologist check-in with Dr. Kulkarni is noted in today's summary.", "helper", "en", 0, 0, None),
        (1, 17, 4, "Did I already eat dinner?", "meal", "Not yet — your evening meal is coming up shortly, and you had afternoon lunch at 1:00 PM.", "proxy", "en", 0, 0, None),
        (1, 17, 9, "Did I eat dinner?", "meal", "Not yet, Shridhar ji. Lunch was at 1:00 PM and dinner will be served soon.", "proxy", "en", 0, 0, None),
        (1, 17, 14, "आज रात्रीचं जेवण झालं का?", "meal", "अजून नाही झाले, लवकरच गरम जेवण वाढले जाईल. आपण शांत बसूया.", "proxy", "mr", 0, 1, None),
        (1, 18, 42, "Where is Ananya?", "family_person", "Your daughter Ananya is right here at home looking after you.", "proxy", "en", 0, 0, None),
        (1, 19, 10, "What medicine do I take at night?", "medicine", "Your evening medicine is at 8:00 PM with a cup of warm milk.", "helper", "en", 0, 0, None),
        (0, 8, 30, "Did I take my morning tablet?", "medicine", "Yes, you completed your morning BP & memory tablet at 8:00 AM.", "proxy", "en", 0, 0, None),
        (0, 9, 15, "Who is visiting today?", "family_person", "Neighbor Joshi Kaka greeted you at the gate this morning. Ananya is with you at home.", "proxy", "en", 0, 0, None),
    ]
    for d_off, hh, mm, q, topic, ans, mode, lang, dist_flag, rep_flag, cm_id in seed_questions:
        dt_q = (now - timedelta(days=d_off)).replace(hour=hh, minute=mm, second=0, microsecond=0)
        sund = 1 if SUNDOWNING_START_HOUR <= hh <= SUNDOWNING_END_HOUR else 0
        conn.execute(
            """
            INSERT INTO question_logs (
                question_text, topic_key, answer_text, answer_mode, language,
                is_distress, is_repeat_loop, is_sundowning_window, comfort_memory_id,
                hour_of_day, asked_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (q, topic, ans, mode, lang, dist_flag, rep_flag, sund, cm_id, hh, dt_q.strftime("%Y-%m-%dT%H:%M:%S")),
        )

    # 9. Initial Alerts for Caregiver & Family awareness
    conn.execute(
        "INSERT INTO alerts (alert_type, severity, message, acknowledged, created_at) VALUES (?, ?, ?, 0, ?)",
        (
            "sundowning",
            "warning",
            "Sundowning cluster detected: 12 disorientation or evening queries logged between 4:00 PM and 8:00 PM over the past 7 days.",
            (now - timedelta(hours=14)).strftime("%Y-%m-%dT%H:%M:%S"),
        ),
    )
    conn.execute(
        "INSERT INTO alerts (alert_type, severity, message, acknowledged, created_at) VALUES (?, ?, ?, 0, ?)",
        (
            "repeat_loop",
            "warning",
            "Repeat-question loop flagged: Dinner/meal status asked 3 times within 15 minutes yesterday evening around 5:14 PM.",
            (now - timedelta(hours=16)).strftime("%Y-%m-%dT%H:%M:%S"),
        ),
    )


# ---------------------------------------------------------------------------
# Pure Utility Helpers
# ---------------------------------------------------------------------------

def haversine_m(lat1: float, lng1: float, lat2: float, lng2: float) -> float:
    r = 6371000.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lng2 - lng1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2) ** 2
    return 2 * r * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def row_to_dict(row: sqlite3.Row | None) -> dict[str, Any] | None:
    return dict(row) if row is not None else None


def get_profile(db: sqlite3.Connection) -> dict[str, Any]:
    row = db.execute("SELECT * FROM patient_profile WHERE id = 1").fetchone()
    if row is None:
        init_db_and_seed()
        row = db.execute("SELECT * FROM patient_profile WHERE id = 1").fetchone()
    return dict(row)


def strip_json_fences(text: str) -> str:
    cleaned = (text or "").strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


# Multilingual Whisper-First distress & confusion keyword detection
DISTRESS_KEYWORDS = [
    # English
    "want to go home", "take me home", "go home", "where is my mother",
    "where is my mom", "where is my wife", "where am i", "i am scared",
    "afraid", "lost", "help me", "confused", "who are you", "panic",
    "don't know where", "dont know where", "frightened", "want my mother",
    # Marathi (Devanagari & transliterated)
    "मला घरी जायचंय", "घरी जायचंय", "घरी जायचे", "घरी जाऊया", "भीती वाटतेय",
    "भीती वाटते", "घाबरलो", "मी कुठे आहे", "आई कुठे आहे", "बाबा कुठे",
    "मदत करा", "मला कळत नाही", "ghari jaychay", "bheeti", "ghabarlo", "mi kuthe",
    # Hindi (Devanagari & transliterated)
    "घर जाना है", "मुझे घर जाना", "डर लग रहा", "घबराहट", "मैं कहाँ हूँ",
    "मैं कहां हूं", "माँ कहाँ", "मां कहां", "बचाओ", "मदद करो",
    "ghar jana", "dar lag raha", "main kahan",
]


def detect_distress(question: str) -> bool:
    q_low = (question or "").strip().lower()
    return any(kw.lower() in q_low for kw in DISTRESS_KEYWORDS)


def classify_topic(question: str) -> str:
    q = (question or "").lower()
    if any(w in q for w in ["home", "घरी", "घर", "mother", "आई", "माँ", "scared", "भीती", "डर", "where am i", "कुठे आहे", "कहाँ हूँ", "lost"]):
        return "going_home"
    if any(w in q for w in ["medicine", "tablet", "pill", "bp", "गोळी", "दवा", "औषध"]):
        return "medicine"
    if any(w in q for w in ["eat", "dinner", "lunch", "breakfast", "food", "meal", "tea", "chai", "जेवण", "जेवलो", "नाश्ता", "चहा", "खाना", "भोजन", "चाय"]):
        return "meal"
    if any(w in q for w in ["walk", "garden", "park", "फेरफटका", "सैर", "बाग"]):
        return "walk_routine"
    if any(w in q for w in ["doctor", "clinic", "hospital", "डॉक्टर", "दवाखाना"]):
        return "doctor"
    if any(w in q for w in ["who", "daughter", "wife", "son", "granddaughter", "ananya", "meera", "sunita", "joshi", "कोण", "कौन", "अनन्या", "मीरा", "सुनीता"]):
        return "family_person"
    if any(w in q for w in ["time", "day", "date", "today", "वेळ", "किती वाजले", "समय", "आज"]):
        return "time_date"
    words = re.findall(r"[a-zA-Z\u0900-\u097F]{3,}", q)
    if words:
        return "_".join(words[:2])
    return "general"


def get_tasks_for_date(db: sqlite3.Connection, target_date: str) -> list[dict[str, Any]]:
    rows = db.execute(
        """
        SELECT
            t.id, t.title_en, t.title_mr, t.title_hi, t.category,
            t.scheduled_time, t.notes, t.is_active, t.created_at,
            COALESCE(l.completed, 0) AS completed,
            l.completed_at
        FROM daily_tasks t
        LEFT JOIN task_logs l ON l.task_id = t.id AND l.log_date = ?
        WHERE t.is_active = 1
        ORDER BY t.scheduled_time ASC, t.id ASC
        """,
        (target_date,),
    ).fetchall()
    return [dict(r) for r in rows]


def build_rag_context(db: sqlite3.Connection) -> dict[str, Any]:
    profile = get_profile(db)
    today = today_str()
    tasks = get_tasks_for_date(db, today)
    cutoff_24h = (now_dt() - timedelta(hours=24)).strftime("%Y-%m-%dT%H:%M:%S")
    ambient = [
        dict(r)
        for r in db.execute(
            "SELECT timestamp, summary, people_detected, location_hint, speech_excerpt FROM ambient_logs WHERE timestamp >= ? ORDER BY timestamp DESC LIMIT 12",
            (cutoff_24h,),
        ).fetchall()
    ]
    summaries = [
        dict(r)
        for r in db.execute(
            "SELECT summary_date, summary_text, people_met, highlights FROM daily_summaries ORDER BY summary_date DESC LIMIT 7"
        ).fetchall()
    ]
    memories = [
        dict(r)
        for r in db.execute(
            "SELECT id, title, title_mr, title_hi, people, location, year_approx, festival_or_event, story_en, story_mr, story_hi, comfort_rating FROM memories WHERE status = 'approved' ORDER BY comfort_rating DESC, approved_at DESC"
        ).fetchall()
    ]
    return {
        "profile": profile,
        "today_date": today,
        "current_time": now_dt().strftime("%H:%M"),
        "daily_tasks": tasks,
        "ambient_logs_24h": ambient,
        "daily_summaries_7d": summaries,
        "approved_memories": memories,
    }


def detect_simple_translations(title_en: str, category: str) -> tuple[str, str]:
    """Deterministic fallback translations when Gemini API key is unavailable."""
    low = (title_en or "").lower()
    if "medicine" in low or "tablet" in low or category == "medicine":
        return (f"औषध: {title_en}", f"दवा: {title_en}")
    if "water" in low or "hydrat" in low or category == "hydration":
        return (f"पाणी पिणे: {title_en}", f"पानी पीना: {title_en}")
    if "walk" in low or category == "walk":
        return (f"फेरफटका: {title_en}", f"सैर: {title_en}")
    if "breakfast" in low:
        return ("सकाळचा नाश्ता", "सुबह का नाश्ता")
    if "lunch" in low:
        return ("दुपारचे जेवण", "दोपहर का भोजन")
    if "dinner" in low:
        return ("रात्रीचे जेवण", "रात का भोजन")
    if "tea" in low or "chai" in low:
        return ("संध्याकाळचा चहा", "शाम की चाय")
    if "doctor" in low or category == "appointment":
        return (f"डॉक्टर भेट: {title_en}", f"डॉक्टर अपॉइंटमेंट: {title_en}")
    return (title_en, title_en)


# ---------------------------------------------------------------------------
# Gemini 2.5 Flash Services (+ dignified offline/no-key fallbacks)
# ---------------------------------------------------------------------------

def generate_memory_draft(image_bytes: bytes, mime_type: str, context_note: str) -> dict[str, Any]:
    client = get_gemini_client()
    if client:
        prompt = f"""
You are a compassionate elder-care archivist assisting a family creating a memory album for an elder with early-stage Alzheimer's / MCI.
Caregiver hint or voice-note transcript: "{context_note or 'None provided'}"

Analyze the attached family photograph carefully and return STRICT JSON (no markdown fences) with these exact keys:
{{
  "title": "Warm short English title (4-7 words)",
  "title_mr": "Warm Marathi title in Devanagari",
  "title_hi": "Warm Hindi title in Devanagari",
  "people": "Comma-separated names or relationships visible/mentioned",
  "location": "Likely place or setting",
  "year_approx": "Approximate year or decade (e.g., 1998)",
  "festival_or_event": "Festival, milestone, or everyday moment",
  "story_en": "2 calm, loving, second-person sentences ('You are...') easy for an elder to hear aloud.",
  "story_mr": "Same 2 calm, loving second-person sentences in natural Marathi (Devanagari).",
  "story_hi": "Same 2 calm, loving second-person sentences in natural Hindi (Devanagari)."
}}
Never invent alarming details or negative memories. Keep tone warm, grounding, and dignified.
"""
        try:
            response = client.models.generate_content(
                model=GEMINI_MODEL,
                contents=[
                    genai_types.Part.from_bytes(data=image_bytes, mime_type=mime_type),
                    prompt,
                ],
                config=genai_types.GenerateContentConfig(
                    response_mime_type="application/json",
                    temperature=0.4,
                ),
            )
            parsed = json.loads(strip_json_fences(response.text))
            return {
                "title": str(parsed.get("title") or "Cherished Family Moment"),
                "title_mr": str(parsed.get("title_mr") or "आठवणींचा अमूल्य क्षण"),
                "title_hi": str(parsed.get("title_hi") or "परिवार की प्यारी याद"),
                "people": str(parsed.get("people") or "Family members"),
                "location": str(parsed.get("location") or "At home"),
                "year_approx": str(parsed.get("year_approx") or ""),
                "festival_or_event": str(parsed.get("festival_or_event") or "Family Gathering"),
                "story_en": str(parsed.get("story_en") or ""),
                "story_mr": str(parsed.get("story_mr") or ""),
                "story_hi": str(parsed.get("story_hi") or ""),
                "generated_by": GEMINI_MODEL,
            }
        except Exception as exc:
            app.logger.warning("Gemini memory draft failed, using fallback: %s", exc)

    hint = (context_note or "").strip()
    snippet = hint if hint else "a peaceful moment surrounded by loved ones"
    year_match = re.search(r"\b(19\d{2}|20\d{2})\b", hint)
    year_approx = year_match.group(1) if year_match else ""
    return {
        "title": hint[:42].title() if hint else "Cherished Family Photograph",
        "title_mr": "कुटुंबाची सुंदर आठवण",
        "title_hi": "परिवार की सुंदर याद",
        "people": "Family members (please confirm names before approving)",
        "location": "Family home (please review)",
        "year_approx": year_approx,
        "festival_or_event": "Family Moment",
        "story_en": f"This warm photograph captures {snippet}. Take a gentle breath and remember how deeply loved and supported you were in this moment.",
        "story_mr": f"हा सुंदर फोटो एका प्रेमळ कौटुंबिक क्षणाची आठवण देतो ({snippet}). तुम्ही या सर्वांमध्ये शांत आणि आनंदी आहात.",
        "story_hi": f"यह प्यारी तस्वीर परिवार के एक शांत और सुखद पल की याद दिलाती है ({snippet})। इस पल में सबका प्यार आपके साथ है।",
        "generated_by": "local_fallback",
    }


def translate_task_labels(title_en: str, category: str) -> tuple[str, str]:
    client = get_gemini_client()
    if client:
        try:
            prompt = (
                f'Translate the short elder daily-routine label "{title_en}" (category: {category}) '
                'into natural, polite Marathi (Devanagari) and Hindi (Devanagari). '
                'Return strict JSON: {"title_mr": "...", "title_hi": "..."}'
            )
            resp = client.models.generate_content(
                model=GEMINI_MODEL,
                contents=prompt,
                config=genai_types.GenerateContentConfig(
                    response_mime_type="application/json",
                    temperature=0.2,
                ),
            )
            data = json.loads(strip_json_fences(resp.text))
            return (
                str(data.get("title_mr") or title_en),
                str(data.get("title_hi") or title_en),
            )
        except Exception as exc:
            app.logger.warning("Gemini task translation failed: %s", exc)
    return detect_simple_translations(title_en, category)


def summarize_ambient_event(
    image_bytes: bytes | None,
    mime_type: str,
    speech_buffer: str,
    mode: str,
) -> dict[str, str]:
    client = get_gemini_client()
    if client:
        try:
            prompt = f"""
You are a privacy-first ambient life-logger for an elder's shirt-pocket memory co-pilot.
Recent speech transcript buffer: "{speech_buffer or 'None heard'}"
Capture mode: {mode}

Return STRICT JSON describing who/what/where is happening in ONE concise, dignified sentence. Never describe strangers with invasive biometric traits.
{{
  "summary": "Brief objective 1-sentence summary of the elder's current environment/activity",
  "people_detected": "Comma-separated names mentioned or 'None'/'Familiar companion'",
  "location_hint": "Short room/place guess (e.g., Living Room, Garden, Veranda, Street)"
}}
"""
            contents: list[Any] = []
            if image_bytes and mode == "audio+vision":
                contents.append(genai_types.Part.from_bytes(data=image_bytes, mime_type=mime_type))
            contents.append(prompt)
            resp = client.models.generate_content(
                model=GEMINI_MODEL,
                contents=contents,
                config=genai_types.GenerateContentConfig(
                    response_mime_type="application/json",
                    temperature=0.25,
                ),
            )
            data = json.loads(strip_json_fences(resp.text))
            return {
                "summary": str(data.get("summary") or "Calm ambient observation recorded."),
                "people_detected": str(data.get("people_detected") or ""),
                "location_hint": str(data.get("location_hint") or "Home / Indoors"),
                "generated_by": GEMINI_MODEL,
            }
        except Exception as exc:
            app.logger.warning("Gemini ambient summary failed: %s", exc)

    if speech_buffer.strip():
        return {
            "summary": f"Conversation/audio noted ({mode}): \"{speech_buffer.strip()[:120]}\"",
            "people_detected": "Voice nearby",
            "location_hint": "Shirt-pocket environment",
            "generated_by": "local_fallback",
        }
    return {
        "summary": (
            "Quiet room observed in low-power audio-only mode; no distress sounds detected."
            if mode == "audio-only"
            else "Calm ambient scene checked from shirt-pocket camera; raw frame discarded immediately."
        ),
        "people_detected": "",
        "location_hint": "Home environment",
        "generated_by": "local_fallback",
    }


def generate_grounded_pocket_answer(
    rag: dict[str, Any],
    question: str,
    answer_mode: str,
    language: str,
    is_distress: bool,
    comfort_memory: dict[str, Any] | None,
) -> tuple[str, bool, str]:
    """
    Returns (answer_text, final_is_distress, generated_by).
    Grounded strictly in profile, today's tasks, last 24h ambient logs,
    7-day daily summaries, and approved memories.
    """
    lang_map = {"mr": "Marathi (Devanagari script)", "hi": "Hindi (Devanagari script)", "en": "English"}
    lang_label = lang_map.get(language, "English")

    persona = (
        f"Speak in first person AS {rag['profile']['patient_name']} (gentle, calm, natural proxy voice)."
        if answer_mode == "proxy"
        else f"Speak as a calm, warm memory helper assisting {rag['profile']['patient_name']} or the visitor."
    )

    deescalation_rule = (
        "WHISPER-FIRST DE-ESCALATION ACTIVE: The speaker may feel distressed, scared, or disoriented. "
        "NEVER contradict harshly or say 'you forgot'. Validate feelings warmly, reassure them they are safe, "
        f"and gently mention the comforting memory ({comfort_memory['title'] if comfort_memory else 'family'}) or suggest calling {rag['profile']['caregiver_name']}."
        if is_distress
        else "Be concise, warm, grounding, and reassuring."
    )

    client = get_gemini_client()
    if client:
        try:
            prompt = f"""
You are Smriti AI, a dignified shirt-pocket memory co-pilot for an elder with MCI / early-stage Alzheimer's.
Respond strictly in {lang_label}, in 1 to 2 short, calm spoken sentences (easy to hear at 0.9x speed).
Persona mode: {persona}
{deescalation_rule}

STRICTLY ground facts ONLY in this context (if unknown, say gently you aren't certain and offer to check with the caregiver):
{json.dumps(rag, ensure_ascii=False)}

Question heard nearby: "{question}"

Return STRICT JSON:
{{
  "answer": "1-2 calm spoken sentences in {lang_label}",
  "is_distress": {str(is_distress).lower()}
}}
"""
            resp = client.models.generate_content(
                model=GEMINI_MODEL,
                contents=prompt,
                config=genai_types.GenerateContentConfig(
                    response_mime_type="application/json",
                    temperature=0.35,
                ),
            )
            data = json.loads(strip_json_fences(resp.text))
            ans = str(data.get("answer") or "").strip()
            final_dist = bool(data.get("is_distress", is_distress)) or is_distress
            if ans:
                return ans, final_dist, GEMINI_MODEL
        except Exception as exc:
            app.logger.warning("Gemini pocket-ask failed, using grounded fallback: %s", exc)

    # Dignified, context-grounded deterministic fallback in Marathi / Hindi / English
    profile = rag["profile"]
    tasks = rag["daily_tasks"]
    memories = rag["approved_memories"]
    ambient = rag["ambient_logs_24h"]
    q_low = question.lower()
    first_name = profile["patient_name"].split()[0]

    if is_distress:
        cm_title = (
            (comfort_memory.get(f"title_{language}") or comfort_memory["title"])
            if comfort_memory
            else "family"
        )
        if language == "mr":
            return (
                f"घाबरू नका, तुम्ही अगदी सुरक्षित घरात आहात. {profile['caregiver_name']} जवळच आहेत — आपण '{cm_title}' ची शांत आठवण पाहूया का?",
                True,
                "local_fallback",
            )
        if language == "hi":
            return (
                f"चिंता मत कीजिए, आप बिल्कुल सुरक्षित घर पर हैं। {profile['caregiver_name']} पास ही हैं — क्या हम '{cm_title}' की प्यारी याद देखें?",
                True,
                "local_fallback",
            )
        return (
            f"You are completely safe right here, and I am with you. Let us take a calm breath together — we can look at '{cm_title}' or call {profile['caregiver_name']}.",
            True,
            "local_fallback",
        )

    # Medicine / routine check
    if any(w in q_low for w in ["medicine", "tablet", "pill", "गोळी", "दवा", "औषध"]):
        meds = [t for t in tasks if t["category"] == "medicine"]
        done_meds = [t for t in meds if t["completed"]]
        next_med = next((t for t in meds if not t["completed"]), None)
        if done_meds and next_med:
            if language == "mr":
                return (f"हो, सकाळची गोळी ({done_meds[0]['title_mr'] or done_meds[0]['title_en']}) पूर्ण झाली आहे. पुढची गोळी {next_med['scheduled_time']} वाजता आहे.", False, "local_fallback")
            if language == "hi":
                return (f"जी हाँ, सुबह की दवा हो चुकी है। अगली दवा {next_med['scheduled_time']} बजे लेनी है।", False, "local_fallback")
            prefix = "I already took my" if answer_mode == "proxy" else f"{first_name} has completed the"
            return (f"{prefix} {done_meds[0]['title_en'].lower()} today. The next medicine is scheduled for {next_med['scheduled_time']}.", False, "local_fallback")
        if next_med:
            if language == "mr":
                return (f"पुढची गोळी {next_med['scheduled_time']} वाजता घ्यायची आहे: {next_med['title_mr'] or next_med['title_en']}.", False, "local_fallback")
            if language == "hi":
                return (f"अगली दवा {next_med['scheduled_time']} बजे है: {next_med['title_hi'] or next_med['title_en']}.", False, "local_fallback")
            return (f"The next medicine is {next_med['title_en']} at {next_med['scheduled_time']}.", False, "local_fallback")

    # Meal / tea / water check
    if any(w in q_low for w in ["eat", "dinner", "lunch", "breakfast", "food", "meal", "tea", "जेवण", "नाश्ता", "चहा", "खाना", "भोजन"]):
        meals = [t for t in tasks if t["category"] in ("meal", "hydration", "routine")]
        done_meals = [t for t in meals if t["completed"]]
        next_meal = next((t for t in meals if not t["completed"]), None)
        if language == "mr":
            nxt = f"पुढचे {next_meal['title_mr'] or next_meal['title_en']} {next_meal['scheduled_time']} वाजता आहे." if next_meal else "आजची सर्व जेवणे पूर्ण झाली आहेत."
            return (f"आजची नोंद पाहता, {len(done_meals)} वेळा नाश्ता/पाणी पूर्ण झाले आहे. {nxt}", False, "local_fallback")
        if language == "hi":
            nxt = f"अगला {next_meal['title_hi'] or next_meal['title_en']} {next_meal['scheduled_time']} बजे है।" if next_meal else "आज के सभी भोजन पूरे हो चुके हैं।"
            return (f"आज {len(done_meals)} दिनचर्या पूरी हो चुकी हैं। {nxt}", False, "local_fallback")
        done_txt = done_meals[-1]["title_en"] if done_meals else "nothing logged yet"
        nxt_txt = f"The next one is {next_meal['title_en']} at {next_meal['scheduled_time']}." if next_meal else "Everything for today is complete."
        return (f"So far today: {done_txt} is marked done. {nxt_txt}", False, "local_fallback")

    # People / photo / memory check
    if any(w in q_low for w in ["who", "photo", "meera", "sunita", "ananya", "कोण", "कौन", "फोटो", "मीरा", "अनन्या"]):
        if "meera" in q_low or "मीरा" in q_low:
            mem = next((m for m in memories if "meera" in (m["title"] + m["people"]).lower()), memories[0] if memories else None)
            if mem:
                story = mem.get(f"story_{language}") or mem["story_en"]
                return (story, False, "local_fallback")
        recent_ppl = ", ".join(dict.fromkeys([a["people_detected"] for a in ambient if a.get("people_detected")])) or profile["caregiver_name"]
        if language == "mr":
            return (f"आज मला {recent_ppl} भेटले आहेत. माझी काळजी {profile['caregiver_name']} घेत आहेत.", False, "local_fallback")
        if language == "hi":
            return (f"आज {recent_ppl} से मुलाकात हुई है। मेरी देखभाल {profile['caregiver_name']} कर रहे हैं।", False, "local_fallback")
        subject = "I spoke with" if answer_mode == "proxy" else f"{first_name} recently saw"
        return (f"{subject} {recent_ppl} today. {profile['caregiver_name']} is the primary caregiver.", False, "local_fallback")

    # General status / time / location
    completed_count = sum(1 for t in tasks if t["completed"])
    next_task = next((t for t in tasks if not t["completed"]), None)
    if language == "mr":
        nxt = f"पुढचे काम: {next_task['title_mr'] or next_task['title_en']} ({next_task['scheduled_time']})." if next_task else "आजची सर्व कामे पूर्ण झाली आहेत."
        return (f"मी {profile['patient_name']} आहे आणि आजची {completed_count}/{len(tasks)} कामे पूर्ण झाली आहेत. {nxt}", False, "local_fallback")
    if language == "hi":
        nxt = f"अगला काम: {next_task['title_hi'] or next_task['title_en']} ({next_task['scheduled_time']})।" if next_task else "आज के सभी काम पूरे हो चुके हैं।"
        return (f"आज की {completed_count}/{len(tasks)} दिनचर्या पूरी हो चुकी हैं। {nxt}", False, "local_fallback")
    intro = f"I am {first_name}, doing calmly today." if answer_mode == "proxy" else f"{first_name} is doing calmly today."
    nxt = f"Next up is {next_task['title_en']} at {next_task['scheduled_time']}." if next_task else "All scheduled routines for today are complete."
    return (f"{intro} {completed_count} of {len(tasks)} routines are complete. {nxt}", False, "local_fallback")


def compute_analytics(db: sqlite3.Connection, days: int = 7) -> dict[str, Any]:
    cutoff = (now_dt() - timedelta(days=days)).strftime("%Y-%m-%dT00:00:00")
    cutoff_date = (now_dt() - timedelta(days=days - 1)).strftime("%Y-%m-%d")

    hourly = [
        {"hour": h, "label": f"{h:02d}:00", "total": 0, "distress": 0, "repeat_loops": 0, "is_sundowning": SUNDOWNING_START_HOUR <= h <= SUNDOWNING_END_HOUR}
        for h in range(24)
    ]
    rows = db.execute(
        "SELECT question_text, topic_key, hour_of_day, is_distress, is_repeat_loop, is_sundowning_window, asked_at FROM question_logs WHERE asked_at >= ? ORDER BY asked_at DESC",
        (cutoff,),
    ).fetchall()

    topic_counts: dict[str, int] = {}
    sundowning_count = 0
    repeat_loop_count = 0
    distress_count = 0

    for r in rows:
        h = int(r["hour_of_day"]) % 24
        hourly[h]["total"] += 1
        if r["is_distress"]:
            hourly[h]["distress"] += 1
            distress_count += 1
        if r["is_repeat_loop"]:
            hourly[h]["repeat_loops"] += 1
            repeat_loop_count += 1
        if r["is_sundowning_window"] or (SUNDOWNING_START_HOUR <= h <= SUNDOWNING_END_HOUR):
            sundowning_count += 1
        topic = r["topic_key"] or "general"
        topic_counts[topic] = topic_counts.get(topic, 0) + 1

    peak_bucket = max(hourly, key=lambda b: (b["total"], b["distress"])) if rows else hourly[17]
    top_topics = sorted(
        [{"topic": k, "count": v} for k, v in topic_counts.items()],
        key=lambda x: x["count"],
        reverse=True,
    )[:6]

    # Task adherence over last `days`
    active_task_count = db.execute("SELECT COUNT(*) FROM daily_tasks WHERE is_active = 1").fetchone()[0]
    expected_total = max(active_task_count * days, 1)
    completed_total = db.execute(
        "SELECT COUNT(*) FROM task_logs WHERE log_date >= ? AND completed = 1",
        (cutoff_date,),
    ).fetchone()[0]
    adherence_pct = min(100, round((completed_total / expected_total) * 100))

    # Medicine-specific adherence
    med_task_count = db.execute("SELECT COUNT(*) FROM daily_tasks WHERE is_active = 1 AND category = 'medicine'").fetchone()[0]
    med_completed = db.execute(
        """
        SELECT COUNT(*) FROM task_logs l
        JOIN daily_tasks t ON t.id = l.task_id
        WHERE l.log_date >= ? AND l.completed = 1 AND t.category = 'medicine'
        """,
        (cutoff_date,),
    ).fetchone()[0]
    med_adherence_pct = min(100, round((med_completed / max(med_task_count * days, 1)) * 100)) if med_task_count else adherence_pct

    # Privacy audit stats
    privacy_row = db.execute(
        "SELECT COUNT(*) AS total_logs, SUM(raw_frame_discarded) AS discarded_count, SUM(frame_bytes_seen) AS total_bytes FROM ambient_logs"
    ).fetchone()
    total_ambient = int(privacy_row["total_logs"] or 0)
    discarded_count = int(privacy_row["discarded_count"] or 0)

    # People interacted with
    people_set: set[str] = set()
    for pr in db.execute("SELECT people_detected FROM ambient_logs WHERE timestamp >= ?", (cutoff,)).fetchall():
        for name in (pr["people_detected"] or "").split(","):
            n = name.strip()
            if n and n.lower() not in ("none", "voice nearby"):
                people_set.add(n)
    for sr in db.execute("SELECT people_met FROM daily_summaries WHERE summary_date >= ?", (cutoff_date,)).fetchall():
        for name in (sr["people_met"] or "").split(","):
            n = name.strip()
            if n:
                people_set.add(n)

    return {
        "days": days,
        "total_questions": len(rows),
        "distress_count": distress_count,
        "repeat_loop_count": repeat_loop_count,
        "sundowning_count": sundowning_count,
        "sundowning_window": "16:00–20:00",
        "peak_hour": peak_bucket["label"] if rows else "—",
        "peak_hour_count": peak_bucket["total"] if rows else 0,
        "hourly": hourly,
        "top_topics": top_topics,
        "adherence_pct": adherence_pct,
        "medication_adherence_pct": med_adherence_pct,
        "completed_tasks_period": completed_total,
        "expected_tasks_period": expected_total,
        "ambient_total": total_ambient,
        "frames_discarded": discarded_count,
        "raw_photos_stored_on_disk": 0,
        "people_interacted": sorted(people_set),
    }


def get_comfort_memory(db: sqlite3.Connection) -> dict[str, Any] | None:
    row = db.execute(
        "SELECT id, image_path, title, title_mr, title_hi, story_en, story_mr, story_hi, comfort_rating FROM memories WHERE status = 'approved' ORDER BY comfort_rating DESC, approved_at DESC LIMIT 1"
    ).fetchone()
    return dict(row) if row else None


# ---------------------------------------------------------------------------
# HTML Page Routes
# ---------------------------------------------------------------------------

@app.route("/")
def page_index():
    db = get_db()
    profile = get_profile(db)
    return render_template("index.html", profile=profile, gemini_ready=is_gemini_configured())


@app.route("/caregiver")
def page_caregiver():
    db = get_db()
    profile = get_profile(db)
    return render_template("caregiver.html", profile=profile, gemini_ready=is_gemini_configured())


@app.route("/pocket")
def page_pocket():
    db = get_db()
    profile = get_profile(db)
    return render_template("pocket.html", profile=profile, gemini_ready=is_gemini_configured())


@app.route("/family")
def page_family():
    db = get_db()
    profile = get_profile(db)
    return render_template("family.html", profile=profile)


@app.route("/report")
def page_report():
    db = get_db()
    profile = get_profile(db)
    analytics = compute_analytics(db, days=7)
    summaries = [
        dict(r)
        for r in db.execute(
            "SELECT * FROM daily_summaries ORDER BY summary_date DESC LIMIT 7"
        ).fetchall()
    ]
    tasks = get_tasks_for_date(db, today_str())
    alerts = [
        dict(r)
        for r in db.execute("SELECT * FROM alerts ORDER BY created_at DESC LIMIT 10").fetchall()
    ]
    repeat_queries = [
        dict(r)
        for r in db.execute(
            "SELECT question_text, topic_key, asked_at, is_distress, is_repeat_loop FROM question_logs WHERE is_repeat_loop = 1 OR is_distress = 1 ORDER BY asked_at DESC LIMIT 12"
        ).fetchall()
    ]
    return render_template(
        "report.html",
        profile=profile,
        analytics=analytics,
        summaries=summaries,
        tasks=tasks,
        alerts=alerts,
        repeat_queries=repeat_queries,
        generated_at=now_dt().strftime("%d %B %Y, %H:%M"),
        period_start=(now_dt() - timedelta(days=6)).strftime("%d %b %Y"),
        period_end=now_dt().strftime("%d %b %Y"),
    )


@app.route("/emergency")
def page_emergency():
    db = get_db()
    profile = get_profile(db)
    return render_template("emergency.html", profile=profile)


@app.route("/sw.js")
def service_worker():
    resp = send_from_directory(BASE_DIR / "static", "sw.js", mimetype="application/javascript")
    resp.headers["Service-Worker-Allowed"] = "/"
    resp.headers["Cache-Control"] = "no-cache"
    return resp


# ---------------------------------------------------------------------------
# API Routes — Health & Profile
# ---------------------------------------------------------------------------

@app.route("/api/health")
def api_health():
    db = get_db()
    mem_count = db.execute("SELECT COUNT(*) FROM memories").fetchone()[0]
    return jsonify({
        "status": "ok",
        "app": "Smriti AI",
        "gemini_configured": is_gemini_configured(),
        "model": GEMINI_MODEL,
        "memories_total": mem_count,
        "timestamp": now_iso(),
    })


@app.route("/api/profile", methods=["GET"])
def api_get_profile():
    return jsonify(get_profile(get_db()))


@app.route("/api/profile", methods=["PUT", "POST"])
def api_update_profile():
    db = get_db()
    data = request.get_json(silent=True) or {}
    current = get_profile(db)
    fields = [
        "patient_name", "preferred_language", "age", "condition_stage",
        "home_address", "caregiver_name", "caregiver_phone", "doctor_name",
        "doctor_phone", "blood_group", "allergies", "medical_notes",
        "home_lat", "home_lng", "safe_radius_m",
    ]
    updated = {f: data.get(f, current[f]) for f in fields}
    try:
        updated["age"] = int(updated["age"])
        updated["home_lat"] = float(updated["home_lat"])
        updated["home_lng"] = float(updated["home_lng"])
        updated["safe_radius_m"] = max(50, min(10000, int(updated["safe_radius_m"])))
    except (ValueError, TypeError):
        return jsonify({"error": "Invalid numeric value for age, coordinates, or safe radius."}), 400

    db.execute(
        """
        UPDATE patient_profile SET
            patient_name = ?, preferred_language = ?, age = ?, condition_stage = ?,
            home_address = ?, caregiver_name = ?, caregiver_phone = ?, doctor_name = ?,
            doctor_phone = ?, blood_group = ?, allergies = ?, medical_notes = ?,
            home_lat = ?, home_lng = ?, safe_radius_m = ?, updated_at = ?
        WHERE id = 1
        """,
        (*[updated[f] for f in fields], now_iso()),
    )
    db.commit()
    return jsonify(get_profile(db))


# ---------------------------------------------------------------------------
# API Routes — Memories (Mandatory Human-in-the-Loop Gate)
# ---------------------------------------------------------------------------

@app.route("/api/memories", methods=["GET"])
def api_list_memories():
    db = get_db()
    status_filter = request.args.get("status", "approved").strip().lower()
    if status_filter == "all":
        rows = db.execute(
            "SELECT * FROM memories ORDER BY CASE status WHEN 'pending' THEN 0 ELSE 1 END, comfort_rating DESC, created_at DESC"
        ).fetchall()
    elif status_filter in ("pending", "approved"):
        rows = db.execute(
            "SELECT * FROM memories WHERE status = ? ORDER BY comfort_rating DESC, created_at DESC",
            (status_filter,),
        ).fetchall()
    else:
        return jsonify({"error": "Invalid status filter. Use approved, pending, or all."}), 400
    return jsonify({"memories": [dict(r) for r in rows]})


@app.route("/api/memories/draft", methods=["POST"])
def api_draft_memory():
    if "photo" not in request.files:
        return jsonify({"error": "Please upload a family photograph."}), 400
    photo = request.files["photo"]
    if not photo or not photo.filename:
        return jsonify({"error": "No photograph selected."}), 400
    if not allowed_file(photo.filename):
        return jsonify({"error": "Supported formats: JPG, JPEG, PNG, WEBP."}), 400

    ext = secure_filename(photo.filename).rsplit(".", 1)[1].lower()
    filename = f"{uuid.uuid4().hex}.{ext}"
    save_path = UPLOAD_DIR / filename
    image_bytes = photo.read()
    if not image_bytes:
        return jsonify({"error": "Uploaded file is empty."}), 400

    save_path.write_bytes(image_bytes)
    mime_type = f"image/{'jpeg' if ext == 'jpg' else ext}"
    context_note = (request.form.get("context_note") or "").strip()

    draft = generate_memory_draft(image_bytes, mime_type, context_note)
    db = get_db()
    # ALWAYS starts as pending — Mandatory Human-in-the-Loop Gate
    cur = db.execute(
        """
        INSERT INTO memories (
            image_path, title, title_mr, title_hi, people, location,
            year_approx, festival_or_event, context_note,
            story_en, story_mr, story_hi, status, comfort_rating, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending', 4, ?)
        """,
        (
            f"/static/uploads/{filename}",
            draft["title"],
            draft["title_mr"],
            draft["title_hi"],
            draft["people"],
            draft["location"],
            draft["year_approx"],
            draft["festival_or_event"],
            context_note,
            draft["story_en"],
            draft["story_mr"],
            draft["story_hi"],
            now_iso(),
        ),
    )
    db.commit()
    row = db.execute("SELECT * FROM memories WHERE id = ?", (cur.lastrowid,)).fetchone()
    result = dict(row)
    result["generated_by"] = draft["generated_by"]
    return jsonify(result), 201


@app.route("/api/memories/<int:memory_id>", methods=["PUT"])
def api_update_memory(memory_id: int):
    db = get_db()
    existing = db.execute("SELECT * FROM memories WHERE id = ?", (memory_id,)).fetchone()
    if not existing:
        return jsonify({"error": "Memory not found."}), 404
    data = request.get_json(silent=True) or {}
    editable = [
        "title", "title_mr", "title_hi", "people", "location",
        "year_approx", "festival_or_event", "context_note",
        "story_en", "story_mr", "story_hi", "comfort_rating",
    ]
    values = {k: data.get(k, existing[k]) for k in editable}
    values["comfort_rating"] = max(1, min(5, int(values["comfort_rating"] or 3)))
    db.execute(
        """
        UPDATE memories SET
            title = ?, title_mr = ?, title_hi = ?, people = ?, location = ?,
            year_approx = ?, festival_or_event = ?, context_note = ?,
            story_en = ?, story_mr = ?, story_hi = ?, comfort_rating = ?
        WHERE id = ?
        """,
        (*[values[k] for k in editable], memory_id),
    )
    db.commit()
    return jsonify(dict(db.execute("SELECT * FROM memories WHERE id = ?", (memory_id,)).fetchone()))


@app.route("/api/memories/<int:memory_id>/approve", methods=["POST"])
def api_approve_memory(memory_id: int):
    db = get_db()
    existing = db.execute("SELECT * FROM memories WHERE id = ?", (memory_id,)).fetchone()
    if not existing:
        return jsonify({"error": "Memory not found."}), 404
    data = request.get_json(silent=True) or {}
    editable = [
        "title", "title_mr", "title_hi", "people", "location",
        "year_approx", "festival_or_event", "story_en", "story_mr", "story_hi", "comfort_rating",
    ]
    values = {k: data.get(k, existing[k]) for k in editable}
    values["comfort_rating"] = max(1, min(5, int(values["comfort_rating"] or 3)))
    db.execute(
        """
        UPDATE memories SET
            title = ?, title_mr = ?, title_hi = ?, people = ?, location = ?,
            year_approx = ?, festival_or_event = ?, story_en = ?, story_mr = ?,
            story_hi = ?, comfort_rating = ?, status = 'approved', approved_at = ?
        WHERE id = ?
        """,
        (*[values[k] for k in editable], now_iso(), memory_id),
    )
    db.commit()
    return jsonify(dict(db.execute("SELECT * FROM memories WHERE id = ?", (memory_id,)).fetchone()))


@app.route("/api/memories/<int:memory_id>", methods=["DELETE"])
def api_delete_memory(memory_id: int):
    db = get_db()
    existing = db.execute("SELECT image_path FROM memories WHERE id = ?", (memory_id,)).fetchone()
    if not existing:
        return jsonify({"error": "Memory not found."}), 404
    # Only delete user-uploaded files, never delete committed sample photos
    img_path = existing["image_path"] or ""
    if img_path.startswith("/static/uploads/"):
        target = BASE_DIR / img_path.lstrip("/")
        if target.exists() and target.is_file():
            target.unlink(missing_ok=True)
    db.execute("DELETE FROM memories WHERE id = ?", (memory_id,))
    db.commit()
    return jsonify({"deleted": True, "id": memory_id})


# ---------------------------------------------------------------------------
# API Routes — Daily Tasks & Routine Tracker
# ---------------------------------------------------------------------------

@app.route("/api/tasks", methods=["GET"])
def api_list_tasks():
    db = get_db()
    target_date = request.args.get("date") or today_str()
    tasks = get_tasks_for_date(db, target_date)
    completed = sum(1 for t in tasks if t["completed"])
    return jsonify({
        "date": target_date,
        "server_time": now_dt().strftime("%H:%M"),
        "tasks": tasks,
        "completed_count": completed,
        "total_count": len(tasks),
    })


@app.route("/api/tasks", methods=["POST"])
def api_create_task():
    db = get_db()
    data = request.get_json(silent=True) or {}
    title_en = (data.get("title_en") or "").strip()
    scheduled_time = (data.get("scheduled_time") or "").strip()
    category = (data.get("category") or "routine").strip().lower()
    notes = (data.get("notes") or "").strip()
    if not title_en:
        return jsonify({"error": "Task title is required."}), 400
    if not re.match(r"^\d{2}:\d{2}$", scheduled_time):
        return jsonify({"error": "Scheduled time must be in HH:MM format."}), 400

    title_mr = (data.get("title_mr") or "").strip()
    title_hi = (data.get("title_hi") or "").strip()
    if not title_mr or not title_hi:
        auto_mr, auto_hi = translate_task_labels(title_en, category)
        title_mr = title_mr or auto_mr
        title_hi = title_hi or auto_hi

    cur = db.execute(
        """
        INSERT INTO daily_tasks (title_en, title_mr, title_hi, category, scheduled_time, notes, is_active, created_at)
        VALUES (?, ?, ?, ?, ?, ?, 1, ?)
        """,
        (title_en, title_mr, title_hi, category, scheduled_time, notes, now_iso()),
    )
    db.commit()
    row = db.execute("SELECT * FROM daily_tasks WHERE id = ?", (cur.lastrowid,)).fetchone()
    task = dict(row)
    task["completed"] = 0
    task["completed_at"] = None
    return jsonify(task), 201


@app.route("/api/tasks/<int:task_id>", methods=["PUT"])
def api_update_task(task_id: int):
    db = get_db()
    existing = db.execute("SELECT * FROM daily_tasks WHERE id = ?", (task_id,)).fetchone()
    if not existing:
        return jsonify({"error": "Task not found."}), 404
    data = request.get_json(silent=True) or {}
    title_en = (data.get("title_en") or existing["title_en"]).strip()
    scheduled_time = (data.get("scheduled_time") or existing["scheduled_time"]).strip()
    category = (data.get("category") or existing["category"]).strip().lower()
    notes = data.get("notes", existing["notes"])
    title_mr = (data.get("title_mr") if "title_mr" in data else existing["title_mr"]).strip()
    title_hi = (data.get("title_hi") if "title_hi" in data else existing["title_hi"]).strip()
    if not re.match(r"^\d{2}:\d{2}$", scheduled_time):
        return jsonify({"error": "Scheduled time must be in HH:MM format."}), 400
    if not title_mr or not title_hi:
        auto_mr, auto_hi = translate_task_labels(title_en, category)
        title_mr = title_mr or auto_mr
        title_hi = title_hi or auto_hi

    db.execute(
        """
        UPDATE daily_tasks SET title_en = ?, title_mr = ?, title_hi = ?, category = ?, scheduled_time = ?, notes = ?
        WHERE id = ?
        """,
        (title_en, title_mr, title_hi, category, scheduled_time, notes, task_id),
    )
    db.commit()
    return jsonify(dict(db.execute("SELECT * FROM daily_tasks WHERE id = ?", (task_id,)).fetchone()))


@app.route("/api/tasks/<int:task_id>/toggle", methods=["POST"])
def api_toggle_task(task_id: int):
    db = get_db()
    existing = db.execute("SELECT * FROM daily_tasks WHERE id = ?", (task_id,)).fetchone()
    if not existing:
        return jsonify({"error": "Task not found."}), 404
    data = request.get_json(silent=True) or {}
    target_date = data.get("date") or today_str()
    log = db.execute(
        "SELECT completed FROM task_logs WHERE task_id = ? AND log_date = ?",
        (task_id, target_date),
    ).fetchone()
    new_state = int(data["completed"]) if "completed" in data else (0 if (log and log["completed"]) else 1)
    comp_at = now_iso() if new_state else None
    db.execute(
        """
        INSERT INTO task_logs (task_id, log_date, completed, completed_at)
        VALUES (?, ?, ?, ?)
        ON CONFLICT(task_id, log_date) DO UPDATE SET completed = excluded.completed, completed_at = excluded.completed_at
        """,
        (task_id, target_date, new_state, comp_at),
    )
    db.commit()
    return jsonify({"task_id": task_id, "date": target_date, "completed": new_state, "completed_at": comp_at})


@app.route("/api/tasks/<int:task_id>", methods=["DELETE"])
def api_delete_task(task_id: int):
    db = get_db()
    db.execute("DELETE FROM daily_tasks WHERE id = ?", (task_id,))
    db.commit()
    return jsonify({"deleted": True, "id": task_id})


# ---------------------------------------------------------------------------
# API Routes — Ambient Observation (Zero Raw Photos Stored) & Privacy Audit
# ---------------------------------------------------------------------------

@app.route("/api/ambient", methods=["POST"])
def api_ambient_observe():
    """
    Accepts an optional base64 low-res JPEG frame + speech_buffer.
    Processes image strictly IN MEMORY and immediately discards bytes —
    zero bystander photos ever touch disk.
    """
    data = request.get_json(silent=True) or {}
    speech_buffer = (data.get("speech_buffer") or "").strip()
    mode = data.get("mode") or "audio+vision"
    frame_b64 = data.get("image_base64") or ""

    raw_bytes: bytes | None = None
    frame_bytes_seen = 0
    mime_type = "image/jpeg"
    try:
        if frame_b64 and mode == "audio+vision":
            if "," in frame_b64:
                header, frame_b64 = frame_b64.split(",", 1)
                if "png" in header:
                    mime_type = "image/png"
            raw_bytes = base64.b64decode(frame_b64)
            frame_bytes_seen = len(raw_bytes)
        else:
            mode = "audio-only"

        result = summarize_ambient_event(raw_bytes, mime_type, speech_buffer, mode)
    except Exception:
        result = summarize_ambient_event(None, mime_type, speech_buffer, "audio-only")
        mode = "audio-only"
    finally:
        # Explicitly drop frame bytes from memory — never persisted to disk
        raw_bytes = None
        frame_b64 = ""

    ts = now_iso()
    db = get_db()
    cur = db.execute(
        """
        INSERT INTO ambient_logs (
            timestamp, hour_of_day, summary, people_detected,
            location_hint, speech_excerpt, mode, raw_frame_discarded,
            discarded_at, frame_bytes_seen
        ) VALUES (?, ?, ?, ?, ?, ?, ?, 1, ?, ?)
        """,
        (
            ts,
            now_dt().hour,
            result["summary"],
            result["people_detected"],
            result["location_hint"],
            speech_buffer[:240],
            mode,
            ts,
            frame_bytes_seen,
        ),
    )
    db.commit()
    return jsonify({
        "id": cur.lastrowid,
        "timestamp": ts,
        "summary": result["summary"],
        "people_detected": result["people_detected"],
        "location_hint": result["location_hint"],
        "mode": mode,
        "raw_frame_discarded": 1,
        "discarded_at": ts,
        "frame_bytes_seen": frame_bytes_seen,
        "stored_on_disk_bytes": 0,
        "generated_by": result["generated_by"],
    }), 201


@app.route("/api/timeline", methods=["GET"])
def api_timeline():
    db = get_db()
    ambient = [
        dict(r)
        for r in db.execute("SELECT * FROM ambient_logs ORDER BY timestamp DESC LIMIT 40").fetchall()
    ]
    summaries = [
        dict(r)
        for r in db.execute("SELECT * FROM daily_summaries ORDER BY summary_date DESC LIMIT 7").fetchall()
    ]
    return jsonify({"ambient_logs": ambient, "daily_summaries": summaries})


@app.route("/api/summaries/generate", methods=["POST"])
def api_generate_daily_summary():
    db = get_db()
    target_date = (request.get_json(silent=True) or {}).get("date") or today_str()
    logs = [
        dict(r)
        for r in db.execute(
            "SELECT summary, people_detected, location_hint FROM ambient_logs WHERE timestamp LIKE ? ORDER BY timestamp ASC",
            (f"{target_date}%",),
        ).fetchall()
    ]
    tasks = get_tasks_for_date(db, target_date)
    done_cnt = sum(1 for t in tasks if t["completed"])
    ppl = sorted({n.strip() for l in logs for n in (l["people_detected"] or "").split(",") if n.strip()})
    people_str = ", ".join(ppl) if ppl else "Caregiver at home"

    if logs:
        digest = f"{done_cnt}/{len(tasks)} daily routines completed. Recorded {len(logs)} ambient snapshots: " + "; ".join(l["summary"] for l in logs[-3:])
    else:
        digest = f"{done_cnt}/{len(tasks)} daily routines completed. Quiet day with no ambient alerts."

    highlights = "Calm day within safe zone" if done_cnt >= max(1, len(tasks) // 2) else "Gentle evening check-in recommended"
    db.execute(
        """
        INSERT INTO daily_summaries (summary_date, summary_text, people_met, highlights, created_at)
        VALUES (?, ?, ?, ?, ?)
        ON CONFLICT(summary_date) DO UPDATE SET
            summary_text = excluded.summary_text,
            people_met = excluded.people_met,
            highlights = excluded.highlights,
            created_at = excluded.created_at
        """,
        (target_date, digest, people_str, highlights, now_iso()),
    )
    db.commit()
    row = db.execute("SELECT * FROM daily_summaries WHERE summary_date = ?", (target_date,)).fetchone()
    return jsonify(dict(row))


@app.route("/api/privacy/audit", methods=["GET"])
def api_privacy_audit():
    db = get_db()
    stats = db.execute(
        "SELECT COUNT(*) AS total, SUM(raw_frame_discarded) AS discarded, SUM(frame_bytes_seen) AS bytes_seen FROM ambient_logs"
    ).fetchone()
    recent = [
        dict(r)
        for r in db.execute(
            "SELECT id, timestamp, mode, raw_frame_discarded, discarded_at, frame_bytes_seen, location_hint FROM ambient_logs ORDER BY timestamp DESC LIMIT 15"
        ).fetchall()
    ]
    return jsonify({
        "total_ambient_calls": int(stats["total"] or 0),
        "total_frames_discarded": int(stats["discarded"] or 0),
        "total_frame_bytes_processed_in_ram": int(stats["bytes_seen"] or 0),
        "raw_bystander_photos_stored_on_disk": 0,
        "recent_audit_entries": recent,
    })


# ---------------------------------------------------------------------------
# API Routes — Pocket-Ask RAG + Whisper-First De-Escalation + Repeat Loop
# ---------------------------------------------------------------------------

@app.route("/api/pocket-ask", methods=["POST"])
def api_pocket_ask():
    db = get_db()
    data = request.get_json(silent=True) or {}
    question = (data.get("question") or "").strip()
    if not question:
        return jsonify({"error": "Please enter or speak a question."}), 400

    answer_mode = data.get("mode", "proxy")
    if answer_mode not in ("proxy", "helper"):
        answer_mode = "proxy"

    rag = build_rag_context(db)
    language = (data.get("language") or rag["profile"]["preferred_language"] or "en").lower()
    if language not in ("mr", "hi", "en"):
        language = "en"

    is_distress = detect_distress(question)
    topic_key = classify_topic(question)
    comfort_memory = get_comfort_memory(db)

    answer_text, is_distress, generated_by = generate_grounded_pocket_answer(
        rag=rag,
        question=question,
        answer_mode=answer_mode,
        language=language,
        is_distress=is_distress,
        comfort_memory=comfort_memory,
    )

    dt_now = now_dt()
    ts = dt_now.strftime("%Y-%m-%dT%H:%M:%S")
    hour = dt_now.hour
    is_sundowning = 1 if (SUNDOWNING_START_HOUR <= hour <= SUNDOWNING_END_HOUR) else 0

    # Repeat-question loop detection: same topic asked >= 3 times within 15 minutes
    window_start = (dt_now - timedelta(minutes=15)).strftime("%Y-%m-%dT%H:%M:%S")
    recent_same = db.execute(
        "SELECT COUNT(*) FROM question_logs WHERE topic_key = ? AND asked_at >= ?",
        (topic_key, window_start),
    ).fetchone()[0]
    is_repeat_loop = 1 if (recent_same + 1) >= 3 else 0

    db.execute(
        """
        INSERT INTO question_logs (
            question_text, topic_key, answer_text, answer_mode, language,
            is_distress, is_repeat_loop, is_sundowning_window, comfort_memory_id,
            hour_of_day, asked_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            question,
            topic_key,
            answer_text,
            answer_mode,
            language,
            1 if is_distress else 0,
            is_repeat_loop,
            is_sundowning,
            comfort_memory["id"] if (is_distress and comfort_memory) else None,
            hour,
            ts,
        ),
    )

    if is_repeat_loop:
        db.execute(
            "INSERT INTO alerts (alert_type, severity, message, acknowledged, created_at) VALUES (?, ?, ?, 0, ?)",
            (
                "repeat_loop",
                "warning",
                f"Repeat-question loop detected ({recent_same + 1}x in 15 min) on topic '{topic_key}': \"{question[:80]}\"",
                ts,
            ),
        )
    if is_distress:
        db.execute(
            "INSERT INTO alerts (alert_type, severity, message, acknowledged, created_at) VALUES (?, ?, ?, 0, ?)",
            (
                "distress",
                "urgent",
                f"Whisper-First de-escalation activated for query: \"{question[:80]}\"",
                ts,
            ),
        )

    db.commit()
    return jsonify({
        "question": question,
        "answer": answer_text,
        "mode": answer_mode,
        "language": language,
        "topic_key": topic_key,
        "is_distress": bool(is_distress),
        "tone": "whisper_deescalation" if is_distress else "calm_grounded",
        "is_repeat_loop": bool(is_repeat_loop),
        "repeat_count_15m": recent_same + 1,
        "is_sundowning_window": bool(is_sundowning),
        "comfort_memory": comfort_memory if is_distress else None,
        "caregiver_phone": rag["profile"]["caregiver_phone"],
        "caregiver_name": rag["profile"]["caregiver_name"],
        "generated_by": generated_by,
        "asked_at": ts,
    })


# ---------------------------------------------------------------------------
# API Routes — Live Location Beacon & Safe Zone Geofence
# ---------------------------------------------------------------------------

@app.route("/api/location/update", methods=["POST"])
def api_location_update():
    db = get_db()
    data = request.get_json(silent=True) or {}
    try:
        lat = float(data["latitude"])
        lng = float(data["longitude"])
    except (KeyError, ValueError, TypeError):
        return jsonify({"error": "Valid latitude and longitude are required."}), 400

    accuracy = data.get("accuracy")
    battery_pct = data.get("battery_pct")
    source = data.get("source", "gps")
    if source not in ("gps", "manual_demo"):
        source = "gps"

    profile = get_profile(db)
    dist_m = haversine_m(profile["home_lat"], profile["home_lng"], lat, lng)
    out_of_zone = 1 if dist_m > float(profile["safe_radius_m"]) else 0
    ts = now_iso()

    db.execute(
        """
        INSERT INTO location_pings (
            latitude, longitude, accuracy_m, battery_pct,
            distance_from_home_m, out_of_zone, source, recorded_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            round(lat, 6),
            round(lng, 6),
            round(float(accuracy), 1) if accuracy is not None else None,
            int(battery_pct) if battery_pct is not None else None,
            round(dist_m, 1),
            out_of_zone,
            source,
            ts,
        ),
    )

    # Alert with 5-minute duplicate suppression
    if out_of_zone:
        recent_alert = db.execute(
            "SELECT 1 FROM alerts WHERE alert_type = 'out_of_zone' AND created_at >= ?",
            ((now_dt() - timedelta(minutes=5)).strftime("%Y-%m-%dT%H:%M:%S"),),
        ).fetchone()
        if not recent_alert:
            db.execute(
                "INSERT INTO alerts (alert_type, severity, message, acknowledged, created_at) VALUES (?, ?, ?, 0, ?)",
                (
                    "out_of_zone",
                    "urgent",
                    f"Safe Zone Alert: {profile['patient_name']} is {round(dist_m)} m from home (limit {profile['safe_radius_m']} m).",
                    ts,
                ),
            )
    if battery_pct is not None and int(battery_pct) < 15:
        recent_batt = db.execute(
            "SELECT 1 FROM alerts WHERE alert_type = 'low_battery' AND created_at >= ?",
            ((now_dt() - timedelta(minutes=15)).strftime("%Y-%m-%dT%H:%M:%S"),),
        ).fetchone()
        if not recent_batt:
            db.execute(
                "INSERT INTO alerts (alert_type, severity, message, acknowledged, created_at) VALUES (?, ?, ?, 0, ?)",
                (
                    "low_battery",
                    "warning",
                    f"Pocket phone battery at {int(battery_pct)}%. Automatically switched to audio-only mode.",
                    ts,
                ),
            )

    db.commit()
    return jsonify({
        "latitude": round(lat, 6),
        "longitude": round(lng, 6),
        "distance_from_home_m": round(dist_m, 1),
        "safe_radius_m": profile["safe_radius_m"],
        "out_of_zone": bool(out_of_zone),
        "battery_pct": battery_pct,
        "recorded_at": ts,
    })


@app.route("/api/location/latest", methods=["GET"])
def api_location_latest():
    db = get_db()
    profile = get_profile(db)
    trail = [
        dict(r)
        for r in db.execute(
            "SELECT * FROM location_pings ORDER BY recorded_at DESC, id DESC LIMIT 20"
        ).fetchall()
    ]
    latest = trail[0] if trail else None
    tasks = get_tasks_for_date(db, today_str())
    alerts = [
        dict(r)
        for r in db.execute("SELECT * FROM alerts ORDER BY created_at DESC LIMIT 10").fetchall()
    ]
    return jsonify({
        "home": {
            "lat": profile["home_lat"],
            "lng": profile["home_lng"],
            "safe_radius_m": profile["safe_radius_m"],
            "address": profile["home_address"],
        },
        "patient_name": profile["patient_name"],
        "caregiver_name": profile["caregiver_name"],
        "caregiver_phone": profile["caregiver_phone"],
        "latest": latest,
        "trail": list(reversed(trail)),
        "tasks_today": tasks,
        "alerts": alerts,
    })


# ---------------------------------------------------------------------------
# API Routes — Analytics (Sundowning & Repeat Loops) & Alerts
# ---------------------------------------------------------------------------

@app.route("/api/analytics/patterns", methods=["GET"])
def api_analytics_patterns():
    try:
        days = max(1, min(30, int(request.args.get("days", 7))))
    except ValueError:
        days = 7
    return jsonify(compute_analytics(get_db(), days=days))


@app.route("/api/alerts", methods=["GET"])
def api_list_alerts():
    db = get_db()
    rows = db.execute("SELECT * FROM alerts ORDER BY created_at DESC LIMIT 20").fetchall()
    return jsonify({"alerts": [dict(r) for r in rows]})


@app.route("/api/alerts/<int:alert_id>/ack", methods=["POST"])
def api_ack_alert(alert_id: int):
    db = get_db()
    db.execute("UPDATE alerts SET acknowledged = 1 WHERE id = ?", (alert_id,))
    db.commit()
    return jsonify({"id": alert_id, "acknowledged": 1})


# Initialize database & realistic sample records on startup (works with Gunicorn too)
init_db_and_seed()


if __name__ == "__main__":
    port = int(os.getenv("PORT", "5000"))
    app.run(host="0.0.0.0", port=port, debug=os.getenv("FLASK_DEBUG", "0") == "1")
