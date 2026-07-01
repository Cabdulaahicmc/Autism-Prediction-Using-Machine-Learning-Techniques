"""
=============================================================
  NeuroScreen CDSS — Clinical Decision Support System
  Autism · ADHD · Anxiety · Intellectual Disability
  Run:  python3 app.py
  Visit: http://localhost:5001
=============================================================
"""

import hashlib
import json
import os
import pickle
import sqlite3
from datetime import datetime, timezone
from functools import wraps

import numpy as np
import pandas as pd
from flask import (Flask, Response, flash, g, jsonify, redirect,
                   render_template, request, session, url_for)

app = Flask(__name__)
app.secret_key = os.environ.get('SECRET_KEY', 'neuroscreen-cdss-fypkey-2025')
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# DATABASE_PATH lets hosts with a read-only project dir (e.g. Vercel) point the
# SQLite file at a writable location such as /tmp.
DATABASE = os.environ.get('DATABASE_PATH') or os.path.join(BASE_DIR, 'neuroscreen.db')

# ─── ML constants ─────────────────────────────────────────────────────────────

AQ_QUESTIONS = [
    "I often notice small sounds when others do not.",
    "I usually concentrate more on the whole picture, rather than small details.",
    "I find it easy to do more than one thing at once.",
    "If there is an interruption, I can switch back to what I was doing very quickly.",
    "I find it easy to read between the lines when someone is talking to me.",
    "I know how to tell if someone listening to me is getting bored.",
    "When I'm reading a story, I find it difficult to work out the characters' intentions.",
    "I like to collect information about categories of things (e.g. types of cars, birds, trains, plants).",
    "I find it easy to work out what someone is thinking or feeling just by looking at their face.",
    "I find it difficult to work out people's intentions.",
]

ADHD_Q_LABELS = (
    [f"Inattention Q{i}" for i in range(1, 10)]
    + [f"Hyperactivity Q{i}" for i in range(1, 10)]
)

ADHD_QUESTIONS_TEXT = [
    "How often do you have trouble wrapping up the final details of a project?",
    "How often do you have difficulty getting things in order when doing a task?",
    "How often do you have problems remembering appointments or obligations?",
    "When you have a task requiring a lot of thought, how often do you avoid getting started?",
    "How often do you fidget or squirm when you have to sit down for a long time?",
    "How often do you feel overly active and compelled to do things, like driven by a motor?",
    "How often do you make careless mistakes on boring or difficult projects?",
    "How often do you have difficulty keeping attention on boring or repetitive work?",
    "How often do you have difficulty concentrating on what people say to you directly?",
    "How often do you misplace or have difficulty finding things at home or work?",
    "How often are you distracted by activity or noise around you?",
    "How often do you leave your seat when you are expected to remain seated?",
    "How often do you feel restless or fidgety?",
    "How often do you have difficulty unwinding and relaxing when you have time to yourself?",
    "How often do you find yourself talking too much in social situations?",
    "In conversations, how often do you finish sentences of the people you are talking to?",
    "How often do you have difficulty waiting your turn when turn-taking is required?",
    "How often do you interrupt others when they are busy?",
]

ADHD_Q_CATEGORIES = (
    ["Inattention"] * 9 + ["Hyperactivity"] * 9
)

# ─── ML model class ───────────────────────────────────────────────────────────

class ConditionModel:
    def __init__(self, name, label, positive_label, negative_label, model_dir):
        self.name = name
        self.label = label
        self.positive_label = positive_label
        self.negative_label = negative_label
        self.model_dir = model_dir
        self.model = None
        self.scaler = None
        self.feature_names = []
        self.category_encode = {}
        self._load()

    def _load(self):
        try:
            with open(os.path.join(self.model_dir, 'best_model.pkl'), 'rb') as f:
                self.model = pickle.load(f)
            with open(os.path.join(self.model_dir, 'scaler.pkl'), 'rb') as f:
                self.scaler = pickle.load(f)
            with open(os.path.join(self.model_dir, 'feature_names.json')) as f:
                self.feature_names = json.load(f)
            enc_path = os.path.join(self.model_dir, 'category_encode.json')
            if os.path.isfile(enc_path):
                with open(enc_path, encoding='utf-8') as f:
                    self.category_encode = json.load(f)
            print(f"[INFO] {self.label} model loaded from {self.model_dir}")
        except FileNotFoundError:
            print(f"[WARNING] {self.label} model not found in {self.model_dir}")

    @property
    def loaded(self):
        return self.model is not None

    def predict(self, features):
        row = {f: features.get(f, 0) for f in self.feature_names}
        X = pd.DataFrame([row], columns=self.feature_names)
        X_scaled = self.scaler.transform(X)
        X_arr = X_scaled.to_numpy() if hasattr(X_scaled, 'to_numpy') else np.asarray(X_scaled)
        prediction = int(self.model.predict(X_scaled)[0])
        probability = self.model.predict_proba(X_scaled)[0].tolist()
        explanation = _linear_explanation(self.model, X_arr, self.feature_names, features, self.positive_label)
        return prediction, probability, explanation


def _load_models():
    M = lambda *p: os.path.join(BASE_DIR, *p)
    autism = ConditionModel('autism', 'Autism', 'ASD', 'No ASD', M('models', 'autism'))
    if not autism.loaded and os.path.isfile(M('models', 'best_model.pkl')):
        autism = ConditionModel('autism', 'Autism', 'ASD', 'No ASD', M('models'))
    return {
        'autism': autism,
        'adhd':   ConditionModel('adhd',  'ADHD',                  'ADHD',             'No ADHD',   M('models', 'adhd')),
        'anxiety':ConditionModel('anxiety','Anxiety',               'Elevated Anxiety', 'Low Anxiety',M('models', 'anxiety')),
        'id':     ConditionModel('id',    'Intellectual Disability','ID Detected',      'No ID',     M('models', 'id')),
    }


MODELS = _load_models()

# ─── ML validation helpers ────────────────────────────────────────────────────

def _allowed_int(name, value, lo, hi):
    try:
        v = int(value)
    except (TypeError, ValueError):
        return None, f"{name} must be an integer"
    if v < lo or v > hi:
        return None, f"{name} must be between {lo} and {hi}"
    return v, None


def _allowed_float(name, value, lo, hi):
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None, f"{name} must be a number"
    if v < lo or v > hi:
        return None, f"{name} must be between {lo} and {hi}"
    return v, None


def _cat_index(data, field, encode, default=0):
    n = len(encode.get(field, [])) or 1
    return _allowed_int(field, data.get(field, default), 0, max(0, n - 1))

# ─── Feature builders (unchanged) ─────────────────────────────────────────────

def _build_autism_features(data):
    errors = []
    aq_scores = []
    for i in range(1, 11):
        key = f'A{i}_Score'
        v, err = _allowed_int(key, data.get(key, 0), 0, 1)
        if err:
            errors.append(err); v = 0
        aq_scores.append(v)
    if errors:
        return None, errors

    enc = MODELS['autism'].category_encode
    age, err = _allowed_int('age', data.get('age', 25), 1, 120)
    if err:
        return None, [err]

    ethnicity, e1 = _cat_index(data, 'ethnicity', enc)
    contry,    e2 = _cat_index(data, 'contry_of_res', enc)
    relation,  e3 = _cat_index(data, 'relation', enc)
    gender,    e4 = _cat_index(data, 'gender', enc)
    jundice,   e5 = _cat_index(data, 'jundice', enc)
    austim,    e6 = _cat_index(data, 'austim', enc)
    used_app,  e7 = _cat_index(data, 'used_app_before', enc)
    opt_errs = [e for e in (e1, e2, e3, e4, e5, e6, e7) if e]
    if opt_errs:
        return None, opt_errs

    features = {
        'A1_Score': aq_scores[0], 'A2_Score': aq_scores[1], 'A3_Score': aq_scores[2],
        'A4_Score': aq_scores[3], 'A5_Score': aq_scores[4], 'A6_Score': aq_scores[5],
        'A7_Score': aq_scores[6], 'A8_Score': aq_scores[7], 'A9_Score': aq_scores[8],
        'A10_Score': aq_scores[9],
        'age': age, 'gender': gender, 'ethnicity': ethnicity,
        'jundice': jundice, 'austim': austim, 'contry_of_res': contry,
        'used_app_before': used_app, 'result': sum(aq_scores), 'relation': relation,
    }
    return features, None


def _build_adhd_features(data):
    errors = []
    enc = MODELS['adhd'].category_encode

    age, e = _allowed_int('adhd_age', data.get('adhd_age', data.get('age', 12)), 1, 120)
    if e: errors.append(e)
    gender, e = _allowed_int('adhd_gender', data.get('adhd_gender', 1), 1, 2)
    if e: errors.append(e)

    edu, e = _cat_index(data, 'Educational_Level', enc)
    if e: errors.append(e)
    fam, e = _cat_index(data, 'Family_History', enc, default=0)
    if e: errors.append(e)

    sleep,    e = _allowed_float('Sleep_Hours',               data.get('Sleep_Hours', 8),               0, 24)
    if e: errors.append(e)
    activity, e = _allowed_float('Daily_Activity_Hours',      data.get('Daily_Activity_Hours', 6),      0, 24)
    if e: errors.append(e)
    phone,    e = _allowed_float('Daily_Phone_Usage_Hours',   data.get('Daily_Phone_Usage_Hours', 2),   0, 24)
    if e: errors.append(e)
    walk,     e = _allowed_float('Daily_Walking_Running_Hours',data.get('Daily_Walking_Running_Hours', 1),0,24)
    if e: errors.append(e)
    focus,    e = _allowed_float('Focus_Score_Video',         data.get('Focus_Score_Video', 5),         0, 10)
    if e: errors.append(e)
    coffee,   e = _allowed_int('Daily_Coffee_Tea_Consumption',data.get('Daily_Coffee_Tea_Consumption', 0),0,10)
    if e: errors.append(e)
    anxiety_dep, e = _allowed_int('Anxiety_Depression_Levels',data.get('Anxiety_Depression_Levels', 0),0, 3)
    if e: errors.append(e)
    diff_org, e = _allowed_int('Difficulty_Organizing_Tasks', data.get('Difficulty_Organizing_Tasks', 0),0,1)
    if e: errors.append(e)
    learn,    e = _allowed_int('Learning_Difficulties',       data.get('Learning_Difficulties', 0),    0, 1)
    if e: errors.append(e)

    q_vals = {}
    for i in range(1, 10):
        key = f'Q1_{i}'
        v, err = _allowed_int(key, data.get(key, 0), 0, 3)
        if err: errors.append(err); v = 0
        q_vals[key] = v
    for i in range(1, 10):
        key = f'Q2_{i}'
        v, err = _allowed_int(key, data.get(key, 0), 0, 3)
        if err: errors.append(err); v = 0
        q_vals[key] = v

    if errors:
        return None, errors

    features = {
        'Age': age, 'Gender': gender,
        'Educational_Level': edu, 'Family_History': fam,
        'Sleep_Hours': sleep, 'Daily_Activity_Hours': activity,
        **q_vals,
        'Daily_Phone_Usage_Hours': phone,
        'Daily_Walking_Running_Hours': walk,
        'Difficulty_Organizing_Tasks': diff_org,
        'Focus_Score_Video': focus,
        'Daily_Coffee_Tea_Consumption': coffee,
        'Learning_Difficulties': learn,
        'Anxiety_Depression_Levels': anxiety_dep,
    }
    return features, None


def _build_id_features(data):
    errors = []
    aq_scores = []
    for i in range(1, 11):
        key = f'id_A{i}_Score'
        raw = data.get(key, data.get(f'A{i}_Score', 0))
        v, err = _allowed_int(key, raw, 0, 1)
        if err: errors.append(err); v = 0
        aq_scores.append(v)
    if errors:
        return None, errors

    enc = MODELS['id'].category_encode

    def id_field(field, default=0):
        form_key = f'id_{field}'
        val = data.get(form_key, data.get(field, default))
        n = len(enc.get(field, [])) or 1
        return _allowed_int(field, val, 0, max(0, n - 1))

    age, err = _allowed_float('id_age', data.get('id_age', data.get('age', 25)), 1, 120)
    if err:
        return None, [err]

    ethnicity, e1 = id_field('ethnicity')
    contry,    e2 = id_field('contry_of_res')
    relation,  e3 = id_field('relation')
    gender,    e4 = id_field('gender')
    jaundice,  e5 = id_field('jaundice')
    austim,    e6 = id_field('austim')
    used_app,  e7 = id_field('used_app_before')
    opt_errs = [e for e in (e1, e2, e3, e4, e5, e6, e7) if e]
    if opt_errs:
        return None, opt_errs

    features = {
        'A1_Score': aq_scores[0], 'A2_Score': aq_scores[1], 'A3_Score': aq_scores[2],
        'A4_Score': aq_scores[3], 'A5_Score': aq_scores[4], 'A6_Score': aq_scores[5],
        'A7_Score': aq_scores[6], 'A8_Score': aq_scores[7], 'A9_Score': aq_scores[8],
        'A10_Score': aq_scores[9],
        'age': age, 'gender': gender, 'ethnicity': ethnicity,
        'jaundice': jaundice, 'austim': austim, 'contry_of_res': contry,
        'used_app_before': used_app, 'result': float(sum(aq_scores)), 'relation': relation,
    }
    return features, None


def _build_anxiety_features(data):
    errors = []
    enc = MODELS['anxiety'].category_encode

    age, e = _allowed_int('anxiety_age', data.get('anxiety_age', data.get('age', 30)), 1, 120)
    if e: errors.append(e)
    gender, e = _cat_index(data, 'Gender', enc)
    if e: errors.append(e)
    edu,    e = _cat_index(data, 'Education_Level', enc)
    if e: errors.append(e)
    emp,    e = _cat_index(data, 'Employment_Status', enc)
    if e: errors.append(e)

    fields = [
        ('Sleep_Hours',                'anxiety_sleep',               7, 0, 24, float),
        ('Physical_Activity_Hrs',      'Physical_Activity_Hrs',       1, 0, 24, float),
        ('Social_Support_Score',       'Social_Support_Score',        5, 0, 10, int),
        ('Depression_Score',           'Depression_Score',            5, 0, 20, int),
        ('Stress_Level',               'Stress_Level',                5, 0, 10, int),
        ('Family_History_Mental_Illness','Family_History_Mental_Illness',0,0, 1, int),
        ('Chronic_Illnesses',          'Chronic_Illnesses',           0, 0,  1, int),
        ('Therapy',                    'Therapy',                     0, 0,  1, int),
        ('Meditation',                 'Meditation',                  0, 0,  1, int),
        ('Financial_Stress',           'Financial_Stress',            5, 0, 10, int),
        ('Work_Stress',                'Work_Stress',                 5, 0, 10, int),
        ('Self_Esteem_Score',          'Self_Esteem_Score',           5, 0, 10, int),
        ('Life_Satisfaction_Score',    'Life_Satisfaction_Score',     5, 0, 10, int),
        ('Loneliness_Score',           'Loneliness_Score',            5, 0, 10, int),
    ]

    features = {'Age': age, 'Gender': gender, 'Education_Level': edu, 'Employment_Status': emp}
    for fname, key, default, lo, hi, typ in fields:
        raw = data.get(key, data.get(fname, default))
        if typ is float:
            v, err = _allowed_float(fname, raw, lo, hi)
        else:
            v, err = _allowed_int(fname, raw, lo, hi)
        if err: errors.append(err); v = default
        features[fname] = v

    if errors:
        return None, errors
    return features, None


def _linear_explanation(model, X_scaled, feature_names, features, positive_label):
    if not hasattr(model, 'coef_'):
        return None
    coef  = np.asarray(model.coef_).ravel()
    x_s   = np.asarray(X_scaled, dtype=float).ravel()
    if coef.shape != x_s.shape:
        return None
    contrib   = coef * x_s
    intercept = float(np.asarray(model.intercept_).ravel()[0])
    rows = []
    for i, name in enumerate(feature_names):
        c = float(contrib[i])
        rows.append({
            'feature': name,
            'value': features.get(name),
            'contribution': round(c, 4),
            'direction': f'toward_{positive_label}' if c > 0 else (
                'toward_negative_class' if c < 0 else 'neutral'
            ),
        })
    rows.sort(key=lambda r: abs(r['contribution']), reverse=True)
    return {
        'description': 'Linear model contribution (standardized features × coefficient).',
        'intercept': round(intercept, 4),
        'top_features': rows[:8],
    }


def _risk_level(prob_positive):
    if prob_positive < 0.35: return 'Low'
    if prob_positive < 0.65: return 'Medium'
    return 'High'


def _format_prediction(condition_key, cm, features):
    prediction, probability, explanation = cm.predict(features)
    prob_pos = probability[1]
    prob_neg = probability[0]
    return {
        'condition':   cm.label,
        'prediction':  prediction,
        'label':       cm.positive_label if prediction == 1 else cm.negative_label,
        'probability': {'negative': round(prob_neg * 100, 1), 'positive': round(prob_pos * 100, 1)},
        'risk_level':  _risk_level(prob_pos),
        'model_hint':  type(cm.model).__name__,
        'explanation': explanation,
        'features':    features,
    }

# ─── Database helpers ──────────────────────────────────────────────────────────

def get_db():
    if 'db' not in g:
        g.db = sqlite3.connect(DATABASE, detect_types=sqlite3.PARSE_DECLTYPES)
        g.db.row_factory = sqlite3.Row
    return g.db


@app.teardown_appcontext
def close_db(e=None):
    db = g.pop('db', None)
    if db is not None:
        db.close()


def hash_password(p):
    return hashlib.sha256(p.encode()).hexdigest()


def init_db():
    db = sqlite3.connect(DATABASE)
    db.row_factory = sqlite3.Row
    db.executescript("""
    CREATE TABLE IF NOT EXISTS doctors (
        id               INTEGER PRIMARY KEY AUTOINCREMENT,
        name             TEXT NOT NULL,
        email            TEXT UNIQUE NOT NULL,
        password_hash    TEXT NOT NULL,
        specialization   TEXT DEFAULT '',
        department       TEXT DEFAULT '',
        hospital         TEXT DEFAULT '',
        phone            TEXT DEFAULT '',
        created_at       TEXT DEFAULT CURRENT_TIMESTAMP
    );
    CREATE TABLE IF NOT EXISTS clients (
        id               INTEGER PRIMARY KEY AUTOINCREMENT,
        patient_id       TEXT UNIQUE NOT NULL,
        full_name        TEXT NOT NULL,
        gender           TEXT DEFAULT '',
        age              INTEGER DEFAULT 0,
        dob              TEXT DEFAULT '',
        parent_guardian  TEXT DEFAULT '',
        phone            TEXT DEFAULT '',
        email            TEXT DEFAULT '',
        address          TEXT DEFAULT '',
        country          TEXT DEFAULT '',
        city             TEXT DEFAULT '',
        school           TEXT DEFAULT '',
        occupation       TEXT DEFAULT '',
        education        TEXT DEFAULT '',
        emergency_contact TEXT DEFAULT '',
        referral_source  TEXT DEFAULT '',
        hospital         TEXT DEFAULT '',
        department       TEXT DEFAULT '',
        doctor_id        INTEGER,
        case_number      TEXT DEFAULT '',
        reason_for_referral TEXT DEFAULT '',
        clinical_notes   TEXT DEFAULT '',
        previous_diagnosis TEXT DEFAULT '',
        medication       TEXT DEFAULT '',
        created_at       TEXT DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY (doctor_id) REFERENCES doctors(id)
    );
    CREATE TABLE IF NOT EXISTS assessments (
        id               INTEGER PRIMARY KEY AUTOINCREMENT,
        client_id        INTEGER NOT NULL,
        doctor_id        INTEGER,
        condition_type   TEXT NOT NULL,
        result_label     TEXT DEFAULT '',
        risk_level       TEXT DEFAULT '',
        confidence       REAL DEFAULT 0.0,
        prediction       INTEGER DEFAULT 0,
        result_data      TEXT DEFAULT '{}',
        notes            TEXT DEFAULT '',
        created_at       TEXT DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY (client_id) REFERENCES clients(id),
        FOREIGN KEY (doctor_id) REFERENCES doctors(id)
    );
    CREATE TABLE IF NOT EXISTS sessions (
        id               INTEGER PRIMARY KEY AUTOINCREMENT,
        client_id        INTEGER,
        doctor_id        INTEGER,
        session_date     TEXT DEFAULT '',
        session_time     TEXT DEFAULT '',
        duration_minutes INTEGER DEFAULT 60,
        status           TEXT DEFAULT 'scheduled',
        session_type     TEXT DEFAULT '',
        notes            TEXT DEFAULT '',
        created_at       TEXT DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY (client_id) REFERENCES clients(id),
        FOREIGN KEY (doctor_id) REFERENCES doctors(id)
    );
    CREATE TABLE IF NOT EXISTS appointments (
        id               INTEGER PRIMARY KEY AUTOINCREMENT,
        client_id        INTEGER,
        doctor_id        INTEGER,
        appointment_date TEXT DEFAULT '',
        appointment_time TEXT DEFAULT '09:00',
        status           TEXT DEFAULT 'scheduled',
        purpose          TEXT DEFAULT '',
        notes            TEXT DEFAULT '',
        created_at       TEXT DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY (client_id) REFERENCES clients(id),
        FOREIGN KEY (doctor_id) REFERENCES doctors(id)
    );
    """)

    # ── Role-based access migration (idempotent) ──────────────────────────────
    # Adds an access `role` column (admin / doctor / reception) to existing DBs.
    existing_cols = [r[1] for r in db.execute("PRAGMA table_info(doctors)").fetchall()]
    if 'role' not in existing_cols:
        db.execute("ALTER TABLE doctors ADD COLUMN role TEXT DEFAULT 'doctor'")
    if 'status' not in existing_cols:
        db.execute("ALTER TABLE doctors ADD COLUMN status TEXT DEFAULT 'active'")

    # Seed only when empty
    if db.execute('SELECT COUNT(*) FROM doctors').fetchone()[0] == 0:
        doctors = [
            ('Dr. Ahmed Hassan',  'admin@neuroscreen.com',       hash_password('Admin123'),    'Child Psychiatrist',     'Neurodevelopment', 'Nafis Counselling & Therapy Center', '+252-61-1234567', 'admin'),
            ('Dr. Fatima Omar',   'dr.fatima@neuroscreen.com',   hash_password('Doctor123'),   'Clinical Psychologist',  'Psychology',       'Nafis Counselling & Therapy Center', '+252-61-2345678', 'doctor'),
            ('Dr. Sahal Ibrahim', 'dr.sahal@neuroscreen.com',    hash_password('Doctor123'),   'Neurologist',            'Neurology',        'Nafis Counselling & Therapy Center', '+252-61-3456789', 'doctor'),
            ('Amina Yusuf',       'reception@neuroscreen.com',   hash_password('Reception123'),'Receptionist',           'Front Desk',       'Nafis Counselling & Therapy Center', '+252-61-9876543', 'reception'),
        ]
        db.executemany(
            'INSERT OR IGNORE INTO doctors (name,email,password_hash,specialization,department,hospital,phone,role) VALUES (?,?,?,?,?,?,?,?)',
            doctors
        )

    # Backfill / normalise roles for already-seeded databases
    db.execute("UPDATE doctors SET role='admin' WHERE email='admin@neuroscreen.com'")
    db.execute("UPDATE doctors SET role='doctor' WHERE (role IS NULL OR role='') AND email!='reception@neuroscreen.com'")
    if db.execute("SELECT COUNT(*) FROM doctors WHERE role='reception'").fetchone()[0] == 0:
        db.execute(
            'INSERT OR IGNORE INTO doctors (name,email,password_hash,specialization,department,hospital,phone,role) VALUES (?,?,?,?,?,?,?,?)',
            ('Amina Yusuf', 'reception@neuroscreen.com', hash_password('Reception123'),
             'Receptionist', 'Front Desk', 'Nafis Counselling & Therapy Center', '+252-61-9876543', 'reception')
        )

    if db.execute('SELECT COUNT(*) FROM clients').fetchone()[0] == 0:
        clients = [
            ('NS-001','Ali Hassan',     'Male',  8, '2016-03-12','Hodan Hassan',    '+252-61-1111111','ali@example.com',    '21 October Rd',  'Somalia','Mogadishu','Al-Najah Primary', 'Student','Primary', 'Hodan Hassan +252-61-0000001','Pediatrician', 'NeuroScreen Medical Centre','Neurodevelopment',1,'CASE-001','Difficulty focusing in class', 'Child shows signs of hyperactivity and inattention', 'None','None'),
            ('NS-002','Mariam Said',    'Female',7, '2017-06-20','Safia Said',      '+252-61-2222222','mariam@example.com', 'Maka Al-Mukarama','Somalia','Mogadishu','Al-Huda Primary',  'Student','Primary', 'Safia Said +252-61-0000002','School Counselor','NeuroScreen Medical Centre','Neurodevelopment',1,'CASE-002','Communication difficulties and repetitive behaviours','Assessed after teacher referral','None','None'),
            ('NS-003','Omar Abdullah',  'Male', 12, '2012-11-05','Amina Abdullah',  '+252-61-3333333','omar@example.com',   'KM4',            'Somalia','Mogadishu','Peace Secondary',  'Student','Secondary','Amina Abdullah +252-61-0000003','Self-referral','NeuroScreen Medical Centre','Psychology',2,'CASE-003','Anxiety symptoms before examinations','Reports excessive worry and sleep disturbance','None','None'),
            ('NS-004','Fatima Yusuf',   'Female',9, '2015-01-30','Yusuf Ali',       '+252-61-4444444','fatima@example.com', 'Warta Nabadda',  'Somalia','Mogadishu','Iftin Primary',    'Student','Primary', 'Yusuf Ali +252-61-0000004','Teacher','NeuroScreen Medical Centre','Neurodevelopment',1,'CASE-004','Impulsive behaviour and difficulty completing tasks','Unable to sit still in class for extended periods','None','None'),
            ('NS-005','Adam Ibrahim',   'Male', 15, '2009-08-14','Halima Ibrahim',  '+252-61-5555555','adam@example.com',   'Hamarweyne',     'Somalia','Mogadishu','Horseed Secondary', 'Student','Secondary','Halima Ibrahim +252-61-0000005','Pediatrician','NeuroScreen Medical Centre','Neurodevelopment',1,'CASE-005','Possible autism spectrum traits','Social difficulties noted by parents and teachers','None','None'),
            ('NS-006','Safia Mohamed',  'Female',10,'2014-04-22','Ahmed Mohamed',   '+252-61-6666666','safia@example.com',  'Wadajir District','Somalia','Mogadishu','Hope Primary',     'Student','Primary', 'Ahmed Mohamed +252-61-0000006','Developmental Paediatrician','NeuroScreen Medical Centre','Neurodevelopment',1,'CASE-006','Delayed milestones and learning difficulties','Global developmental delay suspected','None','Vitamins'),
            ('NS-007','Hassan Ali',     'Male',  6, '2018-09-03','Faduma Ali',      '+252-61-7777777','hassan@example.com', 'Yaqshid District','Somalia','Mogadishu','Sunrise Nursery',  'Student','Pre-Primary','Faduma Ali +252-61-0000007','Nursery Teacher','NeuroScreen Medical Centre','Neurodevelopment',2,'CASE-007','Multiple developmental concerns','Very hyperactive; also shows limited social interaction','None','None'),
            ('NS-008','Nimo Omar',      'Female',14,'2010-12-18','Khadija Omar',    '+252-61-8888888','nimo@example.com',   'Dharkeynley',    'Somalia','Mogadishu','Daljir Secondary',  'Student','Secondary','Khadija Omar +252-61-0000008','School Counselor','NeuroScreen Medical Centre','Psychology',2,'CASE-008','Generalised anxiety and social withdrawal','Refuses to attend school; significant anxiety symptoms','None','None'),
        ]
        db.executemany(
            '''INSERT OR IGNORE INTO clients
               (patient_id,full_name,gender,age,dob,parent_guardian,phone,email,address,country,city,
                school,occupation,education,emergency_contact,referral_source,hospital,department,
                doctor_id,case_number,reason_for_referral,clinical_notes,previous_diagnosis,medication)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)''',
            clients
        )

    if db.execute('SELECT COUNT(*) FROM assessments').fetchone()[0] == 0:
        seed_results = [
            (1,1,'adhd',   'ADHD Detected',         'High',   85.3, 1, '{"condition":"ADHD","prediction":1,"label":"ADHD Detected","probability":{"negative":14.7,"positive":85.3},"risk_level":"High","model_hint":"RandomForestClassifier"}','2024-01-15 09:30:00'),
            (2,1,'autism', 'ASD Detected',           'High',   79.2, 1, '{"condition":"Autism","prediction":1,"label":"ASD Detected","probability":{"negative":20.8,"positive":79.2},"risk_level":"High","model_hint":"RandomForestClassifier"}','2024-01-20 10:00:00'),
            (3,2,'anxiety','Low Anxiety',             'Low',    22.1, 0, '{"condition":"Anxiety","prediction":0,"label":"Low Anxiety","probability":{"negative":77.9,"positive":22.1},"risk_level":"Low","model_hint":"LogisticRegression"}','2024-01-25 11:30:00'),
            (4,1,'adhd',   'ADHD Detected',           'Medium', 68.0, 1, '{"condition":"ADHD","prediction":1,"label":"ADHD Detected","probability":{"negative":32.0,"positive":68.0},"risk_level":"Medium","model_hint":"RandomForestClassifier"}','2024-02-05 09:00:00'),
            (5,1,'autism', 'No ASD',                  'Low',    18.4, 0, '{"condition":"Autism","prediction":0,"label":"No ASD","probability":{"negative":81.6,"positive":18.4},"risk_level":"Low","model_hint":"RandomForestClassifier"}','2024-02-10 14:00:00'),
            (6,1,'id',     'ID Detected',             'High',   91.5, 1, '{"condition":"Intellectual Disability","prediction":1,"label":"ID Detected","probability":{"negative":8.5,"positive":91.5},"risk_level":"High","model_hint":"RandomForestClassifier"}','2024-02-15 10:30:00'),
            (7,1,'adhd',   'ADHD Detected',           'High',   88.7, 1, '{"condition":"ADHD","prediction":1,"label":"ADHD Detected","probability":{"negative":11.3,"positive":88.7},"risk_level":"High","model_hint":"RandomForestClassifier"}','2024-03-05 09:00:00'),
            (7,1,'autism', 'ASD Detected',            'Medium', 72.0, 1, '{"condition":"Autism","prediction":1,"label":"ASD Detected","probability":{"negative":28.0,"positive":72.0},"risk_level":"Medium","model_hint":"RandomForestClassifier"}','2024-03-05 10:00:00'),
            (8,2,'anxiety','Elevated Anxiety',        'Medium', 65.4, 1, '{"condition":"Anxiety","prediction":1,"label":"Elevated Anxiety","probability":{"negative":34.6,"positive":65.4},"risk_level":"Medium","model_hint":"LogisticRegression"}','2024-03-12 11:00:00'),
            (1,1,'adhd',   'ADHD Detected',           'Medium', 71.2, 1, '{"condition":"ADHD","prediction":1,"label":"ADHD Detected","probability":{"negative":28.8,"positive":71.2},"risk_level":"Medium","model_hint":"RandomForestClassifier"}','2024-07-01 09:30:00'),
        ]
        # Map client_id to actual DB id (clients inserted in order 1-8)
        client_rows = db.execute('SELECT id FROM clients ORDER BY id').fetchall()
        if client_rows:
            id_map = {i+1: row[0] for i, row in enumerate(client_rows)}
            doctor_rows = db.execute('SELECT id FROM doctors ORDER BY id').fetchall()
            doc_id = doctor_rows[0][0] if doctor_rows else 1
            for (cli_idx, doc_idx, ctype, label, risk, conf, pred, rdata, cat) in seed_results:
                actual_cid = id_map.get(cli_idx)
                if actual_cid:
                    db.execute(
                        'INSERT INTO assessments (client_id,doctor_id,condition_type,result_label,risk_level,confidence,prediction,result_data,created_at) VALUES (?,?,?,?,?,?,?,?,?)',
                        (actual_cid, doc_id, ctype, label, risk, conf, pred, rdata, cat)
                    )

    if db.execute('SELECT COUNT(*) FROM sessions').fetchone()[0] == 0:
        client_rows = db.execute('SELECT id FROM clients ORDER BY id').fetchall()
        doctor_rows = db.execute('SELECT id FROM doctors ORDER BY id').fetchall()
        if client_rows and doctor_rows:
            cids = [r[0] for r in client_rows]
            dids = [r[0] for r in doctor_rows]
            sessions_seed = [
                (cids[0], dids[0],'2024-01-15','09:00',90,'completed','Initial Assessment','First assessment session for ADHD screening'),
                (cids[1], dids[0],'2024-01-20','10:00',60,'completed','Initial Assessment','Autism spectrum screening session'),
                (cids[3], dids[1],'2024-02-10','11:00',60,'completed','Follow-up','Follow-up after initial ADHD diagnosis'),
                (cids[6], dids[0],'2024-03-05','09:00',90,'completed','Initial Assessment','Comprehensive screening for multiple conditions'),
                (cids[7], dids[1],'2024-03-12','11:00',60,'completed','Initial Assessment','Anxiety evaluation and counselling'),
            ]
            db.executemany(
                'INSERT INTO sessions (client_id,doctor_id,session_date,session_time,duration_minutes,status,session_type,notes) VALUES (?,?,?,?,?,?,?,?)',
                sessions_seed
            )

    if db.execute('SELECT COUNT(*) FROM appointments').fetchone()[0] == 0:
        client_rows = db.execute('SELECT id FROM clients ORDER BY id').fetchall()
        doctor_rows = db.execute('SELECT id FROM doctors ORDER BY id').fetchall()
        if client_rows and doctor_rows:
            cids = [r[0] for r in client_rows]
            dids = [r[0] for r in doctor_rows]
            appts_seed = [
                (cids[0], dids[0],'2026-07-15','09:00','scheduled','6-Month Follow-up Review','Review ADHD management progress'),
                (cids[2], dids[1],'2026-07-18','10:30','scheduled','Initial Consultation','New anxiety assessment referral'),
                (cids[4], dids[0],'2026-07-20','14:00','scheduled','Re-evaluation','Autism spectrum re-assessment requested by school'),
                (cids[5], dids[2],'2026-07-22','11:00','scheduled','Progress Review','Review intellectual disability support plan'),
                (cids[7], dids[1],'2026-07-25','09:30','scheduled','Therapy Review','Anxiety therapy progress and medication review'),
            ]
            db.executemany(
                'INSERT INTO appointments (client_id,doctor_id,appointment_date,appointment_time,status,purpose,notes) VALUES (?,?,?,?,?,?,?)',
                appts_seed
            )

    db.commit()
    db.close()


# ─── Auth helper ──────────────────────────────────────────────────────────────

def login_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        if 'doctor_id' not in session:
            return redirect(url_for('login'))
        return f(*args, **kwargs)
    return decorated


# Landing page for each access role (reception/doctor can't see the dashboard)
ROLE_HOME = {
    'admin':     'dashboard',
    'doctor':    'members_clients',
    'reception': 'appointments_list',
}


def resolve_access():
    """Return the logged-in user's access role.

    New logins store it in the session. For legacy sessions created before the
    role column existed, derive it from the database (instead of assuming admin)
    and cache it back into the session.
    """
    role = session.get('access')
    if role:
        return role
    did = session.get('doctor_id')
    if did is not None:
        try:
            row = get_db().execute('SELECT role FROM doctors WHERE id = ?', (did,)).fetchone()
            if row and row['role']:
                session['access'] = row['role']
                return row['role']
        except Exception:
            pass
    return 'doctor'


def role_home_redirect():
    return redirect(url_for(ROLE_HOME.get(resolve_access(), 'login')))


def role_required(*roles):
    """Restrict a route to the given access roles. Others are sent to their own home."""
    def decorator(f):
        @wraps(f)
        def decorated(*args, **kwargs):
            if 'doctor_id' not in session:
                return redirect(url_for('login'))
            if resolve_access() not in roles:
                return role_home_redirect()
            return f(*args, **kwargs)
        return decorated
    return decorator


def current_doctor():
    return {
        'id':     session.get('doctor_id'),
        'name':   session.get('doctor_name', 'Doctor'),
        'role':   session.get('doctor_role', ''),
        'access': resolve_access(),
    }


@app.context_processor
def inject_globals():
    return {'now': datetime.now()}

# ─── Auth routes ──────────────────────────────────────────────────────────────

@app.route('/')
def index():
    if 'doctor_id' in session:
        return role_home_redirect()
    return redirect(url_for('login'))


@app.route('/login', methods=['GET', 'POST'])
def login():
    if 'doctor_id' in session:
        return role_home_redirect()
    error = None
    if request.method == 'POST':
        email    = request.form.get('email', '').strip()
        password = request.form.get('password', '')
        db       = get_db()
        doctor   = db.execute('SELECT * FROM doctors WHERE email = ?', (email,)).fetchone()
        if doctor and doctor['password_hash'] == hash_password(password):
            keys = doctor.keys()
            session['doctor_id']   = doctor['id']
            session['doctor_name'] = doctor['name']
            session['doctor_role'] = doctor['specialization']
            session['access']      = (doctor['role'] if 'role' in keys and doctor['role'] else 'admin')
            return role_home_redirect()
        error = 'Invalid email or password. Please try again.'
    return render_template('login.html', error=error)


@app.route('/logout')
def logout():
    session.clear()
    return redirect(url_for('login'))

# ─── Dashboard ────────────────────────────────────────────────────────────────

@app.route('/dashboard')
@role_required('admin')
def dashboard():
    db = get_db()
    stats = dict(
        total_clients    = db.execute('SELECT COUNT(*) FROM clients').fetchone()[0],
        total_assessments= db.execute('SELECT COUNT(*) FROM assessments').fetchone()[0],
        total_doctors    = db.execute('SELECT COUNT(*) FROM doctors').fetchone()[0],
        high_risk        = db.execute("SELECT COUNT(*) FROM assessments WHERE risk_level='High' AND prediction=1").fetchone()[0],
        adhd_positive    = db.execute("SELECT COUNT(*) FROM assessments WHERE condition_type='adhd'    AND prediction=1").fetchone()[0],
        autism_positive  = db.execute("SELECT COUNT(*) FROM assessments WHERE condition_type='autism'  AND prediction=1").fetchone()[0],
        anxiety_positive = db.execute("SELECT COUNT(*) FROM assessments WHERE condition_type='anxiety' AND prediction=1").fetchone()[0],
        id_positive      = db.execute("SELECT COUNT(*) FROM assessments WHERE condition_type='id'      AND prediction=1").fetchone()[0],
        male_clients     = db.execute("SELECT COUNT(*) FROM clients WHERE gender='Male'").fetchone()[0],
        female_clients   = db.execute("SELECT COUNT(*) FROM clients WHERE gender='Female'").fetchone()[0],
        sessions_today   = db.execute("SELECT COUNT(*) FROM sessions WHERE session_date=?", (datetime.now().strftime('%Y-%m-%d'),)).fetchone()[0],
        appointments_upcoming = db.execute("SELECT COUNT(*) FROM appointments WHERE status='scheduled'").fetchone()[0],
    )
    recent_assessments = db.execute('''
        SELECT a.id, a.condition_type, a.result_label, a.risk_level, a.confidence,
               a.prediction, a.created_at, c.full_name, c.age, c.gender, c.patient_id
        FROM assessments a JOIN clients c ON a.client_id = c.id
        ORDER BY a.created_at DESC LIMIT 8
    ''').fetchall()
    upcoming = db.execute('''
        SELECT ap.id, ap.appointment_date, ap.appointment_time, ap.purpose, ap.status,
               c.full_name, c.patient_id, d.name AS doctor_name
        FROM appointments ap
        JOIN clients c ON ap.client_id = c.id
        JOIN doctors d ON ap.doctor_id = d.id
        WHERE ap.status = 'scheduled'
        ORDER BY ap.appointment_date ASC LIMIT 5
    ''').fetchall()
    return render_template('dashboard.html', stats=stats,
                           recent_assessments=recent_assessments,
                           upcoming=upcoming,
                           doctor=current_doctor())

# ─── Members — Clients ────────────────────────────────────────────────────────

@app.route('/members/clients')
@login_required
def members_clients():
    db     = get_db()
    q      = request.args.get('q', '').strip()
    gender = request.args.get('gender', '')
    if q:
        clients = db.execute('''
            SELECT c.*, d.name AS doctor_name,
                   (SELECT COUNT(*) FROM assessments a WHERE a.client_id = c.id) AS assessment_count
            FROM clients c LEFT JOIN doctors d ON c.doctor_id = d.id
            WHERE c.full_name LIKE ? OR c.patient_id LIKE ?
            ORDER BY c.created_at DESC
        ''', (f'%{q}%', f'%{q}%')).fetchall()
    elif gender:
        clients = db.execute('''
            SELECT c.*, d.name AS doctor_name,
                   (SELECT COUNT(*) FROM assessments a WHERE a.client_id = c.id) AS assessment_count
            FROM clients c LEFT JOIN doctors d ON c.doctor_id = d.id
            WHERE c.gender = ?
            ORDER BY c.created_at DESC
        ''', (gender,)).fetchall()
    else:
        clients = db.execute('''
            SELECT c.*, d.name AS doctor_name,
                   (SELECT COUNT(*) FROM assessments a WHERE a.client_id = c.id) AS assessment_count
            FROM clients c LEFT JOIN doctors d ON c.doctor_id = d.id
            ORDER BY c.created_at DESC
        ''').fetchall()
    doctors = db.execute('SELECT id, name FROM doctors ORDER BY name').fetchall()
    return render_template('members.html', clients=clients, doctors=doctors,
                           active_tab='clients', q=q, gender=gender,
                           doctor=current_doctor())


@app.route('/members/clients/new', methods=['GET', 'POST'])
@role_required('admin', 'reception')
def client_new():
    db = get_db()
    if request.method == 'POST':
        f   = request.form
        max_id = db.execute("SELECT patient_id FROM clients ORDER BY id DESC LIMIT 1").fetchone()
        if max_id:
            try:
                num = int(max_id[0].replace('NS-', '')) + 1
            except Exception:
                num = db.execute('SELECT COUNT(*)+1 FROM clients').fetchone()[0]
        else:
            num = 1
        patient_id = f'NS-{num:03d}'
        db.execute('''
            INSERT INTO clients
            (patient_id,full_name,gender,age,dob,parent_guardian,phone,email,address,country,city,
             school,occupation,education,emergency_contact,referral_source,hospital,department,
             doctor_id,case_number,reason_for_referral,clinical_notes,previous_diagnosis,medication)
            VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
        ''', (
            patient_id,
            f.get('full_name',''),
            f.get('gender',''),
            int(f.get('age', 0) or 0),
            f.get('dob',''),
            f.get('parent_guardian',''),
            f.get('phone',''),
            f.get('email',''),
            f.get('address',''),
            f.get('country',''),
            f.get('city',''),
            f.get('school',''),
            f.get('occupation',''),
            f.get('education',''),
            f.get('emergency_contact',''),
            f.get('referral_source',''),
            f.get('hospital',''),
            f.get('department',''),
            f.get('doctor_id') or session.get('doctor_id'),
            f.get('case_number',''),
            f.get('reason_for_referral',''),
            f.get('clinical_notes',''),
            f.get('previous_diagnosis',''),
            f.get('medication',''),
        ))
        db.commit()
        new_client = db.execute('SELECT id FROM clients WHERE patient_id=?', (patient_id,)).fetchone()
        return redirect(url_for('client_detail', client_id=new_client['id']))
    doctors = db.execute('SELECT id, name FROM doctors ORDER BY name').fetchall()
    return render_template('client_new.html', doctors=doctors, doctor=current_doctor())


@app.route('/members/clients/<int:client_id>')
@login_required
def client_detail(client_id):
    db = get_db()
    client = db.execute('''
        SELECT c.*, d.name AS doctor_name
        FROM clients c LEFT JOIN doctors d ON c.doctor_id = d.id
        WHERE c.id = ?
    ''', (client_id,)).fetchone()
    if not client:
        return redirect(url_for('members_clients'))
    assessments = db.execute('''
        SELECT a.*, d.name AS doctor_name
        FROM assessments a LEFT JOIN doctors d ON a.doctor_id = d.id
        WHERE a.client_id = ?
        ORDER BY a.created_at DESC
    ''', (client_id,)).fetchall()
    sessions = db.execute('''
        SELECT s.*, d.name AS doctor_name
        FROM sessions s LEFT JOIN doctors d ON s.doctor_id = d.id
        WHERE s.client_id = ?
        ORDER BY s.session_date DESC
    ''', (client_id,)).fetchall()
    appts = db.execute('''
        SELECT ap.*, d.name AS doctor_name
        FROM appointments ap LEFT JOIN doctors d ON ap.doctor_id = d.id
        WHERE ap.client_id = ?
        ORDER BY ap.appointment_date DESC
    ''', (client_id,)).fetchall()
    return render_template('client_detail.html', client=client,
                           assessments=assessments, sessions=sessions,
                           appointments=appts, doctor=current_doctor())

# ─── Members — Doctors ────────────────────────────────────────────────────────

@app.route('/members/doctors')
@role_required('admin')
def members_doctors():
    db = get_db()
    doctors_list = db.execute('''
        SELECT d.*,
               (SELECT COUNT(*) FROM clients c WHERE c.doctor_id = d.id) AS client_count,
               (SELECT COUNT(*) FROM assessments a WHERE a.doctor_id = d.id) AS assessment_count
        FROM doctors d ORDER BY d.created_at
    ''').fetchall()
    return render_template('members.html', doctors_list=doctors_list,
                           active_tab='doctors', doctor=current_doctor())


@app.route('/members/doctors/new', methods=['POST'])
@role_required('admin')
def doctor_new():
    f  = request.form
    db = get_db()
    role = f.get('role', 'doctor')
    if role not in ('admin', 'doctor', 'reception'):
        role = 'doctor'
    db.execute(
        'INSERT OR IGNORE INTO doctors (name,email,password_hash,specialization,department,hospital,phone,role,status) VALUES (?,?,?,?,?,?,?,?,?)',
        (f.get('name',''), f.get('email',''), hash_password(f.get('password','Doctor123')),
         f.get('specialization',''), f.get('department',''), f.get('hospital',''), f.get('phone',''),
         role, f.get('status', 'active'))
    )
    db.commit()
    return redirect(url_for('members_doctors'))


@app.route('/members/doctors/<int:doc_id>')
@role_required('admin')
def doctor_detail(doc_id):
    db = get_db()
    member = db.execute('''
        SELECT d.*,
               (SELECT COUNT(*) FROM clients c WHERE c.doctor_id = d.id) AS client_count,
               (SELECT COUNT(*) FROM assessments a WHERE a.doctor_id = d.id) AS assessment_count
        FROM doctors d WHERE d.id = ?
    ''', (doc_id,)).fetchone()
    if not member:
        return redirect(url_for('members_doctors'))
    return render_template('profile.html', member=member, mode='admin',
                           doctor=current_doctor())


@app.route('/members/doctors/<int:doc_id>/update', methods=['POST'])
@role_required('admin')
def doctor_update(doc_id):
    f  = request.form
    db = get_db()
    role = f.get('role', 'doctor')
    if role not in ('admin', 'doctor', 'reception'):
        role = 'doctor'
    db.execute(
        '''UPDATE doctors SET name=?, email=?, specialization=?, department=?,
               hospital=?, phone=?, role=?, status=? WHERE id=?''',
        (f.get('name',''), f.get('email',''), f.get('specialization',''),
         f.get('department',''), f.get('hospital',''), f.get('phone',''),
         role, f.get('status', 'active'), doc_id)
    )
    new_pw = f.get('new_password', '').strip()
    if new_pw:
        db.execute('UPDATE doctors SET password_hash=? WHERE id=?',
                   (hash_password(new_pw), doc_id))
    db.commit()
    return redirect(url_for('doctor_detail', doc_id=doc_id))


@app.route('/members/doctors/<int:doc_id>/delete', methods=['POST'])
@role_required('admin')
def doctor_delete(doc_id):
    # Never allow an admin to delete their own account while logged in
    if doc_id != session.get('doctor_id'):
        db = get_db()
        db.execute('DELETE FROM doctors WHERE id = ? AND role != ?', (doc_id, 'admin'))
        db.commit()
    return redirect(url_for('members_doctors'))


# ─── Profile (self-service) ───────────────────────────────────────────────────

@app.route('/profile', methods=['GET', 'POST'])
@login_required
def profile():
    db  = get_db()
    did = session.get('doctor_id')
    if request.method == 'POST':
        f = request.form
        db.execute(
            'UPDATE doctors SET name=?, email=?, specialization=?, department=?, phone=? WHERE id=?',
            (f.get('name',''), f.get('email',''), f.get('specialization',''),
             f.get('department',''), f.get('phone',''), did)
        )
        new_pw = f.get('new_password', '').strip()
        if new_pw:
            db.execute('UPDATE doctors SET password_hash=? WHERE id=?',
                       (hash_password(new_pw), did))
        db.commit()
        session['doctor_name'] = f.get('name', session.get('doctor_name'))
        session['doctor_role'] = f.get('specialization', session.get('doctor_role'))
        return redirect(url_for('profile'))
    member = db.execute('''
        SELECT d.*,
               (SELECT COUNT(*) FROM clients c WHERE c.doctor_id = d.id) AS client_count,
               (SELECT COUNT(*) FROM assessments a WHERE a.doctor_id = d.id) AS assessment_count
        FROM doctors d WHERE d.id = ?
    ''', (did,)).fetchone()
    return render_template('profile.html', member=member, mode='self',
                           doctor=current_doctor())

# ─── Assessment ───────────────────────────────────────────────────────────────

@app.route('/assessment/new/<int:client_id>')
@role_required('admin', 'doctor')
def assessment_new(client_id):
    db     = get_db()
    client = db.execute('SELECT * FROM clients WHERE id=?', (client_id,)).fetchone()
    if not client:
        return redirect(url_for('members_clients'))
    model_info = {k: {'loaded': v.loaded, 'label': v.label} for k, v in MODELS.items()}
    # Load accuracy from evaluation_metrics.json for each condition
    accuracy = {}
    for key in ('autism','adhd','anxiety','id'):
        path = f'results/{key}/evaluation_metrics.json'
        if os.path.isfile(path):
            with open(path) as fh:
                m = json.load(fh)
                accuracy[key] = round(m.get('accuracy', 0) * 100, 1)
        else:
            accuracy[key] = None
    return render_template('assessment_select.html', client=client,
                           model_info=model_info, accuracy=accuracy,
                           doctor=current_doctor())


@app.route('/assessment/workspace/<int:client_id>/<condition>')
@role_required('admin', 'doctor')
def assessment_workspace(client_id, condition):
    valid = {'autism', 'adhd', 'anxiety', 'id', 'all'}
    if condition not in valid:
        return redirect(url_for('assessment_new', client_id=client_id))
    db     = get_db()
    client = db.execute('SELECT * FROM clients WHERE id=?', (client_id,)).fetchone()
    if not client:
        return redirect(url_for('members_clients'))
    return render_template('assessment_workspace.html',
        client=client, condition=condition,
        aq_questions=AQ_QUESTIONS,
        adhd_questions=ADHD_QUESTIONS_TEXT,
        adhd_categories=ADHD_Q_CATEGORIES,
        category_encode=MODELS['autism'].category_encode,
        adhd_encode=MODELS['adhd'].category_encode,
        anxiety_encode=MODELS['anxiety'].category_encode,
        id_encode=MODELS['id'].category_encode,
        models_loaded={k: v.loaded for k, v in MODELS.items()},
        doctor=current_doctor(),
    )


@app.route('/api/assess/<int:client_id>', methods=['POST'])
@role_required('admin', 'doctor')
def api_assess(client_id):
    db   = get_db()
    data = request.get_json(silent=True) or {}
    condition = data.get('condition', 'autism')

    builders = {
        'autism':  _build_autism_features,
        'adhd':    _build_adhd_features,
        'anxiety': _build_anxiety_features,
        'id':      _build_id_features,
    }

    conditions_to_run = list(builders.keys()) if condition == 'all' else [condition]
    saved_ids = []
    results   = {}

    for cond in conditions_to_run:
        cm = MODELS[cond]
        if not cm.loaded:
            results[cond] = {'error': f'{cm.label} model not loaded'}
            continue
        features, err = builders[cond](data)
        if err:
            results[cond] = {'error': err}
            continue
        r = _format_prediction(cond, cm, features)
        result_label = r['label']
        risk_level   = r['risk_level']
        confidence   = r['probability']['positive']
        prediction   = r['prediction']
        result_data  = json.dumps(r, default=str)
        cur = db.execute(
            '''INSERT INTO assessments
               (client_id,doctor_id,condition_type,result_label,risk_level,confidence,prediction,result_data)
               VALUES (?,?,?,?,?,?,?,?)''',
            (client_id, session.get('doctor_id'), cond,
             result_label, risk_level, confidence, prediction, result_data)
        )
        db.commit()
        saved_ids.append(cur.lastrowid)
        results[cond] = {**r, 'assessment_id': cur.lastrowid}

    if not saved_ids:
        return jsonify({'error': 'No predictions saved', 'details': results}), 503

    primary_id = saved_ids[0]
    return jsonify({
        'assessment_ids': saved_ids,
        'primary_id':     primary_id,
        'results':        results,
        'redirect':       url_for('report_detail', assessment_id=primary_id),
    })

# ─── Reports ──────────────────────────────────────────────────────────────────

@app.route('/reports')
@role_required('admin', 'doctor')
def reports():
    db         = get_db()
    condition  = request.args.get('condition', '')
    risk       = request.args.get('risk', '')
    rows = db.execute('''
        SELECT a.*, c.full_name, c.patient_id, c.age, c.gender, d.name AS doctor_name
        FROM assessments a
        JOIN clients c ON a.client_id = c.id
        LEFT JOIN doctors d ON a.doctor_id = d.id
        ORDER BY a.created_at DESC
    ''').fetchall()
    if condition:
        rows = [r for r in rows if r['condition_type'] == condition]
    if risk:
        rows = [r for r in rows if r['risk_level'] == risk]
    return render_template('reports.html', rows=rows,
                           condition=condition, risk=risk,
                           doctor=current_doctor())


@app.route('/reports/<int:assessment_id>')
@role_required('admin', 'doctor')
def report_detail(assessment_id):
    db = get_db()
    row = db.execute('''
        SELECT a.*, c.full_name, c.patient_id, c.age, c.gender,
               c.dob, c.country, c.case_number, c.reason_for_referral,
               c.previous_diagnosis, c.medication,
               d.name AS doctor_name, d.specialization, d.department, d.hospital
        FROM assessments a
        JOIN clients c ON a.client_id = c.id
        LEFT JOIN doctors d ON a.doctor_id = d.id
        WHERE a.id = ?
    ''', (assessment_id,)).fetchone()
    if not row:
        return redirect(url_for('reports'))
    try:
        result_data = json.loads(row['result_data'])
    except Exception:
        result_data = {}
    client_id = row['client_id'] if 'client_id' in row.keys() else None
    other_assessments = []
    if client_id:
        other_assessments = db.execute('''
            SELECT id, condition_type, result_label, risk_level, created_at
            FROM assessments WHERE client_id=? AND id != ?
            ORDER BY created_at DESC LIMIT 5
        ''', (client_id, assessment_id)).fetchall()
    return render_template('assessment_result.html', row=row,
                           result_data=result_data,
                           other_assessments=other_assessments,
                           doctor=current_doctor())

# ─── Sessions ────────────────────────────────────────────────────────────────

@app.route('/sessions')
@role_required('admin', 'reception')
def sessions_list():
    db     = get_db()
    status = request.args.get('status', '')
    if status:
        rows = db.execute('''
            SELECT s.*, c.full_name, c.patient_id, d.name AS doctor_name
            FROM sessions s JOIN clients c ON s.client_id=c.id
            LEFT JOIN doctors d ON s.doctor_id=d.id
            WHERE s.status=? ORDER BY s.session_date DESC
        ''', (status,)).fetchall()
    else:
        rows = db.execute('''
            SELECT s.*, c.full_name, c.patient_id, d.name AS doctor_name
            FROM sessions s JOIN clients c ON s.client_id=c.id
            LEFT JOIN doctors d ON s.doctor_id=d.id
            ORDER BY s.session_date DESC
        ''').fetchall()
    clients = db.execute('SELECT id, full_name, patient_id FROM clients ORDER BY full_name').fetchall()
    doctors = db.execute('SELECT id, name FROM doctors ORDER BY name').fetchall()
    return render_template('sessions.html', rows=rows, clients=clients,
                           doctors=doctors, status=status,
                           doctor=current_doctor())


@app.route('/sessions/new', methods=['POST'])
@role_required('admin', 'reception')
def session_new():
    f  = request.form
    db = get_db()
    db.execute(
        'INSERT INTO sessions (client_id,doctor_id,session_date,session_time,duration_minutes,status,session_type,notes) VALUES (?,?,?,?,?,?,?,?)',
        (f.get('client_id'), f.get('doctor_id') or session.get('doctor_id'),
         f.get('session_date',''), f.get('session_time','09:00'),
         int(f.get('duration_minutes', 60) or 60),
         f.get('status','scheduled'), f.get('session_type',''), f.get('notes',''))
    )
    db.commit()
    return redirect(url_for('sessions_list'))


@app.route('/sessions/<int:session_id>/update', methods=['POST'])
@role_required('admin', 'reception')
def session_update(session_id):
    db     = get_db()
    status = request.form.get('status','completed')
    db.execute('UPDATE sessions SET status=? WHERE id=?', (status, session_id))
    db.commit()
    return redirect(url_for('sessions_list'))

# ─── Appointments ─────────────────────────────────────────────────────────────

@app.route('/appointments')
@role_required('admin', 'reception')
def appointments_list():
    db     = get_db()
    status = request.args.get('status', '')
    if status:
        rows = db.execute('''
            SELECT ap.*, c.full_name, c.patient_id, d.name AS doctor_name
            FROM appointments ap JOIN clients c ON ap.client_id=c.id
            LEFT JOIN doctors d ON ap.doctor_id=d.id
            WHERE ap.status=? ORDER BY ap.appointment_date ASC
        ''', (status,)).fetchall()
    else:
        rows = db.execute('''
            SELECT ap.*, c.full_name, c.patient_id, d.name AS doctor_name
            FROM appointments ap JOIN clients c ON ap.client_id=c.id
            LEFT JOIN doctors d ON ap.doctor_id=d.id
            ORDER BY ap.appointment_date ASC
        ''').fetchall()
    clients = db.execute('SELECT id, full_name, patient_id FROM clients ORDER BY full_name').fetchall()
    doctors = db.execute('SELECT id, name FROM doctors ORDER BY name').fetchall()
    return render_template('appointments.html', rows=rows, clients=clients,
                           doctors=doctors, status=status,
                           doctor=current_doctor())


@app.route('/appointments/new', methods=['POST'])
@role_required('admin', 'reception')
def appointment_new():
    f  = request.form
    db = get_db()
    db.execute(
        'INSERT INTO appointments (client_id,doctor_id,appointment_date,appointment_time,status,purpose,notes) VALUES (?,?,?,?,?,?,?)',
        (f.get('client_id'), f.get('doctor_id') or session.get('doctor_id'),
         f.get('appointment_date',''), f.get('appointment_time','09:00'),
         f.get('status','scheduled'), f.get('purpose',''), f.get('notes',''))
    )
    db.commit()
    return redirect(url_for('appointments_list'))


@app.route('/appointments/<int:appt_id>/update', methods=['POST'])
@role_required('admin', 'reception')
def appointment_update(appt_id):
    db     = get_db()
    status = request.form.get('status','confirmed')
    db.execute('UPDATE appointments SET status=? WHERE id=?', (status, appt_id))
    db.commit()
    return redirect(url_for('appointments_list'))

# ─── Existing ML API routes (unchanged) ───────────────────────────────────────

@app.route('/api/health')
def health():
    loaded  = {k: v.loaded for k, v in MODELS.items()}
    all_ok  = all(loaded.values())
    return jsonify({
        'status': 'ok' if all_ok else 'degraded',
        'models': loaded,
        'time_utc': datetime.now(timezone.utc).isoformat(),
    })


@app.route('/predict/all', methods=['POST'])
def predict_all():
    data = request.get_json(silent=True) or {}
    results = {}
    errors  = {}
    builders = {
        'autism':  _build_autism_features,
        'adhd':    _build_adhd_features,
        'anxiety': _build_anxiety_features,
        'id':      _build_id_features,
    }
    for key, builder in builders.items():
        cm = MODELS[key]
        if not cm.loaded:
            errors[key] = f'{cm.label} model not trained.'
            continue
        features, err = builder(data)
        if err:
            errors[key] = err
            continue
        results[key] = _format_prediction(key, cm, features)
    if not results:
        return jsonify({'error': 'No predictions available', 'details': errors}), 503
    summary = {
        'total_screened': len(results),
        'flags':     [r['condition'] for r in results.values() if r['prediction'] == 1],
        'high_risk': [r['condition'] for r in results.values() if r['risk_level'] == 'High'],
    }
    return jsonify({'predictions': results, 'summary': summary, 'errors': errors})


@app.route('/predict', methods=['POST'])
def predict():
    if not MODELS['autism'].loaded:
        return jsonify({'error': 'Autism model not trained. Run train_model.py first.'}), 503
    data = request.get_json(silent=True) or {}
    features, err = _build_autism_features(data)
    if err:
        return jsonify({'error': 'validation failed', 'details': err}), 400
    result = _format_prediction('autism', MODELS['autism'], features)
    out = {
        'prediction': result['prediction'],
        'label':      'ASD Detected' if result['prediction'] == 1 else 'No ASD Detected',
        'probability':{'no_asd': result['probability']['negative'], 'asd': result['probability']['positive']},
        'risk_level': result['risk_level'],
        'aq_sum':     features.get('result'),
        'features':   features,
        'explanation':result['explanation'],
        'model_hint': result['model_hint'],
    }
    return jsonify(out)


def _load_condition_metrics():
    conditions = {
        'autism':  'Autism (ASD)',
        'adhd':    'ADHD',
        'anxiety': 'Anxiety',
        'id':      'Intellectual Disability (ID)',
    }
    rows = []
    for key, label in conditions.items():
        path      = f'results/{key}/evaluation_metrics.json'
        prep_path = f'results/{key}/preprocessing_report.json'
        row = {'key': key, 'label': label, 'loaded': False}
        if os.path.isfile(path):
            with open(path, encoding='utf-8') as f:
                m = json.load(f)
            row.update({
                'loaded':           True,
                'best_model':       m.get('best_model', '-'),
                'accuracy':         m.get('accuracy', 0),
                'precision':        m.get('precision', 0),
                'recall':           m.get('recall', 0),
                'f1':               m.get('f1', 0),
                'roc_auc':          m.get('roc_auc', 0),
                'confusion_matrix': m.get('confusion_matrix', {}),
                'cm_plot':  f'/plots/{key}/confusion_matrix.png',
                'roc_plot': f'/plots/{key}/roc_curve.png',
            })
        if os.path.isfile(prep_path):
            with open(prep_path, encoding='utf-8') as f:
                row['preprocessing'] = json.load(f)
        rows.append(row)
    return rows


@app.route('/metrics')
@role_required('admin', 'doctor')
def metrics_page():
    comparison_exists = os.path.isfile('results/condition_comparison.csv')
    return render_template(
        'metrics.html',
        metrics_rows=_load_condition_metrics(),
        comparison_exists=comparison_exists,
        comparison_plot='/plots/condition_comparison.png' if os.path.isfile('plots/condition_comparison.png') else None,
    )


@app.route('/plots/<path:filename>')
def serve_plot(filename):
    from flask import send_from_directory
    return send_from_directory('plots', filename)


@app.route('/api/metrics')
def api_metrics():
    return jsonify({
        'conditions':    _load_condition_metrics(),
        'comparison_csv':'results/condition_comparison.csv' if os.path.isfile('results/condition_comparison.csv') else None,
    })


@app.route('/model-info')
def model_info():
    info = {}
    for key, cm in MODELS.items():
        if not cm.loaded:
            info[key] = {'error': 'not loaded', 'path': cm.model_dir}
            continue
        info[key] = {
            'model_type':                type(cm.model).__name__,
            'n_features':                len(cm.feature_names),
            'features':                  cm.feature_names,
            'supports_linear_explanation':hasattr(cm.model, 'coef_'),
            'category_lookup_loaded':    bool(cm.category_encode),
        }
    return jsonify(info)


def _build_pdf_report(data):
    from fpdf import FPDF
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    pdf.set_font('Helvetica', 'B', 18)
    pdf.cell(0, 12, 'NeuroScreen Combined Screening Report', ln=True)
    pdf.set_font('Helvetica', '', 10)
    pdf.set_text_color(90, 90, 90)
    pdf.cell(0, 8, f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", ln=True)
    pdf.ln(4)
    summary = data.get('summary', {})
    pdf.set_text_color(0, 0, 0)
    pdf.set_font('Helvetica', 'B', 12)
    pdf.cell(0, 8, 'Summary', ln=True)
    pdf.set_font('Helvetica', '', 11)
    flags     = summary.get('flags') or []
    high_risk = summary.get('high_risk') or []
    for line in [
        f"Conditions screened: {summary.get('total_screened', 0)}",
        'Positive indicators: ' + (', '.join(flags) if flags else 'None'),
        'High risk: ' + (', '.join(high_risk) if high_risk else 'None'),
    ]:
        pdf.set_x(pdf.l_margin)
        pdf.multi_cell(0, 7, line)
    pdf.ln(4)
    preds = data.get('predictions', {})
    order = ['autism', 'adhd', 'anxiety', 'id']
    condition_titles = {
        'autism': 'Autism Spectrum Disorder (ASD)', 'adhd': 'ADHD',
        'anxiety': 'Anxiety', 'id': 'Intellectual Disability (ID)',
    }
    pdf.set_font('Helvetica', 'B', 12)
    pdf.cell(0, 8, 'Detailed Results', ln=True)
    pdf.ln(2)
    pdf.set_font('Helvetica', '', 10)
    for key in order:
        if key not in preds:
            continue
        r    = preds[key]
        prob = r.get('probability', {})
        line = (f"- {condition_titles.get(key, key)}: {r.get('label', '-')}; "
                f"Risk={r.get('risk_level', '-')}; "
                f"Positive={prob.get('positive', '-')}%")
        pdf.set_x(pdf.l_margin)
        pdf.multi_cell(0, 6, line)
    pdf.ln(8)
    pdf.set_font('Helvetica', 'I', 9)
    pdf.set_text_color(100, 100, 100)
    pdf.set_x(pdf.l_margin)
    pdf.multi_cell(0, 5,
        'Disclaimer: This report supports screening only. It is not a medical device '
        'and does not replace professional diagnosis.')
    out = pdf.output(dest='S')
    if isinstance(out, (bytes, bytearray)):
        return bytes(out)
    if isinstance(out, str):
        return out.encode('latin-1')
    raise TypeError('Unexpected PDF output type')


@app.route('/export/pdf', methods=['POST'])
def export_pdf():
    data = request.get_json(silent=True) or {}
    if not data.get('predictions'):
        return jsonify({'error': 'No prediction data to export.'}), 400
    try:
        pdf_bytes = _build_pdf_report(data)
    except Exception as exc:
        return jsonify({'error': f'PDF generation failed: {exc}'}), 500
    return Response(
        pdf_bytes, mimetype='application/pdf',
        headers={'Content-Disposition': 'attachment; filename=neuroscreen_report.pdf'},
    )


# ─── Startup ──────────────────────────────────────────────────────────────────

init_db()

if __name__ == '__main__':
    port = int(os.environ.get('PORT', '5001'))
    app.run(debug=True, host='127.0.0.1', port=port)
