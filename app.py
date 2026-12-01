# Respiratory Care Triage
# A small Streamlit project that classifies a patient as Normal / Warning / Emergency
# from 5 vital signs, using a KNN model that we trained before (knn_model.pkl).

import sqlite3
import hashlib
from datetime import datetime

import joblib
import pandas as pd
import streamlit as st

from recommendations import RECOMMENDATIONS

st.set_page_config(page_title="Respiratory Triage", page_icon="🫁", layout="wide")

# ---------- small style for the result boxes ----------
st.markdown("""
<style>
.result-box { padding: 18px; border-radius: 10px; text-align: center;
              font-size: 28px; font-weight: bold; color: white; margin: 10px 0; }
.normal    { background-color: #16a34a; }
.warning   { background-color: #d97706; }
.emergency { background-color: #dc2626; }
</style>
""", unsafe_allow_html=True)

# ---------- load the model and the scaler ----------
model = joblib.load("knn_model.pkl")
scaler = joblib.load("scaler.pkl")

# ---------- connect to the database ----------
conn = sqlite3.connect("app.db", check_same_thread=False)
conn.execute("CREATE TABLE IF NOT EXISTS users (email TEXT PRIMARY KEY, password TEXT)")
conn.execute("""CREATE TABLE IF NOT EXISTS records (
    id INTEGER PRIMARY KEY AUTOINCREMENT, time TEXT, user TEXT, patient TEXT,
    spo2 REAL, resp_rate REAL, heart_rate REAL, systolic_bp REAL, temp REAL, result TEXT)""")
conn.commit()


def hash_pw(pw):
    # we do not store the real password, only its hash
    return hashlib.sha256(pw.encode()).hexdigest()


# ---------- login / sign up ----------
if "user" not in st.session_state:
    st.session_state.user = None

if st.session_state.user is None:
    st.title("🫁 Respiratory Care Triage")
    tab1, tab2 = st.tabs(["Log in", "Sign up"])

    with tab1:
        email = st.text_input("Email", key="le")
        pw = st.text_input("Password", type="password", key="lp")
        if st.button("Log in"):
            row = conn.execute("SELECT password FROM users WHERE email=?", (email,)).fetchone()
            if row and row[0] == hash_pw(pw):
                st.session_state.user = email
                st.rerun()
            else:
                st.error("Wrong email or password")

    with tab2:
        email2 = st.text_input("Email", key="se")
        pw2 = st.text_input("Password", type="password", key="sp")
        if st.button("Create account"):
            try:
                conn.execute("INSERT INTO users VALUES (?, ?)", (email2, hash_pw(pw2)))
                conn.commit()
                st.success("Account created. Now log in.")
            except sqlite3.IntegrityError:
                st.error("This email already exists")
    st.stop()

# ---------- sidebar ----------
st.sidebar.write("Logged in as:", st.session_state.user)
if st.sidebar.button("Log out"):
    st.session_state.user = None
    st.rerun()

st.title("🫁 Respiratory Care Triage")
st.warning("Educational project with synthetic data. Not a substitute for clinical judgment.")

page = st.radio("Page", ["New patient", "Shared log"], horizontal=True)

# ---------- page 1: new patient ----------
if page == "New patient":
    patient = st.text_input("Patient code (fake ID only, no real names)")

    c1, c2, c3 = st.columns(3)
    spo2 = c1.number_input("SpO2 (%)", 50.0, 100.0, 96.0)
    rr = c2.number_input("Respiratory rate (/min)", 0.0, 60.0, 16.0)
    hr = c3.number_input("Heart rate (/min)", 20.0, 220.0, 80.0)
    sbp = c1.number_input("Systolic BP (mmHg)", 40.0, 260.0, 120.0)
    temp = c2.number_input("Temperature (C)", 30.0, 43.0, 37.0)

    if st.button("Classify"):
        # put the values in a table, scale them, then ask the model
        x = pd.DataFrame([{"spo2": spo2, "resp_rate": rr, "heart_rate": hr,
                           "systolic_bp": sbp, "temp": temp}])
        result = model.predict(scaler.transform(x))[0]

        if result == "Emergency":
            st.markdown('<div class="result-box emergency">🔴 EMERGENCY</div>', unsafe_allow_html=True)
        elif result == "Warning":
            st.markdown('<div class="result-box warning">🟡 WARNING</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="result-box normal">🟢 NORMAL</div>', unsafe_allow_html=True)

        # show the recommendations for this result
        rec = RECOMMENDATIONS[result]
        col_a, col_b = st.columns(2)
        with col_a:
            st.subheader("Actions")
            for item in rec["actions"]:
                st.write("- " + item)
            st.subheader("Nutrition")
            for item in rec["nutrition"]:
                st.write("- " + item)
        with col_b:
            st.subheader("Treatment")
            for item in rec["treatment"]:
                st.write("- " + item)
            st.subheader("Devices")
            for item in rec["devices"]:
                st.write("- " + item)

        # save this case in the database
        conn.execute(
            "INSERT INTO records (time,user,patient,spo2,resp_rate,heart_rate,systolic_bp,temp,result) "
            "VALUES (?,?,?,?,?,?,?,?,?)",
            (datetime.now().strftime("%Y-%m-%d %H:%M"), st.session_state.user,
             patient, spo2, rr, hr, sbp, temp, result))
        conn.commit()
        st.info("Saved to the shared log.")

# ---------- page 2: shared log ----------
else:
    st.subheader("Shared log (all staff)")
    log = pd.read_sql_query("SELECT * FROM records ORDER BY id DESC", conn)
    st.dataframe(log, use_container_width=True)
