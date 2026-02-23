import streamlit as st
import cv2
import numpy as np
import os
import time
from datetime import datetime, timedelta
from notifier import send_alert
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from ultralytics import YOLO
import threading
import psutil

# --- Page Config ---
st.set_page_config(
    page_title="Guard Up | Intelligence HUD",
    layout="wide",
    page_icon="🛡️",
    initial_sidebar_state="expanded"
)

# --- Session State Initializing ---
if 'threat_events' not in st.session_state: st.session_state.threat_events = []
if 'object_gallery' not in st.session_state: st.session_state.object_gallery = []
if 'activity_data' not in st.session_state: 
    now = datetime.now()
    data = [{"Time": now - timedelta(minutes=100-i), "ThreatLevel": 0, "Type": "Personnel", "Zone": "Main Gate", "Objects": "none"} for i in range(100)]
    st.session_state.activity_data = pd.DataFrame(data)
if 'stream' not in st.session_state: st.session_state.stream = None
if 'lt' not in st.session_state: st.session_state.lt = time.time()

# --- Directories ---
os.makedirs("data/proof", exist_ok=True)
os.makedirs("data/objects", exist_ok=True)

# --- Threaded Video Capture ---
class VideoStream:
    def __init__(self, src=0):
        self.cap = cv2.VideoCapture(src)
        self.ret, self.frame = self.cap.read()
        self.stopped = False

    def start(self):
        threading.Thread(target=self.update, args=(), daemon=True).start()
        return self

    def update(self):
        while True:
            if self.stopped:
                self.cap.release()
                return
            self.ret, self.frame = self.cap.read()

    def read(self):
        return self.ret, self.frame

    def stop(self):
        self.stopped = True

# --- Premium Guard Up Styles ---
st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@400;700&family=Inter:wght@300;400;600&display=swap');
    :root {
        --navy-deep: #0f172a;
        --navy-card: #1e293b;
        --accent-cyan: #38bdf8;
        --text-dim: #94a3b8;
    }
    .stApp { background-color: var(--navy-deep); color: #f8fafc; font-family: 'Inter', sans-serif; }
    [data-testid="stSidebar"] { background-color: #020617 !important; border-right: 1px solid #334155; }
    .stMetric { background: var(--navy-card); padding: 20px; border-radius: 12px; border: 1px solid #334155; }
    h1, h2, h3 { font-family: 'Orbitron', sans-serif !important; color: var(--accent-cyan); letter-spacing: 1px; }
    </style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_yolo():
    return YOLO(os.path.join(os.path.dirname(__file__), 'yolov8n.pt'))

def check_handheld(person_box, obj_box):
    px1, py1, px2, py2 = person_box
    ox_mid = (obj_box[0] + obj_box[2]) / 2
    oy_mid = (obj_box[1] + obj_box[3]) / 2
    return px1 < ox_mid < px2 and py1 < oy_mid < py2

def main():
    st.sidebar.markdown(f"<h1 style='text-align: center;'>🛡️ GUARD UP</h1>", unsafe_allow_html=True)
    MENU = st.sidebar.radio("COMPARTMENT", ["💻 DASHBOARD", "🔍 OBJECT GALLERY", "🔴 LIVE LINK", "⚙️ SYSTEM"])
    
    with st.sidebar.expander("AI CORE CONFIG"):
        cam_src = st.selectbox("Source", ["IP Camera", "Webcam"])
        cam_url = st.text_input("URL", "http://192.0.0.4:8080/video") if cam_src == "IP Camera" else 0
        if st.button("ACTIVATE SURVEILLANCE", type="primary"):
            if st.session_state.stream: st.session_state.stream.stop()
            st.session_state.stream = VideoStream(cam_url).start()
            st.toast("EYES ON TARGET", icon="👁️")

    model = load_yolo()
    
    # --- Background Intelligence ---
    if st.session_state.stream:
        ret, frame = st.session_state.stream.read()
        if ret:
            proc_frame = cv2.resize(frame, (0,0), fx=0.4, fy=0.4)
            results = model(proc_frame, conf=0.4, verbose=False)[0]
            
            people = []
            objects = []
            for box in results.boxes:
                coords = box.xyxy[0].tolist()
                name = model.names[int(box.cls[0])]
                if name == "person": people.append(coords)
                else: objects.append((name, coords))
            
            found_handheld = []
            for p_box in people:
                for o_name, o_box in objects:
                    if check_handheld(p_box, o_box): found_handheld.append(o_name)
            
            if results.boxes:
                new_row = {
                    "Time": datetime.now(),
                    "ThreatLevel": 3 if any(h in ["knife", "scissors", "gun"] for h in found_handheld) else (1 if people else 0),
                    "Type": "Personnel" if people else "Environmental",
                    "Zone": "Restricted Sector",
                    "Objects": ", ".join([o[0] for o in objects])
                }
                st.session_state.activity_data = pd.concat([st.session_state.activity_data, pd.DataFrame([new_row])], ignore_index=True)
                
                if len(objects) > 0 and np.random.random() > 0.98: # Lower sample rate for stable load
                    obj_name, obj_box = objects[0]
                    x1, y1, x2, y2 = [int(c / 0.4) for c in obj_box]
                    crop = frame[max(0, y1):y2, max(0, x1):x2]
                    if crop.size > 0:
                        p = f"data/objects/{obj_name}_{int(time.time())}.jpg"
                        cv2.imwrite(p, crop)
                        st.session_state.object_gallery.insert(0, {"name": obj_name.upper(), "path": p, "handheld": obj_name in found_handheld})

    # --- UI RENDERING ---
    if MENU == "💻 DASHBOARD":
        st.markdown("## SECURITY DASHBOARD")
        
        row1 = st.columns(4)
        row1[0].metric("ACTIVE ALERTS", f"{len(st.session_state.activity_data[st.session_state.activity_data['ThreatLevel'] > 1])}")
        row1[1].metric("SYSTEM HEALTH", "98%")
        row1[2].metric("PERSONNEL", f"{len([o for o in st.session_state.activity_data.tail(10)['Type'] if o == 'Personnel'])}")
        row1[3].metric("THREAT FREQ", "0.04/min")

        col_main, col_side = st.columns([2, 1])
        with col_main:
            fig_line = px.line(st.session_state.activity_data.tail(50), x="Time", y="ThreatLevel", title="Alert Intensity", template="plotly_dark")
            st.plotly_chart(fig_line, key="main_chart")
            
            fig_bar = px.bar(st.session_state.activity_data.tail(30), x="Time", y="ThreatLevel", color="Zone", title="Zone Analysis", template="plotly_dark")
            st.plotly_chart(fig_bar, key="bar_chart")

        with col_side:
            type_counts = st.session_state.activity_data['Type'].value_counts().reset_index()
            fig_pie = px.pie(type_counts, values='count', names='Type', title="Logistics", template="plotly_dark", hole=0.4, color_discrete_sequence=['#38bdf8', '#0ea5e9', '#334155'])
            st.plotly_chart(fig_pie, key="pie_chart")
            
            st.markdown("#### RECENT ALERTS")
            for _, row in st.session_state.activity_data.tail(3).iterrows():
                st.info(f"{row['Time'].strftime('%H:%M:%S')} - {row['Objects'][:20]}")

    elif MENU == "🔍 OBJECT GALLERY":
        st.markdown("## OBJECT INTELLIGENCE")
        if not st.session_state.object_gallery: st.info("Gallery populating...")
        else:
            cols = st.columns(4)
            for i, item in enumerate(st.session_state.object_gallery[:12]):
                with cols[i % 4]:
                    st.write(f"🤝 {item['name']}" if item['handheld'] else item['name'])
                    st.image(item['path'])

    elif MENU == "🔴 LIVE LINK":
        if st.session_state.stream:
            ret, frame = st.session_state.stream.read()
            if ret: st.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        else: st.info("LINK OFFLINE")

    elif MENU == "⚙️ SYSTEM":
        st.metric("CPU", f"{psutil.cpu_percent()}%")
        if st.button("RESET"):
            st.session_state.activity_data = pd.DataFrame(columns=["Time", "ThreatLevel", "Type", "Zone", "Objects"])
            st.session_state.object_gallery = []
            st.rerun()

    time.sleep(0.1) # Slower for RPi stability
    st.rerun()

if __name__ == "__main__":
    main()
