"""Live camera page: detect people, check their attire, and save the compliance
rate of a frame every few seconds. Frames are never written to disk.

For a demo without a webcam, set SDC_CAMERA_SOURCE to a video file; it loops.
"""
import os
import time
from datetime import datetime

import cv2
import numpy as np
import streamlit as st

import db
import settings
import ui
from detector import NAMES
from tracker import Tracker

S = settings.load()
REQUIRED = settings.required(S)
checker = ui.get_checker(device=S["device"])

CAMERAS = ui.list_cameras()  # the cameras actually connected to this computer
# ⁦...⁩ keeps "640 × 480" left to right inside the right-to-left page.
RESOLUTIONS = {"⁦640 × 480⁩": (640, 480), "⁦1280 × 720⁩": (1280, 720)}
state = st.session_state
state.setdefault("cam_on", False)
state.setdefault("decision_log", [])
state.setdefault("logged_decisions", {})  # track_id -> last logged decision, so each change is logged once
state.setdefault("saved_upload_ids", set())


def analyse(frame):
    t0 = time.perf_counter()
    results = checker.analyse(frame, threshold=S["thresholds"], conf=S["conf"], required=REQUIRED,
                              margin=S["box_margin"], largest_only=S["multi_person"] == "largest")
    return results, (time.perf_counter() - t0) * 1000


def save(results):
    """Save one frame (numbers only). The decision log gets a line only when a
    new person appears or a person's decision changes, not on every frame."""
    if not results:
        return
    if S["save_decisions"]:
        db.save_frame(results)
        db.purge(S["retention_days"])
    for r in results:
        key = r.get("track_id")
        decision = tuple(r["missing"])
        if key is not None and state.logged_decisions.get(key) == decision:
            continue  # same person, same decision: already in the log
        if key is not None:
            state.logged_decisions[key] = decision
        if r["missing"]:
            text = "غير مطابق" + (" · " + ui.missing_text(r["missing"]) if S["show_reason"] else "")
        else:
            text = f"مطابق · ثقة {min(p for n, p in zip(NAMES, r['probs']) if n in REQUIRED):.2f}"
        state.decision_log = [(datetime.now().strftime("%H:%M:%S"), text, not r["missing"])] + state.decision_log[:3]


def show(results, latency, fps=None, people_seen=None):
    """Update the result, statistics and log cards."""
    if results:
        result_slot.markdown(ui.person_result_html(results[0], S["thresholds"], REQUIRED, S["show_reason"]),
                             unsafe_allow_html=True)
    elif S["reject_no_person"]:
        result_slot.error("مرفوضة: لم يتم اكتشاف أي شخص")
    else:
        result_slot.info("لا يوجد شخص في الإطار")
    good = sum(1 for r in results if not r["missing"])
    stats_slot.markdown(ui.stats_html([
        ("الإطارات في الثانية", f"{fps:.1f} FPS" if fps else "—", ""),
        ("أشخاص في الإطار", ui.ar_digits(len(results)), ""),
        ("أشخاص مختلفون منذ التشغيل", ui.ar_digits(people_seen) if people_seen is not None else "—", ""),
        ("مطابق / غير مطابق", f'<span style="color:{ui.GREEN}">{ui.ar_digits(good)}</span> / '
                              f'<span style="color:{ui.RED}">{ui.ar_digits(len(results) - good)}</span>',
         "direction:rtl"),
        ("زمن الاستدلال", f"{latency:.0f} ms", ""),
    ]), unsafe_allow_html=True)
    log_slot.markdown(ui.log_html(state.decision_log), unsafe_allow_html=True)


def toggle_camera():
    state.cam_on = not state.cam_on


ui.header("الكاميرا المباشرة",
          "بث مباشر من الكاميرا مع كشف الأشخاص وتقييم الزي إطاراً بإطار. لا تُحفظ أي صورة على القرص.")

stream_col, side_col = st.columns([1.65, 1], gap="medium")  # right-to-left: the stream is on the right

with side_col:
    with st.container(border=True):
        ui.card_title("التحكم")
        source = st.segmented_control("المصدر", ["كاميرا مباشرة", "رفع صورة"], default="كاميرا مباشرة",
                                      label_visibility="collapsed") or "كاميرا مباشرة"
        live = source == "كاميرا مباشرة"
        if live:
            st.button("⏹ إيقاف الكاميرا" if state.cam_on else "▶ تشغيل الكاميرا", type="primary",
                      on_click=toggle_camera, width="stretch")
            cam_name = st.selectbox("جهاز الكاميرا", list(CAMERAS))
            res_name = st.selectbox("دقة البث", list(RESOLUTIONS))
        else:
            files = st.file_uploader("اختر صورة أو أكثر", type=["jpg", "jpeg", "png", "webp", "bmp"],
                                     accept_multiple_files=True)
        show_conf = st.toggle("إظهار نسب الثقة على الإطار", value=False)
    with st.container(border=True):
        ui.card_title("نتيجة الشخص الحالي")
        result_slot = st.empty()
    with st.container(border=True):
        ui.card_title("إحصائيات البث")
        stats_slot = st.empty()
    with st.container(border=True):
        ui.card_title("سجل القرارات")
        log_slot = st.empty()

with stream_col:
    with st.container(border=True):
        running = live and state.cam_on
        badge = '<span class="live">LIVE ●</span>' if running else '<span class="live off">OFF</span>'
        ui.card_title("البث المباشر" if live else "الصور المرفوعة", badge)
        frame_slot = st.container()
        st.caption("الإطار يُعالج داخلياً فقط — لا يتم حفظ أي صورة أو التعرف على الهوية.")

# ---------------------------------------------------------------------------
# Uploaded images: each image is one frame, saved once (Streamlit reruns the
# page on every click, so remember which files were already saved).
# ---------------------------------------------------------------------------
if not live:
    if not files:
        frame_slot.markdown(ui.empty_frame("اختر صورة من لوحة التحكم"), unsafe_allow_html=True)
        show([], 0)
    for f in files or []:
        frame = cv2.imdecode(np.frombuffer(f.getvalue(), np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            frame_slot.error(f"{f.name}: تعذّرت قراءة الصورة")
            continue
        results, latency = analyse(frame)
        if f.file_id not in state.saved_upload_ids:
            save(results)
            state.saved_upload_ids.add(f.file_id)
        frame_slot.markdown(ui.frame_html(frame, results, S["show_reason"], show_conf), unsafe_allow_html=True)
        show(results, latency)

# ---------------------------------------------------------------------------
# Live camera. Clicking "stop" makes Streamlit rerun the page, which ends the loop.
# ---------------------------------------------------------------------------
elif not state.cam_on:
    frame_slot.markdown(ui.empty_frame("الكاميرا متوقفة — اضغط «تشغيل الكاميرا»"), unsafe_allow_html=True)
    show([], 0)
else:
    src = os.environ.get("SDC_CAMERA_SOURCE") or CAMERAS[cam_name]
    cap = cv2.VideoCapture(src)
    w, h = RESOLUTIONS[res_name]
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
    if not cap.isOpened():
        frame_slot.error("تعذّر فتح الكاميرا. جرّب جهاز كاميرا آخر.")
        show([], 0)
    else:
        img = frame_slot.empty()
        fps, last, last_save = None, time.perf_counter(), 0.0
        # Number people across frames so the same person is counted once. Every
        # camera run gets its own prefix, because the tracker restarts at 1.
        tracker, run = Tracker(), datetime.now().strftime("%Y%m%d-%H%M%S")
        try:
            while True:
                ok, frame = cap.read()
                if not ok and isinstance(src, str):  # demo video: start again
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    ok, frame = cap.read()
                if not ok:
                    frame_slot.error("انقطع البث من الكاميرا.")
                    break
                results, latency = analyse(frame)
                for r, tid in zip(results, tracker.update([r["box"] for r in results])):
                    r["track_id"] = f"{run}-{tid}"
                now = time.perf_counter()
                fps = 1 / (now - last) if fps is None else 0.8 * fps + 0.2 / (now - last)
                last = now
                if results and time.time() - last_save >= S["save_every"]:
                    save(results)
                    last_save = time.time()
                img.markdown(ui.frame_html(frame, results, S["show_reason"], show_conf), unsafe_allow_html=True)
                show(results, latency, fps, tracker.seen())
        finally:
            cap.release()
