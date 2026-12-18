"""Camera page: detect people, check their attire, and save the compliance rate
of a frame every few seconds. Frames are never written to disk.

Sources:
  - The computer's own camera (OpenCV). Only offered when the computer running
    the app has one, so not on Streamlit Cloud, whose server has no camera.
  - The visitor's browser camera, live (WebRTC, streamlit-webrtc). Works when
    the app runs on a server. Behind strict networks it needs a TURN server:
    see rtc_configuration().
  - A snapshot from the browser camera (st.camera_input).
  - Uploaded images.
  - An uploaded video, played and checked like the live camera.

For a demo without a webcam, set SDC_CAMERA_SOURCE to a video file; it loops.
"""
import os
import threading
import time
from datetime import datetime

import cv2
import numpy as np
import streamlit as st

import db
import settings
import ui
from detector import NAMES, draw
from tracker import Tracker
from video import VideoError, VideoReader

S = settings.load()
REQUIRED = settings.required(S)
checker = ui.get_checker(device=S["device"])

CAMERAS = ui.list_cameras()  # the cameras actually connected to this computer (none on a cloud server)
LOCAL, BROWSER, SNAPSHOT, UPLOAD, VIDEO = "كاميرا الجهاز", "كاميرا المتصفح", "التقاط صورة", "رفع صورة", "رفع مقطع"
SOURCES = ([LOCAL] if CAMERAS or os.environ.get("SDC_CAMERA_SOURCE") else []) + [BROWSER, SNAPSHOT, UPLOAD, VIDEO]
# ⁦...⁩ keeps "640 × 480" left to right inside the right-to-left page.
RESOLUTIONS = {"⁦640 × 480⁩": (640, 480), "⁦1280 × 720⁩": (1280, 720)}
state = st.session_state
state.setdefault("cam_on", False)
state.setdefault("video_on", False)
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
        ("زمن الاستجابة", f"{latency:.0f} ms", ""),
    ]), unsafe_allow_html=True)
    log_slot.markdown(ui.log_html(state.decision_log), unsafe_allow_html=True)


def toggle_camera():
    state.cam_on = not state.cam_on


def toggle_video():
    state.video_on = not state.video_on


class VideoRun:
    """Where an uploaded video has got to. Streamlit reruns the page on every
    click, so this is kept in the session: pausing, or changing an option while
    the video plays, continues from the same frame."""

    def __init__(self, file_id):
        self.file_id = file_id
        self.duration = None  # seconds, known once the file is opened
        self.run = datetime.now().strftime("%Y%m%d-%H%M%S")  # prefix of the track ids, as for the cameras
        self.saved = False  # watched to the end once: playing it again must not save it twice
        self.last_save = None  # video time of the last saved frame
        self.rewind()

    def rewind(self):
        self.tracker = Tracker()
        self.next = 0.0  # video time of the next frame to check
        self.ended = self.failed = False
        self.shown = None  # (frame, results, latency, fps) on screen


def rtc_configuration():
    """How the browser and the server find a route for the video.

    Left as None, streamlit-webrtc picks the servers itself: a TURN server when
    the app's Secrets (Streamlit Cloud: App settings → Secrets) hold HF_TOKEN,
    TWILIO_ACCOUNT_SID + TWILIO_AUTH_TOKEN, or CLOUDFLARE_TURN_KEY_ID +
    CLOUDFLARE_TURN_KEY_API_TOKEN; otherwise only Google's public STUN server,
    which is enough on most home networks but not behind strict NAT (mobile
    data, many company networks). Your own servers can be listed instead:

        [[ice_servers]]
        urls = ["turn:<host>:3478"]
        username = "<user>"
        credential = "<password>"
    """
    try:
        servers = [dict(s) for s in st.secrets.get("ice_servers", [])]
    except FileNotFoundError:  # no secrets file at all
        servers = []
    return {"iceServers": servers} if servers else None


class LiveBox:
    """Latest results of the browser stream. The video callback runs in another
    thread, where st.* can't be used, so it writes here and the page reads."""

    def __init__(self):
        self.lock = threading.Lock()
        self.reset()

    def reset(self):
        with self.lock:
            # Number people across frames so the same person is counted once. Every
            # run gets its own prefix, because the tracker restarts at 1.
            self.tracker, self.run = Tracker(), datetime.now().strftime("%Y%m%d-%H%M%S")
            self.results, self.latency, self.fps, self.last, self.frames = [], 0.0, None, None, 0


ui.header("الكاميرا المباشرة",
          "بث مباشر من الكاميرا مع كشف الأشخاص وتقييم الزي إطاراً بإطار. لا تُحفظ أي صورة على القرص.")

stream_col, side_col = st.columns([1.65, 1], gap="medium")  # right-to-left: the stream is on the right

with side_col:
    with st.container(border=True):
        ui.card_title("التحكم")
        source = st.segmented_control("المصدر", SOURCES, default=SOURCES[0],
                                      label_visibility="collapsed") or SOURCES[0]
        files, clip = [], None
        if source == LOCAL:
            st.button("⏹ إيقاف الكاميرا" if state.cam_on else "▶ تشغيل الكاميرا", type="primary",
                      on_click=toggle_camera, width="stretch")
            cam_name = st.selectbox("جهاز الكاميرا", list(CAMERAS)) if CAMERAS else None
        if source in (LOCAL, BROWSER):
            res_name = st.selectbox("دقة البث", list(RESOLUTIONS))
        if source == BROWSER:
            st.caption("اضغط «تشغيل» تحت البث واسمح للمتصفح باستخدام الكاميرا.")
        if source == UPLOAD:
            files = st.file_uploader("اختر صورة أو أكثر", type=["jpg", "jpeg", "png", "webp", "bmp"],
                                     accept_multiple_files=True)
        if source == VIDEO:
            clip = st.file_uploader("اختر مقطع فيديو", type=["mp4", "mov", "m4v", "avi", "mkv", "webm"])
            if clip is None:
                state.video_on = False
            else:
                if "video_run" not in state or state.video_run.file_id != clip.file_id:
                    state.video_run, state.video_on = VideoRun(clip.file_id), False
                st.button("⏸ إيقاف مؤقت" if state.video_on else
                          "↻ إعادة التشغيل" if state.video_run.ended else "▶ تشغيل المقطع",
                          type="primary", on_click=toggle_video, width="stretch", key="video_button")
        # The browser stream is drawn by OpenCV on the video itself, so it has no HTML labels to add these to.
        show_conf = source != BROWSER and st.toggle("إظهار نسب الثقة على الإطار", value=False)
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
        title_slot = st.empty()
        ctx = None
        if source == BROWSER:
            from streamlit_webrtc import WebRtcMode, webrtc_streamer
            import av

            box = state.setdefault("live_box", LiveBox())

            def on_frame(frame):
                """Runs in streamlit-webrtc's thread for every frame from the browser."""
                img = frame.to_ndarray(format="bgr24")
                results, latency = analyse(img)
                with box.lock:
                    for r, tid in zip(results, box.tracker.update([r["box"] for r in results])):
                        r["track_id"] = f"{box.run}-{tid}"
                    now = time.perf_counter()
                    if box.last is not None:
                        box.fps = 1 / (now - box.last) if box.fps is None else 0.8 * box.fps + 0.2 / (now - box.last)
                    box.last = now
                    box.results, box.latency, box.frames = results, latency, box.frames + 1
                return av.VideoFrame.from_ndarray(draw(img, results), format="bgr24")

            w, h = RESOLUTIONS[res_name]
            ctx = webrtc_streamer(
                key="browser-camera",
                mode=WebRtcMode.SENDRECV,
                rtc_configuration=rtc_configuration(),
                media_stream_constraints={"video": {"width": {"ideal": w}, "height": {"ideal": h}},
                                          "audio": False},
                video_frame_callback=on_frame,
                async_processing=True,  # drop frames the model can't keep up with instead of lagging behind
                translations={"start": "تشغيل", "stop": "إيقاف", "select_device": "اختيار الكاميرا",
                              "select_camera": "اختيار الكاميرا",
                              "media_api_not_available": "المتصفح لا يدعم الوصول إلى الكاميرا",
                              "device_ask_permission": "اسمح للمتصفح باستخدام الكاميرا",
                              "device_not_available": "لا توجد كاميرا متاحة",
                              "device_access_denied": "تم رفض الوصول إلى الكاميرا"},
            )
        elif source == SNAPSHOT:
            shot = st.camera_input("التقط صورة", label_visibility="collapsed")
            files = [shot] if shot else []
        running = (source == LOCAL and state.cam_on) or (ctx is not None and ctx.state.playing)
        badge = '<span class="live">LIVE ●</span>' if running else '<span class="live off">OFF</span>'
        with title_slot:
            ui.card_title("البث المباشر" if source in (LOCAL, BROWSER) else
                          "الصورة الملتقطة" if source == SNAPSHOT else
                          "المقطع المرفوع" if source == VIDEO else "الصور المرفوعة",
                          "" if source == VIDEO else badge)  # a recording is never "live"
        frame_slot = st.container()
        st.caption("الإطار يُعالج داخلياً فقط — لا يتم حفظ أي صورة أو التعرف على الهوية.")

# ---------------------------------------------------------------------------
# Snapshot or uploaded images: each image is one frame, saved once (Streamlit
# reruns the page on every click, so remember which files were already saved).
# ---------------------------------------------------------------------------
if source in (SNAPSHOT, UPLOAD):
    if not files:
        frame_slot.markdown(ui.empty_frame("التقط صورة بالكاميرا أعلاه" if source == SNAPSHOT
                                           else "اختر صورة من لوحة التحكم"), unsafe_allow_html=True)
        show([], 0)
    for f in files:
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
# Uploaded video. It plays at its normal speed: after each frame, the frames
# that went by while the model was busy are skipped, as with a live camera.
# ---------------------------------------------------------------------------
elif source == VIDEO:
    img, bar = frame_slot.empty(), frame_slot.empty()

    def show_video(run):
        frame, results, latency, fps = run.shown
        h, w = frame.shape[:2]
        # Portrait videos: limit the height so the whole frame stays on screen.
        img.markdown(f'<div style="max-width:calc(75vh * {w / h:.4f});margin:auto">'
                     f'{ui.frame_html(frame, results, S["show_reason"], show_conf)}</div>', unsafe_allow_html=True)
        if run.duration:
            bar.progress(1.0 if run.ended else min(run.next / run.duration, 1.0))
        show(results, latency, fps, run.tracker.seen())

    if clip is None:
        img.markdown(ui.empty_frame("اختر مقطع فيديو من لوحة التحكم"), unsafe_allow_html=True)
        show([], 0)
    elif not state.video_on:
        if state.video_run.failed:
            img.error(f"{clip.name}: تعذّرت قراءة المقطع. جرّب ملف MP4.")
            show([], 0)
        elif state.video_run.shown:  # paused or finished: keep the last frame on screen
            show_video(state.video_run)
        else:
            img.markdown(ui.empty_frame("المقطع جاهز — اضغط «تشغيل المقطع»"), unsafe_allow_html=True)
            show([], 0)
    else:
        run, reader = state.video_run, None
        if run.ended:
            run.rewind()
        if run.shown:
            show_video(run)  # resuming: keep the last frame on screen until the next one is ready
        try:
            reader = VideoReader(clip, start=run.next)
            run.duration = reader.duration
            fps, last, mark = None, time.perf_counter(), time.perf_counter()
            while (item := reader.read(after=run.next)) is not None:
                t, frame = item
                # The model was faster than the video: wait until this frame is due.
                time.sleep(max(0.0, t - run.next - (time.perf_counter() - mark)))
                started = time.perf_counter()
                results, latency = analyse(frame)
                for r, tid in zip(results, run.tracker.update([r["box"] for r in results])):
                    r["track_id"] = f"{run.run}-{tid}"
                if results and not run.saved and (run.last_save is None or t - run.last_save >= S["save_every"]):
                    run.last_save = t
                    save(results)
                now = time.perf_counter()
                fps = 1 / (now - last) if fps is None else 0.8 * fps + 0.2 / (now - last)
                last = now
                run.shown = frame, results, latency, fps
                show_video(run)
                mark = time.perf_counter()
                run.next = t + max(mark - started, 0.001)  # skip what played meanwhile; always move forward
            run.failed = run.shown is None  # not a single frame in the file
        except VideoError:
            run.failed = True
        finally:
            if reader:
                reader.close()
        run.ended = run.saved = True
        state.video_on = False
        st.rerun()  # the button above was drawn before the video ended

# ---------------------------------------------------------------------------
# Browser camera. The video and its boxes are shown by the WebRTC player; this
# loop only reads the latest results to fill the cards and save them. Clicking
# "stop" makes Streamlit rerun the page, which ends the loop.
# ---------------------------------------------------------------------------
elif source == BROWSER:
    if not ctx.state.playing:
        box.reset()
        show([], 0)
    else:
        show([], 0)
        shown, last_save = 0, 0.0
        while True:
            with box.lock:
                frames, results, latency, fps, seen = box.frames, box.results, box.latency, box.fps, box.tracker.seen()
            if frames != shown:
                shown = frames
                if results and time.time() - last_save >= S["save_every"]:
                    save(results)
                    last_save = time.time()
                show(results, latency, fps, seen)
            time.sleep(0.2)

# ---------------------------------------------------------------------------
# The computer's own camera. Clicking "stop" makes Streamlit rerun the page,
# which ends the loop.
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
        frame_slot.error("تعذّر فتح الكاميرا. جرّب جهاز كاميرا آخر، أو «كاميرا المتصفح».")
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
