"""Tests for the decision rule, database, settings, evaluation, models and pages.

    python -m unittest discover -s tests -v

Every test uses a temporary database and settings file, never the real ones.
"""
import glob
import io
import os
import sqlite3
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

TMP = tempfile.mkdtemp()
os.environ["SDC_DB_PATH"] = os.path.join(TMP, "test.db")  # must be set before db is imported
os.environ["SDC_SETTINGS_PATH"] = os.path.join(TMP, "settings.json")

import av  # noqa: E402
import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from streamlit.testing.v1 import AppTest  # noqa: E402

import db  # noqa: E402
import evaluation as ev  # noqa: E402
import settings  # noqa: E402
import ui  # noqa: E402
from detector import DEFAULT_WEIGHTS, Checker, missing_items  # noqa: E402
from tracker import Tracker  # noqa: E402
from video import VideoError, VideoReader  # noqa: E402

# A person as returned by Checker.analyse().
OK = {"box": (0, 0, 10, 10), "probs": [0.98, 0.95, 0.91], "missing": []}
NO_IGAL = {"box": (0, 0, 10, 10), "probs": [0.96, 0.90, 0.12], "missing": []}
NO_GHUTRA = {"box": (0, 0, 10, 10), "probs": [0.99, 0.20, 0.05], "missing": ["ghutra"]}
ALL3 = {"thobe", "ghutra", "igal"}


class DecisionRule(unittest.TestCase):
    def test_full_attire_is_compliant(self):
        self.assertEqual(missing_items([0.9, 0.9, 0.9]), [])

    def test_igal_is_optional_by_default(self):
        self.assertEqual(missing_items([0.9, 0.9, 0.01]), [])
        self.assertEqual(missing_items([0.9, 0.9, 0.01], required=ALL3), ["igal"])

    def test_missing_required_items_are_reported(self):
        self.assertEqual(missing_items([0.9, 0.1, 0.9]), ["ghutra"])
        self.assertEqual(missing_items([0.1, 0.1, 0.1]), ["thobe", "ghutra"])

    def test_threshold_is_inclusive_and_per_item(self):
        self.assertEqual(missing_items([0.5, 0.5, 0.0]), [])
        th = {"thobe": 0.6, "ghutra": 0.6, "igal": 0.45}
        self.assertEqual(missing_items([0.59, 0.6, 0.45], th, ALL3), ["thobe"])


class Database(unittest.TestCase):
    def setUp(self):
        db.init_db()
        db.clear()

    def test_frame_with_no_person_is_not_saved(self):
        self.assertIsNone(db.save_frame([]))
        self.assertTrue(db.load_frames().empty)

    def test_compliance_rate_per_frame(self):
        db.save_frame([OK, NO_IGAL, OK, NO_GHUTRA])
        f = db.load_frames()
        self.assertEqual((f.loc[0, "persons_count"], f.loc[0, "compliant_count"]), (4, 3))
        self.assertAlmostEqual(f.loc[0, "compliance_rate"], 0.75)

    def test_persons_are_linked_to_their_frame(self):
        fid = db.save_frame([OK, NO_GHUTRA])
        p = db.load_persons()
        self.assertEqual(list(p["frame_id"]), [fid, fid])
        self.assertEqual(list(p["missing_items"]), ["", "ghutra"])

    def test_purge_keeps_recent_results(self):
        db.save_frame([OK])
        con = db.connect()
        with con:
            con.execute("UPDATE frame SET captured_at = '2020-01-01 00:00:00'")
        con.close()
        db.save_frame([OK])
        db.purge(30)
        self.assertEqual(len(db.load_frames()), 1)
        self.assertEqual(len(db.load_persons()), 1)
        db.purge(0)  # 0 = keep forever
        self.assertEqual(len(db.load_frames()), 1)

    def test_clear(self):
        db.save_frame([OK])
        db.clear()
        self.assertTrue(db.load_frames().empty and db.load_persons().empty)


class Tracking(unittest.TestCase):
    def test_same_person_keeps_their_number(self):
        t = Tracker()
        ids = [t.update([(100 + 5 * i, 50, 300 + 5 * i, 600)])[0] for i in range(50)]  # moves a little each frame
        self.assertEqual(set(ids), {1})
        self.assertEqual(t.seen(), 1)

    def test_two_people_get_two_numbers(self):
        t = Tracker()
        a, b = (0, 0, 100, 400), (500, 0, 600, 400)
        self.assertEqual(t.update([a, b]), [1, 2])
        self.assertEqual(t.update([b, a]), [2, 1])  # order of boxes does not matter

    def test_person_who_leaves_for_long_gets_a_new_number(self):
        t = Tracker(max_missed=3)
        box = (0, 0, 100, 400)
        self.assertEqual(t.update([box]), [1])
        t.update([])
        t.update([])
        self.assertEqual(t.update([box]), [1])  # back after 2 empty frames: same number
        for _ in range(4):
            t.update([])
        self.assertEqual(t.update([box]), [2])  # gone longer than max_missed: new number

    def test_one_person_in_many_frames_counts_once(self):
        """The reported bug: 161 saved frames of one person showed 161 people."""
        db.init_db()
        db.clear()
        for _ in range(161):
            db.save_frame([dict(OK, track_id="run1-1")])
        db.save_frame([dict(OK, track_id="run1-1"), dict(NO_GHUTRA, track_id="run1-2")])
        people = db.unique_people(db.load_persons())
        self.assertEqual(len(people), 2)
        self.assertEqual(int(people["is_compliant"].sum()), 1)
        self.assertEqual(int(people["ghutra"].sum()), 1)

    def test_majority_decides_for_a_tracked_person(self):
        db.init_db()
        db.clear()
        for r in (OK, OK, NO_GHUTRA):  # one bad frame out of three
            db.save_frame([dict(r, track_id="run1-1")])
        people = db.unique_people(db.load_persons())
        self.assertTrue(bool(people["is_compliant"].iloc[0]))
        self.assertFalse(bool(people["ghutra"].iloc[0]))

    def test_old_database_gets_track_id_column(self):
        path = os.path.join(TMP, "old.db")
        con = sqlite3.connect(path)
        con.executescript("""CREATE TABLE frame (frame_id INTEGER PRIMARY KEY AUTOINCREMENT, captured_at TEXT,
            persons_count INTEGER, compliant_count INTEGER, compliance_rate REAL);
            CREATE TABLE person (person_id INTEGER PRIMARY KEY AUTOINCREMENT, frame_id INTEGER,
            thobe_prob REAL, ghutra_prob REAL, igal_prob REAL, is_compliant INTEGER, missing_items TEXT);
            INSERT INTO frame VALUES (1, '2026-12-06 10:00:00', 1, 1, 1.0);
            INSERT INTO person VALUES (1, 1, .9, .9, .9, 1, '');""")
        con.commit()
        con.close()
        old = os.environ["SDC_DB_PATH"]
        os.environ["SDC_DB_PATH"] = path
        try:
            db.init_db()
            p = db.load_persons()
            self.assertIn("track_id", p.columns)
            self.assertEqual(len(p), 1)  # old rows are kept
            self.assertEqual(len(db.unique_people(p)), 1)
        finally:
            os.environ["SDC_DB_PATH"] = old


class Settings(unittest.TestCase):
    def setUp(self):
        settings.reset()

    def test_defaults_follow_the_design_and_keep_igal_optional(self):
        s = settings.load()
        self.assertEqual(s["thresholds"], {"thobe": 0.60, "ghutra": 0.60, "igal": 0.45})
        self.assertEqual(settings.required(s), {"thobe", "ghutra"})

    def test_save_and_reset(self):
        s = settings.load()
        s["thresholds"]["igal"] = 0.3
        s["igal_required"] = True
        settings.save(s)
        s2 = settings.load()
        self.assertEqual(s2["thresholds"]["igal"], 0.3)
        self.assertEqual(settings.required(s2), ALL3)
        settings.reset()
        self.assertFalse(settings.load()["igal_required"])


class ArabicText(unittest.TestCase):
    def test_missing_text(self):
        self.assertEqual(ui.missing_text(["igal"]), "العقال مفقود")
        self.assertEqual(ui.missing_text(["ghutra"]), "الغترة مفقودة")
        self.assertEqual(ui.missing_text(["ghutra", "igal"]), "الغترة والعقال مفقودان")
        self.assertEqual(ui.missing_text(["thobe", "ghutra", "igal"]), "الثوب، الغترة والعقال مفقودة")

    def test_person_label(self):
        self.assertEqual(ui.person_label(1, NO_GHUTRA), "شخص ١ · غير مطابق · الغترة مفقودة")
        self.assertEqual(ui.person_label(2, NO_GHUTRA, show_reason=False), "شخص ٢ · غير مطابق")


class Evaluation(unittest.TestCase):
    def test_metrics_on_known_data(self):
        df = pd.DataFrame({"thobe": [1, 1, 0, 1], "ghutra": [1, 0, 0, 1], "igal": [1, 0, 0, 0],
                           "thobe_prob": [.9, .9, .1, .9], "ghutra_prob": [.9, .1, .1, .2],
                           "igal_prob": [.9, .1, .1, .1]})
        m = ev.metrics(df, dict(thobe=.5, ghutra=.5, igal=.5), {"thobe", "ghutra"})
        # Actual compliant: rows 0, 3. Predicted compliant: row 0 only.
        self.assertEqual({k: m["decision"][k] for k in "tp fn fp tn".split()}, {"tp": 1, "fn": 1, "fp": 0, "tn": 2})
        ghutra = m["components"][1]
        self.assertEqual((ghutra["support"], ghutra["precision"], ghutra["recall"]), (2, 1.0, 0.5))

    @unittest.skipUnless(ev.available(), "evaluation data not restored")
    def test_val_split_matches_the_training_report(self):
        """MODELS.md: val decision accuracy 98.1%, 2 wrong rejections, 2 wrong acceptances (threshold 0.5)."""
        df = ev.predict(Checker(), "val", DEFAULT_WEIGHTS)
        m = ev.metrics(df, dict(thobe=.5, ghutra=.5, igal=.5), ALL3)
        self.assertEqual(m["n"], 213)
        self.assertAlmostEqual(m["decision"]["accuracy"], 0.981, places=3)
        self.assertEqual((m["decision"]["fn"], m["decision"]["fp"]), (2, 2))


def make_video(images, fps=10, fmt="mp4"):
    """A video file in memory, one frame per image."""
    buf = io.BytesIO()
    with av.open(buf, "w", format=fmt) as out:
        stream = out.add_stream("mpeg4", rate=fps)
        stream.height, stream.width = images[0].shape[:2]
        stream.pix_fmt, stream.bit_rate = "yuv420p", 4_000_000
        for im in images:
            out.mux(stream.encode(av.VideoFrame.from_ndarray(im, format="bgr24")))
        out.mux(stream.encode())
    return buf.getvalue()


class Video(unittest.TestCase):
    """Frames are solid greys that get brighter, so each one can be recognised."""

    @classmethod
    def setUpClass(cls):
        cls.data = make_video([np.full((240, 320, 3), 10 * i, np.uint8) for i in range(20)])  # 2 s

    def open(self, data=None, **kw):
        reader = VideoReader(io.BytesIO(data or self.data), **kw)
        self.addCleanup(reader.close)
        return reader

    def test_reads_every_frame_then_ends(self):
        r, times = self.open(), []
        while (item := r.read()) is not None:
            times.append(item[0])
        np.testing.assert_allclose(times, np.arange(20) / 10, atol=1e-3)
        self.assertAlmostEqual(r.duration, 2.0, places=1)

    def test_skips_to_the_frame_that_is_due(self):
        t, img = self.open().read(after=0.95)
        self.assertAlmostEqual(t, 1.0, places=3)
        self.assertAlmostEqual(img.mean(), 100, delta=4)

    def test_resumes_in_the_middle(self):
        t, img = self.open(start=1.5).read(after=1.5)
        self.assertAlmostEqual(t, 1.5, places=3)
        self.assertAlmostEqual(img.mean(), 150, delta=4)

    def test_large_frames_are_reduced(self):
        _, img = self.open(max_side=160).read()
        self.assertEqual(img.shape, (120, 160, 3))

    def test_phone_video_is_turned_upright(self):
        from types import SimpleNamespace
        sideways = np.zeros((240, 320, 3), np.uint8)
        sideways[:, -40:] = 255  # the right edge is the top once turned 90 degrees counterclockwise
        frame = SimpleNamespace(width=320, height=240, rotation=90, to_ndarray=lambda **kw: sideways)
        img = self.open()._image(frame)
        self.assertEqual(img.shape, (320, 240, 3))
        self.assertTrue((img[:40] == 255).all() and (img[40:] == 0).all())

    def test_file_that_is_not_a_video(self):
        with self.assertRaises(VideoError):
            self.open(b"not a video" * 100)


class Models(unittest.TestCase):
    """Runs the real YOLOv8n + EfficientNet-B0 on the camera-page design image."""

    @classmethod
    def setUpClass(cls):
        cls.checker = Checker()
        cls.frame = cv2.imread(glob.glob(os.path.join(ROOT, "*6.40.42 PM.jpeg"))[0])

    def test_results_are_valid_and_sorted_by_size(self):
        results = self.checker.analyse(self.frame)
        self.assertGreater(len(results), 1)
        areas = [(r["box"][2] - r["box"][0]) * (r["box"][3] - r["box"][1]) for r in results]
        self.assertEqual(areas, sorted(areas, reverse=True))
        for r in results:
            self.assertTrue(all(0.0 <= p <= 1.0 for p in r["probs"]))
            self.assertEqual(r["missing"], missing_items(r["probs"]))

    def test_largest_only(self):
        self.assertEqual(len(self.checker.analyse(self.frame, largest_only=True)), 1)

    def test_analyse_does_not_change_the_frame(self):
        # Drawing during analysis used to leak earlier boxes into later,
        # overlapping crops and lower their scores.
        before = self.frame.copy()
        first = self.checker.analyse(self.frame)
        self.assertTrue((self.frame == before).all())
        again = self.checker.analyse(self.frame)
        for a, b in zip(first, again):
            np.testing.assert_allclose(a["probs"], b["probs"], atol=1e-6)

    def test_blank_image_has_no_person(self):
        self.assertEqual(self.checker.analyse(np.zeros((480, 640, 3), np.uint8)), [])


def app():
    return AppTest.from_file(os.path.join(ROOT, "streamlit_app.py"), default_timeout=300)


class Pages(unittest.TestCase):
    def setUp(self):
        db.init_db()
        db.clear()
        settings.reset()

    def test_app_starts_on_dashboard(self):
        at = app().run()
        self.assertFalse(at.exception)
        self.assertEqual(at.sidebar.radio[0].value, "لوحة الالتزام")
        self.assertIn("لوحة الالتزام", at.markdown[1].value)
        self.assertEqual(len(at.metric), 0)  # empty database: no numbers are shown
        self.assertIn("لا توجد نتائج محفوظة", at.info[0].value)

    @unittest.skipUnless(ev.available(), "evaluation data not restored")
    def test_model_evaluation_page(self):
        at = app().run()
        at.switch_page("app_pages/model_eval.py").run()
        self.assertFalse(at.exception)
        metrics = {m.label: m.value for m in at.metric}
        self.assertIn("الدقة الكلية", metrics)
        self.assertTrue(metrics["الدقة الكلية"].endswith("%"))

    @unittest.skipUnless(ev.has_results("test", DEFAULT_WEIGHTS), "no saved evaluation results")
    def test_model_evaluation_page_from_saved_results_only(self):
        """The deployed app has no crops: it shows the saved results and can't rerun the model."""
        from unittest import mock
        with mock.patch.object(ev, "DATA", os.path.join(TMP, "no-crops")):
            at = app().run()
            at.switch_page("app_pages/model_eval.py").run()
        self.assertFalse(at.exception)
        metrics = {m.label: m.value for m in at.metric}
        self.assertTrue(metrics["الدقة الكلية"].endswith("%"))
        self.assertFalse(any("إعادة احتساب" in b.label for b in at.button))
        self.assertEqual(len(at.warning), 0)

    def test_dashboard_counts_people_from_the_database(self):
        for _ in range(5):  # one tracked person, compliant, in 5 frames
            db.save_frame([dict(OK, track_id="20261206-100000-1")])
        db.save_frame([dict(OK, track_id="20261206-100000-1"), dict(NO_GHUTRA, track_id="20261206-100000-2")])
        db.save_frame([NO_IGAL])  # an uploaded image: igal optional, so compliant
        at = app().run()
        self.assertFalse(at.exception)
        metrics = {m.label: m.value for m in at.metric}
        self.assertEqual(metrics["الأشخاص"], "3")
        self.assertEqual(metrics["الملتزمون"], "2")
        self.assertEqual(metrics["غير الملتزمين"], "1")
        self.assertEqual(metrics["نسبة الالتزام"], "67%")

    def test_settings_save_and_restore(self):
        at = app().run()
        at.switch_page("app_pages/setting.py").run()
        self.assertFalse(at.exception)
        igal_required = next(c for c in at.checkbox if c.label == "اعتبار العقال إلزامياً")
        self.assertFalse(igal_required.value)  # igal optional by default
        igal_required.check()
        next(s for s in at.slider if s.label == "العقال").set_value(0.3)
        next(b for b in at.button if "حفظ" in b.label).click().run()
        self.assertFalse(at.exception)
        s = settings.load()
        self.assertTrue(s["igal_required"])
        self.assertEqual(s["thresholds"]["igal"], 0.3)
        self.assertEqual(at.success[0].value, "تم حفظ الإعدادات وتطبيقها على الكاميرا واللوحة والتقييم.")
        next(b for b in at.button if "استعادة" in b.label).click().run()
        self.assertFalse(settings.load()["igal_required"])

    def test_camera_page_loads_with_camera_off(self):
        at = app().run()
        at.switch_page("app_pages/camera.py").run()
        self.assertFalse(at.exception)
        self.assertIn("الكاميرا المباشرة", at.markdown[1].value)
        self.assertTrue(any("تشغيل الكاميرا" in b.label for b in at.button))

    def test_camera_page_snapshot_source_loads(self):
        """A browser snapshot works on a server with no camera. (The live browser
        stream needs a real Streamlit server, so AppTest can't render it.)"""
        at = app().run()
        at.switch_page("app_pages/camera.py").run()
        at.button_group[0].set_value("التقاط صورة").run()
        self.assertFalse(at.exception)
        self.assertTrue(any("التقط صورة بالكاميرا" in m.value for m in at.markdown))

    def play(self, at, data, name="clip.mp4"):
        """Choose "upload a video" and play `data` to its end. AppTest 1.67 can't
        fill a file uploader, so the uploader is replaced by one holding the file."""
        from unittest import mock

        class Clip(io.BytesIO):
            file_id = "clip-1"
        Clip.name = name
        with mock.patch("streamlit.file_uploader", side_effect=lambda *a, **k: Clip(data)):
            at.button_group[0].set_value("رفع مقطع").run()
            self.assertFalse(at.exception)
            next(b for b in at.button if "تشغيل المقطع" in b.label or "إعادة" in b.label).click().run()
            self.assertFalse(at.exception)
        return [b.label for b in at.button]

    def camera_page(self):
        at = app().run()
        return at.switch_page("app_pages/camera.py").run()

    def test_uploaded_video_is_checked_and_saved_once(self):
        photo = cv2.imread(glob.glob(os.path.join(ROOT, "*6.40.42 PM.jpeg"))[0])
        data = make_video([cv2.resize(photo, (800, 800))] * 25)  # 2.5 s of people standing still
        at = self.camera_page()
        self.assertIn("↻ إعادة التشغيل", self.play(at, data))
        frames, persons = db.load_frames(), db.load_persons()
        self.assertTrue(1 <= len(frames) <= 3, len(frames))  # one saved frame per second of video
        self.assertTrue(persons["track_id"].notna().all())
        self.assertEqual(persons["track_id"].str.rsplit("-", n=1).str[0].nunique(), 1)  # one session
        # The same people stand still in every frame: they are counted once.
        self.assertEqual(len(db.unique_people(persons)), frames["persons_count"].max())
        self.assertTrue(any('class="box"' in m.value for m in at.markdown))  # the last frame stays on screen

        self.play(at, data)  # playing it again shows it again, but saves nothing new
        self.assertEqual(len(db.load_frames()), len(frames))

    def test_unreadable_video_shows_an_error(self):
        at = self.camera_page()
        self.play(at, b"not a video" * 100, "bad.mp4")
        self.assertIn("bad.mp4: تعذّرت قراءة المقطع", at.error[0].value)
        self.assertTrue(db.load_frames().empty)


class Cameras(unittest.TestCase):
    def test_no_camera_on_a_linux_server(self):
        """Streamlit Cloud has no /dev/video*: no computer camera is offered."""
        from unittest import mock
        ui.list_cameras.clear()
        try:
            with mock.patch("platform.system", return_value="Linux"), mock.patch("glob.glob", return_value=[]):
                self.assertEqual(ui.list_cameras(), {})
            ui.list_cameras.clear()
            with mock.patch("platform.system", return_value="Linux"), \
                    mock.patch("glob.glob", return_value=["/dev/video0", "/dev/video-meta"]):
                self.assertEqual(ui.list_cameras(), {"كاميرا 0": 0})
        finally:
            ui.list_cameras.clear()


if __name__ == "__main__":
    unittest.main()
