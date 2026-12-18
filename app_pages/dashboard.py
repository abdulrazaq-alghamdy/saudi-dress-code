"""Compliance dashboard: everything here comes from the results the camera page
saved in the database (numbers only, no images). The model's evaluation on the
labelled images is on its own page."""
from datetime import datetime, timedelta

import pandas as pd
import streamlit as st
from arabic_support import support_arabic_text

import db
import settings
import ui
from detector import NAMES

S = settings.load()
REQUIRED = settings.required(S)
PERIODS = {"كل البيانات": None, "اليوم": 0, "آخر ٧ أيام": 7, "آخر ٣٠ يوماً": 30}
support_arabic_text(all=True)

with st.sidebar:
    st.markdown("**تصفية**")
    period = st.selectbox("الفترة", list(PERIODS))
    auto = st.toggle("تحديث تلقائي كل ٥ ثوانٍ", value=False,
                     help="مفيد إذا كانت الكاميرا تعمل في نافذة أخرى.")

ui.header("لوحة الالتزام", "نتائج الكاميرا المحفوظة في قاعدة البيانات: أرقام فقط، بدون أي صورة أو هوية. "
                           "كل شخص يُحسب مرة واحدة حتى لو ظهر في فريمات كثيرة.")


def in_period(df, col):
    days = PERIODS[period]
    if days is None or df.empty:
        return df
    start = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0) - timedelta(days=days)
    return df[df[col] >= start]


@st.fragment(run_every=5 if auto else None)
def dashboard():
    frames = in_period(db.load_frames(), "captured_at")
    persons = in_period(db.load_persons(), "captured_at")
    if frames.empty:
        st.info("لا توجد نتائج محفوظة" + ("" if PERIODS[period] is None else " في هذه الفترة")
                + ". افتح صفحة «الكاميرا المباشرة» وشغّل الكاميرا أو ارفع صورة أو مقطعاً، وستظهر النتائج هنا.", icon="ℹ️")
        return
    people = db.unique_people(persons)
    total, good = len(people), int(people["is_compliant"].sum())
    sessions = people.loc[people["session"] != "", "session"].nunique()

    # --- headline numbers (right to left) --------------------------------------
    cols = st.columns(4)
    cols[0].metric("نسبة الالتزام", f"{good / total:.0%}", border=True,
                   help="الملتزمون ÷ الأشخاص. الشخص ملتزم إذا كان ملتزماً في أغلب الفريمات التي ظهر فيها.")
    cols[1].metric("الأشخاص", total, border=True)
    cols[2].metric("الملتزمون", good, border=True)
    cols[3].metric("غير الملتزمين", total - good, border=True)
    st.caption(f"{len(frames)} فريم محفوظ · {sessions} جلسة كاميرا · "
               f"من {ltr(frames['captured_at'].min(), '%Y-%m-%d %H:%M')} إلى {ltr(frames['captured_at'].max(), '%Y-%m-%d %H:%M')}")
    span = frames["captured_at"].max() - frames["captured_at"].min()
    axis_format = "%H:%M:%S" if span < timedelta(hours=1) else "%H:%M" if span < timedelta(days=1) else "%m-%d"
    untracked = int(persons["track_id"].isna().sum())
    if untracked:
        st.caption(f"{untracked} نتيجة بدون رقم تتبّع (صور مرفوعة) يُحسب كل منها شخصاً مستقلاً.")

    # --- compliance over time + decision split ---------------------------------
    left, right = st.columns([1, 1.9], gap="medium")
    with right:
        with st.container(border=True):
            ui.card_title("نسبة الالتزام لكل فريم")
            st.caption("نقطة لكل فريم محفوظ: الملتزمون ÷ الأشخاص في الفريم")
            st.vega_lite_chart(frames, {
                "height": 250,
                "mark": {"type": "line", "color": ui.RED, "point": {"color": ui.RED}},
                "encoding": {
                    "x": {"field": "captured_at", "type": "temporal", "title": None,
                          "axis": {"format": axis_format, "labelOverlap": True}},
                    "y": {"field": "compliance_rate", "type": "quantitative", "title": None,
                          "scale": {"domain": [0, 1]}, "axis": {"format": "%"}},
                    "tooltip": [
                        {"field": "captured_at", "type": "temporal", "title": "الوقت", "format": "%Y-%m-%d %H:%M:%S"},
                        {"field": "persons_count", "type": "quantitative", "title": "الأشخاص"},
                        {"field": "compliant_count", "type": "quantitative", "title": "الملتزمون"},
                        {"field": "compliance_rate", "type": "quantitative", "title": "النسبة", "format": ".0%"}],
                }}, width="stretch")
    with left:
        with st.container(border=True):
            ui.card_title("القرار لكل شخص")
            split = pd.DataFrame({"القرار": ["ملتزم", "غير ملتزم"], "العدد": [good, total - good]})
            st.vega_lite_chart(split, {
                "height": 250,
                "mark": {"type": "arc", "innerRadius": 55},
                "encoding": {
                    "theta": {"field": "العدد", "type": "quantitative"},
                    "color": {"field": "القرار", "type": "nominal", "legend": {"orient": "bottom", "title": None},
                              "scale": {"domain": ["ملتزم", "غير ملتزم"], "range": [ui.GREEN, ui.RED]}},
                    "tooltip": [{"field": "القرار"}, {"field": "العدد", "type": "quantitative"}]},
            }, width="stretch")

    # --- what is missing + camera sessions --------------------------------------
    left, right = st.columns(2, gap="medium")
    with right:
        with st.container(border=True):
            ui.card_title("العناصر الناقصة")
            st.caption("عدد الأشخاص الذين ينقصهم كل عنصر")
            st.markdown(ui.dist_html([(ui.AR_LONG[n], int(people[n].sum())) for n in NAMES
                                      if n in REQUIRED or people[n].any()], unit="شخص"), unsafe_allow_html=True)
            st.write("")
            st.metric("نسبة من يلبس العقال", f"{(people['igal_prob'] >= S['thresholds']['igal']).mean():.0%}",
                      help="للمعلومة فقط" + ("" if "igal" in REQUIRED else "؛ العقال ليس إلزامياً في القرار."))
    with left:
        with st.container(border=True):
            ui.card_title("جلسات الكاميرا")
            st.caption("كل تشغيل للكاميرا أو مقطع مرفوع جلسة")
            cam = people[people["session"] != ""]
            if cam.empty:
                st.markdown('<div class="muted">لا توجد جلسات كاميرا بعد (النتائج من صور مرفوعة فقط).</div>',
                            unsafe_allow_html=True)
            else:
                s = (cam.groupby("session")
                     .agg(start=("first_seen", "min"), end=("last_seen", "max"),
                          people=("is_compliant", "size"), good=("is_compliant", "sum"))
                     .sort_values("start", ascending=False).head(6))
                st.markdown(ui.table_html(["البداية", "المدة", "الأشخاص", "الملتزمون", "النسبة"], [
                    [ltr(r.start, "%m-%d %H:%M"), duration(r.end - r.start), r.people, int(r.good),
                     f"{r.good / r.people:.0%}"] for r in s.itertuples()]), unsafe_allow_html=True)

    # --- latest people ------------------------------------------------------------
    with st.container(border=True):
        ui.card_title("آخر الأشخاص")
        latest = people.sort_values("last_seen", ascending=False).head(10)
        st.markdown(ui.table_html(["آخر ظهور", "مدة الظهور", "الفريمات", "القرار", "الناقص"], [
            [ltr(r.last_seen, "%m-%d %H:%M:%S"), duration(r.last_seen - r.first_seen), r.frames,
             f'<span style="color:{ui.GREEN}">ملتزم</span>' if r.is_compliant
             else f'<span style="color:{ui.RED}">غير ملتزم</span>',
             "، ".join(ui.AR_NAMES[n] for n in NAMES if getattr(r, n)) or "—"]
            for r in latest.itertuples()]), unsafe_allow_html=True)


def duration(td):
    sec = int(td.total_seconds())
    if sec >= 3600:
        return f"{sec // 3600} س {sec % 3600 // 60} د"
    return f"{sec // 60} د {sec % 60} ث" if sec >= 60 else f"{sec} ث"


def ltr(t, fmt):
    """A date inside Arabic text, kept left to right (otherwise "2026-12-06 11:16" shows reversed)."""
    return f"⁦{t:{fmt}}⁩"


dashboard()
st.markdown('<div class="foot">لا يتم تخزين أي صورة أو هوية — تُحفظ نتيجة الالتزام فقط</div>',
            unsafe_allow_html=True)
