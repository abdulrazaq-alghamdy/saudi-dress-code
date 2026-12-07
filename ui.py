"""Shared look of the app: right-to-left layout, sidebar, and small HTML widgets.

Every custom widget uses inherited text colours and semi-transparent fills, so
it looks right in both the light and the dark theme.
"""
import base64
import html
import platform

import cv2
import streamlit as st

RED, GREEN = "#FF4B4B", "#21A366"
AR_NAMES = {"thobe": "الثوب", "ghutra": "الغترة", "igal": "العقال"}
AR_LONG = {"thobe": "الثوب", "ghutra": "الغترة / الشماغ", "igal": "العقال"}
ICONS = {"thobe": "👘", "ghutra": "🧕", "igal": "⭕"}

CSS = """
<style>
/* Right-to-left layout: sidebar on the right, first column on the right. */
.stApp, [data-testid="stSidebar"] { direction: rtl; }
[data-baseweb="slider"], .vega-embed, [data-testid="stDataFrame"] { direction: ltr; }
[data-testid="stMarkdownContainer"] { text-align: right; }
.block-container { max-width: 1180px; padding-top: 3.2rem; }
h1 { font-weight: 700 !important; }

.muted { opacity: .62; font-size: .86rem; }
.card-title { display: flex; justify-content: space-between; align-items: center; margin-bottom: .55rem; }
.card-title h3 { margin: 0; padding: 0; font-size: 1.12rem; font-weight: 700; }
.live { color: #FF4B4B; background: rgba(255,75,75,.12); border-radius: 999px; padding: 2px 10px;
        font-size: .72rem; font-weight: 700; letter-spacing: .5px; direction: ltr; }
.live.off { color: inherit; background: rgba(128,128,128,.15); opacity: .7; }

/* Camera frame with HTML boxes and Arabic labels on top. */
.frame { position: relative; width: 100%; border-radius: 10px; overflow: hidden; line-height: 0; }
.frame img { width: 100%; display: block; }
.frame .box { position: absolute; border: 2px solid; border-radius: 2px; }
.frame .chip { position: absolute; transform: translateY(-100%); color: #fff; font-size: .74rem; line-height: 1.5;
               padding: 2px 9px; border-radius: 4px 4px 0 0; white-space: nowrap; font-weight: 600; }
.frame-empty { aspect-ratio: 4/3; border-radius: 10px; background: rgba(128,128,128,.10);
               display: flex; align-items: center; justify-content: center; opacity: .7; }

/* Current person result */
.status { display: flex; align-items: center; gap: .8rem; border: 1.5px solid; border-radius: 10px;
          padding: .7rem .9rem; margin-bottom: .9rem; }
.status .icon { font-size: 1.35rem; font-weight: 700; }
.status .title { font-weight: 700; font-size: 1.08rem; }
.status.bad { border-color: #FF4B4B; background: rgba(255,75,75,.08); color: #FF4B4B; }
.status.good { border-color: #21A366; background: rgba(33,163,102,.10); color: #21A366; }
.status .sub { font-size: .8rem; opacity: .85; }
.prob { margin: .55rem 0 .7rem; }
.prob .row { display: flex; justify-content: space-between; font-size: .9rem; margin-bottom: .3rem; }
.prob .val { font-weight: 700; direction: ltr; }
.track { height: 6px; border-radius: 6px; background: rgba(128,128,128,.18); overflow: hidden; }
.fill { height: 100%; border-radius: 6px; }
.tag { font-size: .7rem; opacity: .6; margin-inline-start: .3rem; }

/* Stream statistics and decision log */
.stat { display: flex; justify-content: space-between; padding: .55rem 0; font-size: .9rem; }
.stat .k { opacity: .62; }
.stat .v { font-weight: 700; direction: ltr; }
.log { display: flex; justify-content: space-between; align-items: center; border-radius: 6px;
       padding: .45rem .7rem; margin-bottom: .45rem; font-size: .85rem; }
.log.good { background: rgba(33,163,102,.12); color: #21A366; }
.log.bad { background: rgba(255,75,75,.10); color: #FF4B4B; }
.log .t { opacity: .7; color: inherit; direction: ltr; font-size: .78rem; }

/* Dashboard */
.tbl { width: 100%; border-collapse: separate; border-spacing: 0; border: 1px solid rgba(128,128,128,.25);
       border-radius: 10px; overflow: hidden; font-size: .9rem; }
.tbl th { background: rgba(128,128,128,.08); font-weight: 700; padding: .7rem .9rem; text-align: center; }
.tbl td { padding: .7rem .9rem; text-align: center; border-top: 1px solid rgba(128,128,128,.18); }
.tbl th:first-child, .tbl td:first-child { text-align: right; font-weight: 600; }
.cm { display: grid; grid-template-columns: 1fr 1.25fr 1.25fr; gap: 8px; align-items: center; }
.cm .h { text-align: center; font-size: .8rem; opacity: .65; padding-bottom: .2rem; }
.cm .l { font-size: .85rem; opacity: .7; text-align: center; }
.cm .c { height: 96px; border-radius: 6px; display: flex; align-items: center; justify-content: center;
         font-size: 1.9rem; font-weight: 700; }
.dist { margin-bottom: 1rem; }
.dist .row { display: flex; justify-content: space-between; font-size: .9rem; margin-bottom: .35rem; }
.dist .n { opacity: .6; font-size: .8rem; }
.notes { margin: 0; padding-inline-start: 1.1rem; }
.notes li { margin-bottom: .55rem; font-size: .88rem; line-height: 1.6; }
.notes li::marker { color: #FF4B4B; }
.foot { opacity: .55; font-size: .78rem; margin-top: 1.2rem; }
</style>
"""


@st.cache_resource(show_spinner="جاري تحميل النماذج...")
def get_checker(weights=None, device="auto"):
    """Both models, loaded once per weights file and device and shared by every page."""
    from detector import DEFAULT_WEIGHTS, Checker
    return Checker(weights or DEFAULT_WEIGHTS, device=device)


# arabic_support sets "unicode-bidi: bidi-override" on these elements, which
# draws every character right to left and so reverses English and numbers
# ("640 × 480" -> "084 × 046"). "isolate" keeps its right-to-left direction
# but lets the normal bidi rules order each run of text.
BIDI_FIX = """
<style>
.stMarkdownContainer, .stMarkdown, .stHeadingWithActionElements, .stSelectbox, .stTooltipHoverTarget,
.stTextInput, .stMultiSelect, input, label, .stAlert, .stTextArea, .stExpander {
    unicode-bidi: isolate !important;
}
</style>
"""


def inject_css():
    """Arabic alignment from arabic_support, its reversed-text fix, then the
    app's own layout (sidebar on the right, column order, custom widgets)."""
    from arabic_support import support_arabic_text
    support_arabic_text(all=True)
    st.html(BIDI_FIX)
    st.markdown(CSS, unsafe_allow_html=True)


def sidebar(pages, current):
    """Title and page picker in the sidebar, as in the design."""
    with st.sidebar:
        st.markdown('<div style="font-size:1.2rem;font-weight:700;margin-top:.4rem">🕌 نظام التحقق من الزي السعودي</div>',
                    unsafe_allow_html=True)
        st.divider()
        titles = [p.title for p in pages]
        choice = st.radio("الصفحة", titles, index=titles.index(current.title), key=f"nav_{current.url_path}")
        st.divider()
    if choice != current.title:
        st.switch_page(pages[titles.index(choice)])


def header(title, caption):
    st.markdown(f"# {title}")
    st.caption(caption)
    st.divider()


def card_title(title, badge=""):
    st.markdown(f'<div class="card-title"><h3>{title}</h3>{badge}</div>', unsafe_allow_html=True)


def ar_digits(n):
    return str(n).translate(str.maketrans("0123456789", "٠١٢٣٤٥٦٧٨٩"))


def missing_text(missing):
    """Arabic sentence for the missing items, e.g. "الغترة والعقال مفقودان"."""
    names = [AR_NAMES[m] for m in missing]
    if len(names) == 1:
        return f"{names[0]} {'مفقودة' if missing[0] == 'ghutra' else 'مفقود'}"  # الغترة is feminine
    if len(names) == 2:
        return f"{names[0]} و{names[1]} مفقودان"
    return "، ".join(names[:-1]) + f" و{names[-1]} مفقودة"


def person_label(i, r, show_reason=True, show_conf=False):
    parts = [f"شخص {ar_digits(i)}", "مطابق" if not r["missing"] else "غير مطابق"]
    if r["missing"] and show_reason:
        parts.append(missing_text(r["missing"]))
    if show_conf:
        short = {"thobe": "ثوب", "ghutra": "غترة", "igal": "عقال"}
        parts.append(" ".join(f"{short[n]} {p:.2f}" for n, p in zip(short, r["probs"])))
    return " · ".join(parts)


def frame_html(frame, results, show_reason=True, show_conf=False):
    """The frame as an image, with each person's box and Arabic label drawn in HTML."""
    H, W = frame.shape[:2]
    ok, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
    parts = [f'<div class="frame"><img src="data:image/jpeg;base64,{base64.b64encode(jpg).decode()}"/>']
    for i, r in enumerate(results, 1):
        x1, y1, x2, y2 = r["box"]
        color = GREEN if not r["missing"] else RED
        pos = f"left:{100 * x1 / W:.2f}%;top:{100 * y1 / H:.2f}%"
        parts.append(f'<div class="box" style="{pos};width:{100 * (x2 - x1) / W:.2f}%;'
                     f'height:{100 * (y2 - y1) / H:.2f}%;border-color:{color}"></div>')
        parts.append(f'<div class="chip" style="{pos};background:{color}">'
                     f'{html.escape(person_label(i, r, show_reason, show_conf))}</div>')
    return "".join(parts) + "</div>"


def empty_frame(text):
    return f'<div class="frame-empty">{text}</div>'


def person_result_html(r, thresholds, required, show_reason=True):
    """Status box and one probability bar per item for one person."""
    if r["missing"]:
        sub = ("المفقود: " + "، ".join(AR_LONG[m] for m in r["missing"])) if show_reason else ""
        out = (f'<div class="status bad"><span class="icon">⊗</span><div>'
               f'<div class="title">غير مطابق</div><div class="sub">{sub}</div></div></div>')
    else:
        out = ('<div class="status good"><span class="icon">✓</span><div>'
               '<div class="title">مطابق</div><div class="sub">كل العناصر الإلزامية موجودة</div></div></div>')
    for n, p in zip(AR_LONG, r["probs"]):
        present = p >= thresholds[n]
        color = GREEN if present else RED
        tag = "" if n in required else '<span class="tag">(اختياري)</span>'
        out += (f'<div class="prob"><div class="row"><span>{"☑" if present else "✕"} {AR_LONG[n]}{tag}</span>'
                f'<span class="val" style="color:{color}">{p:.3f}</span></div>'
                f'<div class="track"><div class="fill" style="width:{100 * p:.1f}%;background:{color}"></div>'
                f'</div></div>')
    return out


def stats_html(rows):
    return "".join(f'<div class="stat"><span class="k">{k}</span><span class="v" style="{s}">{v}</span></div>'
                   for k, v, s in rows)


def log_html(entries):
    if not entries:
        return '<div class="muted">لا توجد قرارات بعد.</div>'
    return "".join(f'<div class="log {"good" if ok else "bad"}"><span>{html.escape(text)}</span>'
                   f'<span class="t">{t}</span></div>' for t, text, ok in entries)


def table_html(header, rows):
    head = "".join(f"<th>{h}</th>" for h in header)
    body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in row) + "</tr>" for row in rows)
    return f'<table class="tbl"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>'


def confusion_html(tp, fn, fp, tn):
    """Final decision confusion matrix. Rows: actual, columns: predicted (compliant first)."""
    def cell(v, bg, fg="inherit"):
        return f'<div class="c" style="background:{bg};color:{fg}">{v}</div>'
    return ('<div class="cm"><div></div><div class="h">تنبؤ: مطابق</div><div class="h">تنبؤ: غير مطابق</div>'
            f'<div class="l">فعلي: مطابق</div>{cell(tp, GREEN, "#fff")}{cell(fn, "rgba(255,75,75,.22)")}'
            f'<div class="l">فعلي: غير مطابق</div>{cell(fp, "rgba(255,75,75,.22)")}'
            f'{cell(tn, "rgba(33,163,102,.45)")}</div>')


def dist_html(items, unit="صورة"):
    top = max([n for _, n in items] + [1])
    shades = ["#FF4B4B", "#FF7070", "#FF9A9A", "#FFB8B8"]
    return "".join(
        f'<div class="dist"><div class="row"><span>{name}</span><span class="n">{n} {unit}</span></div>'
        f'<div class="track"><div class="fill" style="width:{100 * n / top:.1f}%;background:{shades[i % 4]}">'
        f'</div></div></div>' for i, (name, n) in enumerate(items))


def notes_html(notes):
    return '<ul class="notes">' + "".join(f"<li>{html.escape(n)}</li>" for n in notes) + "</ul>"


@st.cache_data(show_spinner=False)
def list_cameras():
    """{label: index} for the cameras connected to the computer that runs the app.
    On a cloud server (e.g. Streamlit Cloud) this is empty: there the camera has
    to come from the visitor's browser. Names come from Windows (in the order
    Windows lists them); Linux lists /dev/videoN; elsewhere cameras 0 and 1 are offered."""
    if platform.system() == "Linux":
        import glob
        nums = sorted(int(p[len("/dev/video"):]) for p in glob.glob("/dev/video*") if p[len("/dev/video"):].isdigit())
        return {f"كاميرا {i}": i for i in nums}
    names = []
    if platform.system() == "Windows":
        import subprocess
        try:
            out = subprocess.run(["powershell", "-NoProfile", "-Command",
                                  "Get-PnpDevice -Class Camera,Image -PresentOnly -ErrorAction SilentlyContinue"
                                  " | Select-Object -ExpandProperty FriendlyName"],
                                 capture_output=True, text=True, timeout=10)
            names = [n.strip() for n in out.stdout.splitlines() if n.strip()]
        except (OSError, subprocess.SubprocessError):
            pass
    if not names:
        return {"كاميرا 0": 0, "كاميرا 1": 1}
    return {f"{n} ({i})": i for i, n in enumerate(names)}


@st.cache_data(show_spinner="جاري قراءة ملفات النماذج...")
def model_sizes(weights, yolo):
    """Parameter counts measured from the model files (not typed in by hand)."""
    import torch
    from ultralytics import YOLO
    sd = torch.load(weights, map_location="cpu")
    clf = sum(v.numel() for k, v in sd.items() if not k.endswith(("running_mean", "running_var", "num_batches_tracked")))
    return clf, sum(p.numel() for p in YOLO(yolo).model.parameters())


def cpu_name():
    """Short processor name such as "Intel i5"."""
    name = platform.processor() or ""
    try:
        import winreg
        key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
        name = winreg.QueryValueEx(key, "ProcessorNameString")[0]
    except (ImportError, OSError):
        pass
    for brand in ("Intel", "AMD", "Apple"):
        if brand in name:
            tier = next((w.split("-")[0] for w in name.split() if w[:2] in ("i3", "i5", "i7", "i9")
                         or w.startswith("Ryzen")), "")
            return f"{brand} {tier}".strip()
    return name.split()[0] if name else "CPU"
