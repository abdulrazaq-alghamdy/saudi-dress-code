"""Model evaluation on the labelled test/val crops (data/dataset_merged).
The camera results saved in the database are on the dashboard page."""
import glob
import os
from datetime import datetime

import pandas as pd
import streamlit as st

import evaluation as ev
import settings
import ui
from detector import DEFAULT_WEIGHTS, HERE, NAMES

S = settings.load()
REQUIRED = settings.required(S)
SPLITS = {"مجموعة الاختبار (10%)": "test", "مجموعة التحقق (20%)": "val"}

with st.sidebar:
    st.markdown("**خيارات التقييم**")
    split_name = st.selectbox("مجموعة البيانات", list(SPLITS))
    weights = sorted(glob.glob(os.path.join(HERE, "models", "*.pt")))
    weights_name = st.selectbox("إصدار النموذج", [os.path.basename(w) for w in weights],
                                index=[os.path.basename(w) for w in weights].index(os.path.basename(DEFAULT_WEIGHTS)))
    refresh = st.button("🔄 إعادة احتساب المقاييس", width="stretch")
    st.caption("العتبات وقواعد القرار تُضبط من صفحة الإعدادات.")
split, weights_path = SPLITS[split_name], os.path.join(HERE, "models", weights_name)
split_label = split_name.split(" (")[0]

if ev.available():
    if refresh or not os.path.exists(ev.cache_path(split, weights_path)):
        with st.spinner("جاري تشغيل النموذج على الصور..."):
            df = ev.predict(ui.get_checker(weights_path, S["device"]), split, weights_path, refresh=True)
    else:
        df = ev.predict(None, split, weights_path)  # cached: no model needed
    m = ev.metrics(df, S["thresholds"], REQUIRED)
    base = ev.metrics(df, dict.fromkeys(NAMES, 0.5), REQUIRED)  # deltas: compared with threshold 0.5
    updated = datetime.fromtimestamp(os.path.getmtime(ev.cache_path(split, weights_path)))
    ui.header("تقييم النموذج", f"نتائج تقييم النموذج على {split_label} — {ui.ar_digits(m['n'])} صورة، "
                                      "٣ مكوّنات (الثوب، الغترة/الشماغ، العقال).")
else:
    ui.header("تقييم النموذج", "أداء النموذج على الصور المصنّفة.")


# ---------------------------------------------------------------------------
# Model evaluation. Columns run right to left, as in the design.
# ---------------------------------------------------------------------------
if not ev.available():
    st.warning("بيانات التقييم غير موجودة في `data/dataset_merged`. لاسترجاعها من تاريخ git شغّل:")
    st.code(ev.RESTORE_CMD, language="bash")
else:
    d, b = m["decision"], base["decision"]
    cols = st.columns(4)  # right to left, as in the design
    for col, (label, key, fmt) in zip(cols, [("الدقة الكلية", "accuracy", "{:.1%}"),
                                            ("Precision", "precision", "{:.3f}"),
                                            ("Recall", "recall", "{:.3f}"), ("F1-Score", "f1", "{:.3f}")]):
        delta = d[key] - b[key]
        col.metric(label, fmt.format(d[key]), border=True,
                   delta=(fmt.format(delta) if abs(delta) >= 0.0005 else None))
    st.caption("القرار النهائي (مطابق = الفئة الموجبة). الفرق مقارنةً بالعتبة الافتراضية 0.5 لكل مكوّن.")

    st.markdown("### المقاييس لكل مكوّن")
    rows = [[f"{ui.ICONS[c['name']]} {ui.AR_LONG[c['name']]}"
             + ("" if c["name"] in REQUIRED else ' <span class="tag">(اختياري)</span>'),
             ui.ar_digits(c["support"]), f"{c['precision']:.3f}", f"{c['recall']:.3f}", f"{c['f1']:.3f}",
             f"{c['threshold']:.2f}"] for c in m["components"]]
    st.markdown(ui.table_html(["المكوّن", "عدد العينات", "Precision", "Recall", "F1-Score", "العتبة"], rows),
                unsafe_allow_html=True)
    st.caption("عدد العينات = الصور التي يظهر فيها المكوّن فعلاً.")

    left, right = st.columns(2, gap="medium")
    with left:
        with st.container(border=True):
            ui.card_title("F1 لكل مكوّن")
            st.caption("المحور الرأسي من 0 إلى 1")
            f1 = pd.DataFrame({"name": [ui.AR_LONG[c["name"]] for c in m["components"]],
                               "F1": [c["f1"] for c in m["components"]]})
            x = {"field": "name", "type": "nominal", "title": None, "axis": {"labelAngle": 0},
                 "sort": list(f1["name"])[::-1]}  # thobe on the right
            y = {"field": "F1", "type": "quantitative", "title": None, "scale": {"domain": [0, 1]}}
            st.vega_lite_chart(f1, {"height": 260, "layer": [
                {"mark": {"type": "bar", "cornerRadiusTopLeft": 3, "cornerRadiusTopRight": 3},
                 "encoding": {"x": x, "y": y, "color": {"field": "name", "legend": None, "scale": {
                     "domain": list(f1["name"]), "range": ["#FF4B4B", "#FF8C8C", "#FF4B4B"]}}}},
                # Grey labels: readable in both the light and the dark theme.
                {"mark": {"type": "text", "dy": -10, "fontWeight": "bold", "fontSize": 13, "color": "#808495"},
                 "encoding": {"x": x, "y": y, "text": {"field": "F1", "format": ".3f"}}},
            ]}, width="stretch")
    with right:
        with st.container(border=True):
            ui.card_title("مصفوفة الالتباس — القرار النهائي")
            st.caption(f"القيم تمثل عدد الصور في {split_label} ({ui.ar_digits(m['n'])} صورة)")
            st.markdown(ui.confusion_html(d["tp"], d["fn"], d["fp"], d["tn"]), unsafe_allow_html=True)
            st.write("")

    left, right = st.columns(2, gap="medium")
    with left:
        with st.container(border=True):
            ui.card_title("ملاحظات التقييم")
            st.markdown(ui.notes_html(ev.notes(m, base, REQUIRED)), unsafe_allow_html=True)
    with right:
        with st.container(border=True):
            ui.card_title("توزيع حالات عدم المطابقة")
            st.caption("العناصر التي لم يكتشفها النموذج، حسب النمط")
            st.markdown(ui.dist_html(m["patterns"]), unsafe_allow_html=True)

    st.markdown(f'<div class="foot">آخر تحديث: {updated:%Y-%m-%d %H:%M} · {weights_name} · '
                'لا يتم تخزين أي صورة أو هوية — تُعرض نتيجة الامتثال فقط</div>', unsafe_allow_html=True)
