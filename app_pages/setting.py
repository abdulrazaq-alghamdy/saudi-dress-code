"""Settings page: thresholds, decision rules, inference and privacy options.
Saved to settings.json; the camera page and the dashboard read them."""
import streamlit as st
import torch

import db
import settings
import ui
from detector import DEFAULT_WEIGHTS, DEFAULT_YOLO

state = st.session_state
state.setdefault("settings_version", 0)  # bumped on "restore defaults" so every widget reloads
v = state.settings_version
S = settings.load()

ui.header("الإعدادات", "اضبط عتبات الثقة وقواعد القرار. القواعد منفصلة عن النموذج، لذا تغييرها لا يتطلب إعادة تدريب.")

DEVICES = {"تلقائي": "auto", f"CPU ({ui.cpu_name()})": "cpu"}
if torch.cuda.is_available():
    DEVICES[f"GPU ({torch.cuda.get_device_name(0)})"] = "cuda"
RETENTION = {"٧ أيام": 7, "٣٠ يوماً": 30, "٩٠ يوماً": 90, "بدون حذف": 0}

with st.form(f"settings_{v}", border=False):
    model_col, rules_col = st.columns(2, gap="medium")  # right to left: model card on the right

    with model_col:
        with st.container(border=True):
            ui.card_title("النموذج والاستدلال")
            clf_params, yolo_params = ui.model_sizes(DEFAULT_WEIGHTS, DEFAULT_YOLO)  # measured from the files
            st.markdown(ui.stats_html([
                ("الشبكة الأساسية (Backbone)", f"EfficientNet-B0 · {clf_params / 1e6:.2f}M", ""),
                ("كاشف الأشخاص", f"YOLOv8n · {yolo_params / 1e6:.2f}M", ""),
            ]), unsafe_allow_html=True)
            device = st.selectbox("جهاز التنفيذ", list(DEVICES),
                                  index=list(DEVICES.values()).index(S["device"]) if S["device"] in DEVICES.values()
                                  else 0)
            margin = st.slider("توسيع مربع الشخص", 0.0, 0.30, float(S["box_margin"]), 0.01,
                               help="0.10 يطابق طريقة قص صور التدريب.")
            conf = st.slider("أقل ثقة لاكتشاف شخص", 0.05, 0.95, float(S["conf"]), 0.05)
            st.markdown('<div class="stat"><span class="k">حجم إدخال المصنّف</span><span class="v">224 × 224</span>'
                        '</div>', unsafe_allow_html=True)
        with st.container(border=True):
            ui.card_title("الخصوصية والسجل")
            st.checkbox("عدم حفظ أي صورة أو إطار", value=True, disabled=True)
            st.caption("مُفعّل دائماً — متطلب أساسي في المشروع")
            save_decisions = st.checkbox("تسجيل القرارات فقط دون صور", value=S["save_decisions"])
            show_reason = st.checkbox("إظهار سبب عدم المطابقة للمستخدم", value=S["show_reason"])
            retention = st.selectbox("مدة الاحتفاظ بالسجل", list(RETENTION),
                                     index=list(RETENTION.values()).index(S["retention_days"])
                                     if S["retention_days"] in RETENTION.values() else 1)

    with rules_col:
        with st.container(border=True):
            ui.card_title("عتبات الثقة لكل مكوّن")
            st.caption("القيمة الأدنى لاعتبار المكوّن موجوداً")
            th = {n: st.slider(ui.AR_LONG[n], 0.05, 0.95, float(S["thresholds"][n]), 0.05)
                  for n in ("thobe", "ghutra", "igal")}
            st.info("عتبة العقال أقل لأنه أصغر المكوّنات وأكثرها عرضة للرفض الخاطئ.", icon="ℹ️")
        with st.container(border=True):
            ui.card_title("قواعد القرار")
            igal_required = st.checkbox("اعتبار العقال إلزامياً", value=S["igal_required"])
            st.caption("عند إيقافه يصبح القرار مبنياً على الثوب والغترة فقط")
            reject = st.checkbox("رفض الصورة إذا لم يُكشف أي شخص", value=S["reject_no_person"])
            policy = st.radio("سياسة تعدد الأشخاص", ["تقييم كل شخص على حدة", "تقييم أكبر مربع فقط"],
                              index=0 if S["multi_person"] == "each" else 1)

    st.write("")
    save_col, reset_col, _ = st.columns([1, 1.15, 2.2])
    saved = save_col.form_submit_button("💾 حفظ الإعدادات", type="primary", width="stretch")
    reset = reset_col.form_submit_button("استعادة الإعدادات الافتراضية", width="stretch")

if saved:
    S.update(thresholds=th, igal_required=igal_required, reject_no_person=reject,
             multi_person="each" if policy.startswith("تقييم كل") else "largest", device=DEVICES[device],
             box_margin=margin, conf=conf, save_decisions=save_decisions, show_reason=show_reason,
             retention_days=RETENTION[retention])
    settings.save(S)
    db.purge(S["retention_days"])
    state.settings_message = "تم حفظ الإعدادات وتطبيقها على الكاميرا واللوحة والتقييم."
    st.rerun()
if reset:
    settings.reset()
    state.settings_version += 1
    state.settings_message = "تمت استعادة الإعدادات الافتراضية."
    st.rerun()

if msg := state.pop("settings_message", None):
    st.success(msg, icon="✅")

with st.expander("البيانات المحفوظة"):
    st.caption(f"ملف قاعدة البيانات: `{db.db_path()}`")
    if st.button("🗑️ حذف كل النتائج المحفوظة"):
        db.clear()
        st.success("تم حذف كل النتائج.")
