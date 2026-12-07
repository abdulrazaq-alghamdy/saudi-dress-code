"""Saudi dress code compliance app.

    streamlit run streamlit_app.py

Light and dark themes: see .streamlit/config.toml (switch from ⋮ > Settings).
"""
import streamlit as st

import ui

st.set_page_config(page_title="نظام التحقق من الزي السعودي", page_icon="🕌", layout="wide")
# Right-to-left layout comes from ui.CSS. arabic_support is no longer used: its
# "unicode-bidi: bidi-override" rule reversed English text and numbers ("Webcam" -> "macbeW").
ui.inject_css()

pages = [
    st.Page("app_pages/camera.py", title="الكاميرا المباشرة", icon="📸"),
    st.Page("app_pages/dashboard.py", title="لوحة الالتزام", icon="📊", default=True),
    st.Page("app_pages/model_eval.py", title="تقييم النموذج", icon="📈"),
    st.Page("app_pages/setting.py", title="الإعدادات", icon="⚙️"),
]
page = st.navigation(pages, position="hidden")
ui.sidebar(pages, page)
page.run()
