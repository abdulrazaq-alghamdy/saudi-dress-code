<div dir="rtl">

# الرد: وش أحتاج عشان أسوي SQLite database؟

## الجواب المختصر: ما تحتاج تثبّت شي

SQLite **مدمجة مع Python** في مكتبة `sqlite3`. ما تحتاج سيرفر ولا `pip install` ولا تعديل على `environment.yml`. القاعدة كلها ملف واحد على الجهاز، مثل `compliance.db`.

تأكدت إنها شغالة عندك:

</div>

```text
python 3.10.11  →  sqlite 3.40.1  ✓
```

<div dir="rtl">

(بيئة المشروع في `environment.yml` هي Python 3.12، وفيها `sqlite3` بعد.)

---

## اللي تحتاجه فعلاً: ملف واحد `db.py`

هذا الملف فيه كل شي يخص القاعدة: إنشاء الجداول، والحفظ، والقراءة للداشبورد.

</div>

```python
"""SQLite database for compliance results (see DATABASE_ERD_AR.md)."""
import os
import sqlite3

import pandas as pd

DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "compliance.db")


def connect():
    con = sqlite3.connect(DB_PATH)
    con.execute("PRAGMA foreign_keys = ON")
    return con


def init_db():
    """Create the two tables if they do not exist yet."""
    with connect() as con:
        con.executescript("""
        CREATE TABLE IF NOT EXISTS frame (
            frame_id        INTEGER PRIMARY KEY AUTOINCREMENT,
            captured_at     TEXT    NOT NULL DEFAULT CURRENT_TIMESTAMP,
            persons_count   INTEGER NOT NULL,
            compliant_count INTEGER NOT NULL,
            compliance_rate REAL    NOT NULL
        );
        CREATE TABLE IF NOT EXISTS person (
            person_id     INTEGER PRIMARY KEY AUTOINCREMENT,
            frame_id      INTEGER NOT NULL REFERENCES frame(frame_id),
            thobe_prob    REAL    NOT NULL,
            ghutra_prob   REAL    NOT NULL,
            igal_prob     REAL    NOT NULL,
            is_compliant  INTEGER NOT NULL,
            missing_items TEXT
        );
        """)


def save_frame(people):
    """people = list of (probs, missing) for one frame,
    e.g. [([0.98, 0.95, 0.12], []), ([0.99, 0.20, 0.05], ["ghutra"])]"""
    if not people:  # no person in the frame: nothing to save
        return
    compliant = sum(1 for _, missing in people if not missing)
    with connect() as con:
        cur = con.execute(
            "INSERT INTO frame (persons_count, compliant_count, compliance_rate) VALUES (?, ?, ?)",
            (len(people), compliant, compliant / len(people)))
        frame_id = cur.lastrowid
        con.executemany(
            "INSERT INTO person (frame_id, thobe_prob, ghutra_prob, igal_prob, is_compliant, missing_items)"
            " VALUES (?, ?, ?, ?, ?, ?)",
            [(frame_id, p[0], p[1], p[2], int(not m), ",".join(m)) for p, m in people])


def load_frames():
    """Compliance rate per frame, for the dashboard line chart."""
    with connect() as con:
        return pd.read_sql("SELECT captured_at, persons_count, compliant_count, compliance_rate"
                           " FROM frame ORDER BY captured_at", con)
```

<div dir="rtl">

---

## كيف تستخدمه (3 خطوات)

### 1. إنشاء القاعدة (مرة وحدة)

</div>

```python
import db
db.init_db()   # creates compliance.db next to db.py
```

<div dir="rtl">

### 2. الحفظ من الكاميرا (`camera.py` أو `try_model.py`)

الدالة `analyse()` في `try_model.py` ترجع لكل شخص الاحتمالات الثلاثة. بعد كل فريم (مرة كل ثانية مثل ما اتفقنا):

</div>

```python
db.save_frame([(probs, missing), ...])
```

<div dir="rtl">

### 3. العرض في الداشبورد (`dashboard.py`)

</div>

```python
import streamlit as st
import db

df = db.load_frames()
st.metric("متوسط الالتزام", f"{df['compliance_rate'].mean():.0%}")
st.line_chart(df, x="captured_at", y="compliance_rate")
```

<div dir="rtl">

---

## أدوات اختيارية

- **عشان تشوف محتوى القاعدة بعينك:** [DB Browser for SQLite](https://sqlitebrowser.org) (برنامج مجاني)، أو إضافة **SQLite Viewer** في VS Code. تفتح `compliance.db` وتشوف الجداول والصفوف.
- **`.gitignore`:** أضيفوا `compliance.db` له، عشان كل واحد في الفريق تكون عنده قاعدته المحلية وما تتعارض في git.

---

## الخطوة الجاية

تبيني أنشئ `db.py` فعلياً، وأربطه بالكاميرا والداشبورد؟

</div>
