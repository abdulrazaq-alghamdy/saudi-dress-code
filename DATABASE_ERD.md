<div dir="rtl">

# تصميم قاعدة البيانات (ERD)

**المشروع:** نظام رؤية حاسوبية للتحقق من الالتزام بالزي السعودي التقليدي (ثوب، غترة/شماغ، عقال).

**الهدف:** النموذج يحسب **نسبة الالتزام لكل فريم**، وتُحفظ النتيجة في قاعدة البيانات، ثم تعرضها صفحة لوحة الأداء (`dashboard.py`).

---

## 1. الفكرة

- **نوع القاعدة:** SQLite، ملف واحد يعمل محلياً مع Streamlit بدون سيرفر.
- **جدولان فقط:**
  - `FRAME`: نتيجة الفريم كاملاً (كم شخص، كم ملتزم، نسبة الالتزام).
  - `PERSON`: نتيجة كل شخص داخل الفريم (احتمالات الثوب والغترة والعقال، والقرار).
- **الخصوصية:** لا تُحفظ أي صورة ولا أي اسم، فقط أرقام. وهذا يتوافق مع التكليف: *"The system outputs only the compliance decision, without storing or identifying the individual"*.

---

## 2. مخطط العلاقات (ERD)

</div>

```mermaid
erDiagram
    FRAME ||--o{ PERSON : contains

    FRAME {
        int frame_id PK
        datetime captured_at
        int persons_count
        int compliant_count
        float compliance_rate "compliant_count / persons_count"
    }
    PERSON {
        int person_id PK
        int frame_id FK
        float thobe_prob
        float ghutra_prob
        float igal_prob
        bool is_compliant "thobe AND ghutra"
        string missing_items "thobe | ghutra"
    }
```

<div dir="rtl">

**العلاقة:** الفريم الواحد يحتوي صفراً أو أكثر من الأشخاص (One-to-Many)، وكل شخص ينتمي لفريم واحد.

---

## 3. شرح الجداول

### 3.1 `FRAME`: نتيجة الفريم

صف واحد لكل فريم يتم تحليله.

| العمود | الوصف |
| --- | --- |
| `frame_id` | المفتاح الأساسي. |
| `captured_at` | وقت الفريم. |
| `persons_count` | عدد الأشخاص الذين اكتشفهم YOLOv8n. |
| `compliant_count` | عدد الملتزمين منهم. |
| `compliance_rate` | **نسبة الالتزام** = `compliant_count / persons_count` (من 0 إلى 1). هذا الرقم الأساسي في لوحة الأداء. |

**مثال من نتيجة حقيقية:** شغّلنا النموذج على صورة الكاميرا الموجودة في التصميم (`WhatsApp Image 2026-11-25 at 6.40.42 PM.jpeg`) بالإعدادات الافتراضية، فهذا هو الصف الذي يُحفظ:

| frame_id | captured_at | persons_count | compliant_count | compliance_rate |
| --- | --- | --- | --- | --- |
| 1 | وقت الفحص | 5 | 1 | 0.20 |

---

### 3.2 `PERSON`: نتيجة كل شخص

صف لكل شخص داخل الفريم، فيه مخرجات EfficientNet-B0 الثلاثة والقرار.

| العمود | الوصف |
| --- | --- |
| `person_id` | المفتاح الأساسي. |
| `frame_id` | مفتاح أجنبي إلى `FRAME`. |
| `thobe_prob` | احتمال وجود الثوب (0 إلى 1). |
| `ghutra_prob` | احتمال وجود الغترة / الشماغ. |
| `igal_prob` | احتمال وجود العقال. **للمعلومة فقط**، لا يؤثر على القرار. |
| `is_compliant` | ملتزم إذا وصل احتمال **الثوب والغترة** إلى حدّ كل منهما (يُضبط من صفحة الإعدادات، افتراضياً 0.60). |
| `missing_items` | العناصر الإلزامية الناقصة: `thobe` أو `ghutra` أو `thobe,ghutra`. فارغ إذا كان ملتزماً. |
| `track_id` | رقم تتبّع مجهول: نفس الشخص يأخذ نفس الرقم في كل الفريمات طول ما هو قدام الكاميرا، فيُحسب **مرة واحدة** في الداشبورد. لا يحدد هوية أحد، ويبدأ من جديد مع كل تشغيل للكاميرا. فارغ للصور المرفوعة. |

**العقال اختياري:** لأنه صغير وصعب الالتقاط، فلو كان إلزامياً لرُفض أشخاص ملتزمون فعلاً. احتماله يُحفظ في `igal_prob` فقط، فتقدر الداشبورد تعرضه كمعلومة إضافية.

**مثال من نتيجة حقيقية** (نفس الصورة أعلاه، الأشخاص الخمسة مرتبين من الأكبر للأصغر):

| person_id | frame_id | thobe_prob | ghutra_prob | igal_prob | is_compliant | missing_items |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 1 | 0.20 | 0.04 | 0.07 | false | thobe,ghutra |
| 2 | 1 | 0.09 | 0.11 | 0.15 | false | thobe,ghutra |
| 3 | 1 | 0.31 | 0.27 | 0.50 | false | thobe,ghutra |
| 4 | 1 | 0.11 | 0.02 | 0.03 | false | thobe,ghutra |
| 5 | 1 | 0.71 | 0.90 | 0.96 | true | |

شخص واحد فقط من الخمسة ملتزم، فنسبة الالتزام في صف `FRAME` = 1 / 5 = 0.20.

---

## 4. ما تعرضه لوحة الأداء

| العرض في `dashboard.py` | من أين يأتي |
| --- | --- |
| رسم خطي لنسبة الالتزام عبر الزمن | `FRAME.compliance_rate` مع `captured_at` |
| متوسط نسبة الالتزام | `AVG(compliance_rate)` من `FRAME` |
| عدد الأشخاص / الملتزمين | `COUNT(DISTINCT track_id)` من `PERSON`: كل شخص مرة واحدة، وملتزم إذا كان ملتزماً في أغلب فريماته. (جمع `persons_count` يكرر نفس الشخص في كل فريم.) |
| أكثر عنصر ناقص (ثوب أو غترة) | عدّ `missing_items` من `PERSON` |
| نسبة من يلبس العقال (معلومة إضافية) | `igal_prob` ≥ حد العقال (افتراضياً 0.45) من `PERSON` |

</div>

```sql
-- نسبة الالتزام لكل فريم (للرسم الخطي)
SELECT captured_at, compliance_rate FROM frame ORDER BY captured_at;

-- كم مرة نقص كل عنصر إلزامي (حسب القرار المحفوظ)، ونسبة من يلبس العقال (معلومة فقط)
SELECT
  SUM(missing_items LIKE '%thobe%')  AS missing_thobe,
  SUM(missing_items LIKE '%ghutra%') AS missing_ghutra,
  AVG(igal_prob >= 0.45)             AS igal_wear_rate
FROM person;
```

<div dir="rtl">

---

## 5. إنشاء الجداول (SQLite)

</div>

```sql
CREATE TABLE frame (
    frame_id        INTEGER PRIMARY KEY AUTOINCREMENT,
    captured_at     TEXT    NOT NULL DEFAULT CURRENT_TIMESTAMP,
    persons_count   INTEGER NOT NULL,
    compliant_count INTEGER NOT NULL,
    compliance_rate REAL    NOT NULL
);

CREATE TABLE person (
    person_id     INTEGER PRIMARY KEY AUTOINCREMENT,
    frame_id      INTEGER NOT NULL REFERENCES frame(frame_id),
    thobe_prob    REAL    NOT NULL,
    ghutra_prob   REAL    NOT NULL,
    igal_prob     REAL    NOT NULL,
    is_compliant  INTEGER NOT NULL,
    missing_items TEXT,
    track_id      TEXT
);
```

<div dir="rtl">

---

## 6. ملاحظة للكاميرا الحية

الكاميرا تعطي حوالي 30 فريم في الثانية، وتسجيل كلها يملأ القاعدة بسرعة. الأفضل حفظ **فريم واحد كل ثانية**. والفريمات التي لا يوجد فيها أي شخص (`persons_count = 0`) لا تُحفظ، لأن نسبة الالتزام فيها غير معرّفة.

</div>
