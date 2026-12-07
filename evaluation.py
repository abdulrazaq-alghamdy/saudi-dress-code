"""Evaluate the attire classifier on the labelled val/test person crops.

The crops and labels.csv live in data/dataset_merged (not in git). To restore
them from the repository history:

    git archive 22759c9~1 data/dataset_merged/labels.csv data/dataset_merged/images/val data/dataset_merged/images/test | tar -x

predict() runs the model once and caches the probabilities in results/, so
changing thresholds or rules afterwards only recomputes the metrics. Those
results/eval_*.csv files (labels and probabilities, no images) are in git, so
the deployed app, which has no crops, still shows the metrics. After changing
the model, rerun it here and commit the new files.
"""
import os

import pandas as pd
from PIL import Image

from detector import NAMES, missing_items

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data", "dataset_merged")
CACHE = os.path.join(HERE, "results")
RESTORE_CMD = ("git archive 22759c9~1 data/dataset_merged/labels.csv data/dataset_merged/images/val "
               "data/dataset_merged/images/test | tar -x")


def available():
    """The labelled crops are here, so the model can be run on them."""
    return os.path.exists(os.path.join(DATA, "labels.csv"))


def cache_path(split, weights):
    return os.path.join(CACHE, f"eval_{split}_{os.path.splitext(os.path.basename(weights))[0]}.csv")


def has_results(split, weights):
    """The model's results on this split are saved (they can be shown without the crops)."""
    return os.path.exists(cache_path(split, weights))


def predict(checker, split, weights, refresh=False):
    """Labels and model probabilities for every crop in the split (cached)."""
    path = cache_path(split, weights)
    if os.path.exists(path) and not refresh:
        return pd.read_csv(path)
    labels = pd.read_csv(os.path.join(DATA, "labels.csv"))
    df = labels[labels["split"] == split].reset_index(drop=True)
    probs = []
    for i in range(0, len(df), 32):
        batch = [Image.open(os.path.join(DATA, "images", split, f)).convert("RGB") for f in df["filename"][i:i + 32]]
        probs += checker.classify(batch)
    for j, n in enumerate(NAMES):
        df[f"{n}_prob"] = [p[j] for p in probs]
    os.makedirs(CACHE, exist_ok=True)
    df.to_csv(path, index=False)
    return df


def _prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def metrics(df, thresholds, required):
    """All the numbers the dashboard shows, for one set of thresholds and rules."""
    out = {"n": len(df), "components": []}
    present = pd.DataFrame({n: df[f"{n}_prob"] >= thresholds[n] for n in NAMES})

    # Per component: is the item correctly detected as present?
    for n in NAMES:
        y, p = df[n] == 1, present[n]
        tp, fp, fn = int((y & p).sum()), int((~y & p).sum()), int((y & ~p).sum())
        prec, rec, f1 = _prf(tp, fp, fn)
        out["components"].append({"name": n, "support": int(y.sum()), "precision": prec, "recall": rec,
                                  "f1": f1, "accuracy": float((y == p).mean()), "threshold": thresholds[n]})

    # Final decision: compliant = every required item present. Positive class = compliant.
    actual = pd.Series([not missing_items(r, 0.5, required) for r in df[NAMES].values])
    pred = pd.Series([not missing_items(r, thresholds, required) for r in df[[f"{n}_prob" for n in NAMES]].values])
    tp, fn = int((actual & pred).sum()), int((actual & ~pred).sum())
    fp, tn = int((~actual & pred).sum()), int((~actual & ~pred).sum())
    prec, rec, f1 = _prf(tp, fp, fn)
    out["decision"] = {"accuracy": (tp + tn) / len(df) if len(df) else 0.0, "precision": prec, "recall": rec,
                       "f1": f1, "tp": tp, "fn": fn, "fp": fp, "tn": tn}

    # What the model says is missing, grouped by pattern.
    t, g, i = present["thobe"], present["ghutra"], present["igal"]
    out["patterns"] = [
        ("العقال مفقود فقط", int((t & g & ~i).sum())),
        ("الغترة والعقال مفقودان", int((t & ~g & ~i).sum())),
        ("لباس غير تقليدي بالكامل", int((~t & ~g & ~i).sum())),
        ("الثوب مفقود", int((~t & (g | i)).sum())),
    ]
    out["full_attire_share"] = float(((df["thobe"] == 1) & (df["ghutra"] == 1) & (df["igal"] == 1)).mean())
    return out


AR = {"thobe": "الثوب", "ghutra": "الغترة / الشماغ", "igal": "العقال"}


def notes(m, base, required):
    """Short findings in Arabic, computed from the metrics."""
    weakest = min(m["components"], key=lambda c: c["f1"])
    d = m["decision"]
    out = [
        f"الدقة وحدها مضلّلة: {m['full_attire_share']:.0%} من صور المجموعة لأشخاص بزي مكتمل، "
        "لذا نعتمد على Precision و Recall لكل مكوّن.",
        f"أضعف مكوّن هو {AR[weakest['name']]} (F1 = {weakest['f1']:.3f}، Recall = {weakest['recall']:.3f}).",
        f"القرار النهائي: رُفض خطأً {d['fn']} شخص ملتزم، وقُبل خطأً {d['fp']} شخص غير ملتزم.",
    ]
    if "igal" not in required:
        out.append("العقال اختياري حالياً لأنه صغير وصعب الالتقاط، فلا يؤثر على قرار المطابقة.")
    delta = d["accuracy"] - base["decision"]["accuracy"]
    if abs(delta) >= 0.0005:
        word = "رفعت" if delta > 0 else "خفّضت"
        out.append(f"العتبات الحالية {word} دقة القرار بمقدار {abs(delta):.1%} مقارنة بالعتبة الافتراضية 0.5.")
    return out
