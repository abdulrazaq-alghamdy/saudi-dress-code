"""App settings, saved to settings.json so they survive restarts.

The settings page edits them; the camera page and the dashboard read them.
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
PATH = os.environ.get("SDC_SETTINGS_PATH", os.path.join(HERE, "settings.json"))

DEFAULTS = {
    # Decision rule
    "thresholds": {"thobe": 0.60, "ghutra": 0.60, "igal": 0.45},  # item present when prob >= threshold
    "igal_required": False,      # igal is small and hard to detect, so it is optional by default
    "reject_no_person": True,    # an image with nobody in it is rejected
    "multi_person": "each",      # "each": judge every person, "largest": only the biggest box
    # Model and inference
    "device": "auto",            # "auto", "cpu" or "cuda"
    "box_margin": 0.10,          # widen the person box by this much left/right (top 1.5x, bottom 0.3x)
    "conf": 0.35,                # minimum YOLO confidence for a person
    # Privacy and log
    "save_decisions": True,      # save decisions (numbers only, never images) to the database
    "show_reason": True,         # tell the user which item is missing
    "retention_days": 30,        # delete saved decisions older than this; 0 keeps them forever
    "save_every": 1.0,           # live camera: seconds between saved frames
}


def load():
    """Saved settings, with defaults for anything missing."""
    s = json.loads(json.dumps(DEFAULTS))  # deep copy
    if os.path.exists(PATH):
        with open(PATH, encoding="utf-8") as f:
            saved = json.load(f)
        s.update({k: v for k, v in saved.items() if k in DEFAULTS and k != "thresholds"})
        s["thresholds"].update(saved.get("thresholds", {}))
    return s


def save(s):
    with open(PATH, "w", encoding="utf-8") as f:
        json.dump(s, f, ensure_ascii=False, indent=2)


def reset():
    if os.path.exists(PATH):
        os.remove(PATH)


def required(s):
    """The items a person must wear to be compliant."""
    return {"thobe", "ghutra", "igal"} if s["igal_required"] else {"thobe", "ghutra"}
