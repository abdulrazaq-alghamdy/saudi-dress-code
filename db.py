"""SQLite database for compliance results (see DATABASE_ERD.md).

Two tables: frame (one row per saved frame, with its compliance rate) and
person (one row per detected person). No images or names are stored.
Set the SDC_DB_PATH environment variable to use another file (the tests do).
"""
import os
import sqlite3
from datetime import datetime, timedelta

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))


def db_path():
    return os.environ.get("SDC_DB_PATH", os.path.join(HERE, "saudi_dress_code.db"))


def connect():
    con = sqlite3.connect(db_path())
    con.execute("PRAGMA foreign_keys = ON")
    return con


def init_db():
    """Create the two tables if they do not exist yet."""
    con = connect()
    with con:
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
            missing_items TEXT,
            track_id      TEXT
        );
        """)
        # Databases made before track_id existed: add the column, keep the rows.
        if "track_id" not in [c[1] for c in con.execute("PRAGMA table_info(person)")]:
            con.execute("ALTER TABLE person ADD COLUMN track_id TEXT")
    con.close()


def save_frame(results):
    """Save one frame. results = detector.Checker.analyse() output:
    a list of dicts with "probs" [thobe, ghutra, igal] and "missing" [...],
    plus "track_id" when the camera tracker numbered the person (the same
    person keeps the same track_id in every frame, so they are counted once).
    A frame with no person is not saved (its compliance rate is undefined).
    Returns the new frame_id, or None when nothing was saved."""
    if not results:
        return None
    compliant = sum(1 for r in results if not r["missing"])
    # Local time, not SQLite's CURRENT_TIMESTAMP, which is UTC.
    now = datetime.now().isoformat(sep=" ", timespec="seconds")
    con = connect()
    with con:
        cur = con.execute(
            "INSERT INTO frame (captured_at, persons_count, compliant_count, compliance_rate) VALUES (?, ?, ?, ?)",
            (now, len(results), compliant, compliant / len(results)))
        frame_id = cur.lastrowid
        con.executemany(
            "INSERT INTO person (frame_id, thobe_prob, ghutra_prob, igal_prob, is_compliant, missing_items, track_id)"
            " VALUES (?, ?, ?, ?, ?, ?, ?)",
            [(frame_id, *[float(p) for p in r["probs"]], int(not r["missing"]), ",".join(r["missing"]),
              r.get("track_id")) for r in results])
    con.close()
    return frame_id


def unique_people(persons):
    """One row per real person: rows with the same track_id are the same person
    seen in several frames. Rows without a track_id (uploaded images, or rows
    saved before tracking existed) each count as one person.

    A person is compliant, or misses an item, when that is true in most of the
    frames they were seen in, so one bad frame does not flip the result.
    first_seen / last_seen come from the frames' time; session is the camera
    run the person was seen in ("" for uploaded images)."""
    cols = ["frames", "is_compliant", "thobe", "ghutra", "igal", "igal_prob", "first_seen", "last_seen", "session"]
    if persons.empty:
        return pd.DataFrame(columns=cols)
    p = persons.copy()
    if "captured_at" not in p:
        p["captured_at"] = pd.NaT
    p["key"] = p["track_id"].where(p["track_id"].notna(), "row-" + p["person_id"].astype(str))
    # track_id = "<camera run start>-<number>", e.g. "20261206-111500-3"
    p["session"] = p["track_id"].fillna("").str.rsplit("-", n=1).str[0]
    for item in ("thobe", "ghutra", "igal"):
        p[item] = p["missing_items"].fillna("").str.split(",").apply(lambda m, i=item: i in m)
    g = p.groupby("key")
    return pd.DataFrame({
        "frames": g.size(),
        "is_compliant": g["is_compliant"].mean() > 0.5,
        "thobe": g["thobe"].mean() > 0.5,    # missing in most frames
        "ghutra": g["ghutra"].mean() > 0.5,
        "igal": g["igal"].mean() > 0.5,
        "igal_prob": g["igal_prob"].mean(),
        "first_seen": g["captured_at"].min(),
        "last_seen": g["captured_at"].max(),
        "session": g["session"].first(),
    })[cols]


def load_frames():
    """All saved frames, oldest first."""
    con = connect()
    df = pd.read_sql("SELECT * FROM frame ORDER BY captured_at, frame_id", con, parse_dates=["captured_at"])
    con.close()
    return df


def load_persons():
    """All saved persons, with the time of the frame they were seen in."""
    con = connect()
    df = pd.read_sql("SELECT person.*, frame.captured_at FROM person JOIN frame USING (frame_id)"
                     " ORDER BY person_id", con, parse_dates=["captured_at"])
    con.close()
    return df


def purge(days):
    """Delete results older than `days` days (the log retention setting). 0 keeps everything."""
    if not days:
        return
    cutoff = (datetime.now() - timedelta(days=days)).isoformat(sep=" ", timespec="seconds")
    con = connect()
    with con:
        con.execute("DELETE FROM person WHERE frame_id IN (SELECT frame_id FROM frame WHERE captured_at < ?)",
                    (cutoff,))
        con.execute("DELETE FROM frame WHERE captured_at < ?", (cutoff,))
    con.close()


def clear():
    """Delete every saved result."""
    con = connect()
    with con:
        con.execute("DELETE FROM person")
        con.execute("DELETE FROM frame")
    con.close()


init_db()  # the tables always exist once db is imported
