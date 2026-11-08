"""Load SRKW call-level annotations from the NOAA DCLDE killer whale set."""
import hashlib

import pandas as pd


def call_id(soundfile: str, t0: float) -> str:
    """Stable id for one annotated call: same file and start time give the same id."""
    return "c" + hashlib.sha1(f"{soundfile}|{t0:.3f}".encode()).hexdigest()[:12]


def load_calls(csv_path: str) -> pd.DataFrame:
    """Return expert-certain SRKW call annotations, one row per distinct call."""
    raw = pd.read_csv(csv_path, low_memory=False)
    keep = (
        (raw.Ecotype == "SRKW")
        & (raw.AnnotationLevel == "Call")
        & (pd.to_numeric(raw.KW_certain, errors="coerce") == 1)
    )
    df = pd.DataFrame({
        "soundfile": raw.Soundfile[keep],
        "provider": raw.Provider[keep],
        "dataset": raw.Dataset[keep],
        "t0": raw.FileBeginSec[keep].astype(float),
        "t1": raw.FileEndSec[keep].astype(float),
        "flo": raw.LowFreqHz[keep].astype(float),
        "fhi": raw.HighFreqHz[keep].astype(float),
        "utc": raw.UTC[keep].astype(str),
    })
    df = df[df.t1 > df.t0]
    df.insert(0, "id", [call_id(s, t) for s, t in zip(df.soundfile, df.t0)])
    return df.drop_duplicates("id").reset_index(drop=True)
