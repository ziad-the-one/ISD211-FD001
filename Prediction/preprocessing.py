import numpy as np
import pandas as pd

keys = ["engine_id", "cycle"]
settings = [f"setting_{i}" for i in range(1, 4)]
sensors = [f"sensor_{i}" for i in range(1, 22)]
columns = keys + settings + sensors

def audit(df):
    s4 = pd.to_numeric(df.sensor_4, errors="coerce")
    return pd.Series({
        "Missing values": df.isna().sum().sum(),
        "Duplicate rows": df.duplicated().sum(),
        "Text in sensor 4": (s4.isna() & df.sensor_4.notna()).sum(),
        "Invalid sensor 7": (df.sensor_7 < 0).sum(),
        "Extreme sensor 11": (df.sensor_11 > 500).sum(),
        "Comma decimals in sensor 3": df.sensor_3.astype(str).str.contains(",").sum()
    })

def clean(df):
    # Rules are specific to this experiment. Leave real extremes intact.
    d = df.drop_duplicates().sort_values(keys).reset_index(drop=True).copy()
    if d.duplicated(keys).any():
        raise ValueError("Conflicting rows for the same engine and cycle.")
    d["sensor_4"] = pd.to_numeric(d.sensor_4.astype(str).str.removesuffix(" units"))
    d["sensor_3"] = pd.to_numeric(d.sensor_3.astype(str).str.replace(",", ".", regex=False))
    d.loc[d.sensor_7 < 0, "sensor_7"] = np.nan
    d.loc[d.sensor_11 > 500, "sensor_11"] = np.nan
    # A short gap is filled only from the same engine's history.
    d[sensors] = d.groupby("engine_id")[sensors].ffill(limit=1)
    if not np.isfinite(d[columns].to_numpy(dtype=float)).all():
        raise ValueError("Missing or non-finite values remain. Supply a complete history.")
    if not (d.engine_id.gt(0) & d.engine_id.mod(1).eq(0)).all():
        raise ValueError("Engine IDs must be positive integers.")
    if not d.cycle.eq(d.groupby("engine_id").cumcount()+1).all():
        raise ValueError("For each engine include consecutive cycles beginning with 1.")
    return d

def engineer(df, keep):
    d = df.sort_values(keys).reset_index(drop=True)
    out = d[keys + keep].copy()
    group = d.groupby("engine_id")
    for s in keep:
        # At cycle t the moving mean includes t and at most four earlier readings.
        avg = group[s].transform(lambda x: x.rolling(5, min_periods=1).mean())
        out[s+"_avg5"] = avg
        # Freeze the reference after cycle 5. Never use later observations.
        ref = avg.where(d.cycle.eq(5)).groupby(d.engine_id).ffill()
        out[s+"_delta"] = (avg-ref).where(d.cycle.gt(5), 0.0)
    return out
