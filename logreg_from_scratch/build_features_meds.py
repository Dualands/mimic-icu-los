"""Build a one-row-per-ICU-stay feature table from the MIMIC-IV demo in MEDS format.

Usage: python build_features_meds.py <meds_data_dir> <output_csv>
  <meds_data_dir> holds train/0.parquet, tuning/0.parquet, held_out/0.parquet
  (PhysioNet project "MIMIC-IV demo in MEDS", open access, ODbL).

Outcome: ICU stay longer than 3 days (72 h). Features: first 24 h of the stay only.
Stays shorter than 24 h are dropped, since the 24 h window would overlap the outcome.
If you already have a feature table in mimic-icu-los, skip this file and point
compare.py at your own CSV instead.
"""
import sys
import pandas as pd

ITEMS = {                                   # code prefix -> (feature, how to summarise)
    "LAB//220045//": ("heart_rate_mean", "mean"),      # heart rate, bpm
    "LAB//220210//": ("resp_rate_mean", "mean"),       # respiratory rate
    "LAB//220277//": ("spo2_min", "min"),              # SpO2, %
    "LAB//220181//": ("map_mean", "mean"),             # non-invasive mean arterial pressure
    "LAB//220052//": ("map_mean", "mean"),             # arterial-line mean arterial pressure
    "LAB//223761//": ("temp_max_c", "max"),            # temperature, deg F (converted below)
    "LAB//50912//": ("creatinine_max", "max"),         # creatinine, mg/dL
    "LAB//51301//": ("wbc_max", "max"),                # white cell count
}


def main(data_dir, out_csv):
    cols = ["subject_id", "time", "code", "numeric_value", "icustay_id"]
    df = pd.concat(pd.read_parquet(f"{data_dir}/{s}/0.parquet", columns=cols)
                   for s in ["train", "tuning", "held_out"])

    births = df[df.code == "MEDS_BIRTH"].groupby("subject_id").time.min()
    adm = df[df.code.str.startswith("ICU_ADMISSION")].groupby("icustay_id").agg(
        subject_id=("subject_id", "first"), icu_in=("time", "min"))
    dis = df[df.code.str.startswith("ICU_DISCHARGE")].groupby("icustay_id").time.max()
    stays = adm.join(dis.rename("icu_out"), how="inner")
    stays["los_hours"] = (stays.icu_out - stays.icu_in).dt.total_seconds() / 3600
    stays = stays[stays.los_hours >= 24].copy()
    stays["los_gt_3d"] = (stays.los_hours > 72).astype(int)
    stays["age"] = (stays.icu_in - stays.subject_id.map(births)).dt.days / 365.25

    feats = {}
    for prefix, (name, how) in ITEMS.items():
        ev = df[df.code.str.startswith(prefix)][["subject_id", "time", "numeric_value"]]
        m = stays.reset_index().merge(ev, on="subject_id")
        m = m[(m.time >= m.icu_in) & (m.time < m.icu_in + pd.Timedelta(hours=24))]
        feats.setdefault(name, []).append(m.groupby("icustay_id").numeric_value.agg(how))

    table = stays[["subject_id", "age", "los_hours", "los_gt_3d"]].copy()
    for name, series in feats.items():      # two MAP sources: average them where both exist
        table[name] = pd.concat(series, axis=1).mean(axis=1)
    table["temp_max_c"] = (table["temp_max_c"] - 32) * 5 / 9
    table.reset_index().to_csv(out_csv, index=False)
    print(f"{len(table)} ICU stays from {table.subject_id.nunique()} patients; "
          f"{table.los_gt_3d.mean():.0%} stayed > 3 days")
    print("Missing values per feature:\n" + table.isna().sum().to_string())


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
