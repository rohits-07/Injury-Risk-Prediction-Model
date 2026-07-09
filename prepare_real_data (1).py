import os
import numpy as np
import pandas as pd

# Automatically find the folder this script is sitting in.
# This means paths work on any computer without manual editing.
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")

RAW_METRICS = [
    "nr. sessions", "total km", "km Z3-4", "km Z5-T1-T2", "km sprinting",
    "strength training", "hours alternative",
    "perceived exertion", "perceived trainingSuccess", "perceived recovery",
]

# Column suffixes for day -6 .. day 0 (today). "" means no suffix (today).
DAY_SUFFIXES = ["", ".1", ".2", ".3", ".4", ".5", ".6"]


def load_raw(path=None):
    if path is None:
        path = os.path.join(DATA_DIR, "day_approach_maskedID_timeseries.csv")
    return pd.read_csv(path)


def add_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    For each of the 9 raw metrics, derive:
      - 7-day mean and std (volatility) across day .0-.6 already in the row
      - "acute" (last 3 days) vs "chronic" (all 7 days) ratio -- the
        acute:chronic workload ratio concept, adapted to the data we have
        since we don't have a true 28-day window per row in this format
      - today vs 7-day-mean ratio, catching single-day spikes
    """
    df = df.copy()

    for metric in RAW_METRICS:
        cols_7d = [f"{metric}{suf}" for suf in DAY_SUFFIXES]
        cols_3d = [f"{metric}{suf}" for suf in ["", ".1", ".2"]]

        safe_name = (
            metric.replace(" ", "_").replace(".", "").replace("-", "_")
        )

        week_vals = df[cols_7d].values
        recent_vals = df[cols_3d].values

        df[f"{safe_name}_week_mean"] = week_vals.mean(axis=1)
        df[f"{safe_name}_week_std"] = week_vals.std(axis=1)
        df[f"{safe_name}_recent3_mean"] = recent_vals.mean(axis=1)

        # Acute(3d):chronic(7d) ratio -- the central sports-science signal.
        # +1e-6 guards against divide-by-zero on full-rest weeks.
        df[f"{safe_name}_acute_chronic_ratio"] = (
            df[f"{safe_name}_recent3_mean"] / (df[f"{safe_name}_week_mean"] + 1e-6)
        )

        # Today vs this athlete's own week-mean -- catches a single big day
        df[f"{safe_name}_today_vs_week"] = (
            df[metric] / (df[f"{safe_name}_week_mean"] + 1e-6)
        )

    return df


def add_lookahead_target(df: pd.DataFrame, horizon: int = 1) -> pd.DataFrame:
    """
    Shift the injury label forward by `horizon` days within each athlete's
    own timeline, so row t's target = "is the athlete injured at t+horizon",
    not "is the athlete injured at t". This is what makes the model a
    genuine early-warning system instead of a same-day injury detector.

    Requires rows to be in chronological order per athlete (they already
    are, sorted by Date, but we sort defensively).
    """
    df = df.sort_values(["Athlete ID", "Date"]).reset_index(drop=True)
    df["injury_next_n_days"] = (
        df.groupby("Athlete ID")["injury"]
        .shift(-horizon)
        .fillna(0)
        .astype(int)
    )
    # Drop the last `horizon` rows of each athlete's timeline -- we don't
    # know their true future label, so keeping them would mislabel as "0".
    last_valid = df.groupby("Athlete ID")["Date"].transform("max") - horizon
    df = df[df["Date"] <= last_valid].reset_index(drop=True)
    return df


def build_features(input_path, output_path, horizon=1):
    df = load_raw(input_path)
    df = add_derived_features(df)
    df = add_lookahead_target(df, horizon=horizon)
    df.to_csv(output_path, index=False)
    print(f"Built feature set: {df.shape[0]} rows, {df.shape[1]} columns")
    print(f"Athletes: {df['Athlete ID'].nunique()}")
    print(f"Same-day injury rate (raw 'injury' col): {df['injury'].mean():.3%}")
    print(f"Forward-looking target rate (horizon={horizon}d): "
          f"{df['injury_next_n_days'].mean():.3%}")
    return df


if __name__ == "__main__":
    os.makedirs(DATA_DIR, exist_ok=True)
    input_csv  = os.path.join(DATA_DIR, "day_approach_maskedID_timeseries.csv")
    output_csv = os.path.join(DATA_DIR, "features_real.csv")
    build_features(input_csv, output_csv, horizon=1)
