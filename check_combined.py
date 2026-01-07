#!/usr/bin/env python3
import re
from pathlib import Path
import pandas as pd

FIELDS = [
    "unified_name",
    "unified_id",
    "unified_publisher_name",
    "year",
    "downloads",
    "revenue",
    "average_dau",
]
KEY_COLS = ["unified_id", "year"]
COMPARE_COLS = [c for c in FIELDS if c not in KEY_COLS]

# Accept both:
# - st_webdownload_annual_game_performance_<ts>.csv
# - st_webdownload_annual_game_performance_<ts>_SNAPSHOT.csv
FILENAME_RE = re.compile(
    r"^st_webdownload_annual_game_performance_(\d+)(?:_SNAPSHOT)?\.csv$"
)

def extract_timestamp(path: Path) -> int:
    m = FILENAME_RE.match(path.name)
    if not m:
        raise ValueError(f"Filename does not match expected pattern: {path.name}")
    return int(m.group(1))

def read_csv_robust(path: Path) -> pd.DataFrame:
    last_err = None
    for enc in ("utf-8", "utf-8-sig", "cp1252", "latin1"):
        try:
            df = pd.read_csv(path, encoding=enc)
            break
        except UnicodeDecodeError as e:
            last_err = e
            df = None
    if df is None:
        raise last_err

    missing = [c for c in FIELDS if c not in df.columns]
    if missing:
        raise ValueError(f"{path.name} missing columns: {missing}")

    df = df[FIELDS].copy()
    df["unified_id"] = df["unified_id"].astype(str)
    df["year"] = pd.to_numeric(df["year"], errors="coerce").astype("Int64")
    return df

def normalize_for_compare(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    # normalize strings (strip whitespace)
    for c in ["unified_name", "unified_publisher_name", "unified_id"]:
        out[c] = out[c].astype("string").str.strip()

    # normalize numerics
    for c in ["downloads", "revenue", "average_dau"]:
        out[c] = pd.to_numeric(out[c], errors="coerce")

    return out

def assert_no_duplicate_keys(df: pd.DataFrame, label: str):
    dup = df.duplicated(subset=KEY_COLS, keep=False)
    if dup.any():
        sample = df.loc[dup, KEY_COLS].head(10)
        raise AssertionError(
            f"{label} has duplicate keys on {KEY_COLS}. Sample:\n{sample}"
        )

def main():
    repo_root = Path(__file__).resolve().parent
    input_dir = repo_root / "input"
    output_dir = repo_root / "output"

    # Pick input files matching the pattern
    input_candidates = sorted(input_dir.glob("st_webdownload_annual_game_performance_*.csv"))
    input_files = [f for f in input_candidates if FILENAME_RE.match(f.name)]

    if len(input_files) < 2:
        raise SystemExit(
            f"Need at least 2 matching input files in {input_dir}, found {len(input_files)}"
        )

    # Choose earlier & latest by timestamp
    input_files_sorted = sorted(input_files, key=extract_timestamp)
    earlier_file = input_files_sorted[-2]
    latest_file = input_files_sorted[-1]

    # Output is named without _COMBINED in your repo
    latest_ts = extract_timestamp(latest_file)
    output_files = list(output_dir.glob(f"st_webdownload_annual_game_performance_{latest_ts}.csv"))
    if len(output_files) != 1:
        raise SystemExit(
            f"Expected exactly 1 output file named st_webdownload_annual_game_performance_{latest_ts}.csv "
            f"in {output_dir}, found {len(output_files)}"
        )
    out_file = output_files[0]

    print("Earlier input:", earlier_file.name)
    print("Latest  input:", latest_file.name)
    print("Output file  :", out_file.name)

    df_earlier = normalize_for_compare(read_csv_robust(earlier_file))
    df_latest = normalize_for_compare(read_csv_robust(latest_file))
    df_out = normalize_for_compare(read_csv_robust(out_file))

    # sanity: ensure unique keys
    assert_no_duplicate_keys(df_earlier, "Earlier input")
    assert_no_duplicate_keys(df_latest, "Latest input")
    assert_no_duplicate_keys(df_out, "Output")

    # --- Check 1a: Output contains all keys from latest
    keys_latest = set(map(tuple, df_latest[KEY_COLS].to_numpy()))
    keys_out = set(map(tuple, df_out[KEY_COLS].to_numpy()))
    missing_latest_keys = keys_latest - keys_out
    if missing_latest_keys:
        sample = list(missing_latest_keys)[:10]
        raise AssertionError(
            f"❌ Output is missing {len(missing_latest_keys)} keys from latest input. Sample: {sample}"
        )
    print(f"✅ Check 1a: Output contains ALL keys from latest input ({len(keys_latest):,} keys).")

    # --- Check 1b: For those keys, non-key fields match exactly
    df_latest_idx = df_latest.set_index(KEY_COLS).sort_index()
    df_out_latest_part = df_out.set_index(KEY_COLS).loc[df_latest_idx.index].sort_index()

    mism = (df_out_latest_part[COMPARE_COLS] != df_latest_idx[COMPARE_COLS]) & ~(
        df_out_latest_part[COMPARE_COLS].isna() & df_latest_idx[COMPARE_COLS].isna()
    )
    if mism.any().any():
        bad_keys = mism.any(axis=1)
        sample_keys = df_latest_idx.index[bad_keys][:10].tolist()
        raise AssertionError(
            f"❌ Some latest rows in output do not match latest input. Sample keys: {sample_keys}"
        )
    print("✅ Check 1b: Latest rows in output match latest input exactly (non-key fields).")

    # --- Check 2: Remaining output rows match earlier-only rows
    df_out_idx = df_out.set_index(KEY_COLS).sort_index()
    remaining_out = df_out_idx.loc[~df_out_idx.index.isin(df_latest_idx.index)].sort_index()

    df_earlier_idx = df_earlier.set_index(KEY_COLS).sort_index()
    expected_earlier_part = df_earlier_idx.loc[~df_earlier_idx.index.isin(df_latest_idx.index)].sort_index()

    remaining_keys = set(remaining_out.index.tolist())
    expected_keys = set(expected_earlier_part.index.tolist())

    if remaining_keys != expected_keys:
        missing = expected_keys - remaining_keys
        extra = remaining_keys - expected_keys
        msg = []
        if missing:
            msg.append(f"missing {len(missing)} keys (sample {list(missing)[:10]})")
        if extra:
            msg.append(f"extra {len(extra)} keys (sample {list(extra)[:10]})")
        raise AssertionError(
            "❌ Remaining output keys do not match expected earlier-only keys: " + "; ".join(msg)
        )

    print(f"✅ Check 2a: Remaining output keys match earlier-only keys ({len(expected_keys):,} keys).")

    # Compare row content (non-key fields)
    remaining_out = remaining_out.loc[expected_earlier_part.index]
    mism2 = (remaining_out[COMPARE_COLS] != expected_earlier_part[COMPARE_COLS]) & ~(
        remaining_out[COMPARE_COLS].isna() & expected_earlier_part[COMPARE_COLS].isna()
    )
    if mism2.any().any():
        bad_keys = mism2.any(axis=1)
        sample_keys = expected_earlier_part.index[bad_keys][:10].tolist()
        raise AssertionError(
            f"❌ Some earlier-only rows in output do not match earlier input. Sample keys: {sample_keys}"
        )

    print("✅ Check 2b: Remaining rows in output match earlier input exactly (non-key fields).")
    print("\n🎉 All checks passed.")

if __name__ == "__main__":
    main()
