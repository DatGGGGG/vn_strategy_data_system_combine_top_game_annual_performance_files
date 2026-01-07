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

# Accept both:
# - st_webdownload_annual_game_performance_<ts>.csv
# - st_webdownload_annual_game_performance_<ts>_SNAPSHOT.csv
FILENAME_RE = re.compile(
    r"^st_webdownload_annual_game_performance_(\d+)(?:_SNAPSHOT)?\.csv$"
)


def extract_timestamp_from_filename(path: Path) -> int:
    m = FILENAME_RE.match(path.name)
    if not m:
        raise ValueError(f"Filename does not match expected pattern: {path.name}")
    return int(m.group(1))


def read_snapshot_csv(path: Path) -> pd.DataFrame:
    # Try common encodings in order
    for enc in ("utf-8", "utf-8-sig", "cp1252", "latin1"):
        try:
            df = pd.read_csv(path, encoding=enc)
            break
        except UnicodeDecodeError:
            df = None
    if df is None:
        raise UnicodeDecodeError(f"Could not decode {path} with common encodings")

    missing = [c for c in FIELDS if c not in df.columns]
    if missing:
        raise ValueError(f"{path.name} missing columns: {missing}")

    df = df[FIELDS].copy()
    df["unified_id"] = df["unified_id"].astype(str)
    df["year"] = pd.to_numeric(df["year"], errors="coerce").astype("Int64")

    return df


def combine_two_files(file_a: Path, file_b: Path) -> pd.DataFrame:
    ts_a = extract_timestamp_from_filename(file_a)
    ts_b = extract_timestamp_from_filename(file_b)

    df_a = read_snapshot_csv(file_a)
    df_b = read_snapshot_csv(file_b)

    df_a["__timestamp"] = ts_a
    df_b["__timestamp"] = ts_b

    combined = pd.concat([df_a, df_b], ignore_index=True)

    # newest wins for each (unified_id, year)
    combined = combined.sort_values(KEY_COLS + ["__timestamp"])
    combined = combined.drop_duplicates(subset=KEY_COLS, keep="last")

    # clean output
    combined = combined.sort_values(KEY_COLS).drop(columns=["__timestamp"]).reset_index(drop=True)
    return combined


def main():
    repo_root = Path(__file__).resolve().parent
    input_dir = repo_root / "input"
    output_dir = repo_root / "output"
    output_dir.mkdir(parents=True, exist_ok=True)

    # pick only files that match the naming pattern (snapshot or not)
    all_csvs = sorted(input_dir.glob("st_webdownload_annual_game_performance_*.csv"))
    files = [f for f in all_csvs if FILENAME_RE.match(f.name)]

    if len(files) != 2:
        raise SystemExit(
            f"Expected exactly 2 matching input files in {input_dir}, found {len(files)}:\n"
            + "\n".join([f.name for f in files])
        )

    out_df = combine_two_files(files[0], files[1])

    max_ts = max(extract_timestamp_from_filename(f) for f in files)
    out_path = output_dir / f"st_webdownload_annual_game_performance_{max_ts}.csv"

    out_df.to_csv(out_path, index=False, encoding="utf-8")
    print(f"✅ Wrote {len(out_df):,} rows to: {out_path}")


if __name__ == "__main__":
    main()
