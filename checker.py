#!/usr/bin/env python3
"""
Ridgeline Schools Weather Network — Data Quality Checker
=========================================================
Usage:
    python checker.py /path/to/data_pack

Outputs:
    flags.csv   in the current working directory (never inside the data pack)

Design philosophy:
    DETECT FIRST → INVESTIGATE SECOND → DECIDE LAST

    See assignment prompt and DECISIONS.md for full rationale.
"""

import os
import sys
import csv
import math
import re
import logging
import hashlib
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import pytz
from timezonefinder import TimezoneFinder
# pysolar is accurate but slow for row-by-row calls.
# We use our own vectorised solar elevation calculation below.


# ---------------------------------------------------------------------------
# LOGGING SETUP
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s  %(message)s",
    stream=sys.stdout,
)
log = logging.getLogger("checker")


# ---------------------------------------------------------------------------
# MODULE-LEVEL CONSTANTS  (never hardcode per-station values here)
# ---------------------------------------------------------------------------
REQUIRED_WEATHER_COLS = [
    "timestamp_utc", "temp_c", "rh_pct", "pressure_hpa",
    "wind_kmh", "wind_dir_deg", "rain_mm", "ghi_wm2",
]

REQUIRED_METADATA_COLS = [
    "station_id", "name", "lat", "lon", "elevation_m", "installed", "logger_interval_min",
]

FLAG_COLS = [
    "station_id", "channel", "start_utc", "end_utc", "issue", "action", "note",
]

# Screening thresholds — all justified with physical / assignment reasoning.
# Keep them loose and evidence-based; never invent narrow ranges.
TEMP_PHYSICAL_MIN = -89.2   # World record cold (°C) — anything colder is physically impossible
TEMP_PHYSICAL_MAX = 56.7    # World record hot (°C)

RH_MIN = 0.0
RH_MAX = 100.0              # > 100 is physically impossible

PRESSURE_PHYSICAL_MIN = 870.0   # hPa — sea-level minimum; will adapt per elevation
PRESSURE_PHYSICAL_MAX = 1084.8  # hPa — sea-level maximum

WIND_KMH_MIN = 0.0          # negative wind speed is impossible

RAIN_MM_MIN = 0.0           # negative rainfall is impossible

GHI_MIN = 0.0               # GHI below zero is physically impossible (sensors can read slightly negative)
GHI_NIGHTTIME_ELEV = -6.0   # degrees — solar elevation below this → true night
GHI_TWILIGHT_ELEV = 0.0     # degrees — transition zone
GHI_NIGHTTIME_TOLERANCE = 5.0  # W/m² — small tolerance for near-zero sensor noise at night
GHI_NIGHTTIME_SUBSTANTIAL = 25.0  # W/m² — above this at night is a substantial anomaly
CLOCK_OFFSET_THRESHOLD_S = 60   # seconds — initial GPS clock screening threshold

CONSTANT_RUN_MINUTES = 90   # minutes — flag if a channel is stuck for >= this duration


# ---------------------------------------------------------------------------
# FLAG ACCUMULATOR
# ---------------------------------------------------------------------------
_flags = []

def add_flag(
    station_id: str,
    channel: str,
    start_utc,
    end_utc,
    issue: str,
    action: str,
    note: str,
):
    """
    Add one quality flag to the global flag list.

    Parameters
    ----------
    station_id  : Station identifier (e.g. 'S01') or 'all'.
    channel     : Weather column name, 'all', or 'metadata'.
    start_utc   : datetime or None — start of the affected period.
    end_utc     : datetime or None — end of the affected period.
    issue       : Short description of the problem.
    action      : Must be exactly 'exclude', 'correct', or 'keep'.
    note        : One evidence-based sentence.
    """
    assert action in ("exclude", "correct", "keep"), f"Invalid action: {action!r}"

    # Format timestamps as YYYY-MM-DD HH:MM or leave blank
    def fmt(ts):
        if ts is None:
            return ""
        if isinstance(ts, str):
            return ts
        return ts.strftime("%Y-%m-%d %H:%M")

    _flags.append({
        "station_id": station_id,
        "channel": channel,
        "start_utc": fmt(start_utc),
        "end_utc": fmt(end_utc),
        "issue": issue,
        "action": action,
        "note": note,
    })


def export_flags(output_path: str):
    """Write flags.csv to output_path with the exact seven required columns."""
    with open(output_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=FLAG_COLS)
        writer.writeheader()
        for row in _flags:
            # Safety: only write the seven required columns
            writer.writerow({k: row[k] for k in FLAG_COLS})
    log.info(f"Wrote {len(_flags)} flags to {output_path}")


# ---------------------------------------------------------------------------
# HELPER: TIMEZONE AND LOCAL TIME
# ---------------------------------------------------------------------------
_tf = TimezoneFinder()

def get_timezone(lat: float, lon: float) -> Optional[pytz.BaseTzInfo]:
    """
    Look up the IANA timezone for given coordinates.
    Returns a pytz timezone object, or None if lookup fails.
    """
    tz_name = _tf.timezone_at(lat=lat, lng=lon)
    if tz_name is None:
        return None
    return pytz.timezone(tz_name)


def utc_to_local(dt_utc: datetime, tz) -> datetime:
    """
    Convert a naive UTC datetime to local time for the given pytz timezone.
    dt_utc should be naive (no tzinfo) — treat it as UTC.
    """
    dt_aware = pytz.utc.localize(dt_utc)
    return dt_aware.astimezone(tz)


def local_to_utc(dt_local: datetime, tz) -> datetime:
    """
    Convert a naive local datetime to a naive UTC datetime.
    Ambiguous or non-existent times (DST boundaries) will raise or use is_dst=False.
    """
    dt_aware = tz.localize(dt_local, is_dst=False)
    return dt_aware.astimezone(pytz.utc).replace(tzinfo=None)


# ---------------------------------------------------------------------------
# HELPER: SOLAR ELEVATION (vectorised, fast)
# ---------------------------------------------------------------------------

def solar_elevation_vectorised(timestamps_utc: list, lat: float, lon: float) -> list:
    """
    Compute solar elevation (degrees) for a list of naive UTC datetimes,
    for a fixed station at (lat, lon).

    Uses the standard NOAA solar calculation (Spencer 1971 / Duffie & Beckman).
    Accurate to ~±0.1° — sufficient for nighttime/twilight screening.

    Returns a list of elevation values (degrees), same length as timestamps_utc.
    Negative = below horizon.

    Why not pysolar row-by-row?  pysolar is accurate but slow (~50ms/call);
    for 6000 rows × 8 stations = 48000 calls that is impractically slow.
    This vectorised formula runs in milliseconds.
    """
    lat_r = math.radians(lat)
    elevations = []

    for dt in timestamps_utc:
        # Day-of-year (1-indexed)
        doy = dt.timetuple().tm_yday
        # Fractional hour in UTC
        hour_utc = dt.hour + dt.minute / 60.0 + dt.second / 3600.0

        # Solar declination (Spencer 1971) in radians
        B = 2 * math.pi * (doy - 1) / 365.0
        decl = (0.006918
                - 0.399912 * math.cos(B)
                + 0.070257 * math.sin(B)
                - 0.006758 * math.cos(2 * B)
                + 0.000907 * math.sin(2 * B)
                - 0.002697 * math.cos(3 * B)
                + 0.00148  * math.sin(3 * B))

        # Equation of time in minutes (Spencer 1971)
        eot = (0.000075
               + 0.001868 * math.cos(B)
               - 0.032077 * math.sin(B)
               - 0.014615 * math.cos(2 * B)
               - 0.04089  * math.sin(2 * B)) * 229.18

        # True solar time in hours
        tst = hour_utc + lon / 15.0 + eot / 60.0

        # Hour angle in radians (0 at solar noon; negative before noon)
        ha = math.radians((tst - 12.0) * 15.0)

        # Solar elevation
        sin_elev = (math.sin(lat_r) * math.sin(decl)
                    + math.cos(lat_r) * math.cos(decl) * math.cos(ha))
        # Clamp to [-1, 1] for safety before asin
        sin_elev = max(-1.0, min(1.0, sin_elev))
        elev = math.degrees(math.asin(sin_elev))
        elevations.append(elev)

    return elevations


# ---------------------------------------------------------------------------
# HELPER: ROBUST STATISTICS (station-specific)
# ---------------------------------------------------------------------------

def robust_stats(series: pd.Series):
    """
    Return (median, iqr, lower_fence, upper_fence) for a numeric series,
    using 1.5 * IQR as the standard Tukey fence.

    Why IQR and not std?  Weather data is often skewed (e.g. wind speed, rainfall).
    IQR is not distorted by the very extremes we want to detect.
    """
    q25 = series.quantile(0.25)
    q75 = series.quantile(0.75)
    iqr = q75 - q25
    median = series.median()
    lower = q25 - 1.5 * iqr
    upper = q75 + 1.5 * iqr
    return median, iqr, lower, upper


# ---------------------------------------------------------------------------
# HELPER: CIRCULAR WIND DIRECTION DIFFERENCE
# ---------------------------------------------------------------------------

def circular_diff(new_deg: float, old_deg: float) -> float:
    """
    Return the signed circular difference (new - old) in degrees, in the range (-180, 180].
    Example: 350° → 10° gives +20°, not -340°.
    """
    return ((new_deg - old_deg + 180) % 360) - 180


# ---------------------------------------------------------------------------
# HELPER: NMEA CHECKSUM VALIDATION
# ---------------------------------------------------------------------------

def nmea_checksum_valid(sentence: str) -> bool:
    """
    Validate the NMEA 0183 checksum.
    Format: $<data>*<HH>  where HH is XOR of all chars between $ and *
    Returns True if checksum matches, False otherwise.
    """
    try:
        if "*" not in sentence:
            return False
        body, check_str = sentence.rsplit("*", 1)
        body = body.lstrip("$")
        expected = int(check_str[:2], 16)
        actual = 0
        for ch in body:
            actual ^= ord(ch)
        return actual == expected
    except Exception:
        return False


# ---------------------------------------------------------------------------
# HELPER: NMEA COORDINATE CONVERSION
# ---------------------------------------------------------------------------

def nmea_to_decimal(coord_str: str, hemisphere: str) -> Optional[float]:
    """
    Convert NMEA-style DDMM.MMMM (or DDDMM.MMMM) coordinate to decimal degrees.
    hemisphere: 'N', 'S', 'E', or 'W'

    NMEA format: degrees are the integer part before the last two digit-minutes.
    E.g. 3953.6752 → 39° 53.6752' → 39 + 53.6752/60 = 39.8946°
    """
    try:
        val = float(coord_str)
        # degrees = integer part of val / 100
        degrees = int(val / 100)
        minutes = val - degrees * 100
        decimal = degrees + minutes / 60.0
        if hemisphere in ("S", "W"):
            decimal = -decimal
        return decimal
    except Exception:
        return None


# ---------------------------------------------------------------------------
# HELPER: HAVERSINE DISTANCE (km)
# ---------------------------------------------------------------------------

def haversine_km(lat1, lon1, lat2, lon2) -> float:
    """
    Returns the great-circle distance in km between two lat/lon points.
    Used to compare GPS fix position with registered station coordinates.
    """
    R = 6371.0  # Earth radius in km
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2) ** 2
    return 2 * R * math.asin(math.sqrt(a))


# ---------------------------------------------------------------------------
# HELPER: MAINTENANCE MATCHING
# ---------------------------------------------------------------------------

def parse_maintenance_log(maint_path: str) -> list:
    """
    Parse the maintenance log markdown file into a list of dicts:
        {date, station_id, raw_text}

    The log format is: YYYY-MM-DD  SXX  <text>
    Times mentioned in the text are extracted separately where needed.
    """
    entries = []
    if not os.path.isfile(maint_path):
        return entries
    with open(maint_path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            # Match lines like: 2025-03-21  S02  Some text...
            m = re.match(r"^(\d{4}-\d{2}-\d{2})\s+(S\d+)\s+(.+)$", line)
            if m:
                try:
                    date = datetime.strptime(m.group(1), "%Y-%m-%d").date()
                except ValueError:
                    continue
                entries.append({
                    "date": date,
                    "station_id": m.group(2),
                    "raw_text": m.group(3).strip(),
                })
    return entries


def find_maintenance_entries(maint_entries: list, station_id: str) -> list:
    """Return all maintenance entries for a given station."""
    return [e for e in maint_entries if e["station_id"] == station_id]


def extract_local_hour(text: str) -> Optional[int]:
    """
    Try to extract an approximate hour from free-text like 'around 11 am' or '10 am'.
    Returns hour in 24-hour format, or None if not found.
    This is used for maintenance-to-UTC conversion where only a rough time is given.
    """
    text = text.lower()
    m = re.search(r"\baround?\s*(\d{1,2})\s*(am|pm)\b", text)
    if m:
        hour = int(m.group(1))
        period = m.group(2)
        if period == "pm" and hour != 12:
            hour += 12
        elif period == "am" and hour == 12:
            hour = 0
        return hour
    return None


# ---------------------------------------------------------------------------
# FILE DISCOVERY
# ---------------------------------------------------------------------------

def discover_files(pack_path: str, station_ids: list = None):
    """
    Discover all required files in the data pack.

    Supports both flat layout (all files in root) and nested layout
    (data/ for CSVs, gps/ for NMEA files).

    If `station_ids` is provided (a list of canonical IDs from stations.csv),
    matching is done case-insensitively against those IDs. The canonical
    spelling from stations.csv is used in all returned dictionaries.
    Files whose stems do not match any station ID are reported as unexpected.

    If `station_ids` is None (pre-metadata discovery is not supported — this
    function should always be called with station_ids after metadata is loaded).

    Ambiguous metadata IDs that differ only by case are detected and reported.

    Returns a dict:
        {
          'stations_csv': path or None,
          'readme': path or None,
          'maintenance_log': path or None,
          'weather_files': {canonical_station_id: path, ...},
          'gps_files': {canonical_station_id: path, ...},
          'unexpected_files': [path, ...],
        }
    """
    pack = Path(pack_path)
    result = {
        "stations_csv": None,
        "readme": None,
        "maintenance_log": None,
        "weather_files": {},
        "gps_files": {},
        "unexpected_files": [],
    }

    # Anchor file stems (uppercase) to never treat as station data files
    ANCHOR_STEMS = {"STATIONS", "README", "MAINTENANCE_LOG", "FLAGS"}

    # --- Locate anchor files ---
    for candidate in pack.glob("stations.csv"):
        result["stations_csv"] = str(candidate)
    for candidate in pack.glob("README.md"):
        result["readme"] = str(candidate)
    for candidate in pack.glob("maintenance_log.md"):
        result["maintenance_log"] = str(candidate)

    # Build a lookup: uppercase(id) -> canonical_id, for case-insensitive matching.
    # Detect ambiguous IDs that differ only by case.
    if station_ids is not None:
        upper_to_canonical = {}
        for cid in station_ids:
            upper = str(cid).strip().upper()
            if upper in upper_to_canonical:
                result["unexpected_files"].append(
                    f"[AMBIGUOUS_METADATA_ID] '{upper_to_canonical[upper]}' and '{cid}' "
                    "differ only by case in stations.csv; file matching is ambiguous."
                )
            else:
                upper_to_canonical[upper] = str(cid).strip()
    else:
        upper_to_canonical = {}  # empty — every file will be unexpected

    WEATHER_EXTS = {".csv", ".xlsx"}
    GPS_EXTS = {".nmea"}

    # --- Locate weather files (CSV or XLSX) ---
    # Nested (data/) searched before flat (root); within each dir sorted for determinism.
    weather_dirs = [pack / "data", pack]
    for d in weather_dirs:
        if not d.is_dir():
            continue
        for f in sorted(d.iterdir()):
            if f.is_dir():
                continue
            upper_stem = f.stem.upper()
            ext = f.suffix.lower()

            if upper_stem in ANCHOR_STEMS:
                continue

            if ext in WEATHER_EXTS:
                if upper_stem not in upper_to_canonical:
                    # No matching metadata entry — unexpected (both nested and flat layouts)
                    result["unexpected_files"].append(str(f))
                    continue
                canonical = upper_to_canonical[upper_stem]
                if canonical not in result["weather_files"]:
                    result["weather_files"][canonical] = str(f)
                else:
                    # Duplicate file for the same station
                    result["unexpected_files"].append(str(f))
            else:
                # Unsupported extension inside the data/ subdirectory
                if d == pack / "data":
                    result["unexpected_files"].append(str(f))

    # --- Locate GPS NMEA files ---
    gps_dirs = [pack / "gps", pack]
    for d in gps_dirs:
        if not d.is_dir():
            continue
        for f in sorted(d.iterdir()):
            if f.is_dir():
                continue
            upper_stem = f.stem.upper()
            ext = f.suffix.lower()

            if upper_stem in ANCHOR_STEMS:
                continue

            if ext in GPS_EXTS:
                if upper_stem not in upper_to_canonical:
                    # No matching metadata entry — unexpected (both nested and flat layouts)
                    result["unexpected_files"].append(str(f))
                    continue
                canonical = upper_to_canonical[upper_stem]
                if canonical not in result["gps_files"]:
                    result["gps_files"][canonical] = str(f)
                else:
                    result["unexpected_files"].append(str(f))
            else:
                if d == pack / "gps":
                    result["unexpected_files"].append(str(f))

    return result


# ---------------------------------------------------------------------------
# METADATA VALIDATION
# ---------------------------------------------------------------------------

def _parse_logger_interval(raw_value) -> Optional[int]:
    """
    Parse logger_interval_min as a finite, positive, whole-number minute interval.
    Returns an int on success, or None if missing/non-numeric/non-finite/fractional/<=0.
    """
    raw_str = str(raw_value if raw_value is not None else "").strip()
    try:
        parsed = float(raw_str)
    except (ValueError, TypeError):
        return None
    if not math.isfinite(parsed) or parsed <= 0 or not parsed.is_integer():
        return None
    return int(parsed)


def load_station_metadata(stations_csv_path: str) -> Optional[pd.DataFrame]:
    """
    Load and validate stations.csv.
    Returns a DataFrame (one row per station) or None on failure.
    Flags are added for any metadata problems detected.
    """
    if not os.path.isfile(stations_csv_path):
        add_flag("all", "metadata", None, None,
                 "stations.csv not found",
                 "exclude",
                 "The stations metadata file is missing; no stations can be processed.")
        return None

    try:
        df = pd.read_csv(stations_csv_path, dtype=str)
    except Exception as e:
        add_flag("all", "metadata", None, None,
                 "stations.csv unreadable",
                 "exclude",
                 f"Could not read stations.csv: {e}")
        return None

    if df.empty:
        add_flag("all", "metadata", None, None,
                 "stations.csv is empty",
                 "exclude",
                 "stations.csv contains no data rows.")
        return None

    # --- Check required columns ---
    missing_cols = [c for c in REQUIRED_METADATA_COLS if c not in df.columns]
    if missing_cols:
        add_flag("all", "metadata", None, None,
                 f"stations.csv missing columns: {missing_cols}",
                 "exclude",
                 f"Required metadata columns are absent: {missing_cols}. "
                 "Some checks cannot be performed.")

    # --- Blank / missing station IDs ---
    # Must run before duplicate-ID and per-row checks so that rows without an
    # identifiable station_id are dropped early and do not pollute downstream logic.
    if "station_id" in df.columns:
        # A station_id is blank when it is NaN (pandas reads missing cells as NaN)
        # or when its string representation strips to an empty string.
        blank_mask = df["station_id"].isna() | (df["station_id"].astype(str).str.strip() == "")
        blank_rows = (df.index[blank_mask] + 2).tolist()  # +2: 1-based + header row
        if blank_rows:
            add_flag("all", "metadata", None, None,
                     f"Blank station_id in stations.csv rows: {blank_rows}",
                     "exclude",
                     f"Row(s) {blank_rows} in stations.csv have an empty or missing "
                     "station_id and cannot be matched to weather/GPS files; "
                     "these rows are excluded from processing.")
            df = df[~blank_mask].reset_index(drop=True)

    # --- Duplicate station IDs ---
    if "station_id" in df.columns:
        dup_ids = df["station_id"][df["station_id"].duplicated()].tolist()
        if dup_ids:
            add_flag("all", "metadata", None, None,
                     f"Duplicate station IDs in stations.csv: {dup_ids}",
                     "exclude",
                     f"Station IDs must be unique; duplicates found: {dup_ids}.")

    # --- Per-row validation ---
    for _, row in df.iterrows():
        sid = str(row.get("station_id", "UNKNOWN")).strip()

        # Latitude
        try:
            lat = float(row["lat"])
            if not (-90 <= lat <= 90):
                add_flag(sid, "metadata", None, None,
                         "Latitude out of range",
                         "exclude",
                         f"Latitude {lat} is outside the valid range [-90, 90].")
        except (ValueError, KeyError):
            add_flag(sid, "metadata", None, None,
                     "Latitude missing or non-numeric",
                     "exclude",
                     "Latitude is missing or not a valid number; timezone and solar checks cannot run.")

        # Longitude
        try:
            lon = float(row["lon"])
            if not (-180 <= lon <= 180):
                add_flag(sid, "metadata", None, None,
                         "Longitude out of range",
                         "exclude",
                         f"Longitude {lon} is outside the valid range [-180, 180].")
        except (ValueError, KeyError):
            add_flag(sid, "metadata", None, None,
                     "Longitude missing or non-numeric",
                     "exclude",
                     "Longitude is missing or not a valid number.")

        # Elevation
        try:
            elev = float(row["elevation_m"])
            if elev < -500 or elev > 9000:
                add_flag(sid, "metadata", None, None,
                         "Elevation implausible",
                         "keep",
                         f"Elevation {elev} m is outside the plausible range (-500 to 9000 m); "
                         "pressure comparisons should be treated cautiously.")
        except (ValueError, KeyError):
            add_flag(sid, "metadata", None, None,
                     "Elevation missing or non-numeric",
                     "keep",
                     "Elevation is missing; station-pressure context is unavailable.")

        # Installation date
        try:
            datetime.strptime(str(row["installed"]).strip(), "%Y-%m-%d")
        except (ValueError, KeyError):
            add_flag(sid, "metadata", None, None,
                     "Invalid installation date",
                     "keep",
                     f"Could not parse installed date '{row.get('installed', '')}'; "
                     "coverage-start checks may be inaccurate.")

        # Logger interval: must be numeric, finite, positive, whole-number minutes
        raw_interval = str(row.get("logger_interval_min", "")).strip()
        if _parse_logger_interval(raw_interval) is None:
            add_flag(
                sid, "metadata", None, None,
                "Logger interval missing or invalid",
                "keep",
                f"logger_interval_min value '{raw_interval}' is missing, non-numeric, "
                "non-finite, fractional, or non-positive; interval-dependent checks "
                "(missing intervals, coverage, constant runs, and single-interval "
                "temperature jumps) cannot be performed."
            )

    return df


# ---------------------------------------------------------------------------
# WEATHER FILE LOADING
# ---------------------------------------------------------------------------

def load_weather_file(path: str) -> Optional[pd.DataFrame]:
    """
    Load a weather CSV or XLSX file into a DataFrame.
    Returns None if the file cannot be loaded or is empty.

    Does NOT sort or modify the data at load time.
    The original row order is preserved for out-of-order detection.
    """
    ext = Path(path).suffix.lower()
    try:
        if ext == ".csv":
            df = pd.read_csv(path, dtype=str)
        elif ext in (".xlsx",):
            df = pd.read_excel(path, dtype=str)
        else:
            return None
    except Exception as e:
        log.warning(f"Cannot load {path}: {e}")
        return None

    if df.empty:
        return None

    return df


def validate_weather_schema(df: pd.DataFrame, station_id: str) -> bool:
    """
    Check that the DataFrame has all the required weather columns.
    Flags and returns False if columns are missing.
    """
    missing = [c for c in REQUIRED_WEATHER_COLS if c not in df.columns]
    if missing:
        add_flag(station_id, "all", None, None,
                 f"Missing weather columns: {missing}",
                 "exclude",
                 f"The weather file for {station_id} is missing required columns: {missing}. "
                 "Affected channels cannot be checked.")
        return False

    extra = [c for c in df.columns if c not in REQUIRED_WEATHER_COLS]
    if extra:
        log.info(f"{station_id}: unexpected weather columns (not flagged): {extra}")

    return True


# ---------------------------------------------------------------------------
# TIMESTAMP VALIDATION
# ---------------------------------------------------------------------------

def check_timestamps(
    df: pd.DataFrame,
    station_id: str,
    logger_interval_min: Optional[int],
    pack_start: Optional[datetime],
    pack_end: Optional[datetime],
    installed: Optional[datetime],
    gps_clock_info: Optional[dict] = None,
) -> pd.DataFrame:
    """
    Perform all timestamp checks on a weather DataFrame.

    Checks (in order):
    A. Invalid/unparseable timestamps → rows dropped from returned df
    B. Chronological order
    C. Duplicate timestamps (identical vs conflicting)
    D. Missing intervals
    E. Unexpected intervals
    F. Beginning/end coverage

    Returns a copy of df with:
      - 'ts' column: parsed datetime (NaT for invalid rows)
      - 'row_num' column: original 1-based row index (for traceability)

    Does NOT sort or reorder. The returned df preserves original order.
    """
    df = df.copy()
    df["row_num"] = range(1, len(df) + 1)

    # --- A. Parse timestamps ---
    parsed = []
    for idx, row in df.iterrows():
        raw = str(row["timestamp_utc"]).strip()
        try:
            ts = datetime.strptime(raw, "%Y-%m-%d %H:%M")
            parsed.append(ts)
        except ValueError:
            parsed.append(pd.NaT)
    df["ts"] = parsed

    # Flag unparseable timestamps
    bad_ts = df[df["ts"].isna()]
    if not bad_ts.empty:
        add_flag(station_id, "timestamp_utc",
                 None, None,
                 f"{len(bad_ts)} unparseable timestamp(s)",
                 "exclude",
                 f"{len(bad_ts)} row(s) have timestamps that could not be parsed "
                 f"as YYYY-MM-DD HH:MM (e.g. row {bad_ts['row_num'].iloc[0]}: "
                 f"'{df.loc[bad_ts.index[0], 'timestamp_utc']}'). These rows are excluded.")

    # Keep only valid timestamps for further checks
    valid = df[df["ts"].notna()].copy()

    if valid.empty:
        add_flag(station_id, "timestamp_utc", None, None,
                 "No valid timestamps",
                 "exclude",
                 "All timestamps are unparseable; no further checks can be performed.")
        return df

    # --- B. Chronological order ---
    # Check in ORIGINAL row order (before any sort)
    ts_list = valid["ts"].tolist()
    out_of_order = []
    for i in range(1, len(ts_list)):
        if ts_list[i] < ts_list[i - 1]:
            out_of_order.append((valid.iloc[i]["row_num"], ts_list[i]))
    if out_of_order:
        add_flag(station_id, "timestamp_utc",
                 out_of_order[0][1], out_of_order[-1][1],
                 f"Out-of-order timestamps ({len(out_of_order)} occurrence(s))",
                 "correct",
                 f"{len(out_of_order)} row(s) appear out of chronological sequence "
                 f"in the original file. Example: row {out_of_order[0][0]} has timestamp "
                 f"{out_of_order[0][1].strftime('%Y-%m-%d %H:%M')} following a later record. "
                 "Records can be re-sorted chronologically without data loss if no ambiguity exists.")

    # Sort for gap/duplicate analysis (we keep original df unsorted)
    sorted_valid = valid.sort_values("ts").copy()

    # Track timestamps excluded as conflicting duplicates so channel checks
    # do not generate secondary anomaly flags on ambiguous overlap rows.
    df["conflicting_dup"] = False

    # --- C. Duplicate timestamps ---
    dup_mask = sorted_valid.duplicated(subset=["ts"], keep=False)
    if dup_mask.any():
        dup_groups = sorted_valid[dup_mask].groupby("ts")
        identical_count = 0
        conflicting_starts = []
        conflicting_ends = []

        for ts_val, group in dup_groups:
            # Compare all data columns (not ts or row_num) across duplicates
            data_cols = [c for c in REQUIRED_WEATHER_COLS if c != "timestamp_utc"]
            rows_data = group[data_cols].values.tolist()
            all_same = all(r == rows_data[0] for r in rows_data[1:])

            if all_same:
                identical_count += 1
            else:
                conflicting_starts.append(ts_val)
                conflicting_ends.append(ts_val)

        if identical_count > 0:
            add_flag(station_id, "timestamp_utc",
                     None, None,
                     f"{identical_count} identical duplicate timestamp(s)",
                     "correct",
                     f"{identical_count} timestamp(s) have exact duplicate rows (same values on all channels). "
                     "One copy can be retained deterministically; duplicates should be dropped.")

        if conflicting_starts:
            conflicting_set = set(conflicting_starts)
            df["conflicting_dup"] = df["ts"].isin(conflicting_set)
            ts_start = min(conflicting_starts)
            ts_end = max(conflicting_ends)
            add_flag(station_id, "timestamp_utc",
                     ts_start, ts_end,
                     f"{len(conflicting_starts)} conflicting duplicate timestamp(s)",
                     "exclude",
                     f"{len(conflicting_starts)} timestamp(s) have multiple rows with different values. "
                     "It is not possible to determine which observation is correct; "
                     f"all copies of the conflicting timestamps from {ts_start.strftime('%Y-%m-%d %H:%M')} "
                     f"to {ts_end.strftime('%Y-%m-%d %H:%M')} are excluded.")

    # --- D & E. Missing intervals and unexpected gaps ---
    # Skip interval-based gap and coverage checks if logger_interval_min is unknown
    if logger_interval_min is None or logger_interval_min <= 0:
        log.warning(
            f"{station_id}: logger_interval_min is unknown/invalid; "
            "skipping missing-interval, unexpected-gap, and coverage checks."
        )
        return df

    # Use deduplicated, sorted timestamps
    dedup = sorted_valid.drop_duplicates(subset=["ts"]).sort_values("ts")
    ts_sorted = dedup["ts"].tolist()

    interval = timedelta(minutes=logger_interval_min)
    missing_start = None
    missing_end = None
    missing_count_total = 0

    for i in range(1, len(ts_sorted)):
        t_prev = ts_sorted[i - 1]
        t_curr = ts_sorted[i]
        diff = t_curr - t_prev
        diff_min = diff.total_seconds() / 60

        if diff == interval:
            # Normal — flush any open missing run
            if missing_start is not None:
                add_flag(station_id, "timestamp_utc",
                         missing_start, missing_end,
                         f"{missing_count_total} missing interval(s)",
                         "keep",
                         f"{missing_count_total} expected {logger_interval_min}-min interval(s) are absent. "
                         f"Gap from {(missing_start - interval).strftime('%Y-%m-%d %H:%M')} "
                         f"to {(missing_end + interval).strftime('%Y-%m-%d %H:%M')} "
                         f"(neighbouring actual records). No data can be fabricated for missing intervals.")
                missing_start = None
                missing_end = None
                missing_count_total = 0
            continue

        if diff > interval and diff_min % logger_interval_min == 0:
            # Exact multiple → missing records
            n_missing = int(diff_min / logger_interval_min) - 1
            # First missing expected timestamp
            first_missing = t_prev + interval
            last_missing = t_curr - interval
            if missing_start is None:
                missing_start = first_missing
            missing_end = last_missing
            missing_count_total += n_missing
        else:
            # Flush any open missing run first
            if missing_start is not None:
                add_flag(station_id, "timestamp_utc",
                         missing_start, missing_end,
                         f"{missing_count_total} missing interval(s)",
                         "keep",
                         f"{missing_count_total} expected {logger_interval_min}-min interval(s) are absent. "
                         f"Gap from {(missing_start - interval).strftime('%Y-%m-%d %H:%M')} "
                         f"to {(missing_end + interval).strftime('%Y-%m-%d %H:%M')}.")
                missing_start = None
                missing_end = None
                missing_count_total = 0

            # Unexpected interval
            expected_next = t_prev + interval
            add_flag(station_id, "timestamp_utc",
                     t_prev, t_curr,
                     f"Unexpected interval ({diff_min:.0f} min, expected {logger_interval_min} min)",
                     "keep",
                     f"The gap from {t_prev.strftime('%Y-%m-%d %H:%M')} to "
                     f"{t_curr.strftime('%Y-%m-%d %H:%M')} is {diff_min:.0f} min, "
                     f"which is not a multiple of the {logger_interval_min}-min logging interval. "
                     f"Expected next record: {expected_next.strftime('%Y-%m-%d %H:%M')}. "
                     "Cannot classify as simple missing records.")

    # Flush trailing missing run
    if missing_start is not None:
        add_flag(station_id, "timestamp_utc",
                 missing_start, missing_end,
                 f"{missing_count_total} missing interval(s)",
                 "keep",
                 f"{missing_count_total} expected {logger_interval_min}-min interval(s) are absent. "
                 f"Gap from {(missing_start - interval).strftime('%Y-%m-%d %H:%M')} "
                 f"to {(missing_end + interval).strftime('%Y-%m-%d %H:%M')}.")

    # --- F. Coverage at beginning and end ---
    if pack_start is None or pack_end is None:
        log.warning(
            f"{station_id}: pack period is unavailable; "
            "skipping coverage-boundary checks."
        )
        return df

    # Determine when this station should start sending data
    expected_start = pack_start
    if installed is not None and installed > pack_start:
        expected_start = installed
        # Round up to the next logging interval
        mins_past = expected_start.minute % logger_interval_min
        if mins_past:
            expected_start += timedelta(minutes=(logger_interval_min - mins_past))
        expected_start = expected_start.replace(second=0, microsecond=0)

    actual_start = ts_sorted[0]
    actual_end = ts_sorted[-1]

    # Beginning coverage
    if actual_start > expected_start + interval:
        n_missing = int((actual_start - expected_start).total_seconds() / 60 / logger_interval_min)
        add_flag(station_id, "timestamp_utc",
                 expected_start, actual_start - interval,
                 f"Missing records at start ({n_missing} interval(s))",
                 "keep",
                 f"Station data begins at {actual_start.strftime('%Y-%m-%d %H:%M')} UTC "
                 f"but was expected from {expected_start.strftime('%Y-%m-%d %H:%M')} UTC "
                 f"({n_missing} expected intervals absent).")

    # End coverage
    # If the station has a confirmed GPS clock jump, evaluate end coverage using
    # the GPS-adjusted working timestamp (without altering original timestamps).
    effective_end = actual_end
    unreliable_jump_at_end = False
    if gps_clock_info and gps_clock_info.get("jump_detected"):
        jump_dt = gps_clock_info.get("jump_dt")
        post_offset_s = gps_clock_info.get("post_jump_offset_s")
        reliable = gps_clock_info.get("reliable_correction", False)
        if jump_dt is not None and actual_end >= jump_dt:
            if reliable and post_offset_s is not None:
                effective_end = actual_end - timedelta(seconds=round(post_offset_s))
            else:
                unreliable_jump_at_end = True

    if effective_end < pack_end - interval:
        if unreliable_jump_at_end:
            add_flag(station_id, "timestamp_utc",
                     actual_end + interval, pack_end,
                     "End-of-period coverage uncertain due to uncorrectable GPS clock jump",
                     "keep",
                     f"Station logger timestamps end at {actual_end.strftime('%Y-%m-%d %H:%M')} UTC "
                     f"(pack runs to {pack_end.strftime('%Y-%m-%d %H:%M')} UTC), after a GPS clock jump "
                     "without a consistent post-jump offset; end coverage cannot be reliably confirmed.")
        else:
            n_missing = int((pack_end - effective_end).total_seconds() / 60 / logger_interval_min)
            add_flag(station_id, "timestamp_utc",
                     effective_end + interval, pack_end,
                     f"Missing records at end ({n_missing} interval(s))",
                     "keep",
                     f"Station data ends at {effective_end.strftime('%Y-%m-%d %H:%M')} UTC "
                     f"but the pack runs to {pack_end.strftime('%Y-%m-%d %H:%M')} UTC "
                     f"({n_missing} expected intervals absent after last record).")

    return df


# ---------------------------------------------------------------------------
# GPS VALIDATION
# ---------------------------------------------------------------------------

def check_gps(
    nmea_path: str,
    station_id: str,
    reg_lat: float,
    reg_lon: float,
    reg_elev: float,
    tz,
):
    """
    Parse and validate the GPS/NMEA file for one station.

    Checks performed:
    - NMEA sentence formatting and checksum
    - RMC validity status ('A' vs 'V')
    - GGA fix quality and satellite count
    - Coordinate conversion and range
    - Distance from registered station location
    - GPS altitude vs registered elevation (supporting evidence only)
    - GPS clock vs logger clock (60-second threshold)
    """
    if not os.path.isfile(nmea_path):
        add_flag(station_id, "metadata", None, None,
                 "GPS NMEA file not found",
                 "keep",
                 f"No NMEA file was found for {station_id}; GPS clock and position checks cannot be performed.")
        return None

    # Maximum distance (km) before flagging a position discrepancy.
    # We use 1 km as a reasonable threshold for a fixed station.
    # A fixed station should not move; minor GPS scatter is expected.
    MAX_POSITION_KM = 1.0

    lines = []
    try:
        with open(nmea_path, encoding="utf-8", errors="replace") as fh:
            lines = fh.readlines()
    except Exception as e:
        add_flag(station_id, "metadata", None, None,
                 "GPS file unreadable",
                 "keep",
                 f"Could not read NMEA file for {station_id}: {e}")
        return None

    malformed_count = 0
    invalid_fix_count = 0
    offsets_seconds = []        # List of (logger_dt, offset_s) for clock analysis
    positions = []              # List of (logger_dt, lat, lon) for position analysis
    gga_altitudes = []          # List of float altitudes from GGA

    # Parse each line: format is  "logger_timestamp,NMEA_sentence"
    for line_num, line in enumerate(lines, start=1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue

        # Split on first comma to get logger timestamp and NMEA sentence
        parts = line.split(",", 1)
        if len(parts) < 2:
            malformed_count += 1
            continue

        logger_ts_str = parts[0].strip()
        nmea_raw = parts[1].strip()

        # Parse logger timestamp (format: YYYY-MM-DD HH:MM:SS or YYYY-MM-DD HH:MM)
        logger_dt = None
        for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M"):
            try:
                logger_dt = datetime.strptime(logger_ts_str, fmt)
                break
            except ValueError:
                continue
        if logger_dt is None:
            malformed_count += 1
            continue

        # Validate NMEA sentence type
        if not nmea_raw.startswith("$GPRMC") and not nmea_raw.startswith("$GPGGA"):
            # Unrecognised sentence type — not necessarily an error, but note it
            continue

        # Validate NMEA checksum
        if not nmea_checksum_valid(nmea_raw):
            malformed_count += 1
            continue

        fields = nmea_raw.split("*")[0].split(",")

        if nmea_raw.startswith("$GPRMC"):
            # $GPRMC,HHMMSS.ss,A/V,LLLL.LL,N/S,YYYYY.YY,E/W,speed,course,DDMMYY,...
            if len(fields) < 10:
                malformed_count += 1
                continue

            validity = fields[2].strip()
            if validity == "V":
                invalid_fix_count += 1
                continue

            # Coordinate conversion
            lat = nmea_to_decimal(fields[3], fields[4])
            lon = nmea_to_decimal(fields[5], fields[6])
            if lat is None or lon is None:
                malformed_count += 1
                continue

            # Validate ranges
            if not (-90 <= lat <= 90) or not (-180 <= lon <= 180):
                malformed_count += 1
                continue

            positions.append((logger_dt, lat, lon))

            # GPS clock: parse HHMMSS.ss and DDMMYY from RMC
            gps_time_str = fields[1].strip()   # HHMMSS.ss
            gps_date_str = fields[9].strip()   # DDMMYY
            if len(gps_time_str) >= 6 and len(gps_date_str) == 6:
                try:
                    gps_hour = int(gps_time_str[0:2])
                    gps_min = int(gps_time_str[2:4])
                    gps_sec = int(gps_time_str[4:6])
                    gps_day = int(gps_date_str[0:2])
                    gps_mon = int(gps_date_str[2:4])
                    gps_yr = int(gps_date_str[4:6]) + 2000
                    gps_dt = datetime(gps_yr, gps_mon, gps_day, gps_hour, gps_min, gps_sec)
                    # Offset: positive means logger is ahead of GPS
                    offset_s = (logger_dt - gps_dt).total_seconds()
                    offsets_seconds.append((logger_dt, offset_s))
                except ValueError:
                    pass

        elif nmea_raw.startswith("$GPGGA"):
            # $GPGGA,HHMMSS.ss,LLLL.LL,N/S,YYYYY.YY,E/W,fix,sats,HDOP,alt,M,...
            if len(fields) < 10:
                malformed_count += 1
                continue

            fix_quality = fields[6].strip()
            if fix_quality == "0":
                invalid_fix_count += 1
                continue

            # Altitude
            try:
                alt = float(fields[9])
                gga_altitudes.append(alt)
            except ValueError:
                pass

    # --- Report malformed sentences ---
    if malformed_count > 0:
        add_flag(station_id, "metadata", None, None,
                 f"{malformed_count} malformed or invalid NMEA sentence(s)",
                 "keep",
                 f"{malformed_count} NMEA sentence(s) for {station_id} had checksum errors, "
                 "unrecognisable fields, or could not be parsed. "
                 "Remaining valid sentences were still processed.")

    if invalid_fix_count > 0:
        add_flag(station_id, "metadata", None, None,
                 f"{invalid_fix_count} invalid GPS fix(es) (RMC 'V' or GGA fix=0)",
                 "keep",
                 f"{invalid_fix_count} GPS sentence(s) reported no valid fix. "
                 "Position and clock data from these records was not used.")

    # --- Position discrepancy ---
    if positions:
        lats = [p[1] for p in positions]
        lons = [p[2] for p in positions]
        median_lat = np.median(lats)
        median_lon = np.median(lons)
        dist_km = haversine_km(reg_lat, reg_lon, median_lat, median_lon)
        if dist_km > MAX_POSITION_KM:
            # Format coordinates with correct N/S and E/W direction labels
            gps_lat_str = f"{abs(median_lat):.4f}°{'N' if median_lat >= 0 else 'S'}"
            gps_lon_str = f"{abs(median_lon):.4f}°{'E' if median_lon >= 0 else 'W'}"
            reg_lat_str = f"{abs(reg_lat):.4f}°{'N' if reg_lat >= 0 else 'S'}"
            reg_lon_str = f"{abs(reg_lon):.4f}°{'E' if reg_lon >= 0 else 'W'}"
            add_flag(station_id, "metadata",
                     positions[0][0], positions[-1][0],
                     f"GPS position {dist_km:.2f} km from registered location",
                     "keep",
                     f"The median GPS position ({gps_lat_str}, {gps_lon_str}) "
                     f"is {dist_km:.2f} km from the registered station coordinates "
                     f"({reg_lat_str}, {reg_lon_str}). "
                     "This could reflect incorrect metadata, GPS bias or a configuration error; "
                     "retained pending investigation.")

    # --- GPS altitude vs registered elevation ---
    if gga_altitudes and reg_elev is not None:
        median_alt = np.median(gga_altitudes)
        alt_diff = abs(median_alt - reg_elev)
        if alt_diff > 50:  # 50 m — accounts for WGS-84 geoid differences
            add_flag(station_id, "metadata", None, None,
                     f"GPS altitude {median_alt:.0f} m vs registered elevation {reg_elev:.0f} m",
                     "keep",
                     f"Median GPS altitude ({median_alt:.0f} m) differs from registered elevation "
                     f"({reg_elev:.0f} m) by {alt_diff:.0f} m. "
                     "GPS altitude uses a different vertical reference (WGS-84 ellipsoid) than "
                     "station elevation (likely above mean sea level); this is noted but not conclusive.")

    # --- Clock offset analysis ---
    if len(offsets_seconds) < 2:
        if len(offsets_seconds) == 0:
            add_flag(station_id, "metadata", None, None,
                     "Insufficient valid GPS comparisons for clock check",
                     "keep",
                     "No valid RMC sentences with parseable date/time were found; "
                     "logger clock accuracy cannot be assessed.")
        return None

    # Keep offsets_seconds in NMEA file recording order so backward clock jumps
    # (which repeat earlier logger timestamps) are not scrambled by sorting.
    offset_vals = [o for _, o in offsets_seconds]
    abs_offsets = [abs(o) for o in offset_vals]
    max_abs = max(abs_offsets)
    median_abs = np.median(abs_offsets)

    clock_info = {
        "jump_detected": False,
        "backward_jump": False,
        "prev_jump_dt": None,
        "jump_dt": None,
        "post_jump_offset_s": None,
        "reliable_correction": False,
    }

    # Determine if the offset is consistent, drifting, or jumping
    if max_abs <= CLOCK_OFFSET_THRESHOLD_S:
        # All offsets within 60 s — no clock warning needed
        pass
    else:
        # At least some offsets exceed the threshold
        large_offsets = [(dt, o) for dt, o in offsets_seconds if abs(o) > CLOCK_OFFSET_THRESHOLD_S]
        first_dt = large_offsets[0][0]
        last_dt = large_offsets[-1][0]

        # Classify the offset pattern:
        #  1. Sudden jump  — a large abrupt change in offset between consecutive readings
        #  2. Consistent   — all offsets have the same sign and are similar in magnitude
        #  3. Gradual drift — a linear trend of > 1 s/hour across the whole dataset
        #  4. Irregular    — none of the above

        # Step 1: check for a sudden jump (abrupt change between successive readings).
        # We consider a jump "sudden" when the change in offset between adjacent GPS
        # readings is at least half the maximum observed offset.  This catches a
        # six-hour clock jump (e.g. UTC vs local-time confusion) that a linear fit
        # would mis-classify as "gradual drift" because the slope looks large.
        sudden_jump_threshold = max(60.0, 0.5 * max_abs)
        jump_detected = False
        jump_idx = None
        prev_jump_dt = None
        jump_dt = None
        jump_delta = 0.0
        for k in range(1, len(offsets_seconds)):
            prev_dt, prev_o = offsets_seconds[k - 1]
            curr_dt, curr_o = offsets_seconds[k]
            if abs(curr_o - prev_o) >= sudden_jump_threshold:
                jump_idx = k
                prev_jump_dt = prev_dt
                jump_dt = curr_dt
                jump_delta = curr_o - prev_o
                jump_detected = True
                break

        if jump_detected:
            pattern = (
                f"sudden offset jump (~{jump_delta:+.0f} s at "
                f"{jump_dt.strftime('%Y-%m-%d %H:%M')})"
            )
            post_offsets = [o for _, o in offsets_seconds[jump_idx:]]
            if post_offsets:
                post_median = float(np.median(post_offsets))
                post_iqr = (
                    float(np.percentile(post_offsets, 75) - np.percentile(post_offsets, 25))
                    if len(post_offsets) >= 2 else 0.0
                )
                reliable = abs(post_median) > CLOCK_OFFSET_THRESHOLD_S and post_iqr <= 120.0
                clock_info = {
                    "jump_detected": True,
                    "backward_jump": jump_dt < prev_jump_dt,
                    "prev_jump_dt": prev_jump_dt,
                    "jump_dt": jump_dt,
                    "post_jump_offset_s": post_median if reliable else None,
                    "reliable_correction": reliable,
                }
        else:
            # Step 2: linear regression for gradual drift
            times_s = [(dt - offsets_seconds[0][0]).total_seconds()
                       for dt, _ in offsets_seconds]
            offsets_arr = np.array(offset_vals)
            if len(times_s) > 2:
                slope = np.polyfit(times_s, offsets_arr, 1)[0]
                slope_per_hour = slope * 3600
            else:
                slope_per_hour = 0.0

            if abs(slope_per_hour) > 1.0:
                pattern = f"gradual drift (~{slope_per_hour:+.1f} s/hour)"
            elif len(set(o > 0 for o in offset_vals)) == 1:
                pattern = "consistent systematic offset"
            else:
                pattern = "irregular offset pattern"

        add_flag(station_id, "metadata",
                 first_dt, last_dt,
                 f"Logger clock offset exceeds {CLOCK_OFFSET_THRESHOLD_S} s ({pattern})",
                 "keep",
                 f"{len(large_offsets)} GPS comparison(s) show logger-GPS offsets > "
                 f"{CLOCK_OFFSET_THRESHOLD_S} s (median abs offset: {median_abs:.0f} s, "
                 f"max: {max_abs:.0f} s). Pattern: {pattern}. "
                 "This is a screening flag; a small offset may not affect data quality, "
                 "but a large or growing offset could affect timestamp accuracy.")

    return clock_info


# ---------------------------------------------------------------------------
# CHANNEL CHECKS — SHARED HELPERS
# ---------------------------------------------------------------------------

def _check_missing_nonnumeric(df_sorted: pd.DataFrame, col: str,
                               station_id: str,
                               interval_min: Optional[int]) -> None:
    """
    Detect missing and non-numeric values in a weather channel and add flags.

    - Missing (NaN after coercion): flagged with action='keep'.
      Original data may simply lack a reading; not necessarily invalid.
    - Non-numeric (a value present but not parseable as a number): flagged
      with action='exclude' because it cannot be interpreted as a measurement.

    Consecutive affected timestamps are grouped into single flags.
    Zero values are treated as valid measurements and are never flagged here.
    """
    if col not in df_sorted.columns:
        return

    # We work on rows that have a valid timestamp (ts)
    work = df_sorted[df_sorted["ts"].notna()][["ts", col]].copy()
    if work.empty:
        return

    raw = work[col]  # original string values (df loaded with dtype=str)

    # Classify each row
    is_missing = raw.isna() | (raw.astype(str).str.strip() == "")
    numeric_coerced = pd.to_numeric(raw, errors="coerce")
    # Non-numeric: not missing but coercion still produced NaN
    is_nonnumeric = (~is_missing) & numeric_coerced.isna()

    # --- Missing values ---
    missing_ts = work.loc[is_missing, "ts"].tolist()
    if missing_ts:
        runs = _group_consecutive_timestamps(missing_ts, interval_min)
        for start, end, count in runs:
            add_flag(station_id, col, start, end,
                     f"Missing {col} reading(s)",
                     "keep",
                     f"{count} record(s) have no {col} value in the period "
                     f"{start.strftime('%Y-%m-%d %H:%M')}–"
                     f"{end.strftime('%Y-%m-%d %H:%M')}. "
                     "Retained; absence of data does not imply the original reading was invalid.")

    # --- Non-numeric values ---
    nonnumeric_ts = work.loc[is_nonnumeric, "ts"].tolist()
    if nonnumeric_ts:
        # Collect a sample of the bad values for the note
        sample_vals = raw[is_nonnumeric].dropna().unique().tolist()[:5]
        runs = _group_consecutive_timestamps(nonnumeric_ts, interval_min)
        for start, end, count in runs:
            add_flag(station_id, col, start, end,
                     f"Non-numeric {col} reading(s)",
                     "exclude",
                     f"{count} record(s) contain a value that cannot be interpreted as a "
                     f"number for {col} (examples: {sample_vals}). "
                     "These cannot represent a valid measurement; excluded.")


def _get_sorted_valid_channel(df: pd.DataFrame, col: str, station_id: str):
    """
    Return a Series of numeric values indexed by parsed UTC datetime,
    sorted chronologically, for one weather channel.

    Drops rows where the channel value is missing or non-numeric.

    IMPORTANT: If duplicate timestamps exist, we keep the FIRST occurrence
    for channel checks. The timestamp check already flags and handles all
    duplicates; channel checks only need one value per timestamp to avoid
    'cannot reindex on axis with duplicate labels' errors in pandas.
    """
    work = df[["ts", col]].copy()
    work = work[work["ts"].notna()]
    work[col] = pd.to_numeric(work[col], errors="coerce")
    work = work.dropna(subset=[col])
    work = work.sort_values("ts")
    # Drop duplicate timestamps: keep first occurrence
    work = work.drop_duplicates(subset=["ts"], keep="first")
    work = work.set_index("ts")
    return work[col]


def _flag_outliers_iqr(
    series: pd.Series,
    station_id: str,
    channel: str,
    lower: float,
    upper: float,
    physical_min: Optional[float] = None,
    physical_max: Optional[float] = None,
    maint_entries=None,
    maint_channels=None,
    interval_min: Optional[int] = None,
):
    """
    Flag contiguous runs of station-specific outliers (IQR fence).
    Also flag physically impossible values separately.

    Groups consecutive affected rows into one flag per contiguous run.

    physical_min/max: absolute physical limits (flagged as exclude).
    lower/upper: station-specific IQR fences (flagged as keep — unusual but possible).
    maint_entries: list of maintenance dicts for context.
    maint_channels: list of channel keywords to match maintenance entries.
    """
    # First pass: physically impossible
    if physical_min is not None:
        impossible = series[series < physical_min]
        _flag_runs(impossible, station_id, channel,
                   f"Physically impossible {channel} (below {physical_min})",
                   "exclude",
                   f"Values below {physical_min} are physically impossible for {channel}.",
                   interval_min=interval_min)

    if physical_max is not None:
        impossible = series[series > physical_max]
        _flag_runs(impossible, station_id, channel,
                   f"Physically impossible {channel} (above {physical_max})",
                   "exclude",
                   f"Values above {physical_max} are physically impossible for {channel}.",
                   interval_min=interval_min)

    # Second pass: station-specific outliers
    outliers = series[(series < lower) | (series > upper)]
    # Remove physically impossible (already flagged)
    if physical_min is not None:
        outliers = outliers[outliers >= physical_min]
    if physical_max is not None:
        outliers = outliers[outliers <= physical_max]

    if outliers.empty:
        return

    _flag_runs(outliers, station_id, channel,
               f"Station-specific outlier in {channel}",
               "keep",
               f"Value(s) are outside the station-specific IQR fence "
               f"(lower={lower:.1f}, upper={upper:.1f}). "
               "These are statistically unusual but physically possible; "
               "retained pending further investigation.",
               interval_min=interval_min)


def _flag_runs(series: pd.Series, station_id: str, channel: str,
               issue: str, action: str, note: str,
               interval_min: Optional[int] = None):
    """
    Group a series of flagged timestamps into contiguous runs and emit one flag per run.
    Uses _group_consecutive_timestamps to properly identify contiguous blocks.
    """
    if series.empty:
        return
    idx = series.index.tolist()
    if not idx:
        return

    runs = _group_consecutive_timestamps(idx, interval_min)
    for start, end, count in runs:
        add_flag(station_id, channel, start, end, issue, action, note)


def _find_constant_runs(
    series: pd.Series,
    interval_min: Optional[int],
    min_duration_min: int = CONSTANT_RUN_MINUTES,
) -> list:
    """
    Find runs of identical consecutive values lasting at least min_duration_min
    minutes, given the station's expected logging interval (interval_min).

    Timestamp continuity is checked so that identical readings separated by a
    missing-data gap (> interval_min + 0.5 min) are not merged into one run.

    Returns list of (start_ts, end_ts, value, count).
    """
    if interval_min is None or interval_min <= 0 or series.empty:
        return []

    # Calculate minimum consecutive readings dynamically from the station interval.
    # At least 2 readings are required so a single observation is never flagged.
    min_records = max(2, math.ceil(min_duration_min / interval_min))

    runs = []
    if len(series) < min_records:
        return runs

    vals = series.values
    idx = series.index.tolist()
    max_gap_min = interval_min + 0.5  # small tolerance for timestamp rounding

    i = 0
    while i < len(vals):
        j = i + 1
        while j < len(vals) and vals[j] == vals[i]:
            # Break the run if there is a missing-data gap between consecutive rows
            gap_min = (idx[j] - idx[j - 1]).total_seconds() / 60.0
            if gap_min > max_gap_min:
                break
            j += 1
        if j - i >= min_records:
            runs.append((idx[i], idx[j - 1], vals[i], j - i))
        i = j
    return runs


# ---------------------------------------------------------------------------
# CHANNEL CHECKS
# ---------------------------------------------------------------------------

def check_temperature(
    series: pd.Series,
    station_id: str,
    maint_entries: list,
    interval_min: Optional[int],
):
    """
    Temperature channel checks.
    series: pd.Series indexed by UTC datetime, values are numeric temp_c.
    """
    if series.empty:
        log.warning(f"{station_id}: no valid temp_c data to check")
        return

    median, iqr, lower, upper = robust_stats(series)

    # Widen fences: temperature distribution is not highly skewed;
    # 3 * IQR to avoid false positives on seasonal range.
    lower_fence = median - 3 * iqr
    upper_fence = median + 3 * iqr

    # Clamp to physical limits
    lower_fence = max(lower_fence, TEMP_PHYSICAL_MIN)
    upper_fence = min(upper_fence, TEMP_PHYSICAL_MAX)

    # --- Physically impossible values ---
    impossible_low = series[series < TEMP_PHYSICAL_MIN]
    impossible_high = series[series > TEMP_PHYSICAL_MAX]

    for grp in [impossible_low, impossible_high]:
        if grp.empty:
            continue
        idx = grp.index.tolist()
        # Group into consecutive runs
        runs = _group_consecutive_timestamps(idx, interval_min)
        for start, end, count in runs:
            is_low = float(grp.iloc[0]) < TEMP_PHYSICAL_MIN  # check first value in group
            bound = TEMP_PHYSICAL_MIN if is_low else TEMP_PHYSICAL_MAX
            direction = "below" if is_low else "above"
            # Get a representative value for the note
            grp_in_run = grp.loc[start:end]
            val_min = float(grp_in_run.min())
            val_max = float(grp_in_run.max())
            add_flag(station_id, "temp_c", start, end,
                     f"Physically impossible temperature ({direction} {bound}°C)",
                     "exclude",
                     f"{count} reading(s) are {direction} the physical limit of {bound}°C "
                     f"(range observed: {val_min:.1f}–{val_max:.1f}°C). "
                     "These values cannot represent real atmospheric temperature; excluded.")

    # --- Station-specific outliers (beyond 3*IQR) ---
    # Only for values that are NOT already physically impossible
    valid_range = series[(series >= TEMP_PHYSICAL_MIN) & (series <= TEMP_PHYSICAL_MAX)]
    outliers = valid_range[(valid_range < lower_fence) | (valid_range > upper_fence)]
    if not outliers.empty:
        idx = outliers.index.tolist()
        runs = _group_consecutive_timestamps(idx, interval_min)
        for start, end, count in runs:
            add_flag(station_id, "temp_c", start, end,
                     f"Station-specific temperature outlier",
                     "keep",
                     f"{count} reading(s) fall outside the station-specific 3×IQR fence "
                     f"[{lower_fence:.1f}, {upper_fence:.1f}]°C. "
                     f"Station median: {median:.1f}°C, IQR: {iqr:.1f}°C. "
                     "Retained pending cross-channel and maintenance investigation.")

    # --- Constant temperature runs (>= CONSTANT_RUN_MINUTES) ---
    if interval_min is not None and interval_min > 0:
        runs = _find_constant_runs(series, interval_min)
        for start, end, val, count in runs:
            duration_min = count * interval_min
            # Look at surrounding records for context
            maint_note = _maintenance_context(maint_entries, start, end, ["radiation shield", "logger", "battery"])
            add_flag(station_id, "temp_c", start, end,
                     f"Constant temperature {val}°C for {duration_min} min",
                     "keep",
                     f"Temperature remained exactly {val}°C for {count} consecutive records "
                     f"({duration_min} min at {interval_min}-min interval). "
                     f"This may indicate sensor saturation or logger freeze. "
                     f"{maint_note} Retained pending further investigation.")

    # --- Sudden large changes ---
    # Compare each value to the previous one; flag single-step jumps.
    # Evaluate on valid_range (excluding physically impossible readings) so that
    # already-excluded readings (e.g. 85°C) do not receive a contradictory 'keep'
    # sudden-change flag on entry or return.
    if interval_min is not None and interval_min > 0 and len(valid_range) >= 10:
        vals = valid_range.values
        idx_list = valid_range.index.tolist()
        diffs_abs = [abs(float(vals[i]) - float(vals[i-1])) for i in range(1, len(vals))]

        # Adaptive threshold: at least 5°C, or 5× IQR of all step sizes
        diff_arr = np.array(diffs_abs)
        diff_q25 = np.percentile(diff_arr, 25)
        diff_q75 = np.percentile(diff_arr, 75)
        diff_iqr_v = diff_q75 - diff_q25
        sudden_threshold = max(np.median(diff_arr) + 5 * diff_iqr_v, 5.0)

        for i, d in enumerate(diffs_abs):
            ts = idx_list[i + 1]
            prev_ts = idx_list[i]
            # Only classify as a single-interval change if readings are adjacent in time
            gap_min = (ts - prev_ts).total_seconds() / 60.0
            if gap_min > interval_min + 0.5:
                continue

            if d > sudden_threshold:
                prev_val = float(vals[i])
                curr_val = float(vals[i + 1])
                add_flag(station_id, "temp_c", ts, ts,
                         f"Sudden temperature change ({d:.1f}°C in one interval)",
                         "keep",
                         f"Temperature changed by {d:.1f}°C in one {interval_min}-min interval "
                         f"({prev_val:.1f}→{curr_val:.1f}°C, "
                         f"{prev_ts.strftime('%Y-%m-%d %H:%M')} → "
                         f"{ts.strftime('%Y-%m-%d %H:%M')}). "
                         f"Threshold: {sudden_threshold:.1f}°C (5×IQR of all step sizes). "
                         "Retained; a genuine weather event is possible.")


def check_humidity(
    series: pd.Series,
    station_id: str,
    maint_entries: list,
    interval_min: Optional[int],
):
    """
    Relative humidity channel checks.
    """
    if series.empty:
        return

    # --- Physically impossible ---
    too_low = series[series < RH_MIN]
    too_high = series[series > RH_MAX]

    for grp, label, bound in [(too_low, "below", RH_MIN), (too_high, "above", RH_MAX)]:
        if grp.empty:
            continue
        idx = grp.index.tolist()
        # Use a 90-min grouping window: physically-impossible readings can be
        # interleaved with valid 100% readings (genuine saturation), so a wider
        # window groups the full episode rather than fragmenting it.
        runs = _group_consecutive_timestamps(idx, interval_min=90)
        for start, end, count in runs:
            add_flag(station_id, "rh_pct", start, end,
                     f"Relative humidity {label} {bound}%",
                     "exclude",
                     f"{count} reading(s) are {label} {bound}% — outside the physically valid range "
                     f"[{RH_MIN:.0f}, {RH_MAX:.0f}]%. "
                     "Instrument cannot reliably report values outside this range; excluded.")

    # --- Station-specific outliers (IQR on valid data) ---
    valid = series[(series >= RH_MIN) & (series <= RH_MAX)]
    if len(valid) >= 20:
        median, iqr, lower_f, upper_f = robust_stats(valid)
        # RH can legitimately be very high or very low; use 3*IQR fence
        lower_fence = max(0.0, median - 3 * iqr)
        upper_fence = min(100.0, median + 3 * iqr)
        outliers = valid[(valid < lower_fence) | (valid > upper_fence)]
        if not outliers.empty:
            idx = outliers.index.tolist()
            runs = _group_consecutive_timestamps(idx, interval_min)
            for start, end, count in runs:
                add_flag(station_id, "rh_pct", start, end,
                         "Station-specific humidity outlier",
                         "keep",
                         f"{count} reading(s) are outside the station-specific 3×IQR fence "
                         f"[{lower_fence:.0f}, {upper_fence:.0f}]%. "
                         f"Station median: {median:.0f}%, IQR: {iqr:.0f}%. Retained for investigation.")

    # --- Constant runs ---
    runs = (
        _find_constant_runs(valid, interval_min)
        if (interval_min is not None and interval_min > 0 and not valid.empty)
        else []
    )
    for start, end, val, count in runs:
        duration_min = count * interval_min
        maint_note = _maintenance_context(maint_entries, start, end, ["humidity", "sensor"])
        add_flag(station_id, "rh_pct", start, end,
                 f"Constant humidity {val:.0f}% for {duration_min} min",
                 "keep",
                 f"Humidity remained exactly {val:.0f}% for {count} consecutive records "
                 f"({duration_min} min at {interval_min}-min interval). {maint_note} "
                 "Retained pending investigation.")


def check_pressure(
    series: pd.Series,
    station_id: str,
    elevation_m: float,
    maint_entries: list,
    interval_min: Optional[int],
):
    """
    Pressure channel checks.
    Pressure is station pressure (not sea-level), so we do NOT apply sea-level limits directly.
    We use the standard atmosphere to estimate the expected range at this elevation.
    """
    if series.empty:
        return

    # Estimate plausible pressure range at this elevation using ISA formula
    # P = 1013.25 * (1 - 0.0065 * h / 288.15)^5.2561  (hPa)
    # Allow ±100 hPa for extreme weather
    if elevation_m is not None and not math.isnan(elevation_m):
        isa_pressure = 1013.25 * ((1 - 0.0065 * elevation_m / 288.15) ** 5.2561)
        phys_min = max(500.0, isa_pressure - 100)
        phys_max = min(1100.0, isa_pressure + 100)
    else:
        phys_min = 500.0
        phys_max = 1100.0

    # --- Physically impossible (zero/negative or way outside ISA range) ---
    impossible = series[(series <= 0) | (series < phys_min) | (series > phys_max)]
    if not impossible.empty:
        idx = impossible.index.tolist()
        runs = _group_consecutive_timestamps(idx, interval_min)
        for start, end, count in runs:
            add_flag(station_id, "pressure_hpa", start, end,
                     "Pressure outside physically plausible range for station elevation",
                     "exclude",
                     f"{count} reading(s) are outside the plausible range "
                     f"[{phys_min:.0f}, {phys_max:.0f}] hPa for elevation {elevation_m:.0f} m. "
                     "Excluded as physically implausible.")

    # --- Station-specific outliers ---
    valid = series[(series > 0) & (series >= phys_min) & (series <= phys_max)]
    if len(valid) >= 20:
        median, iqr, lower_f, upper_f = robust_stats(valid)
        # Use 4 * IQR for pressure — it has strong diurnal and synoptic variation
        lower_fence = max(phys_min, median - 4 * iqr)
        upper_fence = min(phys_max, median + 4 * iqr)
        outliers = valid[(valid < lower_fence) | (valid > upper_fence)]
        if not outliers.empty:
            idx = outliers.index.tolist()
            runs = _group_consecutive_timestamps(idx, interval_min)
            for start, end, count in runs:
                add_flag(station_id, "pressure_hpa", start, end,
                         "Station-specific pressure outlier",
                         "keep",
                         f"{count} reading(s) outside station 4×IQR fence "
                         f"[{lower_fence:.1f}, {upper_fence:.1f}] hPa. "
                         f"Station median: {median:.1f} hPa. Retained for investigation.")

    # --- Sudden pressure step (sustained) ---
    _check_pressure_step(valid, station_id, maint_entries)

    # --- Constant runs ---
    runs = (
        _find_constant_runs(valid, interval_min)
        if (interval_min is not None and interval_min > 0 and not valid.empty)
        else []
    )
    for start, end, val, count in runs:
        duration_min = count * interval_min
        add_flag(station_id, "pressure_hpa", start, end,
                 f"Constant pressure {val:.1f} hPa for {duration_min} min",
                 "keep",
                 f"Pressure remained exactly {val:.1f} hPa for {count} consecutive records "
                 f"({duration_min} min at {interval_min}-min interval). May indicate sensor freeze or logger issue. Retained.")


def _check_pressure_step(series: pd.Series, station_id: str, maint_entries: list):
    """
    Look for sustained step changes in pressure.

    Algorithm:
      1. Compute the IQR of single-step differences (not of the whole series).
         This measures short-term variability, not the seasonal range.
      2. Find single-step changes > max(3 hPa, 3 × IQR of step sizes).
      3. For each candidate, examine 3 records before and after.
      4. Classify as: short-lived event or sustained step.

    Why IQR of steps (not of values)?
      The global pressure IQR spans the whole seasonal range (many hPa), making
      the threshold too large to detect a 6-7 hPa calibration offset step.
      The step-IQR measures normal inter-record variability — far smaller.
    """
    if len(series) < 12:
        return

    # Use IQR of consecutive step magnitudes for a local variability threshold
    steps = series.diff().abs().dropna()
    if steps.empty:
        return
    step_q25 = steps.quantile(0.25)
    step_q75 = steps.quantile(0.75)
    step_iqr = step_q75 - step_q25
    # Threshold: at least 3 hPa, or 3× IQR of normal inter-record steps
    step_threshold = max(3.0, 3 * step_iqr)

    candidates = steps[steps > step_threshold].index.tolist()

    reported_steps = set()
    for ts in candidates:
        if ts in reported_steps:
            continue
        loc = series.index.get_loc(ts)
        # Get 3 before and 3 after (or as many as available)
        before = series.iloc[max(0, loc - 3): loc]
        after = series.iloc[loc: min(len(series), loc + 4)]
        if before.empty or after.empty:
            continue

        before_mean = before.mean()
        after_mean = after.mean()
        step_size = abs(after_mean - before_mean)

        if step_size < step_threshold:
            continue  # Probably noise, not a real step

        # Is it sustained? Look at 9 records after
        extended = series.iloc[loc: min(len(series), loc + 10)]
        if extended.empty:
            continue
        ext_mean = extended.mean()
        is_sustained = abs(ext_mean - after_mean) < step_threshold

        # Maintenance context
        maint_note = _maintenance_context(maint_entries, ts, ts, ["pressure", "board", "logger", "battery"])

        if is_sustained:
            action = "keep"
            classification = "sustained step change"
            note = (f"Pressure changed abruptly by ~{step_size:.1f} hPa at "
                    f"{ts.strftime('%Y-%m-%d %H:%M')} and remained at the new level. "
                    f"Before: {before_mean:.1f} hPa; after: {after_mean:.1f} hPa. "
                    f"{maint_note} "
                    "A sustained step without returning to prior level is consistent with "
                    "sensor replacement or recalibration offset; retained as calibration accuracy "
                    "is unconfirmed.")
        else:
            action = "keep"
            classification = "short-lived pressure event"
            note = (f"Pressure spike of ~{step_size:.1f} hPa at "
                    f"{ts.strftime('%Y-%m-%d %H:%M')} that did not persist. "
                    f"Before: {before_mean:.1f} hPa; after: {ext_mean:.1f} hPa. "
                    f"{maint_note} "
                    "Could be a genuine sharp weather event or brief sensor glitch; retained.")

        add_flag(station_id, "pressure_hpa", ts, ts,
                 f"Pressure {classification} (~{step_size:.1f} hPa)",
                 action, note)

        # Mark surrounding timestamps to avoid duplicate flags
        for near_ts in series.iloc[max(0, loc - 1): min(len(series), loc + 2)].index:
            reported_steps.add(near_ts)


def check_wind(
    series_speed: pd.Series,
    series_dir: pd.Series,
    station_id: str,
    maint_entries: list,
    interval_min: Optional[int],
):
    """
    Wind speed and direction checks.
    """
    if series_speed.empty:
        return

    # --- Negative wind speed ---
    neg = series_speed[series_speed < 0]
    if not neg.empty:
        idx = neg.index.tolist()
        runs = _group_consecutive_timestamps(idx, interval_min)
        for start, end, count in runs:
            add_flag(station_id, "wind_kmh", start, end,
                     "Negative wind speed",
                     "exclude",
                     f"{count} reading(s) have negative wind speed, which is physically impossible. Excluded.")

    # --- Station-specific outliers ---
    valid_speed = series_speed[series_speed >= 0]
    if len(valid_speed) >= 20:
        # Wind is right-skewed — use IQR, but do not invent a fixed max
        median, iqr, lower_f, upper_f = robust_stats(valid_speed)
        # Use 4 * IQR for wind — it is highly variable
        upper_fence = median + 4 * iqr
        outliers = valid_speed[valid_speed > upper_fence]
        if not outliers.empty:
            idx = outliers.index.tolist()
            runs = _group_consecutive_timestamps(idx, interval_min)
            for start, end, count in runs:
                add_flag(station_id, "wind_kmh", start, end,
                         "Station-specific wind speed outlier",
                         "keep",
                         f"{count} reading(s) exceed the station 4×IQR upper fence "
                         f"({upper_fence:.1f} km/h). Station median: {median:.1f} km/h. "
                         "These are high but physically possible wind speeds; retained.")

    # --- Constant wind speed (not at zero) ---
    runs = (
        _find_constant_runs(valid_speed, interval_min)
        if (interval_min is not None and interval_min > 0 and not valid_speed.empty)
        else []
    )
    for start, end, val, count in runs:
        if val == 0.0:
            continue  # Zero wind speed is valid and common; do not flag
        duration_min = count * interval_min
        maint_note = _maintenance_context(maint_entries, start, end, ["anemometer", "wind"])
        add_flag(station_id, "wind_kmh", start, end,
                 f"Constant non-zero wind speed {val:.1f} km/h for {duration_min} min",
                 "keep",
                 f"Wind speed remained exactly {val:.1f} km/h for {count} records "
                 f"({duration_min} min at {interval_min}-min interval). "
                 f"{maint_note} May indicate anemometer issue. Retained pending investigation.")

    # --- Wind direction checks ---
    if series_dir.empty:
        return

    # Out-of-range direction values
    bad_dir = series_dir[(series_dir < 0) | (series_dir > 360)]
    if not bad_dir.empty:
        idx = bad_dir.index.tolist()
        runs = _group_consecutive_timestamps(idx, interval_min)
        for start, end, count in runs:
            add_flag(station_id, "wind_dir_deg", start, end,
                     "Wind direction out of range [0, 360]",
                     "exclude",
                     f"{count} wind direction reading(s) are outside the valid [0, 360]° range. Excluded.")

    # Sudden direction changes at meaningful wind speeds
    # We only check direction when speed is > 0 (direction at zero speed is undefined)
    shared_idx = series_speed.index.intersection(series_dir.index)
    if len(shared_idx) > 1:
        spd_aligned = series_speed.reindex(shared_idx)
        dir_aligned = series_dir.reindex(shared_idx)
        meaningful_mask = spd_aligned > 0
        dir_meaningful = dir_aligned[meaningful_mask]
        if len(dir_meaningful) > 2:
            dir_diffs = dir_meaningful.diff().dropna().apply(
                lambda x: abs(((x + 180) % 360) - 180))
            dir_median = dir_diffs.median()
            dir_iqr_val = dir_diffs.quantile(0.75) - dir_diffs.quantile(0.25)
            sudden_dir_threshold = max(dir_median + 5 * dir_iqr_val, 90.0)  # at least 90°
            sudden_dirs = dir_diffs[dir_diffs > sudden_dir_threshold]
            if not sudden_dirs.empty:
                idx = sudden_dirs.index.tolist()
                runs = _group_consecutive_timestamps(idx, interval_min)
                for start, end, count in runs:
                    add_flag(station_id, "wind_dir_deg", start, end,
                             "Sudden wind direction change",
                             "keep",
                             f"{count} record(s) show circular direction change > {sudden_dir_threshold:.0f}°. "
                             "Direction shifts can be genuine (frontal passage); retained.")


def check_rainfall(series: pd.Series, station_id: str, maint_entries: list,
                   nearby_series: dict = None,
                   interval_min: Optional[int] = None):
    """
    Rainfall channel checks.
    nearby_series: dict of {station_id: pd.Series} for nearby station context (optional).
    """
    if series.empty:
        return

    # --- Negative rainfall ---
    neg = series[series < 0]
    if not neg.empty:
        idx = neg.index.tolist()
        runs = _group_consecutive_timestamps(idx, interval_min)
        for start, end, count in runs:
            add_flag(station_id, "rain_mm", start, end,
                     "Negative rainfall",
                     "exclude",
                     f"{count} reading(s) have negative rainfall, which is physically impossible. Excluded.")

    # NOTE: We do NOT enforce 0.2 mm quantisation.
    # README states ERA5-based values; rain gauge hardware is fictional.
    # The actual values include non-0.2mm multiples, confirming ERA5 origin.
    # This check is intentionally omitted and documented here.

    # --- Unusually large single-interval rainfall ---
    # We require BOTH: statistically unusual (above 5×IQR fence of nonzero values)
    # AND large in absolute terms (> 5 mm per 10-min interval).
    # Rationale: at ~5+ mm/10 min the intensity is exceptionally high even for
    # convective storms. The 5 mm floor prevents flagging ordinary light rain
    # simply because most of the distribution is zeros.
    # We do NOT flag values that only barely exceed a tiny IQR fence.
    RAIN_ABSOLUTE_THRESHOLD_MM = 5.0

    valid = series[series >= 0]
    if len(valid) >= 20:
        nonzero = valid[valid > 0]
        if len(nonzero) >= 5:
            median, iqr, _, _ = robust_stats(nonzero)
            upper_fence = max(median + 5 * iqr, RAIN_ABSOLUTE_THRESHOLD_MM)
            suspect = valid[valid > upper_fence]
            if not suspect.empty:
                idx = suspect.index.tolist()
                runs = _group_consecutive_timestamps(idx, interval_min)
                for start, end, count in runs:
                    # Nearby station context if available
                    nearby_note = ""
                    if nearby_series:
                        for near_sid, near_ser in nearby_series.items():
                            try:
                                window = near_ser.loc[start:end]
                                if window.sum() > 0:
                                    nearby_note += f" {near_sid} also shows rainfall in this period."
                                else:
                                    nearby_note += f" {near_sid} shows zero rain in this period."
                            except Exception:
                                pass

                    maint_note = _maintenance_context(maint_entries, start, end, ["rain", "funnel", "gauge"])
                    sample_val = float(valid.loc[start])
                    add_flag(station_id, "rain_mm", start, end,
                             f"Unusually high rainfall ({sample_val:.1f} mm/interval)",
                             "keep",
                             f"{count} record(s) show rainfall above {upper_fence:.1f} mm/10-min "
                             f"(station 5×IQR fence and >{RAIN_ABSOLUTE_THRESHOLD_MM} mm floor). "
                             f"Station nonzero median: {median:.2f} mm. "
                             f"{maint_note}{nearby_note} "
                             "Retained; could be genuine heavy rainfall or gauge blockage/flush artefact.")


def check_ghi(
    series: pd.Series,
    station_id: str,
    lat: float,
    lon: float,
    maint_entries: list,
    interval_min: Optional[int],
    gps_clock_info: Optional[dict] = None,
    raw_ghi_df: Optional[pd.DataFrame] = None,
):
    """
    Global Horizontal Irradiance checks.
    Uses solar position for time-of-day aware checks.

    We pre-compute solar elevation for all timestamps at once (vectorised),
    which is much faster than calling per-row.
    """
    if series.empty:
        return

    # --- Negative GHI ---
    neg = series[series < GHI_MIN]
    if not neg.empty:
        idx = neg.index.tolist()
        runs = _group_consecutive_timestamps(idx, interval_min)
        for start, end, count in runs:
            add_flag(station_id, "ghi_wm2", start, end,
                     "Negative GHI",
                     "exclude",
                     f"{count} reading(s) are negative. Physical sensors may read very slightly "
                     "negative due to noise, but these values are excluded as unusable.")

    valid = series[series >= 0]
    if valid.empty:
        return

    # Account for any GPS-detected clock jump before computing solar elevation,
    # without modifying original timestamps in the data or output flags.
    timestamps = valid.index.tolist()
    solar_valid = valid
    solar_timestamps = timestamps

    if gps_clock_info and gps_clock_info.get("jump_detected"):
        backward_jump = gps_clock_info.get("backward_jump", False)
        prev_jump_dt = gps_clock_info.get("prev_jump_dt")
        jump_dt = gps_clock_info.get("jump_dt")
        post_offset_s = gps_clock_info.get("post_jump_offset_s")
        reliable = gps_clock_info.get("reliable_correction", False)

        if backward_jump:
            # Backward clock jump creates overlapping logger timestamps.
            # Try to separate pre-jump and post-jump rows using original file order.
            split_pos = None
            if raw_ghi_df is not None and not raw_ghi_df.empty and "ts" in raw_ghi_df.columns:
                raw_ts_list = raw_ghi_df["ts"].tolist()
                for idx_r in range(1, len(raw_ts_list)):
                    t_prev = raw_ts_list[idx_r - 1]
                    t_curr = raw_ts_list[idx_r]
                    if pd.notna(t_prev) and pd.notna(t_curr) and t_curr < t_prev:
                        # Confirm this backward step is near the GPS-detected jump
                        if prev_jump_dt is None or abs((t_prev - prev_jump_dt).total_seconds()) <= 7200:
                            split_pos = idx_r
                            break

            if split_pos is not None and reliable and post_offset_s is not None:
                shift_s = round(post_offset_s)
                pre_raw = raw_ghi_df.iloc[:split_pos].copy()
                post_raw = raw_ghi_df.iloc[split_pos:].copy()
                pre_raw["val"] = pd.to_numeric(pre_raw["ghi_wm2"], errors="coerce")
                post_raw["val"] = pd.to_numeric(post_raw["ghi_wm2"], errors="coerce")
                pre_raw = pre_raw[pre_raw["ts"].notna() & (pre_raw["val"] >= 0)]
                post_raw = post_raw[post_raw["ts"].notna() & (post_raw["val"] >= 0)]

                overlap_ts = set(pre_raw["ts"]).intersection(set(post_raw["ts"]))
                if overlap_ts:
                    # Check overlapping pre-jump and post-jump rows separately with their
                    # respective working timestamps, and remove them from the deduplicated
                    # `solar_valid` series so both rows are never conflated.
                    for sub_df, sub_shift in ((pre_raw, 0), (post_raw, shift_s)):
                        sub_ov = sub_df[sub_df["ts"].isin(overlap_ts)]
                        if sub_ov.empty:
                            continue
                        ov_orig_ts = sub_ov["ts"].tolist()
                        ov_work_ts = [
                            t - timedelta(seconds=sub_shift) if sub_shift else t
                            for t in ov_orig_ts
                        ]
                        ov_elevs = solar_elevation_vectorised(ov_work_ts, lat, lon)
                        for orig_t, val_v, el in zip(ov_orig_ts, sub_ov["val"].tolist(), ov_elevs):
                            if val_v > GHI_NIGHTTIME_TOLERANCE and el < GHI_NIGHTTIME_ELEV:
                                action_v = "exclude" if val_v > GHI_NIGHTTIME_SUBSTANTIAL else "keep"
                                issue_v = (
                                    f"Substantial GHI (> {GHI_NIGHTTIME_SUBSTANTIAL:.0f} W/m²) during astronomical night"
                                    if val_v > GHI_NIGHTTIME_SUBSTANTIAL
                                    else f"Low-level GHI (> {GHI_NIGHTTIME_TOLERANCE} W/m²) during astronomical night"
                                )
                                add_flag(
                                    station_id, "ghi_wm2", orig_t, orig_t, issue_v, action_v,
                                    f"1 record shows GHI={val_v:.0f} W/m² when solar elevation is "
                                    f"{el:.1f}° (< {GHI_NIGHTTIME_ELEV}°, astronomical night)."
                                )

                    solar_valid = valid[~valid.index.isin(overlap_ts)]
                    timestamps = solar_valid.index.tolist()
                    solar_timestamps = [
                        ts - timedelta(seconds=shift_s) if ts > max(overlap_ts) else ts
                        for ts in timestamps
                    ]
                else:
                    solar_timestamps = [
                        ts - timedelta(seconds=shift_s) if (jump_dt and ts >= jump_dt) else ts
                        for ts in timestamps
                    ]

                post_ts_all = post_raw["ts"].tolist()
                if post_ts_all:
                    add_flag(
                        station_id, "ghi_wm2", min(post_ts_all), max(post_ts_all),
                        "Solar checks used GPS-adjusted working timestamps after clock jump",
                        "keep",
                        f"A backward GPS-detected clock jump occurred around "
                        f"{jump_dt.strftime('%Y-%m-%d %H:%M')} (post-jump logger offset: "
                        f"{post_offset_s:+.0f} s). Overlapping pre-jump and post-jump rows were "
                        "distinguished by file sequence and evaluated with working timestamps "
                        f"shifted by {-shift_s:+.0f} s for post-jump records; original timestamps "
                        "are preserved."
                    )
            elif reliable and post_offset_s is not None and prev_jump_dt is not None and not any(
                (jump_dt <= t <= prev_jump_dt) for t in timestamps
            ):
                # Overlapping conflicting-duplicate timestamps were already excluded
                # upstream, so all remaining records after prev_jump_dt are unambiguously
                # post-jump and can be shifted cleanly.
                shift_s = round(post_offset_s)
                post_ts_all = [ts for ts in timestamps if ts > prev_jump_dt]
                solar_timestamps = [
                    ts - timedelta(seconds=shift_s) if ts > prev_jump_dt else ts
                    for ts in timestamps
                ]
                if post_ts_all:
                    add_flag(
                        station_id, "ghi_wm2", min(post_ts_all), max(post_ts_all),
                        "Solar checks used GPS-adjusted working timestamps after clock jump",
                        "keep",
                        f"A backward GPS-detected clock jump occurred around "
                        f"{jump_dt.strftime('%Y-%m-%d %H:%M')} (post-jump logger offset: "
                        f"{post_offset_s:+.0f} s). Conflicting overlap rows were excluded upstream; "
                        f"post-jump records after {prev_jump_dt.strftime('%Y-%m-%d %H:%M')} were "
                        f"evaluated with working timestamps shifted by {-shift_s:+.0f} s; original "
                        "timestamps are preserved."
                    )
            else:
                # Cannot reliably distinguish overlapping records — skip ambiguous overlap
                ov_lo = min(jump_dt, prev_jump_dt) if (jump_dt and prev_jump_dt) else jump_dt
                ov_hi = max(jump_dt, prev_jump_dt) if (jump_dt and prev_jump_dt) else prev_jump_dt
                if ov_lo is not None and ov_hi is not None:
                    solar_valid = valid[(valid.index < ov_lo) | (valid.index > ov_hi)]
                    timestamps = solar_valid.index.tolist()
                    solar_timestamps = timestamps
                    add_flag(
                        station_id, "ghi_wm2", ov_lo, ov_hi,
                        "Solar checks uncertain due to overlapping timestamps after clock jump",
                        "keep",
                        f"A backward GPS-detected clock jump created overlapping timestamps "
                        f"between {ov_lo.strftime('%Y-%m-%d %H:%M')} and "
                        f"{ov_hi.strftime('%Y-%m-%d %H:%M')} that could not be reliably "
                        "separated. Solar-elevation checks in this overlap window were skipped "
                        "for manual review; original timestamps and GHI values are preserved."
                    )
        else:
            affected_ts = [ts for ts in timestamps if ts >= jump_dt] if jump_dt else []
            if affected_ts:
                if reliable and post_offset_s is not None:
                    if prev_jump_dt is not None:
                        solar_valid = valid[(valid.index <= prev_jump_dt) | (valid.index >= jump_dt)]
                        timestamps = solar_valid.index.tolist()
                        affected_ts = [ts for ts in timestamps if ts >= jump_dt]

                    shift_s = round(post_offset_s)
                    solar_timestamps = [
                        ts - timedelta(seconds=shift_s) if ts >= jump_dt else ts
                        for ts in timestamps
                    ]
                    add_flag(
                        station_id, "ghi_wm2", affected_ts[0], affected_ts[-1],
                        "Solar checks used GPS-adjusted working timestamps after clock jump",
                        "keep",
                        f"A GPS-detected clock jump occurred at {jump_dt.strftime('%Y-%m-%d %H:%M')} "
                        f"(post-jump logger offset: {post_offset_s:+.0f} s). Solar-elevation checks "
                        f"for {len(affected_ts)} record(s) from {jump_dt.strftime('%Y-%m-%d %H:%M')} "
                        f"onward were evaluated using working timestamps shifted by {-shift_s:+.0f} s; "
                        "original timestamps are preserved."
                    )
                else:
                    solar_valid = valid[valid.index < jump_dt]
                    timestamps = solar_valid.index.tolist()
                    solar_timestamps = timestamps
                    add_flag(
                        station_id, "ghi_wm2", affected_ts[0], affected_ts[-1],
                        "Solar checks skipped after uncorrectable GPS clock jump",
                        "keep",
                        f"A GPS-detected clock jump occurred at {jump_dt.strftime('%Y-%m-%d %H:%M')} "
                        "without a consistent post-jump offset. Solar-elevation checks for "
                        f"{len(affected_ts)} record(s) from {jump_dt.strftime('%Y-%m-%d %H:%M')} "
                        "onward were skipped for manual review; original timestamps and GHI values "
                        "are preserved."
                    )

    if solar_valid.empty:
        return

    # Pre-compute solar elevation for all timestamps (vectorised)
    elevations = solar_elevation_vectorised(solar_timestamps, lat, lon)

    # Build a dict: original_ts -> elevation
    elev_map = dict(zip(timestamps, elevations))

    # --- Solar-position-aware nighttime check ---
    nighttime_low = []
    nighttime_high = []
    for ts, val in solar_valid.items():
        if val <= GHI_NIGHTTIME_TOLERANCE:
            continue
        elev = elev_map.get(ts, 0.0)
        if elev < GHI_NIGHTTIME_ELEV:
            if val > GHI_NIGHTTIME_SUBSTANTIAL:
                nighttime_high.append(ts)
            else:
                nighttime_low.append(ts)

    if nighttime_low:
        runs = _group_consecutive_timestamps(nighttime_low, interval_min)
        for start, end, count in runs:
            avg_val = solar_valid.loc[start:end].mean()
            add_flag(station_id, "ghi_wm2", start, end,
                     f"Low-level GHI (> {GHI_NIGHTTIME_TOLERANCE} W/m²) during astronomical night",
                     "keep",
                     f"{count} record(s) show low-level GHI between {GHI_NIGHTTIME_TOLERANCE} and "
                     f"{GHI_NIGHTTIME_SUBSTANTIAL:.0f} W/m² when solar elevation is below "
                     f"{GHI_NIGHTTIME_ELEV}° (astronomical night). Average: {avg_val:.0f} W/m². "
                     "Small positive readings may reflect minor pyranometer zero-offset, thermal "
                     "drift, or twilight/timing uncertainty rather than a sensor fault; retained for review.")

    if nighttime_high:
        runs = _group_consecutive_timestamps(nighttime_high, interval_min)
        for start, end, count in runs:
            avg_val = solar_valid.loc[start:end].mean()
            add_flag(station_id, "ghi_wm2", start, end,
                     f"Substantial GHI (> {GHI_NIGHTTIME_SUBSTANTIAL:.0f} W/m²) during astronomical night",
                     "exclude",
                     f"{count} record(s) show GHI above {GHI_NIGHTTIME_SUBSTANTIAL:.0f} W/m² "
                     f"when solar elevation is below {GHI_NIGHTTIME_ELEV}° "
                     f"(astronomical night). Average: {avg_val:.0f} W/m². "
                     "Irradiance of this magnitude during true night cannot be explained by minor "
                     "sensor zero-offset and indicates a timing or sensor fault; excluded.")

    # --- Constant GHI during daytime ---
    daytime_vals = [(ts, val) for ts, val in solar_valid.items()
                    if elev_map.get(ts, -90) > 0]

    if daytime_vals and interval_min is not None and interval_min > 0:
        daytime_series = pd.Series(
            [v for _, v in daytime_vals],
            index=[ts for ts, _ in daytime_vals]
        )
        runs = _find_constant_runs(daytime_series, interval_min)
        for start, end, val, count in runs:
            duration_min = count * interval_min
            add_flag(station_id, "ghi_wm2", start, end,
                     f"Constant daytime GHI {val:.0f} W/m² for {duration_min} min",
                     "keep",
                     f"GHI remained exactly {val:.0f} W/m² for {count} daytime records "
                     f"({duration_min} min at {interval_min}-min interval). May indicate sensor saturation or logger issue. Retained.")

    # --- Station-specific outliers during daytime ---
    if len(daytime_vals) >= 20:
        ds = pd.Series([v for _, v in daytime_vals])
        median, iqr, _, _ = robust_stats(ds)
        upper_fence = median + 5 * iqr
        daytime_series2 = pd.Series([v for _, v in daytime_vals],
                                    index=[ts for ts, _ in daytime_vals])
        outliers = daytime_series2[daytime_series2 > upper_fence]
        if not outliers.empty:
            idx = outliers.index.tolist()
            runs = _group_consecutive_timestamps(idx, interval_min)
            for start, end, count in runs:
                add_flag(station_id, "ghi_wm2", start, end,
                         "Station-specific GHI outlier (daytime)",
                         "keep",
                         f"{count} daytime GHI reading(s) exceed the station 5×IQR fence "
                         f"({upper_fence:.0f} W/m²). Station daytime median: {median:.0f} W/m². "
                         "Could be genuine clear-sky peak or sensor overshoot; retained.")


# ---------------------------------------------------------------------------
# HELPER: GROUP CONSECUTIVE TIMESTAMPS
# ---------------------------------------------------------------------------

def _group_consecutive_timestamps(ts_list: list, interval_min: Optional[int]) -> list:
    """
    Group a list of sorted datetime timestamps into contiguous runs
    (consecutive means the gap is <= interval_min + 0.5 minutes).

    If interval_min is None or non-positive, do not assume a default interval:
    preserve each timestamp as an individual 1-record entry so separate periods
    are never merged incorrectly.

    Returns list of (start_ts, end_ts, count).
    """
    if not ts_list:
        return []

    ts_list = sorted(ts_list)
    if interval_min is None or interval_min <= 0:
        return [(ts, ts, 1) for ts in ts_list]

    max_gap_min = interval_min + 0.5  # allow half-minute rounding tolerance
    runs = []
    run_start = ts_list[0]
    run_end = ts_list[0]
    count = 1

    for i in range(1, len(ts_list)):
        gap = (ts_list[i] - ts_list[i - 1]).total_seconds() / 60.0
        if gap <= max_gap_min:
            run_end = ts_list[i]
            count += 1
        else:
            runs.append((run_start, run_end, count))
            run_start = ts_list[i]
            run_end = ts_list[i]
            count = 1
    runs.append((run_start, run_end, count))
    return runs


# ---------------------------------------------------------------------------
# HELPER: MAINTENANCE CONTEXT
# ---------------------------------------------------------------------------

def _maintenance_context(maint_entries: list, start_ts, end_ts,
                         keywords: list) -> str:
    """
    Search maintenance entries for the station around the given time window.
    Returns a human-readable string if relevant maintenance was found, else empty string.
    """
    if not maint_entries:
        return ""
    if isinstance(start_ts, datetime):
        start_date = start_ts.date()
    else:
        return ""

    # Look within ±3 days of the event
    window_days = 3
    relevant = []
    for e in maint_entries:
        day_diff = abs((e["date"] - start_date).days)
        if day_diff <= window_days:
            text_lower = e["raw_text"].lower()
            if any(kw.lower() in text_lower for kw in keywords):
                relevant.append(e)

    if relevant:
        entries_str = "; ".join(
            f"{e['date']}: {e['raw_text'][:80]}" for e in relevant
        )
        return f"Nearby maintenance: {entries_str}."
    return ""


# ---------------------------------------------------------------------------
# MAIN ORCHESTRATOR
# ---------------------------------------------------------------------------

def determine_pack_period(meta_df: pd.DataFrame, all_weather_dfs: dict):
    """
    Determine the overall start and end of the data pack period.
    Uses the earliest and latest actual timestamps found across all stations.
    Returns (None, None) if no valid timestamps are available.
    """
    pack_start = None
    pack_end = None
    for sid, df in all_weather_dfs.items():
        if "ts" in df.columns:
            valid_ts = df["ts"].dropna()
            if valid_ts.empty:
                continue
            s = valid_ts.min()
            e = valid_ts.max()
            if pack_start is None or s < pack_start:
                pack_start = s
            if pack_end is None or e > pack_end:
                pack_end = e
    return pack_start, pack_end


def run_checker(pack_path: str):
    """
    Main entry point. Runs all checks for all stations.
    """
    log.info("=" * 60)
    log.info(f"Ridgeline Data Quality Checker")
    log.info(f"Data pack: {pack_path}")
    log.info("=" * 60)

    if not os.path.isdir(pack_path):
        log.error(f"Data pack path does not exist or is not a directory: {pack_path}")
        sys.exit(1)

    # --- First pass: locate anchor files only (no station_ids yet) ---
    # We need stations_csv path before we can load metadata and know the IDs.
    anchor_pass = discover_files(pack_path, station_ids=None)

    if anchor_pass["readme"] is None:
        add_flag("all", "metadata", None, None,
                 "README.md not found",
                 "keep",
                 "The README file is missing from the data pack; provenance and documentation are unavailable.")
    else:
        log.info(f"README found: {anchor_pass['readme']}")

    if anchor_pass["maintenance_log"] is None:
        add_flag("all", "metadata", None, None,
                 "maintenance_log.md not found",
                 "keep",
                 "The maintenance log is missing; maintenance context cannot be used in checks.")
        maint_entries = []
    else:
        maint_entries = parse_maintenance_log(anchor_pass["maintenance_log"])
        log.info(f"Maintenance log: {len(maint_entries)} entries parsed")

    if anchor_pass["stations_csv"] is None:
        log.error("No stations.csv found. Cannot proceed.")
        add_flag("all", "metadata", None, None,
                 "stations.csv not found",
                 "exclude",
                 "Without stations.csv, no stations can be identified and no checks can proceed.")
        export_flags("flags.csv")
        return

    # --- Metadata loading ---
    meta_df = load_station_metadata(anchor_pass["stations_csv"])
    if meta_df is None:
        log.error("Could not load station metadata. Exiting.")
        export_flags("flags.csv")
        return

    # Guard: station_id column is required for all file-matching and processing.
    # load_station_metadata() already added a flag for the missing column; here we
    # stop cleanly so we never hit a KeyError on meta_df["station_id"].
    if "station_id" not in meta_df.columns:
        log.error(
            "stations.csv is missing the 'station_id' column; "
            "station-level processing cannot continue."
        )
        export_flags("flags.csv")
        sys.exit(1)

    station_ids = meta_df["station_id"].tolist()
    log.info(f"Stations discovered: {station_ids}")

    # --- Second pass: metadata-aware file discovery ---
    # Now that we know the canonical station IDs, discover data and GPS files
    # matching them. Unexpected and unsupported files are also detected here.
    files = discover_files(pack_path, station_ids=station_ids)
    # Carry over anchor file paths from first pass
    files["stations_csv"] = anchor_pass["stations_csv"]
    files["readme"] = anchor_pass["readme"]
    files["maintenance_log"] = anchor_pass["maintenance_log"]

    # Report unexpected files
    if files["unexpected_files"]:
        for uf in files["unexpected_files"]:
            add_flag("all", "metadata", None, None,
                     f"Unexpected or duplicate file: {os.path.basename(uf)}",
                     "keep",
                     f"File '{uf}' was not expected by the discovery logic; "
                     "review whether it is a duplicate or misnamed file.")

    # --- Load all weather files first (needed for pack period determination) ---
    all_raw_dfs = {}
    stations_ok = []
    stations_failed = []

    for sid in station_ids:
        if sid not in files["weather_files"]:
            add_flag(sid, "all", None, None,
                     "Weather data file not found",
                     "exclude",
                     f"No weather file (CSV or XLSX) was found for station {sid}.")
            stations_failed.append(sid)
            continue

        wpath = files["weather_files"][sid]
        df = load_weather_file(wpath)
        if df is None:
            add_flag(sid, "all", None, None,
                     "Weather file unreadable or empty",
                     "exclude",
                     f"The weather file for {sid} ({os.path.basename(wpath)}) "
                     "could not be loaded or is empty.")
            stations_failed.append(sid)
            continue

        if not validate_weather_schema(df, sid):
            stations_failed.append(sid)
            continue

        all_raw_dfs[sid] = df
        stations_ok.append(sid)

    if not all_raw_dfs:
        log.error("No weather files could be loaded. Exiting.")
        export_flags("flags.csv")
        return

    # --- Determine pack period from actual data ---
    # First parse timestamps in each df
    temp_dfs = {}
    for sid, df in all_raw_dfs.items():
        df = df.copy()
        parsed = []
        for _, row in df.iterrows():
            raw = str(row["timestamp_utc"]).strip()
            try:
                ts = datetime.strptime(raw, "%Y-%m-%d %H:%M")
                parsed.append(ts)
            except ValueError:
                parsed.append(None)
        df["ts"] = parsed
        temp_dfs[sid] = df

    pack_start, pack_end = determine_pack_period(meta_df, temp_dfs)
    if pack_start is None or pack_end is None:
        log.warning(
            "Pack period could not be determined (no valid timestamps found across stations); "
            "coverage-boundary checks will be skipped."
        )
    else:
        log.info(f"Pack period: {pack_start} → {pack_end}")

    # --- Per-station checks ---
    station_dfs = {}  # will hold timestamp-enriched dfs for cross-station use

    for sid in stations_ok:
        log.info(f"--- Checking station {sid} ---")
        try:
            _check_one_station(
                sid, all_raw_dfs[sid], meta_df, maint_entries,
                files, pack_start, pack_end, station_dfs
            )
        except Exception as e:
            log.error(f"Unexpected error processing station {sid}: {e}")
            import traceback
            traceback.print_exc()
            add_flag(sid, "all", None, None,
                     f"Checker error: {e}",
                     "keep",
                     f"An unhandled exception occurred while checking {sid}. "
                     "Some checks may not have completed. Original data is unaffected.")

    # --- Summary ---
    log.info("=" * 60)
    log.info(f"Processing summary:")
    log.info(f"  Stations discovered : {len(station_ids)}")
    log.info(f"  Stations processed  : {len(stations_ok)}")
    log.info(f"  Stations failed     : {len(stations_failed)} {stations_failed}")
    log.info(f"  Flags generated     : {len(_flags)}")
    log.info("=" * 60)

    return station_dfs


def _check_one_station(
    sid: str,
    raw_df: pd.DataFrame,
    meta_df: pd.DataFrame,
    maint_entries: list,
    files: dict,
    pack_start: Optional[datetime],
    pack_end: Optional[datetime],
    station_dfs: dict,
):
    """
    Run all checks for a single station.
    station_dfs is updated with the processed df for cross-station use.
    """
    # Extract metadata for this station
    meta_row = meta_df[meta_df["station_id"] == sid].iloc[0]

    try:
        lat = float(meta_row["lat"])
        lon = float(meta_row["lon"])
    except (ValueError, KeyError):
        lat = None
        lon = None

    try:
        elevation_m = float(meta_row["elevation_m"])
    except (ValueError, KeyError):
        elevation_m = None

    try:
        installed = datetime.strptime(str(meta_row["installed"]).strip(), "%Y-%m-%d")
    except (ValueError, KeyError):
        installed = None

    raw_interval = str(meta_row.get("logger_interval_min", "")).strip()
    logger_interval_min = _parse_logger_interval(raw_interval)
    if logger_interval_min is None:
        log.warning(
            f"{sid}: logger_interval_min is invalid ({raw_interval!r}); "
            "interval-dependent checks skipped."
        )
        # Avoid duplicate metadata flag if load_station_metadata() already raised one
        already_flagged = any(
            f["station_id"] == sid
            and f["channel"] == "metadata"
            and f["issue"] == "Logger interval missing or invalid"
            for f in _flags
        )
        if not already_flagged:
            add_flag(
                sid, "metadata", None, None,
                "Logger interval missing or invalid",
                "keep",
                f"logger_interval_min value '{raw_interval}' is missing, non-numeric, "
                "non-finite, fractional, or non-positive; interval-dependent checks "
                "(missing intervals, coverage, constant runs, and single-interval "
                "temperature jumps) cannot be performed."
            )

    # Timezone
    tz = None
    if lat is not None and lon is not None:
        tz = get_timezone(lat, lon)
        if tz is None:
            add_flag(sid, "metadata", None, None,
                     "Timezone could not be determined from coordinates",
                     "keep",
                     f"Timezone lookup for lat={lat}, lon={lon} returned no result. "
                     "Local-time checks (solar, maintenance UTC conversion) are skipped.")

    # Maintenance entries for this station
    sid_maint = find_maintenance_entries(maint_entries, sid)

    # --- GPS checks (run before timestamp coverage so confirmed clock offsets are available) ---
    gps_clock_info = None
    if sid in files["gps_files"] and lat is not None and lon is not None:
        gps_clock_info = check_gps(
            files["gps_files"][sid], sid,
            reg_lat=lat, reg_lon=lon, reg_elev=elevation_m,
            tz=tz
        )
    elif sid not in files["gps_files"]:
        add_flag(sid, "metadata", None, None,
                 "GPS file not found",
                 "keep",
                 f"No NMEA file found for {sid}; GPS checks skipped.")

    # --- Timestamp checks ---
    df = check_timestamps(
        raw_df, sid, logger_interval_min, pack_start, pack_end, installed,
        gps_clock_info=gps_clock_info,
    )
    station_dfs[sid] = df

    # Build a sorted, timestamp-indexed version for channel checks, excluding
    # timestamps already excluded as conflicting duplicates.
    df_sorted = df[df["ts"].notna()].sort_values("ts").copy()
    if "conflicting_dup" in df_sorted.columns:
        df_channel = df_sorted[~df_sorted["conflicting_dup"]].copy()
    else:
        df_channel = df_sorted

    # --- Weather channel checks ---
    # First: flag missing and non-numeric readings for every channel.
    # _get_sorted_valid_channel() silently drops these; this step makes them explicit.
    for col in [c for c in REQUIRED_WEATHER_COLS if c != "timestamp_utc"]:
        _check_missing_nonnumeric(df_channel, col, sid, logger_interval_min)

    # Build channel series (valid numeric values only, used for all further checks)
    channels = {}
    for col in [c for c in REQUIRED_WEATHER_COLS if c != "timestamp_utc"]:
        s = _get_sorted_valid_channel(df_channel, col, sid)
        channels[col] = s

    if channels["temp_c"].empty:
        add_flag(sid, "temp_c", None, None,
                 "No valid temperature readings",
                 "exclude",
                 "All temperature values are missing or non-numeric.")
    else:
        check_temperature(channels["temp_c"], sid, sid_maint, logger_interval_min)

    if channels["rh_pct"].empty:
        add_flag(sid, "rh_pct", None, None,
                 "No valid humidity readings",
                 "exclude",
                 "All humidity values are missing or non-numeric.")
    else:
        check_humidity(channels["rh_pct"], sid, sid_maint, logger_interval_min)

    if channels["pressure_hpa"].empty:
        add_flag(sid, "pressure_hpa", None, None,
                 "No valid pressure readings",
                 "exclude",
                 "All pressure values are missing or non-numeric.")
    else:
        check_pressure(channels["pressure_hpa"], sid, elevation_m, sid_maint, logger_interval_min)

    check_wind(channels["wind_kmh"], channels["wind_dir_deg"], sid, sid_maint, logger_interval_min)

    check_rainfall(channels["rain_mm"], sid, sid_maint, interval_min=logger_interval_min)

    if lat is None or lon is None:
        add_flag(sid, "ghi_wm2", None, None,
                 "GHI solar checks skipped — coordinates unavailable",
                 "keep",
                 "Station coordinates are missing; solar elevation cannot be calculated.")
    else:
        raw_ghi_slice = (
            df.loc[~df["conflicting_dup"], ["ts", "ghi_wm2"]]
            if ("ghi_wm2" in df.columns and "conflicting_dup" in df.columns)
            else (df[["ts", "ghi_wm2"]] if "ghi_wm2" in df.columns else None)
        )
        check_ghi(
            channels["ghi_wm2"], sid, lat, lon, sid_maint,
            logger_interval_min, gps_clock_info=gps_clock_info,
            raw_ghi_df=raw_ghi_slice,
        )


# ---------------------------------------------------------------------------
# ENTRY POINT
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python checker.py /path/to/data_pack")
        sys.exit(1)

    pack_path = sys.argv[1]
    run_checker(pack_path)
    export_flags("flags.csv")
