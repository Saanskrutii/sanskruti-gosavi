Sanskruti Gosavi  
Email: sanskruti.gosavi@mitwpu.edu.in  
Video: https://youtu.be/1ES3pWY_GEI?si=H1gLYCWwmiCXmp7x
Run: `python3 checker.py "ridgeline_data_pack (2)"`

# Ridgeline Weather Station Data Quality Analysis

## Overview

This project analyses six weeks of weather observations collected from eight monitoring stations. The dataset includes weather measurements, GPS records, station metadata, and maintenance logs.

The objective was to identify potential data quality issues, investigate unusual observations, and decide whether the affected data should be corrected, excluded, or retained for further investigation.

## Project Structure

- `checker.py` – Python implementation of the data quality checker.
- `flags.csv` – Final output containing identified data quality flags.
- `DECISIONS.md` – Documentation of key decisions and reasoning.
- `report.pdf` – Summary of findings and recommendations.
- `s04_solar_noon.jpg` – Visual evidence used during the analysis.
- `ai_logs/` – AI interaction logs documenting the assistance used during the assignment.

## How to Run

1. Clone the repository.
2. Ensure Python 3 is installed.
3. Extract the provided Ridgeline data pack.
4. Open a terminal in the repository directory.
5. Run:

```bash
python3 checker.py "ridgeline_data_pack (2)"
```

The checker processes the station data and generates `flags.csv` containing the identified data quality issues.

## Data Quality Checks

The implementation covers the following checks:

- **Missing values:** Identifies missing or invalid channel readings.
- **Timestamp consistency:** Checks timestamp irregularities, duplicate records, and GPS-supported clock corrections.
- **Temperature anomalies:** Identifies physically unusual readings and suspicious constant-value patterns.
- **Humidity anomalies:** Detects readings outside expected measurement limits.
- **Solar radiation:** Investigates unusual nighttime and daytime GHI readings using corrected timestamps.
- **GPS validation:** Compares recorded GPS positions against registered station locations.
- **Weather sensor anomalies:** Investigates unusual pressure, wind, and rainfall patterns.

## Flag Actions

Each identified issue is assigned one of three actions:

- `correct` – Apply a supported correction where the evidence is sufficient.
- `exclude` – Exclude unreliable observations from downstream analysis.
- `keep` – Retain observations for further investigation rather than making an uncertain correction or exclusion.

The final output contains 279 flags across the eight stations.

## Key Findings

- S05 showed a significant GPS location discrepancy and unusually high humidity readings, making it a priority for technician verification.
- S04 had three unusual consecutive rainfall readings that were retained because the available evidence was inconclusive.
- S06 had a GPS-supported clock offset and conflicting duplicate timestamps that required careful handling.
- S08 contained missing intervals and duplicate timestamps.
- Additional sensor behaviour was investigated at S02, S03, and S07.

## Limitations and Further Investigation

- Some sensor anomalies cannot be conclusively classified without physical inspection or calibration records.
- The S04 rainfall observations require further verification.
- The S05 GPS discrepancy should be checked against installation records and GPS receiver configuration.
- Retained observations are not automatically treated as valid; they remain available for further investigation.

## AI Assistance

AI tools were used as part of the analysis and development process. The complete interaction logs are provided in the `ai_logs/` directory.
