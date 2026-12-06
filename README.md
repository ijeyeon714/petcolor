# PetColor — smartphone colorimetry engine

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24888444.svg)](https://doi.org/10.5281/zenodo.24888444)

A research analysis engine that quantifies the colour of pH-indicator solutions in smartphone photographs taken together with a colour chart. It was built for an assay in which acid released by the PET-degrading enzyme FAST-PETase changes the indicator colour. Developed for the 2026 Youth Nobel Camp (team 공과사).

> **Repository scope.** This repository contains the analysis software only. It does not include research results, original photographs or measurement data; for results, see the associated paper. Passing the software tests does not imply real-sample quantitative performance.

- Developer: Hyun Joo (주현)
- License: [MIT](LICENSE)
- Citation: DOI [10.5281/zenodo.24888444](https://doi.org/10.5281/zenodo.24888444) (all versions; always resolves to the latest). See [CITATION.cff](CITATION.cff) for the full format; the related paper will be added there once published.

A web front end (separate, private repository) calls this engine through the `web_server.py` and `web_bridge.py` APIs. The structure and input contract are described in the [web app guide](docs/WEBAPP.md).

Milestones **0–9** are implemented: JPEG/HEIF and RAW preprocessing, tube representative values and control differencing, prediction intervals for the selected calibration model, V7 stage-by-stage comparison, gates, full QC and blinding, agreement statistics, H⁺ equivalents, and a degradation Monte Carlo that reuses the existing calibration distribution. QC thresholds are set in the configuration files; the shipped defaults are drafts or `TBD` and must be chosen for each setup.

For real captures, start from the [input folder guide](inputs/real_capture/README.md). It provides unfrozen YAML templates, empty CSVs and folders for originals, plus a [capture checklist](inputs/real_capture/CHECKLIST.md) and [step-by-step commands](inputs/real_capture/RUNBOOK.md). Fill in actual coordinates, concentrations, matrices and QC limits yourself.

Before capture, run `colorimetry check-inputs --root inputs/real_capture --dataset cc --phase capture` to check each file for `TBD` values, required blanks, paths and CSV links. After capture, use `--phase analysis` to also check the actual files and measurement inputs. `--format json` is supported; the command never modifies inputs or reads the blind map.

## Installation and tests

Use this folder as the working directory. Python 3.11 or later is required; tested on Windows with Python 3.12. The commands below run in PowerShell without activating the environment.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.lock.txt
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\colorimetry.exe --help
```

In VS Code, select `.venv/Scripts/python.exe` as the interpreter. DNG input needs the optional dependency `pip install -e ".[raw]"`. NPY/TIFF+JSON are synthetic RAW inputs. On other Python versions, check that the locked wheels are compatible and run the tests. Use a single OpenCV distribution, `opencv-python`.

## Integrated run

```mermaid
flowchart LR
  A[Session images and capture log] --> B[measure: linearise, tubes, differencing]
  B --> C[report: full QC, one row per tube]
  D[calibrate: concentration CSV, blank, repositioning error] --> C
  C --> E[completion file and hash check]
  F[Separately stored blind map] --> G[separate unblind command]
  E --> G
```

The default `measure` path is image measurement → full QC → one-row-per-tube report. `run` offers the same path and can also reuse an existing measurement folder. For intermediate metrics only, pass `measure --metrics-only` explicitly. `calibrate` is a separate step; link its results with `--calibration-dir`. Merging is refused if the prediction input features or the selected model differ from the tube report settings.

```powershell
# New images → measurement → full QC report
.\.venv\Scripts\colorimetry.exe measure --session data/session.yaml --layout data/capture_log.csv --config config/photometry.yaml --fixture config/fixture.yaml --reference-data data/qc_reference.csv --output outputs/run_01

# Reuse existing measurement and calibration → full QC report
.\.venv\Scripts\colorimetry.exe run --measurement-dir outputs/run_01/measurement --calibration-dir outputs/calibration_01 --reference-data data/qc_reference.csv --config config/photometry.yaml --fixture config/fixture.yaml --output outputs/run_02

# Report only; can be linked to a separate extended capture log
.\.venv\Scripts\colorimetry.exe report --measurement-dir outputs/measurement --capture-log data/capture_log.csv --calibration-dir outputs/calibration_01 --config config/photometry.yaml --fixture config/fixture.yaml --output outputs/report_01

# Unblind with a separate command, only after concentrations are complete
.\.venv\Scripts\colorimetry.exe unblind --report-dir outputs/run_02/report --mapping private/blind_map.csv --output outputs/unblinded_01
```

Real inputs require frozen capture and analysis settings. Mark exploratory real runs before freezing with `--exploratory`. Validation requires passing the freeze checks and specifying `--final-eval`, and refuses exploratory access. These options do not replace independent real-sample validation.

Use a **new empty folder** for `run`, `report`, V7, gate and unblinding outputs. Exit code **0** means processing finished (warnings possible), **1** means the saved results contain rejections or gate failures/indeterminate results, and **2** means an input or access error. Exit code 0 does not mean scientific validation passed. Rejected frames and tubes remain in the tables and logs.

### Checking the integrated path with synthetic images

```powershell
.\.venv\Scripts\colorimetry.exe synth-session --report-ready --output outputs/m8_input --input-format jpeg_heif
.\.venv\Scripts\colorimetry.exe run --session outputs/m8_input/session.yaml --layout outputs/m8_input/tube_layout.csv --config outputs/m8_input/photometry.yaml --fixture outputs/m8_input/fixture.yaml --output outputs/m8_run
```

`--report-ready` generates standard file names and an extended log. `--input-format raw` is also supported. Synthetic conditions, lots and operators are labelled SYNTHETIC. The saturation QC in SOP chapter 9 applies a 0% limit to sampled patches and ROIs and excludes the black ArUco markers. The default example keeps its warnings and exits with code 0. Because no calibration input is given, concentration completion and unblinding are not allowed.

## Inputs and sample linkage

Copy and fill in [session.example.yaml](config/session.example.yaml) for the session and [operational_capture_log.template.csv](config/operational_capture_log.template.csv) for the operational capture log. Relative image paths are resolved from the folder of the session YAML or the log CSV. Every frame/slot in the session images must be linked exactly once.

- File names: `YYYYMMDD_S##_F###_#.dng`. Existing jpg/jpeg/heic/heif and synthetic npy/tif/tiff files follow the same rule. Date, session, frame and a positive shot number are validated. **Sample IDs are never inferred from file names.**
- Required report log columns: `image,slot,session_id,frame_id,sample_id,container_id,role,indicator_added_at,captured_at,direction,room_temperature_c,operator,tube_lot,notes`. `notes` may be empty. Timestamps are ISO 8601 with a time zone.
- Image measurement also needs the existing M5 log columns `label,mass_before_g,mass_after_g,enzyme_added_at,buffer_added_at,incubator_position,aliquot_at,sample_temperature_c`. Register the experiment and condition codes of `label` in the `capture_log` dictionary in the settings. Nominal and actual reaction times are kept separate; evaporation rate is recorded only.
- `container_id` is the physical tube and `sample_id` is the sample/random label of that tube. A single report never merges different addition events, samples, roles or tube lots into one container. The default is 5 consecutive shots per direction, or 3 directions when rotation is used. Repeated bursts are distinguished by `burst_id`.
- To check whether rejections are concentrated in a treatment group, enter a `treatment_group` that **can be disclosed while blinded** in the log. Without it, a warning says the check was not possible. Treatment groups are never inferred from random labels or true concentrations.
- Phone model, capture app/version, ISO, shutter, focus and similar fields are compared between readable EXIF and the `acquisition` expectations. Missing values are "cannot confirm", undecided expectations are "unconfirmed", and differences raise a mismatch warning. EXIF does not prove the full HDR/lock or lighting state.

Link the colour chart as a CSV of measured XYZ (D50, 2°) with source and edition through `chart.reference_csv`. The fixture also needs real dimensions and coordinates. Synthetic reference values and geometry are refused in real analysis. JPEG/HEIF go through ICC/EOTF and achromatic PCHIP, RAW through original black/white/CFA normalisation, and all averaging happens in linear space. Enabling dark/flat correction requires independent calibration frames taken under the same conditions. The shared JPEG tone-response assumption and dark conversion outside the supported range are recorded as warnings.

## Full QC rules

Each check returns `pass/flag/reject` with a reason. **A value equal to the limit passes**; above it, the action below applies. Missing values and `TBD` become `flag` and are never turned into 0 or a pass. `qc.thresholds_validated: false` produces a separate warning. Freezing real analysis requires validated, fixed limits.

| Rule | Value / setting | On violation |
| --- | --- | --- |
| Reference tube vs previous session | Difference between previous mean and start mean of the same metric ≤ `reference_sigma_multiplier` × independent blank SD, default 3σ | reject |
| Reference tube at session end | Difference between end mean and start mean, same 3σ limit | flag |
| Frame saturation | Saturated fraction of sampled chart patches or detected ROIs ≤ `frame_saturation_max: 0` | reject every tube in that frame |
| Chart CV-ΔE00 | Per-frame maximum mean ≤ 2.0, achromatic mean ≤ 1.5 | reject |
| Correction matrix change | Maximum ΔE00 relative to the start model ≤ `session_model_de00_max: 1.0` | flag |
| Difference between two controls | Maximum heat-neg ΔE00 in the same frame ≤ `control_de00_max: TBD` | reject |
| SD of 5 consecutive shots | L2 norm of the sample SD vector per direction/burst ≤ `burst_sd_max: TBD`; default columns `[u,v]` | reject |
| Capture time after addition | `abs(elapsed-N_sec)` ≤ `timing_tolerance_s: 5` in every frame | reject |
| Masked fraction | Maximum removed fraction ≤ `mask_fraction_max: 0.2` | reject that tube |
| Horizontal asymmetry | L2 norm of the left/right linear RGB median difference ≤ `horizontal_asymmetry_max: TBD` | flag |
| Three rotation directions | Maximum ΔE00 between per-direction linear XYZ means ≤ `rotation_de00_max: TBD` | flag |
| Trajectory deviation d | Calibrated d ≤ d_limit computed during calibration | flag |
| Calibration range | Below range/LOQ `< LOQ`, above upper limit `> upper`; no extrapolated concentration | flag, censoring kept |
| Matrix | Existing `matrix_mismatch` result | flag |

Whole-image saturation is kept as a separate diagnostic. Saturation in a patch or in any tube ROI propagates rejection to all tubes in the same frame. Existing rejections such as ROI saturation or detection failure are kept. A burst that is incomplete or contains a rejected frame is not rebuilt from the surviving frames. If rotation is not used, `ROTATION_NOT_ACQUIRED` is recorded. If `colormodel.session_start_de00_max` remains in the settings, it warns as the stricter limit; new settings use `qc`.

Chart CV-ΔE00 is a leave-patch-out check of patches that share the tone curve, not an independent validation of the whole linearisation. Pixel standard errors and the SD of consecutive frames do not replace independent repositioning error.

If a first-level control is rejected by the new QC, its samples are rejected too. On rejection, the final concentration and prediction interval are left empty and marked `rejected`. Measurements, the original prediction JSON and the rejection evidence are kept for audit. Rejected samples do not require fake calibration input or predictions; concentrations are marked complete only when every remaining sample has a prediction.

### Reference tubes and blank evidence

Pass [qc_reference.template.csv](config/qc_reference.template.csv) to `--reference-data`. Its columns are `session_id,source_session_id,reference_id,phase,replicate_id,metric,value,captured_at`.

- `session_id` is the session being evaluated and `reference_id` is the same reference tube. `phase` is `previous/start/end/blank`. The previous session records a different `source_session_id`; the others record the current session. The order previous < start < end and the time zones are checked.
- Previous/start/end values are reference-tube burst representatives computed after linear aggregation. Each blank row is **the representative of one independently prepared blank container**. Do not enter repeats of the same frame or container as independent blanks. Duplicate `replicate_id` values within a phase are refused.
- `metric` is an explicitly named scalar metric including its unit and must match `qc.reference_metric`. The blank sample SD (ddof=1) is computed directly. Fewer than 2 blanks or an SD of 0 gives an indeterminate warning. This does not replace the M6 LOD/LOQ rule of ≥20 blanks and trajectory-direction σ_s.
- Multiple reference tubes are evaluated separately, the strictest result is applied, and all means, SDs and differences are kept as evidence. The CSV hash is recorded in provenance. A missing file or phase gives a "cannot confirm" warning.

## Calibration, V7 and gates

Enter concentration lists with [concentrations.template.csv](config/concentrations.template.csv). Real concentration lists are never written into the code. See [calibration_input.md](config/calibration_input.md) for the input schema and [milestone7_input.md](config/milestone7_input.md) for V7 and gates.

```powershell
.\.venv\Scripts\colorimetry.exe calibrate --calibration-data data/calibration.csv --concentrations data/concentrations.csv --samples data/sample_features.csv --blank data/blank.csv --config config/photometry.yaml --fixture config/fixture.yaml --output outputs/calibration_01
.\.venv\Scripts\colorimetry.exe v7-compare --calibration-data data/cc.csv --concentrations data/concentrations.csv --blank data/cc_blank.csv --config config/photometry.yaml --fixture config/fixture.yaml --output outputs/v7_01
.\.venv\Scripts\colorimetry.exe gates co2-drift --data data/co2.csv --pilot data/pilot.csv --config config/photometry.yaml --fixture config/fixture.yaml --output outputs/co2_01
.\.venv\Scripts\colorimetry.exe gates time-color --data data/time.csv --blank data/time_blank.csv --config config/photometry.yaml --fixture config/fixture.yaml --output outputs/timing_01
```

The default primary calibration is a monotone PCHIP from the arc length s of a spline trajectory to concentration. Setting `calibration.model` to `trajectory_pchip/four_pl/pls/gp` uses the same model for the point estimate, the concentration-unit resampled PI and the exported distribution. Trajectory-model features are selected with `metrics.primary` (uv/Lab/deltaA/multichannel). 4PL uses `baseline_column`; PLS/GP use `alternative_columns`. Each model needs the independent repositioning SD and blanks of its features. d is a perpendicular-distance diagnostic of the selected features; whatever the primary model, extrapolated concentrations are never reported. Alternative models also store a ≥1,000-sample PI and the full distribution when their feature SD and blanks are available; otherwise `pi_status/pi_error` is recorded.

V7 compares models on the same Colorimetric-CC concentration folds and selects by complete CV scores on inner concentrations, simplicity and LOD rules. End-point folds are outside the range and are censored. `TBD` in gates is INDETERMINATE, and the capture N is fixed by a person. Real thresholds, pilots and matrices are not fixed from synthetic results. The storage-buffer setting for the negative group is recorded in the config and the result tables.

The stage-by-stage raw reprocessing comparison of SOP 10.1 is `v7-stages`. Record the baseline, per-stage changes and simplicity ranking of `selection.stage_comparison` before running. Changing colour correction, ROI or representative values reprocesses the same originals; metric and calibration-model comparisons reuse the baseline representatives. Each alternative is compared separately against the fixed baseline, so several changes are never applied at once. Profile ROI needs measured `profile_incident_rgb`, and the central-band result is kept too. The final choice is written into the settings and then frozen; it is never changed automatically. The M3 colour correction is a 13-term root-polynomial and is enabled **only with 140 patches**.

```powershell
.\.venv\Scripts\colorimetry.exe v7-stages --session data/cc_session.yaml --layout data/cc_log.csv --concentration-map data/cc_map.csv --concentrations data/concentrations.csv --config config/photometry.yaml --fixture config/fixture.yaml --output outputs/v7_stages_01
.\.venv\Scripts\colorimetry.exe buffer-overlap --image data/overlap.jpg --layout data/buffer_plate.csv --config config/photometry.yaml --fixture config/fixture.yaml --output outputs/buffer_overlap_01
```

In stage-by-stage V7 logs, `role` distinguishes `standard/blank` from real controls and records `matrix_id`. The [concentration map template](config/v7_concentration_map.template.csv) maps sample_id → concentration_id for independent standard tubes; concentrations are in a separate CSV. The [buffer plate template](config/buffer_plate.template.csv) specifies phosphate/TAPS, pH and independent replicates for 18 wells. Plate ΔA is computed only with an explicit `--reference-well A1`; there is no implicit control. The CO₂ gate requires independent containers at different time points and fails whenever the SD is equal to or larger than the expected signal, regardless of the chosen threshold.

## Agreement, H⁺ and degradation

```powershell
.\.venv\Scripts\colorimetry.exe agreement --pairs data/pairs.csv --repeatability data/replicates.csv --config config/photometry.yaml --output outputs/agreement_01
.\.venv\Scripts\colorimetry.exe hplus-equivalent --species data/species.csv --config config/photometry.yaml --output outputs/equivalents_01
.\.venv\Scripts\colorimetry.exe degradation --calibration-dir outputs/calibration_01 --report-dir outputs/run_02/report --inputs data/degradation.csv --config config/photometry.yaml --output outputs/degradation_01
```

[Agreement and H⁺ inputs](config/agreement_input.md): Bland–Altman, Deming, Passing–Bablok and ICC(2,1) with CIs, CV_r/CV_R per concentration, and lay-person vs researcher comparison. H⁺ equivalent = 2·TPA + MHET + 0·BHET; TPA equivalent divides by `h_per_tpa` (default 2). This is a stoichiometric equivalent in a common molar unit, not pH. [Degradation inputs](config/degradation_input.md) reuse the full joint draws and completed QC of an existing calibration and propagate the uncertainty of volume, additional dilution and initial equivalents. Censoring is never dropped or clipped to 0–100%, and the result is kept distinct from real PET mass loss.

## Outputs and blinding

Intermediate measurement files of `run` are in `measurement/` and final files in `report/`. The standalone `report` command writes directly to the given folder.

| File | Contents |
| --- | --- |
| `results.csv` | One row per tube: linear RGB, XYZ, u′v′, Lab*, ΔA, s/d, concentration and prediction interval, rejection and reason, status/reason/value/limit per QC rule, logs, settings hash and commit |
| `qc_log.csv` | Per tube × rule: decision, value, limit, unit and detailed evidence JSON |
| `session_qc.csv` | Per session: total tubes/samples, rejection count and rate, warnings |
| `treatment_qc.csv` | Rejection rate per treatment group vs other groups; warns when higher |
| `report.md` | Tube, session and treatment-group summary with interpretation limits |
| `rules.json`, `provenance.json`, `photometry.used.yaml` | Pre-run rules, settings/original/input hashes, source fingerprint and commit |
| `completion.json` | Completion state, concentration completion, result hashes including QC files |

The denominator of the rejection rate is the number of physical tubes, not frames. Treatment-group comparison uses sample roles only, and a group-imbalance warning does not imply statistical significance.

`measurement/` keeps the existing `tubes.csv`, `directions.csv`, `rotation_differences.csv`, `pair_differences.csv`, `burst_pair_differences.csv`, the capture log, overlays, ROI masks and the frame/patch/linear NPZ files in `preprocess/`. The calibration folder keeps `concentrations.csv`, `alternative_predictions.csv`, `bootstrap_distribution.csv`, `bootstrap_resamples.csv`, trajectory/blank projections and LOD/LOQ evidence.

Store the blind map separately in the `blind_label,true_concentration,concentration_unit` format of [blind_map.template.csv](config/blind_map.template.csv). A capture log containing a `true_concentration` column is refused. `unblind` checks concentration completion and result/QC/rule hashes **before reading the map**, and blocks incomplete, tampered, duplicated or unit-mismatched input. It merges into a separate `unblinded.csv` and computes errors only for rows with valid quantitative values. Original results and models are never changed.

## Other individual commands

`synth` and `composition-select` explore plate compositions, `synth-tubes` makes synthetic cylinders, and `preprocess` preprocesses frames. `measure --metrics-only` gives intermediate measurements; the default `measure`, `run` and `report` perform full QC. See `colorimetry <command> --help` for each command's inputs.

```powershell
.\.venv\Scripts\colorimetry.exe freeze --stage acquisition --config config/photometry.yaml --fixture config/fixture.yaml --reason "record of confirmed capture conditions"
.\.venv\Scripts\colorimetry.exe freeze --stage analysis --config config/photometry.yaml --fixture config/fixture.yaml --reason "record of validated analysis criteria"
.\.venv\Scripts\colorimetry.exe measure --check-only --config config/photometry.yaml --fixture config/fixture.yaml
```

The shipped real-capture settings keep `TBD` values and `frozen: false`; fill them in and freeze them for your own setup. Calibration prediction intervals are conditional on the fixed preprocessing, buffer correction and blank LOQ and do not propagate those estimation errors. A successful synthetic run does not fix real QC limits, capture N or model choice.
