# PetColor — 스마트폰 비색 분석 엔진

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24888444.svg)](https://doi.org/10.5281/zenodo.24888444)

PET 분해 효소(FAST-PETase) 반응으로 생긴 산을 pH 지시약 색 변화로 바꾸고, 색상표와 함께 찍은 스마트폰 사진에서 그 색을 정량하는 연구용 분석 엔진이다. 2026 청소년 노벨캠프 연구(팀 공과사)에서 개발했다.

> **연구 단계 안내.** 이 엔진으로 얻은 실물 촬영 결과는 모두 탐색(EXPLORATORY) 단계이며 독립 검증 전이다. 1차 실측(HCl 0–320 µM 표준 13단계, 스마트폰 3대, 사진 84장 중 55장 QC 통과)의 b* 검량에서 탐색적 검출한계(HCl 등가)는 다음과 같다. QC 통과 사진만 쓴 곡선(1대)은 68 µM이고, QC 실패 사진까지 포함한 진단용 곡선(1대)은 44 µM이다. 나머지 1대는 QC를 통과한 무첨가 대조군이 20개 미만이라 산출하지 않았다. 기기 간 ICC(2,1)는 QC 통과 공통 시료 기준 0.86(n 4, 95% CI 0.15–0.99)이고, QC 실패를 포함한 진단값은 0.90(n 56, 95% CI 0.64–0.96)이다. 발표 자료의 순위상관 0.93–0.97은 이 엔진이 아니라 별도 탐색 스크립트로 계산한 보정 전 log(R/G) 값이며, 그 스크립트는 이 저장소에 없다. 실제 분해 시료(2차)는 신호가 검출한계보다 작아 µM 정량에 이르지 못했다. 소프트웨어 검사 통과는 실물 정량 성능을 뜻하지 않는다. 원본 사진과 실측 결과는 이 저장소에 포함하지 않는다.

- 개발: Hyun Joo (주현)
- 라이선스: [MIT](LICENSE)
- 인용: DOI [10.5281/zenodo.24888444](https://doi.org/10.5281/zenodo.24888444)(모든 버전, 항상 최신으로 연결). v0.1.0만 가리키는 DOI는 [10.5281/zenodo.24888445](https://doi.org/10.5281/zenodo.24888445). 세부 형식은 [CITATION.cff](CITATION.cff) — 관련 논문이 나오면 그 정보를 함께 적는다.

웹 화면(별도 저장소, 비공개)은 이 엔진의 `web_server.py`·`web_bridge.py` API를 호출한다. 구조와 입력 계약은 [웹앱 안내](docs/WEBAPP.md)에 있다.

마일스톤 **0–9** 구현: JPEG/HEIF·RAW 전처리, 튜브 대표값·대조군 차분, 선택한 검량 모델의 예측구간, V7 단계별 비교, 게이트, 전체 QC·맹검, 일치도 통계·H⁺ 등가와 기존 검량 분포를 쓰는 분해율 Monte Carlo. 실제 촬영 성능과 초안 QC 임계값은 아직 검증하지 않았다.

실물 촬영은 [입력 폴더 안내](inputs/real_capture/README.md)에서 시작한다. 기존 양식을 재사용한 미동결 YAML·빈 CSV·원본 보관 폴더, [촬영 체크리스트](inputs/real_capture/CHECKLIST.md)와 [단계별 실행 명령](inputs/real_capture/RUNBOOK.md)을 제공한다. 실제 좌표·농도·매트릭스·QC 허용값은 직접 확인해 채운다.

촬영 전에는 `colorimetry check-inputs --root inputs/real_capture --dataset cc --phase capture`로 파일별 TBD·필수 빈칸·경로·CSV 연결을 점검한다. 촬영 후에는 `--phase analysis`로 실제 파일과 측정 입력까지 검사한다. `--format json`도 지원하며 입력을 수정하거나 맹검 대응표를 읽지 않는다.

## 설치와 검사

이 폴더를 작업 디렉터리로 사용한다. Python 3.11 이상이 필요하며 Windows/Python 3.12에서 검증했다. PowerShell에서 환경 활성화 없이 실행할 수 있다.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.lock.txt
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\colorimetry.exe --help
```

VS Code 인터프리터는 `.venv/Scripts/python.exe`로 선택한다. DNG는 선택 의존성 `pip install -e ".[raw]"`가 필요하다. NPY/TIFF+JSON은 합성 RAW 입력이다. 다른 Python 버전에서는 잠금 파일의 배포본 호환성을 확인하고 테스트한다. OpenCV 배포판은 `opencv-python` 하나를 사용한다.

## 통합 실행

```mermaid
flowchart LR
  A[세션 이미지와 촬영 로그] --> B[measure: 선형화·튜브·차분]
  B --> C[report: 전체 QC·튜브당 한 행]
  D[calibrate: 농도 CSV·blank·재배치 오차] --> C
  C --> E[완료 파일·해시 검증]
  F[분리 보관한 맹검 대응표] --> G[unblind 별도 명령]
  E --> G
```

`measure` 기본 경로는 이미지 측정→전체 QC→튜브당 한 행의 보고서다. `run`은 같은 경로를 제공하며 기존 측정 폴더 재사용도 지원한다. 중간 지표만 필요하면 `measure --metrics-only`를 명시한다. `calibrate`는 별도 단계이며, `--calibration-dir`로 이미 계산한 결과를 연결한다. 예측 입력 특징값이나 선택 모델이 튜브 보고서의 설정과 다르면 병합을 거부한다.

```powershell
# 새 이미지 → 측정 → 전체 QC 보고서
.\.venv\Scripts\colorimetry.exe measure --session data/session.yaml --layout data/capture_log.csv --config config/photometry.yaml --fixture config/fixture.yaml --reference-data data/qc_reference.csv --output outputs/run_01

# 기존 측정·검량 재사용 → 전체 QC 보고서
.\.venv\Scripts\colorimetry.exe run --measurement-dir outputs/run_01/measurement --calibration-dir outputs/calibration_01 --reference-data data/qc_reference.csv --config config/photometry.yaml --fixture config/fixture.yaml --output outputs/run_02

# 보고서만 작성; 별도 확장 촬영 로그로 연결 가능
.\.venv\Scripts\colorimetry.exe report --measurement-dir outputs/measurement --capture-log data/capture_log.csv --calibration-dir outputs/calibration_01 --config config/photometry.yaml --fixture config/fixture.yaml --output outputs/report_01

# 농도 계산 완료 후에만 별도 명령으로 맹검 해제
.\.venv\Scripts\colorimetry.exe unblind --report-dir outputs/run_02/report --mapping private/blind_map.csv --output outputs/unblinded_01
```

실제 입력에는 촬영·분석 동결이 필요하다. 동결 전 실제 탐색은 `--exploratory`로 표시한다. Validation은 동결 검사를 통과하고 `--final-eval`을 지정해야 하며 exploratory 접근은 거부한다. 이 옵션은 독립 실물 검증을 대신하지 않는다.

`run`·`report`·V7·게이트·맹검 출력에는 **새 빈 폴더**를 사용한다. 종료 코드 **0**은 처리 완료(경고가 있을 수 있음), **1**은 저장된 결과에 기각 또는 게이트 실패/판정보류가 있음, **2**는 입력·접근 오류다. 0이 과학적 검증 통과를 뜻하지 않는다. 기각된 프레임·튜브도 표와 로그에 남는다.

### 합성 이미지로 통합 경로 확인

```powershell
.\.venv\Scripts\colorimetry.exe synth-session --report-ready --output outputs/m8_input --input-format jpeg_heif
.\.venv\Scripts\colorimetry.exe run --session outputs/m8_input/session.yaml --layout outputs/m8_input/tube_layout.csv --config outputs/m8_input/photometry.yaml --fixture outputs/m8_input/fixture.yaml --output outputs/m8_run
```

`--report-ready`는 규격 파일명과 확장 로그를 생성한다. `--input-format raw`도 지원한다. 합성 조건·로트·수행자는 SYNTHETIC으로 표시한다. SOP 9장의 포화 QC는 샘플링 패치·ROI에 0% 기준을 적용하고 검은 ArUco 마커는 포함하지 않는다. 기본 예제는 경고를 보존하며 종료 코드 0으로 끝난다. 검량 입력을 주지 않았으므로 농도 완료나 맹검 해제는 허용되지 않는다.

## 입력과 시료 연결

세션은 [session.example.yaml](config/session.example.yaml), 운영 촬영 로그는 [operational_capture_log.template.csv](config/operational_capture_log.template.csv)를 복사해서 채운다. 이미지 상대 경로는 세션 YAML 또는 해당 로그 CSV의 폴더 기준이다. 세션 images의 모든 프레임/슬롯을 정확히 한 번 연결한다.

- 파일명: `YYYYMMDD_S##_F###_#.dng`. 기존 jpg/jpeg/heic/heif와 합성 npy/tif/tiff도 같은 이름 규칙을 사용한다. 날짜·세션·프레임·양의 촬영 번호를 검증한다. **시료 ID는 파일명에서 추정하지 않는다.**
- 보고서 필수 로그: `image,slot,session_id,frame_id,sample_id,container_id,role,indicator_added_at,captured_at,direction,room_temperature_c,operator,tube_lot,notes`. notes는 빈 값이 가능하다. 타임스탬프는 시간대가 있는 ISO 8601이다.
- 이미지 측정에는 기존 M5 로그인 `label,mass_before_g,mass_after_g,enzyme_added_at,buffer_added_at,incubator_position,aliquot_at,sample_temperature_c`도 필요하다. label의 실험·조건 코드는 `capture_log` 설정의 사전에 등록한다. 명목 시간과 실제 반응 시간을 구분하며 증발률은 기록만 한다.
- `container_id`는 물리적 튜브, `sample_id`는 그 튜브의 시료/난수 라벨이다. 한 보고서에서 서로 다른 첨가 사건·시료·역할·튜브 로트를 같은 용기로 합치지 않는다. 기본은 방향별 연속 5장, 회전 사용 시 3방향이다. 반복 burst는 `burst_id`로 구분한다.
- 처리군별 기각 편중을 보려면 **맹검 상태에서 공개해도 되는** `treatment_group`을 로그에 입력한다. 없으면 편중 확인 불가 경고를 남긴다. 난수 라벨이나 참 농도로 처리군을 추정하지 않는다.
- 폰 모델·촬영 앱/버전·ISO·셔터·초점 등은 읽을 수 있는 EXIF와 `acquisition` 기대값을 비교한다. 미제공은 확인 불가, 미정 기대값은 미확정, 다르면 불일치 경고다. EXIF는 HDR/잠금·조명 상태 전체를 증명하지 않는다.

색상표는 출처·판 버전이 있는 실제 XYZ(D50, 2°) CSV를 `chart.reference_csv`로 연결한다. fixture도 실제 치수와 좌표가 필요하다. 합성 기준값·기하는 실제 분석에서 거부한다. JPEG/HEIF는 ICC/EOTF와 무채색 PCHIP, RAW는 원본 black/white/CFA 정규화 후 처리하며 모두 선형 공간에서 평균한다. dark/flat을 켜면 같은 조건의 독립 보정 프레임이 필요하다. JPEG 공유 톤 응답 가정과 지원 범위 밖 dark 변환은 경고로 남긴다.

## 전체 QC 규칙

판정은 `pass/flag/reject`와 사유를 반환한다. **경계값과 같으면 통과**, 초과하면 아래 조치를 적용한다. 빠진 값·TBD는 `flag`이며 0이나 통과로 바꾸지 않는다. `qc.thresholds_validated: false`는 별도 경고다. 실물 분석 동결에는 검증 완료와 확정된 기준이 필요하다.

| 규칙 | 값·설정 | 위반 시 |
| --- | --- | --- |
| 이전 세션 기준 튜브 | 같은 지표의 이전 평균과 시작 평균 차이 ≤ `reference_sigma_multiplier` × 독립 blank SD, 기본 3σ | reject |
| 세션 종료 기준 튜브 | 종료 평균과 시작 평균 차이, 같은 3σ 기준 | flag |
| 프레임 포화 | 샘플링 색상표 패치 또는 검출 ROI 포화 비율 ≤ `frame_saturation_max: 0` | 해당 프레임에 찍힌 튜브 reject |
| 색상표 CV-ΔE00 | 프레임별 최대 평균 ≤ 2.0, 무채색 평균 ≤ 1.5 | reject |
| 보정 행렬 변화 | 시작 모델 대비 최대 ΔE00 ≤ `session_model_de00_max: 1.0` | flag |
| 두 대조군 차이 | 같은 프레임의 heat-neg ΔE00 최대 ≤ `control_de00_max: TBD` | reject |
| 연속 5장 SD | 방향·burst별 표본 SD 벡터의 L2 크기 ≤ `burst_sd_max: TBD`; 기본 열 `[u,v]` | reject |
| 첨가 후 촬영 시각 | 모든 프레임에서 `abs(elapsed-N_sec)` ≤ `timing_tolerance_s: 5` | reject |
| 마스킹 비율 | 최대 제거 비율 ≤ `mask_fraction_max: 0.2` | 해당 튜브 reject |
| 가로 비대칭 | 좌·우 선형 RGB 중앙값 차이의 L2 크기 ≤ `horizontal_asymmetry_max: TBD` | flag |
| 회전 3방향 | 방향별 선형 XYZ 평균 사이의 최대 ΔE00 ≤ `rotation_de00_max: TBD` | flag |
| 궤적 이탈 d | 검량 결과 d ≤ 검량에서 계산한 d_limit | flag |
| 검량 범위 | 범위/LOQ 미만 `< LOQ`, 상한 초과 `> 상한`; 외삽 농도 없음 | flag·검열 유지 |
| 매트릭스 | 기존 `matrix_mismatch` 결과 | flag |

전체 화면 포화율은 별도 진단값으로 보존한다. 패치 포화나 어느 튜브 ROI의 포화든 같은 프레임의 모든 튜브에 기각을 전파한다. ROI 포화·검출 실패 등 기존 기각도 유지한다. 불완전하거나 기각 프레임이 포함된 burst는 살아남은 프레임만으로 복구하지 않는다. 회전을 사용하지 않았으면 `ROTATION_NOT_ACQUIRED`로 기록한다. `colormodel.session_start_de00_max`가 설정에 남아 있으면 더 엄격한 한계로 경고하며 새 설정은 `qc`를 사용한다.

색상표 CV-ΔE00는 톤커브를 공유한 패치 제외 검증이며, 전체 선형화 과정의 독립 검증은 아니다. 화소 표준오차와 연속 프레임 SD도 독립 재배치 오차를 대신하지 않는다.

새 QC로 1차 대조군이 기각되면 시료도 기각한다. 기각 시 최종 농도·예측구간은 비우고 `기각`으로 표시한다. 측정값·원래 예측 JSON·기각 근거는 감사 목적으로 남긴다. 기각 시료에는 가짜 검량 입력/예측을 요구하지 않으며, 나머지 시료의 예측은 모두 있어야 농도 완료로 표시한다.

### 기준 튜브와 blank 근거

`--reference-data`에 [qc_reference.template.csv](config/qc_reference.template.csv)를 지정한다. 열은 `session_id,source_session_id,reference_id,phase,replicate_id,metric,value,captured_at`이다.

- `session_id`는 평가 대상 세션, `reference_id`는 동일 기준 튜브다. phase는 `previous/start/end/blank`다. 이전 세션은 다른 `source_session_id`, 나머지는 현재 세션을 기록한다. 이전 < 시작 < 종료 순서와 시간대를 검사한다.
- 이전/시작/종료 값은 선형 집계 후 지표를 계산한 기준 튜브 burst 대표값이다. blank의 한 행은 **독립 준비한 blank 용기 하나의 대표값**이다. 같은 프레임/용기 반복을 독립 blank로 입력하지 않는다. phase 안의 replicate_id 중복을 거부한다.
- `metric`은 단위를 포함해 명시한 동일 스칼라 지표이며 `qc.reference_metric`과 일치해야 한다. blank 표본 SD(ddof=1)를 직접 계산한다. blank가 2개 미만이거나 SD가 0이면 판정보류 경고다. 이는 M6 LOD/LOQ의 blank ≥20개·궤적 방향 σ_s 규칙을 대체하지 않는다.
- 여러 기준 튜브는 각각 평가해 가장 엄격한 판정을 적용하고 모든 평균·SD·차이를 근거에 남긴다. CSV 해시를 provenance에 기록한다. 파일이나 phase가 없으면 확인 불가 경고다.

## 검량·V7·게이트

농도 목록은 [concentrations.template.csv](config/concentrations.template.csv)로 입력한다. 코드에 실제 농도 목록을 넣지 않는다. 입력 스키마는 [calibration_input.md](config/calibration_input.md), V7·게이트는 [milestone7_input.md](config/milestone7_input.md)를 참고한다.

```powershell
.\.venv\Scripts\colorimetry.exe calibrate --calibration-data data/calibration.csv --concentrations data/concentrations.csv --samples data/sample_features.csv --blank data/blank.csv --config config/photometry.yaml --fixture config/fixture.yaml --output outputs/calibration_01
.\.venv\Scripts\colorimetry.exe v7-compare --calibration-data data/cc.csv --concentrations data/concentrations.csv --blank data/cc_blank.csv --config config/photometry.yaml --fixture config/fixture.yaml --output outputs/v7_01
.\.venv\Scripts\colorimetry.exe gates co2-drift --data data/co2.csv --pilot data/pilot.csv --config config/photometry.yaml --fixture config/fixture.yaml --output outputs/co2_01
.\.venv\Scripts\colorimetry.exe gates time-color --data data/time.csv --blank data/time_blank.csv --config config/photometry.yaml --fixture config/fixture.yaml --output outputs/timing_01
```

기본 주 검량은 스플라인 궤적의 호 길이 s → 농도 단조 PCHIP다. `calibration.model`을 `trajectory_pchip/four_pl/pls/gp`로 바꾸면 실제 점추정·농도 단위 재표본 PI·내보낸 분포에 같은 모델을 쓴다. 궤적 모델의 특징은 `metrics.primary`(uv/Lab/deltaA/multichannel)로 선택한다. 4PL은 `baseline_column`, PLS/GP는 `alternative_columns`를 쓴다. 모델별 특징의 독립 재배치 SD와 blank가 필요하다. d는 선택 특징의 수직 거리 진단이며 주 모델이 어떤 것이든 외삽 농도는 보고하지 않는다. 대안 모델도 해당 특징 SD·blank가 있으면 ≥1,000회 PI와 전체 분포를 병행 저장하고 부족하면 `pi_status/pi_error`를 남긴다.

V7는 같은 Colorimetric-CC 농도 fold로 비교하고 내부 농도의 완전한 CV 점수·단순성·LOD 규칙으로 선택한다. 끝점 fold는 범위 밖이므로 검열한다. 게이트의 TBD는 INDETERMINATE이며 촬영 N은 사람이 확정한다. 실제 임계값·파일럿·매트릭스는 합성 결과로 확정하지 않는다. 음성군의 보관 버퍼 수령 설정은 config와 결과 표에 기록한다.

SOP 10.1의 단계별 원본 재처리 비교는 `v7-stages`다. `selection.stage_comparison`의 baseline·단계별 changes·단순성 순위를 실행 전에 기록한다. 색 보정·ROI·대표값을 바꾸면 동일 원본을 재처리하고 지표·검량 모델 비교는 baseline 대표값을 재사용한다. 각 대안을 고정 baseline과 따로 비교하므로 여러 변경을 한꺼번에 적용하지 않는다. profile ROI는 실측 `profile_incident_rgb`가 필요하며 중앙 띠 결과도 보존한다. 최종 선택은 설정에 명시한 뒤 동결하며 자동 변경하지 않는다. M3 색 보정은 13항 root-polynomial이며 **140패치에서만** 활성화된다.

```powershell
.\.venv\Scripts\colorimetry.exe v7-stages --session data/cc_session.yaml --layout data/cc_log.csv --concentration-map data/cc_map.csv --concentrations data/concentrations.csv --config config/photometry.yaml --fixture config/fixture.yaml --output outputs/v7_stages_01
.\.venv\Scripts\colorimetry.exe buffer-overlap --image data/overlap.jpg --layout data/buffer_plate.csv --config config/photometry.yaml --fixture config/fixture.yaml --output outputs/buffer_overlap_01
```

단계별 V7 로그의 role은 `standard/blank`와 실제 대조군을 구분하고 `matrix_id`를 기록한다. [농도 연결 템플릿](config/v7_concentration_map.template.csv)은 독립 표준 튜브의 sample_id→concentration_id이며 농도는 별도 CSV다. [버퍼 플레이트 템플릿](config/buffer_plate.template.csv)은 18웰의 phosphate/TAPS·pH·독립 반복을 지정한다. `--reference-well A1`처럼 명시해야 플레이트 ΔA를 계산하며 암묵적 대조군은 없다. CO₂ 게이트는 서로 다른 시점의 독립 용기를 요구하고, SD가 예상 신호와 같거나 크면 선택 임계값과 무관하게 실패한다.

## 일치도·H⁺·분해율

```powershell
.\.venv\Scripts\colorimetry.exe agreement --pairs data/pairs.csv --repeatability data/replicates.csv --config config/photometry.yaml --output outputs/agreement_01
.\.venv\Scripts\colorimetry.exe hplus-equivalent --species data/species.csv --config config/photometry.yaml --output outputs/equivalents_01
.\.venv\Scripts\colorimetry.exe degradation --calibration-dir outputs/calibration_01 --report-dir outputs/run_02/report --inputs data/degradation.csv --config config/photometry.yaml --output outputs/degradation_01
```

[일치도·H⁺ 입력](config/agreement_input.md): Bland–Altman·Deming·Passing–Bablok·ICC(2,1)와 CI, 농도별 CV_r/CV_R, 일반인–연구자 비교. H⁺ 등가=2·TPA+MHET+0·BHET, TPA 등가는 설정 h_per_tpa(기본 2)로 나눈다. 공통 몰 농도 단위의 화학량론적 등가이며 pH가 아니다. [분해율 입력](config/degradation_input.md)은 기존 검량의 전체 공동 draw와 완료 QC를 재사용하고 부피·추가 희석·초기 등가량의 불확도를 전파한다. 검열을 버리거나 0–100%로 자르지 않으며 실물 PET 질량 손실률과 구분한다.

## 산출물과 맹검

`run`의 측정 중간 파일은 `measurement/`, 최종 파일은 `report/`에 있다. `report` 단독 명령은 지정한 폴더에 바로 저장한다.

| 파일 | 내용 |
| --- | --- |
| `results.csv` | 튜브당 한 행: 선형 RGB, XYZ, u′v′, Lab*, ΔA, s/d, 농도·예측구간, 기각·사유, QC별 status/reason/value/limit, 로그, 설정 해시·커밋 |
| `qc_log.csv` | 튜브×규칙별 판정·값·한계·단위·상세 근거 JSON |
| `session_qc.csv` | 세션별 전체 튜브/시료 수, 기각 수·비율, 경고 |
| `treatment_qc.csv` | 시료 처리군별 기각률과 다른 처리군 기각률; 더 높으면 편중 경고 |
| `report.md` | 튜브·세션·처리군 요약과 해석 제한 |
| `rules.json`, `provenance.json`, `photometry.used.yaml` | 처리 전 규칙, 설정·원본·입력 해시, 소스 지문·커밋 |
| `completion.json` | 완료 상태, 농도 완료 여부, QC 파일을 포함한 결과 해시 |

기각률의 분모는 프레임 수가 아닌 물리적 튜브 수다. 처리군 비교는 시료 역할만 사용하며 편중 경고는 통계적 유의성을 뜻하지 않는다.

`measurement/`에는 기존 `tubes.csv`, `directions.csv`, `rotation_differences.csv`, `pair_differences.csv`, `burst_pair_differences.csv`, 촬영 로그·오버레이·ROI 마스크와 `preprocess/`의 프레임·패치·선형 NPZ가 남는다. 검량 폴더에는 `concentrations.csv`, `alternative_predictions.csv`, `bootstrap_distribution.csv`, `bootstrap_resamples.csv`, 궤적/blank 투영과 LOD/LOQ 근거가 남는다.

맹검 대응표는 [blind_map.template.csv](config/blind_map.template.csv)의 `blind_label,true_concentration,concentration_unit` 형식으로 별도 보관한다. 촬영 로그에 `true_concentration` 열을 넣으면 거부한다. `unblind`는 **대응표를 읽기 전에** 농도 완료와 결과·QC·규칙 해시를 검사한다. 미완료·변조·중복·단위 불일치를 차단한다. 별도 `unblinded.csv`에 병합하며 정량값이 유효한 행에만 오차를 계산한다. 원본 결과나 모델은 변경하지 않는다.

## 기존 개별 명령

`synth`·`composition-select`는 플레이트 조성 탐색, `synth-tubes`는 합성 원통, `preprocess`는 프레임 전처리다. `measure --metrics-only`는 중간 측정, 기본 `measure`·`run`·`report`는 전체 QC를 수행한다. 명령별 입력은 `colorimetry <명령> --help`로 확인한다.

```powershell
.\.venv\Scripts\colorimetry.exe freeze --stage acquisition --config config/photometry.yaml --fixture config/fixture.yaml --reason "확인한 촬영 조건 기록"
.\.venv\Scripts\colorimetry.exe freeze --stage analysis --config config/photometry.yaml --fixture config/fixture.yaml --reason "검증한 분석 기준 기록"
.\.venv\Scripts\colorimetry.exe measure --check-only --config config/photometry.yaml --fixture config/fixture.yaml
```

현재 기본 실제 설정은 TBD와 `frozen: false`를 유지한다. 실물 스마트폰/DNG·차트·재배치·여러 날 blank·독립 Validation 자료가 필요하다. 검량 PI는 고정된 전처리·버퍼 보정·blank LOQ에 조건부이며 해당 추정 오차 전체를 전파하지 않는다. 합성 성공으로 실제 QC 기준·촬영 N·모델 채택을 확정하지 않는다.
