# M7 후보 비교·게이트·튜브 보고서

`v7-compare`는 동일 CC 관측·농도 분할에서 준비된 지표·검량 후보를 비교한다. SOP 10.1의 색 보정·ROI·대표값까지 한 단계씩 바꾸는 원본 재처리 비교는 `v7-stages`로 제공한다. 두 경로 모두 Validation을 선택에 사용하지 않는다.

모든 명령은 새 출력 폴더를 요구한다. `rules.json`에 규칙·허용폭·설정 해시·소스 지문·커밋을 **관측 CSV를 읽기 전에** 저장한다. 결과를 본 뒤 같은 폴더의 규칙을 변경할 수 없다. 재실험은 새 폴더와 새 해시를 남긴다. 입력/설정은 완료 메타데이터의 SHA256으로 추적한다.

## V7 모델·지표 선택

```powershell
.venv/Scripts/python.exe -m colorimetry.cli v7-compare --calibration-data inputs/cc.csv --concentrations inputs/concentrations.csv --blank inputs/cc_blank.csv --config config/photometry.yaml --output outputs/v7-run1 --exploratory
```

- 설정과 관측/blank의 `dataset`은 `Colorimetric-CC`만 허용한다. Validation은 선택에 사용하지 않는다. 기존 촬영·분석 동결 검사를 유지하며 실제 동결 전 CC 비교는 `--exploratory`를 명시한다.
- 농도 목록은 M6의 농도 CSV 계약을 사용한다. nominal/hplc 축과 농도 단위를 설정에 명시한다. 0 anchor를 포함한 최소 6농도와 농도별 독립 반복 2개 이상, 독립 blank 20개 이상이 필요하다. 원칙상 10농도×3반복 설계를 사용한다.
- 검량 CSV: `observation_id,concentration_id,matrix_id,dataset,synthetic`와 모든 후보의 지표 열. blank CSV: `blank_id,frame_id,session_id,matrix_id,dataset,synthetic`와 동일한 지표 열. 두 표는 같은 단일 매트릭스여야 한다. 버퍼 보정 등 사전 처리를 끝낸 동일 조건의 CC 데이터를 입력한다. 기각 행을 후보마다 다르게 제거하지 않는다.
- `selection.candidates`에 `id,metric,model,columns`를 지정한다. 기본은 u′v′ 스플라인, Lab 스플라인, 단일 ΔA+4PL, ΔA 3채널 스플라인, 다채널 PLS/GP다. PLS 성분 수는 매 외부 fold의 학습 자료 안에서 다시 농도 단위 CV로 선택한다(최대 3). GP도 각 학습 fold에서만 표준화·적합·영역 검사를 한다.
- 농도 한 묶음의 모든 반복을 함께 제외한다. 양 끝 농도를 제외하면 검량 범위 밖이 되므로 외삽하지 않고 `endpoint_censored`/`< LOQ`/`> 상한`으로 보고한다. **선택 RMSE는 모든 후보의 동일한 내부 농도 fold로 계산**하고 농도마다 같은 가중치를 준다. 내부 fold의 미산출/실패가 하나라도 있으면 해당 후보를 탈락시킨다. 부분 유효값만으로 계산한 수치는 별도 진단 열이며 선택에 사용하지 않는다.
- 1차 기준은 RMSE. 최저 RMSE의 10% 이내(설정 `rmse_tolerance_fraction`)에서 지표 단순성(`simplicity_order`, 기본 uv → Lab → deltaA → multichannel), LOD, RMSE, 모델 순서, ID 순으로 선택한다. 모든 지표의 LOD는 해당 특징 궤적의 blank 방향 σ_s로 산출하므로 동일 채널을 쓰는 대안 모델끼리는 같은 LOD 근거를 공유한다.
- `candidates.csv`, `cv_predictions.csv`, `fold_tuning.json`, `selection.json`, `report.md`를 저장한다. 선택·탈락·실패 후보의 수치와 사유, 각 fold 학습 ID를 모두 남긴다. 선택된 후보가 실제 측정 설정을 자동 변경하지는 않는다. CC 선택 결과는 독립 Validation 성능이 아니다.

## CO₂ drift

```powershell
.venv/Scripts/python.exe -m colorimetry.cli gates co2-drift --data inputs/co2.csv --pilot inputs/pilot.csv --config config/photometry.yaml --output outputs/co2-run1 --exploratory
```

`co2_drift.template.csv`, `gate_pilot.template.csv`를 사용한다. 지표별 0/3/6/12 h에 독립 sample 용기 3개와 reference 1개 이상을 기록한다. 같은 용기 ID를 서로 다른 시점에 재사용하거나 같은 프레임을 독립 반복으로 세면 거부한다. 파일럿 `expected_signal`은 같은 `metric`·`unit`의 양수 크기다. **용기 SD가 예상 신호와 같거나 크면 FAIL**이며, 추가 임계값을 크게 주어도 우회되지 않는다. 검량 전 흡광도/색도 단위로도 판정한다.

시간별 평균·용기 간 표본 SD·기준 튜브 평균과의 차이, 0 h 대비 최대 절대 변화량, 시간 기울기/표준오차, 기준 대비 차이의 기울기를 기록한다. `gates.co2-drift`의 네 임계값은 예상 효소 신호 대비 최대 drift, 최대 용기 SD, 시간당 기울기, 최대 기준 차이의 허용 비율이다. 실제 승인값은 TBD로 유지한다. 위반한 확정 임계값이 있으면 FAIL, 위반은 없지만 TBD가 남으면 INDETERMINATE, 모두 확정하고 만족하면 PASS다.

선택적 `concentration,concentration_status,concentration_unit` 열을 주면, 같은 시점의 sample/reference가 모두 `quantified`인 경우에만 농도 평균·용기 SD·기준 차이를 병기한다. 검열된 농도는 평균하지 않는다. 지표값을 임의의 선형 비율로 농도로 바꾸지 않는다. `timepoints.csv`, `summary.csv`, `decision.json`, `report.md`를 출력한다.

## time-color와 N 후보

```powershell
.venv/Scripts/python.exe -m colorimetry.cli gates time-color --data inputs/timing.csv --blank inputs/timing_blank.csv --config config/photometry.yaml --output outputs/timing-run1 --exploratory
```

0–600초의 반복 프레임을 `time_color.template.csv`로 입력한다. 각 용기는 모든 시점에 있어야 한다. blank는 별도 `time_color_blank.template.csv`의 독립 관측 2개 이상으로 표본 SD를 계산한다. 같은 지표 단위인지 검사한다.

기울기(지표/초)를 blank SD(지표)에 직접 비교하지 않는다. `abs(slope) × noise_comparison_seconds`와 blank SD를 비교한다(기본 비교 시간 1초, 규칙 해시에 포함). 실제 촬영 간격 허용값 `max_gap_s`는 사용자가 검증한 수치를 넣으며 TBD면 통과를 확정하지 않는다. 관측 구간에서만 선형 보간하며 시간 외삽은 하지 않는다.

각 용기의 기울기를 검사하므로 반대 방향 변화가 평균에서 취소돼도 안정으로 판정하지 않는다. 관측 범위 안에서 1초 간격의 N 후보를 검사하고, N±5초의 양 끝과 내부 촬영 시점 모두에서 N 대비 최대 변화가 blank SD 이하인지 확인한다. 허용된 촬영 간격을 넘는 구간은 후보에서 제외한다. 지표별 후보와 모든 지표의 공통 후보 구간을 보고하고 **N 확정은 사람에게 남긴다**. `acquisition.N_sec`가 숫자면 해당 N±5초 변화량도 별도로 기록한다.

출력: `curves.csv`, `segments.csv`, `N_candidates.csv`, `summary.csv`, `decision.json`, `report.md`. 전체 0–10분을 촬영하지 않았으면 관측 범위만 제안하고 `complete_0_to_10min=false`로 표시한다. 촬영 사이의 실제 변화는 선형 보간 가정 밖에서 검증되지 않았다.

## 튜브당 결과와 촬영 기록

```powershell
.venv/Scripts/python.exe -m colorimetry.cli report --measurement-dir outputs/measure --capture-log inputs/m7_capture_log.csv --calibration-dir outputs/calibration --config config/photometry.yaml --output outputs/results-run1
```

M5의 `tubes.csv`, `pair_differences.csv`, `preprocess/frames.csv`와 확장 촬영 로그를 읽는다. 로그를 생략하면 측정 폴더의 `capture_log.csv`를 쓴다. `m7_capture_log.template.csv`에는 세션·프레임·슬롯·시료/용기 ID, 지시약 첨가/촬영 시각, 회전 방향, 실온, 수행자, 튜브 로트, 특이사항을 넣는다(특이사항은 빈 값 가능). 원래 M5 로그 필드도 함께 유지할 수 있다.

파일명은 `YYYYMMDD_S##_F###_#.dng`를 검증하며 현재 촬영 경로의 jpg/jpeg/heic/heif와 합성 RAW npy/tif/tiff 확장자도 허용한다. 날짜와 세션·프레임은 로그와 일치해야 한다. **파일명 끝 숫자로 시료 ID를 추정하지 않는다.** 같은 튜브의 여러 반응/지시약 첨가 사건을 한 보고서에서 평균하지 않으며, 별도 사건은 별도 보고서로 작성한다.

프레임 메타데이터가 기록된 원본 이미지 해시와 일치하는지 확인한다. EXIF 폰 모델, Software 앱·버전, ISO, 셔터와 설정에 있는 초점·조리개·초점거리·화이트밸런스를 비교하고 불일치/확인 불가를 경고한다. 제조사가 제공하지 않는 초점 잠금 정보를 EXIF에서 확인했다고 추측하지 않는다. 새 전처리에서는 실패 프레임도 읽을 수 있었던 메타데이터를 보존한다.

튜브마다 선형 RGB/XYZ를 방향별로 집계한 뒤 방향마다 같은 가중치로 대표값을 만들고 u′v′/Lab*로 변환한다. 실제로 선언된 단일 1차 대조 튜브의 대표값으로 ΔA를 다시 계산한다. 복수 1차 대조군이면 임의 선택하지 않는다. 프레임별 기각을 평균에서 지우지 않는다. 개별 관측·프레임·쌍별 QC와 촬영 로그 전체는 결과 행의 JSON 열에 남긴다.

`--calibration-dir`는 M6 출력 폴더다. `samples.used.csv`의 검량 입력 특징과 보고서의 튜브 대표 특징이 일치해야 농도·s/d·예측구간을 병합한다. 대표값이 다르면 이 튜브 집계값으로 검량 예측을 다시 실행해야 한다. 모든 sample 튜브의 농도 계산이 필요하고, 대조군/기준 튜브의 미검량 값은 빈 값으로 유지한다. 범위 초과/LOQ 미만을 숫자로 바꾸지 않는다.

검량 폴더 없이도 지표 보고서를 만들 수 있으나 농도 계산 완료로 표시하지 않는다. 출력은 `results.csv`(튜브당 한 행), `report.md`, 원본 입력 해시·규칙·완료 파일이다. Validation 보고서는 기존 가드에 따라 `--final-eval`이 필요하다. 전체 QC의 새 합격 임계값을 만들지는 않는다(M8 범위).

## 별도 맹검 해제

```powershell
.venv/Scripts/python.exe -m colorimetry.cli unblind --report-dir outputs/results-run1 --mapping private/blind_map.csv --output outputs/unblinded-run1
```

난수 시료 라벨은 로그의 `sample_id`로 제공하고, 라벨→실제 농도 대응표는 분석 입력과 분리해 보관한다. `blind_map.template.csv`는 헤더만 제공한다. 비교/게이트/보고서 명령은 대응표 인자를 받지 않는다. `unblind`만 대응표를 읽으며, 그 전에 농도 보고서의 완료 상태와 모든 기록 파일 해시를 검증한다. 미완료/변조 상태는 대응표를 읽기 전에 차단한다.

대응표는 계산된 라벨을 정확히 한 번씩 포함하고 결과 농도 단위와 같아야 한다. 정량 가능한 행의 오차만 계산하고 검열/기각 값은 수치로 대체하지 않는다. 별도 `unblinded.csv`와 감사 해시·보고서를 저장하며 원본 결과와 모델을 변경하지 않는다.

명령 종료 코드: 0 정상/통과, 1 선택 불가·게이트 실패/보류·기각 결과 존재(보고서는 보존), 2 입력/접근 오류.

## SOP 10.1 단계별 원본 비교

```powershell
.venv/Scripts/python.exe -m colorimetry.cli v7-stages --session inputs/cc_session.yaml --layout inputs/cc_log.csv --concentration-map inputs/cc_map.csv --concentrations inputs/concentrations.csv --config config/photometry.yaml --output outputs/v7-stages-run1 --exploratory
```

`selection.stage_comparison`에 baseline 후보, `baseline_simplicity_rank`, variants의 id/stage/changes/simplicity_rank를 관측 전에 선언한다. stage는 color_model/roi/estimator/metric/calibration_model 중 하나이며 다른 단계의 설정을 동시에 바꾸면 읽기 전에 거부한다. 색 보정·ROI·대표값은 같은 세션 원본/fixture/확장 로그를 재처리한다. 지표·검량 모델은 baseline의 물리 튜브 대표값을 재사용한다. 모든 대안은 고정 baseline과 따로 비교하고 설정을 자동 조합하지 않는다. 허용 RMSE 폭 안에서 미리 선언한 단계 단순성 순위→LOD→RMSE로 결정한다.

`v7_capture_log.template.csv`의 표준 role=standard, blank role=blank, 실제 음성/열 대조 역할과 matrix_id를 명시한다. **로그의 dataset=Colorimetric-CC, synthetic 열도 필수**이며 설정만 CC로 바꿔 Validation 행을 투입하면 영상 처리 전에 거부한다. calibration/blank는 하나의 일치 매트릭스여야 하고 기각 튜브를 제거하지 않는다. `v7_concentration_map.template.csv`는 독립 표준 튜브 sample_id→concentration_id의 일대일 연결이다. 농도 숫자는 별도 CSV에서만 읽는다. 같은 독립 튜브·blank·농도 fold를 유지한다. 프로파일 ROI에는 미리 측정한 profile_incident_rgb가 필요하며 없으면 대안을 미산출로 남긴다. 각 대안 설정은 자체 해시를 가진 CC 탐색으로 표시하며 원 설정의 동결 상태를 승계하지 않는다.

`stages.csv`에 baseline·모든 대안·미산출 사유와 baseline 대비 선택을, `cv_predictions.csv`에 fold별 결과를 저장한다. 영상 단계의 관측/마스크/오버레이/QC·설정은 각 대안 하위 폴더에 보존한다. 실제 영상에서는 모델/ROI/대표값을 같이 바꾸지 않는다. V7 점수는 선택용이며 독립 Validation 성능을 뜻하지 않는다.
