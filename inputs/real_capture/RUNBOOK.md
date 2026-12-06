# 실물 촬영 단계별 실행

TBD와 빈 CSV를 실제 기록으로 채운 뒤 필요한 단계만 실행합니다. 아래는 실행 순서이며 한 번에 붙여 넣는 자동 실행 스크립트가 아닙니다. 각 단계의 결과·QC를 확인하고 다음 단계로 진행하세요. 모든 출력 폴더는 새 경로를 사용하며 재실행 때 실행 번호를 바꿉니다.

## 1 작업 경로와 설정

PowerShell에서 저장소 루트를 작업 폴더로 사용합니다.

```powershell
Set-Location 'C:\Users\AA\Desktop\PetColor\노벨캠프\colorimetry'
$cliTask = Join-Path $PWD '.venv/Scripts/colorimetry.exe'
$inputTask = Join-Path $PWD 'inputs/real_capture'
$fixtureTask = Join-Path $inputTask 'config/fixture_real.yaml'
$pilotTask = Join-Path $inputTask 'config/photometry_pilot.yaml'
$ccTask = Join-Path $inputTask 'config/photometry_cc.yaml'
$timeTask = Join-Path $inputTask 'config/photometry_timeseries.yaml'
$validationTask = Join-Path $inputTask 'config/photometry_validation.yaml'
$layTask = Join-Path $inputTask 'config/photometry_lay.yaml'

& $cliTask --help
```

설정 파일은 모두 실물용 미동결 상태입니다. `reference/colorchecker.csv`와 실제 fixture를 채우고 [입력 안내](README.md)의 필수 설정·매트릭스를 먼저 기록합니다. CSV는 UTF-8로 저장하며 헤더는 유지합니다. 한 세션 YAML에 여러 세션을 섞지 않고, 추가 세션은 파일·로그를 복사해 별도로 만듭니다.

### 촬영 전 자동 점검

처음에는 전체 폴더를 확인하고, 해당 촬영을 준비할 때 dataset을 좁혀 반복합니다. 빈 양식 상태에서 종료 코드 1과 파일별 채울 항목이 나오는 것이 정상입니다.

```powershell
& $cliTask check-inputs --root $inputTask
& $cliTask check-inputs --root $inputTask --dataset pilot --phase capture
& $cliTask check-inputs --root $inputTask --dataset cc --phase capture
```

capture에서는 예정 이미지의 저장 폴더와 로그·배치를 먼저 확인합니다. 아직 없는 원본은 경고이며, 촬영 후에 생기는 측정값은 이후 단계로 표시합니다. 오류 파일의 항목/행/열을 채운 뒤 같은 명령을 다시 실행합니다. 미사용 기능과 정상적인 선택 빈칸을 임의의 0으로 채우지 않습니다.

JSON으로 저장하려면 출력 폴더를 먼저 준비하고 결과를 직접 저장합니다. 검사 명령 자체는 파일을 쓰지 않습니다. 기록을 보존하려면 아래 결과 파일의 번호를 바꾸어 사용합니다.

```powershell
New-Item -ItemType Directory -Force outputs | Out-Null
& $cliTask check-inputs --root $inputTask --dataset cc --phase capture --format json | Set-Content -Encoding utf8 outputs/real_input_check_cc_01.json
$LASTEXITCODE
```

종료 0은 입력 구조의 필수 오류 없음, 1은 보완할 파일 항목 존재, 2는 옵션·경로 오류입니다. 경고·이후 단계나 QC/동결 승인이 남을 수 있으므로 0을 실물 성능 합격으로 해석하지 않습니다.

## 2 파일럿 촬영과 시간 게이트

`sessions/pilot.yaml`, `logs/pilot.csv`에는 V1 재배치나 V5 반복 촬영처럼 실제 수행한 시험 하나를 연결합니다. 다른 시험·시료 준비 사건은 별도 복사본을 사용하세요. 파일럿 설정/로그/게이트 표의 dataset은 composition, synthetic은 false입니다.

```powershell
& $cliTask measure --metrics-only --session "$inputTask/sessions/pilot.yaml" --layout "$inputTask/logs/pilot.csv" --config $pilotTask --fixture $fixtureTask --exploratory --output outputs/real_pilot_metrics_01
```

V1은 같은 튜브를 매번 빼고 다시 꽂고 burst_id를 구분합니다. `directions.csv`와 `burst_pair_differences.csv`의 burst 대표값으로 재배치 SD를 구합니다. V5의 시간점을 한 최종 튜브 평균으로 합치지 말고 burst별 지표와 실제 경과시간을 `pilot/time_color.csv`에 연결합니다. 회전한 경우 선형 RGB/XYZ를 방향별로 집계한 뒤 대표 지표를 계산합니다. 별도 독립 blank 지표는 `pilot/time_color_blank.csv`에 넣습니다.

```powershell
& $cliTask gates time-color --data "$inputTask/pilot/time_color.csv" --blank "$inputTask/pilot/time_color_blank.csv" --config $pilotTask --fixture $fixtureTask --exploratory --output outputs/real_timing_01
```

`N_candidates.csv`에서 공통 안정 구간을 확인하고 N_sec를 사람이 선택합니다. 전체 0–600초 촬영과 촬영 간격 `max_gap_s`를 확인하고 사용 설정들에 반영합니다. 연속 5장 모두 N±5초에 들어오는지도 확인합니다.

CO₂는 각 시점의 독립 sample 용기 3개와 reference를 준비합니다. 파일럿 예상 신호는 지표와 단위가 같아야 합니다.

```powershell
& $cliTask gates co2-drift --data "$inputTask/pilot/co2_drift.csv" --pilot "$inputTask/pilot/gate_pilot.csv" --config $pilotTask --fixture $fixtureTask --exploratory --output outputs/real_co2_01
```

TBD가 남으면 INDETERMINATE이며 통과로 해석하지 않습니다. V2/V3/V4/V6/V8도 [체크리스트](CHECKLIST.md)에 따라 실물 기록을 확보합니다. 기기별 설정·fixture·검량을 구분하고, 기준법 값은 같은 독립 시료에 대응시킵니다.

## 3 필요한 경우 버퍼 중첩 플레이트

`buffer/plate.csv`에 pH 7.4/7.6/7.8×phosphate/TAPS×3반복의 실제 웰을 입력합니다. 아래 두 TBD는 실제 이미지 경로와 동일 플레이트 안의 실제 기준 웰로 바꿉니다. 사진이 여러 장이면 `--image`를 반복합니다.

```powershell
$overlapImageTask = 'TBD'
$referenceWellTask = 'TBD'
& $cliTask buffer-overlap --image $overlapImageTask --layout "$inputTask/buffer/plate.csv" --reference-well $referenceWellTask --config $pilotTask --fixture $fixtureTask --output outputs/real_buffer_01
```

`outputs/real_buffer_01/buffer_overlap.csv`는 검량 입력으로 직접 사용합니다. 빈 `buffer/overlap.csv`는 기존 실측 좌표가 있을 때 수기로 정리하는 대체 입력 양식입니다. 출력에 ΔA가 필요하면 reference well을 생략하지 않습니다. 검량에서 쓰는 모든 특징 열과 18개 유효 관측이 있는지 확인합니다.

보정 채택 시 운영 설정의 `calibration.buffer_correction.enabled: true`와 검증한 `constant_tolerance`를 기록합니다. 상수/1차식 외 함수를 쓰지 않고 phosphate 검량점에만 적용합니다. 중첩 pH 밖 확장은 별도 근거·사전 선언이 없으면 사용하지 않습니다.

## 4 촬영 동결과 CC 비교

N·촬영·조명·매트릭스·fixture를 확정한 뒤 CC 설정의 촬영 조건을 동결합니다. 아직 분석 동결을 하지 않으므로 CC 탐색은 계속 `--exploratory`를 사용합니다.

```powershell
& $cliTask freeze --stage acquisition --config $ccTask --fixture $fixtureTask --reason '실물 촬영 조건과 N 확인'

& $cliTask v7-stages --session "$inputTask/sessions/cc.yaml" --layout "$inputTask/logs/cc.csv" --concentration-map "$inputTask/calibration/cc_map.csv" --concentrations "$inputTask/calibration/concentrations.csv" --config $ccTask --fixture $fixtureTask --exploratory --output outputs/real_v7_01
```

CC 표준 30개와 독립 blank ≥20개를 여러 프레임·세션에 분산합니다. V7 한 실행은 세션 YAML 하나를 받으므로 서로 다른 세션의 원본을 하나의 세션으로 바꾸어 기록하지 않습니다. 여러 CC 세션을 비교 자료로 합칠 때는 동일한 사전 선언 조건으로 각각 처리하고 다음 절의 `v7-compare` 입력에 세션별 특징을 연결합니다. 결과가 후보마다 다른 세션/튜브 부분집합을 쓰지 않도록 유지합니다.

V7 원본 로그에는 dataset=Colorimetric-CC, synthetic=false가 필요합니다. 농도 맵은 독립 standard 튜브를 정확히 한 번씩 연결하며 수치는 concentrations.csv에만 넣습니다. `stages.csv`, CV·실패 사유·오버레이를 확인합니다. 후보 설정을 자동으로 운영 설정에 합치지 않습니다. 프로파일 입사 RGB가 없으면 그 후보의 미산출 사유를 유지합니다.

여러 세션으로 준비한 지표/검량 후보를 비교할 때는 `cc_observations.csv`, `blank.csv`에 원 세션/프레임 ID와 후보별 특징을 연결합니다. 버퍼 보정을 사용하는 선택 자료는 같은 기준으로 사전 보정한 별도 사본이어야 합니다. 다음 명령에는 버퍼 보정 기능이 없으므로 미보정 값을 보정된 것처럼 표시하지 않습니다.

```powershell
& $cliTask v7-compare --calibration-data "$inputTask/calibration/cc_observations.csv" --concentrations "$inputTask/calibration/concentrations.csv" --blank "$inputTask/calibration/blank.csv" --config $ccTask --fixture $fixtureTask --exploratory --output outputs/real_v7_features_01
```

사전 보정 사본은 별도 파일로 만들고 이 명령의 경로만 바꿉니다. 뒤의 calibrate에는 원 관측과 보정표를 넣어 두 번 보정하지 않습니다. `v7-compare`는 색 보정/ROI를 재처리하지 않으며 원본 단계 비교를 대신하지 않습니다.

## 5 분석 설정 동결과 최종 CC 특징

V7·실물 QC 검증을 끝낸 뒤 모델·지표·ROI·대표값·QC 기준을 운영 설정마다 동일하게 반영합니다. 필요한 TBD를 채우고 tubes/qc.thresholds_validated를 실제 근거가 있을 때만 true로 바꿉니다. 설정의 dataset만 각 용도에 맞게 유지합니다.

```powershell
& $cliTask freeze --stage analysis --config $ccTask --fixture $fixtureTask --reason 'CC 선택과 실물 QC 기준 확인'
& $cliTask measure --check-only --config $ccTask --fixture $fixtureTask

& $cliTask measure --session "$inputTask/sessions/cc.yaml" --layout "$inputTask/logs/cc.csv" --reference-data "$inputTask/qc/reference_cc.csv" --config $ccTask --fixture $fixtureTask --output outputs/real_cc_final_01
```

최종 CC 처리의 `report/results.csv`에서 물리 튜브별 특징을 가져와 `calibration/cc_observations.csv`와 `calibration/blank.csv`를 채웁니다. 농도 ID는 cc_map.csv로 연결하고, 여러 세션은 각각 처리한 뒤 원 ID를 보존해 표를 합칩니다. blank 표의 LOD/LOQ는 궤적 방향 σ_s만 사용합니다. QC 기준 튜브의 별도 스칼라 blank SD와 구분합니다.

## 6 본 시료 촬영과 특징 CSV

시계열 설정도 별도 경로이므로 촬영·분석 동결 기록을 각각 만듭니다. CC 설정의 동결 JSON을 복사해 대신하지 않습니다.

```powershell
& $cliTask freeze --stage acquisition --config $timeTask --fixture $fixtureTask --reason 'CC와 같은 촬영 조건 및 본 시료 매트릭스 확인'
& $cliTask freeze --stage analysis --config $timeTask --fixture $fixtureTask --reason '사전 확정한 분석 조건 적용'
& $cliTask measure --check-only --config $timeTask --fixture $fixtureTask

& $cliTask measure --session "$inputTask/sessions/timeseries.yaml" --layout "$inputTask/logs/timeseries.csv" --reference-data "$inputTask/qc/reference_timeseries.csv" --config $timeTask --fixture $fixtureTask --output outputs/real_timeseries_measure_01
```

이 시점에는 농도 없이 지표·QC 보고서가 만들어집니다. `outputs/real_timeseries_measure_01/report/results.csv`의 시료 특징을 `calibration/samples_timeseries.csv`에 연결하고 V1에서 구한 독립 재배치 SD를 추가합니다. dataset=timeseries, synthetic=false와 실제 matrix_id를 기록합니다. 기각되지 않은 모든 role=sample을 포함하고 표준·blank·대조군을 미지 시료에 섞지 않습니다. 재배치 SD는 burst SD/화소 SE로 채우지 않습니다.

현재 CLI는 이미지 결과를 검량 입력 CSV로 자동 완성하지 않습니다. CSV 연결에는 sample_id·농도 ID·프레임/세션·매트릭스·재배치 SD의 실제 대응이 필요합니다. 집계값을 임의로 다시 평균하거나 반올림하지 않습니다. 다른 반응/지시약 첨가 사건은 별도 보고서·시료 CSV를 사용합니다.

촬영 후 특징 CSV와 분해율 물리 입력을 준비한 뒤 다음 명령으로 실제 원본·로그와 CC/시료/MC의 연결을 다시 확인합니다. 추가 CC 세션은 `cc_day2`처럼 같은 이름의 세션/로그 쌍을 함께 두세요.

```powershell
& $cliTask check-inputs --root $inputTask --dataset timeseries --phase analysis
```

analysis 모드는 실제 파일 존재, 시각·질량·온도·burst, 특징·재배치 SD, 농도/매트릭스/시료/참조 ID를 검사합니다. 빈 QC 기준 파일·기각 예외의 적격성·최종 동결 등은 후속 검량/보고서 절차도 통과해야 합니다.

## 7 검량 예측과 완료 QC

이 명령은 고정된 CC 관측으로 검량을 적합하고 현재 시료 배치를 함께 예측합니다. 새 시료 배치는 같은 CC 원자료를 사용하되 새 출력 폴더에서 계산합니다.

```powershell
& $cliTask calibrate --calibration-data "$inputTask/calibration/cc_observations.csv" --concentrations "$inputTask/calibration/concentrations.csv" --samples "$inputTask/calibration/samples_timeseries.csv" --blank "$inputTask/calibration/blank.csv" --config $timeTask --fixture $fixtureTask --output outputs/real_timeseries_calibration_01

& $cliTask run --measurement-dir outputs/real_timeseries_measure_01/measurement --calibration-dir outputs/real_timeseries_calibration_01 --reference-data "$inputTask/qc/reference_timeseries.csv" --config $timeTask --fixture $fixtureTask --output outputs/real_timeseries_quantified_01
```

버퍼 보정을 켠 경우 **calibrate 명령에만** `--buffer-overlap outputs/real_buffer_01/buffer_overlap.csv`를 추가합니다. 원 관측 파일에는 보정 전 특징을 유지합니다. 보정을 끈 상태에는 이 인자를 넣지 않습니다.

`concentrations.csv`의 모델·s/d·LOD/LOQ·PI·매트릭스 플래그, `bootstrap_distribution.csv`의 성공한 재적합 ≥1,000개·검열, 최종 `report/results.csv`와 `qc_log.csv`를 확인합니다. 특징이나 모델이 다르면 병합을 중단하므로 같은 대표값으로 다시 예측합니다. `< LOQ`와 `> 상한`을 수치로 바꾸지 않습니다. `report/completion.json`의 농도 완료를 확인한 뒤 다음 단계로 갑니다.

## 8 분해율 Monte Carlo

`analysis/degradation_timeseries.csv`의 sample_id는 완료 보고서와 맞춥니다. 반응 부피·아직 반영하지 않은 추가 희석·초기 TPA 등가 총량의 평균과 SD를 직접 입력합니다. 추가 희석이 이미 반영되었다면 평균 1/SD 0이며, 이미 차감한 대조군을 reference_sample_id로 다시 빼지 않습니다. 초기 등가량은 사용자가 확인한 실험 근거로 제공합니다.

```powershell
& $cliTask degradation --calibration-dir outputs/real_timeseries_calibration_01 --report-dir outputs/real_timeseries_quantified_01/report --inputs "$inputTask/analysis/degradation_timeseries.csv" --config $timeTask --fixture $fixtureTask --output outputs/real_degradation_01
```

기존 공동 검량 draw를 재사용하며 재배치 잡음을 다시 더하지 않습니다. 농도→µmol/L 배율은 설정의 `degradation.concentration_to_umol_per_l`에 직접 확인해 기록합니다. 출력 `degradation.csv`와 전체 `degradation_distribution.csv`에서 중앙값/식별 구간·MC 구간·검열/기각을 확인합니다. 결과는 TPA 등가 방출률이며 PET 질량 손실률 검증과 구분합니다.

## 9 독립 Validation과 맹검

CC와 다른 농도의 Validation 이미지는 선택·튜닝에 쓰지 않습니다. 같은 최종 분석 조건을 기록한 별도 Validation 설정을 동결한 뒤에만 한 번 평가합니다. 아래 measure/calibrate/run 모두 `--final-eval`을 유지하며 탐색 옵션을 붙이지 않습니다.

```powershell
& $cliTask freeze --stage acquisition --config $validationTask --fixture $fixtureTask --reason '독립 Validation 촬영 조건 확인'
& $cliTask freeze --stage analysis --config $validationTask --fixture $fixtureTask --reason 'CC에서 확정한 조건을 변경 없이 적용'
& $cliTask measure --check-only --config $validationTask --fixture $fixtureTask --final-eval

& $cliTask measure --session "$inputTask/sessions/validation.yaml" --layout "$inputTask/logs/validation.csv" --reference-data "$inputTask/qc/reference_validation.csv" --config $validationTask --fixture $fixtureTask --final-eval --output outputs/real_validation_measure_01
```

이 측정의 최종 특징으로 `samples_validation.csv`를 채웁니다. 참 농도는 이 파일에 넣지 않습니다. dataset=Validation과 synthetic=false를 유지합니다.

```powershell
& $cliTask check-inputs --root $inputTask --dataset validation --phase analysis
```

이 명령은 공개 입력의 구조만 검사하고 맹검 대응표를 열지 않습니다. 아래 실제 분석 명령의 `--final-eval`은 그대로 필요합니다.

```powershell
& $cliTask calibrate --calibration-data "$inputTask/calibration/cc_observations.csv" --concentrations "$inputTask/calibration/concentrations.csv" --samples "$inputTask/calibration/samples_validation.csv" --blank "$inputTask/calibration/blank.csv" --config $validationTask --fixture $fixtureTask --final-eval --output outputs/real_validation_calibration_01

& $cliTask run --measurement-dir outputs/real_validation_measure_01/measurement --calibration-dir outputs/real_validation_calibration_01 --reference-data "$inputTask/qc/reference_validation.csv" --config $validationTask --fixture $fixtureTask --final-eval --output outputs/real_validation_quantified_01
```

버퍼 보정을 채택했다면 이 calibrate에도 동일한 보정표 인자를 추가합니다. 완료 뒤 비공개 대응표를 별도로 연결합니다. `private/blind_map.template.csv`를 `private/blind_map.csv`로 복사해 실제 라벨·참값·단위를 채워 두며, 기존 실제 파일을 덮어쓰지 않습니다.

```powershell
& $cliTask unblind --report-dir outputs/real_validation_quantified_01/report --mapping "$inputTask/private/blind_map.csv" --output outputs/real_validation_unblinded_01
```

검열·기각 시료도 대응표와 결과에 남기고 정량 오차 계산에서만 구분합니다. Validation 결과로 모델·QC를 조정해야 한다면 별도 변경 이력과 새로운 독립 검증 자료를 준비합니다.

## 10 선택적인 일치도와 일반인 측정

HPLC/UV–Vis 등과 비교할 독립 시료 쌍을 `agreement_pairs_validation.csv`에, 세션별 독립 반복을 `agreement_replicates_validation.csv`에 기록합니다. 단위·방법·수행자는 비교 ID 안에서 일관되어야 합니다. 검열·기각을 가짜 정량값으로 바꾸지 않습니다. 실제 자료의 오차 분산비로 Deming λ를 확인합니다.

```powershell
& $cliTask agreement --pairs "$inputTask/analysis/agreement_pairs_validation.csv" --repeatability "$inputTask/analysis/agreement_replicates_validation.csv" --config $validationTask --fixture $fixtureTask --final-eval --output outputs/real_agreement_01

& $cliTask hplus-equivalent --species "$inputTask/analysis/species_validation.csv" --config $validationTask --fixture $fixtureTask --final-eval --output outputs/real_equivalents_01
```

성분별 자료가 있을 때만 H⁺ 변환을 실행합니다. 세 성분은 같은 몰 농도 단위로 모두 명시하며 결측 BHET를 임의의 0으로 채우지 않습니다. H⁺ 등가는 pH가 아니며 분해율 명령에 자동 연결되지 않습니다. 날짜 간 CV에는 농도별 최소 2세션·세션당 독립 반복 ≥2가 필요하며 그 최소 수가 정밀도를 보장하지는 않습니다.

일반인 측정은 같은 분석 조건의 `$layTask`를 별도로 두 단계 동결하고 `sessions/lay.yaml`, `logs/lay.csv`, `samples_lay.csv`, `qc/reference_lay.csv`로 6–7절을 반복합니다. dataset은 lay이며 Validation 표기를 섞지 않습니다. 연구자–일반인의 같은 독립 시료 대응을 명시하고 작업자 쌍마다 비교 ID를 나눕니다. 여러 작업자의 결과를 하나의 독립 표본처럼 풀링하지 않습니다.

## 종료 상태와 보관

일반적으로 종료 코드 0은 처리 완료, 1은 보존된 기각·미산출 또는 게이트 실패/보류, 2는 입력·접근 오류입니다. 0이어도 EXPLORATORY나 경고를 실물 정량 합격으로 간주하지 않습니다. `v7-stages`는 미산출 대안이 있으면 1일 수 있으므로 모든 후보의 사유를 확인합니다.

출력의 rules/provenance/photometry.used/completion, 원본 이미지, 입력 CSV, 설정·fixture·기준값과 코드 커밋을 함께 보관합니다. 설정·원본·코드가 바뀌면 기존 측정을 새 설정으로 이름만 바꿔 쓰지 말고 변경 사유와 새 실행 폴더를 남깁니다. 분석 동결 뒤 설정값을 고치면 동결 검사를 다시 통과해야 합니다.
