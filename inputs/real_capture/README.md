# 실물 촬영 입력 준비

이 폴더에 원본 사진과 실제 기록을 채우면 파일럿, CC 비교, 본 시료 검량, QC 보고서와 분해율 Monte Carlo를 순서대로 실행할 수 있습니다. 먼저 [촬영 체크리스트](CHECKLIST.md)를 채우고 [단계별 실행 명령](RUNBOOK.md)을 따라 진행하세요.

YAML의 `TBD`와 CSV의 빈칸은 직접 확인할 값입니다. CSV는 헤더만 있으며 가짜 농도·관측·표본 SD·물성값을 넣지 않았습니다. 설정의 M1, u′v′, 궤적 PCHIP와 수치 기본값은 기존 구현의 초안입니다. `frozen: false`, 두 `thresholds_validated: false`를 유지했고 동결 기록은 만들지 않았습니다.

## 자동 사전 점검

저장소 루트에서 다음 명령으로 파일별 준비 항목을 확인합니다.

```powershell
.\.venv\Scripts\colorimetry.exe check-inputs --root inputs/real_capture
.\.venv\Scripts\colorimetry.exe check-inputs --root inputs/real_capture --dataset cc --phase capture
.\.venv\Scripts\colorimetry.exe check-inputs --root inputs/real_capture --dataset timeseries --phase analysis
```

기본 dataset은 all이며 pilot/cc/timeseries/validation/lay 중 필요한 범위만 선택할 수 있습니다. 기본 phase는 capture입니다. 시계열 등의 analysis 검사는 연결할 CC 설정·로그도 함께 확인합니다.

| 모드 | 지금 필요한 입력 | 이후 단계로 표시하는 입력 |
| --- | --- | --- |
| capture 촬영 전 | 실제 촬영 조건·매트릭스·색상표·튜브 geometry, 세션의 예정 이미지 목록, 로그의 시료/용기·슬롯·역할·라벨·매트릭스 연결, CC 농도 계획/맵 | 실제 촬영 시각·질량/온도, 검량 관측·재배치 SD·게이트/MC 결과 입력, 아직 선택하지 않은 기능 |
| analysis 촬영 후 | 실제 원본 파일, 필수 촬영 로그·시각 순서·완전한 burst, 표준/blank/시료 특징·재배치 SD, 시계열의 MC 물리량 입력 | 일반인/기준법 등 선택 단계와 사용하지 않는 설정 |

결과는 파일별로 `[필수]`, `[경고]`, `[이후/선택]`을 구분하고 YAML 항목 경로 또는 CSV의 실제 행 번호와 열 이름을 보여 줍니다. 예정 이미지가 아직 없으면 capture에서는 경고, analysis에서는 필수 오류입니다. 이미지 저장 폴더 자체가 없거나 세션과 로그의 상대 경로가 다르면 촬영 전에도 오류입니다.

필수 CSV 값·헤더·중복 ID, 농도 맵/관측→농도 목록, 시료→원 로그, 매트릭스 ID, 세션/프레임, MC 시료/참조 연결을 검사합니다. `0`, `false`, notes·미측정 시료 온도·선택 참조의 빈칸, 효소 없는 표준의 enzyme_added_at은 정상적으로 구분합니다. 쓰지 않는 플레이트 geometry와 프로파일 입사 RGB는 필수로 요구하지 않습니다. 공분산 열을 추가했다면 실제 값을 채워야 합니다.

추가 세션은 `sessions/cc_day2.yaml`과 `logs/cc_day2.csv`처럼 같은 접미사로 짝을 만듭니다. pilot/cc/timeseries/validation/lay 뒤에 `_이름`을 붙인 모든 세션/로그 쌍을 같은 종류의 설정으로 검사합니다. 원 세션 ID를 바꾸어 합치지 않습니다.

`--format json`은 같은 결과를 표준 출력으로 제공합니다. `issues`의 file/field/row/code/severity로 항목을 추적할 수 있습니다. 출력 저장과 종료 상태 확인 예는 [실행 문서](RUNBOOK.md)에 있습니다.

종료 코드 0은 요청한 입력 구조에 필수 오류가 없다는 뜻이며 경고·이후 단계가 남을 수 있습니다. 1은 파일별 보완이 필요함, 2는 잘못된 옵션이나 입력 폴더 접근 오류입니다. 실물 QC 승인·독립 반복의 진위·정량 성능·두 단계 동결은 기존 절차로 확인합니다. 이 명령은 이미지 화소와 private 맹검 대응표를 읽지 않고 입력 파일을 수정하거나 값을 채우지 않습니다. Validation 메타데이터 점검도 실제 분석의 `--final-eval` 가드를 대신하지 않습니다.

웹앱의 **입력 패키지 점검** 화면은 이 폴더 구조를 그대로 묶은 ZIP(bundle.json 포함)을 같은 preflight 규칙으로 검사하고, 사진·로그·시료 ID·슬롯·재배치 SD 연결과 needs_input/분석 가능 상태를 보여 줍니다. 빈 양식 예제와 bundle.json 키는 [웹앱 계약](../../docs/WEBAPP.md#입력-패키지-준비검사)을 참고하세요. 웹 분석은 사진에서 특징을 다시 측정하므로 `samples_*.csv`에서는 재배치 SD 열만 사용합니다.

## 폴더와 입력 파일

| 경로 | 채울 내용 | 재사용한 기존 양식 |
| --- | --- | --- |
| `config/photometry_pilot.yaml` | 예비 검증·시간/CO₂ 게이트, dataset=composition | `config/photometry.yaml` |
| `config/photometry_cc.yaml` | CC 선택·최종 CC 측정, dataset=Colorimetric-CC | 같은 설정 |
| `config/photometry_timeseries.yaml` | 본 시료, dataset=timeseries | 같은 설정 |
| `config/photometry_validation.yaml` | 독립 검증, dataset=Validation | 같은 설정 |
| `config/photometry_lay.yaml` | 일반인 측정, dataset=lay | 같은 설정 |
| `config/fixture_real.yaml` | 실제 영상 좌표·크기·슬롯·마커·색상표/플레이트 격자 | `config/fixture.yaml` |
| `reference/colorchecker.csv` | 패치 XYZ·출처·판 버전·D50/2°·synthetic=false | `data/reference/colorchecker.csv` |
| `sessions/{pilot,cc,timeseries,validation,lay}.yaml` | 세션 ID와 원본·dark/flat 목록 | `config/session.example.yaml` |
| `logs/{pilot,cc,timeseries,validation,lay}.csv` | 프레임×슬롯의 실제 기록, 역할·매트릭스·데이터셋 | `config/v7_capture_log.template.csv` |
| `raw/{pilot,cc,timeseries,validation,lay,buffer}/` | 수정·재인코딩하지 않은 원본 | 새 빈 보관 폴더 |
| `calibration/concentrations.csv` | 농도 ID와 nominal/hplc 농도 | `config/concentrations.template.csv` |
| `calibration/cc_map.csv` | 독립 표준 튜브 sample_id→concentration_id | `config/v7_concentration_map.template.csv` |
| `calibration/cc_observations.csv` | 표준의 최종 특징·ID·매트릭스·버퍼/pH | `config/calibration.template.csv` |
| `calibration/blank.csv` | 독립 blank ≥20개와 모든 비교 특징 | `config/calibration_blank.template.csv` |
| `calibration/samples_{timeseries,validation,lay}.csv` | 해당 배치의 특징·독립 재배치 SD | `config/calibration_samples.template.csv` |
| `qc/reference_{cc,timeseries,validation,lay}.csv` | 이전/시작/종료 기준 튜브·독립 blank | `config/qc_reference.template.csv` |
| `pilot/co2_drift.csv`, `pilot/gate_pilot.csv` | 시점별 독립 용기 값·예상 효소 신호 | 같은 이름의 `config/*.template.csv` |
| `pilot/time_color.csv`, `pilot/time_color_blank.csv` | 0–600초 시계열·별도 blank | 같은 이름의 `config/*.template.csv` |
| `buffer/plate.csv`, `buffer/overlap.csv` | 18웰 배치·실측 특징 | `config/buffer_plate.template.csv`, `buffer_overlap.template.csv` |
| `analysis/degradation_timeseries.csv` | 부피·추가 희석·초기 등가량의 평균/SD·선택 참조 | `config/degradation.template.csv` |
| `analysis/agreement_pairs_validation.csv` | 동일 독립 시료의 기준법–폰 측정 쌍 | `config/agreement_pairs.template.csv` |
| `analysis/agreement_replicates_validation.csv` | 농도별 날짜/세션 간 독립 반복 | `config/agreement_replicates.template.csv` |
| `analysis/species_validation.csv` | 필요할 때만 TPA/MHET/BHET의 공통 몰 농도 | `config/equivalents.template.csv` |
| `private/blind_map.template.csv` | 실제 대응표로 복사할 빈 양식 | `config/blind_map.template.csv` |

실제 사진과 `private/blind_map.csv`는 Git에서 제외합니다. 그 밖의 YAML·CSV는 추적되는 입력 양식이므로 실제 자료를 채운 뒤 커밋할 때 포함 범위를 확인하세요. 비공개 참값은 추적되는 `.template.csv`에 적지 않습니다.

## 먼저 채울 설정

| 위치 | 직접 확인할 값 |
| --- | --- |
| `acquisition` | 폰·앱/버전·ISO·셔터·초점·조명·거치대·차트·지시약·대기시간 N초 |
| `illumination` | 실제 조명 방식과 색상표용 별도 정면광 여부 |
| `chart`와 기준값 CSV | 실물 제품·판 버전·출처, 모든 패치의 XYZ 상대값(백색 Y=1) |
| `capture_log` | 라벨의 실험/조건 코드 사전, MMDD를 쓰면 실제 연도 |
| `matrix` | 최종 보관 버퍼 비율·지시약·DMSO 조건과 `matrix_01`의 9개 기술자 |
| `calibration` | 농도 단위·축·standard_matrix_id, 최종 모델·특징, 필요한 버퍼 보정 |
| `linearize`, `chart`, `tubes`, `qc` | 실물 잔차·잡음·검출·대조군·비대칭·회전의 한계와 검증 여부 |
| `gates` | 파일럿 대비 CO₂ 허용 비율, 실제 시간–색 촬영 간격 `max_gap_s` |
| `degradation` | 농도를 µmol/L로 바꾸는 배율과 초기 등가량의 근거 |

`matrix_01`은 양식용 이름입니다. 실제 이름으로 바꾸거나 그 이름을 유지하고 모든 기술자를 채운 뒤 CSV의 matrix_id와 `standard_matrix_id`를 맞추세요. `filtered`와 조명 확인값은 확인 후 YAML의 `true/false`로 입력합니다. 최종 조성이 다른 매트릭스는 별도 이름으로 추가하고, 쓰지 않는 미완성 기술자는 제거합니다. 음성군이 같은 보관 버퍼 10 μL를 받는 설정은 유지합니다. 보관 버퍼 조성은 기존 실험 기록값을 가져왔으므로 실제 배치와 대조하세요.

실물 geometry의 수치와 ArUco ID는 모두 TBD입니다. 슬롯 ID 1–4는 양식용 식별자이며 실제 슬롯 수·로그에 맞춰 바꿉니다. geometry의 기존 오차 허용값도 검증 전 초안입니다. 색상표가 24패치라면 M1/M2를 비교하고 M3는 140패치 조건에서만 사용합니다.

## 경로와 로그 작성 규칙

세션 YAML과 로그 CSV 안의 이미지 상대 경로는 **각 파일이 있는 폴더 기준**입니다. 두 폴더가 같은 깊이에 있으므로 CC 사진은 양쪽 모두 `../raw/cc/<실제 파일명>.jpg`로 연결할 수 있습니다. 설정의 기준값 경로는 `config/` 기준 `../reference/colorchecker.csv`입니다. 실행 명령의 경로는 저장소 루트 기준입니다.

파일명 규칙은 `YYYYMMDD_S##_F###_#.jpg`이며 jpeg/heic/heif도 지원합니다. 세션·프레임은 로그와 맞추고 시료 ID는 로그에 명시합니다. 한 프레임의 모든 fixture 슬롯을 정확히 한 행씩 기록하고, 역할은 `sample/control_neg/control_heat/control_background/reference/standard/blank` 중에서 지정합니다. CC 표준은 standard, blank는 blank입니다.

라벨은 `YYYYMMDD-실험코드-조건코드-시점-반복` 형식이며 코드 사전은 비어 있습니다. 시점·반복·ID는 문자열로 유지하세요. 숫자 ID의 앞자리 0이 사라지지 않도록 CSV를 편집합니다. 시각은 시간대가 있는 ISO 8601로 기록하고, 질량·온도 등 숫자 칸에는 단위를 붙이지 않습니다.

효소 없는 standard/blank/reference/음성·배경 대조군은 `enzyme_added_at`을 빈칸으로 둘 수 있습니다. 효소를 넣은 sample·열불활성화군은 실제 첨가 시각이 필요합니다. 그 밖의 buffer_added_at·aliquot_at·indicator_added_at·captured_at, 질량·실온·위치 등 필수 기록은 실제 사건/측정으로 채웁니다. 미측정 시료 온도와 notes는 빈칸이 가능합니다. 여러 반응·지시약 첨가 사건은 별도 보고서로 나눕니다.

## 특징 CSV와 표본 수

CSV의 기존 열을 유지하고 u/v, Lab 3채널, RGB/XYZ ΔA 6채널과 관측의 qc_status를 추가했습니다. 시료에는 채널별 `_reposition_sd` 칸도 있습니다. 주 모델에 필요한 값과 검량 코드가 요구하는 baseline/alternative 특징을 채우고, 대안 PI를 계산하려면 그 대안의 blank·재배치 SD도 채웁니다. 측정하지 않은 채널을 0으로 채우지 않습니다.

`reposition_n`은 독립적으로 빼고 다시 꽂은 횟수이며 출처는 `independent_repositioning`입니다. SD는 대표 측정의 재배치 SD이고 자동으로 √n으로 나누지 않습니다. 연속 5장 SD·화소 SE와 구분합니다. 선택적으로 모든 채널 쌍의 `reposition_cov__<앞 채널>__<뒤 채널>`을 추가하면 공분산을 사용할 수 있습니다.

N_sec는 첨가 후 대기시간이며 표본 수 n과 다릅니다. V1 20회 재배치, V2 10튜브, CC 10농도×3반복, blank ≥20개, Validation 5농도×3반복, 일반인 8명×3농도×2회는 [기존 SOP](../../docs/SOP.md)와 [일정](../../docs/schedule.md)의 계획입니다. 실제 수행 수·날짜·참여자 수와 필요한 정밀도는 체크리스트에 별도로 확정합니다.

## 선택 기능과 동결

프로파일 ROI는 실제 incident RGB가 있어야 선택합니다. 현재 값은 빈 상태이고 V7의 해당 대안은 미산출될 수 있습니다. 회전·dark/flat 사용 여부도 실물 검증 후 정합니다.

버퍼 보정은 꺼져 있으며 사용하지 않는 `constant_tolerance`를 생략했습니다. 사용할 때는 `enabled: true`와 검증한 `constant_tolerance`, 18웰 입력을 함께 준비합니다. 현재 입력 특징에 ΔA가 포함되므로 플레이트에서 추출할 때 실제 reference well도 지정합니다. 중첩 pH 밖 적용은 기본 거부이며 추가 근거 없이 허용하지 않습니다.

사용하지 않는 `metrics.background_window`도 생략했습니다. 배경창을 사용한다면 실제 fixture 정수 좌표 네 개를 추가합니다. 기존 동결 검사는 포함된 분석 블록의 null/TBD도 미정으로 판단하므로, 임의의 0이나 가짜 좌표로 동결을 통과시키지 않습니다. 필요한 QC 기준은 실물 근거로 채우고 검증 상태를 바꿉니다.

상세 입력 계약은 [검량](../../config/calibration_input.md), [V7과 게이트](../../config/milestone7_input.md), [분해율](../../config/degradation_input.md), [일치도와 H⁺](../../config/agreement_input.md)를 참고하세요.
