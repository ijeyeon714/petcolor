# 분해율 Monte Carlo 입력

`degradation`는 기존 검량 결과와 완료 QC 보고서를 사용한다. 모델 적합·검량 재표본·재배치 잡음을 다시 계산하지 않는다. `CalibrationDistribution.export_distribution(sample_id)`는 선택한 주 모델의 원 공동 draw 전체를 제공한다. M9 일치도 통계/H⁺ 변환도 별도 CLI로 구현되어 있으며 [agreement_input.md](agreement_input.md)를 참고한다.

## 정의와 단위

문서에는 분해율 환산식·PET 물성 상수가 없다. 이 모듈은 다음처럼 **TPA 등가 방출률 추정치**를 계산하며, PET 질량 손실률을 검증한 결과로 간주하지 않는다.

```
방출률(%) = 100 × (C_sample − 선택적 C_reference)
          × concentration_to_umol_per_l × additional_dilution_factor
          × reaction_volume_ml / 1000 / initial_tpa_equivalent_umol
```

`C`는 기존 검량에서 내보낸 농도다. `degradation.concentration_to_umol_per_l`는 그 농도를 µmol/L로 변환하는 양수 배율이며 기본은 TBD다. 예를 들어 내보낸 단위가 µM이면 1, mM이면 1000을 **직접 확인하고 설정**한다. 현재 설정의 `calibration.concentration_unit/x_basis`도 원본 결과와 같아야 한다.

`additional_dilution_factor`는 **내보낸 농도에 아직 반영하지 않은 추가 보정**만 뜻한다. 이미 반응액 농도로 환산했다면 평균 1, SD 0을 입력한다. 기존 매트릭스의 희석배율을 자동으로 다시 적용하지 않는다. `initial_tpa_equivalent_umol`는 사용자가 근거를 확인해 제공한 초기 TPA 등가 총량이다. PET 질량·분자량·생성물 수율을 코드가 추정하지 않는다.

## 입력 CSV

`degradation.template.csv`는 빈 헤더 템플릿이다. 시료별 한 행으로 입력한다.

| 열 | 의미 |
| --- | --- |
| sample_id | 완료된 QC 보고서의 sample 역할 시료 ID |
| reference_sample_id | 선택적 추가 농도 차감; 없으면 빈 값. 이미 차분된 농도에는 중복 차감하지 않는다. 참조도 같은 검량의 분포와 완료 QC 결과가 있어야 한다. |
| reaction_volume_ml, reaction_volume_ml_sd | 반응 부피 평균·표준편차, mL |
| additional_dilution_factor, additional_dilution_factor_sd | 아직 반영하지 않은 추가 희석 보정의 평균·표준편차, 무차원 |
| initial_tpa_equivalent_umol, initial_tpa_equivalent_umol_sd | 초기 TPA 등가 총량 평균·표준편차, µmol |
| 각 변수의 _group | 선택적 공통 오차 그룹. 같은 종류의 변수에서 같은 그룹은 동일 난수를 공유한다. 그룹 내 평균·SD가 다르면 오류다. 빈 값이면 시료별 독립이다. |

모든 평균은 양수, SD는 0 이상이며 **SD 0도 명시**해야 한다. 평균·SD에 맞춘 lognormal 분포를 사용하고 SD 0은 상수다. 서로 다른 종류의 물리 변수 간 공분산은 구현하지 않았으며 독립을 가정한다. 농도 목록이나 실제 물성값은 코드에 넣지 않는다. 참 농도 대응표는 이 명령의 입력이 아니다.

## 재사용·검열·기각

- M6의 `concentrations.csv`, `samples.used.csv`, `bootstrap_distribution.csv`, `bootstrap_resamples.csv`, `provenance.json`이 필요하다. 성공한 공통 검량 draw 1,000개 이상, 시료별 동일 draw/attempt 번호, 단위·농도 축·유효 범위와 검열 경계를 검사한다.
- 모든 시료와 선택적 reference에서 **같은 draw 번호를 함께 추출**한다. 공통 검량 오차를 유지하고 기존 독립 재배치 잡음을 중복해서 더하지 않는다.
- M8 `completion.json`과 결과·규칙·QC·기각률 파일을 먼저 검증하고, 보고서가 연결한 검량 파일 해시와 대조한다. 이전 M8 보고서에 부트스트랩 해시가 없으면 `LEGACY_REPORT_BOOTSTRAP_HASH_NOT_BOUND`를 경고로 남기며 구조 검증과 현재 해시는 보존한다. 현재 `report`로 기존 측정/검량을 다시 연결하면 이 해시도 기록된다.
- `< LOQ` draw는 `(-∞, bound]`, 상한 초과는 `[bound, +∞)`, 미산출은 `(-∞, +∞)` 구간으로 유지한다. 경계값을 농도 점추정으로 넣거나 유한 draw만 골라 계산하지 않는다. 차감은 구간 연산으로 전파한다.
- 각 draw 구간 하한/상한의 순서통계 분위수로 중앙값의 식별 구간과 조건부 Monte Carlo 구간을 보고한다. 구간 경계의 ±inf는 미확정 경계이며 외삽 농도가 아니다. 검열 draw가 있으면 유한 draw만의 평균/SD를 보고하지 않는다.
- 최종 비율을 0–100%로 자르지 않는다. 음수·100% 초과 가능성의 최소/최대 확률과 경고를 남긴다. 이 확률도 검열 여부를 반영한다.
- 시료 또는 선택한 reference가 기각되면 결과 행을 `rejected`로 보존하고 MC를 계산하지 않는다. 기각 시료에는 분포가 없어도 된다. 수치가 있는 기각 원예측을 복구하지 않는다.

## 실행과 출력

```powershell
.\.venv\Scripts\colorimetry.exe degradation --calibration-dir outputs/calibration_01 --report-dir outputs/run_02/report --inputs data/degradation.csv --config config/photometry.yaml --fixture config/fixture.yaml --output outputs/degradation_01
```

새 빈 출력 폴더를 사용한다. 기존 동결·데이터 접근/Validation 가드를 적용한다. `--exploratory`, `--final-eval`의 의미도 기존과 같다. 종료 0은 경고를 포함한 처리 완료, 1은 보존한 기각/미산출 행이 있음, 2는 입력/접근 오류다.

| 파일 | 내용 |
| --- | --- |
| degradation.csv | 시료별 중앙값/식별 구간·Monte Carlo 구간, 상태·기각·경고, 음수/100% 초과 가능성, 입력 평균·단위·설정 해시·커밋 |
| degradation_distribution.csv | MC draw와 원본 검량 draw/attempt, 원본 상태·농도, 물리 입력 난수, 방출률 점추정 또는 구간 |
| source_distribution.csv | 사용한 시료/참조의 원본 부트스트랩 전체 draw; 검열·경계 보존 |
| qc_log.csv, report.md | 기각·경고와 해석 제한 |
| rules.json, provenance.json, photometry.used.yaml, completion.json | 처리 전 규칙·시드·단위·가정, 원본/계획/완료 보고서 해시와 소스 지문·커밋 |

결과는 기존 검량의 전처리·버퍼 보정·고정 blank LOQ와 입력한 물리량 분포에 조건부다. 생성물 조성/산성도에서 질량 손실로의 관계, 실제 분해율 정확도, 서로 다른 물리 변수의 상관을 검증했다고 해석하지 않는다. 맹검 대응표 병합은 기존 농도 보고서의 `unblind` 명령만 담당한다.
