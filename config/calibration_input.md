# M6 검량 입력과 실행

`calibrate`는 M5의 대표값·쌍별 ΔA를 정리한 CSV를 입력받는다. 검량에는 독립 반복을 넣고 같은 용기의 burst 프레임을 독립 반복으로 세지 않는다. M5의 `directions.csv`에서 u/v, `burst_pair_differences.csv`에서 확정된 대조군 대비 ΔA를 시료/방향 식별자로 연결한다. 한 시료를 여러 방향으로 촬영했다면 방향별 관측 ID와 재배치 설계를 명시한다. 잘못된 대조군/1차 차분을 자동으로 선택하지 않는다.

실행 예:

```powershell
.venv/Scripts/python.exe -m colorimetry.cli calibrate --calibration-data inputs/calibration.csv --concentrations inputs/concentrations.csv --samples inputs/samples.csv --blank inputs/blank.csv --config config/photometry.yaml --fixture config/fixture.yaml --output outputs/calibration
```

실제 입력은 기존 촬영/분석 동결 검사를 거친다. 탐색에는 `--exploratory`, Validation 평가에는 동결 후 `--final-eval`을 사용한다. 검량/blank CSV의 `dataset`은 `calibration` 또는 `Colorimetric-CC`여야 한다. 시료의 `dataset`은 설정 `input.dataset`과 같아야 한다. `synthetic` 열은 설정과 일치해야 한다. `qc_status=reject` 행은 입력을 거부한다.

## 농도와 관측 표

- `concentrations.template.csv`: 농도 ID와 `nominal`/`hplc` 농도. `calibration.x_basis`로 선택한 열은 모든 행에 유한한 비음수 값을 요구한다. ID·농도는 중복할 수 없고 검량 관측과 ID 집합이 같아야 한다. 실제 농도를 소스나 YAML 목록에 넣지 않는다.
- `calibration.template.csv`: 최소 4농도, 농도별 독립 반복 2개 이상. 권장 설계는 10농도×3반복이며 다른 설계는 경고한다. PLS 농도별 교차검증에는 5농도 이상 필요하다. 0 농도는 LOD/LOQ에 필수다.
- `calibration_samples.template.csv`: 각 결과 행의 고유 `sample_id`, 측정 지표와 **독립 재배치 SD**. `reposition_n >= 2`, `reposition_sd_source=independent_repositioning`. SD는 해당 대표 측정의 재배치 잡음으로 입력하고 자동으로 √n으로 나누지 않는다. burst SD·화소 SE를 대용하지 않는다.
- `calibration_blank.template.csv`: 독립 blank 20개 이상, 고유 `blank_id`, `frame_id`, `session_id`. 한 프레임이면 `BLANK_SINGLE_FRAME`, 한 세션이면 `BLANK_SINGLE_SESSION`. 같은 프레임 ID라도 세션이 다르면 다른 프레임이다.
- `frame_id`, `session_id`, `matrix_id`, `dataset`, `synthetic`은 모든 관측 표에 필요하다. blank는 주 궤적 채널만, 검량/시료는 주 궤적·4PL·PLS/GP에 쓰는 모든 채널이 필요하다.

`calibration.model`은 `trajectory_pchip`(기본)/`four_pl`/`pls`/`gp`다. 점추정과 재표본에서 같은 모델을 다시 적합한다. 궤적 모델은 `metrics.primary=uv`이면 `trajectory_columns`(기본 u/v), `Lab`이면 L_star/a_star/b_star, `deltaA`이면 명시한 ΔA 궤적 열 또는 alternative_columns, `multichannel`이면 alternative_columns를 쓴다. 4PL은 ΔA 단일 `baseline_column`, PLS/GP는 `alternative_columns`다. V7 결과를 참고해 사람이 설정하고 분석 동결하며 자동 변경하지 않는다. 각 사용 채널에 `<열이름>_reposition_sd`가 필요하다. 선택적으로 `reposition_cov__<앞 채널>__<뒤 채널>`을 모든 채널 쌍에 제공하면 공분산을 사용한다. 생략하면 대각 공분산과 채널 독립 가정을 기록한다.

## 매트릭스 설정

`calibration.concentration_unit`과 `standard_matrix_id`를 확정하고 `matrix.descriptors`에 CSV의 모든 matrix_id를 정의한다. 다음 필드는 생략/TBD를 허용하지 않는다:

```yaml
matrix:
  negative_control_receives_storage_buffer: true
  descriptors:
    standard:
      storage_buffer_frac_pct: TBD
      dmso_pct: TBD
      ethanol_pct: TBD
      indicator_composition: TBD
      indicator_volume_uL: TBD
      dilution_factor: TBD
      reaction_buffer_type: TBD
      reaction_buffer_pH: TBD
      filtered: false
```

숫자는 실제 최종 조성으로 채운다. `filtered`도 실제 조건으로 확정한다. 표준과 시료의 기술자가 다르면 `matrix_mismatch`와 변경 필드를 남기고 농도는 플래그와 함께 보고한다. 음성군은 효소 대신 같은 보관 버퍼 10 μL를 받는 확정 설정을 기록한다. blank의 매트릭스 불일치는 LOD/LOQ 계산을 차단한다.

## 버퍼 전환

`buffer_correction.enabled: true`, 실제 검증한 `constant_tolerance`(선택 채널의 유클리드 거리 단위), `--buffer-overlap ...csv`가 함께 필요하다. `buffer-overlap`과 `buffer_plate.template.csv`로 플레이트 이미지에서 입력 좌표를 만들 수 있다. pH 7.4/7.6/7.8, phosphate/TAPS 각 3반복을 입력한다. 동일 pH의 TAPS−phosphate 평균 차이에서 상수 잔차가 허용치 이하면 상수, 초과하면 pH 1차식을 쓴다. phosphate 검량점에만 더하며 TAPS·미지 시료·blank는 보정하지 않는다. 기본은 중첩 pH 범위 밖 보정을 거부한다. 더 낮은 phosphate 구간까지 같은 식을 쓰는 근거를 확인한 경우에만 `allow_ph_extrapolation: true`를 사전 명시한다. 해당 행의 `buffer_shift_ph_extrapolated`와 `BUFFER_SHIFT_OUTSIDE_MEASURED_PH_OVERLAP` 경고를 남기며 농도 외삽 금지는 그대로다. 매트릭스 기술자도 해당 반응 버퍼를 표시해야 한다.

## 결과 해석과 제한

- `concentrations.csv`: 주 모델 점추정, s/d, d 한계·플래그, LOD/LOQ, 95% 예측구간, 검열 비율, 매트릭스 기록. 범위 초과 숫자는 빈 값이며 `report`는 `> 상한` 또는 `< LOQ`다. d가 검량 수직 잔차 3σ를 넘으면 `trajectory_distance`를 기록하되 범위 안 농도는 유지한다.
- `alternative_predictions.csv`: 4PL 기준선·농도 단위 CV로 선택한 1–3성분 PLS·RBF GP와 모델별 PI. 사용 특징의 blank·독립 재배치 SD가 부족하거나 모델이 적격하지 않으면 `pi_status=unavailable/pi_error`를 기록한다. 적합 실패도 `FIT_FAILED`로 보존한다. GP는 학습 특징 볼록껍질 밖에서 `unavailable`로 미산출하며 주 궤적 범위 게이트도 공통 적용한다. 자동으로 주 모델을 대체하지 않는다.
- `bootstrap_distribution.csv`: 선택한 주 모델의 농도 단위 부트스트랩(성공한 적합 1,000회 이상) + 다변량 정규 재배치 잡음. 모든 반복을 농도 묶음으로 복원 추출하고 선택 모델·PLS 성분 선택·GP 하이퍼파라미터도 매번 다시 적합한다. 식별 실패 시도는 `bootstrap_resamples.csv`에 기록하고 재시도한다. 끝 농도 누락만을 막으려고 다시 뽑지 않는다. 적격 재적합에 조건부인 구간임을 기록한다.
- 분포에는 범위 미만·초과 draw도 `status`, `censor_bound`, 해당 draw의 검량 범위와 함께 저장한다. 검열 draw를 빼고 유한값만으로 구간을 계산하지 않는다. 구간 경계가 열려 있으면 수치 열은 빈 값, `pi_*_report`와 `pi_*_censored`에 표시한다. 후속 Monte Carlo는 검열을 처리해야 한다.
- 대안 모델의 전체 분포·실패 감사는 `alternative_bootstrap_distribution.csv/alternative_bootstrap_resamples.csv`다. 서로 다른 모델의 draw 번호는 같은 공동 오차를 뜻하지 않으므로 섞지 않는다. 전처리·버퍼 보정계수·평활 설정·원 blank LOQ는 고정한 조건부 구간이다. 재배치 SD 추정과 날짜별 체계오차 전체를 포함하는 검증은 실물 자료가 필요하다.
- LOD/LOQ는 blank의 궤적 방향 s의 표본 SD와 0 근처 `ds/dc`로 계산한다. 궤적 아래 끝점의 음의 잡음을 0으로 잘라 σ를 축소하지 않도록 blank에 한해 부호 있는 끝점 접선 성분을 사용한다. 이는 농도 외삽이 아니다. 원점 기울기 또는 blank 잡음이 해상되지 않으면 미산출 사유로 중단한다.
- 기존 일정·설계의 `3×좌표 분산`도 `legacy_*` 진단값으로 병기한다. u/v blank가 있으면 별도 `legacy_uv_*`에 저장한다. 분산은 좌표의 제곱 단위이며 농도 LOD로 오인하거나 수직 잡음을 주 LOD에 더하지 않는다.
- `trajectory.csv`, `calibration_projection.csv`, `blank_projection.csv`, 입력 원본 사본·SHA256, 모델 파라미터/CV/설정·행렬 기술자는 재현용 기록이다. 실물 허용기준은 합성 결과로 확정하지 않는다.
