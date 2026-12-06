# 일치도와 H⁺ 등가 입력

`colorimetry agreement --pairs pairs.csv [--repeatability replicates.csv] --output outputs/new-agreement`

`colorimetry hplus-equivalent --species species.csv --output outputs/new-equivalents`

두 명령은 기존 `--config`, `--fixture`, `--exploratory`, `--final-eval` 접근 규칙과 새 빈 출력 폴더 규칙을 쓴다. Validation은 `--final-eval` 전용이다. 맹검 대응표를 받지 않으며 입력 시료 ID는 공개가 허용된 비교 자료에서 준비한다. 통계 결과를 이용한 모델 선택·임계값 조정은 수행하지 않는다. 실제 농도 목록은 CSV에만 둔다. 이 보조 명령의 완료 기록은 농도 완료 보고서로 표시하지 않는다.

## 측정 쌍

헤더는 `agreement_pairs.template.csv`. 각 `comparison_id`에서 x는 기준, y는 비교법이다. 한 행은 독립 물리 시료 하나이며 `sample_id`는 중복 불가다. 같은 튜브의 여러 프레임을 독립 시료로 세지 않는다. 필요하면 사전에 반복 측정을 대표값으로 집계하고 그 결정을 기록한다. 회귀 재표본의 단위는 농도 수준이나 프레임이 아니라 **독립 시료의 (x,y) 쌍**이다. 이는 검량의 농도 단위 예측구간 부트스트랩과 별도다.

방법·단위·`operator_x/operator_y`는 비교 ID 안에서 고정한다. 단위는 양쪽이 같아야 하고 자동 환산하지 않는다. 서로 다른 단위·방법·작업자 비교를 한 ID에 섞지 않는다. `operator_x/operator_y`는 `lay`, `researcher`, `none`; `lay`와 `researcher`의 명시적 쌍은 동일 통계와 CI로 일반인–연구자 비교를 제공한다. 서로 다른 작업자 쌍은 별도 비교 ID로 입력하고 공통 시료의 반복을 풀링하지 않는다. 독립 일반인 여러 명에 대한 모집단 일반화나 작업자 간 혼합 모형은 제공하지 않는다.

`status_x/status_y=quantified`, `qc_x/qc_y=pass|warn`인 완전 쌍만 분석한다. `warn` 표시는 보존하며 포함한다. 다른 상태(예: `< LOQ`, 상한 초과, 미산출)와 `qc=fail`은 숫자 대입 없이 `pairs.csv`에 제외 사유와 함께 보존한다. 정량된 행의 x,y는 유한 숫자가 필수다. `dataset,synthetic`은 설정과 일치해야 한다. 비교당 최소 3쌍이 필요하며, 부족하면 미산출 행을 남긴다. 추정과 CI는 분석 가능한 부분집합에 조건부다.

## 통계의 정의와 CI

- Bland–Altman: d=y−x, bias=mean(d), 표본 SD(ddof=1). LoA=bias±z·SD이며 z는 `loa_coverage`의 양측 정규 분위수다. bias CI는 t(n−1)·SD/√n, LoA CI는 t(n−1)·SD·√[1/n+z²/(2(n−1))]인 delta-method 근사다. 각각의 LoA 끝점 CI를 제공한다. 관측 차이의 정상성·등분산과 독립성을 가정하며 반복 측정 BA가 아니다. 비례 편향은 d~(x+y)/2 OLS 기울기·CI·p; 평균이 상수면 이 검사만 미산출한다.
- Deming: **λ=Var(error_y)/Var(error_x)**, 기본 1. SD 비를 받는 다른 도구와 직접 혼동하면 안 된다. 한 λ에 대해 동일한 오차 분산과 독립 오차를 가정하는 비가중 직선 모형이다. x/y를 바꾸면 λ도 역수로 바꾼다. 수직선·방향 미식별은 미산출한다.
- Passing–Bablok: 원래의 양의 연관성 설계, 모든 유효 쌍 기울기의 tangent median. 동일 좌표 쌍과 기울기 −1을 제외하고 수직 기울기는 +∞, 기울기 <−1의 개수만큼 중앙 순위를 이동한다. Theil–Sen으로 대체하지 않는다. 음의 Kendall 연관성·수직 중앙선은 미산출한다. `max_pairwise_slopes` 초과 시 근사 대신 명시적 오류다. 짝수 기울기의 radian median 또는 최신 equivariant PB와 값이 다를 수 있다.
- Deming/PB 절편·기울기 CI: 설정된 ≥1,000회 독립 쌍 percentile bootstrap. 기본 2,000회, 시드 919. 정렬된 전체 draw에서 아래는 floor, 위는 ceil 순위로 보수적으로 선택한다. 퇴화한 재표본은 다시 뽑지 않으며 그 계수의 구간은 [−∞,+∞]로 취급해 꼬리 확률을 유지한다. `regression_bootstrap.csv`에 모든 인덱스(0부터), 정렬된 원 시료 순서, 계수·퇴화 사유를 남긴다. 불능 draw가 꼬리 비율보다 많으면 CI가 무한 경계다. 미식별 원 추정치는 CI도 미식별로 보고한다. 소표본에서 퇴화가 흔하며 근거 없는 유한 CI를 만들지 않는다. marginal 계수 CI이지 동시 신뢰영역·검량 예측구간이 아니다.
- ICC(2,1): 행=독립 시료, 열=방법/평가자. 완전 균형 표의 two-way random effects, absolute agreement, single rating. 음수 ICC를 0으로 자르지 않는다. 주체·평가자·오차 ANOVA MS와 McGraw–Wong/Shrout–Fleiss의 양측 approximate F CI 및 자유도를 기록한다. 상수 표는 미산출하고 완전 동일한 비상수 측정은 ICC=1/CI=[1,1]. Python `icc_2_1`은 2개 이상의 평가자도 받는다. CLI는 입력한 두 방법 비교다.

LoA는 CI가 아니며, bias CI에 0 또는 회귀 CI에 0/1이 들어간다는 이유로 동등성·수용성을 선언하지 않는다. 수용 한계는 실제 목적에 따라 사전에 정해야 한다. 무한·미산출 통계가 있으면 CLI는 보고서를 보존하고 종료 코드 1, 입력 오류는 2다. `agreement.csv`, `pairs.csv`, 선택적 `repeatability.csv/replicates.csv`, 보고서·규칙·입력/출력 해시·소스 지문을 저장한다.

## 농도별 CV_r / CV_R

헤더는 `agreement_replicates.template.csv`. `method_id,concentration_id,unit`마다 최소 두 세션, 세션마다 최소 두 **독립 반복**이 필요하다. 상태/QC 제외 후 부족하면 그 농도만 미산출한다. `(방법,농도,단위,세션,replicate_id)`는 유일해야 한다. `concentration_id`는 CSV의 수준 식별자이며 코드에 농도를 고정하지 않는다.

세션을 임의효과로 둔 일원 ANOVA: s_r²=MS_within, 세션 성분=(MS_between−MS_within)/n₀, n₀=(N−Σn_j²/N)/(J−1). 음의 성분은 원값과 플래그를 남기고 0으로 제한한다. s_R²=s_r²+세션 성분, CV_r/R=100·s_r/R/평균. 평균≤0이면 CV는 미산출이다. 불균형 반복 수를 허용한다. 이 CV_R은 **실험실 내 세션 간 재현성**이며 실험실 간 재현성을 입증하지 않는다. 프레임 중복의 기술적 SD와 구별한다.

## H⁺ 등가

헤더는 `equivalents.template.csv`. tpa,mhet,bhet는 모두 명시하고 세 성분의 단위는 같은 몰 농도여야 한다(예: uM, µmol/L, mM). 질량 농도·혼합 단위는 거부하며 결측 성분을 0으로 가정하지 않는다. 음수·NaN·무한 값도 거부한다. BHET는 계수가 0이지만 입력의 유효성을 확인한다. 상태는 `status_tpa/mhet/bhet`, QC는 `qc_status=pass|warn|fail`, 메타데이터는 dataset/synthetic이다. 검열·기각은 숫자를 만들지 않고 원 상태를 보존한다.

H⁺ 등가=2·TPA+MHET+0·BHET, TPA 등가=H⁺ 등가/`agreement.h_per_tpa`(양수, 기본 2). 이는 생성물의 화학량론적 **산 등가**이며 자유 [H⁺]나 pH가 아니다. BHET 가수분해 반응성·실제 완충계 반응을 추정하지 않는다. `equivalents.csv`는 원 성분·상태·단위·h_per_tpa와 결과를 함께 보존한다. 기본 분해율 입력에 자동 연결하거나 농도 단위를 묵시적으로 바꾸지 않는다.

동시 성분 분포를 변환할 때 선택적 `draw` 열을 추가해 동일 sample_id/draw의 세 성분을 같은 행에 놓는다. 독립적으로 섞지 않고 행마다 변환하며 draw와 검열 행을 전부 보존한다. 기존 `CalibrationDistribution.export_distribution(sample_id)`는 계속 원본 시료의 전체 검량 draw를 반환하며 재적합하지 않는다. 성분별 분리가 없는 TPA 등가 검량에서 TPA/MHET/BHET 분포를 역으로 만들어낼 수 없다. 서로 별개로 적합한 분포의 같은 번호가 공통 오차를 공유한다고 가정해서는 안 된다.

## 수식 대조 자료

- [Bland 저자의 limits of agreement 불확도 설명](https://www-users.york.ac.uk/~mb55/meas/sizemeth.htm): LoA CI는 근사이며 bias CI와 구분된다. 여기서는 일반 coverage에 대한 delta-method SE를 명시했다.
- [CRAN mcr 공식 매뉴얼](https://cran.r-project.org/web/packages/mcr/mcr.pdf): Deming/PB, tangent/radian 선택, paired bootstrap CI의 구분. R mcr 실행 대조는 선택 사항이며 본 구현의 λ·median·CI 선택을 맞춰야 한다.
- [Shrout–Fleiss 원 논문](https://www.na-mic.org/w/img_auth.php/4/4b/Shrout_and_fleiss_ICC.pdf) 및 [psych 작성자의 ICC 설명·예제](https://personality-project.org/r/psych/help/ICC.html): 6명×4평가자 공개 표의 ICC(2,1)와 [psych의 ANOVA/F CI 소스](https://github.com/cran/psych/blob/master/R/ICC.R) 수식을 독립적으로 확인했다. 코드 복제 없이 ANOVA와 수식을 구현했다.
