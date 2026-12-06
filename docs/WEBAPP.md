# PetColor 웹앱과 테스트 배포

웹 화면은 이 저장소 옆 `colorimetry-web/`에 있으며, 기존 엔진은 `web_server.py`와 `web_bridge.py`로 연결됩니다. 화면이 정해진 결과를 재생하지 않습니다. 업로드한 원본을 처리하고 측정 대표값으로 검량 입력을 만들어 기존 검량·예측구간·전체 QC를 실행합니다.

## 합성 시연

새로고침 후 **합성 사진 5장으로 시연하기** 또는 **합성 예제 불러오기**를 선택합니다. 이 동작이 사진과 패키지를 함께 맞춥니다. 내려받은 demo_bundle.zip은 제공된 합성 사진 전용이며 실제 촬영/스캔 사진용 검량 자료가 아닙니다. 실제 사진에는 해당 실험의 촬영 로그·색상표/튜브 위치·검량 자료와 QC 근거가 담긴 별도 패키지가 필요합니다. 파일명만 바꾸어 합성 사진으로 가장하지 않습니다.

웹앱에서 **합성 예제 불러오기 → 분석 시작 → 결과 확인 → 전체 결과 ZIP** 순서로 실행합니다. JPG 5장, 물리 튜브 4개(시료 2개와 대조군 2개)를 사용합니다. 합성 정답은 20/40 µM TPA equivalent이며 정답 파일은 분석 입력 ZIP에서 제외됩니다. CC는 독립 이상 광학식의 10농도×3반복, blank 20개입니다. 합성 재배치 오차는 명시된 가정이며 실측값이 아닙니다. 실제 폰·조명·시료의 정확도를 입증하지 않습니다.

합성 예제 생성:

```powershell
.\.venv\Scripts\python.exe -c "from colorimetry.web_demo import create_demo; create_demo('outputs/web_runtime/demo')"
```

## 입력 패키지와 자동 CSV

ZIP 최상위 `bundle.json`은 다음 상대 경로를 지정합니다. 키 이름과 예제 형식은 다운로드한 `demo_bundle.zip`을 참고합니다.

```json
{
  "schema_version": 1,
  "config": "photometry.yaml",
  "fixture": "fixture.yaml",
  "session": "session.yaml",
  "capture_log": "tube_layout.csv",
  "calibration_data": "cc_observations.csv",
  "concentrations": "concentrations.csv",
  "blank": "blank.csv",
  "repositioning": "repositioning.csv",
  "matrix_id": "std",
  "exploratory": false,
  "final_eval": false
}
```

이미지·dark/flat·색상표 기준값도 패키지 안에 포함합니다. 선택적으로 `reference_data`와 `buffer_overlap`을 지정합니다. 사진을 별도로 올리면 세션에 등록된 **같은 파일명**의 사진만 대체합니다. 패키지 안에 원본이 모두 있으면 ZIP만 올려도 분석할 수 있습니다. 합성 예제 모드에서는 제공한 원본의 SHA256과 다른 사진을 받지 않습니다.

자동 연결은 다음 순서를 보장합니다.

1. 기존 접근/동결/Validation 가드 검사.
2. 원본 이미지 분석 → 튜브 집계 → 전체 QC.
3. 비기각 sample 시료만 선택. 표준·blank·대조군을 미지 시료에서 제외.
4. 대표값을 반올림·재평균하지 않고 `sample_id`로 재배치 오차를 결합해 `automatic/samples.csv` 생성.
5. 기존 `run_calibration` → 최종 `run_result_report` 실행.

`repositioning.csv`는 `sample_id,reposition_n,reposition_sd_source,u_reposition_sd,v_reposition_sd` 등의 실제 독립 재배치 SD를 제공합니다. 선택 모델별 특징 SD와 공분산도 기존 계약대로 전달합니다. 연속 촬영 SD나 화소 SE로 대체하지 않습니다. 실제 데이터에서는 실측 파일·기준값·설정 동결이 필요하며 웹앱이 TBD를 채우거나 동결 가드를 우회하지 않습니다. CC 관측 자료·농도표·촬영 로그 준비 자체는 연구자 입력입니다.

## 입력 패키지 준비·검사

웹앱 사이드바의 **입력 패키지 점검** 화면은 분석 작업을 만들지 않고 패키지와 사진의 연결을 먼저 검사합니다. 서버의 `POST /api/prepare`가 요청마다 새 임시 폴더(`prepare_tmp/<난수>`)에 ZIP을 풀고 검사가 끝나면 지웁니다. 같은 `unpack_bundle` 경로·크기 제한과 64 MB 요청 제한을 사용합니다. 구현은 [web_prepare.py](../src/colorimetry/web_prepare.py)이며, 검사 결과는 브라우저가 다시 계산하지 않고 그대로 표시합니다.

- 기존 `preflight.Check`에 경로 훅만 추가해 bundle.json이 가리키는 설정·fixture·세션·로그·색상표 기준값을 같은 규칙으로 검사합니다. 실물 패키지는 선택한 촬영 종류(timeseries/validation/lay)와 단계(capture/analysis)의 preflight 규칙을 그대로 적용합니다. 합성 패키지는 자체 synthetic 표시의 일관성과 기존 합성 접근 가드로 판정합니다.
- 결과는 파일·행·열(field)별 `필수/경고/이후` 심각도와 `실측·빈칸 입력/불일치 수정/혼용·안전 차단` 분류로 표시합니다. 사진×슬롯 연결표에는 로그 행·사진·슬롯·세션/프레임·sample_id·역할·매트릭스·촬영 시각·사진 유무·재배치 SD 유무가 나옵니다.
- 상태는 네 가지입니다. `blocked`: 합성/실물 혼용·안전하지 않은 ZIP으로 초안 저장도 불가. `needs_input`: 저장 가능한 준비 초안이지만 분석 불가. `capture_ready`: 촬영 전 필수 항목 완료, 분석은 촬영 후 재검사 필요. `ready`: 필수 오류가 없고 기존 `measurement_gate`(접근·동결·Validation final-eval)를 통과해 분석 실행 가능.
- 혼용 차단: 합성 패키지에 패키지 안의 합성 원본이나 제공된 합성 시연 사진과 SHA256이 다른 사진을 넣으면 같은 파일명이어도 거부합니다. 실물 패키지에 합성 시연 사진이 들어가도 거부합니다. `/api/jobs`도 같은 규칙으로 거부하며, 오류 예제(`prepare_example`)는 분석에 사용할 수 없습니다.
- 실측 기준값·fixture·검량·blank·재배치 SD가 없으면 needs_input으로 남깁니다. 값을 채우거나, 사진 이름을 바꾸거나, QC·동결·Validation 가드를 낮추지 않습니다. 실물 패키지는 실제 동결 근거가 없으면 `ACCESS_GATE`로 ready가 되지 않습니다.
- **준비 초안 저장**(`save=1`)은 원본 ZIP 바이트와 검사 결과를 `drafts/<난수>/`에 사용자 식별 해시와 함께 보관합니다(사용자별 20개). 사진 원본은 저장하지 않고 이름·SHA256·크기만 기록합니다. 다른 사용자의 조회·다운로드는 404입니다.
- 시연 자료: `GET /api/prepare/examples`의 합성 누락·중복·불일치 예제는 기존 demo_bundle.zip을 메모리에서 변형한 검사 전용 ZIP입니다. `real_template`은 `inputs/real_capture`의 빈 양식을 그대로 묶은 미완성 초안입니다. 화면의 혼용 예시는 브라우저가 만든 단색 이미지(`Scan_EXAMPLE_external.jpg`)이며 실제 자료가 아닙니다. 현재 Dockerfile은 `inputs/`를 복사하지 않으므로 컨테이너에서는 실물 빈 양식 예제가 `available=false`로 표시됩니다.
- 세션 이미지 경로는 패키지 안에만 있으면 ZIP에 사진이 없어도 같은 파일명의 별도 업로드로 채울 수 있습니다(`session_targets`). 하위 폴더 세션(`sessions/*.yaml`의 `../raw/...`)도 Windows에서 연결됩니다.
- 프런트엔드 vinext는 multipart POST에 서버 액션 본문 제한(기본 1 MB)을 먼저 적용합니다. `next.config.ts`의 `experimental.serverActions.bodySizeLimit`을 기존 계약과 같은 64 MB로 맞췄습니다(앱에는 서버 액션이 없습니다).

## 2단계 분해 시료 탐색 (EXPLORATORY, 2026-11-12)

사이드바 **2단계 분해 시료** 화면은 1단계와 같은 색상표·관찰 창 측정 엔진(`stage2.run_stage2`)을 웹에서 실행합니다. 라우트는 [stage2_api.py](../src/colorimetry/stage2_api.py)이며 `web_server.py`가 1단계 라우트와 같은 방식(같은 owner·lookup·lock·executor·160 MB 제한)으로 등록합니다. 화면은 계산하지 않고 엔진 출력과 엔진이 만든 배정표만 표시합니다.

1. `GET /api/stage2/references`: 같은 사용자의 **완료된** 1단계 작업만 참조 후보로 보입니다. 기기 id·이름은 그 작업에서 가져옵니다.
2. `POST /api/stage2/preview`(multipart: `plan` JSON, `order` 촬영순서 CSV, 선택 `hplc`·`photo_map` CSV): 저장 없이 엔진 함수(`assign_photos` 또는 `read_photo_map`)로 기기별 사진 번호(정렬된 파일명, 0부터)→왼쪽/오른쪽 튜브 코드, 미배정 사진, 처리군 키, HPLC 코드 정확 일치 결과를 돌려줍니다.
3. `POST /api/stage2/jobs`: 같은 입력 + `photo_mapping_confirmed: true`가 없으면 400입니다. 참조한 1단계의 `measurements.csv`, `curves.json`, `reference_target.json`, `stage1.used.json`, `completion.json`을 작업의 `input/stage1/`로 복사하기 전에 그 작업의 완료 해시와 대조합니다(다르면 409). 엔진 설정은 `input/stage2.json`(상대 경로만)에 씁니다.
4. `POST /api/stage2/jobs/{id}/photos`(기기별 분할 업로드, 선언한 파일명만, 같은 이름 다른 내용 409) → `POST /api/stage2/jobs/{id}/run` → 공통 `GET /api/jobs/{id}`·`/download`·`/files/...`.

- 입력 표: 촬영순서 CSV 머리글 `촬영 순서,코드,실험,처리군`(UTF-8, 최대 256 KB·400행). 선택 HPLC CSV `hplc_id,tpa_uM,mhet_uM,bhet_uM`(모든 행 숫자, id 중복 금지). 선택 사진 배정 CSV `photo_index,left_code,right_code`(`-` = 시료 아님, 모든 코드 정확히 한 번)가 있으면 첫 배정 사진 규칙 대신 그대로 적용합니다.
- 모드: `session_reference`(기본·1차 분석)는 같은 세션의 공통 기준사진에 대한 상대 보정이며 **µM 환산을 하지 않습니다**. `stage1_reference`는 1단계 기준사진·명목 HCl 곡선을 적용하는 **세션 간 진단 전용**입니다(1단계가 상대 보정이고 같은 지표일 때만 허용, 곡선 재적합·부트스트랩 1,000회 유지). 화면은 두 모드 모두 EXPLORATORY 경고를 고정 표시합니다.
- 결과: 엔진의 `tube_means.csv`(튜브 = 독립 단위, QC 통과/진단 범위 분리), Δ지표 vs 대조군, 처리군 비교·ICC·HPLC 순위 상관(`summary.json`), 사진별 ΔE00 QC와 배정(`frame_qc.csv`), 오버레이를 보여 줍니다. 작업자는 엔진 완료 후 `output/web/`에 표시용 `tables.json`과 그림 2–3장(튜브·대조군 차이, 사진별 QC, HPLC 순위)을 엔진 표에서만 만들고 `web/manifest.json`에 해시와 엔진 `completion.json` 해시를 남깁니다. 이 파일들은 엔진 완료 해시 목록 밖에 있습니다.
- 다운로드 결과에 서버 절대 경로를 남기지 않도록 엔진 `summary.inputs.stage1_output`은 설정에 적힌 값(웹에서는 `stage1`)을 기록합니다.
- 검사: `tests/test_stage2_api.py`(합성 단색 색상표 프레임만 메모리에서 생성; 실제 사진 미사용)가 배정 미리보기·확인 필수·소유자 격리·잘못된 참조/입력·변조된 1단계 참조·전체 합성 실행과 다운로드를 확인합니다.
- 사진 배정 방식(화면 02 단계): 기본은 **사진별 표 직접 작성**입니다. 사진 번호(정렬된 파일명, 0부터)마다 왼쪽·오른쪽 코드를 고르고 시료가 아닌 칸은 `-`로 둡니다. 모든 사진이 측정 사진이라 칸이 코드보다 많은 세션(2차: 34칸·32코드)을 위한 방식입니다. 화면은 이 표를 `photo_map.csv`로 만들어 엔진의 `read_photo_map` 검사를 그대로 받습니다(코드 누락·중복·미지 코드는 400). '엔진 규칙으로 채우기'는 서버의 첫 사진 규칙 미리보기 결과로 표를 채운 뒤 사용자가 고치게 합니다. 다른 방식은 배정 CSV 올리기와 첫 사진 규칙입니다. 입력을 바꾸면 미리보기와 확인란이 지워집니다. 선택 `registration_photo_index`(좌표 등록 시작 사진)와 `session_reference_photo_index`(세션 기준사진)도 받습니다.
- 재현성: 작업자는 실제 사용한 `stage2.json`·촬영순서·배정 CSV·HPLC CSV를 `web/inputs/`로 복사하고 해시를 `web/manifest.json`에 남겨 다운로드 ZIP에 포함합니다.
- 알려진 제약: 업로드가 끊긴 작업을 화면에서 이어 올리는 기능은 1단계와 마찬가지로 없습니다(새 작업으로 다시 올림).

## 실행과 배포 구조

Python 3.11 이상과 기존 분석 의존성, `pip install -e ".[web]"`가 필요합니다. 웹 회귀 검사에는 httpx도 설치합니다. 테스트용 Python API는 loopback:8765에서 실행하고, 비공개 Sites 웹앱은 서버 프록시를 통해 호출합니다.

검증한 웹 의존성은 `requirements-web.lock.txt`에 고정했습니다. 기존 `requirements.lock.txt` 다음에 설치할 수 있습니다. Dockerfile은 이관 준비용이며 현재 환경에 Docker가 없어 컨테이너 빌드는 별도로 검증해야 합니다.

- `PETCOLOR_API_URL`: Python API의 HTTPS 주소.
- `PETCOLOR_SERVICE_TOKEN`: 32자 이상의 세션 서비스 비밀키. 클라이언트 번들·Git·URL에 넣지 않습니다.
- 개발용 API 시작: `python -m colorimetry.web_server --stdin-config --port 8765`. 비밀키는 안내 후 JSON stdin으로 전달합니다. 환경변수 방식은 `--stdin-config` 없이 사용합니다.
- 테스트 연결은 Cloudflare Quick Tunnel을 사용합니다. **이 PC의 API와 터널 프로세스가 실행되는 동안만 분석이 가능합니다.** PC 종료·절전·연결 종료 후에는 웹 화면이 남아 있어도 분석은 중단됩니다.
- 터널 재시작으로 주소가 바뀌거나 서비스 키를 바꾸면 같은 Sites 프로젝트의 런타임 값을 갱신하고 재배포해야 합니다.
- 장기 운영은 동일 API를 상시 실행 가능한 Python 서버에 옮기고 `PETCOLOR_API_URL`을 변경합니다. 소스의 Dockerfile은 그 준비용입니다.

로컬 화면 확인은 기존 8765 서버와 별도로 시험 API를 다른 포트(예: 8791)와 새 `--root`로 실행하고, 일회용 시험 키를 stdin(`--stdin-config`)과 개발 서버 환경변수로만 전달합니다. 개발 서버에는 `CLOUDFLARE_INCLUDE_PROCESS_ENV=true`, `PETCOLOR_API_URL`, `PETCOLOR_SERVICE_TOKEN`을 같은 터미널 환경으로 넘깁니다. 키를 파일·소스·출력에 남기지 않습니다.

작업은 최대 6개 대기/실행, 동시에 1개 분석합니다. 요청 64 MB, 압축 해제 160 MB/250파일 제한이 있습니다. 작업마다 난수 폴더와 사용자 식별 해시로 분리합니다. 다른 사용자의 작업 조회·다운로드는 404입니다. 서버 재시작 시 미완료 작업은 실패로 표시합니다. 출력은 `outputs/web_runtime/jobs/`에 수동 정리 전까지 보관합니다. 테스트 서비스에는 자동 보관기간 삭제를 적용하지 않았습니다.

웹 화면은 초대 사용자 한정 비공개로 운영했으며, 정상 방문자의 인증 ID로 분석 작업을 분리합니다. 서비스 인증키는 방문자에게 전달하지 않습니다.

상시 서버를 위한 Docker 시작 설정과 영구 볼륨 분리, 여유 공간 보호, 재생성 가능한 중간 화소 배열 정리를 구현했습니다.

## 산출물

전체 ZIP에는 `results.csv`, `qc_log.csv`, `report.md`, `summary.json`, `automatic/samples.csv`, 연결 해시, 측정 원본 근거·오버레이, 검량 예측·분포·완료 기록이 포함됩니다. 원본 업로드는 작업의 input 폴더에 보존합니다. QC 경고·기각·검량 범위 밖 검열을 그대로 유지합니다.

대용량 디버그 화소 배열(`*.npz`)은 다운로드 ZIP에서 제외하고 서버 작업 폴더에 보관합니다. 이를 통해 일반 결과 다운로드에 수백 MB의 중간 배열이 섞이지 않습니다. 표·검량 분포·오버레이·감사 기록은 모두 포함합니다.
