"""CLI for synthetic inputs, measurement, bounded calibration and auditable QC."""

from importlib.metadata import version
import json
from pathlib import Path
import shutil
from typing import Annotated

import pandas as pd
import typer

from .config import InputError, file_hash, load_settings, source_provenance
from .pipeline import analyze, load_layout
from .selection import summarize
from .synth import generate

app = typer.Typer(help="스마트폰 비색 분석 — 마일스톤 0–9 및 분해율 Monte Carlo")
gates_app = typer.Typer(help='CO2 drift와 지시약 촬영 시점 게이트')
app.add_typer(gates_app,name='gates')


@app.command('check-inputs')
def check_inputs_command(root: Path = Path('inputs/real_capture'), dataset: str = 'all',
                         phase: str = 'capture', format: str = 'text') -> None:
    """List unfinished real inputs and broken paths/CSV links without changing files."""
    from .preflight import check_inputs, render_text
    try:
        if format not in ('text', 'json'):
            raise InputError('format은 text 또는 json입니다.')
        report = check_inputs(root, dataset, phase)
    except (InputError, OSError) as exc:
        typer.echo(f'입력 오류: {exc}', err=True)
        raise typer.Exit(2) from exc
    typer.echo(json.dumps(report, ensure_ascii=False, indent=2) if format == 'json' else render_text(report))
    if report['counts']['error']:
        raise typer.Exit(1)


def _markdown_table(table: pd.DataFrame) -> str:
    """Render a compact Markdown table without an additional dependency."""
    columns = list(table.columns)
    lines = ["| "+" | ".join(columns)+" |", "| "+" | ".join(["---"]*len(columns))+" |"]
    for row in table.itertuples(index=False, name=None):
        cells = ["미산출" if pd.isna(value) else f"{value:.6g}" if isinstance(value,float)
                 else str(value).replace("|", "\\|").replace("\n", " ") for value in row]
        lines.append("| "+" | ".join(cells)+" |")
    return "\n".join(lines)


@app.command("synth")
def synth_command(
    output: Path = Path("outputs/synthetic"),
    config: Path = Path("config/photometry.yaml"),
    fixture: Path = Path("config/fixture.yaml"),
    format: str = "jpeg",
) -> None:
    """Generate a labeled synthetic plate burst and separate blank wells."""
    try:
        dataset = generate(output, load_settings(config), load_settings(fixture).values, format)
    except (InputError, OSError, ValueError, KeyError) as exc:
        typer.echo(f"입력 오류: {exc}", err=True)
        raise typer.Exit(2) from exc
    typer.echo(f"합성 입력 {len(dataset.images)}장: {output.resolve()}")


@app.command("composition-select")
def composition_command(
    image: Annotated[list[Path], typer.Option("--image", help="같은 배치의 연속 촬영; 반복 지정")],
    layout: Annotated[Path, typer.Option(help="웰/조성/pH/반복 CSV")],
    config: Path = Path("config/photometry.yaml"),
    fixture: Path = Path("config/fixture.yaml"),
    output: Path = Path("outputs/composition"),
    blank_layout: Annotated[Path | None, typer.Option(help="별도 blank 웰 CSV")] = None,
    blank_image: Annotated[list[Path] | None, typer.Option("--blank-image")] = None,
    session: Path | None = None,
) -> None:
    """Report composition length and monotonicity; leave final selection to a human."""
    try:
        settings, fixture_settings = load_settings(config), load_settings(fixture)
        from .provenance import freeze_warnings
        freeze_flags = freeze_warnings(config, fixture)
        if freeze_flags:
            typer.echo('동결 경고: ' + ', '.join(freeze_flags), err=True)
        conf = settings.values
        from .preprocess import load_session, path_identity
        session_data = load_session(session, conf['input']['synthetic']) if session else None
        if session_data and not {p.resolve() for p in image+(blank_image or [])}.issubset(set(session_data.images)):
            raise InputError('시료/blank 이미지는 지정한 세션 images 목록에 있어야 합니다.')
        if conf["selection"]["automatic_decision"] is not False:
            raise InputError("합격 임계값 미확정: 자동 조성 확정은 허용되지 않습니다.")
        plate_layout = load_layout(layout, fixture_settings.values)
        if blank_image and blank_layout is None:
            raise InputError("--blank-image에는 --blank-layout이 필요합니다.")
        blank_map = load_layout(blank_layout, fixture_settings.values, blank=True) if blank_layout else None
        if blank_map is not None and not blank_image and set(blank_map.well) & set(plate_layout.well):
            raise InputError("같은 프레임의 조성 웰을 별도 blank로 재사용할 수 없습니다.")
        # Record the selection rule before reading any observations.
        output.mkdir(parents=True, exist_ok=True)
        (output / "selection_rule.json").write_text(json.dumps({
            "selection": conf["selection"], "config_hash": settings.sha256},
            ensure_ascii=False, indent=2), encoding="utf-8")
        analysis = analyze(image, plate_layout, settings, fixture_settings.values, output, session=session_data)
        blank_analysis = analyze(blank_image or image, blank_map, settings, fixture_settings.values,
                                 output, prefix="blank", session=session_data) if blank_map is not None else None
        summary = summarize(analysis.wells, blank_analysis.wells if blank_analysis else None,
                            conf["selection"])
        source_info = source_provenance()
        reference = (settings.path.parent/conf["chart"]["reference_csv"]).resolve()
        stamp = dict(config_hash=settings.sha256, fixture_hash=fixture_settings.sha256,
                     reference_hash=file_hash(reference), layout_hash=file_hash(layout),
                     code_commit=analysis.wells.code_commit.iloc[0],
                     code_source_hash=source_info["code_source_hash"], code_dirty=source_info["code_dirty"])
        tables = [analysis.wells,analysis.observations,analysis.frames,summary]
        if blank_analysis:
            tables += [blank_analysis.wells,blank_analysis.observations,blank_analysis.frames]
        for table in tables:
            for key,value in stamp.items():
                table[key] = value
        if blank_analysis:
            for table in [blank_analysis.wells,blank_analysis.observations,blank_analysis.frames]:
                table["layout_hash"] = file_hash(blank_layout)
        analysis.wells.to_csv(output/"wells.csv", index=False)
        analysis.observations.to_csv(output/"observations.csv", index=False)
        analysis.frames.to_csv(output/"frames.csv", index=False)
        analysis.frames[['image','qc_status','qc_reason','m2_status','model_fit_error']].to_csv(output/'qc_log.csv',index=False)
        if blank_analysis:
            blank_analysis.wells.to_csv(output/"blank_wells.csv", index=False)
            blank_analysis.observations.to_csv(output/"blank_observations.csv", index=False)
            blank_analysis.frames.to_csv(output/"blank_frames.csv", index=False)
            blank_analysis.frames[['image','qc_status','qc_reason','m2_status','model_fit_error']].to_csv(output/'blank_qc_log.csv',index=False)
        summary.to_csv(output/"compositions.csv", index=False)
        provenance = dict(freeze_warnings=freeze_flags, config_hash=settings.sha256, fixture_hash=fixture_settings.sha256,
                          session_hash=session_data.sha256 if session_data else None,
                          calibration_inputs=[path_identity(p) for p in session_data.darks+session_data.flats] if session_data else [],
                          layout_hash=file_hash(layout), reference_hash=file_hash(reference),
                          blank_layout_hash=file_hash(blank_layout) if blank_layout else None,
                          code_commit=analysis.wells.code_commit.iloc[0], **source_info,
                          input_hashes={str(p.resolve()):file_hash(p) for p in image+(blank_image or [])},
                          synthetic=conf["input"]["synthetic"], stage="MILESTONE_0_EXPLORATORY",
                          matrix=conf["matrix"], acquisition=conf["acquisition"],
                          versions={package:version(package) for package in
                                    ["numpy","scipy","opencv-python","colour-science",
                                     "pandas","Pillow","pillow-heif","colorimetry-pipeline"]})
        (output/"provenance.json").write_text(json.dumps(provenance, ensure_ascii=False, indent=2), encoding="utf-8")
        for source, target in [(config,"photometry.used.yaml"),(fixture,"fixture.used.yaml"),
                               (reference,"reference.used.csv"),(layout,"layout.used.csv")]:
            shutil.copyfile(source, output/target)
        if blank_layout:
            shutil.copyfile(blank_layout, output/"blank_layout.used.csv")
        compact = summary[["composition","length_rank","total_uv_length","reverse_fraction",
                           "repeat_sd","blank_sd","length_over_noise","composition_status"]]
        report = "# 지시약 조성 비교 — 마일스톤 0\n\n"
        report += "합성 시험 결과입니다. 실제 촬영 성능을 입증하지 않습니다.\n\n" if conf["input"]["synthetic"] else "EXPLORATORY: 분석 조건 동결 전 탐색 결과입니다.\n\n"
        report += "총 궤적 길이 순위를 보고합니다. 단조성 합격 임계값은 미확정이며 **최종 조성은 사람이 확정**합니다.\n\n"
        report += _markdown_table(compact)+"\n\n"
        report += ("단조성: 첫 주성분을 저→고 pH 끝점 방향으로 맞춘 뒤, 총 절대 변화량 중 역행 변화량 비율. "
                   "0은 역행 없음이며 합격 판정을 뜻하지 않습니다.\n\n"
                   "반복 SD와 blank SD는 u′v′ 두 축 표본분산 합의 제곱근입니다. "
                   "길이÷잡음은 보조 기술통계이며 LOD나 실제 구별 단계 수의 확증이 아닙니다. "
                   "blank 부족/잡음 0은 미산출합니다. 기각 웰이 있으면 조성 순위를 보류합니다.\n\n"
                   "톤커브 잔차는 내부 무채색 패치 leave-one-out Y RMSE이며 끝점은 제외합니다. "
                   "색상표 ΔE00는 톤커브를 공유한 M1 LOPO 진단이며 전체 선형화의 독립 검증은 아닙니다.\n\n")
        report += f"기각 웰: {analysis.wells.qc_status.eq('reject').sum()}/{len(analysis.wells)}\n\n"
        report += "색상표 녹색, ArUco 청록색, 웰 ROI 주황색, 제거 화소 빨강. QC·경고는 CSV에 모두 보존합니다.\n\n"
        report += f"동결 경고: {', '.join(freeze_flags) or '없음'}\n\n"
        report += f"설정 SHA256: `{settings.sha256}`\n\n"
        report += f"코드 커밋: `{provenance['code_commit']}` / 미커밋 변경: `{source_info['code_dirty']}`\n\n"
        report += "미정: 실제 촬영 조건·치수, 톤커브/패치 CV 임계값, 단조성 합격 기준, 실물 V1–V8 검증.\n"
        (output/"report.md").write_text(report, encoding="utf-8")
    except (InputError, OSError, ValueError, KeyError) as exc:
        typer.echo(f"입력 오류: {exc}", err=True)
        raise typer.Exit(2) from exc
    typer.echo(f"조성 비교·QC·오버레이 저장: {output.resolve()}")
    if analysis.wells.qc_status.eq("reject").any() or (
            blank_analysis is not None and blank_analysis.wells.qc_status.eq("reject").any()):
        typer.echo("기각 데이터가 있습니다. frames.csv / wells.csv를 확인하세요.", err=True)
        raise typer.Exit(1)


@app.command("freeze")
def freeze_command(config: Path = Path("config/photometry.yaml"),
                   fixture: Path = Path("config/fixture.yaml"),
                   stage: str = "analysis", reason: str = "") -> None:
    """Freeze acquisition or analysis with a required audit reason."""
    from .provenance import freeze
    try:
        record = freeze(config, fixture, stage, reason)
        typer.echo(f"{stage}: {record['config_hash']} (synthetic={record['synthetic']})")
    except (InputError, OSError, ValueError, KeyError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(2) from exc


@app.command("measure")
def measure_command(config: Path = Path("config/photometry.yaml"),
                    fixture: Path = Path("config/fixture.yaml"), exploratory: bool = False,
                    final_eval: bool = False, check_only: bool = False,
                    session: Path | None = None, layout: Path | None = None,
                    calibration_dir: Path | None = None, reference_data: Path | None = None,
                    metrics_only: bool = False,
                    output: Path = Path('outputs/measure')) -> None:
    """Measure all four metrics with acquisition logs and pairwise controls."""
    from .provenance import measurement_gate
    try:
        from .colormodel import validate_model_stage
        values = load_settings(config).values
        validate_model_stage(values['colormodel'],values['input']['dataset'],measurement=True)
        result = measurement_gate(config, fixture, exploratory, final_eval)
        if check_only:
            typer.echo(json.dumps(result, ensure_ascii=False, indent=2))
            return
        if session is None or layout is None:
            raise InputError('튜브 측정에는 --session과 --layout이 필요합니다. 접근 검사만 하려면 --check-only를 사용하세요.')
        from .preprocess import load_session
        from .tube_report import run_tubes
        settings = load_settings(config)
        if metrics_only:
            if calibration_dir is not None or reference_data is not None:
                raise InputError('--metrics-only cannot attach concentration or reference QC inputs')
            table = run_tubes(load_session(session,settings.values['input']['synthetic']),settings,
                              load_settings(fixture),layout,output,result)
        else:
            from .workflow import run_workflow
            table = run_workflow(settings,load_settings(fixture),output,result,session=session,layout=layout,
                                 calibration_dir=calibration_dir,reference_data=reference_data)
        typer.echo(f'튜브 결과·QC·촬영 로그·오버레이 저장: {output.resolve()}')
        if table.qc_status.eq('reject').any():
            raise typer.Exit(1)
    except (InputError, OSError, ValueError, KeyError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(2) from exc


@app.command("synth-tubes")
def synth_tubes_command(output: Path = Path("outputs/tubes"),
                        config: Path = Path("config/photometry.yaml"),
                        fixture: Path = Path("config/fixture.yaml"),
                        samples: Path = Path("config/synthetic_tubes.csv"), raw: bool = False) -> None:
    """Generate synthetic cylinder sections, JPEG burst, and optional Bayer arrays."""
    from .synth_tubes import generate_tubes
    try:
        generate_tubes(output, load_settings(config), load_settings(fixture).values, samples, raw)
    except (InputError, OSError, ValueError, KeyError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(2) from exc
    typer.echo(f"합성 튜브·정답 저장: {output.resolve()}")


@app.command('synth-session')
def synth_session_command(output: Path = Path('outputs/session'),
                          config: Path = Path('config/photometry.yaml'),
                          fixture: Path = Path('config/fixture.yaml'),
                          samples: Path = Path('config/synthetic_tubes.csv'),
                          input_format: str = 'jpeg_heif', report_ready: bool = False) -> None:
    """Generate a reproducible synthetic dark/flat and tube session."""
    from .synth_session import generate_session
    try:
        path = generate_session(output,load_settings(config),load_settings(fixture).values,samples,input_format,report_ready)
    except (InputError,OSError,ValueError,KeyError) as exc:
        typer.echo(str(exc),err=True)
        raise typer.Exit(2) from exc
    typer.echo(f'합성 세션: {path.resolve()}')


@app.command('preprocess')
def preprocess_command(session: Annotated[Path, typer.Option('--session')], config: Path = Path('config/photometry.yaml'),
                       fixture: Path = Path('config/fixture.yaml'),
                       output: Path = Path('outputs/preprocess'), exploratory: bool = False,
                       final_eval: bool = False) -> None:
    """Write linear frames, patch QC, overlays, and burst statistics only."""
    from .preprocess import load_session
    from .preprocess_report import run_preprocess
    from .provenance import measurement_gate
    try:
        settings, fixture_settings = load_settings(config), load_settings(fixture)
        gate = measurement_gate(config, fixture, exploratory, final_eval)
        session_data = load_session(session, settings.values['input']['synthetic'])
        table = run_preprocess(session_data, settings, fixture_settings, output, gate)
    except (InputError, OSError, ValueError, KeyError) as exc:
        typer.echo(f'입력 오류: {exc}', err=True)
        raise typer.Exit(2) from exc
    typer.echo(f'전처리·패치 QC·오버레이 저장: {output.resolve()}')
    if table.qc_status.eq('reject').any():
        raise typer.Exit(1)


@app.command('calibrate')
def calibrate_command(
    calibration_data: Annotated[Path, typer.Option(help='검량 관측 CSV (농도 ID로 연결)')],
    concentrations: Annotated[Path, typer.Option(help='농도 ID와 nominal/hplc 농도 CSV')],
    samples: Annotated[Path, typer.Option(help='미지 시료 지표·재배치 SD CSV')],
    blank: Annotated[Path, typer.Option(help='독립 blank 20개 이상 CSV')],
    config: Path = Path('config/photometry.yaml'),
    fixture: Path = Path('config/fixture.yaml'),
    output: Path = Path('outputs/calibration'),
    buffer_overlap: Path | None = None,
    exploratory: bool = False,
    final_eval: bool = False,
) -> None:
    """Fit bounded M6 calibration and report concentrations, alternatives, PI and LOD/LOQ."""
    from .calibration_report import run_calibration
    from .provenance import measurement_gate
    from .colormodel import validate_model_stage
    try:
        settings = load_settings(config)
        validate_model_stage(settings.values['colormodel'], settings.values['input']['dataset'], measurement=True)
        gate = measurement_gate(config, fixture, exploratory, final_eval)
        run_calibration(settings, calibration_data, concentrations, samples, blank, output, gate, buffer_overlap)
    except (InputError, OSError, ValueError, KeyError) as exc:
        typer.echo(f'입력 오류: {exc}', err=True)
        raise typer.Exit(2) from exc
    typer.echo(f'검량·농도·예측구간·분포·LOD/LOQ 저장: {output.resolve()}')


@app.command('v7-compare')
def v7_command(calibration_data: Annotated[Path,typer.Option()],
               concentrations: Annotated[Path,typer.Option()], blank: Annotated[Path,typer.Option()],
               config: Path=Path('config/photometry.yaml'),fixture: Path=Path('config/fixture.yaml'),
               output: Path=Path('outputs/v7'),exploratory: bool=False) -> None:
    """Select metric/model from identical CC concentration folds and report every candidate."""
    from .model_selection import run_v7
    from .provenance import measurement_gate
    try:
        settings=load_settings(config)
        gate=measurement_gate(config,fixture,exploratory,False)
        scores=run_v7(settings,calibration_data,concentrations,blank,output,gate)
    except (InputError,OSError,ValueError,KeyError) as exc:
        typer.echo(str(exc),err=True)
        raise typer.Exit(2) from exc
    typer.echo(f'V7 후보 비교·선택 규칙·보고서 저장: {output.resolve()}')
    if not scores.selected.any():
        raise typer.Exit(1)


@app.command('v7-stages')
def v7_stages_command(session: Annotated[Path,typer.Option()], layout: Annotated[Path,typer.Option()],
                      concentration_map: Annotated[Path,typer.Option()], concentrations: Annotated[Path,typer.Option()],
                      config: Path=Path('config/photometry.yaml'), fixture: Path=Path('config/fixture.yaml'),
                      output: Path=Path('outputs/v7-stages'), exploratory: bool=False) -> None:
    """Reprocess identical CC images, changing only one declared algorithm stage at a time."""
    from .v7_stages import run_stage_v7
    from .provenance import measurement_gate
    try:
        gate=measurement_gate(config,fixture,exploratory,False)
        scores=run_stage_v7(load_settings(config),load_settings(fixture),session,layout,
                            concentration_map,concentrations,output,gate)
    except (InputError,OSError,ValueError,KeyError) as exc:
        typer.echo(str(exc),err=True)
        raise typer.Exit(2) from exc
    typer.echo(f'V7 단계별 비교·모든 후보·규칙 저장: {output.resolve()}')
    if scores.status.ne('available').any():
        raise typer.Exit(1)


@app.command('buffer-overlap')
def buffer_overlap_command(image: Annotated[list[Path],typer.Option('--image')],
                           layout: Annotated[Path,typer.Option()], reference_well: str|None=None,
                           config: Path=Path('config/photometry.yaml'), fixture: Path=Path('config/fixture.yaml'),
                           output: Path=Path('outputs/buffer-overlap')) -> None:
    """Extract the prescribed 18-well phosphate/TAPS overlap with the plate pipeline."""
    from .buffer_report import run_buffer_overlap
    try:
        table=run_buffer_overlap(load_settings(config),load_settings(fixture),image,layout,output,reference_well)
    except (InputError,OSError,ValueError,KeyError) as exc:
        typer.echo(str(exc),err=True)
        raise typer.Exit(2) from exc
    typer.echo(f'버퍼 중첩 좌표·pH별 차이·오버레이 저장: {output.resolve()}')
    if table.qc_status.eq('reject').any():
        raise typer.Exit(1)


def _gate_command(kind,data,auxiliary,config,fixture,output,exploratory):
    from .gates import run_gate
    from .provenance import measurement_gate
    try:
        settings=load_settings(config)
        gate=measurement_gate(config,fixture,exploratory,False)
        _,verdict=run_gate(kind,settings,data,auxiliary,output,gate)
    except (InputError,OSError,ValueError,KeyError) as exc:
        typer.echo(str(exc),err=True)
        raise typer.Exit(2) from exc
    typer.echo(f'{kind}: {verdict}; {output.resolve()}')
    if verdict!='PASS':
        raise typer.Exit(1)


@gates_app.command('co2-drift')
def co2_command(data: Annotated[Path,typer.Option()],pilot: Annotated[Path,typer.Option()],
                config: Path=Path('config/photometry.yaml'),fixture: Path=Path('config/fixture.yaml'),
                output: Path=Path('outputs/co2-drift'),exploratory: bool=False) -> None:
    """Compare between-vessel SD, time drift and reference differences to a pilot signal."""
    _gate_command('co2-drift',data,pilot,config,fixture,output,exploratory)


@gates_app.command('time-color')
def time_color_command(data: Annotated[Path,typer.Option()],blank: Annotated[Path,typer.Option()],
                       config: Path=Path('config/photometry.yaml'),fixture: Path=Path('config/fixture.yaml'),
                       output: Path=Path('outputs/time-color'),exploratory: bool=False) -> None:
    """Propose observed N windows robust to N±5 seconds; human confirmation is required."""
    _gate_command('time-color',data,blank,config,fixture,output,exploratory)


@app.command('report')
def report_command(measurement_dir: Annotated[Path,typer.Option()],
                   calibration_dir: Path|None=None,capture_log: Path|None=None,
                   reference_data: Path|None=None,
                   config: Path=Path('config/photometry.yaml'),fixture: Path=Path('config/fixture.yaml'),
                   output: Path=Path('outputs/results'),exploratory: bool=False,final_eval: bool=False) -> None:
    """Write one row per tube, preserving all QC and withholding blind correspondence."""
    from .result_report import run_result_report
    from .provenance import measurement_gate
    try:
        gate=measurement_gate(config,fixture,exploratory,final_eval)
        table=run_result_report(load_settings(config),measurement_dir,output,calibration_dir,capture_log,gate,reference_data)
    except (InputError,OSError,ValueError,KeyError) as exc:
        typer.echo(str(exc),err=True)
        raise typer.Exit(2) from exc
    typer.echo(f'튜브별 결과·QC·보고서 저장: {output.resolve()}')
    if table.rejected.any():
        raise typer.Exit(1)


@app.command('run')
def run_command(session: Path|None=None, layout: Path|None=None, measurement_dir: Path|None=None,
                calibration_dir: Path|None=None, capture_log: Path|None=None, reference_data: Path|None=None,
                config: Path=Path('config/photometry.yaml'), fixture: Path=Path('config/fixture.yaml'),
                output: Path=Path('outputs/run'), exploratory: bool=False, final_eval: bool=False) -> None:
    """Measure (or reuse measurements), then write complete QC and one row per tube."""
    from .workflow import run_workflow
    from .provenance import measurement_gate
    from .colormodel import validate_model_stage
    try:
        settings=load_settings(config)
        validate_model_stage(settings.values['colormodel'],settings.values['input']['dataset'],measurement=True)
        gate=measurement_gate(config,fixture,exploratory,final_eval)
        table=run_workflow(settings,load_settings(fixture),output,gate,session=session,layout=layout,
                           measurement_dir=measurement_dir,calibration_dir=calibration_dir,
                           capture_log=capture_log,reference_data=reference_data)
    except (InputError,OSError,ValueError,KeyError) as exc:
        typer.echo(str(exc),err=True)
        raise typer.Exit(2) from exc
    typer.echo(f'통합 결과·QC·세션 기각률: {(output/"report").resolve()}')
    if table.rejected.any():
        raise typer.Exit(1)


@app.command('degradation')
def degradation_command(calibration_dir: Annotated[Path,typer.Option()], report_dir: Annotated[Path,typer.Option()],
                        inputs: Annotated[Path,typer.Option()], config: Path=Path('config/photometry.yaml'),
                        fixture: Path=Path('config/fixture.yaml'), output: Path=Path('outputs/degradation'),
                        exploratory: bool=False, final_eval: bool=False) -> None:
    """Propagate existing joint concentration draws and physical input uncertainty to TPA-equivalent release."""
    from .degradation import run_degradation
    from .provenance import measurement_gate
    try:
        gate=measurement_gate(config,fixture,exploratory,final_eval)
        summary=run_degradation(load_settings(config),calibration_dir,report_dir,inputs,output,gate)
    except (InputError,OSError,ValueError,KeyError) as exc:
        typer.echo(str(exc),err=True)
        raise typer.Exit(2) from exc
    typer.echo(f'TPA 등가 방출률 Monte Carlo·구간·분포·QC 저장: {output.resolve()}')
    if summary.status.isin(['rejected','unavailable']).any():
        raise typer.Exit(1)


@app.command('agreement')
def agreement_command(pairs: Annotated[Path,typer.Option()], repeatability: Path|None=None,
                      config: Path=Path('config/photometry.yaml'), fixture: Path=Path('config/fixture.yaml'),
                      output: Path=Path('outputs/agreement'), exploratory: bool=False, final_eval: bool=False) -> None:
    """Paired agreement, operator comparison and optional per-concentration CV_r/CV_R."""
    from .agreement_report import run_agreement
    from .provenance import measurement_gate
    try:
        gate=measurement_gate(config,fixture,exploratory,final_eval)
        _, unavailable=run_agreement(load_settings(config),pairs,output,gate,repeatability)
    except (InputError,OSError,ValueError,KeyError) as exc:
        typer.echo(str(exc),err=True)
        raise typer.Exit(2) from exc
    typer.echo(f'일치도·신뢰구간·재표본 감사·보고서 저장: {output.resolve()}')
    if unavailable:
        raise typer.Exit(1)


@app.command('hplus-equivalent')
def hplus_command(species: Annotated[Path,typer.Option()], config: Path=Path('config/photometry.yaml'),
                  fixture: Path=Path('config/fixture.yaml'), output: Path=Path('outputs/hplus-equivalent'),
                  exploratory: bool=False, final_eval: bool=False) -> None:
    """Convert explicit TPA/MHET/BHET molar concentrations or joint draws to acid equivalents."""
    from .agreement_report import run_equivalents
    from .provenance import measurement_gate
    try:
        gate=measurement_gate(config,fixture,exploratory,final_eval)
        table=run_equivalents(load_settings(config),species,output,gate)
    except (InputError,OSError,ValueError,KeyError) as exc:
        typer.echo(str(exc),err=True)
        raise typer.Exit(2) from exc
    typer.echo(f'H+·TPA 등가 변환·원 상태 저장: {output.resolve()}')
    if not table.status.eq('quantified').all():
        raise typer.Exit(1)


@app.command('unblind')
def unblind_command(report_dir: Annotated[Path,typer.Option()],mapping: Annotated[Path,typer.Option()],
                    output: Path=Path('outputs/unblinded')) -> None:
    """Merge a separate blind correspondence file only after concentration report completion."""
    from .result_report import unblind_report
    try:
        unblind_report(report_dir,mapping,output)
    except (InputError,OSError,ValueError,KeyError) as exc:
        typer.echo(str(exc),err=True)
        raise typer.Exit(2) from exc
    typer.echo(f'별도 맹검 해제 결과: {output.resolve()}')


if __name__ == "__main__":
    app()
