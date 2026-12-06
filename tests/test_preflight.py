"""Public-metadata preflight checks; no image decoding, fitting, unblinding or writes."""
import csv
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import shutil

import pytest
from typer.testing import CliRunner
import yaml

from colorimetry.cli import app
from colorimetry.preflight import check_inputs

ROOT = Path(__file__).resolve().parents[1]


def write_yaml(path, value):
    path.write_text(yaml.safe_dump(value, allow_unicode=True, sort_keys=False), encoding='utf-8')


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        columns = next(csv.reader(stream))
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, columns)
        writer.writeheader()
        writer.writerows({key: row.get(key, '') for key in columns} for row in rows)


def snapshot(root):
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in root.rglob('*') if p.is_file()}


@pytest.fixture
def ready(tmp_path):
    """A complete controlled metadata fixture; original images are deliberately unreadable."""
    base = tmp_path/'inputs'
    shutil.copytree(ROOT/'inputs/real_capture', base)
    original = yaml.safe_load((ROOT/'config/fixture.yaml').read_text(encoding='utf-8'))
    original['synthetic_geometry'] = False
    write_yaml(base/'config/fixture_real.yaml', original)
    reference = [dict(patch_id=i, X=.2, Y=.2, Z=.2, neutral='true' if i < 6 else 'false',
                      source='controlled test data', edition='test', white_point='D50', observer='2deg',
                      synthetic='false') for i in range(24)]
    write_csv(base/'reference/colorchecker.csv', reference)
    for file in (base/'config').glob('photometry_*.yaml'):
        conf = yaml.safe_load(file.read_text(encoding='utf-8'))
        conf['acquisition'] = dict(phone='TestPhone', app='TestApp', app_version='test', iso=100,
                                   shutter='1/100', focus='manual', white_balance='manual', exposure_mode='manual',
                                   N_sec=30, lighting='fixed test light', fixture='test fixture',
                                   chart='test chart', indicator='test indicator')
        conf['illumination']['separate_chart_frontlight'] = True
        conf['chart'].update(product='test 24', patch_cv_flag=.1)
        conf['linearize']['tonecurve_resid_max'] = .1
        conf['capture_log'].update(label_year=2026, experiment_codes={'TEST':'test protocol'},
                                   condition_codes={'STD':'standard', 'BL':'blank', 'A':'sample'})
        conf['matrix'].update(storage_buffer_frac_pct=1, indicator='test indicator', quench_dmso_pct=0)
        conf['matrix']['descriptors'] = {'matrix_01': dict(storage_buffer_frac_pct=1, dmso_pct=0,
            ethanol_pct=0, indicator_composition='test indicator', indicator_volume_uL=10,
            dilution_factor=1, reaction_buffer_type='TAPS', reaction_buffer_pH=7.4, filtered=False)}
        conf['calibration'].update(standard_matrix_id='matrix_01', concentration_unit='uM TPA equivalent')
        conf['degradation']['concentration_to_umol_per_l'] = 1
        for key in ('reference_metric', 'control_de00_max', 'burst_sd_max', 'horizontal_asymmetry_max', 'rotation_de00_max'):
            conf['qc'][key] = 'u dimensionless' if key == 'reference_metric' else .1
        write_yaml(file, conf)

    levels = [{'concentration_id': f'{i:02}', 'nominal': i} for i in range(6)]
    write_csv(base/'calibration/concentrations.csv', levels)

    def session(name, tubes):
        rows, images = [], []
        dataset = {'cc':'Colorimetric-CC', 'timeseries':'timeseries'}[name]
        for batch in range(0, len(tubes), 4):
            frame = f'F{batch//4+1:03}'
            for shot in range(1, 6):
                image = f'../raw/{name}/20261019_S01_{frame}_{shot}.jpg'
                images.append(image)
                (base/'sessions'/image).write_bytes(b'Not decoded by preflight')
                for slot, (sample, role, concentration) in enumerate(tubes[batch:batch+4], 1):
                    rows.append(dict(image=image, slot=slot, session_id='S01', frame_id=frame,
                        sample_id=sample, container_id='tube-'+sample, role=role,
                        label='20261019-TEST-A-0-1', burst_id='0001', direction='0', treatment_group='public',
                        mass_before_g=10, mass_after_g=9.9, enzyme_added_at='' if role in ('standard','blank','control_neg') else '2026-10-19T09:00:00+09:00',
                        buffer_added_at='2026-10-19T09:00:00+09:00', incubator_position='rack A',
                        aliquot_at='2026-10-19T09:00:00+09:00', indicator_added_at='2026-10-19T09:01:00+09:00',
                        captured_at=f'2026-10-19T09:01:{29+shot:02}+09:00', sample_temperature_c='',
                        room_temperature_c=23, operator='test operator', tube_lot='test lot', notes='',
                        matrix_id='matrix_01', dataset=dataset, synthetic='false'))
        write_yaml(base/f'sessions/{name}.yaml', dict(session_id='S01', synthetic=False,
                   input_format='jpeg_heif', jpeg_response_locked=False, images=images, dark=[], flat=[]))
        write_csv(base/f'logs/{name}.csv', rows)
        return rows

    tubes = [(f'std-{i:02}-{j}', 'standard', f'{i:02}') for i in range(6) for j in range(2)]
    tubes += [(f'blank-{i:02}', 'blank', None) for i in range(20)]
    logs = session('cc', tubes)
    first = {row['sample_id']: row for row in reversed(logs)}
    features = dict(u=.18, v=.45, L_star=50, a_star=0, b_star=1,
                    deltaA_rgb_R=.1, deltaA_rgb_G=.2, deltaA_rgb_B=.3,
                    deltaA_xyz_X=.1, deltaA_xyz_Y=.2, deltaA_xyz_Z=.3)
    cc, blank, mapping = [], [], []
    for sample, role, concentration in tubes:
        source = first[sample]
        meta = {key:source[key] for key in ('frame_id','session_id','matrix_id','dataset','synthetic')}
        if role == 'standard':
            mapping.append(dict(sample_id=sample, concentration_id=concentration))
            cc.append(dict(observation_id=sample, concentration_id=concentration, buffer_type='TAPS',
                           pH=7.4, qc_status='pass', **meta, **features))
        else:
            blank.append(dict(blank_id=sample, qc_status='pass', **meta, **features))
    write_csv(base/'calibration/cc_map.csv', mapping)
    write_csv(base/'calibration/cc_observations.csv', cc)
    write_csv(base/'calibration/blank.csv', blank)
    logs = session('timeseries', [('0001','sample',None), ('0002','sample',None),
                                 ('neg','control_neg',None), ('heat','control_heat',None)])
    samples = []
    for row in logs[:2]:
        samples.append(dict(sample_id=row['sample_id'], **{k:row[k] for k in ('frame_id','session_id','matrix_id','dataset','synthetic')},
                            **features, reposition_n=20, reposition_sd_source='independent_repositioning',
                            u_reposition_sd=.001, v_reposition_sd=.001, qc_status='pass'))
    write_csv(base/'calibration/samples_timeseries.csv', samples)
    write_csv(base/'analysis/degradation_timeseries.csv', [dict(sample_id=row['sample_id'],
        reaction_volume_ml=2, reaction_volume_ml_sd=0, additional_dilution_factor=1,
        additional_dilution_factor_sd=0, initial_tpa_equivalent_umol=1,
        initial_tpa_equivalent_umol_sd=0) for row in samples])
    return base


def codes(report):
    return {v['code'] for v in report['issues']}


def test_original_empty_templates_report_all_files_without_mutation(tmp_path):
    base = tmp_path/'blank'
    shutil.copytree(ROOT/'inputs/real_capture', base)
    before = snapshot(base)
    report = check_inputs(base)
    assert report['status'] == 'needs_input'
    assert {'YAML_UNFINISHED','GEOMETRY_UNFINISHED','ROWS_MISSING','SESSION_UNFINISHED'} <= codes(report)
    assert any(v['field'] == 'acquisition.iso' and v['file'].endswith('photometry_cc.yaml') for v in report['issues'])
    assert before == snapshot(base)
    assert not any('private' in name for name in report['checked_files'])


def test_filled_capture_plan_allows_future_measurements_and_missing_images(ready):
    for path in (ready/'raw/cc').glob('*.jpg'):
        path.unlink()
    rows = read_csv(ready/'logs/cc.csv')
    for row in rows:
        for key in ('captured_at','aliquot_at','room_temperature_c','mass_after_g'):
            row[key] = ''
    write_csv(ready/'logs/cc.csv', rows)
    report = check_inputs(ready, 'cc', 'capture')
    assert report['counts']['error'] == 0, report['issues']
    assert {'IMAGE_MISSING','AFTER_CAPTURE'} <= codes(report)
    assert report['counts']['warning'] > 0


def test_filled_analysis_is_readonly_and_preserves_numeric_string_ids(ready):
    before = snapshot(ready)
    report = check_inputs(ready, 'timeseries', 'analysis')
    assert report['counts']['error'] == 0, report['issues']
    assert 'FOREIGN_KEY' not in codes(report) and 'SAMPLE_LINK' not in codes(report)
    assert before == snapshot(ready)


@pytest.mark.parametrize('phase,severity', [('capture','warning'), ('analysis','error')])
def test_image_existence_depends_on_phase(ready, phase, severity):
    next((ready/'raw/cc').glob('*.jpg')).unlink()
    issues = check_inputs(ready, 'cc', phase)['issues']
    assert any(v['code'] == 'IMAGE_MISSING' and v['severity'] == severity for v in issues)


def test_wrong_relative_directory_is_not_a_future_image_warning(ready):
    path = ready/'sessions/cc.yaml'
    conf = yaml.safe_load(path.read_text(encoding='utf-8'))
    conf['images'][0] = '../wrong_folder/no.jpg'
    write_yaml(path, conf)
    assert {'PATH_PARENT_MISSING','IMAGE_LINK','SLOT_COVERAGE'} <= codes(check_inputs(ready, 'cc'))


@pytest.mark.parametrize('file,column,value,expected', [
    ('calibration/cc_map.csv','concentration_id','does-not-exist','FOREIGN_KEY'),
    ('calibration/cc_map.csv','sample_id','wrong-tube','STANDARD_LINK'),
    ('calibration/samples_timeseries.csv','sample_id','1','SAMPLE_LINK'),
    ('calibration/samples_timeseries.csv','matrix_id','unknown','MATRIX_UNKNOWN'),
    ('calibration/cc_observations.csv','session_id','S99','FRAME_LINK'),
    ('analysis/degradation_timeseries.csv','reference_sample_id','unfitted','REFERENCE_LINK'),
    ('analysis/degradation_timeseries.csv','sample_id','missing','FOREIGN_KEY'),
    ('calibration/cc_observations.csv','dataset','Validation','DATASET_MISMATCH'),
    ('calibration/blank.csv','synthetic','true','SYNTHETIC_INPUT'),
    ('calibration/samples_timeseries.csv','u_reposition_sd','NaN','NUMBER_INVALID'),
    ('calibration/samples_timeseries.csv','reposition_sd_source','burst_sd','REPOSITION_INVALID'),
    ('analysis/degradation_timeseries.csv','reaction_volume_ml','0','PHYSICAL_INPUT'),
])
def test_known_broken_connections_and_measurements(ready, file, column, value, expected):
    path = ready/file
    rows = read_csv(path)
    rows[0][column] = value
    write_csv(path, rows)
    report = check_inputs(ready, 'timeseries', 'analysis')
    assert expected in codes(report)
    assert any(v['file'] == file and v['row'] == 2 for v in report['issues'] if v['code'] == expected) or expected in ('STANDARD_LINK','SAMPLE_LINK')


def test_duplicate_rows_and_columns_not_silently_mangled(ready):
    path = ready/'calibration/concentrations.csv'
    rows = read_csv(path)
    rows.append(deepcopy(rows[0]))
    write_csv(path, rows)
    assert 'ID_DUPLICATE' in codes(check_inputs(ready, 'cc'))
    path.write_text('concentration_id,nominal,nominal\n00,0,0\n', encoding='utf-8')
    assert 'CSV_HEADER' in codes(check_inputs(ready, 'cc'))


@pytest.mark.parametrize('text,expected', [('a,b\n1,2,3\n','CSV_WIDTH'), ('"bad\n','CSV_INVALID')])
def test_malformed_csv_is_a_reported_issue(ready, text, expected):
    (ready/'calibration/cc_map.csv').write_text(text, encoding='utf-8')
    assert expected in codes(check_inputs(ready, 'cc'))


@pytest.mark.parametrize('mutate,expected', [
    ('yaml_syntax','YAML_INVALID'), ('config_section','CONFIG_SECTION'),
    ('deleted_iso','KEY_MISSING'), ('geometry','GEOMETRY_INVALID'),
    ('missing_reference','FILE_MISSING'), ('private_reference','PRIVATE_INPUT')])
def test_yaml_missing_keys_geometry_and_reference_path(ready, mutate, expected):
    path = ready/'config/photometry_cc.yaml'
    data = yaml.safe_load(path.read_text(encoding='utf-8'))
    if mutate == 'yaml_syntax':
        path.write_text('input: [\n', encoding='utf-8')
    elif mutate == 'geometry':
        file = ready/'config/fixture_real.yaml'
        geometry = yaml.safe_load(file.read_text(encoding='utf-8'))
        geometry['slots'][0]['window'] = [10,10,1,1]
        write_yaml(file, geometry)
    else:
        if mutate == 'config_section':
            data['matrix'] = []
        elif mutate == 'deleted_iso':
            del data['acquisition']['iso']
        elif mutate == 'missing_reference':
            data['chart']['reference_csv'] = '../new/no.csv'
        else:
            data['chart']['reference_csv'] = '../private/blind_map.template.csv'
        write_yaml(path, data)
    report = check_inputs(ready, 'cc')
    assert expected in codes(report)
    assert not (ready/'new').exists()


def test_optional_blank_cells_and_false_zero_are_not_unfinished(ready):
    report = check_inputs(ready, 'timeseries', 'analysis')
    assert report['counts']['error'] == 0
    assert not any(v['field'] in ('reference_sample_id','reaction_volume_ml_group','notes',
                                  'enzyme_added_at','sample_temperature_c') and v['code'] == 'VALUE_MISSING'
                   for v in report['issues'])


def test_never_reads_images_or_private_truth(ready, monkeypatch):
    original = Path.open
    def guarded(path, *args, **kwargs):
        if path.resolve().is_relative_to(ready/'private') or path.suffix.lower() == '.jpg':
            raise AssertionError('Preflight must not read pixels or truth')
        return original(path, *args, **kwargs)
    monkeypatch.setattr(Path, 'open', guarded)
    assert check_inputs(ready, 'timeseries', 'analysis')['counts']['error'] == 0


def test_csv_truth_column_is_rejected_without_echoing_values(ready):
    path = ready/'calibration/cc_map.csv'
    text = path.read_text(encoding='utf-8').splitlines()
    path.write_text(text[0]+',true_concentration\n'+'\n'.join(v+',secret-value' for v in text[1:])+'\n', encoding='utf-8')
    report = check_inputs(ready, 'cc')
    assert 'BLIND_TRUTH' in codes(report)
    assert 'secret-value' not in json.dumps(report)


def test_extra_session_or_log_is_not_ignored(ready):
    shutil.copyfile(ready/'logs/cc.csv', ready/'logs/cc_extra.csv')
    report = check_inputs(ready, 'cc')
    assert any(v['file'] == 'sessions/cc_extra.yaml' and v['code'] == 'FILE_MISSING' for v in report['issues'])


def test_unused_plate_coordinates_are_deferred_but_enabled_plate_is_required(ready):
    path = ready/'config/fixture_real.yaml'
    data = yaml.safe_load(path.read_text(encoding='utf-8'))
    data['plate']['rows'] = 'TBD'
    data['plate']['origin_center'] = ['TBD', 'TBD']
    write_yaml(path, data)
    report = check_inputs(ready, 'cc')
    assert report['counts']['error'] == 0, report['issues']
    assert all(v['severity'] == 'deferred' for v in report['issues'] if v['field'].startswith('plate.'))
    path = ready/'config/photometry_cc.yaml'
    conf = yaml.safe_load(path.read_text(encoding='utf-8'))
    conf['calibration']['buffer_correction']['enabled'] = True
    write_yaml(path, conf)
    report = check_inputs(ready, 'cc')
    assert any(v['field'].startswith('plate.') and v['severity'] == 'error' for v in report['issues'])


def test_recipe_difference_is_found_even_when_optional_profile_rgb_is_empty(ready):
    path = ready/'config/photometry_timeseries.yaml'
    conf = yaml.safe_load(path.read_text(encoding='utf-8'))
    conf['tubes']['width_fraction'] = .4
    write_yaml(path, conf)
    report = check_inputs(ready, 'timeseries', 'analysis')
    assert any(v['code'] == 'RECIPE_MISMATCH' and v['field'] == 'tubes.width_fraction' for v in report['issues'])


@pytest.mark.parametrize('bad_value', [[], None, {'bad':'value'}])
def test_invalid_calibration_shapes_are_reported_not_crashes(ready, bad_value):
    path = ready/'config/photometry_cc.yaml'
    conf = yaml.safe_load(path.read_text(encoding='utf-8'))
    conf['calibration']['x_basis'] = bad_value
    write_yaml(path, conf)
    assert 'CONFIG_SECTION' in codes(check_inputs(ready, 'cc'))


def test_covariance_column_requires_actual_numeric_values(ready):
    path = ready/'calibration/samples_timeseries.csv'
    lines = path.read_text(encoding='utf-8').splitlines()
    path.write_text(lines[0]+',reposition_cov__u__v\n'+'\n'.join(row+',' for row in lines[1:])+'\n', encoding='utf-8')
    assert 'REPOSITION_COVARIANCE' in codes(check_inputs(ready, 'timeseries', 'analysis'))


@pytest.mark.parametrize('change', ['no_zero', 'too_few'])
def test_concentration_plan_is_checked_before_capture(ready, change):
    path = ready/'calibration/concentrations.csv'
    rows = read_csv(path)
    if change == 'no_zero':
        rows[0]['nominal'] = '10'
    else:
        rows = rows[:3]
    write_csv(path, rows)
    assert 'LEVELS_INVALID' in codes(check_inputs(ready, 'cc', 'capture'))


def test_m3_is_not_ready_with_a_24_patch_chart(ready):
    path = ready/'config/photometry_cc.yaml'
    conf = yaml.safe_load(path.read_text(encoding='utf-8'))
    conf['colormodel']['model'] = 'M3'
    write_yaml(path, conf)
    assert 'M3_PATCH_COUNT' in codes(check_inputs(ready, 'cc'))


def test_multiline_csv_reports_physical_line_of_later_missing_cell(ready):
    path = ready/'logs/cc.csv'
    rows = read_csv(path)
    rows[0]['notes'] = 'line 1\nline 2'
    rows[1]['operator'] = ''
    write_csv(path, rows)
    report = check_inputs(ready, 'cc')
    assert any(v['code'] == 'VALUE_MISSING' and v['field'] == 'operator' and v['row'] == 4 for v in report['issues'])


def test_cli_status_text_json_and_bad_arguments(ready):
    runner = CliRunner()
    good = runner.invoke(app, ['check-inputs','--root',str(ready),'--dataset','cc'])
    assert good.exit_code == 0, good.output
    empty = runner.invoke(app, ['check-inputs','--root',str(ROOT/'inputs/real_capture'),'--dataset','cc','--format','json'])
    assert empty.exit_code == 1
    result = json.loads(empty.output)
    assert result['status'] == 'needs_input' and result['counts']['error'] > 0
    assert any(v['file'] == 'config/photometry_cc.yaml' for v in result['issues'])
    assert runner.invoke(app, ['check-inputs','--dataset','unknown']).exit_code == 2
    assert runner.invoke(app, ['check-inputs','--phase','unknown']).exit_code == 2
    assert runner.invoke(app, ['check-inputs','--format','unknown']).exit_code == 2
    assert runner.invoke(app, ['check-inputs','--root',str(ready/'absent')]).exit_code == 2
