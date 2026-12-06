"""Input-package preparation checks: synthetic demo, mixing refusal, drafts and isolation.

No analysis is queued here; the full photo→calibration path is exercised separately.
"""
import hashlib
import io
import json
from pathlib import Path
import zipfile

import pytest

pytest.importorskip('fastapi')
from fastapi.testclient import TestClient
from colorimetry.config import InputError
from colorimetry.web_demo import create_demo
from colorimetry.web_prepare import inspect_upload, session_targets
from colorimetry.web_server import create_app

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT/'inputs/real_capture'
TOKEN = 'prepare-test-secret-'+'x'*40
HEADERS = {'authorization': 'Bearer '+TOKEN, 'x-petcolor-owner': 'researcher-1'}
OTHER = {**HEADERS, 'x-petcolor-owner': 'researcher-2'}
FOREIGN = b'\xff\xd8\xff\xe0 external scan bytes, not a provided synthetic image'


@pytest.fixture(scope='module')
def service(tmp_path_factory):
    root = tmp_path_factory.mktemp('web')
    inventory = create_demo(root/'demo')
    photos = [(i['name'], (root/'demo'/i['name']).read_bytes()) for i in inventory['images']]
    return root, photos


@pytest.fixture
def client(service):
    root, _ = service
    with TestClient(create_app(root, TOKEN, real_capture=TEMPLATE)) as test_client:
        yield test_client


def snapshot(root):
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in root.rglob('*') if p.is_file()}


def inspect(client, bundle, photos=(), headers=HEADERS, **fields):
    files = [('bundle', ('bundle.zip', bundle, 'application/zip'))]
    files += [('photos', (name, data, 'image/jpeg')) for name, data in photos]
    data = {'dataset': 'timeseries', 'phase': 'analysis', **fields}
    return client.post('/api/prepare', headers=headers, data=data, files=files)


def codes(report):
    return {issue['code'] for issue in report['issues']}


def example(client, name):
    response = client.get('/api/prepare/examples/'+name, headers=HEADERS)
    assert response.status_code == 200
    return response.content


def test_synthetic_demo_is_ready_with_linked_rows_and_unchanged_photos(client, service):
    root, photos = service
    report = inspect(client, (root/'demo/demo_bundle.zip').read_bytes(), photos).json()
    assert report['status'] == 'ready' and report['runnable'] and report['synthetic']
    assert report['access'] == 'SYNTHETIC' and report['counts']['error'] == 0
    assert {p['status'] for p in report['photos']} == {'matched'}
    assert len(report['links']) == 20  # 5 photos × 4 fixture slots
    samples = {row['sample_id'] for row in report['links'] if row['role'] == 'sample'}
    assert samples == {'SYNTH_A', 'SYNTH_B'}
    assert all(row['repositioning'] == 'ok' for row in report['links'] if row['role'] == 'sample')
    assert list((root/'prepare_tmp').iterdir()) == []  # Scratch inspection folder removed.


@pytest.mark.parametrize('name', ['Scan_20261010_192644.jpg', '20261015_S01_F001_1.jpg'])
def test_real_photo_with_demo_zip_is_blocked_even_when_renamed(client, service, name):
    root, _ = service
    bundle = (root/'demo/demo_bundle.zip').read_bytes()
    report = inspect(client, bundle, [(name, FOREIGN)]).json()
    assert report['status'] == 'blocked' and not report['draft_savable'] and not report['runnable']
    assert 'SYNTHETIC_PACKAGE_FOREIGN_PHOTO' in codes(report)
    assert inspect(client, bundle, [(name, FOREIGN)], save='1').status_code == 409
    assert list((root/'drafts').iterdir()) == []
    # The analysis endpoint applies the same refusal; no job folder survives.
    response = client.post('/api/jobs', headers=HEADERS, data={'mode': 'upload'},
                           files=[('bundle', ('demo_bundle.zip', bundle, 'application/zip')),
                                  ('photos', (name, FOREIGN, 'image/jpeg'))])
    assert response.status_code == 400
    assert list((root/'jobs').iterdir()) == []


def test_demo_photo_in_real_package_is_blocked(client, service):
    _, photos = service
    report = inspect(client, example(client, 'real_template'), photos[:1]).json()
    assert report['status'] == 'blocked' and 'DEMO_PHOTO_IN_REAL_PACKAGE' in codes(report)


@pytest.mark.parametrize('name,expected', [
    ('demo_missing', {('tube_layout.csv', 'SLOT_COVERAGE', None), ('repositioning.csv', 'REPOSITION_MISSING', None),
                      ('blank.csv', 'BLANK_COUNT', None)}),
    ('demo_duplicate', {('tube_layout.csv', 'ID_DUPLICATE', 2), ('tube_layout.csv', 'ID_DUPLICATE', 3),
                        ('cc_observations.csv', 'ID_DUPLICATE', 3)}),
    ('demo_mismatch', {('tube_layout.csv', 'SESSION_LINK', 4), ('tube_layout.csv', 'FILENAME_LINK', 4),
                       ('bundle.json', 'MATRIX_UNKNOWN', None), ('cc_observations.csv', 'FOREIGN_KEY', 2),
                       ('repositioning.csv', 'REPOSITION_MISSING', None)}),
])
def test_error_examples_report_file_row_and_cannot_run(client, service, name, expected):
    root, photos = service
    bundle = example(client, name)
    report = inspect(client, bundle, photos).json()
    assert report['status'] == 'needs_input' and report['draft_savable'] and not report['runnable']
    found = {(i['file'], i['code'], i['row']) for i in report['issues'] if i['severity'] == 'error'}
    assert expected <= found
    assert 'EXAMPLE_PACKAGE' in codes(report)
    response = client.post('/api/jobs', headers=HEADERS, data={'mode': 'upload'},
                           files=[('bundle', ('x.zip', bundle, 'application/zip'))])
    assert response.status_code == 400 and '오류 예제' in response.json()['detail']
    assert list((root/'jobs').iterdir()) == []


def test_empty_real_template_is_savable_draft_but_never_runnable_or_filled(client, service):
    root, _ = service
    before = snapshot(TEMPLATE)
    bundle = example(client, 'real_template')
    for phase in ('capture', 'analysis'):
        report = inspect(client, bundle, phase=phase).json()
        assert report['status'] == 'needs_input' and report['draft_savable'] and not report['runnable']
        assert report['synthetic'] is False and report['categories'] == {'missing': report['counts']['error']}
        assert report['access'] is None  # The freeze gate is not reached, let alone relaxed.
    capture = inspect(client, bundle, phase='capture').json()
    analysis = inspect(client, bundle, phase='analysis').json()
    pending = lambda r: {(i['file'], i['severity']) for i in r['issues'] if i['code'] == 'ROWS_MISSING'}
    assert ('calibration/blank.csv', 'deferred') in pending(capture)
    assert ('calibration/blank.csv', 'error') in pending(analysis)
    saved = inspect(client, bundle, save='1').json()
    draft = saved['draft_id']
    assert [d['draft_id'] for d in client.get('/api/prepare/drafts', headers=HEADERS).json()] == [draft]
    assert client.get(f'/api/prepare/drafts/{draft}/bundle', headers=HEADERS).content == bundle
    record = client.get(f'/api/prepare/drafts/{draft}', headers=HEADERS).json()
    assert 'owner' not in record and record['report']['status'] == 'needs_input'
    # Another visitor can neither list nor read nor download it.
    assert client.get('/api/prepare/drafts', headers=OTHER).json() == []
    assert client.get(f'/api/prepare/drafts/{draft}', headers=OTHER).status_code == 404
    assert client.get(f'/api/prepare/drafts/{draft}/bundle', headers=OTHER).status_code == 404
    assert client.get('/api/prepare/drafts/not-a-draft', headers=HEADERS).status_code == 404
    assert snapshot(TEMPLATE) == before


def test_photo_duplicates_and_unknown_names_are_reported(client, service):
    root, photos = service
    bundle = (root/'demo/demo_bundle.zip').read_bytes()
    report = inspect(client, bundle, [photos[0], photos[0]]).json()
    assert 'PHOTO_DUPLICATE' in codes(report)
    report = inspect(client, example(client, 'real_template'), [('a.jpg', FOREIGN), ('b.jpg', FOREIGN)]).json()
    assert {'PHOTO_CONTENT_DUPLICATE', 'PHOTO_NOT_IN_SESSION'} <= codes(report)


@pytest.mark.parametrize('name', ['../escape.csv', 'private/blind_map.csv', 'run.py'])
def test_unsafe_archives_are_blocked_before_any_check(client, service, name):
    root, _ = service
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, 'w') as archive:
        archive.writestr('bundle.json', '{}')
        archive.writestr(name, 'x')
    report = inspect(client, buffer.getvalue()).json()
    assert report['status'] == 'blocked' and codes(report) == {'ZIP_REJECTED'}
    assert list((root/'prepare_tmp').iterdir()) == []


def test_requests_need_service_auth_owner_and_valid_options(client, service):
    root, _ = service
    bundle = (root/'demo/demo_bundle.zip').read_bytes()
    assert inspect(client, bundle, headers={'authorization': 'Bearer '+TOKEN}).status_code == 401
    assert client.get('/api/prepare/examples', headers={}).status_code == 401
    assert inspect(client, bundle, dataset='cc').status_code == 400
    assert inspect(client, bundle, phase='final').status_code == 400
    assert client.post('/api/prepare', headers=HEADERS, data={'phase': 'analysis'}).status_code == 400
    assert client.get('/api/prepare/examples/../../secret', headers=HEADERS).status_code == 404


def test_freeze_gate_failure_is_reported_not_relaxed(service, tmp_path, monkeypatch):
    root, photos = service
    calls = []

    def refuse(config, fixture, exploratory=False, final_eval=False):
        calls.append((exploratory, final_eval))
        raise InputError('동결 검사가 통과하지 못했습니다: TEST')
    monkeypatch.setattr('colorimetry.provenance.measurement_gate', refuse)
    report = inspect_upload(tmp_path/'work', (root/'demo/demo_bundle.zip').read_bytes(), photos)
    assert calls == [(False, False)]
    assert report['status'] == 'needs_input' and not report['runnable'] and 'ACCESS_GATE' in codes(report)


def test_session_targets_allow_separate_photos_but_stay_inside_package(tmp_path):
    session = tmp_path/'sessions/s.yaml'
    session.parent.mkdir()
    targets = session_targets(tmp_path, session, ['../raw/20261015_S01_F001_1.jpg'])
    assert targets['20261015_S01_F001_1.jpg'] == (tmp_path/'raw/20261015_S01_F001_1.jpg').resolve()
    with pytest.raises(InputError):
        session_targets(tmp_path, session, ['../../outside.jpg'])
    with pytest.raises(InputError):
        session_targets(tmp_path, session, ['a/x.jpg', 'b/x.jpg'])
