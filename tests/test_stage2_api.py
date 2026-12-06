"""Stage-two web routes: owner isolation, mapping confirmation, limits and a full synthetic run.

All photographs here are generated in memory (SYNTHETIC test frames: a dark-bordered
24-patch chart and two coloured windows).  No real capture is used or committed.
"""
import hashlib
import io
import json
import time
import zipfile

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from colorimetry.web_server import create_app

TOKEN = 'local-test-' + 'x' * 40
A = {'authorization': 'Bearer ' + TOKEN, 'x-petcolor-owner': 'owner-a'}
B = {**A, 'x-petcolor-owner': 'owner-b'}
ORDER = '촬영 순서,코드,실험,처리군\n1,S2-NE-1,A 응답곡선,NE\n2,S2-L1-1,A 응답곡선,L1\n3,S2-NE-2,A 응답곡선,NE\n4,S2-L1-2,A 응답곡선,L1\n'
HPLC = 'hplc_id,tpa_uM,mhet_uM,bhet_uM\nNE-1,0,0,0\nL1-1,10,5,1\nNE-2,0,1,0\nL1-2,12,4,0\n'
NAMES = ['p0.jpg', 'p1.jpg', 'p2.jpg']


def synthetic_frame(left, right, shift=0):
    image = Image.new('RGB', (900, 700), (226, 224, 218))
    draw = ImageDraw.Draw(image)
    x0, y0 = 150 + shift, 60
    draw.rectangle([x0, y0, x0 + 600, y0 + 400], fill=(25, 25, 25))
    rng = np.random.default_rng(7)
    colors = [tuple(int(v) for v in rng.integers(50, 215, 3)) for _ in range(18)]
    colors += [(g, g, g) for g in (215, 180, 145, 110, 80, 50)]
    for k, color in enumerate(colors):
        row, col = divmod(k, 6)
        cx, cy = x0 + (.10 + col * .16) * 600, y0 + (.14 + row * .225) * 400
        draw.rectangle([cx - 28, cy - 30, cx + 28, cy + 30], fill=color)
    draw.rectangle([300 + shift, 500, 330 + shift, 550], fill=left)
    draw.rectangle([570 + shift, 500, 600 + shift, 550], fill=right)
    out = io.BytesIO()
    image.save(out, 'JPEG', quality=95)
    return out.getvalue()


NE, L1 = (172, 166, 44), (138, 168, 64)
PHOTOS = {'d1': [synthetic_frame(NE, NE), synthetic_frame(NE, L1), synthetic_frame((170, 165, 46), (136, 166, 66))],
          'd2': [synthetic_frame(NE, NE, 6), synthetic_frame(NE, L1, 6), synthetic_frame((171, 165, 45), (137, 167, 65), 6)]}


def stage1_job(root, owner, *, job='a' * 32, state='completed', basis='relative_photo', metric='b_star'):
    """A SYNTHETIC completed stage-one job folder with just the files stage two reads."""
    folder = root/'jobs'/job
    output = folder/'output'
    output.mkdir(parents=True)
    (output/'measurements.csv').write_text(
        'device_id,role,nominal_uM,available,qc_pass,no_hcl_control,b_star\n'
        'd1,blank,0,True,True,True,50\nd2,blank,0,True,True,True,50\n', encoding='utf-8')
    (output/'curves.json').write_text(json.dumps({'d1': {'status': 'unavailable'}, 'd2': {'status': 'unavailable'}}))
    (output/'reference_target.json').write_text(json.dumps(dict(basis=basis, target_xyz_d50=[[0.2, 0.2, 0.2]] * 24)))
    (output/'stage1.used.json').write_text(json.dumps(dict(
        synthetic_test_fixture=True, metric=metric, reference_device='d1', delta_e_limit=5.,
        devices=[dict(id='d1', name='Synthetic A'), dict(id='d2', name='Synthetic B')])), encoding='utf-8')
    artifacts = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in output.iterdir()}
    (output/'completion.json').write_text(json.dumps(dict(complete=True, artifacts=artifacts)))
    (folder/'status.json').write_text(json.dumps(dict(
        job_id=job, owner=hashlib.sha256(owner.encode()).hexdigest(), mode='stage1', state=state,
        created_at=time.time(), result=dict(frame_count=2, sample_count=2))), encoding='utf-8')
    return job


def plan(stage1, **change):
    value = dict(stage1_job_id=stage1, target_mode='session_reference', metric='b_star',
                 first_assigned_photo_index=1, controls={'L1': 'NE', 'NE': 'NE'}, photo_mapping_confirmed=True,
                 devices=[dict(id='d1', photos=NAMES), dict(id='d2', photos=NAMES)])
    value.update(change)
    return value


def form(value, order=ORDER, hplc=HPLC, photo_map=None):
    files = {'order': ('order.csv', order.encode('utf-8-sig'), 'text/csv')}
    if hplc:
        files['hplc'] = ('hplc.csv', hplc.encode(), 'text/csv')
    if photo_map:
        files['photo_map'] = ('map.csv', photo_map.encode(), 'text/csv')
    return dict(data={'plan': json.dumps(value)}, files=files)


def test_preview_returns_engine_mapping_and_create_requires_confirmation(tmp_path):
    stage1 = stage1_job(tmp_path, 'owner-a')
    with TestClient(create_app(tmp_path, TOKEN)) as client:
        r = client.post('/api/stage2/preview', headers=A, **form(plan(stage1, photo_mapping_confirmed=False)))
        assert r.status_code == 200, r.text
        preview = r.json()
        frames = preview['devices'][0]['frames']
        assert frames[0]['assigned'] is False and preview['devices'][0]['unassigned'] == [0]
        assert frames[1]['left']['code'] == 'S2-NE-1' and frames[1]['right']['code'] == 'S2-L1-1'
        assert frames[2]['left']['code'] == 'S2-NE-2' and frames[2]['right']['code'] == 'S2-L1-2'
        assert preview['hplc']['matched'] == {'S2-NE-1': 'NE-1', 'S2-L1-1': 'L1-1', 'S2-NE-2': 'NE-2', 'S2-L1-2': 'L1-2'}
        assert any('µM' in n for n in preview['notices'])
        assert not list((tmp_path/'jobs').glob('*/input'))  # preview stores nothing
        refused = client.post('/api/stage2/jobs', headers=A, **form(plan(stage1, photo_mapping_confirmed=False)))
        assert refused.status_code == 400 and '확인' in refused.json()['detail']
        assert [r['job_id'] for r in client.get('/api/stage2/references', headers=A).json()] == [stage1]
        assert client.get('/api/stage2/references', headers=B).json() == []
        # An explicit photo map is applied verbatim by the engine reader; a missing code is refused.
        explicit = 'photo_index,left_code,right_code\n0,S2-NE-1,S2-L1-1\n2,S2-NE-2,S2-L1-2\n'
        r = client.post('/api/stage2/preview', headers=A, **form(plan(stage1), photo_map=explicit))
        assert r.status_code == 200 and r.json()['devices'][0]['unassigned'] == [1]
        missing = 'photo_index,left_code,right_code\n0,S2-NE-1,S2-L1-1\n'
        assert client.post('/api/stage2/preview', headers=A, **form(plan(stage1), photo_map=missing)).status_code == 400


@pytest.mark.parametrize('case', ['other_owner', 'unfinished', 'measured_basis', 'unknown_device', 'path_name',
                                  'too_few_photos', 'hplc_duplicate', 'hplc_text', 'bad_control', 'big_order'])
def test_invalid_references_and_inputs_are_refused(tmp_path, case):
    owner = 'owner-b' if case == 'other_owner' else 'owner-a'
    stage1 = stage1_job(tmp_path, owner, state='running' if case == 'unfinished' else 'completed',
                        basis='measured_xyz' if case == 'measured_basis' else 'relative_photo')
    value, order, hplc = plan(stage1), ORDER, HPLC
    if case == 'measured_basis':
        value['target_mode'] = 'stage1_reference'
    if case == 'unknown_device':
        value['devices'][1]['id'] = 'd9'
    if case == 'path_name':
        value['devices'][0]['photos'] = ['../p0.jpg', 'p1.jpg', 'p2.jpg']
    if case == 'too_few_photos':
        value['devices'][0]['photos'] = ['p0.jpg', 'p1.jpg']
    if case == 'hplc_duplicate':
        hplc = HPLC + 'L1-2,1,1,1\n'
    if case == 'hplc_text':
        hplc = HPLC.replace('L1-1,10', 'L1-1,ten')
    if case == 'bad_control':
        value['controls'] = {'L1': 'BG'}
    if case == 'big_order':
        order = ORDER + 'x' * (300 * 1024)
    with TestClient(create_app(tmp_path, TOKEN)) as client:
        r = client.post('/api/stage2/jobs', headers=A, **form(value, order=order, hplc=hplc))
        assert r.status_code in (400, 413), r.text
        assert not [p for p in (tmp_path/'jobs').iterdir() if p.name != stage1]


def test_tampered_stage1_reference_is_refused(tmp_path):
    stage1 = stage1_job(tmp_path, 'owner-a')
    (tmp_path/'jobs'/stage1/'output/curves.json').write_text('{"d1": {"status": "fit"}}')
    with TestClient(create_app(tmp_path, TOKEN)) as client:
        r = client.post('/api/stage2/jobs', headers=A, **form(plan(stage1)))
        assert r.status_code == 409


def test_synthetic_stage2_job_runs_end_to_end_with_owner_isolation(tmp_path):
    stage1 = stage1_job(tmp_path, 'owner-a')
    with TestClient(create_app(tmp_path, TOKEN)) as client:
        created = client.post('/api/stage2/jobs', headers=A, **form(plan(stage1)))
        assert created.status_code == 200, created.text
        job = created.json()['job_id']
        assert created.json()['expected_photos'] == 6 and 'owner' not in created.json()
        assert client.get(f'/api/jobs/{job}', headers=B).status_code == 404
        assert client.get(f'/api/stage2/jobs/{job}/mapping', headers=B).status_code == 404
        assert client.post(f'/api/stage2/jobs/{job}/run', headers=A).status_code == 400  # nothing uploaded yet
        url = f'/api/stage2/jobs/{job}/photos'
        stranger = client.post(url, headers=B, data={'device_id': 'd1'},
                               files=[('photos', ('p0.jpg', PHOTOS['d1'][0], 'image/jpeg'))])
        assert stranger.status_code == 404
        undeclared = client.post(url, headers=A, data={'device_id': 'd1'},
                                 files=[('photos', ('extra.jpg', PHOTOS['d1'][0], 'image/jpeg'))])
        assert undeclared.status_code == 400
        for device, photos in PHOTOS.items():
            first = client.post(url, headers=A, data={'device_id': device},
                                files=[('photos', (NAMES[0], photos[0], 'image/jpeg'))])
            assert first.status_code == 200
            rest = client.post(url, headers=A, data={'device_id': device},
                               files=[('photos', (n, raw, 'image/jpeg')) for n, raw in zip(NAMES[1:], photos[1:])])
            assert rest.status_code == 200
        changed = client.post(url, headers=A, data={'device_id': 'd1'},
                              files=[('photos', (NAMES[0], PHOTOS['d2'][0], 'image/jpeg'))])
        assert changed.status_code == 409
        assert client.post(f'/api/stage2/jobs/{job}/run', headers=A).json()['state'] == 'queued'
        assert client.post(f'/api/stage2/jobs/{job}/run', headers=A).status_code == 409
        for _ in range(240):
            status = client.get(f'/api/jobs/{job}', headers=A).json()
            if status['state'] in ('completed', 'failed'):
                break
            time.sleep(.5)
        assert status['state'] == 'completed', status
        result = status['result']
        assert result['workflow'] == 'stage2_exploratory' and result['access'] == 'EXPLORATORY'
        assert result['target_mode'] == 'session_reference' and result['concentration_unit'] is None
        assert result['photo_mapping']['confirmed_by_user'] is True
        assert result['inputs']['stage1_output'] == 'stage1'  # no absolute server path
        assert any('µM' in w for w in result['warnings'])
        tables = client.get(f'/api/jobs/{job}/files/web/tables.json', headers=A).json()
        qc = {r['code']: r for r in tables['tube_means'] if r['scope'] == 'qc_pass_only'}
        assert set(qc) == {'S2-NE-1', 'S2-L1-1', 'S2-NE-2', 'S2-L1-2'}
        assert all(r['n_devices'] == 2 for r in qc.values())
        # The greener L1 windows read lower b* than the NE controls of the same photos.
        assert qc['S2-L1-1']['delta_vs_control_mean'] < 0 and qc['S2-L1-1']['hplc_id'] == 'L1-1'
        assert 'direct_estimate_uM_device_mean' not in qc['S2-L1-1']
        assert {f['photo_index'] for f in tables['frames'] if not f['assigned']} == {0}
        assert all(client.get(f'/api/jobs/{job}/files/{f["path"]}', headers=A).status_code == 200
                   for f in result['figures'])
        assert client.get(f'/api/jobs/{job}/files/{result["overlays"][0]}', headers=A).status_code == 200
        for name in ('%2e%2e/input/order.csv', 'input/stage2.json', 'web/%2e%2e/%2e%2e/input/web.json',
                     'stage1/curves.json'):
            assert client.get(f'/api/jobs/{job}/files/{name}', headers=A).status_code == 404
        assert client.get(f'/api/jobs/{job}/files/web/tables.json', headers=B).status_code == 404
        assert client.get(f'/api/jobs/{job}/download', headers=B).status_code == 404
        archive = zipfile.ZipFile(io.BytesIO(client.get(f'/api/jobs/{job}/download', headers=A).content))
        names = set(archive.namelist())
        assert {'completion.json', 'tube_means.csv', 'frame_qc.csv', 'web/manifest.json'} <= names
        assert not any(n.startswith(('/', '..')) or '..' in n.split('/') for n in names)
        assert str(tmp_path) not in archive.read('summary.json').decode('utf-8')
        listed = client.get('/api/stage2/jobs', headers=A).json()
        assert [r['job_id'] for r in listed] == [job] and client.get('/api/stage2/jobs', headers=B).json() == []
        assert client.get('/api/stage1/jobs', headers=A).json()[0]['job_id'] == stage1  # stage-one list unchanged


def upload_all(client, job):
    url = f'/api/stage2/jobs/{job}/photos'
    for device, photos in PHOTOS.items():
        r = client.post(url, headers=A, data={'device_id': device},
                        files=[('photos', (n, raw, 'image/jpeg')) for n, raw in zip(NAMES, photos)])
        assert r.status_code == 200, r.text


def wait(client, job):
    for _ in range(240):
        status = client.get(f'/api/jobs/{job}', headers=A).json()
        if status['state'] in ('completed', 'failed'):
            return status
        time.sleep(.5)
    return status


def test_explicit_photo_map_with_empty_slots_runs_and_ships_the_map(tmp_path):
    """All photos are study shots; '-' marks non-study slots, as in the 34-slot / 32-code session."""
    stage1 = stage1_job(tmp_path, 'owner-a')
    explicit = ('photo_index,left_code,right_code\n0,S2-NE-1,-\n1,S2-L1-1,S2-NE-2\n2,S2-L1-2,-\n')
    value = plan(stage1, first_assigned_photo_index=None, registration_photo_index=0)
    with TestClient(create_app(tmp_path, TOKEN)) as client:
        preview = client.post('/api/stage2/preview', headers=A, **form(value, photo_map=explicit)).json()
        frames = preview['devices'][0]['frames']
        assert preview['photo_map_provided'] and preview['devices'][0]['unassigned'] == []
        assert frames[0]['assigned'] and frames[0]['left']['code'] == 'S2-NE-1' and frames[0]['right'] is None
        too_far = client.post('/api/stage2/preview', headers=A,
                              **form(plan(stage1, registration_photo_index=3), photo_map=explicit))
        assert too_far.status_code == 400
        created = client.post('/api/stage2/jobs', headers=A, **form(value, photo_map=explicit))
        assert created.status_code == 200, created.text
        job = created.json()['job_id']
        config = json.loads((tmp_path/'jobs'/job/'input/stage2.json').read_text(encoding='utf-8'))
        assert config['photo_map_csv'] == 'photo_map.csv' and 'first_assigned_photo_index' not in config
        assert config['registration_photo_index'] == 0
        upload_all(client, job)
        assert client.post(f'/api/stage2/jobs/{job}/run', headers=A).status_code == 200
        status = wait(client, job)
        assert status['state'] == 'completed', status
        result = status['result']
        assert result['photo_mapping']['photo_map_csv'] == 'photo_map.csv'
        tables = client.get(f'/api/jobs/{job}/files/web/tables.json', headers=A).json()
        qc = {r['code'] for r in tables['tube_means'] if r['scope'] == 'qc_pass_only'}
        assert qc == {'S2-NE-1', 'S2-L1-1', 'S2-NE-2', 'S2-L1-2'}  # '-' slots never become tubes
        assert client.get(f'/api/jobs/{job}/files/web/inputs/photo_map.csv', headers=A).content == explicit.encode()
        archive = zipfile.ZipFile(io.BytesIO(client.get(f'/api/jobs/{job}/download', headers=A).content))
        assert archive.read('web/inputs/photo_map.csv') == explicit.encode()
        manifest = json.loads(archive.read('web/manifest.json'))
        assert manifest['files']['web/inputs/photo_map.csv'] == hashlib.sha256(explicit.encode()).hexdigest()
