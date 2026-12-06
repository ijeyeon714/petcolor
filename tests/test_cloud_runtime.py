"""Cloud boundaries: durable storage, health probes, and cache retention."""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
pytest.importorskip('fastapi')
from fastapi.testclient import TestClient

from colorimetry.cloud_runtime import CloudConfig, build_demo_assets, prepare_storage
from colorimetry.web_server import create_app, discard_pixel_cache


TOKEN='cloud-test-'+'x'*48
HEADERS={'authorization':'Bearer '+TOKEN,'x-petcolor-owner':'researcher'}


def environment(tmp_path, **extra):
    return dict(PETCOLOR_DATA_DIR=str(tmp_path/'volume'),
                PETCOLOR_DEMO_DIR=str(tmp_path/'assets'),
                PETCOLOR_SERVICE_TOKEN=TOKEN,**extra)


@pytest.mark.parametrize('change',[
    {'PORT':'0'},{'PORT':'65536'},{'PORT':'abc'},
    {'PETCOLOR_MIN_FREE_MB':'-1'},{'PETCOLOR_MIN_FREE_MB':'abc'},
    {'PETCOLOR_SERVICE_TOKEN':'short'},
    {'RAILWAY_ENVIRONMENT_ID':'production'},
])
def test_cloud_config_rejects_invalid_settings(tmp_path,change):
    env=environment(tmp_path);env.update(change)
    with pytest.raises(ValueError):
        CloudConfig.from_env(env)


def test_volume_must_match_and_demo_must_be_outside_it(tmp_path):
    env=environment(tmp_path,RAILWAY_ENVIRONMENT_ID='production',
                    RAILWAY_VOLUME_MOUNT_PATH=str(tmp_path/'volume'))
    config=CloudConfig.from_env(env)
    assert config.port==8080
    assert TOKEN not in repr(config)
    env['RAILWAY_VOLUME_MOUNT_PATH']=str(tmp_path/'wrong')
    with pytest.raises(ValueError):CloudConfig.from_env(env)
    del env['RAILWAY_ENVIRONMENT_ID']
    env['PETCOLOR_DEMO_DIR']=str(tmp_path/'volume/demo')
    with pytest.raises(ValueError):CloudConfig.from_env(env)


def assets(tmp_path):
    demo=tmp_path/'assets';demo.mkdir()
    (demo/'inventory.json').write_text(json.dumps(dict(images=[dict(name='sample.jpg')])))
    (demo/'sample.jpg').write_bytes(b'synthetic fixture')
    (demo/'demo_bundle.zip').write_bytes(b'fixture')
    return demo


def test_build_copies_only_demo_downloads_and_removes_truth(tmp_path,monkeypatch):
    scratch_paths=[]
    def fake_demo(scratch):
        scratch=Path(scratch);scratch_paths.append(scratch)
        (scratch/'inventory.json').write_text('{}')
        for name in ('demo_bundle.zip','sample.jpg','demo_truth.json','debug.npz'):
            (scratch/name).write_bytes(b'fixture')
        return dict(images=[dict(name='sample.jpg')])
    monkeypatch.setattr('colorimetry.web_demo.create_demo',fake_demo)
    build_demo_assets(tmp_path/'image')
    assert {p.name for p in (tmp_path/'image').iterdir()}=={
        'inventory.json','demo_bundle.zip','sample.jpg'}
    assert not scratch_paths[0].exists()


def test_restart_preserves_completed_results_and_external_demo(tmp_path,monkeypatch):
    # The privilege transition is exercised by the container entrypoint, not pytest.
    monkeypatch.setattr('colorimetry.cloud_runtime.os.geteuid',lambda:10001,raising=False)
    demo=assets(tmp_path)
    env=environment(tmp_path)
    config=CloudConfig.from_env(env)
    prepare_storage(config)
    job=config.data/'jobs'/('a'*32);job.mkdir()
    owner=hashlib.sha256(b'researcher').hexdigest()
    (job/'status.json').write_text(json.dumps(dict(owner=owner,state='completed')))
    (job/'results.zip').write_bytes(b'previous downloadable result')
    for _ in range(2):
        with TestClient(create_app(config.data,TOKEN,demo=demo)) as client:
            assert client.get('/readyz').json()=={'status':'ready'}
            response=client.get('/api/jobs/'+'a'*32+'/download',headers=HEADERS)
            assert response.content==b'previous downloadable result'
            assert client.get('/api/demo',headers=HEADERS).status_code==200


def test_public_health_is_minimal_and_missing_assets_are_not_ready(tmp_path):
    with TestClient(create_app(tmp_path/'data',TOKEN)) as client:
        assert client.get('/healthz').json()=={'status':'ok'}
        assert client.get('/readyz').status_code==503
        assert client.get('/api/health').status_code==401
        assert client.get('/api/demo').status_code==401


def test_low_disk_refuses_new_jobs_but_keeps_downloads(tmp_path,monkeypatch):
    with TestClient(create_app(tmp_path,TOKEN,min_free_bytes=2048)) as client:
        job=tmp_path/'jobs'/('a'*32);job.mkdir()
        (job/'status.json').write_text(json.dumps(dict(
            owner=hashlib.sha256(b'researcher').hexdigest(),state='completed')))
        (job/'results.zip').write_bytes(b'result')
        monkeypatch.setattr('colorimetry.web_server.shutil.disk_usage',
                            lambda _:SimpleNamespace(free=1024))
        assert client.post('/api/jobs',headers=HEADERS,data={'mode':'demo'}).status_code==507
        assert client.get('/api/jobs/'+'a'*32+'/download',headers=HEADERS).content==b'result'
        assert len(list((tmp_path/'jobs').iterdir()))==1


def test_cleanup_only_reproducible_measurement_arrays(tmp_path):
    remove=tmp_path/'measured/measurement/preprocess/000_linear.npz'
    keep=[tmp_path/'calibration/distribution.npz',
          tmp_path/'measured/measurement/results.csv',
          tmp_path/'measured/measurement/000_tube_overlay.png',
          tmp_path/'input/original.jpg']
    for p in [remove,*keep]:
        p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(b'fixture')
    discard_pixel_cache(tmp_path)
    assert not remove.exists()
    assert all(p.read_bytes()==b'fixture' for p in keep)
