"""Web boundary and exact CSV bridge tests; end-to-end is exercised separately."""
import io
import json
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd
import pytest

pytest.importorskip('fastapi')
from fastapi.testclient import TestClient
from colorimetry.config import InputError, load_settings
from colorimetry.web_bridge import confined, samples_from_report
from colorimetry.web_server import create_app, unpack_bundle

ROOT=Path(__file__).resolve().parents[1]
TOKEN='web-test-secret-'+'x'*40
HEADERS={'authorization':'Bearer '+TOKEN,'x-petcolor-owner':'researcher-1'}


def zipped(files):
    buffer=io.BytesIO()
    with zipfile.ZipFile(buffer,'w') as z:
        for name,data in files.items():
            z.writestr(name,data)
    raw=buffer.getvalue()
    # zipfile normalizes Windows separators on write; construct the hostile bytes.
    for name in files:
        if '\\' in name:
            raw=raw.replace(name.replace('\\','/').encode(),name.encode())
    return raw


@pytest.mark.parametrize('name',['../escape.csv','/escape.csv','C:/escape.csv','a\\escape.csv',
                               'private/blind_map.csv','run.py'])
def test_archive_rejects_external_paths_scripts_and_blind_truth_before_writing(tmp_path,name):
    with pytest.raises(InputError):
        unpack_bundle(zipped({'bundle.json':'{}',name:'x'}),tmp_path)
    assert list(tmp_path.iterdir())==[]


def test_archive_limits_and_duplicate_case_paths(tmp_path):
    with pytest.raises(InputError):
        unpack_bundle(zipped({'bundle.json':'{}','Bundle.json':'{}'}),tmp_path)
    with pytest.raises(InputError):
        unpack_bundle(zipped({f'{i}.csv':'' for i in range(251)}),tmp_path)
    with pytest.raises(InputError):
        unpack_bundle(b'not a zip',tmp_path)


def test_manifest_path_cannot_read_outside_bundle(tmp_path):
    root=tmp_path/'input';root.mkdir()
    (tmp_path/'secret.csv').write_text('private')
    with pytest.raises(InputError):confined(root,'../secret.csv')
    with pytest.raises(InputError):confined(root,'C:/secret.csv')


def bridge_inputs():
    from copy import deepcopy
    settings=load_settings(ROOT/'config/photometry.yaml')
    values=deepcopy(settings.values)
    values['matrix']['descriptors']={'std':{}}
    from dataclasses import replace
    settings=replace(settings,values=values)
    rows=[]
    for sample,role,rejected,value in [('01','sample',False,.123456789123),('02','sample',True,.4),('NEG','control_neg',False,.2)]:
        rows.append(dict(sample_id=sample,role=role,rejected=rejected,qc_status='reject' if rejected else 'flag',
                         u=value,v=.3,deltaA_rgb_R=.1,deltaA_rgb_G=.2,deltaA_rgb_B=.3,
                         capture_log=json.dumps([dict(session_id='S01',frame_id='F001'),dict(session_id='S01',frame_id='F002')])) )
    uncertainty=pd.DataFrame([dict(sample_id='01',reposition_n=20,reposition_sd_source='independent_repositioning',
                                   u_reposition_sd=.0007,v_reposition_sd=.0008)])
    return settings,pd.DataFrame(rows),uncertainty


def test_bridge_exact_values_ids_qc_and_independent_uncertainty():
    settings,report,uncertainty=bridge_inputs()
    result=samples_from_report(report,uncertainty,settings,'std')
    assert result.sample_id.tolist()==['01']
    assert result.u.iloc[0]==report.u.iloc[0]
    assert result.frame_id.iloc[0]=='F001;F002'
    assert result.qc_status.iloc[0]=='flag'
    assert result.u_reposition_sd.iloc[0]==.0007
    assert result.reposition_n.iloc[0]==20


@pytest.mark.parametrize('change',['missing','duplicate','burst','truth'])
def test_bridge_refuses_missing_or_fabricated_uncertainty_and_blind_truth(change):
    settings,report,uncertainty=bridge_inputs()
    if change=='missing':uncertainty=uncertainty.iloc[:0]
    elif change=='duplicate':uncertainty=pd.concat([uncertainty,uncertainty])
    elif change=='burst':uncertainty.loc[:,'reposition_sd_source']='burst_sd'
    else:report['true_concentration']=20
    with pytest.raises(InputError):samples_from_report(report,uncertainty,settings,'std')


def test_service_auth_owner_isolation_bad_upload_and_download_state(tmp_path):
    with TestClient(create_app(tmp_path,TOKEN)) as client:
        assert client.get('/api/health').status_code==401
        assert client.get('/api/health',headers={'authorization':'Bearer '+TOKEN}).status_code==401
        assert client.get('/api/health',headers=HEADERS).status_code==200
        response=client.post('/api/jobs',headers=HEADERS,data={'mode':'upload'},files={'bundle':('bad.zip',b'bad','application/zip')})
        assert response.status_code==400
        assert list((tmp_path/'jobs').iterdir())==[]
        folder=tmp_path/'jobs'/('a'*32);folder.mkdir()
        import hashlib
        (folder/'status.json').write_text(json.dumps(dict(owner=hashlib.sha256(b'researcher-1').hexdigest(),state='running',job_id='a'*32)))
        assert client.get('/api/jobs/'+'a'*32,headers={**HEADERS,'x-petcolor-owner':'researcher-2'}).status_code==404
        assert client.get('/api/jobs/'+'a'*32+'/download',headers=HEADERS).status_code==409
        status=client.get('/api/jobs/'+'a'*32,headers=HEADERS)
        assert 'owner' not in status.json()
        assert client.get('/api/jobs/not-a-job',headers=HEADERS).status_code==404


def test_interrupted_job_recovered_on_restart(tmp_path):
    folder=tmp_path/'jobs'/('a'*32);folder.mkdir(parents=True)
    (folder/'status.json').write_text(json.dumps(dict(state='running')))
    with TestClient(create_app(tmp_path,TOKEN)):
        assert json.loads((folder/'status.json').read_text(encoding='utf-8'))['state']=='failed'
