"""Meaningful CC preparation, bounded statistics and owner-isolation checks."""
import csv
from copy import deepcopy
import hashlib
import io
import json

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from colorimetry.config import InputError
from colorimetry.stage1_inputs import read_worktable, validate_plan
from colorimetry.stage1_statistics import curve_report, compare_devices
from colorimetry.stage1_measure import find_windows
from colorimetry.web_server import create_app


def worksheet():
    stream = io.StringIO(); writer = csv.writer(stream)
    writer.writerow(['순서','튜브ID','처리군','①② 분주됨','③ 초순수 (µL)','④ HCl 종류','⑤ HCl (µL)','섞기','분취','지시약','촬영','촬영파일명'])
    levels = [0,10,20,30,40,50,60,70,80,120,160,240,320]
    number = 0
    for c in levels:
        for rep in range(1,4):
            number += 1; stock = 2 if c <= 80 else 10; volume = c*2/stock
            writer.writerow([number,f'S1-C{c:03}-{rep}',f'C{c}','모액',80-volume,f'{stock} mM' if c else '-',volume if c else '-','□','1 mL','150 µL','□',''])
    for i in range(17):
        number += 1; writer.writerow([number,f'S1-B{i+1:02}','C0 (blank)','모액',80,'-','-','□','1 mL','150 µL','□',''])
    return stream.getvalue().encode('utf-8-sig')


def plan():
    photos = [dict(name=f'capture_{i:02}.jpg',sequence=i) for i in range(1,29)]
    geometry = dict(image_size=[100,100],chart_corners=[[5,5],[95,5],[95,40],[5,40]],
                    windows=[[10,55,25,90],[65,55,80,90]],reference_name=photos[0]['name'],
                    reference_sha256=hashlib.sha256(b'original').hexdigest())
    return dict(schema_version=1,dataset='Colorimetric-CC',photo_order_confirmed=True,
                reference_basis='relative_photo',reference_device='d1',bootstrap_n=1000,permutation_n=1000,
                devices=[dict(id='d1',name='Synthetic test device',geometry=geometry,photos=photos)])


def known_responses():
    data = read_worktable(worksheet()); rng = np.random.default_rng(2026)
    for row in data:
        c = row['nominal_uM']
        row['b_star'] = 12 + 40*(c**1.5)/(80**1.5+c**1.5) + rng.normal(0,.02)
    return pd.DataFrame(data)


def test_worktable_preserves_three_zero_standards_and_seventeen_separate_blanks():
    rows = read_worktable(worksheet())
    assert len(rows) == 56
    assert sum(r['role'] == 'standard' for r in rows) == 39
    assert sum(r['role'] == 'blank' for r in rows) == 17
    assert sum(r['no_hcl_control'] for r in rows) == 20
    high = next(r for r in rows if r['nominal_uM'] == 320)
    assert high['hcl_uL'] == 64 and high['reading_uM'] == pytest.approx(320/1.15)


@pytest.mark.parametrize('change',[lambda p:p.update(dataset='Validation'),lambda p:p.update(photo_order_confirmed=False),
    lambda p:p.update(bootstrap_n=999),lambda p:p['devices'][0]['photos'][0].update(name='../escape.jpg'),
    lambda p:p['devices'][0]['photos'][1].update(name='CAPTURE_01.JPG')])
def test_validation_and_unconfirmed_or_aliased_capture_inputs_cannot_enter(change):
    value=plan();change(value)
    with pytest.raises(InputError):validate_plan(value,56)


def test_4pl_blank_thresholds_and_unscored_endpoint_cv_are_explicit():
    table=known_responses()
    result,draws=curve_report(table,'b_star',8)
    assert result['limits']['blank_n']==20 and result['limits']['calibration_zero_n']==3
    assert result['limits']['dedicated_blank_n']==17
    assert result['limits']['status']=='exploratory'
    assert result['limits']['lod_uM'] is None or 0<=result['limits']['lod_uM']<=320
    assert result['limits']['loq_uM'] is None or 0<=result['limits']['loq_uM']<=320
    assert len(draws)==8
    assert sum(r['status']=='endpoint_requires_extrapolation' for r in result['group_cv'])==6
    assert result['upper_range']['confirmed_operating_upper_uM'] is None
    fewer=table.drop(table[table.role.eq('blank')].index[0])
    reduced,_=curve_report(fewer,'b_star',2)
    assert reduced['limits']['blank_n']==19 and reduced['limits']['status']=='unavailable'


def test_identical_device_curves_have_zero_bias_and_cannot_prove_equivalence():
    source=known_responses()
    full=pd.concat([source.assign(device_id=f'd{i}') for i in range(1,4)],ignore_index=True)
    progress=[]
    result,draws=compare_devices(full,'b_star',8,progress=lambda *value:progress.append(value))
    assert result['paired_samples']==56 and result['icc']['icc']==pytest.approx(1)
    assert result['curve_test_p']==1 and len(draws)==8
    assert all(pair['bias']==pytest.approx(0) for pair in result['pairs'])
    assert result['merge_equivalence_proven'] is False


def test_registered_positions_disambiguate_a_tabletop_reflection():
    image=np.full((1000,1000,3),220,dtype=np.uint8)
    image[600:660,350:380]=[80,120,40]
    image[600:660,650:680]=[80,120,40]
    image[770:830,550:580]=[80,120,40]
    with pytest.raises(InputError):find_windows(image)
    windows=find_windows(image,expected_centers=np.array([[365,630],[665,630]]))
    assert windows[:,0].tolist()==[350,650]


def test_too_few_common_replicates_leave_curve_equivalence_unavailable():
    source=known_responses().iloc[[0,3,6,9]]
    data=pd.concat([source.assign(device_id=f'd{i}') for i in range(1,4)],ignore_index=True)
    result,draws=compare_devices(data,'b_star',8)
    assert result['curve_test_status']=='insufficient_common_standard_levels'
    assert 'curve_test_p' not in result and draws==[]


def test_stage1_upload_is_owner_isolated_resumable_and_never_overwrites_an_original(tmp_path):
    token='local-test-'+ 'x'*40; headers={'authorization':'Bearer '+token,'x-petcolor-owner':'a'}
    other={**headers,'x-petcolor-owner':'b'}
    with TestClient(create_app(tmp_path,token)) as client:
        r=client.post('/api/stage1/jobs',headers=headers,data={'plan':json.dumps(plan())},files={'worksheet':('work.csv',worksheet(),'text/csv')})
        assert r.status_code==200
        job=r.json()['job_id'];url=f'/api/stage1/jobs/{job}/photos'
        assert client.get('/api/jobs/'+job,headers=other).status_code==404
        assert client.post(f'/api/stage1/jobs/{job}/run',headers=headers).status_code==400
        args=dict(headers=headers,data={'device_id':'d1'},files=[('photos',('capture_01.jpg',b'original','image/jpeg'))])
        assert client.post(url,**args).json()['received_photos']==1
        assert client.post(url,**args).json()['received_photos']==1
        assert client.post(url,headers=other,data={'device_id':'d1'},files=args['files']).status_code==404
        changed=client.post(url,headers=headers,data={'device_id':'d1'},files=[('photos',('capture_01.jpg',b'changed','image/jpeg'))])
        assert changed.status_code==409
        assert (tmp_path/'jobs'/job/'input/photos/d1/capture_01.jpg').read_bytes()==b'original'
        assert client.get('/api/jobs/'+job+'/files/../input/worksheet.csv',headers=headers).status_code==404
