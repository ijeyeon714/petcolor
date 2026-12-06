"""Exercise the real stage-one upload API with user-supplied originals.

No production credential or remote Site is used; owner isolation is retained.
"""
import argparse
import hashlib
import io
import json
from pathlib import Path
import re
import secrets
import time
import zipfile

from fastapi.testclient import TestClient

from colorimetry.stage1_inputs import read_worktable
from colorimetry.web_server import create_app


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--workspace', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    workspace, output = args.workspace.resolve(), args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    source = workspace/'1단계_작업표.csv'
    samples = read_worktable(source.read_bytes())
    token = secrets.token_urlsafe(40)
    headers = {'authorization': 'Bearer '+token, 'x-petcolor-owner': 'owner-private-service'}
    others = {**headers, 'x-petcolor-owner': 'other-visitor'}
    root = output/'runtime'
    def sequence(path):
        match = re.search(r'_(\d{2})$', path.stem)
        return int(match.group(1)) if match else 0
    plan = dict(schema_version=1, dataset='Colorimetric-CC', photo_order_confirmed=True,
        reference_basis='relative_photo', reference_device='d1', metric='b_star',
        qc_statistic='mean', delta_e_limit=5., bootstrap_n=1000, permutation_n=1000, devices=[])
    files = {}
    with TestClient(create_app(root, token)) as client:
        for i, person in enumerate(['주현', '윤승준', '명우빈'], 1):
            photos = sorted((workspace/'노벨캠프 사진'/person).glob('*.jpg'), key=sequence)
            assert len(photos) == len(samples)//2
            first = photos[0]
            response = client.post('/api/stage1/preview', headers=headers,
                files={'photo': (first.name, first.read_bytes(), 'image/jpeg')})
            response.raise_for_status()
            geometry = response.json()
            device = dict(id=f'd{i}', name=person, geometry=geometry,
                          photos=[dict(name=p.name, sequence=j) for j,p in enumerate(photos, 1)])
            plan['devices'].append(device)
            files[device['id']] = photos
            print('reference_registered', person, flush=True)
        (output/'plan.json').write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding='utf-8')
        r = client.post('/api/stage1/jobs', headers=headers, data={'plan':json.dumps(plan)},
                        files={'worksheet':(source.name, source.read_bytes(), 'text/csv')})
        r.raise_for_status(); job = r.json()['job_id']
        assert client.get('/api/jobs/'+job, headers=others).status_code == 404
        assert client.post('/api/stage1/jobs/'+job+'/run', headers=headers).status_code == 400
        for device in plan['devices']:
            batch, amount = [], 0
            for path in files[device['id']]:
                if batch and amount + path.stat().st_size > 16*1024**2:
                    r = client.post('/api/stage1/jobs/'+job+'/photos', headers=headers,
                        data={'device_id':device['id']}, files=batch)
                    r.raise_for_status(); print('uploaded',r.json(),flush=True)
                    batch, amount = [], 0
                raw = path.read_bytes()
                batch.append(('photos',(path.name, raw, 'image/jpeg'))); amount += len(raw)
                if len(batch) == 12:
                    r = client.post('/api/stage1/jobs/'+job+'/photos', headers=headers,
                        data={'device_id':device['id']}, files=batch)
                    r.raise_for_status(); print('uploaded',r.json(),flush=True)
                    batch, amount = [], 0
            if batch:
                r = client.post('/api/stage1/jobs/'+job+'/photos', headers=headers,
                    data={'device_id':device['id']}, files=batch)
                r.raise_for_status(); print('uploaded',r.json(),flush=True)
        r = client.post('/api/stage1/jobs/'+job+'/run', headers=headers)
        r.raise_for_status()
        last = None; start = time.monotonic()
        while time.monotonic() - start < 3600:
            r = client.get('/api/jobs/'+job, headers=headers); r.raise_for_status(); status = r.json()
            if status['message'] != last:
                print(status['stage'], status['message'], flush=True); last = status['message']
            if status['state'] in ('completed', 'failed'):
                break
            time.sleep(1)
        (output/'status.json').write_text(json.dumps(status, ensure_ascii=False, indent=2), encoding='utf-8')
        assert status['state'] == 'completed', status['message']
        result = client.get('/api/jobs/'+job+'/download', headers=headers); result.raise_for_status()
        assert client.get('/api/jobs/'+job+'/download', headers=others).status_code == 404
        (output/'results.zip').write_bytes(result.content)
        with zipfile.ZipFile(io.BytesIO(result.content)) as archive:
            assert {'measurements.csv','frame_qc.csv','curves.json','device_agreement.json','completion.json'} <= set(archive.namelist())
        summary = status['result']
        assert summary['observation_count'] == len(samples)*3 and summary['frame_count'] == len(samples)*3//2
        report = dict(status='passed', workflow='real_originals_stage1_api', job_id=job,
            runtime=str(root), elapsed_seconds=round(time.monotonic()-start,2),
            frames=summary['frame_count'], observations=summary['observation_count'],
            qc_pass_frames=summary['qc_pass_frames'], unavailable_observations=summary['unavailable_observations'],
            zip_bytes=len(result.content), zip_sha256=hashlib.sha256(result.content).hexdigest(),
            owner_isolation_verified=True, uploaded_originals=True,
            formal_quantitation_validated=False)
        (output/'verification.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
        print(json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
