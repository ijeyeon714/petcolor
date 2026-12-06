"""Real engine smoke run with cloud cache policy and a simulated API restart.

This is local integration QA, not proof of a deployed Linux container.
"""
import argparse
import hashlib
import io
import json
from pathlib import Path
import time
import zipfile

from fastapi.testclient import TestClient
import pandas as pd

from colorimetry.cloud_runtime import build_demo_assets
from colorimetry.reporting import verified_completion
from colorimetry.web_server import create_app


def size(root):
    return sum(p.stat().st_size for p in root.rglob('*') if p.is_file())


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    root=args.output.resolve()
    root.mkdir(parents=True,exist_ok=False)
    assets=root/'image/demo'
    inventory=build_demo_assets(assets)
    assert len(list(assets.iterdir()))==7
    assert not list(assets.rglob('*.npz'))
    disk=root/'volume'
    token='local-integration-fixture-'+'x'*40
    headers={'authorization':'Bearer '+token,'x-petcolor-owner':'cloud-qa'}
    def app():
        return create_app(disk,token,demo=assets,keep_pixel_arrays=False,
                          min_free_bytes=2*1024**3)
    start=time.monotonic()
    with TestClient(app()) as client:
        assert client.get('/readyz').status_code==200
        assert client.get('/api/demo').status_code==401
        uploads=[]
        for image in inventory['images']:
            raw=(assets/image['name']).read_bytes()
            assert hashlib.sha256(raw).hexdigest()==image['sha256']
            uploads.append(('photos',(image['name'],raw,'image/jpeg')))
        response=client.post('/api/jobs',headers=headers,data={'mode':'demo'},files=uploads)
        response.raise_for_status()
        job=response.json()['job_id']
        last=None
        for _ in range(600):
            response=client.get('/api/jobs/'+job,headers=headers);response.raise_for_status()
            status=response.json()
            if status['stage']!=last:
                print('stage:',status['stage'],flush=True);last=status['stage']
            if status['state'] in ('completed','failed'):break
            time.sleep(1)
        assert status['state']=='completed',status
        assert status['result']['pixel_arrays_retained'] is False
        result=client.get('/api/jobs/'+job+'/download',headers=headers);result.raise_for_status()
        digest=hashlib.sha256(result.content).hexdigest()
        with zipfile.ZipFile(io.BytesIO(result.content)) as z:
            names=z.namelist()
            table=pd.read_csv(z.open('results.csv'))
            samples=pd.read_csv(z.open('automatic/samples.csv'))
            for sample in samples.itertuples():
                source=table[table.sample_id.eq(sample.sample_id)].iloc[0]
                assert source.u==sample.u and source.v==sample.v
            assert not any(n.endswith('.npz') for n in names)
        folder=disk/'jobs'/job
        assert not list((folder/'output/measured/measurement').rglob('*.npz'))
        assert verified_completion(folder/'output/report')['concentrations_complete']
        for row in status['result']['rows']:
            if row['sample_id'] in inventory['known']:
                known=inventory['known'][row['sample_id']]
                assert abs(float(row['report'])-known)<2
                assert float(row['pi_lower_report'])<=known<=float(row['pi_upper_report'])
    with TestClient(app()) as restarted:
        after=restarted.get('/api/jobs/'+job+'/download',headers=headers)
        assert hashlib.sha256(after.content).hexdigest()==digest
        assert restarted.get('/api/demo',headers=headers).status_code==200
        assert restarted.get('/readyz').status_code==200
    report=dict(status='passed',scope='local cloud configuration integration; not remote deployment',
                job_id=job,elapsed_seconds=round(time.monotonic()-start,2),
                immutable_demo_bytes=size(assets),persistent_job_bytes=size(folder),
                result_zip_bytes=len(result.content),archive_files=len(names),
                checks=['actual JPEG multipart upload','real analysis engine','automatic exact CSV join',
                        'synthetic concentrations and prediction intervals','measurement NPZ cache cleanup',
                        'completion hashes preserved','result download after API restart',
                        'demo available with separate empty/persistent volume'],
                summary=status['result'])
    (root/'verification.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k!='summary'}),flush=True)


if __name__=='__main__':
    main()
