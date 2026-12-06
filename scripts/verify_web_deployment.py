"""Exercise the deployed private Site, including real multipart upload/download.

Pass {"bypass_token": "..."} on stdin. Credentials are never written to disk.
"""
import argparse
import hashlib
import io
import json
from pathlib import Path
import sys
import time
import zipfile

import httpx
import pandas as pd


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--url',required=True)
    parser.add_argument('--output',type=Path,default=Path('outputs/web_runtime/deployment_verification.json'))
    args=parser.parse_args()
    if sys.platform=='win32' and sys.stdin.isatty():
        import ctypes,msvcrt
        h=msvcrt.get_osfhandle(sys.stdin.fileno());mode=ctypes.c_ulong()
        ctypes.windll.kernel32.GetConsoleMode(h,ctypes.byref(mode))
        ctypes.windll.kernel32.SetConsoleMode(h,mode.value & ~4)
    print('Ready for verification JSON on stdin (input is hidden).',flush=True)
    auth=json.loads(sys.stdin.readline())
    if auth.get('backend_url'):
        direct=httpx.get(auth['backend_url'].rstrip('/')+'/api/health',headers={
            'authorization':'Bearer '+auth['backend_token'],'x-petcolor-owner':'verification'},timeout=30)
        print('direct_backend',direct.status_code,direct.text[:500],flush=True)
    base=args.url.rstrip('/')+'/api/analysis'
    headers={'OAI-Sites-Authorization':'Bearer '+auth['bypass_token']}
    with httpx.Client(headers=headers,timeout=90,follow_redirects=False) as client:
        health=client.get(base+'/health')
        if not health.is_success:print('health_error',health.status_code,health.text[:1500],flush=True)
        health.raise_for_status()
        print('health',health.status_code,health.json(),flush=True)
        inventory=client.get(base+'/demo');inventory.raise_for_status();inventory=inventory.json()
        uploads=[]
        for image in inventory['images']:
            r=client.get(base+'/demo/'+image['name']);r.raise_for_status()
            assert hashlib.sha256(r.content).hexdigest()==image['sha256']
            uploads.append(('photos',(image['name'],r.content,'image/jpeg')))
        r=client.post(base+'/jobs',data={'mode':'demo'},files=uploads);r.raise_for_status()
        job=r.json()['job_id'];print('uploaded',len(uploads),'job',job,flush=True)
        last=None
        for _ in range(300):
            r=client.get(base+'/jobs/'+job);r.raise_for_status();status=r.json()
            if status['stage']!=last:
                print('stage',status['stage'],flush=True);last=status['stage']
            if status['state'] in ('failed','completed'):break
            time.sleep(1.5)
        assert status['state']=='completed',status.get('message')
        summary=status['result'];assert summary['concentrations_complete'] is True
        for row in summary['rows']:
            if row['sample_id'] in inventory['known']:
                known=inventory['known'][row['sample_id']]
                assert abs(float(row['report'])-known)<2
                assert float(row['pi_lower_report'])<=known<=float(row['pi_upper_report'])
        archive=client.get(base+'/jobs/'+job+'/download');archive.raise_for_status()
        with zipfile.ZipFile(io.BytesIO(archive.content)) as z:
            names=set(z.namelist())
            assert {'results.csv','qc_log.csv','report.md','automatic/samples.csv','automatic/bridge.json'}.issubset(names)
            assert not any(n.endswith('.npz') for n in names)
            table=pd.read_csv(z.open('results.csv'))
            samples=pd.read_csv(z.open('automatic/samples.csv'))
            for sample in samples.itertuples():
                source=table[table.sample_id.eq(sample.sample_id)].iloc[0]
                assert source.u==sample.u and source.v==sample.v
        for name in summary['overlays'][:1]:
            image=client.get(base+'/jobs/'+job+'/files/'+name);image.raise_for_status()
            assert image.headers['content-type'].startswith('image/png')
        csv=client.get(base+'/jobs/'+job+'/files/results.csv');csv.raise_for_status()
        report=dict(url=args.url,job_id=job,status='passed',multipart_photos=len(uploads),
                    download_bytes=len(archive.content),archive_files=len(names),summary=summary,
                    checks=['private service access','image hashes','multipart photo upload',
                            'async analysis','known synthetic concentrations within 95% PI',
                            'ZIP and CSV downloads','exact automatic CSV features','ROI overlay'])
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
        print(json.dumps({k:v for k,v in report.items() if k!='summary'}),flush=True)


if __name__=='__main__':main()
