"""Authenticated, serial background analysis service for the PetColor web UI.

Bind to loopback. A Sites Worker adds the service secret and visitor owner ID.
Use --stdin-config for a session-only secret; no credential files are written.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from datetime import datetime, timezone
import hashlib
import hmac
import io
import json
import logging
from pathlib import Path, PurePosixPath
import re
import secrets
import shutil
import sys
import tempfile
import threading
import time
import zipfile

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, Response

from .config import InputError, file_hash
from .web_bridge import run_bundle
from .web_prepare import (EXAMPLES, example_bundle, inspect_upload, mixing_error, package_synthetic,
                          session_targets)

MAX_UPLOAD = 64 * 1024 * 1024
MAX_EXPANDED = 160 * 1024 * 1024
MAX_DRAFTS = 20
REAL_CAPTURE = Path(__file__).resolve().parents[2]/'inputs/real_capture'
ALLOWED = {'.jpg','.jpeg','.heic','.heif','.png','.yaml','.yml','.json','.csv'}


def unpack_bundle(data, target):
    """Validate every archive entry before writing any; no paths outside the job."""
    try:
        archive = zipfile.ZipFile(io.BytesIO(data))
    except zipfile.BadZipFile as exc:
        raise InputError('유효한 ZIP 입력 패키지가 필요합니다.') from exc
    with archive:
        entries = [i for i in archive.infolist() if not i.is_dir()]
        if len(entries) > 250 or sum(i.file_size for i in entries) > MAX_EXPANDED:
            raise InputError('압축 해제 크기 또는 파일 수 제한을 초과했습니다.')
        seen=set()
        for item in entries:
            name=item.orig_filename
            path=PurePosixPath(name)
            if ('\\' in name or ':' in name or '\x00' in name or item.flag_bits & 1 or path.is_absolute() or '..' in path.parts
                    or name.casefold() in seen or (item.external_attr >> 16) & 0o170000 == 0o120000
                    or path.suffix.lower() not in ALLOWED
                    or any('blind' in part.lower() or part.lower() == 'private' for part in path.parts)):
                raise InputError('허용되지 않는 ZIP 경로·파일 또는 맹검 대응표입니다.')
            seen.add(name.casefold())
        if 'bundle.json' not in seen:
            raise InputError('ZIP 최상위에 bundle.json이 필요합니다.')
        for item in entries:
            out=target/item.filename
            out.parent.mkdir(parents=True,exist_ok=True)
            out.write_bytes(archive.read(item))


def discard_pixel_cache(output):
    """Remove only reproducible measurement arrays, after packaging succeeds."""
    measurement=Path(output)/'measured/measurement'
    for path in measurement.rglob('*.npz'):
        if path.is_file():
            path.unlink()


async def read_capped(request):
    """Enforce a streaming cap before the multipart parser allocates disk/memory."""
    content=bytearray()
    async for chunk in request.stream():
        content.extend(chunk)
        if len(content)>MAX_UPLOAD:
            raise HTTPException(413,'업로드는 총 64 MB까지 가능합니다.')
    request._body=bytes(content)


def create_app(root, service_token, *, demo=None, keep_pixel_arrays=True,
               min_free_bytes=0, real_capture=REAL_CAPTURE):
    root=Path(root).resolve(); root.mkdir(parents=True,exist_ok=True)
    jobs=root/'jobs'; jobs.mkdir(exist_ok=True)
    drafts=root/'drafts'; drafts.mkdir(exist_ok=True)
    scratch=root/'prepare_tmp'; scratch.mkdir(exist_ok=True)
    demo=Path(demo or root/'demo').resolve()
    real_capture=Path(real_capture)
    executor=ThreadPoolExecutor(max_workers=1,thread_name_prefix='petcolor-analysis')
    lock=threading.RLock()
    active=set()
    logger=logging.getLogger('petcolor')
    if len(service_token) < 32:
        raise ValueError('A session service token of at least 32 characters is required')

    @asynccontextmanager
    async def lifespan(app):
        # Record an interrupted job after a service restart; never leave endless spinners.
        for path in jobs.glob('*/status.json'):
            try:
                data=json.loads(path.read_text(encoding='utf-8'))
                if data['state'] in ('queued','running'):
                    data.update(state='failed',stage='interrupted',message='분석 서비스가 재시작되었습니다. 다시 실행해 주세요.')
                    write_status(path.parent,data)
            except (ValueError,KeyError):
                logger.exception('Could not recover job status')
        yield
        executor.shutdown(wait=False,cancel_futures=True)

    app=FastAPI(title='PetColor analysis',docs_url=None,redoc_url=None,openapi_url=None,lifespan=lifespan)

    async def owner(request: Request):
        received=request.headers.get('authorization','').removeprefix('Bearer ')
        if not hmac.compare_digest(received,service_token):
            raise HTTPException(401,'인증되지 않은 요청입니다.')
        user=request.headers.get('x-petcolor-owner','')
        if not user or len(user)>256:
            raise HTTPException(401,'사용자 식별자가 필요합니다.')
        return hashlib.sha256(user.encode()).hexdigest()

    def write_status(folder,data):
        with lock:
            tmp=folder/'status.pending'
            tmp.write_text(json.dumps(data,ensure_ascii=False,allow_nan=False),encoding='utf-8')
            tmp.replace(folder/'status.json')

    def demo_hashes():
        try:
            inventory=json.loads((demo/'inventory.json').read_text(encoding='utf-8'))
            return {i['sha256'] for i in inventory['images']}
        except (OSError,ValueError,KeyError,TypeError):
            return set()

    def draft_records(user):
        records=[]
        for path in drafts.glob('*/draft.json'):
            try:
                record=json.loads(path.read_text(encoding='utf-8'))
            except ValueError:
                continue
            if record.get('owner')==user:
                records.append(record)
        return sorted(records,key=lambda r:r['created_at'],reverse=True)

    def draft_lookup(draft_id,user):
        if not re.fullmatch(r'[a-f0-9]{32}',draft_id) or not (drafts/draft_id/'draft.json').is_file():
            raise HTTPException(404,'준비 초안을 찾을 수 없습니다.')
        record=json.loads((drafts/draft_id/'draft.json').read_text(encoding='utf-8'))
        if record.get('owner')!=user:
            raise HTTPException(404,'준비 초안을 찾을 수 없습니다.')
        return drafts/draft_id,record

    def lookup(job_id,user):
        if not re.fullmatch(r'[a-f0-9]{32}',job_id):
            raise HTTPException(404,'작업을 찾을 수 없습니다.')
        path=jobs/job_id
        with lock:
            if not (path/'status.json').is_file():
                raise HTTPException(404,'작업을 찾을 수 없습니다.')
            data=json.loads((path/'status.json').read_text(encoding='utf-8'))
        if data.get('owner')!=user:
            raise HTTPException(404,'작업을 찾을 수 없습니다.')
        return path,data

    def worker(folder,data):
        def progress(stage,message):
            data.update(state='running',stage=stage,message=message,updated_at=time.time())
            write_status(folder,data)
        try:
            if data.get('mode') in ('stage1', 'stage2'):
                if data['mode'] == 'stage1':
                    from .stage1 import run_stage1
                    summary = run_stage1(folder/'input', folder/'output', progress)
                    progress('package', '보정·4PL·LOD/LOQ·기기 비교·원본 근거를 묶는 중')
                    done = '1단계 분석이 완료되었습니다.'
                else:
                    from .stage2_api import execute_stage2
                    summary = execute_stage2(folder, progress)
                    progress('package', '2단계 튜브 표·대조군 차이·QC·원본 근거를 묶는 중')
                    done = '2단계 탐색 분석이 완료되었습니다.'
                with zipfile.ZipFile(folder/'results.zip', 'w', zipfile.ZIP_DEFLATED) as archive:
                    for path in sorted((folder/'output').rglob('*')):
                        if path.is_file():
                            archive.write(path, path.relative_to(folder/'output').as_posix())
                data.update(state='completed', stage='done', message=done, result=summary,
                            updated_at=time.time(), finished_at=time.time())
                write_status(folder, data)
                return
            table,report_dir,gate=run_bundle(folder/'input',folder/'output',progress)
            progress('package','결과 표·오버레이·중간 CSV를 다운로드 패키지로 묶는 중')
            # JSON conversion maps all missing values to null, never NaN or fake zero.
            columns=[c for c in ['sample_id','container_id','role','qc_status','qc_reason','rejected',
                'report','status','concentration','concentration_unit','pi_lower','pi_upper',
                'pi_lower_report','pi_upper_report','u','v','s','d','flags'] if c in table]
            rows=json.loads(table[columns].to_json(orient='records',force_ascii=False))
            overlays=[]
            for path in sorted((folder/'output/measured/measurement').glob('*tube_overlay.png')):
                overlays.append(str(path.relative_to(folder/'output')).replace('\\','/'))
            completion=json.loads((report_dir/'completion.json').read_text(encoding='utf-8'))
            summary=dict(rows=rows,access=gate['status'],synthetic=gate['status']=='SYNTHETIC',
                pixel_arrays_retained=keep_pixel_arrays,
                concentrations_complete=completion['concentrations_complete'],n_tubes=len(rows),
                n_samples=int(table.role.eq('sample').sum()),n_rejected=int(table.rejected.sum()),
                overlays=overlays,n_frames=len(overlays),unit=rows[0].get('concentration_unit',''),
                created_at=datetime.now(timezone.utc).isoformat(),
                notice='합성 데이터 시연: 실물 정량 성능과 QC 기준은 아직 검증되지 않았습니다.' if gate['status']=='SYNTHETIC' else gate['status'])
            (folder/'output/summary.json').write_text(json.dumps(summary,ensure_ascii=False,allow_nan=False),encoding='utf-8')
            # Convenient stable names while retaining all original audit files.
            for name in ('results.csv','qc_log.csv','report.md'):
                shutil.copyfile(report_dir/name,folder/'output'/name)
            with zipfile.ZipFile(folder/'results.zip','w',zipfile.ZIP_DEFLATED) as z:
                for path in sorted((folder/'output').rglob('*')):
                    # Large debug pixel arrays remain on the server; ship all tables,
                    # distributions, overlays and audit records in the user download.
                    if path.is_file() and path.suffix != '.npz':
                        z.write(path,path.relative_to(folder/'output').as_posix())
                cache_note=('retained on the analysis server' if keep_pixel_arrays else
                            'discarded after packaging; they can be regenerated from retained inputs')
                z.writestr('DOWNLOAD_README.txt','All result tables, distributions, overlays and audit records are included.\nLarge intermediate pixel arrays (*.npz) are '+cache_note+'.\n')
            if not keep_pixel_arrays:
                discard_pixel_cache(folder/'output')
            data.update(state='completed',stage='done',message='분석이 완료되었습니다.',result=summary,
                        updated_at=time.time(),finished_at=time.time())
            write_status(folder,data)
        except Exception as exc:
            logger.exception('Analysis failed: %s',folder.name)
            data.update(state='failed',stage='error',message=str(exc) if isinstance(exc,InputError) else
                        '분석을 완료하지 못했습니다. 입력 형식과 로그를 확인해 주세요.',updated_at=time.time())
            write_status(folder,data)
        finally:
            with lock:
                active.discard(folder.name)

    from .stage1_api import register_stage1_routes
    register_stage1_routes(app, owner=owner, jobs=jobs, scratch=scratch, read_capped=read_capped,
        lookup=lookup, write_status=write_status, active=active, lock=lock, executor=executor,
        worker=worker, maximum_bytes=MAX_EXPANDED, min_free_bytes=min_free_bytes)
    from .stage2_api import register_stage2_routes
    register_stage2_routes(app, owner=owner, jobs=jobs, read_capped=read_capped, lookup=lookup,
        write_status=write_status, active=active, lock=lock, executor=executor, worker=worker,
        maximum_bytes=MAX_EXPANDED, min_free_bytes=min_free_bytes)

    @app.get('/healthz')
    def liveness():
        return dict(status='ok')

    @app.get('/readyz')
    def readiness():
        # No analysis data, paths or credentials are exposed to the health checker.
        if not (demo/'inventory.json').is_file() or not (demo/'demo_bundle.zip').is_file():
            raise HTTPException(503,'not ready')
        try:
            with tempfile.TemporaryFile(dir=jobs) as probe:
                probe.write(b'ready')
                probe.flush()
        except OSError:
            raise HTTPException(503,'not ready') from None
        return dict(status='ready')

    @app.get('/api/health')
    def health(user=Depends(owner)):
        return dict(status='ok',engine='colorimetry 0-9',demo_ready=(demo/'inventory.json').is_file(),
                    retention='분석 서버 작업 저장소에 수동 정리 전까지 보관',
                    pixel_arrays_retained=keep_pixel_arrays,max_upload_mb=64)

    @app.get('/api/demo')
    def demo_info(user=Depends(owner)):
        if not (demo/'inventory.json').is_file():
            raise HTTPException(503,'합성 예제를 준비 중입니다.')
        return json.loads((demo/'inventory.json').read_text(encoding='utf-8'))

    @app.get('/api/demo/{name}')
    def demo_file(name: str,user=Depends(owner)):
        inventory=json.loads((demo/'inventory.json').read_text(encoding='utf-8'))
        allowed={i['name'] for i in inventory['images']}|{'demo_bundle.zip'}
        if name not in allowed:
            raise HTTPException(404,'파일을 찾을 수 없습니다.')
        return FileResponse(demo/name,filename=name if name.endswith('.zip') else None)

    @app.post('/api/jobs')
    async def submit(request: Request,user=Depends(owner)):
        if shutil.disk_usage(jobs).free < min_free_bytes:
            raise HTTPException(507,'결과 저장 공간이 부족합니다. 기존 결과를 내려받고 관리자에게 문의해 주세요.')
        await read_capped(request)
        async with request.form(max_files=25,max_fields=5,max_part_size=MAX_UPLOAD) as form:
            mode=str(form.get('mode','upload'))
            if mode not in ('demo','upload'):
                raise HTTPException(400,'알 수 없는 분석 모드입니다.')
            with lock:
                if len(active)>=6:
                    raise HTTPException(429,'분석 대기열이 가득 찼습니다. 잠시 후 다시 시도해 주세요.')
                if shutil.disk_usage(jobs).free < min_free_bytes:
                    raise HTTPException(507,'결과 저장 공간이 부족합니다. 관리자에게 문의해 주세요.')
                job_id=secrets.token_hex(16); active.add(job_id)
            folder=jobs/job_id; folder.mkdir(); inputs=folder/'input'; inputs.mkdir()
            try:
                bundle=form.get('bundle')
                if mode=='demo':
                    payload=(demo/'demo_bundle.zip').read_bytes()
                elif bundle is not None and hasattr(bundle,'read'):
                    payload=await bundle.read()
                else:
                    raise InputError('사진에 맞는 설정·촬영 로그 ZIP 패키지를 함께 선택해 주세요.')
                unpack_bundle(payload,inputs)
                photos=form.getlist('photos')
                # Overrides must exactly match image names in the source manifest.
                manifest=json.loads((inputs/'bundle.json').read_text(encoding='utf-8'))
                if manifest.get('prepare_example'):
                    raise InputError('검사 시연용 오류 예제 패키지는 분석에 사용할 수 없습니다. 입력 패키지 점검 화면에서만 사용하세요.')
                from .web_bridge import confined
                import yaml
                session_path=confined(inputs,manifest['session'])
                session=yaml.safe_load(session_path.read_text(encoding='utf-8'))
                # Listed images may be supplied separately, but only inside this job folder.
                image_paths=session_targets(inputs,session_path,session['images'])
                if len(image_paths)!=len(session['images']):
                    raise InputError('사진 파일명은 세션 내에서 고유해야 합니다.')
                synthetic=package_synthetic(inputs,manifest)
                known=demo_hashes()
                seen=set()
                for photo in photos:
                    name=photo.filename
                    if name not in image_paths or name in seen:
                        raise InputError('사진 이름이 촬영 로그와 다르거나 중복됩니다: '+str(name))
                    seen.add(name)
                    raw=await photo.read()
                    target=image_paths[name]
                    packaged=file_hash(target) if target.is_file() else None
                    digest=hashlib.sha256(raw).hexdigest()
                    if mode=='demo' and digest!=packaged:
                        raise InputError('합성 예제에는 제공된 합성 사진만 사용할 수 있습니다. 별도 사진은 입력 패키지 모드를 사용하세요.')
                    refusal=mixing_error(synthetic,name,digest,packaged,known)
                    if refusal:
                        raise InputError(refusal)
                    target.parent.mkdir(parents=True,exist_ok=True)
                    target.write_bytes(raw)
                data=dict(job_id=job_id,owner=user,state='queued',stage='queued',message='분석 대기 중',
                          created_at=time.time(),updated_at=time.time(),mode=mode)
                write_status(folder,data)
            except (InputError,ValueError,KeyError,TypeError,OSError,zipfile.BadZipFile) as exc:
                with lock: active.discard(job_id)
                # This folder was created above, immediately under this service's jobs root.
                if folder.parent==jobs and folder.name==job_id:
                    shutil.rmtree(folder)
                raise HTTPException(400,str(exc)) from exc
            executor.submit(worker,folder,data)
            return dict(job_id=job_id,state='queued')

    @app.post('/api/prepare')
    async def prepare(request: Request,user=Depends(owner)):
        """Inspect a package in a private scratch folder; never queue an analysis."""
        await read_capped(request)
        async with request.form(max_files=25,max_fields=5,max_part_size=MAX_UPLOAD) as form:
            dataset=str(form.get('dataset','timeseries')); phase=str(form.get('phase','analysis'))
            save=str(form.get('save',''))=='1'
            bundle=form.get('bundle')
            if bundle is None or not hasattr(bundle,'read'):
                raise HTTPException(400,'검사할 입력 패키지 ZIP을 선택해 주세요.')
            payload=await bundle.read()
            bundle_name=Path(str(bundle.filename or 'bundle.zip')).name[:120]
            photos=[(str(p.filename),await p.read()) for p in form.getlist('photos') if hasattr(p,'read')]
        work=scratch/secrets.token_hex(16); work.mkdir()
        try:
            report=await run_in_threadpool(inspect_upload,work,payload,photos,dataset=dataset,phase=phase,
                                           demo_hashes=demo_hashes())
        except InputError as exc:
            raise HTTPException(400,str(exc)) from exc
        finally:
            # This scratch folder was created above, immediately under this service's prepare root.
            if work.parent==scratch:
                shutil.rmtree(work,ignore_errors=True)
        report['bundle_name']=bundle_name
        if save:
            if not report['draft_savable']:
                raise HTTPException(409,'합성/실물 혼용 또는 안전하지 않은 ZIP은 초안으로 저장할 수 없습니다. 표시된 차단 항목을 먼저 수정해 주세요.')
            with lock:
                if len(draft_records(user))>=MAX_DRAFTS:
                    raise HTTPException(429,f'준비 초안은 사용자별 {MAX_DRAFTS}개까지 저장할 수 있습니다. 기존 초안을 정리한 뒤 다시 시도해 주세요.')
                if shutil.disk_usage(drafts).free < min_free_bytes:
                    raise HTTPException(507,'저장 공간이 부족합니다. 관리자에게 문의해 주세요.')
                draft_id=secrets.token_hex(16); folder=drafts/draft_id; folder.mkdir()
                # The package bytes are kept unchanged; photos are recorded by name and SHA256 only.
                (folder/'bundle.zip').write_bytes(payload)
                report['draft_id']=draft_id
                record=dict(draft_id=draft_id,owner=user,created_at=time.time(),bundle_name=bundle_name,
                            bundle_sha256=hashlib.sha256(payload).hexdigest(),report=report)
                tmp=folder/'draft.pending'
                tmp.write_text(json.dumps(record,ensure_ascii=False,allow_nan=False),encoding='utf-8')
                tmp.replace(folder/'draft.json')
        return report

    @app.get('/api/prepare/drafts')
    def list_drafts(user=Depends(owner)):
        return [dict(draft_id=r['draft_id'],created_at=r['created_at'],bundle_name=r['bundle_name'],
                     status=r['report']['status'],dataset=r['report']['dataset'],phase=r['report']['phase'],
                     counts=r['report']['counts']) for r in draft_records(user)]

    @app.get('/api/prepare/drafts/{draft_id}')
    def get_draft(draft_id,user=Depends(owner)):
        _,record=draft_lookup(draft_id,user)
        return {k:v for k,v in record.items() if k!='owner'}

    @app.get('/api/prepare/drafts/{draft_id}/bundle')
    def draft_bundle(draft_id,user=Depends(owner)):
        folder,record=draft_lookup(draft_id,user)
        return FileResponse(folder/'bundle.zip',media_type='application/zip',filename=record['bundle_name'] or 'bundle.zip')

    @app.get('/api/prepare/examples')
    def list_examples(user=Depends(owner)):
        available=[]
        for name,(label,description) in EXAMPLES.items():
            ready=(real_capture/'config').is_dir() if name=='real_template' else (demo/'demo_bundle.zip').is_file()
            available.append(dict(name=name,label=label,description=description,available=ready,
                                  synthetic=name!='real_template',uses_demo_photos=name!='real_template'))
        return available

    @app.get('/api/prepare/examples/{name}')
    def get_example(name: str,user=Depends(owner)):
        if name not in EXAMPLES:
            raise HTTPException(404,'예제를 찾을 수 없습니다.')
        try:
            data=example_bundle(name,demo,real_capture)
        except (OSError,KeyError,ValueError):
            raise HTTPException(503,'예제를 준비할 원본 양식이 이 서버에 없습니다.') from None
        return Response(data,media_type='application/zip',
                        headers={'content-disposition':f'attachment; filename="{name}.zip"'})

    @app.get('/api/jobs/{job_id}')
    def status(job_id,user=Depends(owner)):
        _,data=lookup(job_id,user)
        return {k:v for k,v in data.items() if k!='owner'}

    @app.get('/api/jobs/{job_id}/download')
    def download(job_id,user=Depends(owner)):
        folder,data=lookup(job_id,user)
        if data['state']!='completed':
            raise HTTPException(409,'완료된 분석만 다운로드할 수 있습니다.')
        return FileResponse(folder/'results.zip',media_type='application/zip',filename=f'petcolor-{job_id[:8]}.zip')

    @app.get('/api/jobs/{job_id}/files/{name:path}')
    def result_file(job_id,name,user=Depends(owner)):
        folder,data=lookup(job_id,user)
        allowed={'results.csv','qc_log.csv','report.md','summary.json'}|set(data.get('result',{}).get('overlays',[]))
        if data.get('mode') == 'stage1':
            allowed |= {'measurements.csv', 'frame_qc.csv', 'frame_qc.json', 'curves.json', 'device_agreement.json',
                        'curves_and_qc.png', 'REPORT.txt', 'completion.json'}
        if data.get('mode') == 'stage2':
            # Only names the stage-two worker listed from its own output folder.
            allowed |= set(data.get('result', {}).get('files', []))
        if name not in allowed or data['state']!='completed':
            raise HTTPException(404,'결과 파일을 찾을 수 없습니다.')
        path=folder/'output'/name
        return FileResponse(path,filename=Path(name).name if path.suffix!='.png' else None)

    return app


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=Path('outputs/web_runtime'))
    parser.add_argument('--port',type=int,default=8765)
    parser.add_argument('--host',default='127.0.0.1')
    parser.add_argument('--stdin-config',action='store_true')
    args=parser.parse_args()
    if args.stdin_config:
        # Disable terminal echo before requesting credentials from the tool session.
        if sys.platform=='win32' and sys.stdin.isatty():
            import ctypes, msvcrt
            handle=msvcrt.get_osfhandle(sys.stdin.fileno())
            mode=ctypes.c_ulong()
            ctypes.windll.kernel32.GetConsoleMode(handle,ctypes.byref(mode))
            ctypes.windll.kernel32.SetConsoleMode(handle,mode.value & ~4)
        print('Ready for runtime JSON on stdin (input is hidden).',flush=True)
        token=json.loads(sys.stdin.readline())['service_token']
    else:
        import os
        token=os.environ.get('PETCOLOR_SERVICE_TOKEN','')
    import uvicorn
    uvicorn.run(create_app(args.root,token),host=args.host,port=args.port,log_level='info')


if __name__=='__main__':
    main()
