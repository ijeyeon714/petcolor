"""Owner-isolated, chunked original-photo uploads for the CC review UI."""
import hashlib
import json
from pathlib import Path
import secrets
import shutil
import tempfile
import time

from fastapi import Depends, HTTPException, Request
from fastapi.responses import FileResponse

from .config import InputError
from .stage1_inputs import read_worktable, validate_plan
from .stage1_measure import preview_geometry


def register_stage1_routes(app, *, owner, jobs, scratch, read_capped, lookup, write_status,
                           active, lock, executor, worker, maximum_bytes, min_free_bytes=0):
    @app.get('/api/stage1/jobs')
    def recent(user=Depends(owner)):
        records = []
        for path in jobs.glob('*/status.json'):
            try:
                data = json.loads(path.read_text(encoding='utf-8'))
            except (ValueError, OSError):
                continue
            if data.get('owner') == user and data.get('mode') == 'stage1':
                result = data.get('result', {})
                records.append(dict(job_id=data['job_id'], state=data['state'], created_at=data['created_at'],
                    frame_count=result.get('frame_count', data.get('expected_photos')), sample_count=result.get('sample_count')))
        return sorted(records, key=lambda r:r['created_at'], reverse=True)[:10]

    @app.get('/api/stage1/jobs/{job_id}/inputs')
    def original_manifest(job_id: str, user=Depends(owner)):
        folder, data = lookup(job_id, user)
        if data.get('mode') != 'stage1':
            raise HTTPException(404, '1단계 작업을 찾을 수 없습니다.')
        plan = json.loads((folder/'input/stage1.json').read_text(encoding='utf-8'))
        return dict(plan=plan, reference_available=(folder/'input/reference.csv').is_file())

    @app.get('/api/stage1/jobs/{job_id}/sources/{kind}')
    def source_table(job_id: str, kind: str, user=Depends(owner)):
        folder, data = lookup(job_id, user)
        if data.get('mode') != 'stage1' or kind not in ('worksheet', 'reference'):
            raise HTTPException(404, '입력 파일을 찾을 수 없습니다.')
        path = folder/'input'/(kind+'.csv')
        if not path.is_file():
            raise HTTPException(404, '입력 파일을 찾을 수 없습니다.')
        return FileResponse(path, filename=kind+'.csv')

    @app.get('/api/stage1/jobs/{job_id}/sources/{device_id}/{name}')
    def source_photo(job_id: str, device_id: str, name: str, user=Depends(owner)):
        folder, data = lookup(job_id, user)
        if data.get('mode') != 'stage1':
            raise HTTPException(404, '입력 사진을 찾을 수 없습니다.')
        plan = json.loads((folder/'input/stage1.json').read_text(encoding='utf-8'))
        device = next((d for d in plan['devices'] if d['id'] == device_id), None)
        if device is None or name not in {p['name'] for p in device['photos']}:
            raise HTTPException(404, '입력 사진을 찾을 수 없습니다.')
        path = folder/'input/photos'/device_id/name
        if not path.is_file():
            raise HTTPException(404, '입력 사진을 찾을 수 없습니다.')
        return FileResponse(path, filename=name)

    @app.post('/api/stage1/preview')
    async def preview(request: Request, user=Depends(owner)):
        await read_capped(request)
        async with request.form(max_files=1, max_fields=1, max_part_size=64*1024**2) as form:
            photo = form.get('photo')
            if photo is None or not hasattr(photo, 'read'):
                raise HTTPException(400, '좌표를 지정할 원본 사진 한 장을 선택하세요.')
            from .stage1_inputs import safe_name
            try:
                name = safe_name(photo.filename)
                raw = await photo.read()
                with tempfile.TemporaryDirectory(prefix='stage1-preview-', dir=scratch) as folder:
                    path = Path(folder)/name
                    path.write_bytes(raw)
                    result = preview_geometry(path)
                return dict(result, reference_name=name, reference_sha256=hashlib.sha256(raw).hexdigest())
            except (InputError, ValueError, OSError) as exc:
                raise HTTPException(400, str(exc)) from exc

    @app.post('/api/stage1/jobs')
    async def create(request: Request, user=Depends(owner)):
        if shutil.disk_usage(jobs).free < min_free_bytes:
            raise HTTPException(507, '결과 저장 공간이 부족합니다.')
        await read_capped(request)
        async with request.form(max_files=2, max_fields=1, max_part_size=1024**2) as form:
            source = form.get('worksheet')
            if source is None or not hasattr(source, 'read'):
                raise HTTPException(400, '1단계 작업표 CSV를 선택하세요.')
            raw = await source.read()
            if len(raw) > 256*1024:
                raise HTTPException(413, '작업표 CSV는 256KB 이하여야 합니다.')
            try:
                plan = json.loads(str(form.get('plan', '')))
                samples = read_worktable(raw, **plan.get('recipe', {}))
                validate_plan(plan, len(samples))
                if sum(len(d['photos']) for d in plan['devices']) > 200:
                    raise InputError('한 작업에는 원본 사진 최대 200장까지 등록할 수 있습니다.')
                reference = form.get('reference')
                reference_raw = await reference.read() if reference is not None and hasattr(reference, 'read') else None
                if plan.get('reference_basis') == 'measured_xyz' and not reference_raw:
                    raise InputError('절대 보정에는 인쇄한 색상표의 실측 XYZ 기준 CSV가 필요합니다.')
            except (InputError, ValueError, TypeError, KeyError) as exc:
                raise HTTPException(400, str(exc)) from exc
            with lock:
                unfinished = 0
                for file in jobs.glob('*/status.json'):
                    try:
                        previous = json.loads(file.read_text(encoding='utf-8'))
                        unfinished += previous.get('owner') == user and previous.get('state') == 'uploading'
                    except (ValueError, OSError):
                        continue
                if unfinished >= 20:
                    raise HTTPException(429, '완료하지 않은 업로드가 많습니다. 기존 작업을 완료하세요.')
                job = secrets.token_hex(16)
                folder = jobs/job; inputs = folder/'input'; inputs.mkdir(parents=True)
                (inputs/'worksheet.csv').write_bytes(raw)
                (inputs/'stage1.json').write_text(json.dumps(plan, ensure_ascii=False, allow_nan=False), encoding='utf-8')
                if reference_raw:
                    (inputs/'reference.csv').write_bytes(reference_raw)
                data = dict(job_id=job, owner=user, mode='stage1', state='uploading', stage='uploading',
                    message='원본 사진을 나누어 업로드하는 중', received_photos=0,
                    expected_photos=sum(len(d['photos']) for d in plan['devices']),
                    created_at=time.time(), updated_at=time.time())
                write_status(folder, data)
        return {k:v for k,v in data.items() if k != 'owner'}

    @app.post('/api/stage1/jobs/{job_id}/photos')
    async def upload(job_id: str, request: Request, user=Depends(owner)):
        folder, data = lookup(job_id, user)
        if data.get('mode') != 'stage1' or data['state'] != 'uploading':
            raise HTTPException(409, '사진 업로드 단계의 작업이 아닙니다.')
        await read_capped(request)
        async with request.form(max_files=16, max_fields=1, max_part_size=64*1024**2) as form:
            plan = json.loads((folder/'input/stage1.json').read_text(encoding='utf-8'))
            device_id = str(form.get('device_id', ''))
            device = next((d for d in plan['devices'] if d['id'] == device_id), None)
            if device is None:
                raise HTTPException(400, '등록된 기기를 선택하세요.')
            names = {p['name'] for p in device['photos']}
            incoming, seen = [], set()
            for photo in form.getlist('photos'):
                if not hasattr(photo, 'read') or photo.filename not in names or photo.filename in seen:
                    raise HTTPException(400, '등록하지 않은 사진 또는 중복된 파일입니다.')
                seen.add(photo.filename)
                raw = await photo.read()
                incoming.append((photo.filename, raw))
            if not incoming:
                raise HTTPException(400, '업로드할 원본 사진을 선택하세요.')
            with lock:
                # Recheck state after reading the body; submit cannot race a write.
                _, current = lookup(job_id, user)
                if current['state'] != 'uploading':
                    raise HTTPException(409, '이미 분석을 시작한 작업입니다.')
                target = folder/'input/photos'/device_id
                target.mkdir(parents=True, exist_ok=True)
                existing_bytes = sum(p.stat().st_size for p in (folder/'input').rglob('*') if p.is_file())
                additional = sum(len(raw) for name, raw in incoming if not (target/name).exists())
                if existing_bytes + additional > maximum_bytes:
                    raise HTTPException(413, '한 작업의 전체 원본·설정은 160MB 이하여야 합니다.')
                if shutil.disk_usage(jobs).free - additional < min_free_bytes:
                    raise HTTPException(507, '원본을 보관할 여유 공간이 부족합니다.')
                for name, raw in incoming:
                    path = target/name
                    if path.exists() and hashlib.sha256(path.read_bytes()).digest() != hashlib.sha256(raw).digest():
                        raise HTTPException(409, '같은 파일명의 원본 내용이 다릅니다.')
                for name, raw in incoming:
                    path = target/name
                    if not path.exists():
                        path.write_bytes(raw)
                received = len(list((folder/'input/photos').glob('*/*')))
                current.update(received_photos=received, updated_at=time.time(),
                               message=f'원본 사진 {received}/{current["expected_photos"]}장 업로드')
                write_status(folder, current)
        return dict(received_photos=received, expected_photos=current['expected_photos'])

    @app.post('/api/stage1/jobs/{job_id}/run')
    async def run(job_id: str, user=Depends(owner)):
        folder, data = lookup(job_id, user)
        with lock:
            if data.get('mode') != 'stage1' or data['state'] != 'uploading':
                raise HTTPException(409, '원본 업로드 중인 작업만 시작할 수 있습니다.')
            plan = json.loads((folder/'input/stage1.json').read_text(encoding='utf-8'))
            for device in plan['devices']:
                for photo in device['photos']:
                    if not (folder/'input/photos'/device['id']/photo['name']).is_file():
                        raise HTTPException(400, '원본 사진 업로드가 아직 완료되지 않았습니다.')
                ref = folder/'input/photos'/device['id']/device['geometry']['reference_name']
                if hashlib.sha256(ref.read_bytes()).hexdigest() != device['geometry'].get('reference_sha256'):
                    raise HTTPException(400, '좌표 기준 원본의 해시가 일치하지 않습니다. 좌표를 다시 등록하세요.')
            if len(active) >= 6:
                raise HTTPException(429, '분석 대기열이 가득 찼습니다.')
            active.add(job_id)
            data.update(state='queued', stage='queued', message='1단계 보정·검량·기기 비교 대기 중', updated_at=time.time())
            write_status(folder, data)
            executor.submit(worker, folder, data)
        return dict(job_id=job_id, state='queued')
