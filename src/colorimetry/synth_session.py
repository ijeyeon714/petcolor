"""Known-truth same-session dark/flat bursts for milestone-two integration tests."""

from copy import deepcopy
from datetime import datetime, timedelta, timezone
from pathlib import Path
import json
import shutil

import colour
import numpy as np
import pandas as pd
from PIL import Image
import yaml

from .config import InputError, Settings, load_settings, file_hash
from .synth import camera_matrix, embedded_profile
from .synth_tubes import generate_tubes


def generate_session(output: Path, settings: Settings, fixture: dict, samples: Path,
                     input_format: str, report_ready: bool = False) -> Path:
    """Generate tube scenes and physically matched calibration exposures."""
    if input_format not in ('jpeg_heif','raw'):
        raise InputError('합성 세션은 jpeg_heif/raw를 지원합니다.')
    generate_tubes(output, settings, fixture, samples, raw=input_format == 'raw')
    values = deepcopy(load_settings(output/'photometry.yaml').values)
    values['input'].update(format=input_format, bit_depth=8 if input_format == 'jpeg_heif' else 'from_metadata')
    cfg = values['synth_tubes']
    matrix = np.linalg.solve(np.asarray(cfg['camera_response']), camera_matrix(values['synth']['color_space']))
    whites = []
    for temperature in (cfg['temperature_K'],cfg['reference_temperature_K']):
        xyz = colour.sd_to_XYZ(colour.sd_blackbody(temperature))
        whites.append((xyz/xyz[1]) @ np.linalg.inv(matrix))
    gain = whites[0]/whites[1]
    height,width = fixture['canvas']['height'],fixture['canvas']['width']
    yy,xx = np.indices((height,width))
    radial = ((xx-width/2)/(width/2))**2+((yy-height/2)/(height/2))**2
    flat = np.broadcast_to(np.full(3,cfg['background']) @ cfg['camera_response'],(height,width,3)).copy()
    flat *= cfg['exposure']*gain*(1-cfg['vignette']*radial[...,None]/2)
    flat += cfg['dark_offset']
    dark = np.full_like(flat,cfg['dark_offset'])
    rng = np.random.default_rng(values['synth']['seed'])
    paths: dict[str,list[str]] = {'dark':[], 'flat':[]}
    for role, base in (('dark',dark),('flat',flat)):
        for index in range(values['burst_n']):
            signal = base.copy()
            if cfg['poisson_peak'] > 0:
                signal = rng.poisson(np.maximum(signal,0)*cfg['poisson_peak'])/cfg['poisson_peak']
            signal += rng.normal(0,cfg['gaussian_sd'],signal.shape)
            stem = f'{role}_{index+1:03d}'
            if input_format == 'raw':
                sensor = np.empty((height,width),np.uint16)
                for y, row in enumerate(((0,1),(1,2))):
                    for x, channel in enumerate(row):
                        # Preserve below-black noise; clip only to the sensor storage range.
                        values_dn = cfg['raw_black']+signal[y::2,x::2,channel]*(cfg['raw_white']-cfg['raw_black'])
                        sensor[y::2,x::2] = np.rint(np.clip(values_dn,0,cfg['raw_white']))
                name = stem+'.npy'
                np.save(output/name,sensor)
                (output/(stem+'.json')).write_text(json.dumps({'synthetic':True,
                    'pattern':[['R','G'],['G','B']], 'black':[[cfg['raw_black']]*2]*2,
                    'white':[[cfg['raw_white']]*2]*2}),encoding='utf-8')
            else:
                encoded = np.clip(signal,0,1)**values['synth']['tone_power']
                mean = encoded.mean(axis=-1,keepdims=True)
                encoded = np.clip(mean+values['synth']['saturation_gain']*(encoded-mean),0,1)
                rgb = np.rint(colour.models.eotf_inverse_sRGB(encoded)*255).astype(np.uint8)
                name = stem+'.jpg'
                Image.fromarray(rgb).save(output/name,quality=values['synth']['jpeg_quality'],
                    subsampling=0,icc_profile=embedded_profile(values['synth']['color_space']))
            paths[role].append(name)
    values['darkflat'].update(enabled=True,flat_blur_sigma_px=cfg['flat_blur_sigma_px'])
    values['capture_log'] = dict(label_year=2026,experiment_codes={'SYN':'Synthetic validation'},
                                condition_codes={'NEG':'Synthetic negative','ACT':'Synthetic active','HEAT':'Synthetic heat'},
                                apply_evaporation_correction=False)
    (output/'photometry.yaml').write_text(yaml.safe_dump(values,allow_unicode=True,sort_keys=False),encoding='utf-8')
    extension = '.npy' if input_format == 'raw' else '.jpg'
    manifest = {'session_id':'SYNTHETIC_V0_SESSION','synthetic':True,'input_format':input_format,
        'jpeg_response_locked':True,'images':[f'tubes_{i+1:03d}{extension}' for i in range(values['burst_n'])],**paths}
    if report_ready:
        names = []
        for index, source in enumerate(manifest['images']):
            name = f'20261015_S01_F{index+1:03d}_1{extension}'
            shutil.copyfile(output/source, output/name)
            if input_format == 'raw':
                shutil.copyfile((output/source).with_suffix('.json'), (output/name).with_suffix('.json'))
            names.append(name)
        manifest.update(session_id='S01', images=names)
    path = output/'session.yaml'
    path.write_text(yaml.safe_dump(manifest,sort_keys=False),encoding='utf-8')
    sample_table = pd.read_csv(samples,dtype={'sample_id':str})
    role_map = {'neg':('control_neg','NEG'), 'active':('sample','ACT'), 'heat':('control_heat','HEAT')}
    start = datetime(2026,10,15,9,tzinfo=timezone(timedelta(hours=9)))
    records = []
    for index,name in enumerate(manifest['images']):
        for row in sample_table.itertuples():
            if row.role not in role_map:
                raise InputError('Synthetic session role must be neg, active or heat')
            role,code = role_map[row.role]
            records.append(dict(image=name,slot=row.slot,sample_id=row.sample_id,direction='0',burst_id='SYNTH_1',
                role=role,label=f'1015-SYN-{code}-06-{row.slot}',container_id=row.sample_id,
                mass_before_g=10.,mass_after_g=9.9,incubator_position=f'SYNTH_{row.slot}',
                enzyme_added_at=start.isoformat() if role != 'control_neg' else '',buffer_added_at=start.isoformat(),
                aliquot_at=(start+timedelta(hours=6)).isoformat(),
                indicator_added_at=(start+timedelta(hours=6,seconds=5)).isoformat(),
                captured_at=(start+timedelta(hours=6,seconds=35+index)).isoformat(),
                sample_temperature_c=25.,room_temperature_c=25.,
                session_id=manifest['session_id'],frame_id=f'F{index+1:03d}',
                operator='SYNTHETIC_GENERATOR',tube_lot='SYNTHETIC_LOT',notes='Synthetic evidence only',
                treatment_group='SYNTHETIC_ACTIVE' if role == 'sample' else ''))
    pd.DataFrame(records).to_csv(output/'tube_layout.csv',index=False)
    provenance_path = output/'provenance.json'
    provenance = json.loads(provenance_path.read_text(encoding='utf-8'))
    provenance.update(stage='MILESTONE_2_SYNTHETIC_SESSION', session_hash=file_hash(path),
                      config_hash=file_hash(output/'photometry.yaml'))
    provenance_path.write_text(json.dumps(provenance,ensure_ascii=False,indent=2),encoding='utf-8')
    return path
