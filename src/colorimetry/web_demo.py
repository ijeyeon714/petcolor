"""Generate a self-contained synthetic upload bundle, not canned predictions."""
from copy import deepcopy
import json
from pathlib import Path
import shutil
import zipfile

import numpy as np
import pandas as pd
from scipy.stats import trim_mean
import yaml

from .config import load_settings, file_hash
from .metrics import representative_metrics, pair_metrics
from .reporting import read_table
from .synth import camera_matrix
from .synth_session import generate_session


ROOT = Path.cwd() if (Path.cwd()/'config/photometry.yaml').is_file() else Path(__file__).resolve().parents[2]


def create_demo(output):
    """Independent ideal CC equations plus actual JPEG sample processing.

    All chemical descriptors, uncertainty and images here are synthetic examples.
    Sample truth is stored only in demo_truth.json, never used by run_bundle.
    """
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    values = deepcopy(load_settings(ROOT/'config/photometry.yaml').values)
    values['input'].update(synthetic=True, dataset='synthetic')
    values['calibration'].update(concentration_unit='uM TPA equivalent', standard_matrix_id='std')
    values['matrix']['descriptors'] = {'std': dict(storage_buffer_frac_pct=.5, dmso_pct=0.,
        ethanol_pct=1., indicator_composition='SYNTHETIC EXAMPLE', indicator_volume_uL=10.,
        dilution_factor=2., reaction_buffer_type='SYNTHETIC TAPS', reaction_buffer_pH=7.6, filtered=False)}
    cfg = output/'seed.yaml'
    cfg.write_text(yaml.safe_dump(values, allow_unicode=True, sort_keys=False), encoding='utf-8')
    generate_session(output, load_settings(cfg), load_settings(ROOT/'config/fixture.yaml').values,
                     ROOT/'config/synthetic_tubes.csv', 'jpeg_heif', report_ready=True)
    radius = values['synth_tubes']['geometry']['radius']
    transverse = np.arange(-int(radius*values['tubes']['width_fraction']),
                           int(radius*values['tubes']['width_fraction'])+1)/radius
    chord = np.sqrt(1-transverse**2)
    base = np.asarray(values['synth_tubes']['base_rgb'])
    absorption = np.asarray(values['synth_tubes']['absorption_per_uM'])
    matrix = camera_matrix(values['synth']['color_space'])
    camera = np.asarray(values['synth_tubes']['camera_response'])
    def ideal(c):
        rgb = trim_mean(base*np.exp(-c*chord[:,None]*absorption), .2, axis=0)
        return representative_metrics(rgb@camera/camera.sum(0), rgb@matrix)
    control = ideal(0)
    features = ['u', 'v', 'deltaA_rgb_R', 'deltaA_rgb_G', 'deltaA_rgb_B']
    levels = read_table(ROOT/'config/synthetic_demo_concentrations.csv')
    common = dict(frame_id='SYNTHETIC_IDEAL', session_id='SYNTHETIC_CC', matrix_id='std',
                  dataset='calibration', synthetic=True)
    rows=[]
    rng=np.random.default_rng(1019)
    for level in levels.itertuples():
        record=ideal(float(level.nominal)); record.update(pair_metrics(record,control))
        for rep in range(3):
            rows.append(dict(common, **{key:record[key] for key in features},
                observation_id=f'{level.concentration_id}-{rep}', concentration_id=level.concentration_id))
    cal=pd.DataFrame(rows)
    cal[['u','v']]+=rng.normal(0,.00003,(len(cal),2))
    b=ideal(0)
    blank=pd.DataFrame([dict(common, blank_id=f'b{i:02}', u=b['u']+rng.normal(0,.00002),
        v=b['v']+rng.normal(0,.00002)) for i in range(20)])
    cal.to_csv(output/'cc_observations.csv',index=False)
    blank.to_csv(output/'blank.csv',index=False)
    levels.to_csv(output/'concentrations.csv',index=False)
    physical=read_table(ROOT/'config/synthetic_tubes.csv')
    pd.DataFrame([dict(sample_id=r.sample_id, reposition_n=20,
        reposition_sd_source='independent_repositioning', u_reposition_sd=.0007,
        v_reposition_sd=.0007) for r in physical[physical.role.eq('active')].itertuples()]).to_csv(
        output/'repositioning.csv',index=False)
    manifest=dict(schema_version=1, config='photometry.yaml', fixture='fixture.yaml',
        session='session.yaml', capture_log='tube_layout.csv', calibration_data='cc_observations.csv',
        concentrations='concentrations.csv', blank='blank.csv', repositioning='repositioning.csv',
        matrix_id='std', exploratory=False, final_eval=False)
    (output/'bundle.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    (output/'demo_truth.json').write_text(physical.to_json(orient='records'),encoding='utf-8')
    session=yaml.safe_load((output/'session.yaml').read_text(encoding='utf-8'))
    files=['bundle.json','photometry.yaml','fixture.yaml','reference.csv','session.yaml','tube_layout.csv',
           'cc_observations.csv','concentrations.csv','blank.csv','repositioning.csv',
           *session['images'], *session['dark'], *session['flat']]
    archive=output/'demo_bundle.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for name in files:
            z.write(output/name,name)
    inventory=dict(images=[dict(name=name,sha256=file_hash(output/name)) for name in session['images']],
                   synthetic=True, unit='uM TPA equivalent', known={'SYNTH_A':20,'SYNTH_B':40},
                   note='합성 전용. 독립 실물 정확도·QC 임계값 검증을 대신하지 않습니다.')
    (output/'inventory.json').write_text(json.dumps(inventory,ensure_ascii=False,indent=2),encoding='utf-8')
    return inventory
