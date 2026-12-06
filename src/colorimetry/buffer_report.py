"""Prepare paired-pH overlap inputs from the existing plate image pipeline."""
from pathlib import Path

import numpy as np
import pandas as pd

from .buffer import fit_buffer_correction
from .config import InputError
from .metrics import representative_metrics, pair_metrics
from .pipeline import analyze
from .plate import well_center
from .reporting import begin_run, complete_run, markdown_table, read_table, require_columns


def run_buffer_overlap(settings, fixture, images, layout_path, output, reference_well=None):
    output = Path(output)
    record = begin_run(output,dict(kind='buffer_overlap_plate', reference_well=reference_well,
        coordinate_difference='TAPS - phosphate, matched pH; all wells retained',
        no_control='no implicit frame control; deltaA only with an explicit reference well'),settings)
    layout = read_table(layout_path)
    require_columns(layout,['well','buffer_type','pH','replicate_id'])
    layout['pH'] = pd.to_numeric(layout.pH,errors='raise')
    if layout.well.duplicated().any() or layout.duplicated(['buffer_type','pH','replicate_id']).any():
        raise InputError('Buffer overlap has duplicate well or independent replicate identity')
    for well in layout.well:
        well_center(well,fixture.values)
    layout['composition'] = layout.buffer_type
    layout['repeat'] = layout.groupby(['buffer_type','pH']).cumcount()+1
    # Validate the prescribed 18-well design before reading pixels; no guessed pH.
    fit_buffer_correction(layout.assign(design_coordinate=0.),['design_coordinate'],0.)
    layout['role'] = 'standard'
    analysis = analyze(images,layout,settings,fixture.values,output/'plate')
    wells = analysis.wells.merge(layout[['well','buffer_type','replicate_id']],on='well',validate='one_to_one')
    records = []
    for row in wells.to_dict('records'):
        if row['qc_status']!='reject':
            row.update(representative_metrics(np.array([row['rgb_'+key] for key in 'RGB']),
                                              np.array([row[key] for key in 'XYZ'])))
        records.append(row)
    result = pd.DataFrame(records)
    if reference_well is not None:
        ref = result[result.well.eq(reference_well)]
        if len(ref)!=1 or ref.iloc[0].qc_status=='reject':
            raise InputError('Explicit reference well must be present and accepted')
        for index,row in result[result.qc_status.ne('reject')].iterrows():
            for key,value in pair_metrics(row,ref.iloc[0]).items():
                result.loc[index,key] = value
    result['config_hash'], result['code_commit'] = settings.sha256, record['code_commit']
    result.to_csv(output/'buffer_overlap.csv',index=False)
    # An incomplete/rejected design is never exported as a usable correction input.
    differences = []
    if not result.qc_status.eq('reject').any():
        columns = [key for key in ['u','v','X','Y','Z','L_star','a_star','b_star',
                    'deltaA_rgb_R','deltaA_rgb_G','deltaA_rgb_B','deltaA_xyz_X','deltaA_xyz_Y','deltaA_xyz_Z'] if key in result]
        means = result.groupby(['pH','buffer_type'])[columns].mean()
        for ph in sorted(result.pH.unique()):
            differences.append(dict(pH=ph,**(means.loc[(ph,'TAPS')]-means.loc[(ph,'phosphate')]).to_dict()))
    diff = pd.DataFrame(differences,columns=list(dict.fromkeys(['pH',*[key for row in differences for key in row]])))
    diff.to_csv(output/'paired_differences.csv',index=False)
    (output/'report.md').write_text('# 버퍼 중첩\n\n'+markdown_table(result[['well','buffer_type','pH','replicate_id','qc_status','qc_reason']])+
        '\n\n동일 pH의 TAPS−phosphate 좌표 차이:\n\n'+markdown_table(diff)+
        '\n\n기각 웰을 버리고 보정하지 않습니다. buffer_overlap.csv는 calibrate --buffer-overlap의 입력입니다. '
        '흡광도 보정은 명시한 reference well이 있을 때만 계산합니다.\n',encoding='utf-8')
    complete_run(output,record,dict(layout=layout_path,fixture=fixture.path,
        **{f'image_{i}':path for i,path in enumerate(images)}),stage='BUFFER_OVERLAP')
    return result
