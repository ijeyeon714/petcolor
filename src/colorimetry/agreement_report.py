"""CSV/CLI adapters for the auxiliary agreement and equivalent calculations."""
from pathlib import Path

import numpy as np
import pandas as pd

from .agreement import compare_methods, hplus_equivalent, repeatability, tpa_equivalent
from .config import InputError
from .reporting import begin_run, complete_run, markdown_table, read_table, require_columns


MOLAR_UNITS = {'M', 'mM', 'uM', 'µM', 'μM', 'nM', 'mol/L', 'mmol/L', 'umol/L', 'µmol/L', 'μmol/L', 'nmol/L'}


def options(settings):
    opts = settings.values.get('agreement', {})
    required = ['confidence', 'loa_coverage', 'variance_ratio', 'n_bootstrap', 'seed',
                'max_pairwise_slopes', 'h_per_tpa']
    if not all(key in opts for key in required):
        raise InputError('agreement settings require '+', '.join(required))
    opts = {key: opts[key] for key in required}
    for key in required:
        if isinstance(opts[key], bool) or not isinstance(opts[key], (int, float)) or not np.isfinite(opts[key]):
            raise InputError(f'agreement.{key} must be finite numeric')
    if any(not 0 < opts[key] < 1 for key in ('confidence', 'loa_coverage')):
        raise InputError('agreement confidence/loa_coverage must be between 0 and 1')
    if opts['variance_ratio'] <= 0 or opts['h_per_tpa'] <= 0:
        raise InputError('agreement variance_ratio/h_per_tpa must be positive')
    for key, minimum in [('n_bootstrap', 1000), ('seed', 0), ('max_pairwise_slopes', 3)]:
        if int(opts[key]) != opts[key] or opts[key] < minimum:
            raise InputError(f'agreement.{key} must be an integer >= {minimum}')
        opts[key] = int(opts[key])
    return opts


def _metadata(table, settings):
    require_columns(table, ['dataset', 'synthetic'])
    if (not table.dataset.astype(str).str.lower().eq(str(settings.values['input']['dataset']).lower()).all()
            or not table.synthetic.astype(str).str.lower().eq(str(settings.values['input']['synthetic']).lower()).all()):
        raise InputError('CSV dataset/synthetic status disagrees with the current access gate')


def _start(settings, output, gate, kind):
    opts = options(settings)
    rules = dict(kind=kind, options=opts, gate=gate, difference='y-x',
        deming_lambda='Var(error_y)/Var(error_x)', paired_resampling='independent sample_id, joint x/y',
        failed_bootstraps='retain every draw; failed coefficients contribute [-inf,+inf] to CI',
        passing_bablok='classic positive association; shifted rank; tangent median; exact pair slopes',
        icc='ICC(2,1), two-way random, absolute agreement, single rating; approximate two-sided F CI',
        hplus_equivalent='2*TPA + MHET + 0*BHET; common molar units',
        tpa_equivalent='hplus_equivalent/h_per_tpa',
        excluded='preserve censored/unquantified/QC-failed rows; analyzed complete subset is conditional',
        independence='one independent physical sample per comparison; repeated frames are not subjects')
    return opts, begin_run(output, rules, settings)


def _statistics_markdown(summary):
    """Keep human reports readable; the full ANOVA/coefficient audit stays in CSV."""
    parts = []
    for comparison, group in summary.groupby('comparison_id', sort=True):
        first = group.iloc[0]
        parts.append(f'## 비교 {comparison}: {first.method_y} vs {first.method_x}\n\n'
            f'독립 쌍 {int(first.n_included)}/{int(first.n_total)}, 제외 {int(first.n_excluded)}. '
            f'단위 {first.unit_x}, 작업자 {first.operator_y} vs {first.operator_x}.\n\n')
        display = []
        for _, row in group.iterrows():
            if row.status == 'unavailable':
                display.append(dict(statistic=row.statistic, parameter='', estimate=np.nan,
                                    ci_low=np.nan, ci_high=np.nan, note=row.get('reason', 'unavailable')))
                continue
            if row.statistic == 'bland_altman':
                for key in ('bias', 'loa_low', 'loa_high', 'proportional_slope'):
                    display.append(dict(statistic='Bland–Altman', parameter=key, estimate=row.get(key, np.nan),
                        ci_low=row.get(key+'_ci_low', np.nan), ci_high=row.get(key+'_ci_high', np.nan),
                        note=(f'p={row.get("proportional_p", np.nan):.6g}; {row.proportional_status}'
                              if key == 'proportional_slope' else row.ci_method)))
            elif row.statistic == 'icc_2_1':
                display.append(dict(statistic='ICC(2,1)', parameter='absolute single', estimate=row.icc,
                    ci_low=row.ci_low, ci_high=row.ci_high, note=row.ci_status))
            else:
                for key in ('intercept', 'slope'):
                    display.append(dict(statistic=row.statistic, parameter=key, estimate=row.get(key, np.nan),
                        ci_low=row[key+'_ci_low'], ci_high=row[key+'_ci_high'],
                        note=f'{row.ci_status}; failed draws={int(row.failed_draws)}/{int(row.n_bootstrap)}'))
        parts.append(markdown_table(pd.DataFrame(display))+'\n\n')
    return ''.join(parts)


def run_agreement(settings, pairs_path, output, gate=None, repeatability_path=None):
    """Analyze predeclared comparisons; no blind correspondence file is accepted."""
    output = Path(output)
    opts, record = _start(settings, output, gate, 'agreement')
    table = read_table(pairs_path)
    required = ['comparison_id', 'sample_id', 'method_x', 'method_y', 'unit_x', 'unit_y',
                'status_x', 'status_y', 'qc_x', 'qc_y', 'operator_x', 'operator_y']
    require_columns(table, required)
    _metadata(table, settings)
    if not {'x', 'y'}.issubset(table):
        raise InputError('Pairs CSV requires x,y columns (blank allowed only when excluded)')
    if table.duplicated(['comparison_id', 'sample_id']).any():
        raise InputError('Duplicate independent sample_id in comparison; aggregate repeats explicitly first')
    if not table.unit_x.eq(table.unit_y).all():
        raise InputError('Method comparison requires the same unit on x and y; convert explicitly first')
    if not table[['operator_x', 'operator_y']].isin(['lay', 'researcher', 'none']).all().all():
        raise InputError('operator_x/operator_y must be lay, researcher or none')
    if not table[['qc_x', 'qc_y']].isin(['pass', 'warn', 'fail']).all().all():
        raise InputError('qc_x/qc_y must be pass, warn or fail')
    table['included'] = (table.status_x.eq('quantified') & table.status_y.eq('quantified')
                         & ~table.qc_x.eq('fail') & ~table.qc_y.eq('fail'))
    table['exclusion_reason'] = [';'.join(filter(None, [
        f'x:{r.status_x}' if r.status_x != 'quantified' else '',
        f'y:{r.status_y}' if r.status_y != 'quantified' else '',
        'x:qc_fail' if r.qc_x == 'fail' else '', 'y:qc_fail' if r.qc_y == 'fail' else '']))
        for r in table.itertuples()]
    table['pair_mean'], table['difference_y_minus_x'] = np.nan, np.nan
    rows, draws, unavailable = [], [], False
    for comparison, group in table.groupby('comparison_id', sort=True):
        metadata = ['method_x', 'method_y', 'unit_x', 'unit_y', 'operator_x', 'operator_y']
        if any(group[key].nunique() != 1 for key in metadata):
            raise InputError('Each comparison_id must have fixed methods, units and operator groups')
        usable = group[group.included].sort_values('sample_id')
        x = pd.to_numeric(usable.x, errors='coerce').to_numpy(float)
        y = pd.to_numeric(usable.y, errors='coerce').to_numpy(float)
        if not np.isfinite(x).all() or not np.isfinite(y).all():
            raise InputError('Quantified included pairs must have finite numeric x,y')
        table.loc[usable.index, 'pair_mean'] = (x+y)/2
        table.loc[usable.index, 'difference_y_minus_x'] = y-x
        info = dict(comparison_id=comparison, **group.iloc[0][metadata].to_dict(),
                    n_total=len(group), n_included=len(usable), n_excluded=len(group)-len(usable),
                    lay_vs_researcher={group.operator_x.iloc[0], group.operator_y.iloc[0]} == {'lay', 'researcher'})
        if len(usable) < 3:
            rows.append(dict(info, statistic='all', status='unavailable', reason='fewer than 3 complete independent pairs'))
            unavailable = True
            continue
        fit, audit = compare_methods(x, y, **{k: v for k, v in opts.items() if k != 'h_per_tpa'})
        audit.insert(0, 'comparison_id', comparison)
        # indices refer to this deterministic sample order; preserve the mapping separately.
        audit['sample_order'] = '|'.join(usable.sample_id.astype(str))
        draws.append(audit)
        for name, values in fit.items():
            rows.append(dict(info, statistic=name) | dict(status='available') | values)
            unavailable |= values.get('status') == 'unavailable' or str(values.get('ci_status', '')).startswith('unbounded')
    summary = pd.DataFrame(rows)
    summary.to_csv(output/'agreement.csv', index=False)
    table.to_csv(output/'pairs.csv', index=False)
    bootstrap = (pd.concat(draws, ignore_index=True) if draws else
                 pd.DataFrame(columns=['comparison_id', 'draw', 'indices']))
    bootstrap.to_csv(output/'regression_bootstrap.csv', index=False)
    inputs = dict(pairs=pairs_path)
    cv = pd.DataFrame()
    if repeatability_path is not None:
        rep = read_table(repeatability_path)
        _metadata(rep, settings)
        require_columns(rep, ['method_id', 'concentration_id', 'unit', 'session_id', 'replicate_id', 'status', 'qc_status'])
        if 'value' not in rep or not rep.qc_status.isin(['pass', 'warn', 'fail']).all():
            raise InputError('Repeatability requires value and qc_status pass/warn/fail')
        rep['included'] = rep.status.eq('quantified') & ~rep.qc_status.eq('fail')
        cv_rows = []
        for keys, group in rep.groupby(['method_id', 'concentration_id', 'unit'], sort=True):
            info = dict(zip(['method_id', 'concentration_id', 'unit'], keys))
            try:
                row = repeatability(group[group.included]).iloc[0].to_dict()
                row.update(status='available')
            except InputError as exc:
                row = dict(info, status='unavailable', reason=str(exc))
                unavailable = True
            cv_rows.append(dict(row, n_total=len(group), n_excluded=int((~group.included).sum())))
        cv = pd.DataFrame(cv_rows)
        cv.to_csv(output/'repeatability.csv', index=False)
        rep.to_csv(output/'replicates.csv', index=False)
        inputs['repeatability'] = repeatability_path
    text = ('# 일치도 보조 통계\n\n'+_statistics_markdown(summary)+
            '차이는 y−x. LoA는 관측 차이의 정상분포 범위, CI는 추정 모수의 불확도입니다. '
            'LoA/ICC의 CI는 근사식이며 Passing–Bablok은 양의 연관성 설계에 한정합니다. '
            '구간에 0/1이 포함된다는 사실만으로 동등성·수용성을 선언하지 않습니다.\n\n'
            '검열·QC 기각은 pairs.csv에 보존합니다. 통계는 정량 가능한 완전 쌍에 조건부이며 '
            '범위 밖 농도에 대한 일치도를 입증하지 않습니다. QC warn 행은 표시를 유지해 포함합니다. '
            '부트스트랩은 농도 검량의 예측구간과 별개인 독립 시료 단위 모수 CI입니다.\n\n'
            '원 draw의 모든 퇴화 원인·계수·시료 재표본 인덱스는 regression_bootstrap.csv에 있습니다. '
            'inf는 미식별 신뢰한계이며 생략된 표본이 아닙니다.\n')
    if not cv.empty:
        columns = ['method_id', 'concentration_id', 'unit', 'status', 'mean', 'sd_r', 'sd_R',
                   'cv_r_pct', 'cv_R_pct', 'flags', 'reason']
        text += '\n## 농도별 반복성·세션 간 재현성\n\n'+markdown_table(cv[[c for c in columns if c in cv]])+'\n\nCV_R은 실험실 내 세션 간 재현성이며 실험실 간 재현성을 뜻하지 않습니다.\n'
    (output/'report.md').write_text(text, encoding='utf-8')
    complete_run(output, record, inputs, dataset=settings.values['input']['dataset'],
                 synthetic=settings.values['input']['synthetic'], unavailable=bool(unavailable))
    return summary, bool(unavailable)


def run_equivalents(settings, species_path, output, gate=None):
    output = Path(output)
    opts, record = _start(settings, output, gate, 'hplus-equivalent')
    table = read_table(species_path)
    _metadata(table, settings)
    require_columns(table, ['sample_id', 'unit_tpa', 'unit_mhet', 'unit_bhet',
                            'status_tpa', 'status_mhet', 'status_bhet', 'qc_status'])
    if not {'tpa', 'mhet', 'bhet'}.issubset(table):
        raise InputError('All three species columns are required; do not assume missing species are zero')
    identity = ['sample_id']+(['draw'] if 'draw' in table else [])
    require_columns(table, identity)
    if table.duplicated(identity).any():
        raise InputError('Duplicate species sample/draw identity')
    if 'draw' in table:
        draw = pd.to_numeric(table.draw, errors='coerce')
        if not np.isfinite(draw).all() or (draw < 1).any() or (draw != np.floor(draw)).any():
            raise InputError('draw must be a positive integer identity')
        table['draw'] = draw.astype(np.int64)
        if table.duplicated(identity).any():
            raise InputError('Duplicate species sample/draw identity')
    if not (table.unit_tpa.eq(table.unit_mhet) & table.unit_tpa.eq(table.unit_bhet)
            & table.unit_tpa.isin(MOLAR_UNITS)).all():
        raise InputError('Species require the same declared molar concentration unit')
    if not table.qc_status.isin(['pass', 'warn', 'fail']).all():
        raise InputError('qc_status must be pass, warn or fail')
    good = (table.status_tpa.eq('quantified') & table.status_mhet.eq('quantified')
            & table.status_bhet.eq('quantified') & ~table.qc_status.eq('fail'))
    table['status'] = np.where(good, 'quantified', np.where(table.qc_status.eq('fail'), 'rejected', 'unavailable'))
    table['hplus_equivalent'], table['tpa_equivalent'] = np.nan, np.nan
    table['flags'] = np.where(good, '', 'source_not_quantified_or_qc_rejected')
    species = [pd.to_numeric(table.loc[good, key], errors='coerce').to_numpy(float) for key in ('tpa', 'mhet', 'bhet')]
    table.loc[good, 'hplus_equivalent'] = hplus_equivalent(*species)
    table.loc[good, 'tpa_equivalent'] = tpa_equivalent(*species, opts['h_per_tpa'])
    table['h_per_tpa'] = opts['h_per_tpa']
    table['hplus_unit'] = table.unit_tpa+' H+ equivalent'
    table['tpa_equivalent_unit'] = table.unit_tpa+' TPA equivalent'
    table.to_csv(output/'equivalents.csv', index=False)
    (output/'report.md').write_text('# H⁺ 등가 변환\n\n'+markdown_table(table)+
        '\n\n2·TPA + MHET + 0·BHET, TPA 등가는 이를 설정 h_per_tpa로 나눕니다. '
        '공통 몰 농도 단위의 화학량론적 산 등가이며 자유 [H⁺] 또는 pH가 아닙니다. '
        '세 성분의 동시 draw가 있다면 같은 행으로 입력해야 하며 독립 재섞기를 하지 않습니다. '
        '검열·기각 행은 숫자를 만들지 않고 원 상태와 함께 보존합니다.\n', encoding='utf-8')
    complete_run(output, record, dict(species=species_path), dataset=settings.values['input']['dataset'],
                 synthetic=settings.values['input']['synthetic'])
    return table
