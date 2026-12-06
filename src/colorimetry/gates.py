"""CO2 drift and post-indicator timing gates in measured metric units."""
import numpy as np
import pandas as pd
from scipy.stats import linregress

from .calibration import numeric
from .config import InputError
from .reporting import begin_run, complete_run, markdown_table, read_table, require_columns, write_json


def threshold(value, name):
    if value is None or value == 'TBD':
        return None
    if type(value) not in (int,float) or not np.isfinite(value) or value < 0:
        raise InputError(f'{name} must be a nonnegative number or TBD')
    return float(value)


def metric_table(table, time_column):
    require_columns(table,[time_column,'container_id','metric','value','unit'])
    result = table.copy()
    result[time_column] = numeric(result[time_column],1)
    result['value'] = numeric(result.value,1)
    if result.duplicated([time_column,'container_id','metric']).any():
        raise InputError('Duplicate vessel/time/metric: frames are not independent containers')
    if result.groupby('metric').unit.nunique().gt(1).any():
        raise InputError('Mixed units for the same metric')
    if 'true_concentration' in result:
        raise InputError('Blind truth must be kept in a separate correspondence file')
    if 'qc_status' in result and result.qc_status.isin(['reject','rejected','fail']).any():
        raise InputError('Rejected gate observations cannot be silently dropped')
    return result


def co2_drift(table, pilot, options):
    data = metric_table(table,'time_h')
    require_columns(data,['role'])
    require_columns(pilot,['metric','expected_signal','unit'])
    if not data.role.isin(['sample','reference']).all() or pilot.metric.duplicated().any():
        raise InputError('CO2 requires sample/reference roles and one pilot signal per metric')
    if set(pilot.metric) != set(data.metric):
        raise InputError('Pilot signals must match all gate metrics')
    samples_only = data[data.role.eq('sample')]
    if samples_only.groupby(['metric','container_id']).time_h.nunique().gt(1).any():
        raise InputError('CO2 timepoints require independent vessels, not repeated sampling of the same container')
    rows, summaries = [], []
    keys = dict(max_drift_fraction='drift_fraction',max_container_sd_fraction='container_sd_fraction',
                max_slope_fraction_per_h='slope_fraction_per_h',max_reference_difference_fraction='reference_difference_fraction')
    limits = {key:threshold(options.get(key,'TBD'),key) for key in keys}
    for metric,group in data.groupby('metric',sort=False):
        p = pilot[pilot.metric.eq(metric)].iloc[0]
        signal = float(p.expected_signal)
        if not np.isfinite(signal) or signal <= 0 or p.unit != group.unit.iloc[0]:
            raise InputError('Pilot expected signal must be positive and in the same metric units')
        if set(group.time_h) != {0.,3.,6.,12.}:
            raise InputError('CO2 drift requires timepoints 0/3/6/12 h')
        local = []
        for time,part in group.groupby('time_h',sort=True):
            samples,reference = part[part.role.eq('sample')],part[part.role.eq('reference')]
            if len(samples)!=3 or reference.empty:
                raise InputError('Each CO2 timepoint requires three independent sample vessels and a reference')
            row = dict(metric=metric,unit=p.unit,time_h=float(time),containers=3,
                       mean=float(samples.value.mean()),container_sd=float(samples.value.std(ddof=1)),
                       reference_n=len(reference),reference_mean=float(reference.value.mean()),
                       reference_difference=float(samples.value.mean()-reference.value.mean()))
            # Concentration is independent bounded calibration output, not a linear unit conversion.
            if {'concentration','concentration_status','concentration_unit'}.issubset(part):
                usable = part.concentration_status.eq('quantified').all()
                row['concentration_summary_status'] = 'available' if usable else 'CENSORED_OR_UNAVAILABLE'
                if usable:
                    if part.concentration_unit.nunique()!=1:
                        raise InputError('Mixed concentration units')
                    sv,rv = numeric(samples.concentration,1),numeric(reference.concentration,1)
                    row.update(concentration_mean=float(sv.mean()),concentration_container_sd=float(sv.std(ddof=1)),
                               concentration_reference_difference=float(sv.mean()-rv.mean()),
                               concentration_unit=str(part.concentration_unit.iloc[0]))
            local.append(row)
        frame = pd.DataFrame(local)
        trend = linregress(frame.time_h,frame['mean'])
        reference_trend = linregress(frame.time_h,frame.reference_difference)
        summary = dict(metric=metric,unit=p.unit,expected_signal=signal,
                       max_abs_drift=float(np.max(np.abs(frame['mean']-frame['mean'].iloc[0]))),
                       max_container_sd=float(frame.container_sd.max()),
                       slope_per_h=float(trend.slope),slope_stderr=float(trend.stderr),
                       reference_difference_slope_per_h=float(reference_trend.slope),
                       max_abs_reference_difference=float(frame.reference_difference.abs().max()))
        if 'concentration_summary_status' in frame:
            summary['concentration_summary_status']='CENSORED_OR_UNAVAILABLE'
            if frame.concentration_summary_status.eq('available').all():
                if frame.concentration_unit.nunique()!=1:
                    raise InputError('Concentration units must agree across all timepoints')
                summary.update(concentration_summary_status='available',
                               concentration_unit=str(frame.concentration_unit.iloc[0]),
                               concentration_max_abs_drift=float(np.max(np.abs(frame.concentration_mean-frame.concentration_mean.iloc[0]))),
                               concentration_max_container_sd=float(frame.concentration_container_sd.max()),
                               concentration_slope_per_h=float(linregress(frame.time_h,frame.concentration_mean).slope),
                               concentration_max_abs_reference_difference=float(frame.concentration_reference_difference.abs().max()))
        summary.update(drift_fraction=summary['max_abs_drift']/signal,
                       container_sd_fraction=summary['max_container_sd']/signal,
                       slope_fraction_per_h=abs(summary['slope_per_h'])/signal,
                       reference_difference_fraction=summary['max_abs_reference_difference']/signal)
        failed = [key for key,statistic in keys.items() if limits[key] is not None and
                  summary[statistic]>limits[key]+max(1.,abs(limits[key]))*1e-12]
        summary['container_sd_below_signal'] = summary['max_container_sd'] < signal
        if not summary['container_sd_below_signal']:
            failed.append('container_sd_must_be_below_expected_signal')
        missing = [key for key in keys if limits[key] is None]
        summary.update(verdict='FAIL' if failed else 'INDETERMINATE' if missing else 'PASS',
                       failed_criteria=';'.join(failed),unresolved_thresholds=';'.join(missing))
        rows.extend(local)
        summaries.append(summary)
    return pd.DataFrame(rows),pd.DataFrame(summaries)


def intersection(intervals, other):
    return [(max(a,c),min(b,d)) for a,b in intervals for c,d in other if max(a,c)<=min(b,d)]


def time_color(table,blank,options,n_seconds=None):
    data = metric_table(table,'time_s')
    require_columns(data,['frame_id'])
    if data.groupby('frame_id').time_s.nunique().gt(1).any():
        raise InputError('One frame cannot represent multiple capture times')
    require_columns(blank,['blank_id','metric','value','unit'])
    if blank.duplicated(['blank_id','metric']).any() or set(blank.metric)!=set(data.metric):
        raise InputError('Timing blanks must uniquely identify each observation and match all metrics')
    data['time_s'] = numeric(data.time_s,1)
    if np.any((data.time_s<0)|(data.time_s>600)):
        raise InputError('time-color frames must lie within 0..600 seconds')
    tau = threshold(options.get('noise_comparison_seconds',1.),'noise_comparison_seconds')
    gap_limit = threshold(options.get('max_gap_s','TBD'),'max_gap_s')
    if tau is None or tau<=0 or gap_limit==0:
        raise InputError('Positive noise comparison duration and max gap required')
    if n_seconds in (None,'TBD'):
        n_seconds = None
    else:
        n_seconds = threshold(n_seconds,'N_sec')
    curves,segments,candidates,summaries = [],[],[],[]
    common = [(5.,595.)]
    for metric,group in data.groupby('metric',sort=False):
        b = blank[blank.metric.eq(metric)]
        if len(b)<2 or not b.unit.eq(group.unit.iloc[0]).all():
            raise InputError('At least two independent blank values in matching metric units required')
        sigma = float(np.std(numeric(b.value,1),ddof=1))
        if sigma<=0:
            raise InputError('ZERO_BLANK_NOISE_UNRESOLVED')
        times = np.sort(group.time_s.unique())
        if len(times)<3:
            raise InputError('At least three timing frames required')
        vessels = sorted(group.container_id.unique())
        values = group.pivot(index='time_s',columns='container_id',values='value').reindex(index=times,columns=vessels)
        if values.isna().any().any():
            raise InputError('Every timing vessel must be observed at every timepoint')
        array = values.to_numpy(float)
        slope = np.diff(array,axis=0)/np.diff(times)[:,None]
        max_slope = np.max(np.abs(slope),axis=1)
        # Comparing a derivative to an SD directly would mix units; tau is explicit.
        stable = max_slope*tau<=sigma
        if gap_limit is not None:
            stable &= np.diff(times)<=gap_limit
        for i,time in enumerate(times):
            curves.append(dict(metric=metric,unit=group.unit.iloc[0],time_s=time,mean=float(array[i].mean()),
                               container_sd=float(array[i].std(ddof=1)) if len(vessels)>1 else np.nan,
                               containers=len(vessels),blank_sd=sigma))
        for i in range(len(times)-1):
            segments.append(dict(metric=metric,start_s=times[i],end_s=times[i+1],max_abs_slope_per_s=max_slope[i],
                                 noise_comparison_seconds=tau,change_over_noise_interval=max_slope[i]*tau,
                                 blank_sd=sigma,stable=bool(stable[i])))
        # Evaluate candidate N on a declared one-second grid, with N±5 entirely observed.
        # A point is accepted only if all underlying segments and every vessel pass.
        grid = np.arange(np.ceil(times[0]+5),np.floor(times[-1]-5)+1)
        good,changes = [],[]
        for n in grid:
            covered = (times[:-1]<n+5)&(times[1:]>n-5)
            # Include internal knots: a transient may cancel between the two window endpoints.
            eval_t = np.r_[n-5,times[(times>n-5)&(times<n+5)],n,n+5]
            deviations = []
            for j in range(len(vessels)):
                at_n = np.interp(n,times,array[:,j])
                deviations.append(np.max(np.abs(np.interp(eval_t,times,array[:,j])-at_n)))
            change = float(max(deviations))
            changes.append(change)
            good.append(bool(covered.any() and stable[covered].all() and change<=sigma))
        intervals = []
        accepted = grid[np.array(good,dtype=bool)]
        if len(accepted):
            splits = np.split(accepted,np.flatnonzero(np.diff(accepted)>1)+1)
            intervals = [(float(part[0]),float(part[-1])) for part in splits]
            for start,end in intervals:
                mask = (grid>=start)&(grid<=end)
                candidates.append(dict(metric=metric,start_N_s=start,end_N_s=end,grid_step_s=1.,
                                       max_change_N_plus_minus_5_s=float(np.max(np.array(changes)[mask])),
                                       blank_sd=sigma,decision='HUMAN_CONFIRMATION_REQUIRED'))
        common = intersection(common,intervals)
        summary = dict(metric=metric,unit=group.unit.iloc[0],blank_n=len(b),blank_sd=sigma,
                       candidate_intervals=len(intervals),verdict='INDETERMINATE' if gap_limit is None else 'PASS' if intervals else 'FAIL',
                       reason='max_gap_s is TBD' if gap_limit is None else 'candidate N exists' if intervals else 'no stable N window',
                       complete_0_to_10min=bool(times[0]==0 and times[-1]==600))
        if n_seconds is not None:
            if n_seconds-5<times[0] or n_seconds+5>times[-1]:
                summary.update(configured_N_s=n_seconds,configured_N_status='OUTSIDE_OBSERVED_WINDOW')
            else:
                eval_t = np.r_[n_seconds-5,times[(times>n_seconds-5)&(times<n_seconds+5)],n_seconds+5]
                change = max(float(np.max(np.abs(np.interp(eval_t,times,array[:,j])-np.interp(n_seconds,times,array[:,j])))) for j in range(len(vessels)))
                summary.update(configured_N_s=n_seconds,configured_N_max_change=change,
                               configured_N_status='PROPOSED_STABLE' if any(a<=n_seconds<=b for a,b in intervals) else 'NOT_STABLE')
        summaries.append(summary)
    for start,end in common:
        candidates.append(dict(metric='ALL_METRICS',start_N_s=start,end_N_s=end,grid_step_s=1.,
                               decision='HUMAN_CONFIRMATION_REQUIRED'))
    return (pd.DataFrame(curves),pd.DataFrame(segments),
            pd.DataFrame(candidates,columns=['metric','start_N_s','end_N_s','grid_step_s','max_change_N_plus_minus_5_s','blank_sd','decision']),
            pd.DataFrame(summaries),common)


def run_gate(kind,settings,data_path,auxiliary_path,output,access=None):
    config = settings.values
    if str(config['input']['dataset']).lower()=='validation':
        raise InputError('Gate development cannot inspect Validation')
    options = config.get('gates',{}).get(kind,{})
    rules = dict(kind=kind,options=options,
                 unit_policy='pilot/blank and measurements must have identical metric units',
                 time_color_noise_comparison='abs(slope) * noise_comparison_seconds <= blank SD',
                 N_policy='observed interpolation only, one-second candidate grid, N±5 max deviation <= blank SD',
                 N_sec=config['acquisition'].get('N_sec','TBD'))
    record = begin_run(output,rules,settings)
    data,auxiliary = read_table(data_path),read_table(auxiliary_path)
    for table in (data,auxiliary):
        require_columns(table,['dataset','synthetic'])
        if table.dataset.str.lower().eq('validation').any():
            raise InputError('Gate development cannot inspect Validation rows')
        if not table.synthetic.astype(str).str.lower().eq(str(config['input']['synthetic']).lower()).all():
            raise InputError('Synthetic/real mismatch')
        if 'true_concentration' in table or ('qc_status' in table and table.qc_status.isin(['reject','rejected','fail']).any()):
            raise InputError('Rejected or blind-truth rows cannot enter gate development')
    if kind=='co2-drift':
        curve,summary = co2_drift(data,auxiliary,options)
        curve.to_csv(output/'timepoints.csv',index=False)
        common = None
    elif kind=='time-color':
        curve,segments,candidates,summary,common = time_color(data,auxiliary,options,rules['N_sec'])
        curve.to_csv(output/'curves.csv',index=False)
        segments.to_csv(output/'segments.csv',index=False)
        candidates.to_csv(output/'N_candidates.csv',index=False)
    else:
        raise InputError('Unknown gate')
    verdict = 'FAIL' if summary.verdict.eq('FAIL').any() else 'INDETERMINATE' if summary.verdict.eq('INDETERMINATE').any() else 'PASS'
    if kind=='time-color' and not common and verdict=='PASS':
        verdict='FAIL'
    summary['rule_hash']=record['rule_hash']
    summary['config_hash']=settings.sha256
    summary.to_csv(output/'summary.csv',index=False)
    write_json(output/'decision.json',dict(verdict=verdict,common_N_intervals=common,rule_hash=record['rule_hash']))
    report=f'# {kind} 게이트\n\n판정: **{verdict}**\n\n'
    report+=markdown_table(summary)+'\n\n'+markdown_table(curve)+'\n\n'
    if kind=='time-color':
        report+= 'N 후보는 사람의 확정이 필요합니다. 기울기×명시한 비교 시간과 blank SD를 같은 단위로 비교했고, N±5초 안의 중간 시점 변화도 검사했습니다. 실제 촬영 간격 밖 곡선 형상은 확인되지 않습니다.\n\n'
        report+=markdown_table(candidates)+'\n\n'
    else:
        report+='SD는 프레임 수가 아닌 같은 시점의 독립 용기 3개로 계산합니다. 파일럿 예상 신호와 지표 단위가 일치해야 하며, 검량 농도는 입력된 정량 결과만 별도로 병기합니다.\n\n'
    report+='TBD 임계값은 통과로 간주하지 않습니다. 합성 입력은 실물 게이트의 검증 근거가 아닙니다.\n'
    (output/'report.md').write_text(report,encoding='utf-8')
    complete_run(output,record,dict(measurements=data_path,auxiliary=auxiliary_path),stage='MILESTONE_7_GATE',verdict=verdict,access=access)
    return summary,verdict
