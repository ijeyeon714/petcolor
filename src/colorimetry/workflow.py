"""Compose the existing measurement and bounded-concentration report stages."""
from .config import InputError
from .preprocess import load_session
from .reporting import begin_run, complete_run, read_table
from .result_report import run_result_report, validated_capture_log
from .tube_report import run_tubes


def run_workflow(settings, fixture_settings, output, gate, *, session=None, layout=None,
                 measurement_dir=None, calibration_dir=None, capture_log=None, reference_data=None):
    if (measurement_dir is None) == (session is None):
        raise InputError('Choose exactly one: --session with --layout, or --measurement-dir')
    if session is not None and (layout is None or capture_log is not None):
        raise InputError('New measurement requires --layout as the complete capture log; no separate --capture-log')
    if measurement_dir is not None and layout is not None:
        raise InputError('--layout cannot be combined with --measurement-dir')
    record = begin_run(output, dict(kind='integrated_measurement_qc', access=gate,
        stages=['measure or reuse', 'report with complete QC'],
        calibration='optional existing bounded M6 prediction; features must match the measured aggregate',
        blind_map='never read; unblind is a separate command'), settings)
    inputs = dict(fixture=fixture_settings.path)
    if session is not None:
        log = read_table(layout)
        validated_capture_log(log)  # Fail before image processing if the operational log is incomplete.
        session_data = load_session(session, settings.values['input']['synthetic'])
        if set(log.session_id) != {session_data.session_id}:
            raise InputError('Session manifest and capture-log session IDs differ')
        measurement_dir = output/'measurement'
        run_tubes(session_data, settings, fixture_settings, layout, measurement_dir, gate)
        inputs.update(session=session, layout=layout)
    table = run_result_report(settings, measurement_dir, output/'report', calibration_dir,
                              capture_log, gate, reference_data)
    inputs['report_completion'] = output/'report/completion.json'
    complete_run(output, record, inputs, stage='MILESTONE_8_WORKFLOW',
                 concentrations_complete=calibration_dir is not None,
                 report_path='report', n_rejected=int(table.rejected.sum()))
    return table
