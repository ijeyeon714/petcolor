"""Shared immutable run rules, tables and completion manifests."""
from datetime import datetime, timezone
import json
from pathlib import Path

import pandas as pd

from .config import InputError, file_hash, git_commit, source_provenance
from .provenance import digest


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def markdown_table(table):
    columns = list(table)
    lines = ['| '+' | '.join(columns)+' |', '| '+' | '.join(['---']*len(columns))+' |']
    for row in table.itertuples(index=False, name=None):
        cells = ['미산출' if pd.isna(value) else f'{value:.8g}' if isinstance(value, float)
                 else str(value).replace('|', '\\|').replace('\n', ' ') for value in row]
        lines.append('| '+' | '.join(cells)+' |')
    return '\n'.join(lines)


def begin_run(output, rules, settings):
    """Write before reading observations; never overwrite a previously recorded rule."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise InputError('Use a new empty output directory; recorded rules/results are immutable')
    record = dict(rules=rules, rule_hash=digest(rules), config_hash=settings.sha256,
                  recorded_at=datetime.now(timezone.utc).isoformat(),
                  code_commit=git_commit(Path(__file__).resolve().parents[2]), **source_provenance())
    with (output/'rules.json').open('x', encoding='utf-8') as stream:
        json.dump(record, stream, ensure_ascii=False, indent=2, allow_nan=False)
    (output/'photometry.used.yaml').write_bytes(settings.path.read_bytes())
    return record


def complete_run(output, record, inputs, *, concentrations_complete=False, **metadata):
    output = Path(output)
    provenance = dict(record, **metadata, inputs={key:dict(path=str(Path(path).resolve()), sha256=file_hash(path))
                                                for key, path in inputs.items()})
    write_json(output/'provenance.json', provenance)
    files = {path.name:file_hash(path) for path in sorted(output.iterdir()) if path.is_file()}
    write_json(output/'completion.json', dict(completed=True, concentrations_complete=concentrations_complete,
                                             rule_hash=record['rule_hash'], files=files))


def verified_completion(report_dir, required=()):
    """Verify a completed concentration report before any downstream use."""
    report_dir = Path(report_dir)
    path = report_dir/'completion.json'
    if not path.is_file():
        raise InputError('Concentration report completion is required')
    record = json.loads(path.read_text(encoding='utf-8'))
    if record.get('completed') is not True or record.get('concentrations_complete') is not True:
        raise InputError('Concentration calculation is not complete')
    files = record.get('files', {})
    if not isinstance(files, dict) or not {'results.csv', 'provenance.json', 'rules.json', *required}.issubset(files):
        raise InputError('Incomplete concentration completion manifest')
    for name, sha in files.items():
        target = (report_dir/name).resolve()
        if target.parent != report_dir.resolve() or not target.is_file() or file_hash(target) != sha:
            raise InputError('Completed report was modified')
    return record


def require_columns(table, columns, label='CSV'):
    if table.empty or not set(columns).issubset(table):
        raise InputError(f'{label} requires nonempty columns: {", ".join(columns)}')
    if table[list(columns)].isna().any().any() or table[list(columns)].astype(str).apply(lambda s:s.str.strip().eq('')).any().any():
        raise InputError(f'{label}: missing required values')


def read_table(path):
    identifiers = ['sample_id','container_id','observation_id','concentration_id','blank_id',
                   'frame_id','session_id','slot','direction','blind_label','matrix_id',
                   'active_container_id','control_container_id','active_sample_id','control_sample_id',
                   'reference_id','replicate_id','source_session_id','burst_id','treatment_group',
                   'reference_sample_id','reaction_volume_ml_group','additional_dilution_factor_group',
                   'initial_tpa_equivalent_umol_group', 'comparison_id', 'method_id', 'method_x', 'method_y']
    return pd.read_csv(path, keep_default_na=False, dtype={key:str for key in identifiers})
