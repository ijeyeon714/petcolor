"""Create a small, explicit source bundle without experiments or credentials."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import zipfile

ROOT=Path(__file__).resolve().parents[1]
FILES=['Dockerfile','.dockerignore','deployment-spec.json','pyproject.toml',
       'requirements.lock.txt','requirements-web.lock.txt',
       'config/photometry.yaml','config/fixture.yaml','config/synthetic_tubes.csv',
       'config/synthetic_demo_concentrations.csv','data/reference/colorchecker.csv']


def package(destination):
    destination=Path(destination).resolve()
    if destination==ROOT or ROOT not in destination.parents:
        raise ValueError('Package destination must be a new directory inside this checkout')
    destination.mkdir(parents=True,exist_ok=False)
    sources=[ROOT/name for name in FILES]
    sources.extend(sorted((ROOT/'src/colorimetry').glob('*.py')))
    records={}
    for source in sources:
        if source.is_symlink() or not source.is_file():
            raise ValueError('Expected regular deployment source: '+str(source))
        name=source.relative_to(ROOT).as_posix()
        output=destination/name
        output.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(source,output)
        records[name]=hashlib.sha256(output.read_bytes()).hexdigest()
    (destination/'source-manifest.json').write_text(
        json.dumps(dict(schema_version=1,files=records),indent=2),encoding='utf-8')
    archive=destination.with_suffix('.zip')
    if archive.exists():
        raise FileExistsError(archive)
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(destination.rglob('*')):
            if p.is_file():z.write(p,p.relative_to(destination).as_posix())
    return dict(source_directory=str(destination),archive=str(archive),
                archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
                files=len(records)+1,bytes=archive.stat().st_size)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    print(json.dumps(package(parser.parse_args().output),indent=2))
