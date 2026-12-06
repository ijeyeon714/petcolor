"""Container entry point: immutable demo assets and a durable, private jobs disk."""
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import shutil
import tempfile


@dataclass(frozen=True)
class CloudConfig:
    data: Path
    demo: Path
    token: str = field(repr=False)
    port: int = 8080
    min_free_bytes: int = 2 * 1024**3

    @classmethod
    def from_env(cls, environ=None):
        env=os.environ if environ is None else environ
        token=env.get('PETCOLOR_SERVICE_TOKEN','')
        if len(token)<32:
            raise ValueError('PETCOLOR_SERVICE_TOKEN must contain at least 32 characters')
        try:
            port=int(env.get('PORT','8080'))
            reserve=int(env.get('PETCOLOR_MIN_FREE_MB','2048'))
        except ValueError:
            raise ValueError('PORT and PETCOLOR_MIN_FREE_MB must be integers') from None
        if not 1<=port<=65535 or reserve<0:
            raise ValueError('Invalid port or storage reserve')
        data=Path(env.get('PETCOLOR_DATA_DIR','/data')).resolve()
        demo=Path(env.get('PETCOLOR_DEMO_DIR','/app/demo')).resolve()
        if data==demo or data in demo.parents or demo in data.parents:
            raise ValueError('Demo assets and persistent job storage must be separate')
        if env.get('RAILWAY_ENVIRONMENT_ID'):
            mount=env.get('RAILWAY_VOLUME_MOUNT_PATH')
            if not mount or Path(mount).resolve()!=data:
                raise ValueError('A Railway persistent volume must be mounted at PETCOLOR_DATA_DIR')
        return cls(data,demo,token,port,reserve*1024**2)


def build_demo_assets(destination):
    """Bake only public demo downloads; truth/debug arrays stay out of the image."""
    from .web_demo import create_demo
    destination=Path(destination)
    destination.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='petcolor-demo-') as scratch:
        inventory=create_demo(scratch)
        for name in ['inventory.json','demo_bundle.zip',
                     *[item['name'] for item in inventory['images']]]:
            shutil.copyfile(Path(scratch)/name,destination/name)
    return inventory


def prepare_storage(config):
    config.data.mkdir(parents=True,exist_ok=True)
    jobs=config.data/'jobs'
    jobs.mkdir(exist_ok=True)
    if jobs.is_symlink():
        raise ValueError('Jobs storage must not be a symbolic link')
    # Railway mounts volumes as root. Initialize only our directories, then run
    # the API as the fixed unprivileged container account; never chown user files.
    if hasattr(os,'geteuid') and os.geteuid()==0:
        for directory in (config.data,jobs):
            os.chown(directory,10001,10001)
        os.setgroups([])
        os.setgid(10001)
        os.setuid(10001)
    with tempfile.TemporaryFile(dir=jobs) as probe:
        probe.write(b'write-check')
    inventory=json.loads((config.demo/'inventory.json').read_text(encoding='utf-8'))
    required=['demo_bundle.zip',*[item['name'] for item in inventory['images']]]
    if not all((config.demo/name).is_file() for name in required):
        raise ValueError('Immutable synthetic demo assets are incomplete')


def main():
    os.umask(0o077)
    config=CloudConfig.from_env()
    prepare_storage(config)
    from .web_server import create_app
    import uvicorn
    uvicorn.run(create_app(config.data,config.token,demo=config.demo,
                          keep_pixel_arrays=False,min_free_bytes=config.min_free_bytes),
                host='0.0.0.0',port=config.port,log_level='info',workers=1)


if __name__=='__main__':
    main()
