"""Start the existing web UI and API privately on this PC, with an in-memory key.

No Sites secret registration, tunnel, external deployment or global settings.
Closing this launcher stops only the two child processes it started.
"""
import argparse
import os
from pathlib import Path
import secrets
import socket
import subprocess
import sys
import time
import urllib.request


def free_port(port):
    with socket.socket() as probe:
        probe.settimeout(.3)
        if probe.connect_ex(('127.0.0.1', port)) == 0:
            raise RuntimeError(f'Port {port} is already in use; the existing service was not stopped.')


def main():
    engine = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument('--runtime', type=Path, default=engine/'outputs/local_lab')
    parser.add_argument('--api-port', type=int, default=8875)
    parser.add_argument('--web-port', type=int, default=5173)
    args = parser.parse_args()
    root = args.runtime.resolve()
    free_port(args.api_port); free_port(args.web_port)
    root.mkdir(parents=True, exist_ok=True)
    # A concurrently running analysis must not be marked interrupted by a second API.
    import json
    for path in (root/'jobs').glob('*/status.json'):
        if json.loads(path.read_text(encoding='utf-8')).get('state') in ('queued', 'running'):
            raise RuntimeError('This runtime has an active analysis. Wait for it to finish first.')
    from colorimetry.cloud_runtime import build_demo_assets
    if not (root/'demo/inventory.json').is_file():
        build_demo_assets(root/'demo')
    key = secrets.token_urlsafe(40)
    child_env = dict(os.environ, PETCOLOR_SERVICE_TOKEN=key, PETCOLOR_API_URL=f'http://127.0.0.1:{args.api_port}',
                     PETCOLOR_LOCAL_PREVIEW='1', PYTHONUTF8='1', PYTHONIOENCODING='utf-8')
    node = Path.home()/'.cache/codex-runtimes/codex-primary-runtime/dependencies/node/bin/node.exe'
    if not node.is_file():
        import shutil
        node = Path(shutil.which('node') or '')
    if not node.is_file():
        raise RuntimeError('Node.js is required to start the existing web UI.')
    children = []
    hidden = subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0
    try:
        children.append(subprocess.Popen([sys.executable, '-m', 'colorimetry.web_server', '--root', str(root),
            '--port', str(args.api_port)], cwd=engine, env=child_env, creationflags=hidden))
        for _ in range(60):
            try:
                with urllib.request.urlopen(f'http://127.0.0.1:{args.api_port}/healthz', timeout=1) as response:
                    if response.status == 200: break
            except OSError:
                if children[0].poll() is not None: raise RuntimeError('The local analysis process exited.')
                time.sleep(.5)
        children.append(subprocess.Popen([str(node), 'scripts/run-framework.mjs', 'dev', '--host', '127.0.0.1',
            '--port', str(args.web_port)], cwd=engine.parent/'colorimetry-web', env=child_env, creationflags=hidden))
        print(f'PetColor local URL: http://127.0.0.1:{args.web_port}', flush=True)
        print('Session authentication stays in memory. Press Ctrl+C to stop these local processes.', flush=True)
        while all(process.poll() is None for process in children):
            time.sleep(1)
    except KeyboardInterrupt:
        pass
    finally:
        for process in reversed(children):
            if process.poll() is None: process.terminate()
        for process in children:
            try: process.wait(timeout=10)
            except subprocess.TimeoutExpired: process.kill()


if __name__ == '__main__':
    main()
