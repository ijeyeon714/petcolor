"""Run the exploratory stage-two reading: python scripts/run_stage2.py CONFIG OUTPUT"""
import sys
from pathlib import Path
sys.stdout.reconfigure(encoding='utf-8')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from colorimetry.stage2 import run_stage2

if __name__ == '__main__':
    if len(sys.argv) != 3:
        raise SystemExit('usage: run_stage2.py CONFIG_JSON EMPTY_OUTPUT_DIR')
    run_stage2(sys.argv[1], sys.argv[2])
    print('완료:', Path(sys.argv[2]).resolve())
