"""Sequential, logged full-cohort exploratory valence/arousal GLM and group maps."""
import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(key, '4')

import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from _study import parser
from emotion_fmri.va import load_settings, require_stage


def main():
    args = parser(__doc__).parse_args()
    config = args.config.resolve()
    cfg = load_settings(config)
    output = Path(cfg['paths']['output'])
    logs = output / 'logs'
    logs.mkdir(parents=True, exist_ok=True)

    def state(stage, status, **details):
        (logs / 'state.json').write_text(json.dumps(dict(stage=stage, status=status,
            utc=datetime.now(timezone.utc).isoformat(), **details), indent=2), encoding='utf-8')


    try:
        for stage in ('metadata', 'events', 'preflight', 'first-level', 'group', 'report'):
            folder = stage.replace('-', '_')
            if (output / folder / 'manifest.json').exists():
                require_stage(cfg, folder)
                continue
            state(stage, 'running')
            with (logs / f'{stage}.log').open('w', encoding='utf-8') as log:
                subprocess.run([sys.executable, '-u', str(ROOT / 'scripts/run_va_pipeline.py'), stage,
                                '--config', str(config)], cwd=ROOT, stdout=log,
                               stderr=subprocess.STDOUT, check=True)
        state('summary', 'running')
        with (logs / 'summary.log').open('w', encoding='utf-8') as log:
            subprocess.run([sys.executable, '-u', str(ROOT / 'scripts/summarize_full_exploratory.py'), '--config', str(config)],
                           cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
        state('all', 'complete')
    except Exception as error:
        state('failed', 'failed', error=str(error))
        raise


if __name__ == '__main__':
    main()
