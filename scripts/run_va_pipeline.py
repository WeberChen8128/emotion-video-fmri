#!/usr/bin/env python3
"""Valence/arousal visual-control pipeline. Run --help for stage names."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from emotion_fmri.va import load_settings, prepare_metadata, stage, finish
from emotion_fmri.va_imaging import (inventory, prepare_events, preflight, first_level,
                                     group_maps, roi_effects, trial_targets)
from emotion_fmri.va_encoding import encode, encoding_group


def report(cfg):
    from emotion_fmri.va import require_stage, read_table
    root = Path(cfg['paths']['output'])
    names = ['inventory', 'metadata', 'events', 'preflight', 'first_level', 'group', 'roi',
             'trial_targets', 'encoding', 'encoding_group']
    rows = []
    for name in names:
        path = root / name / 'manifest.json'
        if path.exists():
            require_stage(cfg, name)
        state = json.loads(path.read_text(encoding='utf-8'))['status'] if path.exists() else 'not_completed'
        rows.append(f'| {name} | {state} |')
    out = stage(cfg, 'report')
    plots = []
    for source, filename, label_columns, xlabel in [
        ('roi', 'group_effects.tsv', ['roi', 'model', 'contrast'], 'Mean ROI beta (95% subject bootstrap CI)'),
        ('encoding_group', 'contribution_summary.tsv', ['roi', 'contribution'], 'Incremental held-out R2 (95% subject bootstrap CI)'),
    ]:
        path = root / source / filename
        if path.exists():
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt
            import numpy as np
            table = read_table(path)
            # Split large tables into legible panels, without selecting by significance.
            for start in range(0, len(table), 30):
                panel = table.iloc[start:start+30]
                labels = panel[label_columns].astype(str).agg(' / '.join, axis=1)
                fig, ax = plt.subplots(figsize=(11, max(3, .32*len(panel)+1)))
                y = np.arange(len(panel))
                ax.hlines(y, panel.ci_low, panel.ci_high, color='#47799a')
                ax.plot(panel['mean'], y, 'o', color='#215879')
                ax.axvline(0, color='gray', linestyle='--', linewidth=.8)
                ax.set_yticks(y, labels); ax.invert_yaxis(); ax.set_xlabel(xlabel)
                fig.tight_layout()
                image = f'{source}_{start//30+1}.png'
                fig.savefig(out / image, dpi=160); plt.close(fig)
                plots.append(f'![{source}]({image})')
    (out / 'STATUS.md').write_text('# Valence/arousal pipeline status\n\n| Stage | Status |\n|---|---|\n' +
        '\n'.join(rows) + '\n\nCompletion means code execution, not scientific validity. Inspect fMRIPrep HTML, '
        'cohort exclusions, design QC, ROI coverage and nested-CV outputs.\n\n' + '\n\n'.join(plots), encoding='utf-8')
    finish(cfg, out)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['inventory', 'metadata', 'events', 'preflight', 'first-level',
                                         'group', 'roi', 'trial-targets', 'encode', 'encoding-group', 'report'])
    parser.add_argument('--config', type=Path, default=ROOT / 'config/study.yaml')
    parser.add_argument('--event-dir', type=Path, default=ROOT / 'data/event_list')
    args = parser.parse_args()
    cfg = load_settings(args.config)
    functions = {'metadata': prepare_metadata, 'events': prepare_events, 'preflight': preflight,
                 'first-level': first_level, 'group': group_maps, 'roi': roi_effects,
                 'trial-targets': trial_targets, 'encode': encode, 'encoding-group': encoding_group,
                 'report': report}
    if args.stage == 'inventory':
        out = inventory(cfg, args.event_dir)
    else:
        out = functions[args.stage](cfg)
    print(f'Completed {args.stage}: {out}')
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (ValueError, FileNotFoundError, FileExistsError) as error:
        print(f'BLOCKED: {error}', file=sys.stderr)
        raise SystemExit(2)
