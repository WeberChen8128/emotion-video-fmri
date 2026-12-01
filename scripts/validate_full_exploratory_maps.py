"""Verify saved first-level map values and paired model differences."""
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(ROOT / 'src'))
from _study import parser
from emotion_fmri.va import cohort, load_settings

def main():
    cfg = load_settings(parser(__doc__).parse_args().config)
    subjects = sorted(cohort(cfg).subject.unique())
    OUT = Path(cfg['paths']['output'])
    FIRST = OUT / 'first_level'
    rows = []
    for subject in subjects:
        folder = FIRST / subject
        mask = nib.load(folder / 'common_mask.nii.gz').get_fdata() > 0
        if not mask.any():
            raise ValueError(f'Empty common mask: {subject}')
        for model in ('emotion', 'joint'):
            for contrast in ('valence', 'arousal'):
                for kind in ('effect_size', 'effect_variance', 'z_score', 'stat'):
                    path = folder / f'{model}_{contrast}_{kind}.nii.gz'
                    values = nib.load(path).get_fdata()[mask]
                    if not np.isfinite(values).all():
                        raise ValueError(f'Nonfinite map: {path}')
                    if kind == 'effect_variance' and not (values > 0).all():
                        raise ValueError(f'Nonpositive contrast variance: {path}')
                    rows.append(dict(subject=subject, map=path.name, mask_voxels=int(mask.sum()),
                                     finite=True, positive_variance=kind == 'effect_variance'))
        for contrast in ('valence', 'arousal'):
            difference = nib.load(folder / f'difference_{contrast}_effect_size.nii.gz').get_fdata()[mask]
            joint = nib.load(folder / f'joint_{contrast}_effect_size.nii.gz').get_fdata()[mask]
            emotion = nib.load(folder / f'emotion_{contrast}_effect_size.nii.gz').get_fdata()[mask]
            error = float(np.max(np.abs(difference - (joint - emotion))))
            if not np.isfinite(difference).all() or error > 1e-6:
                raise ValueError(f'Paired difference mismatch: {subject}, {contrast}, {error}')
            rows.append(dict(subject=subject, map=f'difference_{contrast}', mask_voxels=int(mask.sum()),
                             finite=True, positive_variance=False, difference_max_error=error))
        print(subject, flush=True)
    table = pd.DataFrame(rows)
    dest = OUT / 'validation'
    dest.mkdir(exist_ok=True)
    table.to_csv(dest / 'first_level_maps.tsv', sep='\t', index=False)
    (dest / 'summary.json').write_text(json.dumps(dict(status='passed', subjects=len(subjects), maps_checked=len(rows),
        positive_variance_maps=len(subjects)*2*2, max_difference_error=float(table.difference_max_error.max())), indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
