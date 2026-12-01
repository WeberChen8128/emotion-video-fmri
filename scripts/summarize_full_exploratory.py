"""Summarize six planned whole-brain group comparisons and optional cohort sensitivities."""
from pathlib import Path
import sys

import nibabel as nib
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from emotion_fmri.roi import fdr_bh
from _study import parser, group_subsets
from emotion_fmri.va import cohort, load_settings, require_stage

def main():
    cfg = load_settings(parser(__doc__).parse_args().config)
    group = require_stage(cfg, 'group')
    output = Path(cfg['paths']['output'])
    first = require_stage(cfg, 'first_level')
    dest = output / 'group_summary'
    dest.mkdir(exist_ok=True)
    mask = nib.load(group / 'group_mask.nii.gz')
    support = mask.get_fdata() > 0
    keys = [(model, contrast) for model in ('emotion', 'joint', 'difference')
            for contrast in ('valence', 'arousal')]
    all_subjects = sorted(cohort(cfg).subject.unique())
    rows = []
    for label, subjects in group_subsets(cfg, all_subjects):
        tests = []
        for model, contrast in keys:
            data = np.stack([nib.load(first / subject / f'{model}_{contrast}_effect_size.nii.gz').get_fdata()[support]
                             for subject in subjects])
            if not np.isfinite(data).all():
                raise ValueError(f'Nonfinite first-level contrast: {label}, {model}, {contrast}')
            t, p = stats.ttest_1samp(data, 0, axis=0)
            p = np.where(np.isfinite(p), p, 1.)
            t = np.nan_to_num(t)
            if label == 'all':
                saved = nib.load(group / f'{model}_{contrast}_stat.nii.gz').get_fdata()[support]
                if not np.allclose(saved, t, atol=1e-4, rtol=1e-4):
                    raise ValueError(f'Group t mismatch: {model}, {contrast}')
            tests.append((model, contrast, data.mean(axis=0), t, p))
        across_six = fdr_bh(np.concatenate([test[4] for test in tests])).reshape(len(tests), -1)
        for index, (model, contrast, beta, t, p) in enumerate(tests):
            per_map = fdr_bh(p)
            joint = across_six[index]
            peak = int(np.argmax(np.abs(t)))
            xyz = nib.affines.apply_affine(mask.affine, np.argwhere(support)[peak])
            rows.append(dict(cohort=label, model=model, contrast=contrast, n_subjects=len(subjects),
                mask_voxels=int(support.sum()), mean_beta_at_peak=float(beta[peak]),
                peak_t=float(t[peak]), peak_x=float(xyz[0]), peak_y=float(xyz[1]), peak_z=float(xyz[2]),
                min_two_sided_p=float(p.min()), uncorrected_p001_voxels=int((p < .001).sum()),
                fdr_per_map_voxels=int((per_map < .05).sum()),
                fdr_six_maps_voxels=int((joint < .05).sum()),
                fdr_six_maps_positive_voxels=int(((joint < .05) & (beta > 0)).sum()),
                fdr_six_maps_negative_voxels=int(((joint < .05) & (beta < 0)).sum())))

    table = pd.DataFrame(rows)
    table.to_csv(dest / 'wholebrain_summary.tsv', sep='\t', index=False)
    lines = ["# Whole-brain group contrasts", "",
             "The difference contrast tests the within-participant change in slope after adding visual covariates.",
             "Voxel FDR is reported per map and across the six maps together. Peaks are descriptive.", "",
             "| Cohort | Model | Contrast | Per-map FDR voxels | Six-map FDR voxels | Peak t | MNI coordinates (mm) |",
             "|---|---|---|---:|---:|---:|---|"]
    for row in table.itertuples():
        lines.append(f'| {row.cohort} | {row.model} | {row.contrast} | {row.fdr_per_map_voxels} | '
                     f'{row.fdr_six_maps_voxels} | {row.peak_t:.2f} | '
                     f'({row.peak_x:.0f}, {row.peak_y:.0f}, {row.peak_z:.0f}) |')
    (dest / 'RESULTS.md').write_text('\n'.join(lines), encoding='utf-8')
    print(table.to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
