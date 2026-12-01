"""Warp each subject's anatomical ROIs and test six planned bilateral regions."""
import json
import subprocess
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from emotion_fmri.roi import fdr_bh
from _study import parser, group_subsets
from emotion_fmri.va import cohort, digest, load_settings, require_stage

def main():
    cli = parser(__doc__)
    cli.add_argument("--docker", default="docker", help="Docker CLI on PATH or an executable path")
    args = cli.parse_args()
    cfg = load_settings(args.config)
    selected = cohort(cfg)
    first = require_stage(cfg, 'first_level')
    output = Path(cfg['paths']['output'])
    dest = output / 'anatomical_rois'
    dest.mkdir(exist_ok=True)
    docker = args.docker
    labels = {'amygdala': [18, 54], 'hippocampus': [17, 53],
              'anterior_cingulate': [1002, 2002, 1026, 2026],
              'insula': [1035, 2035], 'pericalcarine': [1021, 2021],
              'fusiform': [1007, 2007]}
    subjects = sorted(selected.subject.unique())
    space = cfg['dataset']['space']
    resolution = cfg['dataset']['resolution']
    task = cfg['dataset']['task']
    keys = [(model, contrast) for model in ('emotion', 'joint', 'difference')
            for contrast in ('valence', 'arousal')]

    provenance = []
    betas = []
    coverage = []
    for subject in subjects:
        pre = Path(cfg.get('preprocessed_subject_roots', {}).get(subject, cfg['paths']['fmriprep']))
        source = pre / subject
        seg_path = dest / f'{subject}_aparcaseg_MNI.nii.gz'
        # Use label interpolation to preserve the integer anatomical region codes.
        run_id = selected.loc[selected.subject == subject, 'run'].iloc[0]
        command = [docker, 'run', '--rm', '--entrypoint', 'antsApplyTransforms',
                   '-v', f'{pre}:/in:ro', '-v', f'{dest}:/out', 'nipreps/fmriprep:25.2.1',
                   '-d', '3', '-i', f'/in/{subject}/anat/{subject}_desc-aparcaseg_dseg.nii.gz',
                   '-r', f'/in/{subject}/func/{subject}_task-{task}_run-{run_id}_space-{space}_res-{resolution}_desc-brain_mask.nii.gz',
                   '-t', f'/in/{subject}/anat/{subject}_from-T1w_to-{space}_mode-image_xfm.h5',
                   '-n', 'GenericLabel', '-o', f'/out/{seg_path.name}']
        # A matching filename is insufficient after a reconstruction is repaired.
        # Reuse a warp only when its inputs, command and saved result still match.
        sources = [pre / command[command.index(flag) + 1].removeprefix('/in/') for flag in ('-i', '-r', '-t')]
        plan = dict(command=command, input_sha256={p.name: digest(p) for p in sources})
        stamp = dest / f'{subject}_warp.json'
        cached = json.loads(stamp.read_text(encoding='utf-8')) if stamp.is_file() else {}
        if (cached.get('plan') != plan or not seg_path.is_file()
                or cached.get('label_sha256') != digest(seg_path)):
            subprocess.run(command, check=True)
            stamp.write_text(json.dumps(dict(plan=plan, label_sha256=digest(seg_path)), indent=2),
                             encoding='utf-8')
        provenance.append(dict(subject=subject, source=str(source), command=command))
        seg = nib.load(seg_path)
        own = nib.load(first / subject / 'common_mask.nii.gz')
        if seg.shape != own.shape or not np.allclose(seg.affine, own.affine):
            raise ValueError(f'ROI image grid mismatch: {subject}')
        label_data = np.rint(seg.get_fdata()).astype(int)
        own_mask = own.get_fdata() > 0
        for roi, codes in labels.items():
            anatomical = np.isin(label_data, codes)
            included = anatomical & own_mask
            if not included.any():
                raise ValueError(f'Empty anatomical ROI after mask: {subject}, {roi}')
            coverage.append(dict(subject=subject, roi=roi, anatomical_voxels=int(anatomical.sum()),
                included_voxels=int(included.sum()), coverage_fraction=float(included.sum() / anatomical.sum())))
            for model, contrast in keys:
                path = first / subject / f'{model}_{contrast}_effect_size.nii.gz'
                values = nib.load(path).get_fdata()[included]
                if not np.isfinite(values).all():
                    raise ValueError(f'Nonfinite ROI contrast: {path}')
                betas.append(dict(subject=subject, roi=roi, model=model, contrast=contrast,
                                  beta=float(values.mean())))
        print(f'{subject}: ROI warp and six-region extraction complete', flush=True)

    record = dest / "provenance.json"
    payload = json.dumps(dict(labels=labels, sources=provenance,
        note="Subject-specific FreeSurfer labels defined independently of functional activation"), indent=2)
    if not record.exists() or record.read_text(encoding="utf-8") != payload:
        record.write_text(payload, encoding="utf-8")
    pd.DataFrame(coverage).to_csv(dest / 'roi_coverage.tsv', sep='\t', index=False)
    values = pd.DataFrame(betas)
    values.to_csv(dest / 'roi_subject_betas.tsv', sep='\t', index=False)
    results = []
    # Each participant contributes one anatomical mean per contrast. Pairing was
    # performed upstream in the within-participant joint-minus-emotion map.
    for cohort_name, kept in group_subsets(cfg, subjects):
        selection = values[values.subject.isin(kept)]
        family = []
        for (roi, model, contrast), part in selection.groupby(['roi', 'model', 'contrast'], sort=True):
            x = part.beta.to_numpy()
            t, p = stats.ttest_1samp(x, 0)
            half_width = stats.t.ppf(.975, len(x)-1) * stats.sem(x)
            family.append(dict(cohort=cohort_name, roi=roi, model=model, contrast=contrast,
                n_subjects=len(x), mean_beta=float(x.mean()), ci_low=float(x.mean()-half_width),
                ci_high=float(x.mean()+half_width), t=float(t), p_two_sided=float(p)))
        q = fdr_bh(np.array([row['p_two_sided'] for row in family]))
        for row, adjusted in zip(family, q):
            row['q_36_tests'] = float(adjusted)
        results.extend(family)
    table = pd.DataFrame(results)
    table.to_csv(dest / 'roi_group_effects.tsv', sep='\t', index=False)
    lines = ["# Subject-specific anatomical ROI contrasts", "",
             "Group means are based on one mean contrast per participant and region.",
             "Each cohort uses one BH family of 36 tests across six ROIs, three model contrasts and two dimensions.", "",
             "| Cohort | ROI | Model | Dimension | Mean beta | 95% unadjusted CI | q |",
             "|---|---|---|---|---:|---|---:|"]
    for row in table.itertuples():
        lines.append(f'| {row.cohort} | {row.roi} | {row.model} | {row.contrast} | {row.mean_beta:.4f} | '
                     f'[{row.ci_low:.4f}, {row.ci_high:.4f}] | {row.q_36_tests:.4g} |')
    (dest / 'RESULTS.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(f'Completed {len(subjects)} subjects and {len(results)} ROI group tests', flush=True)


if __name__ == '__main__':
    main()
