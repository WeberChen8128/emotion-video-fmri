"""Scientific checks for scaling, dependent splits, paired inference and audited reuse."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from emotion_fmri.va_stability import (equal_splits, fdr, group_metrics, icc, raw_slopes,
                                       run, split_estimates, subject_metrics, validate_and_convert)

ROOT = Path(__file__).resolve().parents[1]


def fixture(root: Path, n_subjects: int = 6) -> dict:
    """Build fixed stimuli and synthetic cached coefficients, with no real BOLD."""
    cfg = yaml.safe_load((ROOT / 'config/stability.yaml').read_text(encoding='utf-8'))
    cfg['expected_subjects'] = n_subjects
    cfg['expected_runs'] = n_subjects*4
    cfg['expected_primary_subjects'] = n_subjects
    cfg['plot'] = False
    cfg['inference'].update(bootstrap_samples=1000, sign_flip_samples=1000, secondary_exclusions={})
    path_names = dict(coefficients='cache/runs.tsv', checkpoints='cache/checkpoints', events='events',
                      metadata='metadata.tsv', cohort='cohort.tsv', source_config='source.yaml',
                      source_script='source.py', output='result')
    cfg['paths'] = path_names
    paths = {k: root / v for k, v in path_names.items()}
    paths['checkpoints'].mkdir(parents=True)
    (root / 'scripts').mkdir()
    (root / 'scripts/run_va_stability.py').write_text('# synthetic entry point\n')
    paths['source_config'].write_text('glm: synthetic\n')
    paths['source_script'].write_text('# synthetic source cache\n')
    rng = np.random.default_rng(42)
    predictors = cfg['emotion_predictors'] + cfg['visual_predictors']
    trials_per_run = cfg['expected_trials_per_run']
    n_movies = trials_per_run * len(cfg['primary_runs'])
    meta = pd.DataFrame({p: rng.normal(size=n_movies) + j for j, p in enumerate(predictors)})
    meta['video_id'] = [str(i) for i in range(n_movies)]
    meta.to_csv(paths['metadata'], sep='\t', index=False)
    coefficients, cohort = [], []
    for subject_index in range(n_subjects):
        subject = f'sub-{subject_index+1}'
        dest = paths['events'] / subject
        dest.mkdir(parents=True)
        for j, run_id in enumerate(cfg['primary_runs']):
            cohort.append(dict(subject=subject, run=run_id, include=1, reason='synthetic'))
            start = j * trials_per_run
            trials = meta.iloc[start:start + trials_per_run].copy()
            trials['onset'] = np.arange(trials_per_run)*17.
            trials['duration'] = 8.
            trials.to_csv(dest / f'run-{run_id}_trials.tsv', sep='\t', index=False)
            scales = pd.DataFrame([dict(predictor=p, mean=trials[p].mean(), sd=trials[p].std(ddof=0), ddof=0) for p in predictors])
            scales.to_csv(dest / f'run-{run_id}_scaling.tsv', sep='\t', index=False)
            records = []
            for model in cfg['models']:
                selected = cfg['emotion_predictors'] if model == 'emotion' else predictors
                blocks = []
                for name in ['video', *selected]:
                    block = trials[['onset', 'duration']].copy()
                    block['trial_type'] = name
                    block['modulation'] = 1. if name == 'video' else (trials[name]-trials[name].mean())/trials[name].std(ddof=0)
                    blocks.append(block)
                pd.concat(blocks).to_csv(dest / f'run-{run_id}_{model}_events.tsv', sep='\t', index=False)
                for roi_index, roi in enumerate(cfg['rois']):
                    for predictor in selected:
                        # Known effect plus run instability; adjusted model has
                        # half the run deviation, hence one quarter of D.
                        base = .01*(subject_index+1) + .002*roi_index
                        run_noise = (j-1.5)*.005*(subject_index+1)
                        raw_beta = base + run_noise*(1 if model == 'emotion' else .5)
                        sd = scales.loc[scales.predictor.eq(predictor), 'sd'].item()
                        records.append(dict(subject=subject, run=run_id, roi=roi, model=model,
                                            predictor=predictor, beta_psc_per_run_sd=raw_beta*sd))
            pd.DataFrame(records).to_csv(paths['checkpoints'] / f'{subject}_run-{run_id}.tsv', sep='\t', index=False)
            coefficients.extend(records)
    pd.DataFrame(coefficients).to_csv(paths['coefficients'], sep='\t', index=False)
    pd.DataFrame(cohort).to_csv(paths['cohort'], sep='\t', index=False)
    return cfg


class StabilityMath(unittest.TestCase):
    def test_rescaling_preserves_predictions_with_video_intercept(self):
        x = np.array([2., 3., 7., 8.])
        z = (x-x.mean())/x.std(ddof=0)
        beta_std, video = .12, .3
        beta_raw = raw_slopes(np.array([beta_std]), np.array([x.std(ddof=0)]))[0]
        expected = video + beta_std*z
        actual = (video-beta_raw*x.mean()) + beta_raw*x
        np.testing.assert_allclose(expected, actual, atol=1e-15)
        with self.assertRaises(ValueError):
            raw_slopes([1], [0])

    def test_three_unique_partitions_equal_run_sample_variance(self):
        runs = ['01', '02', '03', '04']
        splits = equal_splits(runs)
        self.assertEqual(len(splits), 3)
        values = dict(zip(runs, [1., 4., -2., 7.]))
        differences = []
        for a, b in splits:
            self.assertFalse(set(a) & set(b))
            differences.append((np.mean([values[r] for r in a])-np.mean([values[r] for r in b]))**2)
        self.assertAlmostEqual(np.mean(differences), np.var(list(values.values()), ddof=1))

    def test_icc_distinguishes_agreement_from_consistency(self):
        x = np.arange(6, dtype=float)
        self.assertAlmostEqual(float(icc(np.column_stack([x, x]))), 1.)
        shifted = np.column_stack([x, x+10])
        self.assertAlmostEqual(float(icc(shifted, False)), 1.)
        self.assertLess(float(icc(shifted)), .1)
        self.assertTrue(np.isnan(icc(np.ones((6, 2)))))

    def test_bh_keeps_full_family(self):
        np.testing.assert_allclose(fdr([.01, .04, .03, .2]), [.04, .0533333333333, .0533333333333, .2])
        with self.assertRaises(ValueError):
            fdr([.01, np.nan])

    def test_identical_methods_cannot_manufacture_improvement(self):
        rows = [dict(subject=f'sub-{s}', roi=roi, predictor=predictor,
                     d_emotion=float(s+1), d_joint=float(s+1), n_splits=3)
                for s in range(5) for roi in range(6) for predictor in ['valence', 'arousal']]
        settings = dict(seed=42, bootstrap_samples=1000, sign_flip_samples=1000, alpha=.05)
        result = group_metrics(pd.DataFrame(rows), settings, 12)
        self.assertTrue(result.mean_improvement.eq(0).all())
        self.assertTrue(result.q_bh_12.eq(1).all())
        self.assertFalse(result.significant_improvement.any())


class StabilityInputs(unittest.TestCase):
    def test_preflight_recovers_raw_units_and_rejects_modulation_drift(self):
        with tempfile.TemporaryDirectory(prefix='stability-test-') as temp:
            root = Path(temp)
            cfg = fixture(root)
            cfg['paths'] = {k: root / v for k, v in cfg['paths'].items()}
            raw, _, _, audit, _, videos = validate_and_convert(cfg)
            self.assertEqual(audit['primary_subjects'], 6)
            sample = raw[(raw.subject=='sub-1') & (raw.run=='01') & (raw.roi=='amygdala') & (raw.model=='emotion') & (raw.predictor=='valence')]
            self.assertAlmostEqual(sample.beta_per_rating_point.item(), .01-1.5*.005)
            altered = cfg['paths']['events'] / 'sub-1/run-01_joint_events.tsv'
            ev = pd.read_csv(altered, sep='\t')
            ev.loc[ev.trial_type.eq('valence'), 'modulation'] += .1
            ev.to_csv(altered, sep='\t', index=False)
            with self.assertRaisesRegex(ValueError, 'modulation mismatch'):
                validate_and_convert(cfg)

    def test_split_overlap_is_rejected(self):
        videos = {('sub-1', r): {str(i)} for i, r in enumerate(['01', '02', '03', '04'])}
        videos[('sub-1', '04')] = {'0'}
        with self.assertRaisesRegex(ValueError, 'Overlapping videos'):
            split_estimates(pd.DataFrame(), ['sub-1'], equal_splits(['01', '02', '03', '04']), videos)

    def test_synthetic_end_to_end_and_checksum_resume(self):
        with tempfile.TemporaryDirectory(prefix='stability-test-') as temp:
            root = Path(temp)
            cfg = fixture(root)
            config = root / 'plan.yaml'
            config.write_text(yaml.safe_dump(cfg), encoding='utf-8')
            source_bytes = (root / cfg['paths']['coefficients']).read_bytes()
            out = run(config, root)
            group = pd.read_csv(out / 'group_stability.tsv', sep='\t')
            self.assertEqual(len(group), 12)
            self.assertTrue(group.n_subjects.eq(6).all())
            self.assertTrue(group.df.eq(5).all())
            self.assertIn('delta_mean_icc_a1', group.columns)
            self.assertTrue(np.isfinite(group.delta_mean_icc_a1).all())
            np.testing.assert_allclose(group.mean_d_joint/group.mean_d_emotion, .25, rtol=1e-9)
            self.assertTrue(group.mean_improvement.gt(0).all())
            self.assertTrue(group.significant_improvement.all())
            # Method reversal must reverse the primary effect, not manufacture
            # improvement simply by changing labels or pooling three splits.
            subject = pd.read_csv(out / 'subject_stability.tsv', sep='\t')
            original_before = subject.d_emotion.copy()
            subject['d_emotion'], subject['d_joint'] = subject.d_joint.copy(), original_before
            subject['improvement'] = subject.d_emotion-subject.d_joint
            reverse = group_metrics(subject, cfg['inference'], 12)
            np.testing.assert_allclose(reverse.mean_improvement, -group.mean_improvement, rtol=1e-9)
            self.assertTrue(reverse.n_subjects.eq(6).all())
            self.assertTrue(reverse.significant_worsening.all())
            self.assertEqual((root / cfg['paths']['coefficients']).read_bytes(), source_bytes)
            self.assertEqual(run(config, root), out)
            plan_text = (out / 'analysis_plan.json').read_text(encoding='utf-8')
            manifest_text = (out / 'manifest.json').read_text(encoding='utf-8')
            self.assertNotIn(str(root), plan_text)
            self.assertNotIn(str(root), manifest_text)
            (out / 'group_stability.tsv').write_text('changed\n')
            with self.assertRaisesRegex(ValueError, 'checksum mismatch'):
                run(config, root)

    def test_fewer_than_three_run_subjects_are_gracefully_skipped(self):
        with tempfile.TemporaryDirectory(prefix='stability-skip-test-') as temp:
            root = Path(temp)
            cfg = fixture(root, n_subjects=7)
            # Retain only two runs for sub-7 while keeping six four-run primary subjects.
            coef_path = root / cfg['paths']['coefficients']
            coefs = pd.read_csv(coef_path, sep='\t', dtype={'run': str})
            coefs = coefs[~((coefs.subject == 'sub-7') & coefs.run.isin(['03', '04']))]
            coefs.to_csv(coef_path, sep='\t', index=False)
            cohort_path = root / cfg['paths']['cohort']
            cohort_df = pd.read_csv(cohort_path, sep='\t', dtype={'run': str})
            cohort_df.loc[(cohort_df.subject == 'sub-7') & cohort_df.run.isin(['03', '04']), 'include'] = 0
            cohort_df.to_csv(cohort_path, sep='\t', index=False)
            cfg['expected_subjects'] = 7
            cfg['expected_runs'] = 6 * 4 + 2
            cfg['expected_primary_subjects'] = 6
            config = root / 'plan_skip.yaml'
            config.write_text(yaml.safe_dump(cfg), encoding='utf-8')
            out = run(config, root)
            coverage = pd.read_csv(out / 'cohort.tsv', sep='\t')
            sub7 = coverage.loc[coverage.subject == 'sub-7'].iloc[0]
            self.assertEqual(sub7.status, 'skipped_insufficient_runs')
            manifest = yaml.safe_load((out / 'manifest.json').read_text(encoding='utf-8'))
            self.assertEqual(manifest['n_primary_subjects'], 6)
            self.assertEqual(manifest['n_skipped_subjects'], 1)


if __name__ == '__main__':
    unittest.main()
