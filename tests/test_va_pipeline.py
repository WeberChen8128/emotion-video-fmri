"""Scientific invariants and a synthetic end-to-end integration test (not real-data validation)."""
from __future__ import annotations

import copy
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

import nibabel as nib
import numpy as np
import pandas as pd
from nilearn.glm.first_level import make_first_level_design_matrix

from emotion_fmri.design import variance_inflation_factors
from emotion_fmri.va import (aggregate_ratings, load_settings, model_events, prepare_metadata,
                             require_stage, save)
from emotion_fmri.va_encoding import nested_predictions, encode, encoding_group
from emotion_fmri.va_imaging import (discover, prepare_events, preflight, first_level, group_maps,
                                    roi_effects, trial_targets, make_design, run_timing_config)


class VAInvariants(unittest.TestCase):
    def test_preprocessed_subject_override_selects_repair(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            cfg = copy.deepcopy(load_settings(ROOT / 'config/study.yaml'))
            cfg['paths'].update(bids=str(base/'bids'), fmriprep=str(base/'main'), cohort=str(base/'cohort.tsv'))
            cfg['preprocessed_subject_roots'] = {'sub-2': str(base/'repair')}
            save(pd.DataFrame([dict(subject='sub-2', run='01', include=1, reason='test')]), cfg['paths']['cohort'])
            stem = 'sub-2_task-emotion_run-01'
            raw = base/'bids/sub-2/func'; raw.mkdir(parents=True)
            (raw/f'{stem}_bold.nii.gz').touch(); (raw/f'{stem}_events.tsv').touch()
            for label in ['main', 'repair']:
                func = base/label/'sub-2/func'; func.mkdir(parents=True)
                for suffix in ['space-MNI152NLin2009cAsym_res-2_desc-preproc_bold.nii.gz',
                               'space-MNI152NLin2009cAsym_res-2_desc-brain_mask.nii.gz',
                               'desc-confounds_timeseries.tsv']:
                    (func/f'{stem}_{suffix}').touch()
            rows = discover(cfg)
            self.assertEqual(len(rows), 1)
            for key in ['bold', 'mask', 'confounds']:
                self.assertIn('repair', str(rows[0][key]))

    def test_sidecar_timing_uses_seconds_divided_by_tr(self):
        with tempfile.TemporaryDirectory() as tmp:
            bold = Path(tmp)/'bold.nii.gz'
            sidecar = Path(tmp)/'bold.json'
            cfg = {'glm': {'slice_time_ref': 'from_sidecar'}}
            sidecar.write_text(json.dumps({'StartTime': .451}))
            self.assertAlmostEqual(run_timing_config(cfg, bold, 2.)['glm']['slice_time_ref'], .2255)
            self.assertEqual(cfg['glm']['slice_time_ref'], 'from_sidecar')
            sidecar.write_text(json.dumps({'StartTime': 2.}))
            with self.assertRaises(ValueError):
                run_timing_config(cfg, bold, 2.)
            sidecar.write_text(json.dumps({'RepetitionTime': 2.}))
            with self.assertRaisesRegex(ValueError, 'StartTime'):
                run_timing_config(cfg, bold, 2.)
            for invalid_ref in (-0.1, 1.1, True):
                with self.assertRaises(ValueError):
                    run_timing_config({'glm': {'slice_time_ref': invalid_ref}}, bold, 2.)
            self.assertEqual(run_timing_config({'glm': {'slice_time_ref': 0.5}}, bold, 2.)['glm']['slice_time_ref'], 0.5)

    def setUp(self):
        self.cfg = load_settings(ROOT / 'config/study.yaml')

    def test_ratings_missing_counts_and_duplicate_rejection(self):
        frame = pd.DataFrame({'subject_label': ['s1', 's2', 's3'], 'video_no': ['1']*3,
                              'valence_rating': [2, 4, np.nan], 'arousal_rating': [3, 6, 9]})
        settings = {**self.cfg['ratings'], 'min_valid': 2}
        result = aggregate_ratings([frame], settings).iloc[0]
        self.assertEqual(result.valence, 3)
        self.assertEqual(result.valence_n, 2)
        self.assertEqual(result.arousal, 6)
        with self.assertRaises(ValueError):
            aggregate_ratings([frame, frame], settings)

    def test_primary_regressors_identical_across_control_models(self):
        rng = np.random.default_rng(42)
        trials = pd.DataFrame({c: rng.normal(size=20) for c in ['valence', 'arousal', 'brightness_mean', 'contrast_rms_mean', 'motion_mean', 'flicker_mean']})
        trials['onset'] = np.arange(20)*17.; trials['duration'] = 8.
        emotion, _ = model_events(trials, self.cfg, False)
        joint, _ = model_events(trials, self.cfg, True)
        for col in ['valence', 'arousal']:
            x = emotion.loc[emotion.trial_type == col, 'modulation'].to_numpy()
            y = joint.loc[joint.trial_type == col, 'modulation'].to_numpy()
            np.testing.assert_array_equal(x, y)
            self.assertAlmostEqual(x.mean(), 0.)
            self.assertAlmostEqual(x.std(ddof=0), 1.)

    def test_outer_test_outcomes_cannot_affect_predictions_or_alpha(self):
        rng = np.random.default_rng(30)
        runs = np.repeat(np.arange(4), 20)
        x = rng.normal(size=(80, 3)); y = x[:, 0]*2 + rng.normal(size=80)*.2
        p1, f1 = nested_predictions(x, y, runs, [.1, 1., 10.])
        changed = y.copy(); changed[runs == 0] += 100 * rng.normal(size=20)
        p2, f2 = nested_predictions(x, changed, runs, [.1, 1., 10.])
        np.testing.assert_array_equal(p1[runs == 0], p2[runs == 0])
        self.assertEqual(f1.iloc[0].alpha, f2.iloc[0].alpha)
        self.assertGreater(1-np.sum((y-p1)**2)/np.sum((y-y.mean())**2), .9)

    def test_within_run_demeaning_makes_encoding_invariant_to_run_baseline_offsets(self):
        rng = np.random.default_rng(77)
        runs = np.repeat(np.arange(4), 20)
        x = rng.normal(size=(80, 3))
        y = 1.5 * x[:, 0] - 0.8 * x[:, 1] + rng.normal(size=80) * 0.25
        shifted = y + np.repeat([100.0, -45.0, 30.0, -80.0], 20)
        p_clean, f_clean = nested_predictions(x, y, runs, [0.1, 1.0, 10.0])
        p_shift, f_shift = nested_predictions(x, shifted, runs, [0.1, 1.0, 10.0])
        np.testing.assert_allclose(p_clean, p_shift, atol=1e-12)
        np.testing.assert_allclose(f_clean.alpha.to_numpy(), f_shift.alpha.to_numpy(), atol=1e-12)
        np.testing.assert_allclose(f_clean.r2.to_numpy(), f_shift.r2.to_numpy(), atol=1e-12)

    def test_full_design_vif_captures_nuisance_collinearity(self):
        rng = np.random.default_rng(19)
        n = 120
        motion = rng.normal(size=n)
        design = pd.DataFrame({
            'video': rng.normal(size=n),
            'valence': rng.normal(size=n),
            'arousal': 0.92 * motion + 0.30 * rng.normal(size=n),
            'framewise_displacement': motion,
            'constant': np.ones(n),
        })
        vif = variance_inflation_factors(design, ['valence', 'arousal']).set_index('regressor')['vif']
        self.assertLess(vif['valence'], 1.3)
        self.assertGreater(vif['arousal'], 5.0)

    def test_joint_predictor_absence_is_not_silently_tolerated(self):
        trials = pd.DataFrame({'valence': [1, 2], 'arousal': [3, 4], 'onset': [0, 10], 'duration': [2, 2]})
        with self.assertRaises(KeyError):
            model_events(trials, self.cfg, True)

    def test_collinear_design_fails_instead_of_regularizing(self):
        ev = pd.DataFrame({'onset': [2, 20], 'duration': [2, 2], 'trial_type': ['video']*2})
        # This unit test starts after the timing sidecar has been read.
        self.cfg['glm']['slice_time_ref'] = 0.5
        x = np.arange(100, dtype=float)
        nuisance = pd.DataFrame({'a': x, 'b': x})
        with self.assertRaises((ValueError, UserWarning)):
            make_design(ev, nuisance, 100, 1., self.cfg)

class VAIntegration(unittest.TestCase):
    def test_synthetic_pipeline(self):
        """Exercise real Nilearn fits and nested CV on small synthetic NIfTI data."""
        cfg = load_settings(ROOT / 'config/study.yaml')
        rng = np.random.default_rng(2026)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = copy.deepcopy(cfg)
            cfg['paths'] = {k: str(root / k) for k in cfg['paths']}
            cfg['paths']['cohort'] = str(root / 'cohort.tsv')
            cfg['paths']['rois'] = str(root / 'rois.tsv')
            cfg['paths']['metadata'] = str(root / 'metadata.tsv')
            cfg['paths']['features'] = str(root / 'features.tsv')
            cfg['dataset']['expected_trials'] = 8
            cfg['glm']['smoothing_fwhm'] = None
            cfg['glm']['min_residual_df'] = 20
            cfg['inference']['bootstrap_samples'] = 100
            cfg['encoding']['alphas'] = [.1, 10.]
            n = 32
            arousal = rng.uniform(2, 7, n)
            meta = pd.DataFrame({'video_id': [str(i) for i in range(n)], 'valence': rng.uniform(2, 7, n), 'arousal': arousal})
            features = pd.DataFrame({'video_id': meta.video_id, 'brightness_mean': rng.normal(size=n),
                                     'contrast_rms_mean': rng.normal(size=n), 'motion_mean': .5*arousal+rng.normal(size=n),
                                     'flicker_mean': rng.normal(size=n)})
            save(meta, cfg['paths']['metadata']); save(features, cfg['paths']['features'])
            all_metadata = meta.merge(features, on='video_id')
            entries = []
            affine = np.diag([2., 2., 2., 1.]); shape = (4, 4, 4)
            roi = np.zeros(shape, np.uint8); roi[:2] = 1
            nib.Nifti1Image(roi, affine).to_filename(root / 'roi.nii.gz')
            save(pd.DataFrame([dict(roi='test_roi', mask='roi.nii.gz', space=cfg['dataset']['space'])]), cfg['paths']['rois'])
            for s in range(1, 4):
                subject = f'sub-{s}'
                raw_dir = Path(cfg['paths']['bids']) / subject / 'func'; raw_dir.mkdir(parents=True)
                pre_dir = Path(cfg['paths']['fmriprep']) / subject / 'func'; pre_dir.mkdir(parents=True)
                for r in range(1, 5):
                    run = f'{r:02d}'; entries.append(dict(subject=subject, run=run, include=1, reason='synthetic'))
                    trials = all_metadata.iloc[(r-1)*8:r*8].copy()
                    trials['onset'] = 3 + np.arange(8)*12.; trials['duration'] = 2.
                    stem = f'{subject}_task-emotion_run-{run}'
                    save(trials[['video_id', 'onset', 'duration']], raw_dir / f'{stem}_events.tsv')
                    events, _ = model_events(trials, cfg, True)
                    design = make_first_level_design_matrix(np.arange(110)+.5, events=events, hrf_model='spm', drift_model='cosine', high_pass=.01)
                    signal = 2*design.arousal.to_numpy() + design.valence.to_numpy() + 2*design.motion_mean.to_numpy()
                    data = 1000 + 10*signal[None,None,None,:] + rng.normal(size=(*shape,110))*2
                    img = nib.Nifti1Image(data.astype('float32'), affine); img.header.set_zooms((2.,2.,2.,1.))
                    img.to_filename(raw_dir / f'{stem}_bold.nii.gz')
                    img.to_filename(pre_dir / f'{stem}_space-MNI152NLin2009cAsym_res-2_desc-preproc_bold.nii.gz')
                    # The synthetic volumes were generated at the midpoint of each TR.
                    sidecar = pre_dir / f'{stem}_space-MNI152NLin2009cAsym_res-2_desc-preproc_bold.json'
                    sidecar.write_text(json.dumps({'StartTime': 0.5}))
                    nib.Nifti1Image(np.ones(shape,np.uint8), affine).to_filename(pre_dir / f'{stem}_space-MNI152NLin2009cAsym_res-2_desc-brain_mask.nii.gz')
                    conf_cols = [
                        *cfg['confounds']['base'],
                        *[f'a_comp_cor_{idx:02d}' for idx in range(10)],
                        'cosine00',
                        'cosine01',
                    ]
                    conf = pd.DataFrame(rng.normal(size=(110, len(conf_cols))), columns=conf_cols)
                    t_idx = np.arange(110, dtype=float)
                    conf['cosine00'] = np.sqrt(2.0 / 110.0) * np.cos(np.pi * (t_idx + 0.5) / 110.0)
                    conf['cosine01'] = np.sqrt(2.0 / 110.0) * np.cos(2.0 * np.pi * (t_idx + 0.5) / 110.0)
                    conf['framewise_displacement'] = abs(conf.framewise_displacement)
                    conf.loc[0, ['framewise_displacement', 'std_dvars']] = np.nan
                    save(conf, pre_dir / f'{stem}_desc-confounds_timeseries.tsv')
                    conf_meta = {
                        **{f'a_comp_cor_{idx:02d}': {'Mask': 'combined', 'Retained': True} for idx in range(6)},
                        **{f'a_comp_cor_{idx:02d}': {'Mask': 'WM', 'Retained': True} for idx in range(6, 8)},
                        **{f'a_comp_cor_{idx:02d}': {'Mask': 'CSF', 'Retained': True} for idx in range(8, 10)},
                    }
                    (pre_dir / f'{stem}_desc-confounds_timeseries.json').write_text(json.dumps(conf_meta), encoding='utf-8')
            save(pd.DataFrame(entries), cfg['paths']['cohort'])
            prepare_metadata(cfg); prepare_events(cfg); preflight(cfg); first_level(cfg)
            group_maps(cfg); roi_effects(cfg); trial_targets(cfg); encode(cfg); encoding_group(cfg)
            spec = importlib.util.spec_from_file_location('va_cli', ROOT / 'scripts/run_va_pipeline.py')
            module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
            module.report(cfg)
            output = Path(cfg['paths']['output'])
            qc_table = pd.read_csv(output / 'first_level/sub-1/confounds_qc.tsv', sep='\t')
            self.assertTrue(qc_table.n_acompcor.eq(5).all())
            self.assertTrue(qc_table.n_cosine.eq(2).all())
            saved_design = pd.read_csv(output / 'first_level/sub-1/joint_run-01_design.tsv', sep='\t')
            self.assertIn('cosine00', saved_design.columns)
            self.assertFalse(any(col.startswith('drift_') for col in saved_design.columns))
            joint = nib.load(output / 'first_level/sub-1/joint_arousal_effect_size.nii.gz').get_fdata()
            self.assertGreater(joint.mean(), .8)
            before = nib.load(output / 'first_level/sub-1/emotion_arousal_effect_size.nii.gz').get_fdata()
            difference = nib.load(output / 'first_level/sub-1/difference_arousal_effect_size.nii.gz').get_fdata()
            np.testing.assert_allclose(difference, joint-before, atol=1e-6)
            contributions = pd.read_csv(output / 'encoding/subject_contributions.tsv', sep='\t')
            self.assertEqual(contributions.subject.nunique(), 3)
            self.assertTrue(np.isfinite(contributions.value).all())
            scores = pd.read_csv(output / 'encoding/subject_scores.tsv', sep='\t')
            np.testing.assert_allclose(scores.loc[scores.model == 'baseline', 'value'].to_numpy(), 0.0, atol=1e-12)
            self.assertGreater(scores.loc[scores.model == 'joint', 'value'].mean(), .5)
            with self.assertRaisesRegex(ValueError, 'provenance mismatch'):
                require_stage(cfg, 'trial_targets', expected_details={'target_method': 'subject_anatomical_LSA_PSC_v1'})
            manifest_text = (output / 'first_level/manifest.json').read_text(encoding='utf-8')
            effective_text = (output / 'first_level/effective_config.yaml').read_text(encoding='utf-8')
            self.assertNotIn(str(root), manifest_text)
            self.assertNotIn(str(root), effective_text)
            # A silently edited event table must invalidate downstream input provenance.
            trial_file = output / 'events/sub-1/run-01_trials.tsv'
            original = trial_file.read_bytes()
            trial_file.write_bytes(original + b'\n')
            with self.assertRaises(ValueError):
                require_stage(cfg, 'first_level')
            trial_file.write_bytes(original)
            missing = pd.DataFrame(entries + [dict(subject='sub-999', run='01', include=1, reason='test')])
            save(missing, cfg['paths']['cohort'])
            with self.assertRaises(ValueError):
                discover(cfg)
            with self.assertRaises(ValueError):
                require_stage(cfg, 'events')


if __name__ == '__main__':
    unittest.main()
