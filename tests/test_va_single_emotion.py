"""Separated-emotion GLMs must be refitted, not relabeled joint-model slopes."""
from __future__ import annotations

import os
import unittest

import numpy as np
import pandas as pd

from emotion_fmri.va_single_emotion import (
    THREAD_ENV_VARS,
    configure_worker_threads,
    ensure_run_table,
    fit_coefficients,
    single_designs,
    test_effect as group_effect,
)


class SeparatedEmotionGLM(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(10)
        n = 260
        arousal = rng.normal(size=n)
        valence = -.75*arousal + .5*rng.normal(size=n)
        self.visuals = ['brightness_mean', 'contrast_rms_mean', 'motion_mean', 'flicker_mean']
        common = pd.DataFrame(dict(video=rng.normal(size=n), valence=valence, arousal=arousal,
                                   motion_nuisance=rng.normal(size=n), constant=np.ones(n)))
        joint = common.copy()
        for name in self.visuals:
            joint[name] = rng.normal(size=n)
        self.designs = dict(emotion=common, joint=joint)
        self.cfg = dict(glm=dict(min_residual_df=30))

    def test_only_the_other_emotion_dimension_is_removed(self):
        result = single_designs(self.designs, self.cfg, self.visuals)
        self.assertEqual(len(result), 4)
        for (dimension, model), design in result.items():
            other = 'arousal' if dimension == 'valence' else 'valence'
            self.assertNotIn(other, design)
            self.assertIn(dimension, design)
            pd.testing.assert_frame_equal(design, self.designs[model].drop(columns=other))
            for nuisance in ['video', 'motion_nuisance', 'constant']:
                np.testing.assert_array_equal(design[nuisance], self.designs[model][nuisance])

    def test_refit_matches_independent_least_squares_and_differs_from_joint(self):
        d = self.designs['emotion']
        y = (.3*d.valence + .8*d.arousal + .2*d.motion_nuisance).to_numpy()[:,None]
        single = single_designs(self.designs, self.cfg, self.visuals)[('arousal', 'emotion')]
        actual = fit_coefficients(y, single, 'ols')
        expected = np.linalg.lstsq(single.to_numpy(), y, rcond=None)[0]
        np.testing.assert_allclose(actual, expected, atol=1e-12)
        joint = fit_coefficients(y, d, 'ols')
        self.assertAlmostEqual(joint[d.columns.get_loc('arousal'),0], .8)
        self.assertGreater(abs(actual[single.columns.get_loc('arousal'),0]-.8), .1)

    def test_duplicated_new_grid_and_missing_target_are_rejected(self):
        rows = [dict(roi='amygdala', dimension=dim, model=model, predictor=pred,
                     beta_per_run_sd=.1, beta_per_predictor_unit=.2)
                for dim in ['valence','arousal'] for model in ['emotion','joint']
                for pred in ([dim] if model=='emotion' else [dim,*self.visuals])]
        table = pd.DataFrame(rows)
        ensure_run_table(table,['amygdala'],self.visuals)
        with self.assertRaises(ValueError):
            ensure_run_table(pd.concat([table, table.iloc[:1]]),['amygdala'],self.visuals)
        with self.assertRaises(ValueError):
            ensure_run_table(table.iloc[1:],['amygdala'],self.visuals)

    def test_group_test_uses_subject_count_and_two_sided_tail(self):
        values=np.array([.1,.2,-.05,.2,.4,.1])
        result=group_effect(values)
        self.assertEqual(result['n_subjects'],6)
        self.assertEqual(result['df'],5)
        opposite=group_effect(-values)
        self.assertAlmostEqual(result['p_two_sided'],opposite['p_two_sided'])

    def test_worker_thread_configuration_updates_environment_and_validates_bounds(self):
        previous = {key: os.environ.get(key) for key in THREAD_ENV_VARS}
        try:
            configured = configure_worker_threads(3)
            self.assertEqual(configured, 3)
            for key in THREAD_ENV_VARS:
                self.assertEqual(os.environ.get(key), '3')
            with self.assertRaises(ValueError):
                configure_worker_threads(0)
            with self.assertRaises(ValueError):
                configure_worker_threads(True)
        finally:
            for key, value in previous.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value

    def test_arousal_single_design_removes_valence_quadratic(self):
        rng = np.random.default_rng(21)
        n = len(self.designs['emotion'])
        quad = rng.normal(size=n)
        designs_with_quad = {
            mode: frame.assign(valence_quadratic=quad)
            for mode, frame in self.designs.items()
        }
        result = single_designs(designs_with_quad, self.cfg, self.visuals)
        for mode in ('emotion', 'joint'):
            self.assertIn('valence_quadratic', result[('valence', mode)].columns)
            self.assertNotIn('valence_quadratic', result[('arousal', mode)].columns)
            self.assertNotIn('valence', result[('arousal', mode)].columns)

    def test_zero_variance_group_effect_guard(self):
        zero_res = group_effect(np.zeros(6))
        self.assertEqual(zero_res['t'], 0.0)
        self.assertEqual(zero_res['p_two_sided'], 1.0)
        self.assertEqual(zero_res['cohens_dz'], 0.0)
        with self.assertRaises(ValueError):
            group_effect(np.ones(6))


if __name__ == '__main__':
    unittest.main()
