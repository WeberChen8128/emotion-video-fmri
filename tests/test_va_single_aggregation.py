"""Synthetic full-cohort aggregation exercises effect contrasts and stability outputs."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from emotion_fmri.va_single_emotion import aggregate, large_signature
from emotion_fmri.va_stability import signature
from test_va_stability import fixture

ROOT = Path(__file__).resolve().parents[1]


class SingleEmotionAggregation(unittest.TestCase):
    def test_separated_effect_and_stability_inference_keep_subject_unit(self):
        with tempfile.TemporaryDirectory(prefix='single-aggregate-test-') as temp:
            root=Path(temp)
            base=fixture(root, n_subjects=6)
            reference=pd.read_csv(root/base['paths']['coefficients'],sep='\t',dtype={'run':str})
            options=dict(rois=base['rois'],visual_features=base['visual_predictors'],expected_subjects=6,
                         expected_runs=24,expected_primary_stability_subjects=6,
                         reference_coefficients=base['paths']['coefficients'],
                         inference={**base['inference'],'primary_effect_family':36,
                                    'secondary_exclusions':{'without_sub1':['sub-1']}},
                         interpretation={'status':'synthetic'})
            out=root/'single_result'
            folder=out/'run_checkpoints'
            folder.mkdir(parents=True)
            (root/'metadata').mkdir()
            (root/'metadata/stimulus_metadata.tsv').write_bytes((root/base['paths']['metadata']).read_bytes())
            standin=root/'not_an_image.dat'
            standin.write_bytes(b'Only a file identity used in this aggregation test.')
            expected=[]
            for (who,run_id),part in reference.groupby(['subject','run']):
                stem=f'{who}_run-{run_id}'
                scale=pd.read_csv(root/'events'/who/f'run-{run_id}_scaling.tsv',sep='\t').set_index('predictor').sd
                rows=[]
                for dim in ['valence','arousal']:
                    for row in part.itertuples():
                        if row.predictor not in [dim,*options['visual_features']]:
                            continue
                        # Adjusted emotions differ systematically from baseline,
                        # so the synthetic paired group effect is well defined.
                        factor=.9 if row.model=='joint' else 1.
                        rows.append(dict(subject=who,run=run_id,roi=row.roi,dimension=dim,model=row.model,
                                         predictor=row.predictor,run_predictor_sd=scale[row.predictor],
                                         beta_per_run_sd=row.beta_psc_per_run_sd*factor,
                                         beta_per_predictor_unit=row.beta_psc_per_run_sd*factor/scale[row.predictor]))
                path=folder/f'{stem}.tsv'
                pd.DataFrame(rows).to_csv(path,sep='\t',index=False)
                info=dict(coefficient_sha256=signature(path)['sha256'],inputs={'signals':{'bold':large_signature(standin)}})
                (folder/f'{stem}.json').write_text(json.dumps(info))
                pd.DataFrame([dict(absolute_difference=0.)]).to_csv(folder/f'{stem}_reference.tsv',sep='\t',index=False)
                pd.DataFrame([dict(rank=10,residual_df=100)]).to_csv(folder/f'{stem}_diagnostics.tsv',sep='\t',index=False)
                expected.append(dict(subject=who,run=run_id,bold=standin))
            cfg={'paths':{'output':root}}
            aggregate(options,cfg,root,out,expected)
            effects=pd.read_csv(out/'group_emotion_effects.tsv',sep='\t')
            stability=pd.read_csv(out/'stability/group_stability.tsv',sep='\t')
            self.assertEqual(len(effects),36)
            self.assertTrue(effects.n_subjects.eq(6).all())
            self.assertTrue(effects.df.eq(5).all())
            self.assertEqual(len(stability),12)
            self.assertTrue(stability.n_subjects.eq(6).all())
            self.assertIn('delta_mean_icc_a1',stability.columns)
            self.assertTrue(np.isfinite(stability.delta_mean_icc_a1).all())
            self.assertTrue(np.isfinite(effects.q_bh_36).all())
            self.assertTrue((out/'manifest.json').exists())


if __name__=='__main__':
    unittest.main()
