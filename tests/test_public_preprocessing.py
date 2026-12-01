"""Exercise public preprocessing interfaces on generated files without Docker or study data."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import nibabel as nib
import numpy as np
import pandas as pd
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from convert_events_to_bids import prepare
from import_study_bids import main as import_study_bids
from prepare_bids_copy import prepare as prepare_bids_copy
from run_fmriprep_va import build_command
from emotion_fmri.events import events_sidecar, prepare_bids_events
from emotion_fmri.storage import inventory_report, scan_raw, subject_id, validate_preprocessing


def make_input(tmp_path):
    subject = 'sub-900'
    bids = tmp_path / 'bids'
    func = bids / subject / 'func'
    anat = bids / subject / 'anat'
    logs = tmp_path / 'events'
    for folder in [func, anat, logs]:
        folder.mkdir(parents=True)
    stem = f'{subject}_task-emotion_run-01'
    image = nib.Nifti1Image(np.ones((2, 2, 2, 32), dtype=np.float32), np.eye(4))
    nib.save(image, func / f'{stem}_bold.nii.gz')
    nib.save(nib.Nifti1Image(np.ones((2, 2, 2)), np.eye(4)), anat / f'{subject}_T1w.nii.gz')
    (func / f'{stem}_bold.json').write_text('{"RepetitionTime": 1}')
    (bids / 'dataset_description.json').write_text('{"DatasetType":"raw"}')
    pd.DataFrame({
        'ID': [900, 900], 'Block': [1, 1], 'Equipment': [2, 2],
        'name_video': ['001', '002'], 'video_type': [1, 2],
    }).to_csv(logs / '900-Equipment2-Block1.csv', index=False)
    pd.DataFrame({
        'mark_name': [12, 1, 2],
        'time': ['2000-01-01 10:00:00.000', '2000-01-01 10:00:02.000', '2000-01-01 10:00:18.000'],
    }).to_csv(logs / '900-Equipment2-Block1Mark.csv', index=False)
    args = SimpleNamespace(event_dir=logs, bids_dir=bids, task='emotion', duration=8.0, trigger_code=12,
                           equipment=2, expected_trials=2, participant_label=[subject])
    entry, = prepare(args)
    entry.events.to_csv(entry.destination, sep='\t', index=False)
    cohort = tmp_path / 'cohort.tsv'
    cohort.write_text(f'subject\trun\tinclude\treason\n{subject}\t01\t1\tsynthetic\n')
    cfg = dict(paths=dict(bids=bids, cohort=cohort, fmriprep=tmp_path / 'preproc'),
               dataset=dict(task='emotion', space='MNI152NLin2009cAsym', resolution='2', expected_trials=2),
               glm=dict(slice_time_ref='from_sidecar'))
    return entry, cfg


def launch_args(tmp_path):
    return SimpleNamespace(work_dir=tmp_path / 'work', nthreads=8, omp_nthreads=8,
                           mem_mb=12000, license=None, image='nipreps/fmriprep:25.2.1')


class PublicPreprocessingTests(unittest.TestCase):
    def setUp(self):
        workspace = tempfile.TemporaryDirectory(prefix="public-preproc-")
        self.addCleanup(workspace.cleanup)
        self.temp = Path(workspace.name)

    def test_import_preview_leaves_outputs_absent(self):
        # The inventory needs the scanner's filenames only. No images or
        # private identifiers are needed to exercise the series selection.
        raw = self.temp / 'dicom'
        exam = raw / 'sub900_20000101' / 'exam'
        for series in ('T1_MPRAGE_SAG_ISO_1MM_0001', 'EP2D_BOLD_TASK_BLOCK1_0002'):
            folder = exam / series
            folder.mkdir(parents=True)
            (folder / 'slice.dcm').touch()
        events = self.temp / 'logs'
        events.mkdir()
        for suffix in ('.csv', 'Mark.csv'):
            (events / f'900-Equipment2-Block1{suffix}').touch()
        output = self.temp / 'bids'
        records = self.temp / 'records'
        command = ['import_study_bids.py', '--raw-dir', str(raw), '--bids-dir', str(output),
                   '--event-dir', str(events), '--records', str(records), '--subject', '900',
                   '--runs', '01', '--expected-trials', '2']
        with patch.object(sys, 'argv', command):
            import_study_bids()
        self.assertFalse(output.exists())
        self.assertFalse(records.exists())

    def test_events_and_preview(self):
        tmp_path = self.temp
        entry, cfg = make_input(tmp_path)
        assert entry.events['onset'].tolist() == [2.0, 18.0]
        assert entry.events['duration'].tolist() == [8.0, 8.0]
        assert entry.events['video_id'].tolist() == ['001', '002']
        command = build_command(cfg, launch_args(tmp_path))
        assert f'{cfg["paths"]["bids"]}:/data:ro' in command
        assert command[command.index('--use-syn-sdc') + 1] == 'error'
        assert command[command.index('--output-spaces') + 1] == 'MNI152NLin2009cAsym:res-2'
        assert not cfg['paths']['fmriprep'].exists()


    def test_preprocessing_rejects_extra_unlisted_task_run(self):
        tmp_path = self.temp
        entry, cfg = make_input(tmp_path)
        extra = entry.bold.with_name(entry.bold.name.replace('run-01', 'run-02'))
        extra.touch()
        with self.assertRaisesRegex(ValueError, 'list all task runs'):
            build_command(cfg, launch_args(tmp_path))


    def test_qc_reference_matches_model_sidecar(self):
        tmp_path = self.temp
        entry, cfg = make_input(tmp_path)
        pre = cfg['paths']['fmriprep']
        func = pre / 'sub-900/func'
        func.mkdir(parents=True)
        (pre / 'dataset_description.json').write_text('{"DatasetType":"derivative"}')
        (pre / 'sub-900.html').write_text('Synthetic report')
        stem = 'sub-900_task-emotion_run-01'
        spatial = stem + '_space-MNI152NLin2009cAsym_res-2'
        nib.save(nib.load(entry.bold), func / f'{spatial}_desc-preproc_bold.nii.gz')
        nib.save(nib.Nifti1Image(np.ones((2, 2, 2)), np.eye(4)), func / f'{spatial}_desc-brain_mask.nii.gz')
        (func / f'{spatial}_desc-preproc_bold.json').write_text('{"StartTime":0.4}')
        pd.DataFrame({'framewise_displacement': [0.1]*32, 'std_dvars': [1.0]*32}).to_csv(
            func / f'{stem}_desc-confounds_timeseries.tsv', sep='\t', index=False)
        launch = pre / 'launch.json'
        launch.write_text(json.dumps(dict(status='complete', subjects=['sub-900'], exit_code=0,
                                         command=build_command(cfg, launch_args(tmp_path)))))
        report = validate_preprocessing(cfg, launch)
        self.assertAlmostEqual(report['runs'][0]['configured_glm_reference_s'], .4)
        self.assertAlmostEqual(report['runs'][0]['timing_difference_s'], 0.)
        self.assertNotIn(str(tmp_path), json.dumps(report))

    def test_configurable_subject_patterns_and_date_redaction(self):
        with self.assertRaises(ValueError):
            subject_id('20240512_CUSTOMSITE_07')
        self.assertEqual(
            subject_id('20240512_CUSTOMSITE_07', patterns=[r'\d{8}_CUSTOMSITE_(\d+)']),
            'sub-7',
        )
        raw = self.temp / 'dicom_site'
        exam = raw / '20240512_CUSTOMSITE_07' / 'exam_20240512'
        for series in ('T1_MPRAGE_SAG_ISO_1MM_0001', 'EP2D_BOLD_TASK_BLOCK1_0002'):
            folder = exam / series
            folder.mkdir(parents=True)
            (folder / 'slice.dcm').touch()
        events = self.temp / 'event_logs'
        events.mkdir()
        for suffix in ('.csv', 'Mark.csv'):
            (events / f'7-Equipment2-Block1{suffix}').touch()
        scans = scan_raw(raw, events, subject_patterns=[r'\d{8}_CUSTOMSITE_(\d+)'])
        dest = self.temp / 'inventory_out'
        inventory_report(scans, events, dest)
        serialized = (dest / 'raw_inventory.json').read_text(encoding='utf-8')
        self.assertNotIn('20240512', serialized)
        self.assertNotIn(str(self.temp), serialized)
        self.assertIn('<RAW_ROOT>/<DATE>_CUSTOMSITE_07', serialized)

    def test_events_library_and_copy_manifest_portability(self):
        entry, _ = make_input(self.temp)
        direct = prepare_bids_events(
            self.temp / 'events',
            self.temp / 'bids',
            expected_trials=2,
            participant_label=['sub-900'],
        )
        self.assertEqual(len(direct), 1)
        self.assertEqual(direct[0].destination, entry.destination)
        self.assertIn('onset', events_sidecar('emotion', 8.0, 12))
        source_bids = self.temp / 'bids'
        bom_file = source_bids / 'dataset_description.json'
        bom_file.write_bytes(b'\xef\xbb\xbf' + bom_file.read_bytes())
        target_bids = self.temp / 'bids_clean'
        changed = prepare_bids_copy(source_bids, target_bids)
        self.assertEqual(len(changed), 1)
        manifest_text = (self.temp / 'bids_clean_copy_manifest.json').read_text(encoding='utf-8')
        self.assertNotIn(str(self.temp), manifest_text)
