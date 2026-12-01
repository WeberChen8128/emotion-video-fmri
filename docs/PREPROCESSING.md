# Preparing research data for the analysis

The analysis accepts single-session, single-echo BIDS task runs and fMRIPrep derivatives. The synthetic ROI example runs independently. This guide describes the research-data route from acquisitions to checked inputs.

## 1. Build or supply BIDS

For each selected participant, supply T1 anatomy and a compressed 4D BOLD image, JSON metadata and events for each run. The importer expects filenames of the form `sub-<label>/func/sub-<label>_task-emotion_run-01_{bold.nii.gz,bold.json,events.tsv}`. Transfer-sensitive files, local conversion manifests and fMRIPrep HTML reports belong in private storage.

**Optional scanner import.** The importer uses dcm2niix and the acquisition naming conventions in [storage.py](../src/emotion_fmri/storage.py). Each subject has one exam directory with T1 MPRAGE, optional T2 SPACE, and EP2D task block series numbered 1–4. It omits incomplete phase-only field maps. If the scanner used different sequence names, supply an existing validated BIDS dataset or adapt the role mapping. The label and trial count below are fictional examples.

```sh
python scripts/import_study_bids.py --raw-dir data/dicom --event-dir data/events --bids-dir data/bids --records data/import_records --subject 900 --runs 01 02 --expected-trials 20
```

The first invocation previews the chosen participant and runs. Append `--execute` for conversion. Provide `--dcm2niix` if it is outside PATH. The importer writes validated events along with the images. A repeated acquisition requires an explicit decision in the four-column [selection template](../config/va_series_selection.example.tsv), supplied with `--selection`. Import writes acquisition-level audit records to the private records directory. Keep that directory together with its corresponding BIDS dataset. An interruption can leave a staging directory for manual inspection.

**Adding events to existing BIDS.** This entrypoint is useful when images were converted separately and still lack events:

```sh
python scripts/convert_events_to_bids.py --bids-dir data/bids --event-dir data/events --expected-trials 20 --dry-run
```

After reviewing the preview, run the same command without `--dry-run`. The source consists of ordered trial logs named `<ID>-Equipment2-Block<run>.csv` and corresponding `...Block<run>Mark.csv`. The scanner trigger (code 12) sets time zero. The software matches the expected number of markers to the trial order, subtracts the trigger time from each marker, assigns each video the supplied event duration, and verifies that the last presentation ends within the scan. The raw numeric video category is preserved; V/A are joined later from stimulus ratings. Validate the resulting BIDS dataset before preprocessing.

## 2. Prepare the launch configuration

Copy [study.yaml](../config/study.yaml) to a local configuration. Set `paths.bids`, `paths.fmriprep` and `paths.cohort` to private locations. The TSV lists `subject`, `run`, `include` and `reason`. Within each selected subject list all available runs of the selected task for preprocessing: Docker filters by participant and task. Later analyses can use a narrower cohort. The example analysis configuration also declares how downstream modelling uses the sidecar timing reference.

The example runner uses Docker image `nipreps/fmriprep:25.2.1`, FreeSurfer reconstruction, SyN correction with `--use-syn-sdc error`, and MNI152NLin2009cAsym at 2 mm. The public runner exposes CPU and memory settings separately. Install Docker, supply the local FreeSurfer license via `FS_LICENSE` or `--license-file`, and choose disjoint raw BIDS, derivative and work directories. Install dcm2niix only if importing DICOM.

```sh
python scripts/run_fmriprep_va.py --config config/study.yaml --work-dir work/fmriprep
```

Preview validates selected inputs and prints Docker arguments. Append `--execute` to launch with empty output and work directories. The BIDS tree and license bind read-only. A private `launch_<timestamp>.json` in the derivative root records completion, container information and parameters. Technical smoke mode (`--quick-smoke`) skips steps needed by the anatomical ROI workflow; use distinct directories for a smoke run. Local work caches stay available after exit. The public runner starts fresh jobs; historical machine-specific restart and cache-removal commands are outside this entrypoint.

## 3. Check the derivatives

```sh
python scripts/check_preprocessing.py --config config/study.yaml --launch-record data/fmriprep/launch_TIMESTAMP.json --save-json data/qc/output_checks.json
```

Replace the launch filename with the successful record produced by the preceding command. This checks the selected run count through the cohort, reads the BOLD gzip stream through its trailer, and compares dimensions, affine, TR, finite values, mask coverage, event duration and confounds length. It reports FD, high-motion volume counts and the model timing reference. A gross signal guard flags runs with over 1% nonpositive masked temporal means. Review each participant’s fMRIPrep HTML, especially distortion correction, anatomical alignment and signal coverage, before scientific inclusion. If a subject was repaired, validate the repaired root using its own successful launch record and single-subject cohort.
