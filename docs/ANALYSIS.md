# Running the study analysis

Run the [synthetic example](../examples/synthetic/README.md) to try the model comparison with generated data. To estimate research results on a local dataset, run the stages below from the checkout root. They assume the single-session BIDS layout and run structure described in [input contracts](DATA.md). ROI transformations use ANTs from the fMRIPrep container. Commands operate on private data and may require substantial storage and computation.

1. Prepare the BIDS dataset, events and fMRIPrep outputs following [the preprocessing guide](PREPROCESSING.md). Review the coverage, registration and signal-quality reports.
2. Prepare the private cohort, ratings and features. Copy [study.yaml](../config/study.yaml) to `config/study.local.yaml` and configure its paths. The example cohort and mask lists document file formats. The six subject-specific anatomical ROIs used below are generated from FreeSurfer labels. The optional generic ROI command in `run_va_pipeline.py` instead accepts masks from the ROI list.
3. Build the full-cohort voxelwise model, validate maps and create the subject-specific ROI masks and summaries.

```sh
python scripts/run_full_exploratory.py --config config/study.local.yaml
python scripts/validate_full_exploratory_maps.py --config config/study.local.yaml
python scripts/summarize_full_rois.py --config config/study.local.yaml
```

4. Estimate ROI-level targets and fit the statistics appropriate to each question.

```sh
python scripts/analyze_direct_roi_glm_features.py --config config/study.local.yaml
python scripts/run_full_feature_contributions.py --config config/study.local.yaml
python scripts/analyze_relative_neutral_roi.py --config config/study.local.yaml
python scripts/analyze_statistical_feature_effects.py --config config/study.local.yaml
```

The first command refits simultaneous V+A models to mean ROI BOLD time series. The second fits separate trial regressors for each run (least squares all, LSA) into the isolated `anatomical_trial_targets` stage, then trains nested ridge predictors of within-run demeaned trial coefficients. The last two reuse that anatomical trial coefficient table, one comparing rating-defined stimulus groups (including paired visual-adjustment contrasts) and the other fitting conditional slopes and descriptive partial R². Incoming features may be correlated. An in-sample decrease in squared error and a prediction gain on a held-out run have different interpretations.

5. Copy [stability.yaml](../config/stability.yaml) and [single_emotion.yaml](../config/single_emotion.yaml) to `config/stability.local.yaml` and `config/single_emotion.local.yaml`. Set their source configuration to the private study YAML from step 2, point to the actual preceding stage outputs, and specify the expected cohort/run counts and any sensitivity exclusions. The shipped counts describe a fictional example. Replace them with values from your own cohort. These branches assume the four-run design; participants with exactly three runs contribute supplementary stability descriptions.

```sh
python scripts/run_va_stability.py --config config/stability.local.yaml
python scripts/run_single_emotion_glm.py --config config/single_emotion.local.yaml
```

Both the whole-brain and direct ROI GLMs rescale run-standardized coefficients by each run's predictor SD to express slopes in percent BOLD change per raw predictor unit (rating point), aggregated with equal run weights within each participant. Stability analyses evaluate paired reductions in squared split-half slope differences ($D$) jointly with scale-free $\text{ICC}(A,1)$ and slope amplitude so that shrinkage toward zero is not mistaken for improved reliability. The single-dimension branch refits four designs to the ROI BOLD series and uses the simultaneous fit as an extraction check.

## Reviewing model outputs

Inspect the included runs, design matrices, available residual degrees of freedom and ROI coverage before interpreting group results. Configure the HRF, smoothing, high-pass filtering, noise model and nuisance regressors for the intended application. Each participant contributes one estimate to group inference. Review the units, uncertainty and multiple-testing family for each output.

Keep locally generated study outputs in private directories.
