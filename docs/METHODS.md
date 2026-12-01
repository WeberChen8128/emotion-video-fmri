# Technical Methods Specification

This document specifies the preprocessing, statistical modeling, cross-run prediction, and internal stability formulations implemented in this repository. Every parameter and equation below corresponds directly to the active code paths.

## 1. Pipeline Overview

| Stage | Primary module or script | Core methodological specification |
|---|---|---|
| Event timing and BIDS conversion | [`src/emotion_fmri/events.py`](../src/emotion_fmri/events.py), [`scripts/convert_events_to_bids.py`](../scripts/convert_events_to_bids.py) | Scanner trigger marker (`12`) sets $t = 0\text{ s}$; subsequent markers verify trial order (`video_type`) and define trial onsets in seconds with fixed $8.0\text{ s}$ presentation durations. |
| Anatomical and functional preprocessing | [`scripts/run_fmriprep_va.py`](../scripts/run_fmriprep_va.py), [`src/emotion_fmri/storage.py`](../src/emotion_fmri/storage.py) | `nipreps/fmriprep:25.2.1` with FreeSurfer surface reconstruction, fieldmap-less susceptibility distortion correction (`--use-syn-sdc error`), and normalization to `MNI152NLin2009cAsym` at $2\text{ mm}$ isotropic resolution. |
| Stimulus ratings and visual covariates | [`src/emotion_fmri/va.py`](../src/emotion_fmri/va.py) | External ratings (`[1, 9]`, minimum 10 valid raters per video and dimension) are aggregated by stimulus mean; merged one-to-one with precomputed `brightness_mean`, `contrast_rms_mean`, `motion_mean`, and `flicker_mean`. |
| First- and second-level whole-brain GLMs | [`src/emotion_fmri/va_imaging.py`](../src/emotion_fmri/va_imaging.py), [`scripts/summarize_full_exploratory.py`](../scripts/summarize_full_exploratory.py) | Paired unadjusted (`emotion`) and visually adjusted (`joint`) AR(1) GLMs with $5.0\text{ mm}$ FWHM smoothing, rescaled per run to percent signal change per raw predictor unit and averaged with equal run weights within each participant. |
| Anatomical ROI parcellation and direct GLMs | [`scripts/summarize_full_rois.py`](../scripts/summarize_full_rois.py), [`scripts/analyze_direct_roi_glm_features.py`](../scripts/analyze_direct_roi_glm_features.py) | Subject-specific bilateral FreeSurfer `aparcaseg` labels warped to MNI space via `antsApplyTransforms` (`GenericLabel`); compares post-GLM voxel averaging against pre-GLM spatial BOLD averaging on identical percent-BOLD-per-unit scales. |
| Separated single-dimension ROI GLMs | [`src/emotion_fmri/va_single_emotion.py`](../src/emotion_fmri/va_single_emotion.py) | Refits four runwise designs (`valence`-only and `arousal`-only, each before and after visual adjustment), isolating omitted-dimension covariance from visual confounding. |
| Trial-level LSA targets and factor analyses | [`scripts/run_full_feature_contributions.py`](../scripts/run_full_feature_contributions.py), [`scripts/analyze_statistical_feature_effects.py`](../scripts/analyze_statistical_feature_effects.py), [`scripts/analyze_relative_neutral_roi.py`](../scripts/analyze_relative_neutral_roi.py) | Estimates label-free runwise Least-Squares-All (LSA) trial betas in isolated stage `anatomical_trial_targets`, followed by within-participant run-fixed-effects regressions and paired categorical contrasts. |
| Nested cross-run ridge encoding | [`src/emotion_fmri/va_encoding.py`](../src/emotion_fmri/va_encoding.py) | Leave-one-run-out outer splits with inner-loop ridge penalty selection (`StandardScaler` + `Ridge`), evaluating within-run demeaned trial betas against held-out within-run variance. |
| Cross-run slope dispersion and reliability | [`src/emotion_fmri/va_stability.py`](../src/emotion_fmri/va_stability.py) | Evaluates paired changes in balanced $(2+2)$ split-half squared slope differences $D$ jointly with scale-free absolute-agreement intraclass correlation $\text{ICC}(A,1)$. |

---

## 2. Event Alignment, Confound Regression, and First-Level GLM

### 2.1 Temporal Reference and Parametric Modulation

For each run $r$ with repetition time $\text{TR}$ and $T$ volumes, slice-timing alignment reads `StartTime` (in seconds, $0 \le \text{StartTime} < \text{TR}$) from the fMRIPrep functional JSON sidecar and evaluates design regressors at frame times:

$$t_k = \left(k + \frac{\text{StartTime}}{\text{TR}}\right)\text{TR}, \qquad k = 0, 1, \dots, T - 1.$$

Both the unadjusted (`emotion`) and visually adjusted (`joint`) models include an unmodulated $8.0\text{ s}$ boxcar regressor (`video`, amplitude $1.0$) alongside parametric modulators sharing the identical onsets and $8.0\text{ s}$ durations, convolved with the canonical SPM double-gamma HRF (`hrf_model = "spm"`, without serial Gram-Schmidt orthogonalization). Within each run $r$ of $M_r$ distinct videos, each continuous predictor $p$ is standardized by its run-specific population standard deviation:

$$\tilde{x}_{s,r,i,p} = \frac{x_{s,r,i,p} - \bar{x}_{s,r,p}}{\sigma_{s,r,p}}, \qquad \sigma_{s,r,p} = \sqrt{\frac{1}{M_r}\sum_{i=1}^{M_r}\left(x_{s,r,i,p} - \bar{x}_{s,r,p}\right)^2}.$$

When optional quadratic valence (`valence_quadratic`) is enabled, squared deviations are centered around the fixed rating-scale midpoint $(1 + 9)/2 = 5.0$ prior to run-wise standardization, and both linear and quadratic valence terms are excluded when fitting arousal-only models.

### 2.2 Physiological/Motion Denoising and Drift Filtering

Nuisance regressors are constructed strictly per run from fMRIPrep's `*_desc-confounds_timeseries.tsv` and its companion JSON metadata (`strict_confounds` in `src/emotion_fmri/va_imaging.py`):

1. **Head motion and quality metrics**: Six rigid-body realignment parameters (`trans_x`, `trans_y`, `trans_z`, `rot_x`, `rot_y`, `rot_z`), `framewise_displacement` (volume 0 `NaN` set to `0.0`), and `std_dvars` (volume 0 `NaN` set to `0.0`), plus all `motion_outlier*` and `non_steady_state_outlier*` spike indicators (`include_outliers = true`).
2. **Anatomical CompCor (`acompcor`)**: Rather than pooling components from overlapping masks, the loader inspects `"Mask"` in `*_desc-confounds_timeseries.json` and retains by default the first $5$ components (`n_components = 5`) from `"Mask": "combined"` (configurable to `"WM"` and/or `"CSF"`). Redundant mean `csf` and `white_matter` tissue signals are excluded whenever aCompCor is enabled.
3. **Low-frequency drift basis**: Because fMRIPrep orthogonalizes CompCor components against its discrete cosine basis (`cosine00`, `cosine01`, ...), enabling `use_fmriprep_cosine = true` incorporates fMRIPrep's `cosine*` regressors directly and sets Nilearn's internal `drift_model = None` to prevent duplicate/collinear drift columns. If CompCor cosine terms are disabled or absent, Nilearn constructs a cosine drift basis with cutoff `high_pass = 0.01` Hz. Constant or near-constant nuisance columns ($\text{ptp} \le 10^{-12}$) are dropped, and every design matrix must be full column rank with at least `min_residual_df = 30` residual degrees of freedom.
4. **Full-design collinearity diagnostics**: Variance inflation factors (`variance_inflation_factors` in `src/emotion_fmri/design.py`) regress each task and visual predictor onto *all* remaining columns of the design matrix (other task/visual predictors, motion/outlier terms, aCompCor components, and drift bases), ensuring that stimulus-correlated motion or drift inflation is detected.

### 2.3 Unified Physical Units and Equal-Weight Run Aggregation

Preprocessed BOLD signals are spatially smoothed at $5.0\text{ mm}$ FWHM and scaled to percent signal change relative to the run temporal mean, $100 \cdot (Y_t / \bar{Y} - 1)$, then fit with an $\text{AR}(1)$ noise model. Because different runs present disjoint subsets of videos with distinct dispersion $\sigma_{s,r,p}$, run-standardized GLM coefficients $\hat{\beta}_{s,r,p}^{(M)}$ are converted back to **percent BOLD change per raw predictor unit** (e.g., per rating point) and combined across a participant's $R_s$ included runs with **fixed equal weights**:

$$\hat{b}_{s,r,p}^{(M)} = \frac{\hat{\beta}_{s,r,p}^{(M)}}{\sigma_{s,r,p}}, \qquad \bar{b}_{s,p}^{(M)} = \frac{1}{R_s}\sum_{r=1}^{R_s}\hat{b}_{s,r,p}^{(M)}.$$

Using identical weights $1 / R_s$ across both `emotion` and `joint` models ensures that the within-participant adjustment contrast equals the exact average of within-run slope shifts:

$$\Delta\bar{b}_{s,p} = \bar{b}_{s,p}^{(\text{joint})} - \bar{b}_{s,p}^{(\text{emotion})} = \frac{1}{R_s}\sum_{r=1}^{R_s}\left(\hat{b}_{s,r,p}^{(\text{joint})} - \hat{b}_{s,r,p}^{(\text{emotion})}\right),$$

avoiding artifacts from model-dependent inverse-variance reweighting across heterogeneous video subsets. Group inference applies two-sided one-sample Student's $t$-tests ($\text{df} = N - 1$) across participants with Benjamini-Hochberg (BH) false discovery rate control.

---

## 3. Anatomical ROIs, Single-Trial LSA Targets, and Nested Encoding

### 3.1 Anatomical Parcellation and Stage Isolation

Six bilateral anatomical regions are extracted per participant from FreeSurfer `desc-aparcaseg_dseg.nii.gz` warped to $2\text{ mm}$ MNI space via `antsApplyTransforms -n GenericLabel` and intersected with the participant's across-run brain mask: `amygdala` (`[18, 54]`), `hippocampus` (`[17, 53]`), `anterior_cingulate` (`[1002, 2002, 1026, 2026]`), `insula` (`[1035, 2035]`), `pericalcarine` (`[1021, 2021]`), and `fusiform` (`[1007, 2007]`), completely independent of functional activation maps.

Single-trial LSA targets assign a separate $8.0\text{ s}$ HRF regressor to every trial in a run without stimulus ratings or visual features. Subject-specific anatomical LSA outputs are isolated in `anatomical_trial_targets` (`target_method = "subject_anatomical_LSA_PSC_v1"`), strictly separated from template-mask `trial_targets` (`target_method = "template_group_mask_LSA_PSC_v1"`) via cryptographic and method-signature checks in `require_stage`.

### 3.2 Leave-One-Run-Out Ridge Encoding

In `src/emotion_fmri/va_encoding.py`, single-trial LSA betas $y_{s,r,i}$ are demeaned independently within each run, $\tilde{y}_{s,r,i} = y_{s,r,i} - \bar{y}_{s,r}$, removing run-level baseline offsets without accessing held-out test-run slopes. Outer cross-validation holds out one entire run $r$ at a time; predictor standardization (`StandardScaler`) and ridge penalty selection ($\alpha \in \{0.1, 1, 10, 100, 1000\}$) occur strictly inside an inner leave-one-run-out loop over the remaining $R_s - 1$ training runs. Out-of-fold predictive accuracy and unique incremental contributions compare refitted full and reduced models against the within-run total sum of squares:

$$R^2_{\text{OOF}}(M) = 1 - \frac{\sum_{r=1}^{R_s}\sum_{i \in r}\left(\tilde{y}_{s,r,i} - \hat{y}_{s,r,i}^{(-r, M)}\right)^2}{\sum_{r=1}^{R_s}\sum_{i \in r}\tilde{y}_{s,r,i}^2}, \qquad \Delta R^2(M_{\text{full}}, M_{\text{red}}) = R^2_{\text{OOF}}(M_{\text{full}}) - R^2_{\text{OOF}}(M_{\text{red}}).$$

---

## 4. Cross-Run Slope Dispersion $D$ and Joint Interpretation with $\text{ICC}(A,1)$

### 4.1 Mathematical Definition of Split-Half Dispersion $D$

For participants with four complete task runs (`01`–`04`) presenting non-overlapping stimuli, there are three unique balanced $(2+2)$ partitions:

$$\mathcal{P} = \bigl\{(\{1,2\},\{3,4\}),\;(\{1,3\},\{2,4\}),\;(\{1,4\},\{2,3\})\bigr\}.$$

Within each participant $s$, ROI $k$, emotion dimension $p$, and model $M \in \{\text{emotion}, \text{joint}\}$, the cross-run inconsistency metric $D_{s,k,p}^{(M)}$ averages the squared difference between half-split mean slopes across all three partitions, which is algebraically identical to the four-run sample variance ($\text{ddof} = 1$):

$$D_{s,k,p}^{(M)} = \frac{1}{3}\sum_{(A,B)\in\mathcal{P}}\left(\frac{1}{2}\sum_{r\in A}\hat{b}_{s,r,k,p}^{(M)} - \frac{1}{2}\sum_{r\in B}\hat{b}_{s,r,k,p}^{(M)}\right)^2 \equiv \frac{1}{3}\sum_{r=1}^{4}\left(\hat{b}_{s,r,k,p}^{(M)} - \bar{b}_{s,\cdot,k,p}^{(M)}\right)^2.$$

Participants with three valid runs are summarized descriptively via $(1\text{ vs }2)$ splits (`supplementary_three_run.tsv`), and participants with fewer than three runs are recorded in `cohort.tsv` as `skipped_insufficient_runs` without aborting cohort execution. Paired dispersion changes $\Delta D_{s,k,p} = D_{s,k,p}^{(\text{emotion})} - D_{s,k,p}^{(\text{joint})}$ are tested across participants via two-sided one-sample $t$-tests (BH-adjusted across 12 ROI-by-dimension tests), paired participant bootstrap confidence intervals, and two-sided Monte Carlo sign-flip tests.

### 4.2 Mandatory Joint Interpretation of $D$ and Scale-Free $\text{ICC}(A,1)$

Because $D_{s,k,p}^{(M)}$ has squared physical units of $(\text{\%BOLD} / \text{rating point})^2$, it is inherently **scale-dependent**: if adjusting for visual covariates attenuates an emotion slope toward zero ($\hat{b}^{(\text{joint})} = c \cdot \hat{b}^{(\text{emotion})}$ with $|c| < 1$, for example when an apparent unadjusted slope was driven by correlated visual motion), then $D^{(\text{joint})} = c^2 D^{(\text{emotion})} < D^{(\text{emotion})}$, yielding $\Delta D > 0$ even when cross-run signal-to-noise ratio or rank-order consistency across participants is unchanged or degraded (in the limit, an identically zero estimator $\hat{b} \equiv 0$ achieves $D = 0$).

Consequently, **a positive reduction $\Delta D > 0$ alone must never be interpreted as improved cross-run reliability**. Both `va_stability.py` and `va_single_emotion.py` merge two-way single-measure absolute-agreement intraclass correlation shifts directly into `group_stability.tsv`:

$$\text{ICC}(A,1) = \frac{\text{MSR} - \text{MSE}}{\text{MSR} + \text{MSE} + \frac{2}{N}(\text{MSC} - \text{MSE})}, \qquad \Delta\overline{\text{ICC}}(A,1) = \overline{\text{ICC}}(A,1)^{(\text{joint})} - \overline{\text{ICC}}(A,1)^{(\text{emotion})},$$

alongside companion slope amplitude summaries (`beta_amplitude.tsv`). Substantive claims of improved cross-run stability require evaluating $\Delta D$ jointly with $\Delta\overline{\text{ICC}}(A,1)$ and retained slope magnitude $|\bar{b}|$:

- **Genuine stabilization**: $\Delta D > 0$ accompanied by non-decreasing or improved $\text{ICC}(A,1)$ ($\Delta\overline{\text{ICC}}(A,1) \ge 0$) and preserved non-zero slope amplitude.
- **Shrinkage / de-confounding attenuation**: $\Delta D > 0$ accompanied by attenuated slope amplitude ($|\bar{b}^{(\text{joint})}| \ll |\bar{b}^{(\text{emotion})}|$) and flat or decreased $\text{ICC}(A,1)$, indicating removal of stimulus-confounded response amplitude rather than enhanced cross-run measurement reliability.
