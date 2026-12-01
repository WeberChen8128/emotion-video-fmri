# Visual contributions to emotion-related fMRI responses during video viewing

How much do brightness, contrast, motion and flicker change the estimated brain response to a video's valence or arousal? Does adjusting for these properties make emotion slopes more consistent across scanning runs?

This methods repository includes code, configuration templates and a simulation. The workflow links rated stimuli to time-locked events, compares models on the same BOLD signal, and measures both conditional associations and held-out prediction. [Technical methods specification](docs/METHODS.md)

## Run a small example

From a checkout of this repository, create the Python environment and run the example below. The example uses simulated events, visual features and ROI time series. It exercises the same event design and GLM code used by the research pipeline. Docker and MRI scans are only needed for the imaging route.

```sh
conda env create -f environment.yml
conda activate emotion-video-fmri
python -m pip install --no-deps --no-build-isolation -e .
python examples/synthetic/run_demo.py --output outputs/synthetic
```

The [example guide](examples/synthetic/README.md) explains what was simulated and how to read the output. Run the test suite with `python -m unittest discover -s tests -v`. Tests also exercise a small synthetic 4D NIfTI dataset from event preparation through voxelwise GLMs, ROI trial estimates and nested prediction.

## Reading the synthetic example

The simulator gives one fictional ROI a response to both arousal and visual motion. Each line in the figure joins the estimates for the same simulated participant before and after visual adjustment. The paired difference is the quantity used for the group comparison.

![Synthetic ROI slopes before and after visual adjustment](examples/synthetic/synthetic_pairs.png)

All displayed observations and outcomes are simulated. Empirical data and study results are held privately.

## Navigate the analyses

| Question or task | Start here |
|---|---|
| How do trial and scanner logs become BIDS events? How was fMRIPrep configured? | [Preprocessing and QC](docs/PREPROCESSING.md) |
| What data and metadata are needed for my own cohort? | [Input contracts](docs/DATA.md) · [study configuration](config/study.yaml) |
| How do the whole-brain and direct ROI estimates relate? | [Study analysis order](docs/ANALYSIS.md) · [direct ROI GLM](scripts/analyze_direct_roi_glm_features.py) |
| How much variance does a visual feature explain in-sample or in a held-out run? | [Statistical factor effects](scripts/analyze_statistical_feature_effects.py) · [nested encoding](src/emotion_fmri/va_encoding.py) |
| How are the single-dimension models and paired stability tests defined? | [Single-dimension GLMs](src/emotion_fmri/va_single_emotion.py) · [stability analysis](src/emotion_fmri/va_stability.py) |

The analysis reads precomputed visual features. Code provenance for the frame-level extraction and terms for reusing this project's source still require confirmation. See [data availability](docs/DATA.md) for the scope of this distribution.
