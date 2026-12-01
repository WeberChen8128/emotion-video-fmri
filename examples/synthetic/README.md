# Visual adjustment in a simulated ROI

From the checkout root, after installing the package, run:

```sh
python examples/synthetic/run_demo.py --output outputs/synthetic
```

The example creates 12 fictitious participants, one ROI, and four runs with 20 eight-second video events per run. All participants see the same synthetic movies. The generator makes arousal correlate positively with motion and negatively with valence, then generates BOLD from arousal, motion, the video main effect, nuisance and autocorrelated noise. The seed defaults to 42. All inputs are created in memory.

The four fitted designs are V, V + four visual features, A, and A + four visual features. They share study code for event modulation, HRF convolution, rank checks and AR(1) fitting. The demo starts with ROI signals, so preprocessing, anatomical segmentation and image extraction are outside its scope.

| Output | How to read it |
|---|---|
| `events.tsv` | 80 simulated movies with their timing, ratings and visual properties. |
| `run_slopes.tsv` | 192 estimates, one slope per participant, run, dimension and model; each is per rating point. |
| `participant_slopes.tsv` | 24 participant-by-dimension records. The final column is the paired change. |
| `group_effects.tsv` | Six group tests across 12 participants (df = 11) and one six-test BH correction. |
| `synthetic_pairs.png` | Each line joins a participant's unadjusted and adjusted estimate. |

With the default seed, adding the visual covariates generally reduces the apparent arousal slope. The simulation deliberately includes a motion response. Its magnitude illustrates the mechanism under these assumptions. A repeated invocation writes new copies of the five demo outputs in the chosen directory.
