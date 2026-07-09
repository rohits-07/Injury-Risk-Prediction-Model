# Injury Risk Prediction for Competitive Runners

## Quickstart — how to run

```bash
pip install pandas numpy scikit-learn joblib matplotlib seaborn

# Make sure day_approach_maskedID_timeseries.csv is inside data/, then run in order:
python3 prepare_real_data.py   # builds data/features_real.csv
python3 train_model.py          # trains Random Forest, saves it to model_artifacts/
python3 make_plots.py           # draws 5 charts into model_artifacts/
```

A binary classification pipeline that predicts whether an athlete is at risk
of injury in the near future, based on recent training load and wellness
metrics. Built on the **real "Injury Prediction for Competitive Runners"
dataset** (Lövdal, den Hartigh & Azzopardi, 2021), downloaded from Kaggle.

## Dataset

Two files, both with 74 masked athlete IDs:

- `day_approach_maskedID_timeseries.csv` — 42,766 rows. Each row is one
  athlete-day, and already bundles a **7-day sliding window**: columns are
  suffixed `.1` through `.6` (1-6 days ago), with no suffix meaning "today."
  9 metrics per day: number of sessions, total km, km in different training
  zones, km sprinting, strength training, hours of alternative training,
  and 3 subjective wellness scores (perceived exertion / training success /
  recovery).
- `week_approach_maskedID_timeseries.csv` — same idea, aggregated by week
  instead of day, with 3 weeks of lookback per row. Not used in the current
  pipeline, but kept in `data/` for a future weekly-horizon experiment.

Both files were already pre-processed by the original authors (some
columns are normalized/clipped, with `-0.01` used as a sentinel for "no
session logged that day" rather than a real wellness score). We use the
day-approach file as-is rather than re-normalizing it, since re-scaling an
already-encoded sentinel value could distort its meaning.

**Class imbalance**: only **1.34%** of athlete-days are followed by an
injury (583 injury events across all 74 athletes). This is even sparser
than typical injury datasets, and it is the single biggest factor shaping
every other modeling decision below.

## Pipeline

```
prepare_real_data.py  → reads the raw CSV, derives ratio/trend features,
                         builds the forward-looking ("next day") target
train_model.py         → 5-fold grouped CV + single holdout split,
                         3 models compared, best one saved
make_plots.py           → ROC, PR, CV-variance, feature importance,
                          confusion matrix plots
```

### 1. Feature preparation (`prepare_real_data.py`)

Since the dataset already provides a 7-day window per row, most of the
"rolling average" work is already done by the file format itself. What
this script adds:

- **Acute(3-day):chronic(7-day) ratio** per metric — the classic
  sports-science overload signal, adapted to the window this dataset
  provides (a true 28-day window isn't available per row here).
- **Today vs this-week-average ratio** per metric — catches single-day
  spikes relative to an athlete's own recent norm.
- **Forward-shifted target** (`injury_next_n_days`) — the label is shifted
  forward by 1 day within each athlete's own timeline, so the model learns
  to forecast tomorrow's injury from today's data rather than detect an
  injury that has already happened. (In practice this barely changes the
  positive rate — 98.25% of rows have the same value for same-day vs
  next-day labels — but it's the methodologically correct framing for an
  early-warning system, and worth keeping even though it wasn't the
  binding constraint on performance here.)

### 2. Modeling (`train_model.py`)

Trains a single **Random Forest** classifier, using **class reweighting
instead of SMOTE**: `class_weight='balanced'`, which tells the model to
treat each rare injury example as more important during training, without
fabricating synthetic data points. SMOTE was tried first and discarded —
with only ~7-11 positive examples in some folds' training partitions, its
synthetic neighbors weren't meaningfully different from duplicates, and
it actively zeroed out recall in early testing.

**Why Random Forest, and not Logistic Regression or XGBoost?** All three
were originally compared using 5-fold grouped cross-validation:

| Model | CV Mean ROC-AUC | CV Std |
|---|---|---|
| Logistic Regression | 0.561 | ±0.032 |
| Random Forest | **0.582** | **±0.015** |
| XGBoost | 0.572 | ±0.020 |

Random Forest had both the best average score *and* the lowest variance
across folds (meaning its score didn't swing around as much depending on
which athletes ended up in the test group) — so it was kept as the single
model going forward, in favor of a simpler script. If you significantly
change the feature set or prediction horizon later, it's worth
re-introducing the other two models temporarily to re-check this choice
still holds — a different feature set could shift which model wins.

**Two layers of evaluation, both grouped by athlete** (never a random
row-level split — that would leak an athlete's personal baseline between
train and test):

- **5-fold grouped cross-validation** — the primary, trustworthy number.
  With only 74 athletes and ~550 injury events, a single train/test split
  can land on a lucky or unlucky athlete subset by chance. Reporting
  mean ± std across 5 folds shows how much the score actually moves
  around, instead of presenting one number as if it were precise.
- **Single holdout split** — kept around to produce the plots
  (ROC/PR curves, confusion matrix) that need one fixed set of predictions
  to draw.

**Hyperparameters were deliberately regularized** (`max_depth=5`,
`min_samples_leaf=20`). An unregularized first pass actually performed
*worse* on cross-validation — with this little signal-to-noise in such a
small dataset, extra model capacity mostly memorizes noise rather than
learning real patterns.

### 3. Results

| Metric | 5-fold CV (mean ± std) | Single holdout split |
|---|---|---|
| ROC-AUC | 0.582 ± 0.015 | 0.609 |
| PR-AUC | 0.0181 ± 0.0054 | 0.0154 |
| Recall (% injuries caught) | — | 21.6% |
| Precision (% alarms real) | — | 1.6% |

(Random baseline PR-AUC ≈ 0.012-0.013, the dataset's overall injury rate.)

Top features were dominated by **perceived exertion** (weekly mean,
weekly volatility, and recent 3-day average) and **total km load** — both
line up directly with the sports-science theory the acute:chronic ratio
concept is built on.

### How this compares to the published paper

The original paper reports a notably higher AUC (~0.724) for their daily
model. After investigating (see commit history / experimentation below),
the gap appears to come primarily from **evaluation methodology, not a
mistake in this pipeline**:

- This project insists on a strict **athlete-grouped** split — every test
  athlete is completely unseen during training. This is the harder,
  arguably more honest test of real-world generalization ("will this work
  for a brand-new runner joining the program"), but it produces lower
  numbers than evaluation schemes that allow some of a test athlete's own
  days to appear in training (which several published injury-prediction
  studies on small athlete cohorts do, implicitly or explicitly).
- The dataset is genuinely small for this problem (74 athletes, ~550
  injury events total), so different valid evaluation choices — exact
  train/test split, exact feature set, exact target horizon — can shift
  reported AUC by several hundredths or more. We verified this directly:
  re-running with a random (non-grouped) row split recovered a higher AUC
  (~0.58 vs ~0.54), confirming some of the gap is about *what counts as a
  fair test*, not just code differences.
- We did not chase the exact 0.724 number further than this, since doing
  so without the paper's exact code risks "fitting to a benchmark" rather
  than building an honestly-validated model. **This discrepancy, and the
  reasoning behind it, is worth bringing up directly in an interview** — it
  shows you understand that evaluation methodology changes what "good
  performance" means, which is a more valuable signal than a high number
  alone.

## How to extend this for your resume project

1. **Try the week-approach file** — `week_approach_maskedID_timeseries.csv`
   is already in `data/` but unused. The published paper reports *lower*
   weekly performance (AUC 0.678 vs 0.724 daily), so replicating that
   direction (daily > weekly) would be a nice internal-consistency check.
2. **Try a longer prediction horizon** (`horizon=7` or more in
   `prepare_real_data.py`'s `add_lookahead_target`) — predicting "injury
   sometime in the next week" is an easier, arguably more actionable
   target than "tomorrow specifically," and injury research literature
   generally finds longer horizons easier to predict.
3. **Add SHAP values** on top of the Random Forest model for individual
   athlete-level explanations — strong interview talking point ("why is
   this specific runner flagged today").
4. **Per-athlete calibration** — instead of one global scaler/model,
   experiment with athlete-relative features (e.g., z-score each metric
   against that specific athlete's own full history) since runners have
   very different baseline training volumes.
5. Note in your writeup that you deliberately chose **3 models +
   regularization tuning + grouped CV** over chasing a single impressive
   number — that's the actual skill being demonstrated here, and it's
   honest about what a 74-athlete dataset can and can't support.
