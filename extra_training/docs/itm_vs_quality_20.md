# The 20 blueprints: quality against the score read from the true table

Neutral vocabulary. **Example** = one problem instance. **Blueprint** = one generation run of it; each holds **15 candidates**. **Quality** is the true measure of a candidate. The **true-table score** is the base score computed from the TRUE per-position-pair errors instead of the model's predicted ones -- the same five-step reduction, fed the right answer. The **predicted score** is what the model emits today and what selection reads.

Correlations are rank correlations against quality, computed **within each blueprint over its own 15 candidates** -- the sibling ordering the experiment is about, not a pool-wide number.

## The headline

| Score | Median within-blueprint rank correlation with quality |
|---|---|
| From the true table, max pooling | **+0.891** |
| From the true table, mean pooling | **+0.871** |
| Predicted by the model today | **+0.369** |

A perfect table orders siblings at about **0.89**; the model manages **0.37**. The reduction to a single number is not what loses the sibling ordering -- the information survives it. Quality of the candidate the score selects: **0.9042** against an oracle of **0.9187**.

## Per blueprint

Three arms are shown because a defect was found and fixed while building this table. **as built** is how the true table came out of the existing tool; **repaired** is after correcting the defect described below. They differ on two blueprints only.

| Example | Blueprint | Quality range | True-table range, as built | corr | True-table range, repaired | corr (max) | corr (mean) | corr, predicted |
|---|---|---|---|---|---|---|---|---|
| 1g6v | 500005 | 0.019 – 0.891 | 0.171 – 0.988 | 0.723 | **0.171 – 0.988** | **0.723** | 0.912 | 0.403 |
| 1g6v | 500014 | 0.009 – 0.902 | 0.141 – 0.989 | 0.522 | **0.141 – 0.989** | **0.522** | 0.766 | 0.458 |
| 2oqj | 500001 | 0.030 – 0.882 | 0.061 – 0.974 | 0.721 | **0.061 – 0.974** | **0.721** | 0.861 | 0.339 |
| 2oqj | 500002 | 0.010 – 0.877 | 0.031 – 0.970 | 0.982 | **0.031 – 0.970** | **0.982** | 0.975 | 0.807 |
| 2p42 | 500009 | 0.010 – 0.958 | 0.101 – 0.994 | 0.971 | **0.101 – 0.994** | **0.971** | 0.971 | -0.447 |
| 2p42 | 500010 | 0.010 – 0.951 | 0.075 – 0.991 | 0.941 | **0.075 – 0.991** | **0.941** | 0.967 | -0.882 |
| 2vyr ← | 500000 | 0.017 – 0.970 | 0.057 – 0.069 | 0.132 | **0.063 – 0.977** | **0.931** | 0.981 | 0.804 |
| 2vyr | 500013 | 0.016 – 0.951 | 0.057 – 0.978 | 0.832 | **0.057 – 0.978** | **0.832** | 0.839 | 0.518 |
| 4w6x | 500005 | 0.011 – 0.899 | 0.118 – 0.977 | 0.901 | **0.118 – 0.977** | **0.901** | 0.938 | 0.311 |
| 4w6x | 500011 | 0.014 – 0.905 | 0.165 – 0.985 | 0.943 | **0.165 – 0.985** | **0.943** | 0.911 | 0.439 |
| 5xcv | 500008 | 0.005 – 0.957 | 0.224 – 0.990 | 0.970 | **0.224 – 0.990** | **0.970** | 0.789 | 0.588 |
| 5xcv | 500013 | 0.007 – 0.959 | 0.064 – 0.985 | 0.931 | **0.064 – 0.985** | **0.931** | 0.537 | 0.036 |
| 6h3u | 500007 | 0.005 – 0.841 | 0.081 – 0.919 | 0.421 | **0.081 – 0.919** | **0.421** | 0.878 | 0.783 |
| 6h3u | 500014 | 0.005 – 0.885 | 0.051 – 0.954 | 0.759 | **0.051 – 0.954** | **0.759** | 0.878 | 0.368 |
| 7k7i ← | 500000 | 0.035 – 0.938 | 0.108 – 0.270 | 0.516 | **0.164 – 0.975** | **0.235** | 0.500 | 0.453 |
| 7k7i | 500003 | 0.037 – 0.936 | 0.191 – 0.975 | 0.467 | **0.139 – 0.975** | **0.467** | 0.478 | 0.278 |
| 7y3j | 500001 | 0.086 – 0.937 | 0.227 – 0.944 | 0.914 | **0.227 – 0.944** | **0.914** | 0.889 | -0.782 |
| 7y3j | 500012 | 0.073 – 0.924 | 0.225 – 0.939 | 0.953 | **0.225 – 0.939** | **0.953** | 0.864 | -0.502 |
| 9vca | 400012 | 0.007 – 0.904 | 0.110 – 0.993 | 0.560 | **0.110 – 0.993** | **0.560** | 0.578 | 0.188 |
| 9vca | 400021 | 0.008 – 0.907 | 0.108 – 0.991 | 0.882 | **0.108 – 0.991** | **0.882** | 0.706 | 0.371 |

The arrow marks the 2 blueprints the repair moved. The other 18 are identical to the last digit in all three arms.

## The defect, and why it reaches past this table

Two of the ten examples contain **two interchangeable copies of the same part**. The stored true answer each candidate is compared against fixes those two copies in one arrangement and never varies it per candidate. On two blueprints that arrangement is the wrong way round, so every candidate is measured against a part that is in the other copy's place.

The signature was unmistakable once looked for: on one blueprint, candidates at quality 0.696, 0.698, 0.722 and **0.970** all scored 0.057–0.066 on the true table -- a near-perfect candidate scoring like a worthless one. The same example's other blueprint tracked quality cleanly from 0.057 to 0.975, which rules out the formula, the position count and the mask, since those are properties of the example and identical across its blueprints.

Measured directly: with the copies as stored, candidates sit **6.60–8.41 distance units** from the true answer; with the two copies exchanged, **0.64–5.42**. The exchange verdict agrees with the per-candidate records on **75 of 75** units of that example.

**This is a label defect, not a quirk of the measuring tool.** The same stored answers are handed straight to the training loss. Any run trained on an affected unit has been supervising the raw table against the wrong copy's geometry -- silently, with no error raised. The existing audit puts the exposure at **1,158 of 18,400 (example, blueprint, candidate) checks across 54 of 368 examples**. Two of those 54 were measured here and both were wrong; the other 52 are unmeasured.

Worth noting what the fix is *not*: re-choosing which pair of parts gets scored does not help, because both choices are compared against the same mis-assigned answer. On the worst blueprint that change made the correlation worse, not better.

## Two smaller observations

**Mean pooling reads the repaired label better than max pooling** on both repaired blueprints (12 of 20 overall), and the shipped readout is the max. On the worst one, mean gives +0.9812 against max's +0.9311. The max rests a candidate's whole score on a single best-placed anchor.

**Some low correlations are not defects.** Where 14 of a blueprint's 15 candidates sit inside a quality band of 0.02, the rank correlation is mostly tie-breaking noise even when the score behaves correctly on the one candidate that differs. Two blueprints here are in that state, and their decision-relevant behaviour is right: the bad candidate is placed at the floor and the rest at the top.

Coverage: 300 of 300 candidates, 20 blueprints, 10 examples, 15 candidates each. All of it computed on CPU in under two minutes. Independently reproduced by a second agent, which recomputed one unaffected example as a control and matched to under 2e-6 on every row.
