# Estimating the average value of one more day-7 test

The seven mixtures in `data/example_illustrative.csv` are hypothetical. The script reproduces the estimator in Section 2.2 and the two possible completions in Supplement S3. It starts with base predictions supplied in MPa. It fits no model and reads no study database.

## Run the example

From the `v11_2` folder, use Python 3.9 or later. Only the standard library is required.

```text
python code/early_value.py
```

The command prints JSON and writes `logs/illustrative_demo.json`. To process a separate local CSV with the same header, run

```text
python code/early_value.py path/to/your_list.csv
```

With an explicit path the script prints JSON only. The `calculation` object describes the supplied CSV. The `illustrative_self_test` object always refers to the bundled hypothetical data.

## Input

Use one row per candidate mixture, including those already tested. Give exactly three rows both day-7 values. Leave both day-7 fields empty on every other row. A fourth draw must leave a target, so the formula needs at least five mixtures. The example uses seven to leave three targets after a fourth test.

| Column | Meaning |
| --- | --- |
| `mix_id` | Unique nonempty identifier |
| `F28_MPa` | Base day-28 prediction for every mixture |
| `f7_MPa` | Base day-7 prediction for a tested mixture |
| `y7_MPa` | Measured day-7 strength for that mixture |

Use positive finite numbers. Keep the base predictions fixed before observing the local strengths. The day-28 column contains predictions only. Neither late-age measurements nor hypothetical completions enter the update.

## Hand calculation

Here every day-28 prediction is 40 MPa. The three day-7 predictions are 28 MPa. Divide each measured strength by exp(−0.25) times its day-28 prediction, flooring that prediction at 0.5 MPa. Subtract one to obtain the offsets −0.1, 0 and 0.1. Their mean is zero, so B1b returns 40 MPa. The linear rule uses the mean feature vector (3.1520313, 0, −0.1011822) and the fixed three-trial coefficients from `results/c_frozen.json`, stored in the script at full precision. It returns 42.4199 MPa.

For each pair of tests, multiply half the squared offset difference by the mean squared day-28 forecast over the whole list excluding that pair. The three contributions are 8, 32 and 8 MPa². Their average gives Ŵ = 16 MPa². Dividing by 3 × 4 estimates a reduction of 4/3 MPa² in the **design-averaged B1b mean squared error**. Unbiasedness assumes uniform sampling without replacement from the fixed list.

## Why a positive estimate cannot decide the next test

Suppose the four remaining early offsets all equal 0.2. Any fourth test then moves B1b from 40 to 42 MPa. If all remaining target strengths are 40 MPa, the conditional reduction is −4 MPa². If they are 42 MPa, it is +4 MPa². The first three measurements agree in both cases. The script checks these two possibilities separately from the forecasts.

This example cannot establish whether an additional test will help in a particular case. Do not use it to authorize testing changes or engineering acceptance.
