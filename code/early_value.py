"""Section 2.2. Day-7 updates for a fixed day-28 forecast list. Standard library only."""
import argparse
import csv
import json
import math
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "data" / "example_illustrative.csv"
LOG = ROOT / "logs" / "illustrative_demo.json"
HEADER = ["mix_id", "F28_MPa", "f7_MPa", "y7_MPa"]
BETA = math.exp(-0.25)
# BCCD common-feature transfer.b for k=3 in results/c_frozen.json.
B = (0.43483512908573746, 0.3879603418854931, -0.2592523203233159)


def positive(text, line):
    x = float(text)
    if not math.isfinite(x) or x <= 0:
        raise ValueError(f"Line {line} requires positive finite MPa values.")
    return x


def read_list(path):
    forecasts, tests = {}, {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.reader(stream, strict=True)
        if next(rows, None) != HEADER:
            raise ValueError("Expected the header " + ",".join(HEADER))
        for row in rows:
            line = rows.line_num
            if len(row) != 4:
                raise ValueError(f"Line {line} needs four fields.")
            key, F, f, y = [field.strip() for field in row]
            if not key or key in forecasts:
                raise ValueError(f"Line {line} requires a unique nonempty mix_id.")
            forecasts[key] = positive(F, line)
            if bool(f) != bool(y):
                raise ValueError(f"Line {line} needs both day-7 entries or neither.")
            if y:
                tests[key] = (positive(f, line), positive(y, line))
    if len(tests) != 3 or len(forecasts) < 5:
        raise ValueError("Need exactly three tested mixtures and at least two others.")
    return forecasts, tests


def estimate_W(F, u):
    # Exclude the pair only. The third tested mixture still contributes its F squared.
    terms = []
    for j, l in combinations(u, 2):
        weight = math.fsum(x**2 for i, x in F.items() if i not in (j, l)) / (len(F) - 2)
        terms.append(0.5 * (u[j] - u[l])**2 * weight)
    return math.fsum(terms) / len(terms)


def evaluate(path):
    F, tests = read_list(path)
    u, v, r = {}, {}, {}
    for i, (f, y) in tests.items():
        denominator = BETA * max(F[i], 0.5)
        u[i] = y / denominator - 1
        v[i] = f / denominator - 1
        r[i] = y - f
    rbar, ubar, vbar = [math.fsum(x.values()) / 3 for x in (r, u, v)]
    targets = []
    for i, base in F.items():
        if i in tests:
            continue
        linear = base + B[0] * rbar + base * (B[1] * ubar + B[2] * vbar)
        targets.append(dict(mix_id=i, F28_MPa=base, B1b_MPa=base * (1 + ubar), linear_MPa=linear))
    W = estimate_W(F, u)
    return dict(mixtures=len(F), beta7=BETA, coefficients=B, u=u, z_mean=[rbar, ubar, vbar],
                untested=targets, B1b_W_hat_MPa2=W, B1b_design_gain_hat_3_to_4_MPa2=W / 12)


def hand_check(example):
    # Only the self-test posits the missing early outcomes and the two late completions.
    def verify(x, expected):
        if not math.isclose(x, expected, abs_tol=1e-10, rel_tol=1e-12):
            raise ArithmeticError(f"Expected {expected}, got {x}.")
    verify(example["mixtures"], 7)
    for x, expected in zip(example["u"].values(), [-0.1, 0, 0.1]):
        verify(x, expected)
    for row in example["untested"]:
        verify(row["B1b_MPa"], 40)
        verify(row["linear_MPa"], 42.41988283843764)
    verify(example["B1b_W_hat_MPa2"], 16)
    verify(example["B1b_design_gain_hat_3_to_4_MPa2"], 4 / 3)
    # A second list with unequal forecasts checks the leave-pair-out weights.
    verify(estimate_W(dict(enumerate([10, 20, 30, 40, 50])), {0: -0.1, 1: 0, 2: 0.1}), 136 / 9)
    before = example["untested"][0]["B1b_MPa"]
    after = 40 * (1 + (math.fsum(example["u"].values()) + 0.2) / 4)
    verify(after, 42)
    gains = [(Y - before)**2 - (Y - after)**2 for Y in (40, 42)]
    verify(gains[0], -4)
    verify(gains[1], 4)
    return dict(passed=True, hypothetical_fourth_u=0.2, fourth_B1b_MPa=after,
                hypothetical_remaining_Y28_MPa=[40, 42], conditional_gains_MPa2=gains)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_file", nargs="?", type=Path, help="Optional local list using the example header.")
    args = parser.parse_args()
    try:
        example = evaluate(EXAMPLE)
        result = dict(input_kind="Hypothetical example" if args.csv_file is None else "User-supplied local list",
                      warning="The design average cannot decide whether to add a test. Do not use for engineering acceptance.",
                      calculation=example if args.csv_file is None else evaluate(args.csv_file),
                      illustrative_self_test=hand_check(example))
        text = json.dumps(result, indent=2, allow_nan=False)
        if args.csv_file is None:
            LOG.parent.mkdir(exist_ok=True)
            LOG.write_text(text + "\n", encoding="utf-8")
    except (ValueError, OSError, ArithmeticError, csv.Error) as error:
        parser.error(str(error))
    print(text)


if __name__ == "__main__":
    main()
