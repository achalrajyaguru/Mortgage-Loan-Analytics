"""Generate data/mwb_synthetic.csv, a stand-in for the original loan file.

The original analysis ran on 2,501 real mortgage applications (Oct 2014 to
Dec 2018) from a NY/NJ mortgage bank. That file isn't published any more.
This script writes a synthetic file with the same columns and roughly the
same make-up: shares per state, loan type, unit type, purpose and lender,
loan amounts drawn from each unit type's deciles, CLTV and FICO from the
overall deciles, and about 49 loans a month.

Every row is made up. Names, loan numbers and loan officers are invented,
and cities come with their public ZIP codes. Because each column is drawn
mostly on its own, the relationships between columns are weaker than in
real data, so models trained on this file won't reproduce the notebook's
exact numbers.

    python scripts/make_synthetic_data.py          # write the file
    python scripts/make_synthetic_data.py --check  # verify it's up to date
"""

from __future__ import annotations

import bisect
import calendar
import csv
import io
import random
import sys
from datetime import date
from pathlib import Path

SEED = 2014
OUT = Path(__file__).resolve().parent.parent / "data" / "mwb_synthetic.csv"

COLUMNS = [
    "First Name", "Last Name", "City", "State", "Zip", "Loan Amount", "Estimated Value",
    "Loan Purpose", "Qualification FICO", "Is Primary Wage Earner", "Income Type", "Asset Docs",
    "Occupancy", "Unit Type", "Loan Type", "Lender Name", "Created Date", "Time", "Fix", "ARM",
    "CLTV", "Loan Number", "Loan Officer Name", "LoanInMonth",
]

# (value, weight) pairs; weights are the original file's percentages.
STATE_CITIES = {
    "NY": [("Brooklyn", 11211, 39), ("Jamaica", 11432, 10), ("Astoria", 11103, 9), ("Flushing", 11354, 9),
           ("Bronx", 10467, 6), ("Staten Island", 10314, 6), ("East Elmhurst", 11369, 4),
           ("Ozone Park", 11417, 4), ("Richmond Hill", 11418, 4), ("Woodside", 11377, 3),
           ("Jackson Heights", 11372, 3), ("Corona", 11368, 3)],
    "NJ": [("Palisades Park", 7650, 25), ("Fort Lee", 7024, 15), ("Edgewater", 7020, 12),
           ("Jersey City", 7302, 14), ("Ridgefield", 7657, 10), ("Edison", 8817, 12), ("East Brunswick", 8816, 12)],
    "CT": [("Stamford", 6901, 1)],
    "FL": [("Miami", 33131, 1)],
    "PA": [("Philadelphia", 19103, 1)],
}
STATES = [("NY", 72.1), ("NJ", 26.8), ("FL", 0.5), ("CT", 0.5), ("PA", 0.1)]
LOAN_TYPES = [("Conventional", 69.4), ("FHA", 16.7), ("Residential", 8.6), ("Commercial", 4.0), ("Other", 1.2)]
FIXED_SHARE = {"Conventional": 0.92, "FHA": 0.94, "Residential": 0.90, "Commercial": 0.49, "Other": 0.39}
UNIT_TYPES = [("OneFamily", 51.0), ("TwoFamily", 28.3), ("Condo", 8.6), ("ThreeFamily", 5.2), ("Coop", 3.0), ("FourFamily", 1.4)]
PURPOSES = [("Purchase", 68.3), ("Cash-Out Refi", 19.0), ("No Cash Out Refi", 12.4), ("Reverse", 0.2), ("Other", 0.1)]
OCCUPANCY = [("Owner Occupied", 54.1), ("", 26.2), ("Investor", 19.0), ("Second Home", 0.8)]
LENDERS = [("MWBI", 78.6), ("HB", 8.0), ("FSTR", 5.1), ("CB", 3.9), ("WFB", 1.4), ("MFSB", 0.7), ("OTHR", 2.3)]
INCOME = [("Full", 93.6), ("Stated", 4.3), ("NoRatio", 1.8), ("NoEmployment", 0.4)]
ASSETS = [("Full", 96.3), ("Stated", 3.2), ("NoAsset", 0.5)]

# Deciles (10th..90th percentile) from the original file.
AMOUNT_DECILES = {
    "OneFamily": [202470, 252138, 297992, 328000, 360000, 399000, 417000, 485600, 594300],
    "TwoFamily": [281728, 375000, 415789, 460000, 500000, 533000, 591500, 646600, 771678],
    "Condo": [156380, 190000, 216000, 262800, 326500, 360000, 405000, 440666, 542950],
    "ThreeFamily": [259462, 320000, 427350, 500000, 535876, 615000, 645000, 700000, 825000],
    "Coop": [102730, 119520, 132300, 149400, 180000, 212850, 240000, 280000, 369390],
    "FourFamily": [373038, 460000, 493010, 612750, 683750, 750000, 814400, 930629, 1121000],
}
CLTV_DECILES = [18, 50, 60, 68, 74, 75, 80, 80, 95]
FICO_DECILES = [653, 682, 700, 716, 732, 747, 763, 780, 795]

START, END = date(2014, 10, 14), date(2018, 12, 27)
LOANS_PER_MONTH = 49  # the original's median


def pick(rng: random.Random, pairs):
    values, weights = zip(*pairs)
    return rng.choices(values, weights=weights)[0]


def from_deciles(rng: random.Random, deciles, low, high):
    """Draw from a distribution with these deciles, interpolating linearly between them."""
    knots = [low, *deciles, high]
    u = rng.random() * 10  # which tenth, and where inside it
    i = min(int(u), 9)
    return knots[i] + (knots[i + 1] - knots[i]) * (u - i)


def months():
    y, m = START.year, START.month
    while (y, m) <= (END.year, END.month):
        yield y, m
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)


def generate() -> str:
    rng = random.Random(SEED)
    officers = [f"Officer {i:02d}" for i in range(1, 45)]
    officer_weights = [1 / i for i in range(1, 45)]  # a few officers close most loans

    buf = io.StringIO()
    out = csv.writer(buf, lineterminator="\n")
    out.writerow(COLUMNS)
    serial = 0
    for y, m in months():
        first = START.day if (y, m) == (START.year, START.month) else 1
        last = END.day if (y, m) == (END.year, END.month) else calendar.monthrange(y, m)[1]
        share = (last - first + 1) / calendar.monthrange(y, m)[1]
        n = max(1, round(rng.gauss(LOANS_PER_MONTH, 11) * share))
        days = sorted(rng.randint(first, last) for _ in range(n))

        for k, day in enumerate(days, start=1):
            serial += 1
            state = pick(rng, STATES)
            city, zip_code, _ = rng.choices(STATE_CITIES[state], weights=[c[2] for c in STATE_CITIES[state]])[0]
            unit = pick(rng, UNIT_TYPES)
            loan_type = pick(rng, LOAN_TYPES)
            amount = round(from_deciles(rng, AMOUNT_DECILES[unit], AMOUNT_DECILES[unit][0] * 0.4, AMOUNT_DECILES[unit][-1] * 1.8), -3)
            cltv = round(from_deciles(rng, CLTV_DECILES, 5, 97))
            fixed = rng.random() < FIXED_SHARE[loan_type]
            hour, minute = rng.randint(7, 18), rng.randint(0, 59)
            out.writerow([
                f"B{serial:04d}", "Synthetic", city, state, zip_code, int(amount), int(round(amount / (cltv / 100), -3)),
                pick(rng, PURPOSES), round(from_deciles(rng, FICO_DECILES, 580, 830)),
                str(rng.random() < 0.29).upper(), pick(rng, INCOME), pick(rng, ASSETS), pick(rng, OCCUPANCY),
                unit, loan_type, pick(rng, LENDERS), f"{m}/{day}/{y}",
                f"{(hour - 1) % 12 + 1:2d}:{minute:02d} {'AM' if hour < 12 else 'PM'}",
                str(fixed).upper(), str(not fixed).upper(), cltv, f"SYN{serial:06d}",
                rng.choices(officers, weights=officer_weights)[0], k,
            ])
    return buf.getvalue()


def main() -> int:
    text = generate()
    if "--check" in sys.argv:
        current = OUT.read_text() if OUT.exists() else ""
        if current != text:
            print(f"{OUT.name} is out of date; run python scripts/make_synthetic_data.py")
            return 1
        rows = list(csv.DictReader(io.StringIO(text)))
        assert list(rows[0]) == COLUMNS
        assert 2200 < len(rows) < 2800, len(rows)
        assert all(r["Fix"] != r["ARM"] for r in rows)
        dates = sorted(date(*map(int, (r["Created Date"].split("/")[i] for i in (2, 0, 1)))) for r in rows)
        assert START <= dates[0] and dates[-1] <= END
        print(f"{OUT.name} is up to date ({len(rows)} rows)")
        return 0
    OUT.write_text(text)
    print(f"wrote {OUT} ({text.count(chr(10)) - 1} rows)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
