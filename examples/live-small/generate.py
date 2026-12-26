"""Writes the two data tables of the live-small example. Everything is invented for
YEGI's tests: no real company or price. The output is committed; rerun only to
change it (the same seed gives the same files):

    python examples/live-small/generate.py

* tables/companies.csv: 300 companies in the battery supply chain.
* tables/prices.csv: monthly prices of four battery metals, 2016-01 to 2025-12
  (480 rows).

Then it prints the gold values the test set (testset.json) uses.
"""
from __future__ import annotations

import csv
import math
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent
TABLES = HERE / "tables"

COUNTRIES = ["Chile", "Argentina", "Australia", "Canada", "Finland", "Sweden", "Germany", "Denmark", "Norway",
             "Poland", "France", "Spain", "Portugal", "United States", "Japan", "South Korea", "Indonesia",
             "Zambia", "Morocco", "Brazil"]
SECTORS = ["mining", "refining", "cathode materials", "cell manufacturing", "recycling", "storage integration"]
FIRST = ["Altiplano", "Boreal", "Kestrel", "Circula", "Vesta", "Hollin", "Northfield", "Aurora", "Basalt", "Cobalt",
         "Delta", "Ember", "Fjord", "Granite", "Harbor", "Iris", "Juniper", "Krona", "Lumen", "Meridian", "Nordic",
         "Onyx", "Pioneer", "Quarry", "Ridge", "Summit", "Tundra", "Umber", "Vale", "Willow"]
SECOND = ["Lithium", "Metals", "Materials", "Recycling", "Grid", "Trucks", "Cells", "Minerals", "Energy", "Chemicals"]
FIXED = {  # the companies the documents name, so text and table agree
    "Altiplano Lithium": ("Chile", "mining", 2009, 1850),
    "Boreal Metals": ("Canada", "refining", 1998, 2600),
    "Kestrel Materials": ("Finland", "cathode materials", 2022, 410),
    "Circula Recycling": ("Sweden", "recycling", 2017, 520),
    "Vesta Grid": ("Denmark", "storage integration", 2012, 760),
    "Hollin Trucks": ("Sweden", "vehicle manufacturing", 1946, 14200),
    "Northfield Cells": ("Finland", "cell manufacturing", 2014, 2140),
}
# (start USD per tonne, yearly drift, swing): lithium carbonate falls 2023-2024 and recovers in 2025.
METALS = {"lithium carbonate": 9000.0, "cobalt": 32000.0, "nickel sulphate": 3800.0, "manganese": 1700.0}


def companies(rng: random.Random) -> list[dict]:
    rows, names = [], set(FIXED)
    for name, (country, sector, founded, staff) in FIXED.items():
        rows.append({"name": name, "country": country, "sector": sector, "founded": founded, "employees": staff})
    while len(rows) < 300:
        name = f"{rng.choice(FIRST)} {rng.choice(SECOND)}"
        if name in names:
            name = f"{name} {rng.choice(['Group', 'AB', 'Oy', 'Ltd', 'SA', 'GmbH', 'Inc'])}"
        if name in names:
            continue
        names.add(name)
        rows.append({"name": name, "country": rng.choice(COUNTRIES), "sector": rng.choice(SECTORS),
                     "founded": rng.randint(1950, 2023), "employees": rng.randint(40, 9000)})
    rng.shuffle(rows)
    for i, row in enumerate(rows, 1):
        row["company_id"] = f"C{i:04d}"
    return [{k: r[k] for k in ("company_id", "name", "country", "sector", "founded", "employees")} for r in rows]


def lithium(year: int, month: int) -> float:
    t = year + (month - 1) / 12
    if t < 2021:
        return 9000 + 400 * (t - 2016)
    if t < 2023:
        return 11000 + 30000 * math.sin((t - 2021) / 2 * math.pi)  # the 2022 spike
    if t < 2025:
        return max(10500.0, 41000 - 15000 * (t - 2023))  # falls through 2023-2024 to a floor
    return 10500 + 3600 * (t - 2025)  # recovers in 2025


def prices(rng: random.Random) -> list[dict]:
    rows = []
    for metal, start in METALS.items():
        for year in range(2016, 2026):
            for month in range(1, 13):
                if metal == "lithium carbonate":
                    p = lithium(year, month)
                else:
                    t = year - 2016 + (month - 1) / 12
                    trend = {"cobalt": -800, "nickel sulphate": 40, "manganese": 25}[metal]
                    p = start + trend * t + start * 0.08 * math.sin(t * 1.7)
                p *= 1 + rng.uniform(-0.015, 0.015)
                rows.append({"month": f"{year}-{month:02d}", "metal": metal, "price_usd_per_tonne": round(p, 2)})
    return rows


def write(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    rng = random.Random(20261226)
    c, p = companies(rng), prices(rng)
    write(TABLES / "companies.csv", c)
    write(TABLES / "prices.csv", p)
    chile = sum(1 for r in c if r["country"] == "Chile")
    li = {r["month"]: r["price_usd_per_tonne"] for r in p if r["metal"] == "lithium carbonate"}
    print(f"companies {len(c)}, prices {len(p)}")
    print(f"companies in Chile: {chile}")
    print(f"lithium carbonate 2025-06: {li['2025-06']}")


if __name__ == "__main__":
    main()
