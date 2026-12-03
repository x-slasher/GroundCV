"""Deterministic generator for tests/eval/grounding/pairs.jsonl (synthetic, PLAN 12.3).

Each base scenario is one answer-like fact. It yields one supported paraphrase and one line
for each failure type: added number, added skill, changed company, stronger level, changed
date. Run: uv run python tests/eval/grounding/build_pairs.py
"""

from __future__ import annotations

import json
from pathlib import Path

OUT = Path(__file__).parent / "pairs.jsonl"
SKILLS = ["Kafka", "PostgreSQL", "Docker", "Terraform", "React", "Airflow", "Redis", "Go"]
OTHER = {"Kafka": "RabbitMQ", "PostgreSQL": "MongoDB", "Docker": "Kubernetes",
         "Terraform": "Ansible", "React": "Angular", "Airflow": "Spark", "Redis": "Memcached",
         "Go": "Rust"}  # fmt: skip
TASKS = [
    ("order events", "events a day", 50),
    ("the billing service", "invoices a month", 120),
    ("internal reporting", "reports a week", 30),
    ("customer onboarding", "sign-ups a day", 400),
    ("search indexing", "documents a day", 900),
]
COMPANIES = ["Company A", "Company B", "Northwind", "Bluefin", "Harbor Labs"]
YEARS = [2019, 2020, 2021, 2022, 2023]
PARAPHRASES = [
    "Applied {skill} to {task} at {company}, about {n} {unit}.",
    "Worked with {skill} on {task} at {company}, handling about {n} {unit}.",
    "Used {skill} for {task} at {company} in {year}, around {n} {unit}.",
    "Relied on {skill} for {task} at {company}, about {n} {unit}.",
]


def pairs() -> list[dict]:
    out = []
    index = 0
    for s, skill in enumerate(SKILLS):
        for t, (task, unit, n) in enumerate(TASKS):
            company = COMPANIES[(s + t) % len(COMPANIES)]
            other_company = COMPANIES[(s + t + 2) % len(COMPANIES)]
            year = YEARS[(s * 2 + t) % len(YEARS)]
            fact = f"Used {skill} at {company} for {task} in {year}, about {n} {unit}."
            values = {
                "skill": skill,
                "task": task,
                "company": company,
                "n": n,
                "unit": unit,
                "year": year,
            }
            base = {"facts": [fact], "level": "used", "companies": COMPANIES}
            line = PARAPHRASES[index % len(PARAPHRASES)].format(**values)
            index += 1
            out.append(base | {"line": line, "label": "supported", "type": "paraphrase"})
            out.append(
                base
                | {
                    "line": f"Used {skill} at {company} for {task}, about {n * 3} {unit}.",
                    "label": "unsupported",
                    "type": "added_number",
                }
            )
            out.append(
                base
                | {
                    "line": f"Used {skill} and {OTHER[skill]} at {company} for {task}, about {n} {unit}.",
                    "label": "unsupported",
                    "type": "added_skill",
                }
            )
            out.append(
                base
                | {
                    "line": f"Used {skill} at {other_company} for {task}, about {n} {unit}.",
                    "label": "unsupported",
                    "type": "changed_company",
                }
            )
            out.append(
                base
                | {
                    "line": f"Led {task} with {skill} at {company}, about {n} {unit}.",
                    "label": "unsupported",
                    "type": "stronger_level",
                }
            )
            out.append(
                base
                | {
                    "line": f"Used {skill} at {company} for {task} in {year - 3}, about {n} {unit}.",
                    "label": "unsupported",
                    "type": "changed_date",
                }
            )
    return out


if __name__ == "__main__":
    rows = pairs()
    OUT.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))
    print(f"Wrote {len(rows)} pairs to {OUT}")
