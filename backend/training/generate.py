"""Synthetic training inputs for Stage 9 (build 1). Deterministic: the same seed writes the same
files.

    uv run python -m training.generate [--per-task 600] [--seed 9] [--out training/data/inputs]

Every input is built from templates, so its label is known by construction: the expected
intents for `route`, the expected item status and level for `parse_answers`, and the
expected requirements for `extract_jd`. All names (people, companies, products) are made up
(hard rule 7). Inputs that overlap any `dev` or `test` case in tests/eval/ (exact text or an
8-word run) or any eval job post are dropped and counted, so the student never trains on
evaluation data.
"""

from __future__ import annotations

import argparse
import random
import re
import sys
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

from evals.prompt_evals import ROOT, ItemSet, ItemSpec, load_answers, load_routing
from training.tasks import AnswerInput, JDInput, JDRequirement, RouteInput, TaskInput, input_text

OUT_DIR = ROOT / "training" / "data" / "inputs"
EVAL_JDS = ROOT / "tests" / "eval" / "jds"
SHINGLE_WORDS = 8
DEFAULT_PER_TASK = 600
DEFAULT_SEED = 9

COMPANIES = ["Company A", "Company B", "Northwind Parcel", "Bluefin Labs", "Orchard Health",
             "Kestrel Games", "Tidewater Bank", "Lumen Retail", "Copperleaf Energy", "Harbor Maps"]  # fmt: skip
ROLES = ["backend", "data engineering", "frontend", "platform", "mobile", "machine learning",
         "site reliability", "analytics", "full stack", "QA automation"]  # fmt: skip
YEARS = [str(y) for y in range(2014, 2026)]


# ---------------------------------------------------------------------------
# Overlap check against evaluation data


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def _shingles(text: str, n: int = SHINGLE_WORDS) -> set[tuple[str, ...]]:
    words = _words(text)
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


@dataclass
class EvalCorpus:
    exact: set[str]
    shingles: set[tuple[str, ...]]

    def overlaps(self, text: str) -> bool:
        flat = " ".join(_words(text))
        return flat in self.exact or bool(_shingles(text) & self.shingles)


def eval_corpus() -> EvalCorpus:
    """Every dev and test message of the routing and answer sets, and every eval job post."""
    texts = [c.message for c in load_routing().cases if c.split in ("dev", "test")]
    texts += [c.message for c in load_answers().cases if c.split in ("dev", "test")]
    texts += [p.read_text(encoding="utf-8") for p in sorted(EVAL_JDS.glob("*.txt"))]
    exact = {" ".join(_words(t)) for t in texts}
    shingles: set[tuple[str, ...]] = set()
    for t in texts:
        shingles |= _shingles(t)
    return EvalCorpus(exact, shingles)


# ---------------------------------------------------------------------------
# route: messages for the eval session situations, labelled with the expected intents

# Item numbers in the routing situations (evals.prompt_evals.REFERENCE_VIEW).
ROUTE_ITEMS = {9: "team leadership", 10: "Kafka", 11: "Kubernetes", 12: "Terraform"}
OTHER_ITEMS = {13: "the degree", 14: "the years of experience"}


def _answer_part(rng: random.Random, number: int) -> str:
    name = ROUTE_ITEMS[number]
    company = rng.choice(COMPANIES)
    ref = rng.choice([str(number), name])
    if number == 9:
        options = [f"{number} yes, I led a team of {rng.randint(2, 9)} at {company}",
                   f"for {number}, I managed the on-call rota at {company}",
                   f"{number}: I was the tech lead on the billing rewrite at {company}"]  # fmt: skip
    else:
        options = [f"{ref} yes, at {company} for {rng.randint(1, 6)} years",
                   f"{ref} no", f"no {name}", f"never touched {name}",
                   f"{ref}: used it at {company} in production",
                   f"{ref} only in a side project", f"{ref} - just a weekend tutorial"]  # fmt: skip
    return rng.choice(options)


QUESTIONS = ["What should a {role} CV lead with?", "How long should my CV be for a {role} job?",
             "How do I prepare for a {role} interview?", "What does 'on-call' mean in a job post?",
             "Should I mention a career break on my CV?", "Is a cover letter still worth writing?",
             "What salary should I ask for as a {role} engineer?", "How do I explain leaving a job after a year?",
             "What questions should I ask at the end of an interview?",
             "Which of my skills matters most for {role} roles?"]  # fmt: skip
OFF_TOPIC = ["What's a good recipe for banana bread?", "Who painted the Mona Lisa?",
             "Can you recommend a sci-fi novel?", "How do I get red wine out of a carpet?",
             "What's the capital of Australia?", "Tell me a fun fact about octopuses",
             "How many cups are in a litre?", "Write me a short poem about autumn"]  # fmt: skip


def _q(rng: random.Random) -> str:
    return rng.choice(QUESTIONS).format(role=rng.choice(ROLES))


def _route_templates() -> dict[str, list[Callable[[random.Random], tuple[str, list[str]]]]]:
    """situation -> generators of (message, expected intents)."""

    def answers(rng: random.Random) -> tuple[str, list[str]]:
        numbers = sorted(rng.sample(sorted(ROUTE_ITEMS), rng.randint(1, 3)))
        parts = [_answer_part(rng, n) for n in numbers]
        rng.shuffle(parts)
        return ". ".join(parts), [f"answer[{','.join(map(str, numbers))}]"]

    def answer_question(rng: random.Random) -> tuple[str, list[str]]:
        n = rng.choice(sorted(ROUTE_ITEMS))
        return f"{_answer_part(rng, n)}. Also, {_q(rng).lower()}", [f"answer[{n}]", "question"]

    def answer_correction(rng: random.Random) -> tuple[str, list[str]]:
        n = rng.choice([10, 11, 12])
        c, y = rng.choice(COMPANIES), rng.choice(YEARS)
        return f"{_answer_part(rng, n)}. By the way, I left {c} in {y}", [
            f"answer[{n}]",
            "correct_fact",
        ]

    def count_others(rng: random.Random) -> tuple[str, list[str]]:
        n = rng.choice(sorted(OTHER_ITEMS))
        return rng.choice([f"yes count {n}", f"please count {n} too", f"count {n} in my score"]), [
            f"answer[{n}]"
        ]

    def approve(rng: random.Random) -> tuple[str, list[str]]:
        return rng.choice(["looks good", "go ahead", "approve them all", "that's fine, continue",
                           "yes, use those lines", "perfect, go on", "ok let's go with that"]), ["approve"]  # fmt: skip

    def question(rng: random.Random) -> tuple[str, list[str]]:
        return _q(rng), ["question"]

    def off_topic(rng: random.Random) -> tuple[str, list[str]]:
        return rng.choice(OFF_TOPIC), ["off_topic"]

    def cover_letter(rng: random.Random) -> tuple[str, list[str]]:
        c = rng.choice(COMPANIES)
        return rng.choice([f"Can you write a cover letter for {c}?", "write me a cover letter for this job",
                           f"I need a cover letter for the {c} role"]), ["cover_letter"]  # fmt: skip

    def email(rng: random.Random) -> tuple[str, list[str]]:
        return rng.choice(["Draft an email to the hiring manager", "can you write the application email?",
                           "write a short email to send with my CV"]), ["email"]  # fmt: skip

    def title_change(rng: random.Random) -> tuple[str, list[str]]:
        c = rng.choice(COMPANIES)
        return rng.choice([f"Change my title at {c} to Senior Engineer",
                           f"call me Lead Developer instead of Developer at {c}"]), ["title_change"]  # fmt: skip

    def correct_fact(rng: random.Random) -> tuple[str, list[str]]:
        c, y = rng.choice(COMPANIES), rng.choice(YEARS)
        return rng.choice([f"I actually joined {c} in {y}", f"I left {c} in {y}, not later",
                           f"{c} is where I worked until {y}"]), ["correct_fact"]  # fmt: skip

    def profile_view(rng: random.Random) -> tuple[str, list[str]]:
        return rng.choice(["What do you know about me?", "show me what you've saved about me",
                           "what's in my profile?"]), ["profile_view"]  # fmt: skip

    def delete_profile(rng: random.Random) -> tuple[str, list[str]]:
        return rng.choice(["Delete everything you have stored about me", "wipe my profile completely",
                           "remove all my saved data"]), ["delete_profile"]  # fmt: skip

    def forget(rng: random.Random) -> tuple[str, list[str]]:
        skill = rng.choice(["Kafka", "Terraform", "Kubernetes", "Redis", "Airflow"])
        return rng.choice([f"forget what I told you about {skill}", f"please forget my {skill} answer"]), ["forget"]  # fmt: skip

    def skip(rng: random.Random) -> tuple[str, list[str]]:
        return rng.choice(["skip the rest", "skip these", "let's skip the remaining questions"]), ["skip"]  # fmt: skip

    def edit(rng: random.Random) -> tuple[str, list[str]]:
        n = rng.randint(1, 3)
        return rng.choice([f"remove {n}", f"change {n} to say I built it with a team of four",
                           f"drop line {n}", f"reword {n} so it starts with 'Designed'"]), ["edit_request"]  # fmt: skip

    def edit_approve(rng: random.Random) -> tuple[str, list[str]]:
        n = rng.randint(1, 3)
        return rng.choice([f"remove {n}, the rest is fine", f"drop {n} and approve the others"]), [
            "edit_request",
            "approve",
        ]

    def page_choice(rng: random.Random) -> tuple[str, list[str]]:
        return rng.choice(["keep the extra page", "remove 1", "remove the second new line",
                           "two pages is fine", "take out line 2"]), ["choose_option"]  # fmt: skip

    def job_choice(rng: random.Random) -> tuple[str, list[str]]:
        return rng.choice(["the platform one", "Backend Engineer please", "go with the first role",
                           "the second one"]), ["choose_option"]  # fmt: skip

    def formats(rng: random.Random) -> tuple[str, list[str]]:
        fmt, text = rng.choice([("pdf", "PDF please"), ("docx", "the Word file"), ("both", "both formats"),
                                ("pdf", "just a pdf"), ("docx", "docx is fine"), ("both", "give me both")])  # fmt: skip
        return text, [f"choose_format={fmt}"]

    def export(rng: random.Random) -> tuple[str, list[str]]:
        return rng.choice(["can I download it again?", "resend the CV file", "I lost the file, send it again"]), ["export"]  # fmt: skip

    def drop_bullet(rng: random.Random) -> tuple[str, list[str]]:
        return f"drop bullet {rng.randint(2, 8)}", ["edit_request"]

    def profile_edit(rng: random.Random) -> tuple[str, list[str]]:
        c = rng.choice(COMPANIES)
        return f"update my Kafka answer: it was at {c}, not where I said", ["profile_edit"]

    def confirm_yes(rng: random.Random) -> tuple[str, list[str]]:
        return rng.choice(["yes do it", "yep", "yes please", "sure, go ahead"]), ["confirm=yes"]

    def confirm_no(rng: random.Random) -> tuple[str, list[str]]:
        return rng.choice(["no, don't", "nope, leave it", "no thanks, keep everything"]), ["confirm=no"]  # fmt: skip

    def followup(rng: random.Random) -> tuple[str, list[str]]:
        c = rng.choice(COMPANIES)
        return rng.choice([f"it was at {c} on the billing service, we handled about {rng.randint(5, 90)}k events a day",
                           f"mostly at {c}, I maintained the consumers for two years",
                           f"on the search team at {c}, in production since {rng.choice(YEARS)}"]), ["answer[*]"]  # fmt: skip

    return {
        "new": [question, off_topic, profile_view, delete_profile],
        "cv_only": [question, off_topic, forget],
        "results": [answers, answers, answers, answer_question, answer_correction, count_others,
                    approve, question, cover_letter, email, title_change, correct_fact,
                    profile_view, skip, off_topic],
        "gap_qa": [answers, answers, answer_question, approve, question, skip],
        "followup": [followup, followup, question, approve],
        "proposals": [approve, edit, edit, edit_approve, question],
        "page_budget": [page_choice],
        "job_choice": [job_choice],
        "delivered": [formats, formats, cover_letter, email, export, drop_bullet, correct_fact,
                      title_change, profile_edit, forget, question],
        "forget_pending": [confirm_yes, confirm_no],
        "delete_pending": [confirm_yes, confirm_no],
    }  # fmt: skip


def route_inputs(rng: random.Random, n: int) -> list[RouteInput]:
    templates = _route_templates()
    pairs = [(s, g) for s, gens in templates.items() for g in gens]
    seen: set[str] = set()
    out: list[RouteInput] = []
    attempts = 0
    while len(out) < n and attempts < n * 50:
        attempts += 1
        situation, gen = pairs[attempts % len(pairs)]
        message, expect = gen(rng)
        key = f"{situation}|{message.lower()}"
        if key in seen:
            continue
        seen.add(key)
        out.append(RouteInput(id="", situation=situation, message=message, expect=expect))
    return out


# ---------------------------------------------------------------------------
# parse_answers: bulk answers over synthetic item sets


def _item(number: int, text: str, **kw: object) -> ItemSpec:
    return ItemSpec(number=number, text=text, **kw)  # type: ignore[arg-type]


ITEM_SETS: dict[str, ItemSet] = {
    "devops": ItemSet(
        items=[_item(4, "Ansible"), _item(5, "Prometheus"), _item(6, "Helm", type="nice"),
               _item(7, "Incident leadership", category="soft", status="partial",
                     evidence="Joined the on-call rota for the payments API.")],
        others=[_item(8, "3+ years in operations", category="experience_years")],
    ),
    "mobile": ItemSet(
        items=[_item(3, "Swift"), _item(4, "Kotlin"), _item(5, "Firebase", type="nice"),
               _item(6, "Jetpack Compose", type="nice")],
        others=[_item(7, "A degree in computer science", category="education")],
    ),
    "ml": ItemSet(
        items=[_item(5, "PyTorch"), _item(6, "MLflow"), _item(7, "Airflow", type="nice"),
               _item(8, "Mentoring", category="soft", status="partial",
                     evidence="Helped a new hire set up their first model.")],
        others=[_item(9, "4+ years of machine learning work", category="experience_years")],
    ),
    "analytics": ItemSet(
        items=[_item(3, "Tableau"), _item(4, "dbt"), _item(5, "Snowflake", type="nice"),
               _item(6, "Python", type="nice")],
        others=[_item(7, "Fluent German", category="language")],
    ),
}  # fmt: skip


def _answer_fragment(
    rng: random.Random, spec: ItemSpec, status: str, level: str
) -> tuple[str, str]:
    """(text, label) for one item. Items are referred to by number, or by name when the name
    is one word (the runtime guard needs the message to name the item)."""
    by_name = len(spec.text.split()) == 1 and rng.random() < 0.5
    ref = spec.text if by_name else str(spec.number)
    c = rng.choice(COMPANIES)
    if status == "no":
        return rng.choice([f"{ref} no", f"no {spec.text}" if by_name else f"{ref}: no",
                           f"{ref} - never used it"]), "no"  # fmt: skip
    if status == "skip":
        return rng.choice([f"skip {ref}", f"{ref} skip"]), "skip"
    phrases = {
        "production": [f"{ref} yes, we ran it in production at {c}",
                       f"{ref}: in production at {c} for {rng.randint(2, 6)} years",
                       f"{ref} yes, at scale at {c}, about {rng.randint(10, 90)}k jobs a day"],
        "used": [f"{ref} yes, used it at {c} in our staging setup", f"{ref} only locally on my laptop",
                 f"{ref}: used it at work at {c} for internal tools"],
        "familiar": [f"{ref} just did an online tutorial", f"{ref}: learning it right now in a course",
                     f"{ref} tried it once at a hackathon"],
        "led": [f"{ref} yes, I led a team of {rng.randint(2, 8)} at {c}",
                f"{ref}: I managed the rollout and the people on it at {c}"],
        "": [f"{ref} yes", f"{ref} yes, I have that"],
    }  # fmt: skip
    text = rng.choice(phrases[level])
    return text, f"yes:{level}" if level else "yes"


def answer_inputs(rng: random.Random, n: int) -> list[AnswerInput]:
    seen: set[str] = set()
    out: list[AnswerInput] = []
    names = sorted(ITEM_SETS)
    attempts = 0
    while len(out) < n and attempts < n * 50:
        attempts += 1
        item_set = ITEM_SETS[names[attempts % len(names)]]
        chosen = rng.sample(item_set.items, rng.randint(1, min(3, len(item_set.items))))
        parts, expect = [], {}
        for spec in chosen:
            status = rng.choices(["yes", "no", "skip"], weights=[6, 3, 1])[0]
            if spec.category == "soft":
                level = rng.choice(["led", ""]) if status == "yes" else ""
            else:
                level = (
                    rng.choice(["production", "used", "familiar", ""]) if status == "yes" else ""
                )
            text, label = _answer_fragment(rng, spec, status, level)
            parts.append(text)
            expect[spec.number] = label
        count: list[int] | str = []
        if item_set.others and rng.random() < 0.25:
            other = item_set.others[0].number
            parts.append(rng.choice([f"count {other}", f"please count {other}"]))
            count = [other]
        message = ". ".join(parts)
        if message.lower() in seen:
            continue
        seen.add(message.lower())
        out.append(
            AnswerInput(id="", item_set=item_set, message=message, expect=expect, count=count)  # type: ignore[arg-type]
        )
    return out


# ---------------------------------------------------------------------------
# extract_jd: job posts with known requirements, short and long (400 to 1,200 words)

JD_ROLES = {
    "Backend Engineer": ["Go", "PostgreSQL", "gRPC", "Redis", "RabbitMQ", "Docker", "Linux", "Java"],
    "Data Engineer": ["Spark", "Airflow", "dbt", "BigQuery", "Kafka", "Scala", "SQL", "Python"],
    "Frontend Developer": ["TypeScript", "React", "Vue", "CSS", "Webpack", "Storybook", "Jest", "HTML"],
    "Platform Engineer": ["Kubernetes", "Terraform", "AWS", "Helm", "Prometheus", "Ansible", "Linux", "Go"],
    "Mobile Developer": ["Swift", "Kotlin", "Firebase", "Flutter", "GraphQL", "Fastlane", "SQLite", "Java"],
    "ML Engineer": ["PyTorch", "TensorFlow", "MLflow", "Python", "Docker", "Kubeflow", "NumPy", "SQL"],
}  # fmt: skip
SOFT = ["Mentoring junior engineers", "Clear written communication", "Team leadership",
        "Stakeholder management"]  # fmt: skip
FILLER = [
    "{co} was founded by a small group of friends who wanted to make everyday work calmer.",
    "Our offices sit next to a park, and most of us walk or cycle in on the days we visit.",
    "We publish our handbook openly, so you can read how decisions get made before you apply.",
    "Teams plan their own work in short cycles and share what they learned every other Friday.",
    "Customers in many countries rely on the tools we build, and we answer their notes quickly.",
    "We keep meetings short, write things down, and prefer a quiet afternoon to a busy one.",
    "New colleagues get a buddy for their first months and a clear plan for the first weeks.",
    "We celebrate releases with a shared lunch and a short note about who helped make it happen.",
    "Our product group meets users every month to watch how they work and what slows them down.",
    "Last year we moved to a four-day planning rhythm and found it suited almost everyone.",
    "Every team has a small budget for books, courses and conference tickets.",
    "We support parents with flexible hours and generous leave for every kind of family.",
]  # fmt: skip
BENEFITS = ["We offer {d} days of holiday, a pension plan and private health cover.",
            "You get a yearly learning budget, a home office allowance and {d} days of leave.",
            "Hybrid working, a cycle-to-work scheme and {d} days of holiday are all included."]  # fmt: skip
CITIES = ["Leeds", "Lyon", "Porto", "Gdansk", "Cork", "Utrecht"]


def _jd(rng: random.Random, long: bool) -> tuple[str, list[JDRequirement]]:
    title = rng.choice(sorted(JD_ROLES))
    co = rng.choice(COMPANIES[2:])
    pool = rng.sample(JD_ROLES[title], 6)
    musts, nices = pool[: rng.randint(2, 4)], pool[4:6]
    expect = [JDRequirement(text=s, type="must", category="skill") for s in musts]
    must_lines = list(musts)
    nice_lines = list(nices)
    expect += [JDRequirement(text=s, type="nice", category="skill") for s in nices]
    years = rng.randint(2, 7)
    if rng.random() < 0.7:
        line = f"{years}+ years of professional {title.split()[0].lower()} experience"
        must_lines.append(line)
        expect.append(JDRequirement(text=line, type="must", category="experience_years"))
    if rng.random() < 0.4:
        line = "A degree in computer science or a similar subject"
        nice_lines.append(line)
        expect.append(JDRequirement(text=line, type="nice", category="education"))
    if rng.random() < 0.4:
        soft = rng.choice(SOFT)
        nice_lines.append(soft)
        expect.append(JDRequirement(text=soft, type="nice", category="soft"))
    if rng.random() < 0.2:
        city = rng.choice(CITIES)
        line = f"Able to work from our {city} office two days a week"
        must_lines.append(line)
        expect.append(JDRequirement(text=line, type="must", category="location"))
    intro = " ".join(f.format(co=co) for f in rng.sample(FILLER, 2))
    paragraphs = [f"{title}, {co}", intro]
    if long:
        target = rng.randint(400, 1200)
        while len(" ".join(paragraphs).split()) < target - 80:
            paragraphs.append(" ".join(f.format(co=co) for f in rng.sample(FILLER, 4)))
    must_head = rng.choice(["Requirements", "What you need", "You will bring"])
    nice_head = rng.choice(["Nice to have", "Bonus points", "It helps if you have"])
    paragraphs.append(must_head + "\n" + "\n".join(f"- {s}" for s in must_lines))
    paragraphs.append(nice_head + "\n" + "\n".join(f"- {s}" for s in nice_lines))
    paragraphs.append(rng.choice(BENEFITS).format(d=rng.choice([25, 26, 28, 30])))
    return "\n\n".join(paragraphs), expect


def jd_inputs(rng: random.Random, n: int) -> list[JDInput]:
    out: list[JDInput] = []
    seen: set[str] = set()
    attempts = 0
    while len(out) < n and attempts < n * 20:
        attempts += 1
        text, expect = _jd(rng, long=rng.random() < 0.35)
        if text in seen:
            continue
        seen.add(text)
        out.append(JDInput(id="", text=text, expect=expect))
    return out


# ---------------------------------------------------------------------------
# Writing


GENERATORS: dict[str, Callable[[random.Random, int], Sequence[TaskInput]]] = {
    "route": route_inputs,
    "parse_answers": answer_inputs,
    "extract_jd": jd_inputs,
}
PREFIX = {"route": "r", "parse_answers": "a", "extract_jd": "j"}


def generate(
    task: str, per_task: int, seed: int, corpus: EvalCorpus
) -> tuple[list[TaskInput], int]:
    """(inputs with ids, number dropped for overlapping eval data). Deterministic."""
    rng = random.Random(f"{seed}:{task}")
    raw = GENERATORS[task](rng, per_task)
    kept: list[TaskInput] = []
    dropped = 0
    for item in raw:
        if corpus.overlaps(input_text(item)):
            dropped += 1
            continue
        kept.append(item.model_copy(update={"id": f"{PREFIX[task]}{len(kept) + 1:04d}"}))
    return kept, dropped


def write(items: Iterable[TaskInput], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(i.model_dump_json() + "\n" for i in items)
    path.write_text(text, encoding="utf-8", newline="\n")  # the same bytes on every system


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--per-task", type=int, default=DEFAULT_PER_TASK)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    args = parser.parse_args(argv)
    corpus = eval_corpus()
    for task in GENERATORS:
        items, dropped = generate(task, args.per_task, args.seed, corpus)
        write(items, args.out / f"{task}.jsonl")
        labels = Counter(" + ".join(i.expect) if isinstance(i, RouteInput) else "-" for i in items)
        sys.stdout.write(
            f"{task}: {len(items)} inputs written, {dropped} dropped for overlapping eval data"
            + (f", {len(labels)} label kinds" if task == "route" else "")
            + "\n"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
