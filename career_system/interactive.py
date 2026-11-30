"""
The interactive questionnaire: a student answers, the trained model replies.

This is the console stand-in for the web form described in Chapter IV. It walks
one person through the REVISED Student Profile and Skills Questionnaire
(data/archive/CS_Revised_Questionnaire.pdf, data/archive/IT_Revised_Questionnaire.pdf) in the
form's own order -- Item 4 degree program, Item 6 that program's course grades
and GWA, Part III certifications (Items 7-9), Part IV skills (Items 10-12) --
assembles exactly the raw row the pipeline expects, and hands it to the fitted
XGBoost model.

What comes back is the full StudentReport: the predicted broad work category
with the model's confidence, the illustrative job roles inside it, the BSCS/BSIT
degree alignment, the Holland code, the SHAP explanation, the skill gaps and the
Palawan destinations.

    python main.py predict                 answer the questionnaire now
    python main.py predict --answers a.json  replay a saved set of answers
    python main.py predict --save-answers a.json

Nothing typed here is written to the training data. The answers produce one
prediction and, optionally, one JSON file the student can keep.
"""

from __future__ import annotations

import json
import re
import sys
import textwrap

import pandas as pd

from . import config as cfg
from . import features as feat


# --------------------------------------------------------------------------- #
# Presentation
# --------------------------------------------------------------------------- #
WIDTH = 78


def _rule(char: str = "-") -> str:
    return char * WIDTH


def _heading(title: str) -> None:
    print(f"\n{_rule('=')}")
    print(f"  {title}")
    print(_rule("="))


def _section(title: str, blurb: str = "") -> None:
    print(f"\n  {title}")
    print("  " + _rule()[2:])
    if blurb:
        print(textwrap.fill(blurb, width=WIDTH - 4,
                            initial_indent="    ", subsequent_indent="    "))


class Abort(Exception):
    """The student pressed Ctrl-D or typed 'quit'."""


def _ask(prompt: str) -> str:
    try:
        answer = input(prompt)
    except EOFError as exc:
        raise Abort("no more input") from exc
    if answer.strip().lower() in {"quit", "exit"}:
        raise Abort("cancelled")
    return answer.strip()


# --------------------------------------------------------------------------- #
# Primitive prompts
# --------------------------------------------------------------------------- #
def ask_choice(question: str, options: list[tuple[str, str]]) -> str:
    """Single choice from a numbered list. Returns the chosen key."""
    print(f"\n  {question}")
    for index, (_, label) in enumerate(options, start=1):
        print(f"    [{index}] {label}")

    while True:
        answer = _ask(f"  Enter 1-{len(options)}: ")
        if answer.isdigit() and 1 <= int(answer) <= len(options):
            return options[int(answer) - 1][0]
        print(f"    Please type a number from 1 to {len(options)}.")


def ask_yes_no(question: str, default: bool | None = None) -> bool:
    suffix = {True: " [Y/n]: ", False: " [y/N]: ", None: " [y/n]: "}[default]
    while True:
        answer = _ask(f"  {question}{suffix}").lower()
        if not answer and default is not None:
            return default
        if answer in {"y", "yes"}:
            return True
        if answer in {"n", "no"}:
            return False
        print("    Please answer y or n.")


def ask_grade(label: str, allow_blank: bool = True, default: float | None = None) -> float | None:
    """One grade on the 1.00-5.00 Philippine scale (1.00 is highest)."""
    if default is not None:
        hint = f"  (Enter for {default:.2f})"
    else:
        hint = "  (Enter to skip)" if allow_blank else ""
    while True:
        answer = _ask(f"    {label:<52}{hint} ")
        if not answer:
            if default is not None:
                return round(default, 4)
            if allow_blank:
                return None
            print("      This one is required.")
            continue
        try:
            value = float(answer)
        except ValueError:
            print("      Type a number like 1.75, or press Enter to skip.")
            continue
        if not (cfg.GRADE_BEST <= value <= cfg.GRADE_WORST):
            print(f"      Grades run from {cfg.GRADE_BEST:.2f} (highest) to "
                  f"{cfg.GRADE_WORST:.2f} (failed).")
            continue
        return value


def ask_skill_group(question: str, items: list[str]) -> tuple[list[int] | None, str]:
    """One Part IV item, exactly as the revised form lays it out.

    The listed activities are followed by "Others", "None of the listed
    activities" and "Prefer not to answer". Returns (ticked indices, other
    text). Ticked indices is None when the group is skipped -- left blank or
    "Prefer not to answer" -- and [] for "None of the listed activities".
    """
    n = len(items)
    other_no, none_no, prefer_no = n + 1, n + 2, n + 3

    print(f"\n  {question}")
    for index, label in enumerate(items, start=1):
        print(f"    [{index}] {label}")
    print(f"    [{other_no}] Others (you will be asked to describe it)")
    print(f"    [{none_no}] None of the listed activities")
    print(f"    [{prefer_no}] Prefer not to answer")
    print("    Type every number that applies, separated by commas (e.g. 1,3,5).")
    print("    Press Enter to leave this group blank (the same as skipping it).")

    while True:
        answer = _ask("  Your answer: ").lower()
        if not answer:
            return None, ""

        picks, bad = set(), []
        for token in re.split(r"[,\s]+", answer):
            if not token:
                continue
            if token.isdigit() and 1 <= int(token) <= prefer_no:
                picks.add(int(token))
            else:
                bad.append(token)
        if bad:
            print(f"    Not a valid choice: {', '.join(bad)}. "
                  f"Use numbers from 1 to {prefer_no}.")
            continue
        exclusive = picks & {none_no, prefer_no}
        if exclusive and len(picks) > 1:
            print("    'None of the listed activities' and 'Prefer not to answer' "
                  "cannot be combined\n    with anything else. Please answer again.")
            continue
        if prefer_no in picks:
            return None, ""
        if none_no in picks:
            return [], ""

        other_text = ""
        if other_no in picks:
            print("    Describe the other activity. Do not include personal or client information.")
            other_text = _ask("    Other: ")
        return sorted(p - 1 for p in picks if p <= n), other_text


def ask_type_codes() -> list[str]:
    """Item 9: one or more type codes for one activity, e.g. 'S, T'."""
    valid = ", ".join(cfg.CERT_TYPE_CODES)
    while True:
        answer = _ask(f"      Type code(s) ({valid}): ").upper()
        codes = [c for c in re.split(r"[\s,;/]+", answer) if c]
        bad = [c for c in codes if c not in cfg.CERT_TYPE_CODES]
        if not codes:
            print("      Give at least one type code for this activity.")
        elif bad:
            print(f"      Not a type code: {', '.join(bad)}. Use {valid}.")
        else:
            return codes


# --------------------------------------------------------------------------- #
# Certificate free text -> subject domains
# --------------------------------------------------------------------------- #
def recognise_cert_domains(names: str) -> set[str]:
    """Read Q8's free text the same way scripts/build_model_dataset.py does."""
    return {
        domain for pattern, domain in cfg.CERT_KEYWORDS
        if re.search(pattern, names or "", re.IGNORECASE)
    }


# --------------------------------------------------------------------------- #
# The questionnaire
# --------------------------------------------------------------------------- #
# Item 6, verbatim from data/archive/CS_Revised_Questionnaire.pdf and
# data/archive/IT_Revised_Questionnaire.pdf.
ITEM_6_TEXT = (
    "The researchers would like to formally request permission to access "
    "cumulative GWA and final grades for each respondent. The requested data "
    "will be used solely for the training and testing of the proposed career "
    "recommendation system, and will be treated with strict confidentiality in "
    "accordance with the Data Privacy Act of 2012."
)


def run_questionnaire(student_id: str = "YOU") -> dict:
    """Walk one person through the form and return a raw answer record."""
    _heading("STUDENT PROFILE AND SKILLS QUESTIONNAIRE")
    print(textwrap.dedent(f"""
          Answer as yourself. At the end you will be asked whether your answers
          may be saved for research use (data/new-entered-data.csv), where they
          help train the model. Nothing is saved or sent anywhere unless you agree.

          Type 'quit' at any prompt to stop.
    """).rstrip())

    record: dict = {"student_id": student_id}

    # ---------------------------------------------------- Part II: profile ---
    _section("PART II - STUDENT PROFILE")
    program = ask_choice(
        "4. What is your degree program?",
        [("BSCS", "Bachelor of Science in Computer Science (BSCS)"),
         ("BSIT", "Bachelor of Science in Information Technology (BSIT)")],
    )
    record["program"] = program

    # --------------------------------------------- Item 6: grades and GWA ---
    courses = cfg.COURSES_BY_PROGRAM[program]
    for course in cfg.ALL_COURSES:
        record[course.column] = None

    _section("6. SEPARATE PERMISSION FOR ACADEMIC RECORDS", ITEM_6_TEXT)
    authorized = ask_choice(
        "Do you give this permission?",
        [("yes", "Yes, I authorize access to my academic record"),
         ("no", "No, I do not authorize access to my academic records.")],
    ) == "yes"
    record["authorized_academic_records"] = int(authorized)

    if authorized:
        _section(
            f"FINAL GRADES - {program} ({len(courses)} courses, then your GWA)",
            f"The model reads your grades through {len(cfg.DOMAIN_KEYS)} shared "
            f"competency domains, so a blank course only weakens the domain it "
            f"belongs to -- it does not invalidate your profile."
        )
        print("\n    1.00 is the highest mark, 3.00 passes, 5.00 is a failure.")
        print("    Press Enter for any course you have not taken or that has no")
        print("    final grade yet (for example INC).\n")
        for course in courses:
            record[course.column] = ask_grade(course.title)
        entered = [record[c.column] for c in courses if record[c.column] is not None]
        print(f"\n    -> {len(entered)} of {len(courses)} course grades recorded.")

        # The dataset's GWA is the plain mean of the listed courses, so that is
        # the natural default once grades have been entered.
        mean = sum(entered) / len(entered) if entered else None
        if mean is not None:
            print(f"\n    The mean of the grades you entered is {mean:.2f}; press Enter to use it.")
        print()
        record["gwa"] = ask_grade("General Weighted Average (GWA)", default=mean)
    else:
        # The same rule scripts/clean_real_data.py applies to the dataset: no
        # permission, no grades and no GWA.
        record["gwa"] = None
        print("\n    -> No grades or GWA recorded. Your result will rest on Parts III and IV")
        print("       (certifications and skills); the model fills the academic part with")
        print("       the cohort's typical values, so treat the result as less certain.")

    # -------------------------------------------- Part III: certifications ---
    _section("PART III - CERTIFICATIONS, SEMINARS, AND TRAINING")
    for key in cfg.CERT_TYPE_KEYS:
        record[key] = 0
    for domain in cfg.CERT_DOMAINS:
        record[f"cert_{domain}"] = 0

    answer = ask_choice(
        "7. Have you earned a professional certification or completed a seminar,\n"
        "  workshop, webinar, or training activity relevant to computing or your\n"
        "  intended career during your degree program?",
        [("yes", "Yes"), ("no", "No"), ("prefer_not", "Prefer not to answer")],
    )
    record["has_certification"] = {"yes": 1, "no": 0, "prefer_not": None}[answer]

    if answer == "yes":
        print("\n  8-9. One row per activity: a general title and its type code(s).")
        print("    Type codes: " + "; ".join(
            f"{code} = {cfg.CERTIFICATION_TYPES[key]}" for code, key in cfg.CERT_TYPE_CODES.items()))
        print("    Attendance alone is not a professional certification.")
        print("    Give a general title only: no name, credential number, dates or links.")
        print("    Press Enter on an empty title when you are done.")

        titles, codes = [], set()
        while True:
            title = _ask(f"\n    Activity {len(titles) + 1} - general title: ")
            if not title:
                break
            titles.append(title)
            codes.update(ask_type_codes())
        for code in codes:
            record[f"cert_type_{cfg.CERT_TYPE_CODES[code]}"] = 1
        record["certification_names"] = "; ".join(titles)

        domains = recognise_cert_domains(" ; ".join(titles))
        for domain in domains:
            record[f"cert_{domain}"] = 1
        if domains:
            readable = ", ".join(sorted(d.replace("_", " ").title() for d in domains))
            print(f"\n    -> Recognised subject area(s): {readable}")
        elif titles:
            print("\n    -> No subject area recognised from those titles. They still count")
            print("       as credentials, but cannot be matched to a competency.")
            print("       Add a keyword in config.CERT_KEYWORDS if one should be.")

    # ------------------------------------------------------ Part IV: skills ---
    _section(
        "PART IV - SKILLS",
        "Check all activities you have actually performed during your degree "
        "program, including coursework, projects, training, or OJT. These items "
        "ask about experience, not proven proficiency."
    )

    for group, skills in cfg.SKILL_GROUPS.items():
        picked, other = ask_skill_group(cfg.SKILL_GROUP_QUESTIONS[group],
                                        [s.prompt for s in skills])
        for index, skill in enumerate(skills):
            record[f"{group}_{skill.key}"] = None if picked is None else int(index in picked)
        if other:
            record[f"{group}_other"] = other

    answered = [k for k in cfg.ALL_SKILL_KEYS if record[k] is not None]
    ticked = sum(int(record[k]) for k in answered)
    print(f"\n    -> {ticked} of {len(answered)} listed activities ticked"
          + (f" ({len(cfg.ALL_SKILL_KEYS) - len(answered)} left blank)."
             if len(answered) < len(cfg.ALL_SKILL_KEYS) else "."))
    if any(record.get(f"{g}_other") for g in cfg.SKILL_GROUPS):
        print("       'Others' answers are kept in your answers but are not model")
        print("       features: the model only knows the listed activities.")

    return record


# --------------------------------------------------------------------------- #
# Record -> frame
# --------------------------------------------------------------------------- #
def record_to_frame(record: dict) -> pd.DataFrame:
    """One answer record -> the one-row raw frame the pipeline validates."""
    row = {"student_id": record.get("student_id", "YOU")}
    for column in feat.RAW_FEATURE_COLUMNS:
        row[column] = record.get(column)

    # GWA may be blank: Item 6 lets a respondent withhold academic records.
    if row.get("program") in (None, ""):
        raise ValueError("The answer record is missing the degree program (Item 4).")

    frame = pd.DataFrame([row])
    # A skipped item is None in the record; make every answer column numeric so
    # it becomes NaN, which is what the pipeline treats as "not answered".
    for column in feat.RAW_FEATURE_COLUMNS:
        if column != "program":
            frame[column] = pd.to_numeric(frame[column], errors="coerce").astype(float)
    feat.validate_raw_frame(frame, require_target=False)
    return frame


# --------------------------------------------------------------------------- #
# Saving a completed questionnaire for training
# --------------------------------------------------------------------------- #
# Columns kept alongside the model schema: not features, but the context a
# researcher needs to audit or exclude an entry later.
_ENTRY_EXTRAS = ("entered_at", "authorized_academic_records", "certification_names",
                 "tech_other", "hard_other", "soft_other", "model_prediction",
                 "model_confidence")


def ask_save_consent() -> bool:
    """Item 2 of the revised form, asked before anything is written to disk."""
    _section(
        "SAVE YOUR ANSWERS FOR RESEARCH USE?",
        "If you agree, the answers you gave (no name or student number) are "
        f"added to {cfg.NEW_ENTRIES_PATH.relative_to(cfg.PROJECT_ROOT)} and used, "
        "together with the survey dataset, the next time the model is trained. "
        "Choose No if you were only trying the system out, or answered for "
        "someone else, so the training data stays genuine."
    )
    try:
        return ask_choice(
            "Do you voluntarily agree to allow the research use of your responses?",
            [("yes", "Yes"), ("no", "No")],
        ) == "yes"
    except Abort:
        return False


def save_entry(record: dict, report=None, path=None) -> str:
    """Append one completed questionnaire to the new-entries CSV.

    The row has every model column, a work_category from the same Chapter IV
    rubric that labels config.DATASET_PATH (never the model's own prediction,
    which would teach the model its own guesses), and a few audit columns.
    Returns the student_id assigned (U001, U002, ...).
    """
    from . import labelling  # local: labelling imports features, as we do

    path = cfg.NEW_ENTRIES_PATH if path is None else path
    frame = record_to_frame(record)
    existing = pd.read_csv(path) if path.exists() else None

    taken = [] if existing is None else existing["student_id"].astype(str).tolist()
    numbers = [int(s[len(cfg.NEW_ENTRY_PREFIX):]) for s in taken
               if s.startswith(cfg.NEW_ENTRY_PREFIX) and s[len(cfg.NEW_ENTRY_PREFIX):].isdigit()]
    student_id = f"{cfg.NEW_ENTRY_PREFIX}{max(numbers, default=0) + 1:03d}"

    frame["student_id"] = student_id
    frame[cfg.TARGET_COLUMN] = labelling.assign_work_categories(frame).values
    frame["entered_at"] = pd.Timestamp.now().floor("s")
    for key in ("authorized_academic_records", "certification_names",
                "tech_other", "hard_other", "soft_other"):
        frame[key] = record.get(key)
    frame["model_prediction"] = getattr(report, "predicted_category", None)
    confidence = getattr(report, "confidence", None)
    frame["model_confidence"] = None if confidence is None else round(float(confidence), 4)

    frame = frame[list(feat.RAW_COLUMNS) + list(_ENTRY_EXTRAS)]
    combined = frame if existing is None else pd.concat([existing, frame], ignore_index=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(path, index=False)
    return student_id


def load_answers(path) -> dict:
    with open(path) as handle:
        record = json.load(handle)
    if not isinstance(record, dict):
        raise ValueError(f"{path} should contain a single JSON object of answers.")
    absent = [c for c in feat.RAW_FEATURE_COLUMNS if c not in record]
    if absent:
        raise ValueError(
            f"{path} does not answer {len(absent)} item(s) of the revised questionnaire "
            f"(e.g. {', '.join(absent[:4])}). It was probably saved with the earlier "
            f"form; answer again with `python main.py predict --save-answers {path}`."
        )
    return record


def save_answers(record: dict, path) -> None:
    with open(path, "w") as handle:
        json.dump(record, handle, indent=2)


# --------------------------------------------------------------------------- #
# What the student sees afterwards
# --------------------------------------------------------------------------- #
def print_answer_summary(record: dict) -> None:
    """Echo the answers back so the student can see what the model was given."""
    program = record["program"]
    courses = cfg.COURSES_BY_PROGRAM[program]
    entered = [c for c in courses if record.get(c.column) is not None]

    _section("YOUR ANSWERS, AS THE MODEL RECEIVED THEM")
    print(f"    Program ................. {cfg.PROGRAM_LABELS[program]} ({program})")
    if record.get("authorized_academic_records") == 0:
        print("    Academic records ........ not authorized (Item 6): no grades or GWA")
    else:
        gwa = record.get("gwa")
        print(f"    Cumulative GWA .......... {'(left blank)' if gwa is None else f'{float(gwa):.2f}'}")
        print(f"    Course grades entered ... {len(entered)} of {len(courses)}")
    if entered:
        best = min(entered, key=lambda c: record[c.column])
        worst = max(entered, key=lambda c: record[c.column])
        print(f"      strongest ............. {best.title} ({record[best.column]:.2f})")
        print(f"      weakest ............... {worst.title} ({record[worst.column]:.2f})")

    answer = {1: "yes", 0: "no"}.get(record.get("has_certification"), "prefer not to answer")
    print(f"    Credentials (Item 7) .... {answer}")
    if record.get("certification_names"):
        print(f"      titles ................ {record['certification_names']}")
    types = [cfg.CERTIFICATION_TYPES[k] for k in cfg.CERTIFICATION_TYPES
             if record.get(f"cert_type_{k}")]
    if types:
        print(f"      types ................. {', '.join(types)}")
    held = [d.replace("_", " ").title() for d in cfg.CERT_DOMAINS if record.get(f"cert_{d}")]
    if held:
        print(f"      subject areas ......... {', '.join(held)}")

    for group, skills in cfg.SKILL_GROUPS.items():
        label = cfg.SKILL_GROUP_LABELS[group] + "s"
        if all(record.get(f"{group}_{s.key}") is None for s in skills):
            shown = "(left blank / prefer not to answer)"
        else:
            chosen = [s.label for s in skills if record.get(f"{group}_{s.key}")]
            shown = ", ".join(chosen) if chosen else "(none of the listed activities)"
        print(f"    {label:<23} {shown}")
        if record.get(f"{group}_other"):
            print(f"      other (not a model feature): {record[f'{group}_other']}")


def print_next_steps(report) -> None:
    top = report.track_matches[0]
    _section("WHAT TO DO WITH THIS")
    print(textwrap.fill(
        f"The model places you in the {report.predicted_category.upper()} work "
        f"category with {report.confidence:.1%} confidence, and the closest "
        f"illustrative role inside it is {top.name} at a {top.match_percent:.1f}% "
        f"match. The SHAP section above says, in order, which grades, "
        f"credentials and skills moved that prediction and by how much.",
        width=WIDTH - 4, initial_indent="    ", subsequent_indent="    "))
    print()
    print(textwrap.fill(
        "This is guidance for a career conversation, not a placement decision. "
        "It is computed from what you reported today: tick one more skill or "
        "finish one more certification and it will move. Nothing here guarantees "
        "or forecloses any hiring outcome.",
        width=WIDTH - 4, initial_indent="    ", subsequent_indent="    "))


def offer(prompt: str = "Would you like to test your own profile now?") -> bool:
    """Ask at the end of the pipeline, but only when someone is actually there."""
    if not sys.stdin.isatty():
        return False
    try:
        return ask_yes_no(prompt, default=False)
    except Abort:
        return False
