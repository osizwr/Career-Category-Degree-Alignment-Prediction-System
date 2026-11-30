#!/usr/bin/env python3
"""
Clean the final survey dataset (data/final-data.csv) into one tidy CSV.

    .venv/bin/python scripts/clean_real_data.py [input.csv] [output.csv]

Input : data/final-data.csv        the revised-questionnaire responses, one row
                                   per respondent, converted unchanged from
                                   "data/archive/Data Cleaning for Certificate and skills .xlsx"
Output: data/final-data-clean.csv  consumed by scripts/build_model_dataset.py

One row per respondent. No respondent is silently dropped: rows that may need
attention are kept and described in the `flags` column, so any exclusion
decision stays visible in the methodology. The only rows removed are those that
fail the form's own stop rules (Items 1-3a and 5 not "Yes").

Cleaning rules
--------------
* Eligibility (Items 1, 2, 3, 3a, 5): all must be "Yes" (any case), or the row
  is excluded, exactly as the form instructs. Item 6 (permission for academic
  records) must be "Yes, I authorize ..." or that respondent's grades and GWA
  are blanked.
* student_id: R001.. in file order; source_row is the row number in the
  original spreadsheet (header = row 1).
* Course grades: matched to config.BSCS_COURSES / BSIT_COURSES BY NAME, inside
  each program's block of columns. The spreadsheet's headers differ from the
  printed form in a few places (typos, and the " 2" suffix Google Forms adds to
  a repeated question title); SHEET_ALIASES lists every such case, and any
  header that matches nothing stops the script.
  A grade below 1.00 whose tenfold lands on the grading scale (0.175) is read
  as a misplaced decimal point (1.75) and logged. Other off-scale values (1.6)
  are kept as entered and flagged.
* gwa: the spreadsheet's own GWA column, kept as given. It is compared with the
  mean of the course grades and any mismatch is printed. Where a grade was
  repaired, the GWA is recomputed as that mean, since the sheet's formula
  averaged the unrepaired value.
* Certifications: has_certification is Item 7 (Yes -> 1, No -> 0, anything
  else -> blank). Item 8 names are joined with "; " ("N/A" and "none" are
  dropped). Item 9 type codes (C, S, W, T, B, O) become one 0/1 column per type.
* Skills (Items 10-12): each ticked activity is matched to its config.Skill by
  its exact text. "None of the listed activities" gives all 0s; a skipped group
  or "Prefer not to answer" gives blanks, not 0s. Any other text is a write-in,
  kept verbatim in skill_<group>_other and printed, never guessed at.
  "Applying security practices ..." is on the revised form but was not offered
  when this data was collected (NOT_OFFERED), so it is blank for everyone.
* highlighted_cells: carried over from final-data.csv. It names the course
  cells that were highlighted in the source spreadsheet, whose own notes
  describe them as simulated or re-filled grades.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from career_system import config as cfg  # noqa: E402

SRC = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data" / "final-data.csv"
DST = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "data" / "final-data-clean.csv"

PROGRAM_MAP = {
    "Bachelor of Science in Computer Science (BSCS)": "BSCS",
    "Bachelor of Science in Information Technology (BSIT)": "BSIT",
}

# (program, title on the printed form) -> header in the spreadsheet, wherever
# the two differ by more than letter case and spacing.
SHEET_ALIASES = {
    ("BSCS", "Information Management 1"): "Information Management",
    ("BSIT", "Introduction to Computing"): "Introduction to Computing 2",
    ("BSIT", "Programming 1"): "Programming 1 2",
    ("BSIT", "Programming 2"): "Programming 2 2",
    ("BSIT", "Introduction to Human Computer Interaction"):
        "Intriduction to Human Computer Interaction",
    ("BSIT", "Quantitative Methods w/ Modelling and Simulation"):
        "Quantitative Methods w/ Modeling and Simulation",
    ("BSIT", "Integrative Programming and Technologies 1"):
        "Intergrative Programming and Technologies 1",
    ("BSIT", "Systems Integration and Architecture 1"): "Systems Intergration and Architecture 1",
    ("BSIT", "Advanced Database Systems"): "Advance Database Systems",
}

# Options on the revised form that the collection form did not offer: nobody
# could tick them, so they are blank (not asked), never 0 (not done).
NOT_OFFERED = {"skill_tech_security_practices"}

NONE_OF_LISTED = "none of the listed activities"
PREFER_NOT = "prefer not to answer"
EMPTY_NAMES = {"n/a", "na", "none", "-"}


def norm(text) -> str:
    """Lower-case and collapse whitespace, for header and answer matching."""
    return " ".join(str(text).split()).lower()


def is_blank(value) -> bool:
    return value is None or (isinstance(value, float) and pd.isna(value)) or not str(value).strip()


def locate_columns(columns: list[str]) -> dict:
    """Find every questionnaire item's column(s) in the spreadsheet header."""
    def starts(prefix):
        hits = [c for c in columns if norm(c).startswith(norm(prefix))]
        if len(hits) != 1:
            raise SystemExit(f"Expected one column starting {prefix!r}, found {hits}")
        return hits[0]

    found = {
        "timestamp": "Timestamp",
        "eligibility": [starts("1. Have you read"), starts("2. Do you voluntarily"),
                        starts("3. Are you currently enrolled"), starts("3a. Are you 18"),
                        starts("5. Are you expected")],
        "program": starts("4. What is your degree program"),
        "permission": starts("6. Separate permission"),
        "has_cert": starts("7. Have you earned"),
        "cert_names": [starts("8. Name or title"), starts("Name or Title Certificate 2"),
                       starts("Name or Title Certificate 3")],
        "cert_types": starts("9. What type of credential"),
    }

    # Each program's course block runs from the column after its first marker
    # to the column before its GWA.
    i_perm = columns.index(found["permission"])
    gwa_cols = [c for c in columns if norm(c).startswith("general weighted average")]
    if len(gwa_cols) != 2:
        raise SystemExit(f"Expected two GWA columns (BSCS, BSIT), found {gwa_cols}")
    i_gwa_cs, i_gwa_it = columns.index(gwa_cols[0]), columns.index(gwa_cols[1])
    blocks = {"BSCS": columns[i_perm + 1:i_gwa_cs], "BSIT": columns[i_gwa_cs + 1:i_gwa_it]}
    found["gwa"] = {"BSCS": gwa_cols[0], "BSIT": gwa_cols[1]}

    def unmangle(column: str) -> str:
        # pandas renames a repeated header "X" to "X.1"; both programs list
        # e.g. "Data Structures and Algorithms", so undo that inside a block.
        base = re.sub(r"\.\d+$", "", column)
        return base if base != column and base in columns else column

    found["courses"] = {}
    for program, block in blocks.items():
        by_name = {norm(unmangle(c)): c for c in block}
        if len(by_name) != len(block):
            raise SystemExit(f"{program} block has duplicate course headers: {block}")
        for course in cfg.COURSES_BY_PROGRAM[program]:
            wanted = norm(SHEET_ALIASES.get((program, course.title), course.title))
            if wanted not in by_name:
                raise SystemExit(
                    f"No {program} column for {course.title!r} (looked for {wanted!r}).\n"
                    f"{program} block headers: {block}\nAdd it to SHEET_ALIASES."
                )
            found["courses"][course.column] = by_name.pop(wanted)
        if by_name:
            raise SystemExit(
                f"{program} block has column(s) the questionnaire does not list: "
                f"{list(by_name.values())}. Add them to config.py or SHEET_ALIASES."
            )

    found["skills"] = {
        "tech": [starts("10. Technical computing skills")]
                + [c for c in columns if re.fullmatch(r"technical skill \d+", norm(c))],
        "hard": [starts("11. Hard Skills")]
                + [c for c in columns if re.fullmatch(r"hard skill \d+", norm(c))],
        "soft": [starts("12. Soft Skills")]
                + [c for c in columns if re.fullmatch(r"soft skill \d+", norm(c))],
    }

    used = {found["timestamp"], found["program"], found["permission"], found["has_cert"],
            found["cert_types"], *found["eligibility"], *found["cert_names"],
            *found["gwa"].values(), *found["courses"].values(),
            *[c for cols in found["skills"].values() for c in cols], "highlighted_cells"}
    found["unused"] = [c for c in columns if c not in used]
    return found


def parse_skills(cells: list, group: str, where: str, log: list) -> tuple[dict, list]:
    """One Part IV group -> {column: 0/1/NA}, plus any flags."""
    skills = cfg.SKILL_GROUPS[group]
    by_text = {norm(s.prompt): f"skill_{group}_{s.key}" for s in skills}
    columns = list(by_text.values())
    other_col = f"skill_{group}_other"

    answers = [" ".join(str(c).split()) for c in cells if not is_blank(c)]
    if not answers or any(norm(a) == PREFER_NOT for a in answers):
        flag = f"skipped_{group}_skills" if not answers else f"prefer_not_{group}_skills"
        return {**{c: pd.NA for c in columns}, other_col: pd.NA}, [flag]

    out = {c: 0 for c in columns}
    write_ins, flags = [], []
    for answer in answers:
        key = norm(answer)
        if key in by_text:
            out[by_text[key]] = 1
        elif key == NONE_OF_LISTED:
            continue
        else:
            write_ins.append(re.sub(r"^others?\s*:\s*", "", answer, flags=re.IGNORECASE))
            log.append(f"{where}: {group} write-in kept as text: {answer!r}")
    if any(norm(a) == NONE_OF_LISTED for a in answers) and any(out.values()):
        flags.append(f"none_of_listed_with_ticks_{group}")
    for column in NOT_OFFERED & set(out):
        if out[column]:
            raise SystemExit(f"{where}: {column} is ticked but was listed as not offered")
        out[column] = pd.NA
    out[other_col] = "; ".join(write_ins) if write_ins else pd.NA
    return out, flags


def main() -> int:
    raw = pd.read_csv(SRC, dtype=str, keep_default_na=False, na_values=[""])
    columns = list(raw.columns)
    loc = locate_columns(columns)

    for column in loc["unused"]:
        if raw[column].notna().any():
            raise SystemExit(f"Column {column!r} holds data but is not mapped to any item.")

    log: list[str] = []
    records, excluded = [], []
    for i, row in raw.iterrows():
        source_row = i + 2
        if all(is_blank(v) for v in row.values):
            continue
        if any(norm(row[c]) != "yes" for c in loc["eligibility"]):
            excluded.append(source_row)
            continue

        sid = f"R{len(records) + 1:03d}"
        where = f"{sid} (row {source_row})"
        flags = []

        program = PROGRAM_MAP.get(" ".join(str(row[loc["program"]]).split()))
        if program is None:
            raise SystemExit(f"{where}: unknown degree program {row[loc['program']]!r}")

        rec = {
            "student_id": sid,
            "source_row": source_row,
            "timestamp": pd.Timestamp(row[loc["timestamp"]]).floor("s"),
            "program": program,
        }

        # ------------------------------------------------------- grades ----
        permitted = norm(row[loc["permission"]]).startswith("yes")
        if not permitted:
            flags.append("no_permission_for_academic_records")

        other = "BSIT" if program == "BSCS" else "BSCS"
        foreign = [c.column for c in cfg.COURSES_BY_PROGRAM[other]]
        if any(not is_blank(row[loc["courses"][c]]) for c in foreign):
            raise SystemExit(f"{where}: {program} respondent has grades in the {other} block")

        present, repaired = [], False
        for course in cfg.ALL_COURSES:
            value = row[loc["courses"][course.column]] if course.program == program else None
            grade = None if is_blank(value) or not permitted else float(value)
            if grade is not None and 0 < grade < cfg.GRADE_BEST and grade * 10 in cfg._PSU_GRADES:
                # A misplaced decimal point (0.175 for 1.75): the only reading
                # that lands on the grading scale.
                log.append(f"{where} {course.column}: grade {grade:g} -> {grade * 10:g} "
                           f"(misplaced decimal point)")
                grade, repaired = round(grade * 10, 2), True
            rec[course.column] = grade
            if course.program != program or not permitted:
                continue
            if grade is None:
                flags.append(f"missing_grade:{course.key}")
            else:
                present.append(grade)
                if grade not in cfg._PSU_GRADES:
                    flags.append(f"off_scale_grade:{course.key}={grade:g}")

        gwa_text = row[loc["gwa"][program]]
        rec["gwa"] = None if is_blank(gwa_text) or not permitted else round(float(gwa_text), 4)
        if present and rec["gwa"] is not None:
            mean = round(sum(present) / len(present), 4)
            if repaired:
                # The sheet's GWA formula averaged the unrepaired grade.
                log.append(f"{where}: gwa {rec['gwa']} -> {mean} recomputed after the repair")
                rec["gwa"] = mean
            elif abs(mean - rec["gwa"]) > 1e-3:
                log.append(f"{where}: sheet GWA {rec['gwa']} != mean of its "
                           f"{len(present)} course grades {mean}")

        # -------------------------------------------------- certifications --
        answer = norm(row[loc["has_cert"]])
        rec["has_certification"] = {"yes": 1, "no": 0}.get(answer, pd.NA)
        if rec["has_certification"] is pd.NA:
            flags.append(f"cert_answer:{row[loc['has_cert']] or 'blank'}")

        names = []
        for column in loc["cert_names"]:
            text = " ".join(str(row[column]).split()).strip(" ,;") if not is_blank(row[column]) else ""
            if text and norm(text) not in EMPTY_NAMES:
                names.append(text)
        rec["certification_names"] = "; ".join(names) or pd.NA

        codes_text = "" if is_blank(row[loc["cert_types"]]) else str(row[loc["cert_types"]])
        codes = [c.upper() for c in re.split(r"[\s,;/]+", codes_text) if c]
        unknown = [c for c in codes if c not in cfg.CERT_TYPE_CODES]
        if unknown:
            raise SystemExit(f"{where}: unknown Item 9 type code(s) {unknown} in {codes_text!r}")
        for code, key in cfg.CERT_TYPE_CODES.items():
            rec[f"cert_type_{key}"] = int(code in codes)

        if rec["has_certification"] == 0 and (names or codes):
            flags.append("cert_details_but_answered_no")
        if rec["has_certification"] == 1 and not names:
            flags.append("cert_yes_without_name")
        if rec["has_certification"] == 1 and not codes:
            flags.append("cert_yes_without_type")

        # ---------------------------------------------------------- skills --
        for group, cols in loc["skills"].items():
            parsed, group_flags = parse_skills([row[c] for c in cols], group, where, log)
            rec.update(parsed)
            flags += group_flags

        highlighted = row.get("highlighted_cells")
        rec["highlighted_cells"] = highlighted if not is_blank(highlighted) else pd.NA
        rec["flags"] = "; ".join(flags) or pd.NA
        records.append(rec)

    df = pd.DataFrame.from_records(records)
    int_cols = ["has_certification"] + [c for c in df.columns
                                        if c.startswith(("cert_type_", "skill_"))
                                        and not c.endswith("_other")]
    df[int_cols] = df[int_cols].astype("Int64")

    DST.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(DST, index=False)

    print(f"Read {SRC.name}: {len(records) + len(excluded)} responses")
    print(f"Excluded by the form's stop rules (Items 1-3a, 5): {len(excluded)} {excluded or ''}")
    print(f"Wrote {DST}: {len(df)} rows x {len(df.columns)} columns")
    print("  " + ", ".join(f"{k}={v}" for k, v in df["program"].value_counts().items()))

    print(f"\nNotes ({len(log)}):")
    for line in log:
        print("  " + line)
    flagged = df[df["flags"].notna()]
    print(f"\nFlagged rows ({len(flagged)}):")
    for _, r in flagged.iterrows():
        print(f"  {r['student_id']} (row {r['source_row']}, {r['program']}): {r['flags']}")

    marked = df["highlighted_cells"].notna()
    cells = int(df.loc[marked, "highlighted_cells"].str.count(";").sum() + marked.sum())
    print(f"\nHighlighted (simulated or re-filled) grade cells carried over: {cells} "
          f"in {int(marked.sum())} rows")
    return 0


if __name__ == "__main__":
    sys.exit(main())
