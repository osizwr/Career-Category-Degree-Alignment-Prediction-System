"""
The desktop window: the revised questionnaire in, four results out.

    python main.py          trains the model, then opens this window
    python main.py ui       opens it on the model the last run saved

Written with Tkinter only (the GUI toolkit that ships with Python), so the
system stays pure Python. The left pane is the REVISED Student Profile and
Skills Questionnaire (data/archive/CS_Revised_Questionnaire.pdf and
IT_Revised_Questionnaire.pdf), item for item. The right pane shows exactly four
things and nothing else:

    1. WORK CATEGORY     the model's predicted broad category, with confidence
    2. JOB CATEGORY      the illustrative job roles that fit the profile
    3. SHAP              which answers pushed the prediction, as a chart and
                         in sentences

The answers are turned into the exact record the terminal questionnaire
(career_system/interactive.py) produces, and validated, labelled and saved by
that module's own functions, so the two front ends cannot drift apart.
"""

from __future__ import annotations

import textwrap
import tkinter as tk
from tkinter import messagebox, ttk

import numpy as np
import pandas as pd
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from . import config as cfg
from . import interactive as ui

# Grades a student can pick on the PSU scale; the box also accepts typed values
# such as 1.6 because the registrar occasionally records them.
GRADE_CHOICES = ("", "1.00", "1.25", "1.50", "1.75", "2.00", "2.25", "2.50",
                 "2.75", "3.00", "4.00", "5.00")

PROGRAM_OPTIONS = (
    ("BSCS", "Bachelor of Science in Computer Science (BSCS)"),
    ("BSIT", "Bachelor of Science in Information Technology (BSIT)"),
)

ITEM_7_TEXT = (" Have you earned a professional certification or completed a seminar, "
               "workshop, webinar, or training activity relevant to computing or your "
               "intended career during your degree program?")

PART_IV_TEXT = ("Check all activities you have actually performed during your degree "
                "program, including coursework, projects, training, or OJT. These items ask "
                "about experience, not proven proficiency. If none apply, select \"None of "
                "the listed activities.\" To skip a group, leave it blank or select \"Prefer "
                "not to answer.\" Do not combine either of those options with activity "
                "selections. Do not include personal or client information in \"Others\" "
                "answers.")

ACCENT = "#1d4ed8"
POSITIVE = "#10b981"
NEGATIVE = "#ef4444"
MUTED = "#475569"


class FormError(ValueError):
    """An answer that cannot be accepted; the message is shown to the student."""


# --------------------------------------------------------------------------- #
# A frame that scrolls
# --------------------------------------------------------------------------- #
class ScrollFrame(ttk.Frame):
    """A vertically scrolling container. Put widgets in `.body`."""

    PIXELS_PER_UNIT = 20

    def __init__(self, parent, **kwargs):
        super().__init__(parent, **kwargs)
        self.canvas = tk.Canvas(self, highlightthickness=0, borderwidth=0,
                                yscrollincrement=self.PIXELS_PER_UNIT)
        self.scrollbar = ttk.Scrollbar(self, orient="vertical", command=self.canvas.yview)
        self.canvas.configure(yscrollcommand=self.scrollbar.set)
        self.scrollbar.pack(side="right", fill="y")
        self.canvas.pack(side="left", fill="both", expand=True)

        self.body = ttk.Frame(self.canvas, padding=(14, 10))
        self._window = self.canvas.create_window((0, 0), window=self.body, anchor="nw")
        self.body.bind("<Configure>", self._on_body_configure)
        self.canvas.bind("<Configure>", self._on_canvas_configure)

        # Wheel events reach this pane through route_wheel_events(), which
        # finds the ScrollFrame under the pointer.
        self._touchpad_rest = 0.0

    def _on_body_configure(self, _event=None):
        self.canvas.configure(scrollregion=self.canvas.bbox("all"))

    def _on_canvas_configure(self, event):
        self.canvas.itemconfigure(self._window, width=event.width)

    def _can_scroll(self) -> bool:
        first, last = self.canvas.yview()
        return not (first <= 0.0 and last >= 1.0)

    def _on_wheel(self, event):
        if not self._can_scroll():
            return
        if getattr(event, "num", None) == 4:
            steps = -1
        elif getattr(event, "num", None) == 5:
            steps = 1
        elif abs(event.delta) >= 120:                     # Windows: multiples of 120
            steps = -int(event.delta / 120)
        else:                                             # macOS: small signed deltas
            steps = -1 if event.delta > 0 else 1 if event.delta < 0 else 0
        if steps:
            self.canvas.yview_scroll(steps, "units")

    def _on_touchpad(self, event):
        # Tk 9 packs the horizontal and vertical pixel deltas into one integer:
        # high 16 bits = x, low 16 bits = y, both signed.
        if not self._can_scroll():
            return
        dy = event.delta & 0xFFFF
        if dy >= 0x8000:
            dy -= 0x10000
        self._touchpad_rest += -dy / self.PIXELS_PER_UNIT
        steps = int(self._touchpad_rest)
        if steps:
            self._touchpad_rest -= steps
            self.canvas.yview_scroll(steps, "units")

    def to_top(self):
        self.canvas.yview_moveto(0.0)


_WHEEL_SEQUENCES = ("<MouseWheel>", "<Button-4>", "<Button-5>", "<TouchpadScroll>")


def route_wheel_events(root: tk.Misc) -> None:
    """Send every wheel / trackpad scroll to the ScrollFrame under the pointer.

    Binding <Enter>/<Leave> per pane does not work: Tk fires <Leave> on a pane
    as soon as the pointer moves onto one of its child widgets. Instead one
    application-wide binding looks up the widget under the pointer and walks up
    to its ScrollFrame.

    It also removes the combobox's own wheel binding, which would otherwise
    silently change a GRADE while the student scrolls the form past it.
    """
    for sequence in _WHEEL_SEQUENCES:
        try:
            root.unbind_class("TCombobox", sequence)
        except tk.TclError:
            pass

    def target(event) -> ScrollFrame | None:
        try:
            widget = root.winfo_containing(event.x_root, event.y_root)
        except (KeyError, tk.TclError):   # pointer over a popdown list
            return None
        while widget is not None and not isinstance(widget, ScrollFrame):
            widget = getattr(widget, "master", None)
        return widget

    def on_wheel(event):
        pane = target(event)
        if pane is not None:
            pane._on_wheel(event)

    def on_touchpad(event):
        pane = target(event)
        if pane is not None:
            pane._on_touchpad(event)

    for sequence in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
        root.bind_all(sequence, on_wheel)
    try:
        root.bind_all("<TouchpadScroll>", on_touchpad)   # Tk 9 trackpads
    except tk.TclError:
        pass                                              # Tk 8.6 has no such event


def wrapping_label(parent, text="", **kwargs) -> ttk.Label:
    """A label whose text re-wraps to the width it is given."""
    label = ttk.Label(parent, text=text, justify="left", **kwargs)
    label.bind("<Configure>", lambda e: label.configure(wraplength=max(e.width - 4, 80)))
    return label


# --------------------------------------------------------------------------- #
# Part IV: one skill group
# --------------------------------------------------------------------------- #
class SkillGroup:
    """Items 10, 11 or 12: listed activities plus Others / None / Prefer not."""

    def __init__(self, parent, group: str):
        self.group = group
        self.skills = cfg.SKILL_GROUPS[group]
        self.frame = ttk.LabelFrame(parent, text=cfg.SKILL_GROUP_QUESTIONS[group], padding=(10, 6))

        self.ticks = [tk.BooleanVar() for _ in self.skills]
        self.boxes = []
        for skill, var in zip(self.skills, self.ticks):
            box = ttk.Checkbutton(self.frame, text=skill.prompt, variable=var)
            box.pack(anchor="w", pady=1)
            self.boxes.append(box)

        other_row = ttk.Frame(self.frame)
        other_row.pack(anchor="w", fill="x", pady=(2, 1))
        self.other = tk.BooleanVar()
        self.other_text = tk.StringVar()
        self.other_box = ttk.Checkbutton(other_row, text="Others:", variable=self.other,
                                         command=self._sync)
        self.other_box.pack(side="left")
        self.other_entry = ttk.Entry(other_row, textvariable=self.other_text, width=48)
        self.other_entry.pack(side="left", fill="x", expand=True, padx=(4, 0))

        self.none = tk.BooleanVar()
        self.prefer_not = tk.BooleanVar()
        self.none_box = ttk.Checkbutton(self.frame, text="None of the listed activities",
                                        variable=self.none, command=lambda: self._exclusive(self.none))
        self.prefer_box = ttk.Checkbutton(self.frame, text="Prefer not to answer",
                                          variable=self.prefer_not,
                                          command=lambda: self._exclusive(self.prefer_not))
        self.none_box.pack(anchor="w", pady=1)
        self.prefer_box.pack(anchor="w", pady=1)
        self._sync()

    def _exclusive(self, chosen: tk.BooleanVar):
        # "Do not combine either of those options with activity selections."
        if chosen.get():
            for var in self.ticks:
                var.set(False)
            self.other.set(False)
            (self.prefer_not if chosen is self.none else self.none).set(False)
        self._sync()

    def _sync(self):
        locked = self.none.get() or self.prefer_not.get()
        state = ["disabled"] if locked else ["!disabled"]
        for box in self.boxes + [self.other_box]:
            box.state(state)
        self.other_entry.state(["!disabled"] if (self.other.get() and not locked) else ["disabled"])

    def reset(self):
        for var in self.ticks + [self.other, self.none, self.prefer_not]:
            var.set(False)
        self.other_text.set("")
        self._sync()

    def answers(self) -> tuple[dict, str]:
        """{column: 1/0/None} for the listed activities, plus any Others text."""
        columns = [f"{self.group}_{s.key}" for s in self.skills]
        ticked = [var.get() for var in self.ticks]
        other_text = " ".join(self.other_text.get().split()) if self.other.get() else ""
        if self.other.get() and not other_text:
            raise FormError(f"{cfg.SKILL_GROUP_QUESTIONS[self.group]}: you ticked \"Others\" "
                            f"- please describe the activity, or untick it.")

        if self.prefer_not.get():
            return {c: None for c in columns}, ""
        if self.none.get():
            return {c: 0 for c in columns}, ""
        if not any(ticked) and not self.other.get():
            return {c: None for c in columns}, ""          # left blank = skipped
        return {c: int(t) for c, t in zip(columns, ticked)}, other_text


# --------------------------------------------------------------------------- #
# Part III: one activity row (Items 8-9)
# --------------------------------------------------------------------------- #
class ActivityRow:
    def __init__(self, parent, number: int, on_remove):
        self.frame = ttk.Frame(parent)
        self.title = tk.StringVar()
        self.codes = {code: tk.BooleanVar() for code in cfg.CERT_TYPE_CODES}

        self.number_label = ttk.Label(self.frame, text=f"{number}.", width=3)
        self.number_label.pack(side="left")
        ttk.Entry(self.frame, textvariable=self.title, width=36).pack(side="left", fill="x",
                                                                      expand=True, padx=(0, 8))
        for code, var in self.codes.items():
            ttk.Checkbutton(self.frame, text=code, variable=var).pack(side="left")
        ttk.Button(self.frame, text="Remove", width=7,
                   command=lambda: on_remove(self)).pack(side="left", padx=(8, 0))

    def renumber(self, number: int):
        self.number_label.configure(text=f"{number}.")

    def value(self) -> tuple[str, list[str]]:
        return (" ".join(self.title.get().split()),
                [code for code, var in self.codes.items() if var.get()])


# --------------------------------------------------------------------------- #
# The window
# --------------------------------------------------------------------------- #
class CareerApp(tk.Tk):
    def __init__(self, recommender, top_n: int = 3, explanation_style: str = "llm"):
        super().__init__()
        self.recommender = recommender
        self.top_n = top_n
        self.explanation_style = explanation_style
        self.last_record: dict | None = None
        self.last_report = None
        self.saved_as: str | None = None

        self.title("PSU Career Category Recommendation - Student Profile and Skills Questionnaire")
        self.geometry("1360x860")
        self.minsize(1080, 640)
        self._style()

        panes = ttk.PanedWindow(self, orient="horizontal")
        panes.pack(fill="both", expand=True)
        form_side = ttk.Frame(panes)
        result_side = ttk.Frame(panes)
        panes.add(form_side, weight=11)
        panes.add(result_side, weight=10)

        self._build_form(form_side)
        self._build_results(result_side)
        self.show_placeholder()
        route_wheel_events(self)

    # ------------------------------------------------------------ styling --
    def _style(self):
        style = ttk.Style(self)
        style.configure("Title.TLabel", font=("TkDefaultFont", 15, "bold"))
        style.configure("Section.TLabel", font=("TkDefaultFont", 13, "bold"), foreground=ACCENT)
        style.configure("Big.TLabel", font=("TkDefaultFont", 22, "bold"))
        style.configure("Role.TLabel", font=("TkDefaultFont", 13, "bold"))
        style.configure("Muted.TLabel", foreground=MUTED)
        style.configure("Item.TLabel", font=("TkDefaultFont", 12, "bold"))
        style.configure("Primary.TButton", font=("TkDefaultFont", 12, "bold"))

    # --------------------------------------------------------------- form --
    def _build_form(self, parent):
        header = ttk.Frame(parent, padding=(14, 10, 14, 0))
        header.pack(fill="x")
        ttk.Label(header, text="Student Profile and Skills Questionnaire",
                  style="Title.TLabel").pack(anchor="w")
        wrapping_label(header, style="Muted.TLabel", text=(
            "Answer as yourself. Nothing is saved unless you choose \"Save my answers for "
            "research use\" after you see your results.")).pack(anchor="w", fill="x")

        self.tabs = ttk.Notebook(parent)
        self.tabs.pack(fill="both", expand=True, padx=8, pady=8)
        profile = ScrollFrame(self.tabs)
        certs = ScrollFrame(self.tabs)
        skills = ScrollFrame(self.tabs)
        self.tabs.add(profile, text="Profile, Grades & GWA")
        self.tabs.add(certs, text="Certifications")
        self.tabs.add(skills, text="Skills")
        self.form_panes = (profile, certs, skills)

        self._build_profile(profile.body)
        self._build_certifications(certs.body)
        self._build_skills(skills.body)

        buttons = ttk.Frame(parent, padding=(10, 0, 10, 10))
        buttons.pack(fill="x")
        ttk.Button(buttons, text="Get my recommendation", style="Primary.TButton",
                   command=self.on_submit).pack(side="right")
        ttk.Button(buttons, text="New respondent (clear form)",
                   command=self.on_clear).pack(side="right", padx=(0, 8))
        ttk.Button(buttons, text="Next part >", command=self._next_tab).pack(side="left")

    def _next_tab(self):
        index = self.tabs.index(self.tabs.select())
        self.tabs.select((index + 1) % self.tabs.index("end"))

    # Part II ---------------------------------------------------------------
    def _build_profile(self, body):
        ttk.Label(body, text="What is your degree program?", style="Item.TLabel").pack(anchor="w")
        self.program = tk.StringVar()
        for key, label in PROGRAM_OPTIONS:
            ttk.Radiobutton(body, text=label, value=key, variable=self.program,
                            command=self._sync_grades).pack(anchor="w", padx=(12, 0))

        ttk.Separator(body).pack(fill="x", pady=10)
        ttk.Label(body, text="Separate permission for academic records",
                  style="Item.TLabel").pack(anchor="w")
        wrapping_label(body, text=ui.ITEM_6_TEXT).pack(anchor="w", fill="x", pady=(2, 4))
        self.authorized = tk.StringVar()
        ttk.Radiobutton(body, text="Yes, I authorize access to my academic record", value="yes",
                        variable=self.authorized, command=self._sync_grades).pack(anchor="w", padx=(12, 0))
        ttk.Radiobutton(body, text="No, I do not authorize access to my academic records.",
                        value="no", variable=self.authorized,
                        command=self._sync_grades).pack(anchor="w", padx=(12, 0))

        self.grade_hint = wrapping_label(body, style="Muted.TLabel")
        self.grade_hint.pack(anchor="w", fill="x", pady=(8, 4))

        # One table per program, built once; only the chosen one is shown.
        self.grade_vars: dict[str, tk.StringVar] = {}
        self.grade_tables: dict[str, ttk.Frame] = {}
        self.grade_boxes: list[ttk.Combobox] = []
        self.grade_holder = ttk.Frame(body)
        self.grade_holder.pack(fill="x")
        for program in cfg.PROGRAMS:
            table = ttk.Frame(self.grade_holder)
            ttk.Label(table, text="Course Title", style="Item.TLabel").grid(row=0, column=0, sticky="w")
            ttk.Label(table, text="Final grade or status", style="Item.TLabel").grid(
                row=0, column=1, sticky="w", padx=(12, 0))
            for row, course in enumerate(cfg.COURSES_BY_PROGRAM[program], start=1):
                var = tk.StringVar()
                var.trace_add("write", lambda *_: self._update_mean())
                self.grade_vars[course.column] = var
                ttk.Label(table, text=course.title).grid(row=row, column=0, sticky="w", pady=1)
                box = ttk.Combobox(table, textvariable=var, values=GRADE_CHOICES, width=8)
                box.grid(row=row, column=1, sticky="w", padx=(12, 0), pady=1)
                self.grade_boxes.append(box)
            table.columnconfigure(0, weight=1)
            self.grade_tables[program] = table

        gwa_row = ttk.Frame(body)
        gwa_row.pack(fill="x", pady=(8, 0))
        ttk.Label(gwa_row, text="General Weighted Average", style="Item.TLabel").pack(side="left")
        self.gwa = tk.StringVar()
        self.gwa_entry = ttk.Entry(gwa_row, textvariable=self.gwa, width=8)
        self.gwa_entry.pack(side="left", padx=(12, 6))
        self.mean_label = ttk.Label(gwa_row, style="Muted.TLabel")
        self.mean_label.pack(side="left")
        self._sync_grades()

    def _sync_grades(self):
        program, authorized = self.program.get(), self.authorized.get()
        for key, table in self.grade_tables.items():
            if key == program and authorized != "no":
                table.pack(fill="x")
            else:
                table.pack_forget()
        enabled = authorized == "yes"
        for box in self.grade_boxes:
            box.state(["!disabled"] if enabled else ["disabled"])
        self.gwa_entry.state(["!disabled"] if enabled else ["disabled"])

        if not program:
            hint = "Choose your degree program (Item 4) to see your course list."
        elif authorized == "no":
            hint = ("You chose not to authorize access to your academic records, so no grades "
                    "or GWA are recorded. Your result will rest on Parts III and IV, and the "
                    "model fills the academic part with the cohort's typical values.")
        elif authorized != "yes":
            hint = "Answer Item 6 to enter your grades."
        else:
            hint = ("1.00 is the highest mark, 3.00 passes, 5.00 is a failure. Leave a course "
                    "blank if you have not taken it or it has no final grade yet (e.g. INC). "
                    "Leave the GWA blank to use the mean of the grades you entered.")
        self.grade_hint.configure(text=hint)
        self._update_mean()

    def _entered_grades(self) -> list[float]:
        program = self.program.get()
        values = []
        for course in cfg.COURSES_BY_PROGRAM.get(program, ()):
            try:
                values.append(float(self.grade_vars[course.column].get()))
            except ValueError:
                continue
        return [v for v in values if cfg.GRADE_BEST <= v <= cfg.GRADE_WORST]

    def _update_mean(self):
        grades = self._entered_grades() if self.authorized.get() == "yes" else []
        self.mean_label.configure(
            text=f"mean of your grades: {np.mean(grades):.2f}" if grades else "")

    # Part III --------------------------------------------------------------
    def _build_certifications(self, body):
        ttk.Label(body, text="CERTIFICATIONS, SEMINARS, AND TRAINING",
                  style="Item.TLabel").pack(anchor="w")
        wrapping_label(body, text=ITEM_7_TEXT).pack(anchor="w", fill="x", pady=(6, 2))
        self.has_cert = tk.StringVar()
        for value, label in (("yes", "Yes"), ("no", "No"), ("prefer_not", "Prefer not to answer")):
            ttk.Radiobutton(body, text=label, value=value, variable=self.has_cert,
                            command=self._sync_activities).pack(anchor="w", padx=(12, 0))

        ttk.Separator(body).pack(fill="x", pady=10)
        ttk.Label(body, text="8-9. One row per activity: a general title and its type code(s)",
                  style="Item.TLabel").pack(anchor="w")
        codes = "; ".join(f"{code} = {cfg.CERTIFICATION_TYPES[key]}"
                          for code, key in cfg.CERT_TYPE_CODES.items())
        wrapping_label(body, style="Muted.TLabel", text=(
            f"Type codes: {codes}. Attendance alone is not a professional certification. Give "
            f"a general title only. Do not include your name, credential number, exact "
            f"attendance dates, account links, or other identifying details.")).pack(
            anchor="w", fill="x", pady=(2, 6))

        self.activity_holder = ttk.Frame(body)
        self.activity_holder.pack(fill="x")
        self.activities: list[ActivityRow] = []
        self.add_activity_button = ttk.Button(body, text="+ Add another activity",
                                              command=self._add_activity)
        self.add_activity_button.pack(anchor="w", pady=(6, 0))
        self.activity_note = wrapping_label(body, style="Muted.TLabel")
        self.activity_note.pack(anchor="w", fill="x", pady=(6, 0))
        self._add_activity()
        self._sync_activities()

    def _add_activity(self):
        row = ActivityRow(self.activity_holder, len(self.activities) + 1, self._remove_activity)
        row.frame.pack(fill="x", pady=2)
        self.activities.append(row)
        self._sync_activities()

    def _remove_activity(self, row: ActivityRow):
        row.frame.destroy()
        self.activities.remove(row)
        if not self.activities:
            self._add_activity()
        for number, remaining in enumerate(self.activities, start=1):
            remaining.renumber(number)

    def _sync_activities(self):
        enabled = self.has_cert.get() == "yes"
        state = ["!disabled"] if enabled else ["disabled"]
        for row in self.activities:
            for child in row.frame.winfo_children():
                if isinstance(child, (ttk.Entry, ttk.Checkbutton, ttk.Button)):
                    child.state(state)
        self.add_activity_button.state(state)
        self.activity_note.configure(text="" if enabled else
                                     "Answer \"Yes\" to Item 7 to list your activities.")

    # Part IV ---------------------------------------------------------------
    def _build_skills(self, body):
        ttk.Label(body, text="SKILLS", style="Item.TLabel").pack(anchor="w")
        wrapping_label(body, text=PART_IV_TEXT).pack(anchor="w", fill="x", pady=(2, 8))
        self.skill_groups = []
        for group in cfg.SKILL_GROUPS:
            widget = SkillGroup(body, group)
            widget.frame.pack(fill="x", pady=(0, 10))
            self.skill_groups.append(widget)

    # ------------------------------------------------------------ results --
    def _build_results(self, parent):
        ttk.Label(parent, text="Your results", style="Title.TLabel",
                  padding=(14, 10, 14, 0)).pack(anchor="w")
        self.results = ScrollFrame(parent)
        self.results.pack(fill="both", expand=True, padx=(0, 8), pady=(4, 0))

        footer = ttk.Frame(parent, padding=(14, 6, 14, 10))
        footer.pack(fill="x")
        self.save_button = ttk.Button(footer, text="Save my answers for research use...",
                                      command=self.on_save)
        self.save_button.pack(side="right")
        self.save_status = ttk.Label(footer, style="Muted.TLabel")
        self.save_status.pack(side="left")
        self._chart_canvas = None

    def _clear_results(self):
        if self._chart_canvas is not None:
            self._chart_canvas.get_tk_widget().destroy()
            self._chart_canvas = None
        for child in self.results.body.winfo_children():
            child.destroy()
        self.results.to_top()

    def show_placeholder(self):
        self._clear_results()
        wrapping_label(self.results.body, style="Muted.TLabel", text=(
            "Answer the questionnaire on the left, then press \"Get my recommendation\".\n\n"
            "You will see your work category, your degree alignment, the job categories "
            "that fit your profile "
            "and the SHAP explanation of why.")).pack(anchor="w", fill="x")
        self._sync_save_button()

    def _section(self, number: int, title: str):
        ttk.Separator(self.results.body).pack(fill="x", pady=(14, 8))
        ttk.Label(self.results.body, text=f"{number}. {title}",
                  style="Section.TLabel").pack(anchor="w")

    def show_report(self, report):
        self._clear_results()
        body = self.results.body

        # 1. WORK CATEGORY ------------------------------------------------
        ttk.Label(body, text="1. WORK CATEGORY", style="Section.TLabel").pack(anchor="w")
        ttk.Label(body, text=report.predicted_category.upper(),
                  style="Big.TLabel").pack(anchor="w", pady=(4, 0))
        ttk.Label(body, text=f"Model confidence {report.confidence:.1%}").pack(anchor="w")
        wrapping_label(body, text=cfg.WORK_CATEGORY_DESCRIPTIONS[report.predicted_category]).pack(
            anchor="w", fill="x", pady=(2, 0))
        ranked = sorted(report.category_probabilities.items(), key=lambda kv: kv[1], reverse=True)
        wrapping_label(body, style="Muted.TLabel", text="All categories: " + "   ".join(
            f"{c} {p:.1%}" for c, p in ranked)).pack(anchor="w", fill="x", pady=(2, 0))

        # 2. DEGREE ALIGNMENT ---------------------------------------------
        self._section(2, "DEGREE ALIGNMENT")
        alignment = report.degree_alignment
        ttk.Label(body, style="Role.TLabel", text=(
            f"{alignment.enrolled_program}  {alignment.own_program_percent:.1f}%")).pack(
            anchor="w", pady=(4, 0))
        ttk.Label(body, style="Muted.TLabel", text=(
            f"BSCS {alignment.bscs_percent:.1f}%   BSIT {alignment.bsit_percent:.1f}%   "
            f"Closer to: {alignment.stronger_program}")).pack(anchor="w")
        wrapping_label(body, text=alignment.verdict()).pack(anchor="w", fill="x", pady=(2, 0))

        # 3. JOB CATEGORY -------------------------------------------------
        self._section(3, "JOB CATEGORY")
        wrapping_label(body, style="Muted.TLabel",
                       text="Illustrative job roles that best fit your profile.").pack(
            anchor="w", fill="x")
        for rank, match in enumerate(report.track_matches, start=1):
            ttk.Label(body, text=f"{rank}. {match.name}  -  {match.match_percent:.1f}% match",
                      style="Role.TLabel").pack(anchor="w", pady=(8, 0))
            wrapping_label(body, text=match.track.description).pack(anchor="w", fill="x")
            ttk.Label(body, style="Muted.TLabel",
                      text=f"Work category: {match.work_category}").pack(anchor="w")

        # 4. SHAP ---------------------------------------------------------
        self._section(4, "SHAP - WHY THIS RESULT")
        explanation = report.explanation
        if explanation is None:
            wrapping_label(body, text=(
                "The SHAP explanation is unavailable: install the `shap` package "
                "(pip install shap) and run python main.py again.")).pack(anchor="w", fill="x")
        else:
            wrapping_label(body, style="Muted.TLabel", text=(
                f"Each bar is one of your answers. Green pushed the prediction toward "
                f"{explanation.predicted_category.upper()}, red pushed it away; longer bars "
                f"mattered more.")).pack(anchor="w", fill="x")
            self._draw_shap_chart(body, explanation)
            paragraphs = explanation.narrative(style=self.explanation_style)
            wrapping_label(body, text="\n\n".join(paragraphs)).pack(anchor="w", fill="x", pady=(6, 0))
            if explanation.llm_record is not None:
                wrapping_label(body, style="Muted.TLabel", text=explanation.llm_record["note"]).pack(
                    anchor="w", fill="x", pady=(4, 0))

        ttk.Separator(body).pack(fill="x", pady=(14, 6))
        wrapping_label(body, style="Muted.TLabel", text=(
            "This is guidance for a career conversation, not a placement decision, and it "
            "does not guarantee hiring outcomes.")).pack(anchor="w", fill="x")
        self._sync_save_button()

    def _draw_shap_chart(self, parent, explanation, top_n: int = 8):
        top = explanation.contributions.head(top_n).iloc[::-1]
        names = [textwrap.shorten(str(n), width=46, placeholder="...") for n in top["pretty_name"]]
        values = top["shap_value"].astype(float).to_numpy()

        figure = Figure(figsize=(6.4, 0.42 * len(top) + 1.2), dpi=100)
        ax = figure.add_subplot(111)
        bars = ax.barh(names, values, color=[POSITIVE if v > 0 else NEGATIVE for v in values],
                       height=0.66)
        ax.bar_label(bars, fmt="%+.3f", padding=3, fontsize=8)
        ax.axvline(0, color="#334155", lw=1)
        ax.tick_params(axis="y", labelsize=8)
        ax.tick_params(axis="x", labelsize=8)
        ax.set_xlabel("SHAP contribution (log-odds)", fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)
        spread = max(float(np.abs(values).max()) if len(values) else 0.0, 0.01)
        ax.set_xlim(min(values.min(), 0) - spread * 0.4, max(values.max(), 0) + spread * 0.4)
        figure.tight_layout()

        self._chart_canvas = FigureCanvasTkAgg(figure, master=parent)
        self._chart_canvas.draw()
        self._chart_canvas.get_tk_widget().pack(anchor="w", fill="x", pady=(6, 0))

    # ---------------------------------------------------- collect answers --
    def collect_record(self) -> dict:
        """The form -> the same answer record interactive.run_questionnaire builds."""
        program = self.program.get()
        if program not in cfg.PROGRAMS:
            raise FormError("Please choose your degree program.")
        authorized = self.authorized.get()
        if authorized not in ("yes", "no"):
            raise FormError("Please answer whether you authorize access to your "
                            "academic records.")

        record: dict = {"student_id": "YOU", "program": program,
                        "authorized_academic_records": int(authorized == "yes")}
        for course in cfg.ALL_COURSES:
            record[course.column] = None

        if authorized == "yes":
            bad = []
            for course in cfg.COURSES_BY_PROGRAM[program]:
                text = self.grade_vars[course.column].get().strip()
                if not text:
                    continue
                try:
                    grade = float(text)
                except ValueError:
                    bad.append(f"{course.title} ({text!r})")
                    continue
                if not (cfg.GRADE_BEST <= grade <= cfg.GRADE_WORST):
                    bad.append(f"{course.title} ({text})")
                    continue
                record[course.column] = grade
            if bad:
                raise FormError("These grades are not on the 1.00-5.00 scale:\n  - "
                                + "\n  - ".join(bad))

            text = self.gwa.get().strip()
            entered = [record[c.column] for c in cfg.COURSES_BY_PROGRAM[program]
                       if record[c.column] is not None]
            if text:
                try:
                    gwa = float(text)
                except ValueError:
                    raise FormError(f"General Weighted Average: {text!r} is not a number.") from None
                if not (cfg.GRADE_BEST <= gwa <= cfg.GRADE_WORST):
                    raise FormError("General Weighted Average must be between 1.00 and 5.00.")
                record["gwa"] = gwa
            else:
                # The dataset's GWA is the plain mean of the listed courses.
                record["gwa"] = round(float(np.mean(entered)), 4) if entered else None
        else:
            record["gwa"] = None

        # Part III
        for key in cfg.CERT_TYPE_KEYS:
            record[key] = 0
        for domain in cfg.CERT_DOMAINS:
            record[f"cert_{domain}"] = 0
        answer = self.has_cert.get()
        record["has_certification"] = {"yes": 1, "no": 0}.get(answer)  # blank / prefer not -> None
        if answer == "yes":
            titles = []
            for number, row in enumerate(self.activities, start=1):
                title, codes = row.value()
                if not title and not codes:
                    continue
                if not title:
                    raise FormError(f"Activity {number}: Please give a general title.")
                if not codes:
                    raise FormError(f"Activity {number} ({title}): tick at least one type code "
                                    f"({', '.join(cfg.CERT_TYPE_CODES)}).")
                titles.append(title)
                for code in codes:
                    record[f"cert_type_{cfg.CERT_TYPE_CODES[code]}"] = 1
            record["certification_names"] = "; ".join(titles)
            for domain in ui.recognise_cert_domains(" ; ".join(titles)):
                record[f"cert_{domain}"] = 1

        # Part IV
        for widget in self.skill_groups:
            values, other = widget.answers()
            record.update(values)
            if other:
                record[f"{widget.group}_other"] = other
        return record

    # ------------------------------------------------------------ actions --
    def on_submit(self):
        try:
            record = self.collect_record()
            frame = ui.record_to_frame(record)
        except (FormError, ValueError) as exc:
            messagebox.showwarning("Please check your answers", str(exc), parent=self)
            return

        self.configure(cursor="watch")
        self.update_idletasks()
        try:
            report = self.recommender.recommend(frame.iloc[0], top_n=self.top_n)
            if report.explanation is not None:
                # Write the narrative now, under the busy cursor: with 'llm'
                # this waits for the local model.
                report.explanation.narrative(style=self.explanation_style)
        except Exception as exc:  # shown to the user rather than lost in a console
            messagebox.showerror("Could not score this profile", str(exc), parent=self)
            return
        finally:
            self.configure(cursor="")

        self.last_record, self.last_report = record, report
        self.show_report(report)

    def on_save(self):
        if self.last_record is None or self.saved_as:
            return
        agreed = messagebox.askyesno(
            "Save your answers for research use?",
            "If you agree, the answers you gave (no name or student number) are added to "
            f"{cfg.display_path(cfg.NEW_ENTRIES_PATH)} and used, together with the "
            "survey dataset, the next time the model is trained.\n\n"
            "Choose No if you were only trying the system out, or answered for someone else, "
            "so the training data stays genuine.\n\n"
            "Do you voluntarily agree to allow the research use of your responses?",
            parent=self,
        )
        if not agreed:
            return
        try:
            self.saved_as = ui.save_entry(self.last_record, self.last_report)
        except Exception as exc:
            messagebox.showerror("Could not save", str(exc), parent=self)
            return
        self._sync_save_button()
        messagebox.showinfo(
            "Saved",
            f"Saved as {self.saved_as}. It is used from the next training run "
            f"(python main.py or python main.py train).",
            parent=self,
        )

    def _sync_save_button(self):
        if self.saved_as:
            self.save_button.state(["disabled"])
            self.save_status.configure(
                text=f"Saved as {self.saved_as}. Press \"New respondent\" for the next person.")
        elif self.last_report is None:
            self.save_button.state(["disabled"])
            self.save_status.configure(text="")
        else:
            self.save_button.state(["!disabled"])
            self.save_status.configure(text="Not saved.")

    def on_clear(self):
        self.program.set("")
        self.authorized.set("")
        for var in self.grade_vars.values():
            var.set("")
        self.gwa.set("")
        self.has_cert.set("")
        for row in list(self.activities):
            row.frame.destroy()
        self.activities.clear()
        self._add_activity()
        for widget in self.skill_groups:
            widget.reset()
        self.last_record = self.last_report = None
        self.saved_as = None
        self._sync_grades()
        self._sync_activities()
        self.show_placeholder()
        self.tabs.select(0)
        for pane in self.form_panes:
            pane.to_top()


def run(app: CareerApp) -> None:
    """Bring an already-built window to the front and block until it is closed.

    Create exactly ONE Tk root per process and never destroy one before its
    event loop has run: on macOS Tk 9 a destroyed root's pending "show" idle
    task crashes the next mainloop (see cli.open_window).
    """
    app.lift()
    app.attributes("-topmost", True)
    app.after(300, lambda: app.attributes("-topmost", False))
    app.mainloop()


def launch(recommender, top_n: int = 3) -> None:
    """Build the window and run it until it is closed."""
    run(CareerApp(recommender, top_n=top_n))
