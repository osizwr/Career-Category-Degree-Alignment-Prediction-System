# PSU Explainable Career Category Recommendation System

Reference implementation for the thesis:

> **An Explainable Career Category Recommendation System for Computer Science and
> Information Technology Graduating Students using Ensemble and Baseline Classifiers**
> Cajilo, M. J. M. · Donghil, Z. B. · Mahinay, J. V. · Sibayan, G. P. U.
> College of Sciences, Palawan State University

It classifies active fourth-year BSCS/BSIT students into broad **work categories**
(Technical / Clerical / Supervisory / Managerial), computes their **percentage degree
alignment** to BSCS and BSIT, explains every prediction with **SHAP**, and maps students to
**career tracks and Palawan employers** for pre-internship guidance.

Every input it asks for comes from the **revised Student Profile and Skills
Questionnaire** (`data/archive/CS_Revised_Questionnaire.pdf`, `data/archive/IT_Revised_Questionnaire.pdf`):
the BSCS course list (23 courses) or the BSIT course list (25 courses) with GWA, the Part III
certification block (Items 7–9, with type codes C/S/W/T/B/O), and the three Part IV activity
checklists (8 technical, 7 hard, 6 soft). `career_system/config.py` mirrors that instrument
item for item.

It trains on the **final survey dataset**, `data/final-data.csv` (104 respondents: 42 BSCS,
62 BSIT), built into `data/final-model.csv` by the two scripts in `scripts/`.

---

## Quick start

```bash
# Python 3.11 or 3.12 recommended (3.13+ may lack xgboost/shap wheels)
python3.12 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# Once: the local LLM that writes the explanations (needs Ollama, see below)
python main.py setup-llm

python main.py                       # runs the entire pipeline
```

**Installing Ollama** (once, before `setup-llm`). Ollama runs the llama3.2 model on your
own computer, free and offline, so no student data is sent anywhere.

- **Windows / macOS:** download and run the installer from https://ollama.com/download.
  It starts automatically in the background (llama icon in the taskbar / menu bar).
- **macOS with Homebrew:** `brew install ollama`
- **Linux:** `curl -fsSL https://ollama.com/install.sh | sh`

Then `python main.py setup-llm` starts Ollama if needed, downloads the model (about 2 GB,
once) and checks it replies. It needs about 4 GB of free memory. If you skip this, or
Ollama is not running later, the system still works and uses the standard template
explanation, with a note saying so.

That single command profiles the final cohort, benchmarks all three classifiers, computes
SHAP explanations, prints a full student report, exports the whole cohort, and then **opens
the questionnaire window** (below). Everything lands in `outputs/`.

### The questionnaire window

When training finishes, `python main.py` opens a desktop window (Tkinter, pure Python). Open
it on its own, using the model the last run saved, with:

```bash
python main.py ui
```

**Left: the revised questionnaire**, in three tabs:

* **Part II:** Item 4 (BSCS / BSIT), Item 6 (permission for academic records), and that
  program's course grades and GWA. GWA defaults to the mean of the grades you entered.
* **Part III:** Item 7, then one row per activity with its C/S/W/T/B/O type codes.
* **Part IV:** Items 10–12, each with "Others", "None of the listed activities" and "Prefer
  not to answer".

**Right: exactly four results:**

1. **Work category:** the predicted category and the model's confidence.
2. **Job category:** the illustrative job roles that best fit the profile.
3. **SHAP:** a bar chart of the answers that pushed the prediction toward (green) or away
   from (red) that category, plus the same explanation in sentences.

"Save my answers for research use" asks for consent and saves the current respondent once
(see below). "New respondent" clears the form for the next person.

Tkinter ships with Python on Windows and with the python.org installer. Homebrew's Python
needs `brew install python-tk@3.12`. Without a display (for example over SSH),
`python main.py` falls back to the terminal questionnaire.

### Rebuilding the dataset

`python main.py` reads `data/final-model.csv`. If it is missing, or `data/final-data.csv`
changes, rebuild it:

```bash
python scripts/clean_real_data.py        # final-data.csv       -> data/final-data-clean.csv
python scripts/build_model_dataset.py    # final-data-clean.csv -> data/final-model.csv
```

The first script prints every repair and flag (for example the one grade entered as
`0.175`, read as 1.75). The second derives `work_category` with the Chapter IV rubric and
writes the per-student worksheet `data/final-model-rubric.csv`.

The 70/30 split is fixed in two files, built from `data/final-model.csv` plus the saved
entries in `data/new-entered-data.csv`:

```bash
python scripts/split_dataset.py          # -> data/training-data.csv + data/testing-data.csv
```

While both files exist, every modelling command reads them instead of `final-model.csv`,
and `train`, `tune` and `ablation` use them as the training and test sets. Entries saved
after the last split go to training only; re-run the script (also after any edit to
`final-model.csv`) to fold them into a fresh 70/30 split. Delete both files to go back
to a random split on every run.

### Individual steps

| Command | What it does | Thesis objective |
|---|---|---|
| `python main.py profile` | Descriptive statistics of the cohort | SOP 1 / Obj. 1 |
| `python main.py train` | XGBoost vs Logistic Regression vs ZeroR | SOP 2 / Obj. 2 |
| `python main.py recommend` | One student's full recommendation report | SOP 3 / Obj. 3 |
| `python main.py ui` | **The questionnaire window: work category, job category, SHAP** | Obj. 3 / 5 demo |
| `python main.py predict` | The same questionnaire in the terminal, with the full text report | Obj. 3 / 5 demo |
| `python main.py explain` | SHAP global feature importance | SOP 4 / Obj. 4 |
| `python main.py batch` | Cohort-wide recommendation export | Obj. 5 input |
| `python main.py ablation` | Does the feature engineering actually help? | — |
| `python main.py tune` | Randomised hyperparameter search | — |

Useful flags: `--data your.csv`, `--seed 42`, `--feature-set core`,
`--no-smote`, `--student-id R001`. Add `--help` to any command.

### Testing your own profile

The terminal version of the questionnaire is useful without a display, or when you want the
full text report (degree alignment, RIASEC, skill gaps and the rubric comparison) that the
window deliberately leaves out:

```bash
python main.py predict                              # answer the form now
python main.py predict --save-answers me.json       # keep your answers
python main.py predict --answers me.json            # replay them later
```

It follows the revised form in order: Item 4 (BSCS or BSIT), Item 6 (the separate permission
for academic records; on "Yes" only that program's course list, then GWA, which defaults to
the mean of the grades you entered; on "No" no grades or GWA at all, and the explanation
says so instead of quoting the cohort average as yours), Part III
(Item 7 Yes / No / Prefer not to answer, then one row per activity with its type code), and
Part IV (each list with "Others", "None of the listed activities" and "Prefer not to
answer"; leaving a group blank counts as skipping it). You get back the
predicted work category with the model's confidence, the illustrative job roles inside it,
your BSCS/BSIT alignment, your Holland code, the SHAP explanation of what drove the
prediction written out in sentences, your skill gaps and the matching Palawan employers — plus the Chapter IV
labelling rubric scored on the same answers, so you can see where the model and the rubric
agree.

### Your answers can become training data

After the results are shown (in the window, via "Save my answers for research use"; in the
terminal, by a final question), you are asked whether you agree to research use of your
responses (the form's Item 2). Only on **Yes** is the answer appended to
`data/new-entered-data.csv`, as one row with:

* every model column, in the same schema as `data/final-model.csv`;
* `student_id` U001, U002, … (never clashing with the survey's R001–R104);
* `work_category` from the **same Chapter IV rubric** that labels the survey data. It is
  never the model's own prediction, which would teach the model its own guesses;
* audit columns: `entered_at`, `authorized_academic_records`, `certification_names`, the
  "Others" text, and `model_prediction` / `model_confidence` at the time.

Every later training run on the default dataset (`python main.py`, `train`, `explain`,
`recommend`, `batch`, `ablation`, `tune`) uses `final-model.csv` **plus** these entries, and
says how many it added. A run with `--data some-other.csv` uses that file alone, and the
SOP 1 profile describes the survey respondents only. A new entry affects predictions only
after the next training run, since `predict` uses the model saved by the last one.

Answer **No** when you are only trying the system out or answering for someone else, so the
training data stays genuine. Replaying answers with `--answers` never saves them again. To
remove an entry, delete its row from the CSV. The file is git-ignored because it holds
personal data (RA 10173).

---

## What the system actually produces

```
outputs/
├── tables/     holdout_metrics.csv, cv_metrics.csv, confusion matrices,
│               classification reports, descriptive profiles, SHAP importances,
│               ablation results, cohort_recommendations.csv
├── figures/    model_comparison.png, confusion matrices, CV stability box plot,
│               SHAP beeswarms + global + per-student explanations,
│               skill profile, competency radar, GWA distributions
├── models/     fitted pipelines (.joblib) + the label encoder
└── reports/    per-student recommendation reports (.txt and .json),
                shap_global_explanation.txt
```

Results on the final dataset (`python main.py`, seed 42), hold-out set of 31 students:

| Model | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) | Gain over ZeroR |
|---|---|---|---|---|---|
| ZeroR | 0.3548 | 0.1183 | 0.3333 | 0.1746 | — |
| **Logistic Regression** | **0.9032** | **0.9117** | **0.9024** | **0.9019** | **+54.84 pp** |
| XGBoost | 0.7419 | 0.7778 | 0.7374 | 0.7379 | +38.71 pp |

Read these with three caveats:

* **The labels are computed, not observed.** `work_category` comes from the Chapter IV
  rubric applied to the same grades, certificates and skills the models read, so accuracy
  measures how well each model recovers that formula. A linear model recovering a weighted
  average is exactly what you would expect.
* **The rubric produces only one Managerial student (R016).** A category that small cannot
  be split or cross-validated, so it is left out of training and evaluation (the CLI says so
  every run) and the model predicts Technical, Clerical or Supervisory only. Training uses
  the other 103 students. See `config.MIN_CLASS_MEMBERS`.
* **McNemar cannot separate the two models** (p = 0.06, 5 discordant cases in 31), so do not
  claim a winner from this table.

Many grades in the source spreadsheet are simulated, according to the spreadsheet's own
notes: whole BSCS course columns that were not collected, and re-filled BSIT cells. The
highlighted cells are listed per student in the `highlighted_cells` column of
`data/final-data.csv`. Say so in Chapter III.

---

## The explanation is prose, not a table of numbers

SHAP produces one signed contribution per feature per class, and those contributions sum
exactly to the model's margin. `explain.narrate_student` turns that output into sentences,
and `explain.narrate_global` does the same for the cohort:

```
SHAP starts from the cohort base rate for TECHNICAL (+0.184 log-odds) and then
adds one contribution for every feature: for DEMO-BSIT the 37 supporting features
are worth +4.741 and the 25 opposing ones -1.487, a net +3.254 that leaves
TECHNICAL first at 98.5% confidence, ahead of MANAGERIAL at 0.6%.

The strongest single reason is Networking (Technical skill): you ticked it, which
raised the log-odds of TECHNICAL by 0.768 -- 16% of all the evidence in its favour.

Pulling the other way, Computing Foundations (Grades) (you averaged 81.2 grade
points, about 1.75 on the 1.00-5.00 scale) cost 0.291 ... the 25 opposing features
remove 1.487 in total, not enough to displace the 4.741 in favour.

What most separates TECHNICAL from MANAGERIAL is Networking (Technical skill): the
same answer is worth 1.015 more log-odds to TECHNICAL than to MANAGERIAL, which is
where the gap between the two categories mainly comes from.
```

Nothing in those sentences is written by hand. The noun phrases come from `config.py`
(so the wording matches the item the student answered), the numbers are the SHAP values,
and the final sentence quotes the additivity check — base value + every contribution =
the model's raw margin — so a panelist can verify the explanation accounts for the whole
prediction. Change one grade and every clause changes with it.

The signed table is still there for the appendix: `shap_explanation` in the JSON report,
`outputs/tables/shap_feature_importance.csv`, and the per-student bar chart.

### SHAP first, then a local LLM writes the paragraphs

The default explanation style (`--explanation-style llm` on `recommend`, `predict`, `ui`
and plain `python main.py`) keeps the order
**XGBoost → SHAP → LLM**. The LLM never sees the raw answers and never changes the
prediction. It gets a short list of facts read off the SHAP values (category,
confidence, the top drivers and their share of the evidence) and only rewrites them
as paragraphs. That makes it a narrator of the SHAP explanation, not a replacement
for it.

It runs on [Ollama](https://ollama.com) on your own computer, so no student data
leaves the machine:

```bash
brew install ollama          # or the installer from ollama.com
ollama serve                 # leave running in another terminal
ollama pull llama3.2         # once, about 2 GB
python main.py               # or: python main.py recommend
```

Use `--explanation-style human` for the template text without the LLM.

Every number in the LLM's text must appear in the SHAP facts; if one does not, the
model gets one retry, then the standard narrative is used instead and the report
says so. The facts sent and the text returned are both saved under
`shap_narrative_llm` in the JSON report. Set `OLLAMA_MODEL` to try another model.

---

## How it maps to your chapters

### Chapter III — the theories are code, not prose

| Theory | Where it lives | What it actually computes |
|---|---|---|
| **Expectancy-Value Theory** | `features.add_evt_features` | `Motivation(S) = E × V`, with E from GWA + domain grades and V from ticked skills, certification domains and credential types |
| **Holland's RIASEC** | `config.RIASEC_MAP`, `features.add_riasec_features` | Six vocational archetype scores + a three-letter Holland code per student |
| **Ensemble Learning** | `models._boosting_estimator` | Regularised gradient-boosted trees |
| **XGBoost** | `models._boosting_estimator` | The Ω regularisation terms (`reg_lambda`, `reg_alpha`, `gamma`) from the objective function |
| **ZeroR** | `models.ZeroRClassifier` | The null-accuracy-floor formula, implemented literally |
| **SHAP** | `explain.py` | Global + per-student attributions in log-odds space, narrated as sentences by `narrate_student` / `narrate_global` |
| **SMOTE** | `models.AdaptiveSMOTE` | Synthetic minority samples, generated **inside** each CV fold |
| **Stratified K-Fold** | `benchmark.run_benchmark` | k=5, class proportions preserved per fold |
| **Information Overload** | `alignment.score_career_tracks` | Reduces 16 career tracks to a ranked top 3 |
| **Chapter IV rubric** | `labelling.py` | 30% core courses, 20% GWA, 25% certifications, 25% skills; highest composite wins |

### Chapter IV — the methodology settings

70-30 stratified split, Stratified 5-Fold CV, `random_state=42`, median imputation,
`StandardScaler`, `LabelEncoder`, SMOTE, Accuracy/Precision/Recall/F1. All in
`config.py` so you can change them in one place.

---

## Three things you will be asked about at the defense

### 1. "Where do the labels come from?"

They come from the Chapter IV rubric.

**The Chapter IV rubric** is implemented in `career_system/labelling.py`: core course
performance 30%, GWA 20%, certifications 25%, self-reported skills 25%, highest composite
wins. `scripts/build_model_dataset.py` applies it and writes a per-student worksheet
(`data/final-model-rubric.csv`) showing every component, so you can answer "why was this
student labelled Supervisory?" with arithmetic. On the final dataset it gives Technical 37,
Clerical 35, Supervisory 31 and Managerial 1: Managerial has almost no evidence to win on,
because only 12 of 104 respondents hold any credential and no course on the revised form
measures leadership.

**Reported accuracy is therefore optimistic.** The rubric scores a
student on exactly the variables the classifier uses as predictors, so the label is a
deterministic function of the features and the model is re-learning a formula this repository
already contains. Say this plainly in Chapter V rather than letting a panelist find it.

**The fix is in your own methodology.** Chapter IV already specifies two researchers coding
each profile independently with an adviser adjudicating. Those manual labels — or OJT
placement records, or a graduate tracer study — are what make an accuracy figure mean
something. `build_model_dataset.py` prints how many students sit within 2.0 rubric points of
a second category; start the manual coding with those.

### 2. "Why is SMOTE inside the pipeline?"

Because doing it any other way inflates your results. If you SMOTE or scale *before*
splitting, synthetic points built from test-set neighbours leak into training, and accuracy
can jump 5–15 points for free. Putting both steps inside an `imblearn.Pipeline` means
`cross_validate` refits them on each training fold only.

**ZeroR deliberately gets no SMOTE** — its entire purpose is to report what you would score by
always answering the genuine majority class.

### 3. "Is XGBoost actually better than Logistic Regression?"

Run `python main.py train` and read the McNemar section. On the final dataset Logistic
Regression leads XGBoost by 16 pp on the hold-out set, but the exact McNemar test returns
**p = 0.0625, not significant**: only 5 of the 31 test students were classified differently
by the two models. The system prints this and tells you to report it honestly.

This is a feature, not a failure. A thesis that says *"logistic regression led by 16 points
but with n = 31 in the test set the difference was not statistically significant"* is far
stronger than one that overclaims.

---

## The dataset schema

`data/final-model.csv` (and any CSV passed with `--data`) has these columns:

| Column | Type | Notes |
|---|---|---|
| `student_id` | string | anonymised code, never a name |
| `program` | `BSCS` or `BSIT` | |
| `gwa` | 1.00–5.00 | **1.00 is highest** |
| `grade_bscs_<course>` | 1.00–5.00 | one per `config.BSCS_COURSES`; blank for BSIT students |
| `grade_bsit_<course>` | 1.00–5.00 | one per `config.BSIT_COURSES`; blank for BSCS students |
| `has_certification` | 0 or 1, blank | Item 7; blank = prefer not to answer |
| `cert_type_<type>` | 0 or 1 | one per `config.CERTIFICATION_TYPES` (Item 9 codes C/S/W/T/B/O) |
| `cert_<domain>` | 0 or 1 | one per `config.CERTIFICATION_DOMAINS`, read from Item 8's free text |
| `tech_*`, `hard_*`, `soft_*` | 0 or 1, blank | **checkboxes, not ratings**: Part IV asks what you have performed; blank = group skipped |
| `work_category` | Technical / Clerical / Supervisory / Managerial | the label |

`tech_security_practices` is on the revised form but was not offered when
`data/final-data.csv` was collected, so it is blank for every respondent there. It only
carries information for people answering `python main.py predict`.

The two scripts under "Rebuilding the dataset" above produce this file from
`data/final-data.csv`.

**The two prospectuses are different, and that is handled.** A BSCS student has blanks in
every `grade_bsit_*` column and vice versa, so the per-course grades are never fed to the
model directly — a tree would just learn to read the degree program off the pattern of
blanks. Instead every course is tagged with one of nine shared **academic domains**
(`config.ACADEMIC_DOMAINS`) and the model sees `acad_<domain>`: the student's mean grade
points in that domain. Both course lists cover all nine, and `config.py` refuses to import if
one of them stops doing so. That rule is why there is no longer a "professional practice"
domain: the revised BSCS form dropped Social Issues and Professional Practice, so BSIT's
Social and Professional Issues is now reported but, like the CS/IT electives, feeds no domain.

`features.validate_raw_frame` checks every column, range and category up front, so a bad
export fails immediately with a specific message instead of producing quiet nonsense.

**Grades are on the Philippine 1.00–5.00 scale where lower is better.** The system converts
them to 0–100 "grade points" internally so that higher always means better — otherwise every
model and every SHAP plot reads backwards. If your registrar exports percentages, convert
first.

### Before you collect data, edit `config.py`

Everything you need to change is in that one file:

1. **`BSCS_COURSES` / `BSIT_COURSES`** — the two prospectuses as printed on the
   questionnaire, each course tagged with its academic domain
2. **`CERT_KEYWORDS`** — how Q8's free-text credential names are read into subject domains;
   add a pattern whenever a credential you care about goes unrecognised
3. **`WORK_CATEGORY_PROFILES`** — what evidence counts toward each work category in the
   Chapter IV labelling rubric
4. **`PALAWAN_EMPLOYERS`** — the entries are drawn from Chapter II and are **placeholders**;
   verify current internship capacity with OSAS / your OJT coordinator
5. **`CAREER_TRACKS`** — role definitions and their competency weights
6. **`DISCIPLINE_PROFILES`** — the BSCS vs BSIT weights behind the alignment percentage

### About cohort size

The final dataset has 104 students and the full feature set has 74 features, which is
overfitting territory. Run `python main.py ablation`, consider `--feature-set core`, and
report the small test set (31 students) honestly when discussing significance.

---

## Project layout

```
psu-career-alignment/
├── main.py                     entry point
├── requirements.txt
├── career_system/
│   ├── config.py               ← all domain knowledge you edit
│   ├── features.py             raw → engineered (domains, RIASEC, EVT, signals)
│   ├── labelling.py            the Chapter IV scoring rubric (30/20/25/25)
│   ├── models.py               ZeroR, LogReg, XGBoost + leak-free pipelines
│   ├── benchmark.py            split, CV, metrics, McNemar, figures
│   ├── explain.py              SHAP global + per-student, and the sentences for both
│   ├── narrate_llm.py          local LLM rewrites the SHAP facts as paragraphs
│   ├── alignment.py            degree alignment %, career match, employers
│   ├── profiling.py            descriptive statistics (SOP 1)
│   ├── recommender.py          the full per-student report
│   ├── interactive.py          the questionnaire in the terminal (+ saving answers)
│   ├── gui.py                  the questionnaire window (Tkinter): three results only
│   └── cli.py                  command line interface
├── data/
└── outputs/
```

### The competency-signal design

One idea keeps the system internally consistent. Eleven **competency signals** (0–100
composites of domain grades, certifications and ticked skills) are computed once, then
reused by four different consumers:

```
 BSCS courses (23)      BSIT courses (25)
          └──────────┬──────────┘
                     ▼
      9 shared academic domains (0–100 points)
                     │
      + certifications + ticked skills
                     │
                     ▼
        11 competency signals (0–100)
                     │
      ┌──────┬───────┴───────┬──────────────┐
      ▼      ▼               ▼              ▼
   RIASEC  career-track   BSCS / BSIT   Chapter IV
 archetypes  match %      alignment %     rubric
```

This is why every number the system shows a student can be traced back to a specific grade or
skill — which is the whole point of the explainable-AI framing.

---

## Ethics

The thesis commits to RA 10173 (Data Privacy Act of 2012). What the code does:

- `student_id` is the only identifier and is expected to be pre-anonymised
- no demographic variables (age, sex, address) are used as predictors — deliberately, since
  Chapter II criticises Huerte et al. (2025) for exactly that
- every report closes with a disclaimer that output is **guidance, not a placement decision**

What the code cannot do for you: obtaining informed consent, securing storage, and getting
clearance from the PSU ethics committee.

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `pip install` compiles from source forever | You are on Python 3.13+. Use 3.11 or 3.12. |
| `[!] xgboost is not installed` | The system falls back to `HistGradientBoostingClassifier`. `pip install xgboost` to match the thesis. |
| `[!] shap is not installed` | Falls back to permutation importance. `pip install shap`. |
| `Dataset is missing N required column(s)` | Compare your CSV against `data/final-model.csv`. Files built with the earlier form (`data/archive/real-cohort-model.csv`) no longer fit the schema. |
| `does not answer N item(s) of the revised questionnaire` | That answers file was saved with the earlier form. Answer again with `python main.py predict --save-answers ...`. |
| `has values outside the 1.00-5.00 grading scale` | Your export is in percentages — convert first. |
| SMOTE errors on a small real cohort | `AdaptiveSMOTE` already shrinks `k_neighbors` automatically and skips resampling if a class is too small to interpolate. |
