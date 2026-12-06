#!/usr/bin/env python3
"""
PSU Explainable Career Category Recommendation System - entry point.

    An Explainable Career Category Recommendation System for Computer Science
    and Information Technology Graduating Students using Ensemble and Baseline
    Classifiers

    Cajilo, M. J. M. | Donghil, Z. B. | Mahinay, J. V. | Sibayan, G. P. U.
    College of Sciences, Palawan State University

Quick start
-----------
    python main.py                    run the whole pipeline on the final
                                      dataset (data/final-model.csv), then
                                      open the questionnaire window
    python main.py ui                 the questionnaire window (opens after run-all)
    python main.py setup-llm          download the local LLM for explanations (once)
    python main.py predict            the same questionnaire in the terminal
    python main.py --help             list every command

Individual steps
----------------
    python main.py profile            descriptive statistics        (SOP 1)
    python main.py train              XGBoost vs LogReg vs ZeroR    (SOP 2)
    python main.py explain            SHAP feature importance       (SOP 4)
    python main.py recommend          one student's full report     (SOP 3)
    python main.py predict            interactive: your own profile
    python main.py batch              cohort-wide export
    python main.py ablation           test the feature engineering
    python main.py tune               hyperparameter search

Rebuilding the dataset from data/final-data.csv
-----------------------------------------------
    python scripts/clean_real_data.py       final-data.csv -> final-data-clean.csv
    python scripts/build_model_dataset.py   clean CSV -> data/final-model.csv
"""

import sys

from career_system.cli import main

if __name__ == "__main__":
    sys.exit(main())
