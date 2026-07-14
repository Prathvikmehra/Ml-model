"""
Stage 1 — Dataset Validation (Protocol v1.0, frozen)

Hard-fails (raises) rather than warns on any check that would silently
corrupt downstream features. Run this before touching Stage 2 (EDA).

Usage:
    python src/stage1_validate.py --f19 data/raw/F19 --s19 data/raw/S19
"""
import argparse
import sys
from pathlib import Path

import pandas as pd


REQUIRED_MAIN_COLS = {
    "SubjectID", "ToolInstances", "ServerTimestamp", "ServerTimezone",
    "CourseID", "AssignmentID", "ProblemID", "CodeStateID", "EventType",
    "Score", "Compile.Result", "CompileMessageType", "CompileMessageData",
    "EventID", "Order", "ParentEventID",
}

ALLOWED_EVENT_TYPES = {"Run.Program", "Compile", "Compile.Error"}


class ValidationError(Exception):
    pass


def load_semester(path: Path, label: str) -> dict:
    main_fp = path / "MainTable.csv"
    subject_fp = path / "LinkTables" / "Subject.csv"

    if not main_fp.exists():
        raise ValidationError(f"[{label}] MainTable.csv not found at {main_fp}")
    if not subject_fp.exists():
        raise ValidationError(f"[{label}] Subject.csv not found at {subject_fp}")

    main = pd.read_csv(main_fp)
    subject = pd.read_csv(subject_fp)
    return {"main": main, "subject": subject}


def check_schema(main: pd.DataFrame, label: str):
    cols = set(main.columns)
    missing = REQUIRED_MAIN_COLS - cols
    extra = cols - REQUIRED_MAIN_COLS
    if missing:
        raise ValidationError(f"[{label}] MainTable.csv missing required columns: {missing}")
    if extra:
        print(f"  [{label}] note: extra columns present beyond spec: {extra}")


def check_event_types(main: pd.DataFrame, label: str):
    seen = set(main["EventType"].dropna().unique())
    unexpected = seen - ALLOWED_EVENT_TYPES
    if unexpected:
        raise ValidationError(
            f"[{label}] Unexpected EventType values found: {unexpected}. "
            f"Feature engineering assumes only {ALLOWED_EVENT_TYPES}."
        )
    print(f"  [{label}] EventType counts:\n{main['EventType'].value_counts()}")


def check_duplicates(main: pd.DataFrame, label: str):
    dupes = main.duplicated(subset=["EventID"]).sum()
    if dupes:
        raise ValidationError(f"[{label}] {dupes} duplicate EventID rows found.")
    print(f"  [{label}] no duplicate EventIDs ({len(main)} rows)")


def check_missing(main: pd.DataFrame, label: str):
    null_pct = main.isnull().mean().sort_values(ascending=False)
    print(f"  [{label}] missingness by column:\n{null_pct[null_pct > 0]}")


def check_subject_coverage(main: pd.DataFrame, subject: pd.DataFrame, label: str):
    main_subjects = set(main["SubjectID"].unique())
    grade_subjects = set(subject["SubjectID"].unique())
    only_in_main = main_subjects - grade_subjects
    only_in_grades = grade_subjects - main_subjects
    print(f"  [{label}] subjects in events: {len(main_subjects)}, in grade table: {len(grade_subjects)}")
    if only_in_main:
        print(f"  [{label}] WARNING: {len(only_in_main)} subjects have events but no X-Grade "
              f"(will be unusable for classification/regression labels)")
    if only_in_grades:
        print(f"  [{label}] WARNING: {len(only_in_grades)} subjects have a grade but no events "
              f"(will be unusable for feature engineering)")


def check_cross_semester_ids(f19_main: pd.DataFrame, s19_main: pd.DataFrame):
    """
    Per CSEDM Data Challenge docs: F19 AssignmentID/ProblemID were remapped
    to match S19. This check verifies that claim against the actual files
    rather than trusting the documentation.
    """
    f19_problems = set(f19_main["ProblemID"].unique())
    s19_problems = set(s19_main["ProblemID"].unique())
    f19_assignments = set(f19_main["AssignmentID"].unique())
    s19_assignments = set(s19_main["AssignmentID"].unique())

    overlap_problems = f19_problems & s19_problems
    overlap_assignments = f19_assignments & s19_assignments

    print(f"  ProblemID overlap: {len(overlap_problems)} shared / "
          f"{len(f19_problems)} F19 / {len(s19_problems)} S19")
    print(f"  AssignmentID overlap: {len(overlap_assignments)} shared / "
          f"{len(f19_assignments)} F19 / {len(s19_assignments)} S19")

    if len(overlap_problems) == 0:
        raise ValidationError(
            "ZERO ProblemID overlap between F19 and S19. Cross-semester "
            "validation (Stage 9) is impossible until IDs are reconciled — "
            "features computed per-ProblemID won't correspond to the same "
            "actual problem across semesters."
        )
    if len(overlap_problems) < 0.8 * min(len(f19_problems), len(s19_problems)):
        print("  WARNING: overlap is well below expected ~50 shared problems. "
              "Do not proceed to feature engineering until this is explained — "
              "check for a renamed-ID mapping table from the CSEDM release notes.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--f19", type=Path, default=Path("data/raw/F19"))
    parser.add_argument("--s19", type=Path, default=Path("data/raw/S19"))
    parser.add_argument("--skip-s19", action="store_true",
                         help="Validate F19 only (use while S19 download is pending)")
    args = parser.parse_args()

    print("=" * 60)
    print("STAGE 1 — DATASET VALIDATION")
    print("=" * 60)

    print("\n[F19] Loading...")
    f19 = load_semester(args.f19, "F19")
    check_schema(f19["main"], "F19")
    check_event_types(f19["main"], "F19")
    check_duplicates(f19["main"], "F19")
    check_missing(f19["main"], "F19")
    check_subject_coverage(f19["main"], f19["subject"], "F19")

    if args.skip_s19:
        print("\n[S19] Skipped (--skip-s19). Cross-semester ID check NOT run. "
              "Do not proceed to Stage 9 until this is re-run with S19 present.")
        print("\nSTAGE 1 PARTIAL PASS (F19 only)")
        return

    print("\n[S19] Loading...")
    s19 = load_semester(args.s19, "S19")
    check_schema(s19["main"], "S19")
    check_event_types(s19["main"], "S19")
    check_duplicates(s19["main"], "S19")
    check_missing(s19["main"], "S19")
    check_subject_coverage(s19["main"], s19["subject"], "S19")

    print("\n[Cross-semester] Checking ID alignment...")
    check_cross_semester_ids(f19["main"], s19["main"])

    print("\nSTAGE 1 PASSED. Safe to proceed to Stage 2 (EDA).")


if __name__ == "__main__":
    try:
        main()
    except ValidationError as e:
        print(f"\nSTAGE 1 FAILED: {e}", file=sys.stderr)
        sys.exit(1)


