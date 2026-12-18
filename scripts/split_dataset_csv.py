"""Build stage-specific views of the reviewed OCR inventory. Run from the repo root."""

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "data_src"
ROLES = ("primary", "replay", "conditional", "eval", "hold", "index", "exclude")
STAGES = ("0", "1A", "1B", "1M", "1C", "2", "3", "4", "5", "unassigned")
MOZHI = "Mozhi Hindi"
IIIT = "IIIT INDIC HW WORDS Hindi"
IAM = "IAM Handwriting Database 3.0"
TASK_A = "ICDAR 2024 HWD Task A IHWWR-1.0"
TASK_B = "ICDAR 2024 HWD Task B PLHWTR-1.0"
NAYANA = "NayanaOCR Corpus 2025 hi"
DOHA = "DohaScript"
CROPS = (MOZHI, IIIT, IAM, TASK_A)
PRIMARY_USE = {
    MOZHI: "Printed Hindi word baseline and word component of the page pilot.",
    NAYANA: "Hindi full-page OCR in the Stage 1A page pilot only. Preserve the word baseline.",
    IIIT: "Train Hindi handwritten word recognition.",
    TASK_A: "Use Hindi and English handwritten words and stitched lines.",
    TASK_B: "Use Hindi and English handwritten pages for transcript prediction.",
    IAM: "Train English handwritten line recognition.",
    "IndicDLP": "Planned layout-only supervision for Hindi and English pages.",
    "Sangraha Verified Hindi": "Planned Hindi text-only language modeling.",
}

# A dataset can recur in later stages, always with the same split assignments.
REUSE = {
    "0": [
        (
            "eval",
            (*CROPS, TASK_B, DOHA),
            "Base OCR dev baseline where converted. Keep test locked.",
        ),
        ("eval", (NAYANA,), "Measure the base model on the held-out Hindi page dev set."),
    ],
    "1A": [
        ("eval", (IIIT, IAM, DOHA), "Handwriting dev regression check only, if available."),
    ],
    "1B": [("replay", (MOZHI,), "Replay printed Hindi train words alongside handwriting.")],
    "1M": [
        ("replay", (*CROPS, TASK_B), "Replay Stage 1B train examples during multilingual training.")
    ],
    "1C": [("replay", (MOZHI, IIIT, IAM), "Replay train crops alongside private golden regions.")],
    "2": [
        ("replay", CROPS, "Retain Stage 1 crop reading with train examples."),
        ("conditional", (TASK_B,), "Hindi page free OCR after checking transcript order."),
        (
            "conditional",
            (NAYANA,),
            "Pilot layout training after checking region quality. Keep Stage 1A document splits.",
        ),
    ],
    "3": [("eval", CROPS, "Dev crop CER after the diagnostic adapter merge. No image training.")],
    "4": [("replay", CROPS, "Stage 1 train crop replay during joint OCR and translation.")],
    "5": [("eval", (MOZHI, IIIT), "Locked test word OCR at milestone only.")],
}


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def build():
    source = read(ROOT / "hindi_english_ocr_datasets_v4.csv")
    reviews = read(ROOT / "stage_map.csv")
    reviewed = {row["dataset"]: row for row in reviews}
    original = {row["dataset"]: row for row in source}
    if (
        len(original) != len(source)
        or len(reviewed) != len(reviews)
        or reviewed.keys() != original.keys()
    ):
        raise ValueError("Each inventory dataset needs exactly one matching stage review")

    views = {stage: {} for stage in STAGES}

    def add(stage, name, role, use):
        if name in views[stage] or role not in ROLES:
            raise ValueError(f"Invalid or duplicate assignment for {name} in {stage}")
        review = reviewed[name]
        views[stage][name] = {
            "stage": stage,
            "stage_role": role,
            "stage_use": use,
            "dataset": name,
            "v4_row": review["v4_row"],
            "review_role": review["role"],
            "decision": review["decision"],
            "evidence": review["evidence"],
            "checked_url": review["checked_url"],
            **original[name],
        }

    roles = {
        "priority": "primary",
        "recipe": "primary",
        "optional": "conditional",
        "pilot": "conditional",
        "review": "hold",
    }
    for number, row in enumerate(source, 2):
        name = row["dataset"]
        review = reviewed[name]
        if int(review["v4_row"]) != number or review["source_url"] != row["source_url"]:
            raise ValueError(f"Outdated review for {name} at inventory row {number}")
        stage = review["stage"] if review["stage"] != "none" else "unassigned"
        role = roles.get(review["role"], review["role"])
        if name == NAYANA and role == "conditional":
            role = "primary"
        use = PRIMARY_USE[name] if role == "primary" else review["decision"]
        add(stage, name, role, use)

    for stage, groups in REUSE.items():
        for role, names, use in groups:
            for name in names:
                add(stage, name, role, use)
    return views


def main():
    views = build()
    out = ROOT / "by_stage"
    out.mkdir(exist_ok=True)
    for stage, rows in views.items():
        path = out / f"stage_{stage}.csv"
        ordered = sorted(
            rows.values(), key=lambda row: (ROLES.index(row["stage_role"]), int(row["v4_row"]))
        )
        with path.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=ordered[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(ordered)
        if read(path) != ordered:
            raise ValueError(f"CSV round trip failed for {path}")
        print(path.name, len(rows))
    print(len(set().union(*views.values())), "unique inventory datasets")


if __name__ == "__main__":
    main()
