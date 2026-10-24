"""Engineering-limitation statements shown in the app and in every report.

Kept in one place so the interface and the reports always say the same thing.
"""

from __future__ import annotations

DISCLAIMER = (
    "These results are automated visual detections from a machine-learning model. "
    "They are not a certified engineering assessment and must be verified by a qualified engineer."
)

LIMITATIONS: list[tuple[str, str]] = [
    ("Visible damage only",
     "Predictions indicate visual patterns that resemble the trained damage categories. They can be wrong "
     "(false alarms such as lane markings, shadows or joints; missed faint cracks)."),
    ("Confidence is not certainty",
     "Confidence scores are model outputs, not calibrated probabilities. A high score does not guarantee "
     "that the prediction is correct."),
    ("No physical dimensions",
     "Box sizes are in image pixels. Without camera calibration or field measurement they do not give the "
     "real-world length, width, depth or area of damage."),
    ("No engineering severity",
     "Dataset labels are damage types, not verified severity ratings. This system does not rate severity."),
    ("No structural safety assessment",
     "A photograph alone cannot establish whether a road is structurally safe."),
    ("Road age unknown",
     "Construction age cannot be determined from a photograph. It is shown as 'Unknown' unless a verified "
     "record is entered."),
    ("Not validated on Pakistani roads",
     "The model was trained and tested on RDD2022 images from India, China and the United States. "
     "Performance on Pakistani roads has not been independently validated."),
    ("Preliminary decision support only",
     "Any maintenance suggestion is preliminary and requires a validated engineering process and "
     "qualified review."),
]


def limitations_markdown() -> str:
    lines = [f"**{DISCLAIMER}**", ""]
    lines += [f"- **{title}:** {text}" for title, text in LIMITATIONS]
    return "\n".join(lines)
