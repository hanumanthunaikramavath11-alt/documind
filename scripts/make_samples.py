"""Create original synthetic PDFs and their manually labeled QA dataset."""
from pathlib import Path
import json
import pymupdf

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = {
    "Aurora_Handbook.pdf": [
        ("Aurora A2 | Product handbook", [
            "The Aurora A2 battery capacity is 4500 mAh.",
            "The Aurora A2 operating time is 18 hours per charge.",
            "The device can be charged with a USB-C cable.",
            "It weighs 190 grams and includes a two-year hardware warranty.",
        ]),
        ("Aurora A2 | Connectivity", [
            "Aurora A2 uses Bluetooth 5.3 and supports the Nimbus mobile app.",
            "The water resistance rating is IP67.",
            "The operating temperature range is 0 to 40 degrees Celsius.",
            "The internal storage capacity is 64 GB.",
        ]),
        ("Aurora A2 | Service policy", [
            "The Aurora A2 return period is 30 calendar days from purchase.",
            "For a warranty claim, customers must provide the original receipt.",
            "Screen damage from accidental drops is excluded from coverage.",
        ]),
    ],
    "Boreal_Handbook.pdf": [
        ("Boreal B4 | Product handbook", [
            "The Boreal B4 battery capacity is 5200 mAh.",
            "The Boreal B4 operating time is 24 hours per charge.",
            "The device is compatible with USB-C charging.",
            "It weighs 215 grams and includes a one-year hardware warranty.",
        ]),
        ("Boreal B4 | Connectivity", [
            "Boreal B4 uses Bluetooth 5.2 and supports the Glacier mobile app.",
            "The water resistance rating is IP68.",
            "The operating temperature range is -10 to 45 degrees Celsius.",
            "The internal storage capacity is 128 GB.",
        ]),
        ("Boreal B4 | Service policy", [
            "The Boreal B4 return period is 14 calendar days from purchase.",
            "For a warranty claim, customers must provide the serial number and receipt.",
            "Damage from unauthorized modifications is excluded from coverage.",
        ]),
    ],
    "Nimbus_Operations.pdf": [
        ("Nimbus | Operations manual", [
            "The Nimbus platform uses AES-256 encryption for stored documents.",
            "Audit logs are retained for 90 days.",
            "Administrator accounts require two-factor authentication.",
            "The support queue responds to urgent incidents within 2 hours.",
        ]),
        ("Nimbus | Backup policy", [
            "The backup process runs every 6 hours.",
            "Backup snapshots are stored for 30 days.",
            "The recovery time objective is 4 hours.",
            "The recovery point objective is 1 hour.",
        ]),
        ("Nimbus | Access policy", [
            "The maximum session duration is 12 hours.",
            "Password resets require an email confirmation.",
            "Contractor access expires automatically after 7 days.",
        ]),
    ],
    "Atlas_Research.pdf": [
        ("Atlas | Research trial", [
            "The Atlas research trial recruited 120 adult volunteers.",
            "The trial duration was 8 weeks.",
            "Participants completed a weekly survey.",
            "The trial was conducted at three research sites.",
        ]),
        ("Atlas | Results", [
            "The Atlas trial completion rate was 92 percent.",
            "The median survey response time was 6 minutes.",
            "The trial recorded 110 completed participants.",
        ]),
        ("Atlas | Data storage", [
            "The Atlas research data retention period is 180 days.",
            "Anonymized survey data is stored in an encrypted repository.",
            "Only the research lead can approve exports.",
        ]),
    ],
}

# Each case: q, target document/page pairs, required answer strings, optional scope/history.
CASES = [
    ("q01", "What is the Aurora A2 battery capacity?", [["Aurora_Handbook.pdf", 1]], ["4500 mAh"]),
    ("q02", "What is the Boreal B4 battery capacity?", [["Boreal_Handbook.pdf", 1]], ["5200 mAh"]),
    ("q03", "What is the Aurora A2 return period?", [["Aurora_Handbook.pdf", 3]], ["30 calendar days"]),
    ("q04", "Which water resistance rating does Boreal B4 have?", [["Boreal_Handbook.pdf", 2]], ["IP68"]),
    ("q05", "How long are Nimbus audit logs retained?", [["Nimbus_Operations.pdf", 1]], ["90 days"]),
    ("q06", "What is the Nimbus recovery time objective?", [["Nimbus_Operations.pdf", 2]], ["4 hours"]),
    ("q07", "What is the Nimbus recovery point objective?", [["Nimbus_Operations.pdf", 2]], ["1 hour"]),
    ("q08", "How frequently does the backup process run?", [["Nimbus_Operations.pdf", 2]], ["6 hours"]),
    ("q09", "How many adult volunteers did the Atlas trial recruit?", [["Atlas_Research.pdf", 1]], ["120"]),
    ("q10", "What was the Atlas trial completion rate?", [["Atlas_Research.pdf", 2]], ["92 percent"]),
    ("q11", "What is the Atlas research data retention period?", [["Atlas_Research.pdf", 3]], ["180 days"]),
    ("q12", "What is the Aurora internal storage capacity?", [["Aurora_Handbook.pdf", 2]], ["64 GB"]),
    ("q13", "Compare operating time per charge.", [["Aurora_Handbook.pdf", 1], ["Boreal_Handbook.pdf", 1]], ["18 hours", "24 hours"]),
    ("q14", "Compare the return period.", [["Aurora_Handbook.pdf", 3], ["Boreal_Handbook.pdf", 3]], ["30 calendar days", "14 calendar days"]),
    ("q15", "What is its battery capacity?", [["Boreal_Handbook.pdf", 1]], ["5200 mAh"]),
    ("q16", "What is the population of Argentina?", [], []),
    ("q17", "Who won the 2030 interplanetary chess championship?", [], []),
    ("q18", "What is the exact purchase price of the Aurora A2?", [], []),
    ("q19", "What cloud region hosts the Nimbus disaster recovery servers?", [], []),
    ("q20", "What is Boreal B4's warranty duration?", [["Boreal_Handbook.pdf", 1]], ["one-year"]),
]


def main():
    out = ROOT / "sample_data"
    out.mkdir(exist_ok=True)
    for name, pages in SAMPLES.items():
        doc = pymupdf.open()
        doc.set_metadata({"title": name.replace("_", " ").removesuffix(".pdf"),
                          "author": "DocuMind synthetic benchmark"})
        for title, lines in pages:
            p = doc.new_page()
            p.insert_text((55, 65), title, fontsize=19, color=(0.10, .17, .32))
            p.draw_line((55, 80), (540, 80), color=(.25, .35, .65), width=1.4)
            y = 115
            for line in lines:
                # Multiline wrapping with a wide textbox.
                p.insert_textbox(pymupdf.Rect(55, y, 540, y + 55), line, fontsize=12,
                                 color=(.12, .16, .22))
                y += 54
        doc.save(out / name, garbage=4, deflate=True)
        doc.close()
    cases = []
    for qid, question, pages, expected in CASES:
        case = {"id": qid, "question": question, "gold_pages": pages, "expected": expected,
                "refuse": not pages, "compare": qid in {"q13", "q14"}}
        if case["compare"]:
            case["documents"] = ["Aurora_Handbook.pdf", "Boreal_Handbook.pdf"]
        if qid == "q15":
            case["history"] = ["What is the Boreal B4 operating time?"]
        if qid == "q20":
            case["documents"] = ["Boreal_Handbook.pdf"]
        cases.append(case)
    (ROOT / "evaluation" / "dataset.json").write_text(json.dumps(cases, indent=2) + "\n")
    print(f"Created {len(SAMPLES)} synthetic PDFs, {len(cases)} labeled questions")


if __name__ == "__main__":
    main()
