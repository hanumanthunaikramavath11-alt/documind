"""Create the original synthetic DocuMind holdout v1. Requires PyMuPDF."""
from pathlib import Path
import hashlib
import json
import pymupdf

ROOT = Path(__file__).resolve().parent
PDFS = ROOT / "pdfs"
# Each entry specifies title, 3 pages (heading, paragraphs, optional table), and scan flag.
D = {}
def doc(name, title, pages, scanned=False):
    D[name + ".pdf"] = (title, pages, scanned)

doc("Cedar_ML_Study", "Cedar | Energy forecasting experiment", [
    ("Experimental design", [
        "The Cedar study used 12,400 hourly observations from a simulated building network. The target was next-hour electricity demand.",
        "The chronological training, validation and test split was 70%, 15% and 15%, respectively. The split was performed before fitting the scaler.",
        "Feature normalization used training-set statistics only. The random seed for model initialization was 37. Missing readings were marked separately rather than interpreted as zero.",
        "The comparison baseline predicted the demand recorded one hour earlier. All reported test scores refer to the final, untouched split."
    ]),
    ("Results and ablations", [
        "The gradient-boosted model achieved a test MAE of 2.6 kWh. The persistence baseline had a test MAE of 4.1 kWh.",
        "The strongest feature in the ablation was outdoor temperature. Removing the calendar feature raised the MAE to 3.0 kWh.",
        "The boosted model required 18 seconds to train on the reference CPU. Test error is expressed in absolute energy units, not percentages.",
        "No measurements were collected during the building commissioning interval. Results are illustrative and do not transfer automatically to other sites."
    ]),
    ("Deployment and limitations", [
        "Forecasts were refreshed every 30 minutes. A separate alarm was displayed when the model input was more than 90 minutes old.",
        "The study used no occupancy camera or personal identifiers. Weather forecasts were treated as external inputs.",
        "The recommended monitoring metric was a rolling seven-day MAE. Quarterly retraining was proposed, but was not evaluated.",
        "The authors did not test transfer to another building or compare against a transformer model."
    ])
])

doc("Lumen_NLP_Notes", "Lumen | Language model laboratory notes", [
    ("Tokenization and representation", [
        "The laboratory uses a subword vocabulary of 16,000 tokens. A dedicated unknown symbol is reserved for unsupported input.",
        "All training sequences are truncated to 192 tokens. Padding is masked so that it does not contribute to the sequence loss.",
        "The embedding width in this exercise is 128 dimensions. The students compare the encoded sequence with a mean-pooled sentence vector.",
        "The notes apply to the classroom model only. They do not describe the configuration of a commercial language model."
    ]),
    ("Attention exercise", [
        "The classroom encoder has four attention heads. The feed-forward layer expands the hidden representation to 512 dimensions.",
        "Scaled dot-product attention divides the query-key dot product by the square root of the key dimension.",
        "The lab uses dropout of 0.15 during training and disables dropout during evaluation.",
        "Students visualize attention weights for short sentences, while recognizing that attention weights alone are not a proof of causal explanation."
    ]),
    ("Evaluation protocol", [
        "The named-entity tagging exercise reports micro-averaged F1 on the test set. The validation set is used to select the stopping epoch.",
        "For sentence retrieval, relevant pairs are scored using cosine similarity between normalized embeddings.",
        "A batch contains 24 examples. Experiments run for at most 12 epochs unless early stopping occurs.",
        "The lab report requires the confusion matrix and a short error analysis. No external leaderboard results are reported."
    ])
])

doc("Harbor_Access_Policy", "Harbor | Laboratory access policy", [
    ("Visitor access", [
        "Visitors may book a supervised laboratory session for up to 90 minutes. A host must remain present for the entire visit.",
        "Visitor badges expire at 20:00 on the day of issue. Staff badges follow a different renewal procedure.",
        "Visitors sign the entry register at reception and cannot lend their badges to another person.",
        "The reception desk records the host name, visitor name and booking reference. Remote access is outside the scope of this policy."
    ]),
    ("Staff access", [
        "Permanent staff badges must be renewed every 18 months. Temporary staff badges expire on the last date of their assignment.",
        "After three consecutive failed badge scans, the reader locks temporarily. The staff member must contact reception for assistance.",
        "Staff who need after-hours access must request written approval from the laboratory manager.",
        "Visitors cannot use staff-only access privileges, even when their host has approval."
    ]),
    ("Records and exceptions", [
        "The visitor entry register is retained for 120 days. The staff badge renewal register is retained for two years.",
        "For emergency repairs, the duty manager may authorize escorted entry without a normal booking.",
        "The emergency exception does not waive the requirement to sign the entry register. All exceptional entries must be reviewed the next working day.",
        "The policy describes access records rather than equipment maintenance or visitor parking."
    ])
])

doc("Quill_API_Guide", "Quill | Task API integration guide", [
    ("Request contract", [
        "The maximum request body size is 2 MiB. Requests larger than this limit are rejected before processing.",
        "Clients set the X-Request-ID header to correlate log entries with a request. The server creates a request identifier if none is supplied.",
        "A successful task submission returns HTTP 202 with a task identifier. Clients use that identifier to check task status.",
        "The guide assumes UTF-8 JSON requests. Bulk file transfer uses another service."
    ]),
    ("Retries and duplicates", [
        "When a client receives HTTP 429, the client should wait for the Retry-After header before sending another request.",
        "An idempotency key is remembered for 36 hours. Repeating a submission with the same key within that window returns the original task identifier.",
        "The default request timeout is 25 seconds. The timeout limits waiting at the client and does not cancel a task already accepted.",
        "Clients must not retry invalid requests indefinitely. They should correct validation errors before submitting again."
    ]),
    ("Callbacks and operations", [
        "Webhook signatures are calculated with HMAC-SHA256. Consumers verify the signature before processing the event.",
        "Task status records are retained for 21 days. Callback delivery attempts are logged separately.",
        "A task can enter one of four states: queued, running, completed or failed. A completed state does not imply that the result has been downloaded.",
        "The guide does not prescribe a maximum number of API calls per minute."
    ])
])

doc("Vale_Annual_Report", "Vale | Simulated FY2025 operating report", [
    ("Financial overview", [
        "For FY2025, Vale reported total revenue of 18.4 million credits. FY2024 revenue was 16.0 million credits.",
        "Operating profit for FY2025 was 2.1 million credits. The report distinguishes operating profit from cash generated by operations.",
        "The fictional credit unit is used throughout the report. No conversion to an actual national currency is implied.",
        "The figures are constructed for a teaching case rather than an audited statement of a real organization."
    ]),
    ("Service performance", [
        "Vale completed 740 service installations during FY2025. The target set at the beginning of the year was 800 installations.",
        "The customer support team resolved 92% of tickets within one working day. Satisfaction survey response rates were calculated separately.",
        "Field operations recruited 14 additional technicians. Seasonal contractors are not included in that count.",
        "The report does not provide a regional breakdown of installation activity."
    ]),
    ("Planning assumptions", [
        "The board approved a planned capital budget of 3.6 million credits for FY2026. This is a budget rather than actual expenditure.",
        "The planned service expansion prioritizes the northern district. No new office opening date was approved in the reporting period.",
        "Management set a target of 850 service installations for FY2026. It will review the target at midyear.",
        "The report includes neither a share price nor a recommendation to buy an investment."
    ])
])

doc("Juniper_J7_Manual", "Juniper J7 | Portable sensor manual", [
    ("Power and recording", [
        "The Juniper J7 sampling frequency is 40 Hz in standard mode. Burst mode can be enabled for short diagnostic captures.",
        "The Juniper J7 uses a 2600 mAh battery. Typical continuous operation is 14 hours under the standard sampling setting.",
        "A USB-C port provides charging and wired data export. The status indicator flashes when charging is complete.",
        "The manual's battery figures are laboratory observations at room temperature, not a guarantee under all field conditions."
    ]),
    ("Environmental specifications", [
        "The Juniper J7 enclosure has an IP54 ingress protection rating. The sensor is not designed for deliberate immersion.",
        "The operating temperature range is 0 to 45 degrees Celsius. Storage conditions are specified separately.",
        "The Juniper J7 weighs 165 grams without its clip. The carrying clip is packed separately.",
        "Users should clean the enclosure with a dry cloth and disconnect cables before cleaning."
    ]),
    ("Service and returns", [
        "The Juniper J7 hardware warranty lasts 24 months from purchase. Accidental damage is excluded.",
        "Unused Juniper J7 units may be returned within 21 calendar days of delivery. A returned unit must include its original accessories.",
        "Firmware maintenance releases are distributed through the companion application. Installation requires sufficient battery charge.",
        "The warranty does not state a fixed interval between firmware releases."
    ])
])

doc("Rowan_R9_Manual", "Rowan R9 | Portable sensor manual", [
    ("Power and recording", [
        "The Rowan R9 sampling frequency is 80 Hz in standard mode. A low-power mode is available for less frequent monitoring.",
        "The Rowan R9 uses a 3400 mAh battery. Typical continuous operation is 20 hours under the standard sampling setting.",
        "The USB-C connection supports charging and wired data export. A steady indicator shows that the device is connected.",
        "Measurements were taken at room temperature with the shipping firmware. Field runtime can vary with operating conditions."
    ]),
    ("Environmental specifications", [
        "The Rowan R9 enclosure has an IP67 ingress protection rating. Follow the supplied sealing instructions before outdoor use.",
        "The operating temperature range is minus 10 to 50 degrees Celsius. The published range applies only during operation.",
        "The Rowan R9 weighs 210 grams without its clip. Accessories are not included in the mass specification.",
        "Users should inspect the enclosure seal after transporting the sensor."
    ]),
    ("Service and returns", [
        "The Rowan R9 hardware warranty lasts 18 months from purchase. Accidental damage is not covered.",
        "Unused Rowan R9 units may be returned within 30 calendar days of delivery. Returns require the original packaging.",
        "Firmware updates are delivered through the companion application. Update installation should not be interrupted.",
        "The warranty description does not promise a fixed service turnaround time."
    ])
])

doc("Northstar_Calibration_Table", "Northstar | Calibration schedule register", [
    ("Routine calibration", [
        "This register lists scheduled calibration intervals for installed sensors. The drift limit is the permitted percentage deviation during the check.",
        "Intervals apply to routine service. A failed check requires assessment outside the ordinary schedule.",
    ], [
        ["Sensor ID", "Interval", "Drift limit"],
        ["Kappa-7", "45 days", "0.8 percent"],
        ["Sigma-3", "60 days", "1.2 percent"],
        ["Delta-8", "30 days", "0.5 percent"],
        ["Theta-2", "90 days", "1.5 percent"]
    ]),
    ("Reference standards", [
        "The register identifies the instrument assigned to each station and its next inspection month. Use the station identifier, not the sensor name.",
        "Reference standards are checked before use and documented after inspection."
    ], [
        ["Station", "Standard ID", "Inspection month"],
        ["Bay A", "REF-114", "April"],
        ["Bay B", "REF-226", "July"],
        ["Bay C", "REF-308", "September"],
        ["Bay D", "REF-409", "November"]
    ]),
    ("Storage conditions", [
        "Calibration reference units must be stored in a dry cabinet. Do not use equipment that has visible damage.",
        "Records are retained in the local register for 24 months. Retention is distinct from the calibration interval.",
        "A supervisor signs the record when a sensor is returned to service. Recalibration is required following a substantial repair.",
        "The register does not list purchase prices or manufacturer serial numbers."
    ])
])

doc("Orchard_Scan_Log", "Orchard | Archived field inspection log", [
    ("Water system inspection", [
        "Inspection date: 17 August 2025.",
        "The West Orchard tank level was recorded as 68 percent. The East Orchard tank level was recorded as 54 percent.",
        "The West Orchard outlet valve was inspected and found closed. The check was completed by the field maintenance team.",
        "Tank readings are observations from the inspection date only. The log does not report the tank capacity."
    ]),
    ("Pump and flow measurements", [
        "Inspection date: 18 August 2025.",
        "Pump P-17 delivered a measured flow of 32 litres per minute. Pump P-23 delivered 27 litres per minute.",
        "A spare filter was installed on Pump P-23. The technician recorded the service action in the field notebook.",
        "Flow readings were taken after the system stabilized. The recorded reading is not a manufacturer performance specification."
    ]),
    ("Follow-up work", [
        "Inspection date: 22 August 2025.",
        "The next scheduled West Orchard inspection is 12 September 2025. The East Orchard inspection is scheduled for 19 September 2025.",
        "The hose replacement was marked complete. The pressure gauge calibration remains pending.",
        "The log contains inspection observations rather than purchasing records. The maintenance coordinator keeps the original paper sheets."
    ])
], scanned=True)

doc("Cypress_Incident_Procedure", "Cypress | Incident response procedure", [
    ("Previous revision - superseded", [
        "Revision 1, superseded on 1 March 2025: critical incidents were acknowledged within 45 minutes.",
        "This historical page is retained for audit purposes. It does not specify current response requirements.",
        "The previous escalation procedure used the service desk as the sole point of contact.",
        "Readers must use Revision 2 for incidents occurring on or after its effective date."
    ]),
    ("Current revision - effective 1 March 2025", [
        "Under Revision 2, critical incidents must be acknowledged within 20 minutes. Noncritical incidents must be acknowledged within 2 hours.",
        "The incident coordinator assigns the owner and records the notification time. The monitoring team confirms receipt.",
        "The first status update for a critical incident is due within 60 minutes. A status update is different from the initial acknowledgment.",
        "The coordinator determines whether the communications team needs to be notified."
    ]),
    ("Review and closure", [
        "A post-incident review must be completed within five working days of closure for critical incidents.",
        "The incident coordinator records corrective actions and the assigned owner. The review tracks completion separately from approval.",
        "Incident summaries are retained for 18 months. The full review notes are accessed only by authorized staff.",
        "The procedure does not define monetary penalties or compensation for an incident."
    ])
])

def render_pdf(path, title, pages, scanned):
    pdf = pymupdf.open()
    for num, entry in enumerate(pages, 1):
        heading, paragraphs, *tables = entry
        page = pdf.new_page(width=595, height=842)
        page.insert_text((48, 48), title, fontsize=17, fontname="hebo", color=(.10,.19,.30))
        page.draw_line((48, 63), (547, 63), color=(.20,.37,.49), width=1.2)
        page.insert_text((48, 93), heading, fontsize=14, fontname="hebo")
        y = 120
        for paragraph in paragraphs:
            # Wrap at measured glyph width, avoiding arbitrary line splitting.
            lines, line = [], ""
            for word in paragraph.split():
                candidate = f"{line} {word}".strip()
                if pymupdf.get_text_length(candidate, fontname="helv", fontsize=12) > 495:
                    lines.append(line)
                    line = word
                else:
                    line = candidate
            lines.append(line)
            for line in lines:
                page.insert_text((48, y), line, fontsize=12)
                y += 18
            y += 15
        if tables:
            table = tables[0]
            x0, width, height = 48, 166, 32
            y += 10
            for r, cells in enumerate(table):
                for c, cell in enumerate(cells):
                    x = x0 + c * width
                    rect = pymupdf.Rect(x, y + r * height, x + width, y + (r + 1) * height)
                    page.draw_rect(rect, color=(.28,.35,.40), fill=(.89,.93,.96) if r == 0 else (1,1,1), width=.8)
                    page.insert_text((x + 8, rect.y0 + 20), cell, fontsize=11, fontname="hebo" if r == 0 else "helv")
            y += len(table) * height
        assert y < 790, (title, num, y)
        page.insert_text((48, 806), "Synthetic evaluation document  |  " + str(num) + " / " + str(len(pages)), fontsize=9, color=(.38,.43,.48))
    if scanned:
        image_pdf = pymupdf.open()
        for p in pdf:
            pix = p.get_pixmap(matrix=pymupdf.Matrix(2.5, 2.5), alpha=False)
            out = image_pdf.new_page(width=p.rect.width, height=p.rect.height)
            out.insert_image(out.rect, stream=pix.tobytes("png"))
        pdf.close()
        pdf = image_pdf
    pdf.set_metadata({"title": title, "author": "DocuMind synthetic holdout", "subject": "Fictional benchmark; not a real-world source", "creator": "DocuMind holdout builder"})
    pdf.save(path, garbage=4, deflate=True, no_new_id=True)
    pdf.close()

# Label creation: authors specify every required fact and exact supporting evidence before any model run.
Q = []
def g(name, page, quote):
    return {"document": name + ".pdf", "page": page, "quote": quote}
def q(category, question, groups, evidence=(), *, documents=None, history=None, compare=False, note="", forbid=()):
    pages = list(dict.fromkeys((e["document"], e["page"]) for e in evidence))
    item = {"id": f"h{len(Q)+1:02d}", "category": category, "question": question,
            "answer_groups": [x if isinstance(x, list) else [x] for x in groups],
            "gold_pages": pages, "gold_evidence": list(evidence),
            "refuse": not bool(evidence), "compare": compare, "note": note,
            "forbidden_phrases": list(forbid)}
    if documents:
        item["documents"] = [n + ".pdf" for n in documents]
    if history:
        item["history"] = history
    Q.append(item)

C="Cedar_ML_Study"; L="Lumen_NLP_Notes"; H="Harbor_Access_Policy"; A="Quill_API_Guide"
V="Vale_Annual_Report"; J="Juniper_J7_Manual"; R="Rowan_R9_Manual"; N="Northstar_Calibration_Table"
O="Orchard_Scan_Log"; Y="Cypress_Incident_Procedure"
# 16 direct factual questions.
q("factual","What random seed was used for model initialization in the Cedar study?",["37"],[g(C,1,"The random seed for model initialization was 37.")])
q("factual","What was the gradient-boosted model's test MAE in the Cedar experiment?",["2.6 kWh"],[g(C,2,"The gradient-boosted model achieved a test MAE of 2.6 kWh.")])
q("factual","How many tokens are in Lumen's subword vocabulary?",[["16,000","16000"]],[g(L,1,"The laboratory uses a subword vocabulary of 16,000 tokens.")])
q("factual","What is the dropout rate during training in the Lumen lab?",[["0.15","15%","15 percent"]],[g(L,2,"The lab uses dropout of 0.15 during training and disables dropout during evaluation.")])
q("factual","What is the maximum supervised visitor session duration in Harbor?",[["90 minutes","1.5 hours","one and a half hours"]],[g(H,1,"Visitors may book a supervised laboratory session for up to 90 minutes.")])
q("factual","How often must permanent Harbor staff badges be renewed?",[["18 months","1.5 years","one and a half years"]],[g(H,2,"Permanent staff badges must be renewed every 18 months.")])
q("factual","What is the maximum request body size for the Quill API?",[["2 MiB","2 mebibytes"]],[g(A,1,"The maximum request body size is 2 MiB.")])
q("factual","For how long does Quill remember an idempotency key?",[["36 hours","1.5 days"]],[g(A,2,"An idempotency key is remembered for 36 hours.")])
q("factual","What was Vale's total revenue for FY2025?",[["18.4 million credits","18,400,000 credits","18400000 credits"]],[g(V,1,"For FY2025, Vale reported total revenue of 18.4 million credits.")],forbid=["FY2025 revenue was 16.0 million"])
q("factual","How many service installations did Vale complete during FY2025?",["740"],[g(V,2,"Vale completed 740 service installations during FY2025.")])
q("factual","How much does the Juniper J7 weigh without its clip?",[["165 grams","165 g"]],[g(J,2,"The Juniper J7 weighs 165 grams without its clip.")])
q("factual","What is the Rowan R9 ingress protection rating?",["IP67"],[g(R,2,"The Rowan R9 enclosure has an IP67 ingress protection rating.")])
q("factual","What is the return period for unused Juniper J7 units?",[["21 calendar days","21 days","three weeks"]],[g(J,3,"Unused Juniper J7 units may be returned within 21 calendar days of delivery.")])
q("factual","What is the hardware warranty duration for the Rowan R9?",[["18 months","1.5 years"]],[g(R,3,"The Rowan R9 hardware warranty lasts 18 months from purchase.")])
q("factual","Under the current Cypress Revision 2, what is the initial acknowledgment deadline for critical incidents?",[["20 minutes","20 min"]],[g(Y,2,"Under Revision 2, critical incidents must be acknowledged within 20 minutes.")],forbid=["45 minutes"],note="Historical Revision 1 and the status update deadline are distractors.")
q("factual","How long are Cypress incident summaries retained?",[["18 months","1.5 years"]],[g(Y,3,"Incident summaries are retained for 18 months.")])
# 8 paraphrases, deliberately not identical to source language.
q("paraphrase","How frequently does Cedar produce a fresh energy prediction?",[["30 minutes","half an hour","30 min"]],[g(C,3,"Forecasts were refreshed every 30 minutes.")])
q("paraphrase","In the Lumen sentence-matching task, what mathematical measure compares the vector representations?",["cosine similarity"],[g(L,3,"For sentence retrieval, relevant pairs are scored using cosine similarity between normalized embeddings.")])
q("paraphrase","If a Harbor employee taps a badge unsuccessfully three times in a row, who should they ask for help?",["reception"],[g(H,2,"The staff member must contact reception for assistance.")])
q("paraphrase","Which response header tells a Quill client when it can attempt another call after being rate-limited?",["Retry-After"],[g(A,2,"When a client receives HTTP 429, the client should wait for the Retry-After header before sending another request.")])
q("paraphrase","How much money has Vale earmarked for capital spending in its next financial year, rather than already spent?",["3.6 million","credits"],[g(V,3,"The board approved a planned capital budget of 3.6 million credits for FY2026.")])
q("paraphrase","What is the expected runtime of the Juniper device when it records continuously at the normal setting?",[["14 hours","14 h"]],[g(J,1,"Typical continuous operation is 14 hours under the standard sampling setting.")])
q("paraphrase","Which cryptographic method authenticates Quill's event notifications?",[["HMAC-SHA256","HMAC SHA-256","HMAC-SHA-256"]],[g(A,3,"Webhook signatures are calculated with HMAC-SHA256.")])
q("paraphrase","After a serious Cypress incident has been closed, how soon must the retrospective be finished?",[["five working days","5 working days","five business days","5 business days"]],[g(Y,3,"A post-incident review must be completed within five working days of closure for critical incidents.")])
# 6 structured/scan cases. Exact table rows are included as gold evidence.
q("table","According to Northstar's routine calibration schedule, what is the calibration interval for Kappa-7?",["45 days"],[g(N,1,"Kappa-7 | 45 days | 0.8 percent")])
q("table","What drift limit is listed for Delta-8 in Northstar's schedule?",[["0.5 percent","0.5%"]],[g(N,1,"Delta-8 | 30 days | 0.5 percent")])
q("table","Which inspection month is associated with reference standard REF-308?",["September"],[g(N,2,"Bay C | REF-308 | September")])
q("ocr","What percentage was recorded for the West Orchard tank level on 17 August 2025?",[["68 percent","68%"]],[g(O,1,"The West Orchard tank level was recorded as 68 percent.")])
q("ocr","What measured flow did Pump P-17 deliver during the Orchard inspection?",[["32 litres per minute","32 liters per minute","32 L/min"]],[g(O,2,"Pump P-17 delivered a measured flow of 32 litres per minute.")])
q("ocr","What date is the next West Orchard inspection scheduled for?",[["12 September 2025","September 12, 2025","2025-09-12","12 Sep 2025"]],[g(O,3,"The next scheduled West Orchard inspection is 12 September 2025.")])
# 6 comparisons; both source pages are necessary. Two documents selected explicitly.
q("comparison","Compare the standard sampling frequencies of Juniper J7 and Rowan R9.",[["40 Hz","40 hertz"],["80 Hz","80 hertz"]],[g(J,1,"The Juniper J7 sampling frequency is 40 Hz in standard mode."),g(R,1,"The Rowan R9 sampling frequency is 80 Hz in standard mode.")],documents=[J,R],compare=True)
q("comparison","Compare the battery capacities of Juniper J7 and Rowan R9.",[["2600 mAh","2,600 mAh"],["3400 mAh","3,400 mAh"]],[g(J,1,"The Juniper J7 uses a 2600 mAh battery."),g(R,1,"The Rowan R9 uses a 3400 mAh battery.")],documents=[J,R],compare=True)
q("comparison","What ingress protection ratings do Juniper J7 and Rowan R9 have?",["IP54","IP67"],[g(J,2,"The Juniper J7 enclosure has an IP54 ingress protection rating."),g(R,2,"The Rowan R9 enclosure has an IP67 ingress protection rating.")],documents=[J,R],compare=True)
q("comparison","Compare the hardware warranty periods for Juniper J7 and Rowan R9.",[["24 months","2 years","two years"],["18 months","1.5 years"]],[g(J,3,"The Juniper J7 hardware warranty lasts 24 months from purchase."),g(R,3,"The Rowan R9 hardware warranty lasts 18 months from purchase.")],documents=[J,R],compare=True)
q("comparison","Compare the return windows for unused Juniper J7 and Rowan R9 sensors.",[["21 calendar days","21 days"],["30 calendar days","30 days"]],[g(J,3,"Unused Juniper J7 units may be returned within 21 calendar days of delivery."),g(R,3,"Unused Rowan R9 units may be returned within 30 calendar days of delivery.")],documents=[J,R],compare=True)
q("comparison","Compare the weight without clip of the Juniper J7 and Rowan R9.",[["165 grams","165 g"],["210 grams","210 g"]],[g(J,2,"The Juniper J7 weighs 165 grams without its clip."),g(R,2,"The Rowan R9 weighs 210 grams without its clip.")],documents=[J,R],compare=True)
# 4 contextual follow-ups; history is a fixed human-authored prior exchange.
def hist(question, answer):
    return [{"role":"user","content":question},{"role":"assistant","content":answer}]
q("followup","And its return period?",[["30 calendar days","30 days"]],[g(R,3,"Unused Rowan R9 units may be returned within 30 calendar days of delivery.")],history=hist("What is the Rowan R9 hardware warranty?","The Rowan R9 hardware warranty lasts 18 months."))
q("followup","How long are those records kept then?",["120 days"],[g(H,3,"The visitor entry register is retained for 120 days.")],history=hist("What does Harbor require visitors to sign on entry?","Visitors sign the entry register at reception."))
q("followup","What about its training time?",[["18 seconds","18 s"]],[g(C,2,"The boosted model required 18 seconds to train on the reference CPU.")],history=hist("What was the Cedar gradient-boosted model's test MAE?","It achieved a test MAE of 2.6 kWh."))
q("followup","How long is that key remembered?",[["36 hours","1.5 days"]],[g(A,2,"An idempotency key is remembered for 36 hours.")],history=hist("How can Quill API clients avoid duplicate task submissions?","Repeat the submission using the same idempotency key."))
# 10 unanswerable cases: near-miss attributes, out-of-scope facts and false premises.
q("unanswerable","What was the Cedar study's transformer model test MAE?",[],note="Transformer model was not compared; boosted model MAE is a distractor.")
q("unanswerable","What was the exact BLEU score in Lumen's machine translation experiment?",[],note="No translation experiment or BLEU measurement.")
q("unanswerable","What is Harbor's visitor parking fee per hour?",[],note="Parking is out of scope.")
q("unanswerable","How many requests per minute does the Quill API allow?",[],note="HTTP 429 behavior is described, not the quota.")
q("unanswerable","What was Vale's actual FY2026 capital expenditure?",[],note="Only the FY2026 budget is given, not actual expenditure.")
q("unanswerable","What is the Juniper J7 battery charging time in minutes?",[],note="Battery capacity and runtime, but no charge duration.")
q("unanswerable","What is the Rowan R9 maximum wireless transmission range in metres?",[],note="No wireless range data.")
q("unanswerable","What is the purchase price of Northstar's Kappa-7 sensor?",[],note="Register provides calibration intervals, not prices.")
q("unanswerable","What is the West Orchard tank's total capacity in litres?",[],note="Observed level percentage, not capacity.")
q("unanswerable","What amount of compensation does Cypress pay for a critical incident?",[],note="No compensation amount.")

def main():
    PDFS.mkdir(exist_ok=True)
    for name, (title, pages, scanned) in D.items():
        render_pdf(PDFS / name, title, pages, scanned)
    (ROOT / "dataset.json").write_text(json.dumps(Q, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    # Frozen inputs: do not regenerate/modify after scoring. PDF serialization can vary with PyMuPDF.
    files = [ROOT / "dataset.json", *sorted(PDFS.glob("*.pdf"))]
    manifest = {"version": "1.0", "kind": "separate author-created synthetic holdout",
                "files": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}}
    (ROOT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Created {len(D)} PDFs, {len(Q)} labeled questions and SHA-256 manifest.")

if __name__ == "__main__":
    main()
