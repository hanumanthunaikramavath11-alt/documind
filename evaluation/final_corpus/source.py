"""Original fictional documents and independently frozen question annotations.

No production code imports this module. The runner uses only dataset.json/PDFs.
All facts and names in this collection are invented for evaluation.
"""
from dataclasses import dataclass, field

DOCS = {}
CASES = []

@dataclass
class Document:
    name: str
    title: str
    pages: list
    scan: bool = False
    table: list | None = None

def doc(name, title, first, second, *, scan=False, table=None):
    d = Document(name + ".pdf", title, [first, second], scan, table)
    assert d.name not in DOCS
    DOCS[d.name] = d
    return d

def evidence(d, page, para=None, row=None):
    quote = (" | ".join(d.table[row]) if row is not None else d.pages[page-1][1][para])
    return {"document": d.name, "page": page, "quote": quote}

def case(category, question, references=(), answers=(), *, scope=(), previous=None, note="", forbid=()):
    ev = list(references)
    groups = [[a] if isinstance(a, str) else list(a) for a in answers]
    assert bool(ev) == bool(groups)
    CASES.append({"id":f"f{len(CASES)+1:03d}", "category":category, "question":question,
                  "documents":[d.name for d in scope], "compare":category=="comparison",
                  "history":[{"role":"user","content":previous}] if previous else [],
                  "refuse":not ev, "answer_groups":groups,
                  "gold_pages":list(dict.fromkeys((e["document"],e["page"]) for e in ev)),
                  "gold_evidence":ev, "forbidden_phrases":list(forbid), "note":note})

def one(cat, q, d, p, i, answer, *, scope=(), previous=None, forbid=()):
    case(cat, q, [evidence(d,p,i)], [answer], scope=scope, previous=previous, forbid=forbid)

def table(q,d,r,answer):
    case("table",q,[evidence(d,2,row=r)],[answer])

def compare(q,a,ap,ai,aa,b,bp,bi,ba):
    case("comparison",q,[evidence(a,ap,ai),evidence(b,bp,bi)],[aa,ba],scope=(a,b),
         note="Each answer must be attributed to its own source.")

def neg(q,*scope,note):
    case("unanswerable",q,scope=scope,note=note)

# 1. Instrumentation
a=doc("Aster_LX_Field_Guide","Aster LX field recorder | Technical guide",
 ("Power and capture",["The Aster LX records continuous vibration at 125 samples per second. Burst captures are configured separately.",
 "The Aster LX internal memory holds 48 gigabytes of recordings, of which some space is reserved for diagnostics.",
 "The supplied power adapter is rated at 12 watts; this figure is not the observed battery endurance."]),
 ("Support and servicing",["The Aster LX enclosure is covered by a 30-month service warranty from the shipment date. Damage during unauthorized repair is excluded.",
 "When the memory approaches capacity, the recorder stops accepting new captures rather than deleting earlier files.",
 "The Aster LX replacement seal must be fitted by an authorized technician."]))
b=doc("Aster_MX_Field_Guide","Aster MX field recorder | Technical guide",
 ("Power and capture",["The Aster MX records continuous vibration at 250 samples per second. The high-rate diagnostic option is not covered by this figure.",
 "The Aster MX internal memory holds 96 gigabytes of recordings. A removable card is not included in the standard package.",
 "The supplied power adapter is rated at 18 watts."]),
 ("Support and servicing",["The Aster MX enclosure is covered by an 18-month service warranty from shipment.",
 "When the memory approaches capacity, the Aster MX overwrites the oldest unprotected recordings first.",
 "The Aster MX must be disconnected from its cradle before the housing is opened."]))
c=doc("Aster_Probe_Calibration","Aster compatible probes | Calibration bulletin",
 ("Reading the bulletin",["The reference table lists the interval and measured offset for each compatible probe. The offset is not the calibration interval.",
 "The listed intervals apply to indoor use; the laboratory handles outdoor applications separately."]),
 ("Calibration schedule",["Each probe identifier is distinct. Values apply only to the exact row shown."],),
 table=[["Probe ID","Recheck interval","Offset"],["PX-41","75 days","0.12 mm"],["PX-42","120 days","0.18 mm"],["PX-43","90 days","0.25 mm"],["PX-44","60 days","0.14 mm"]])
d=doc("Aster_Bench_Record","Aster workshop | Bench record 17",
 ("Intake log",["The workshop received an Aster LX with asset label BR-217. Its intake ticket was opened after a cradle fault.",
 "The technician noted a loose mounting screw. No repair was attempted at intake."]),
 ("Completion log",["The bench inspection was completed on 14 March 2026. The intake label was left unchanged.",
 "A second inspection was requested but had not been scheduled when this copy was signed."]),scan=True)
one("factual","How much internal memory does the Aster LX have?",a,1,1,"48 gigabytes")
one("factual","What is the Aster MX's power adapter rating?",b,1,2,"18 watts")
one("paraphrase","If the LX fills up, what does it do with incoming recordings?",a,2,1,"stops accepting new captures")
one("paraphrase","Which saved files are sacrificed first when the MX runs out of space?",b,2,1,"oldest unprotected recordings")
table("What is the recheck interval for probe PX-43?",c,3,"90 days")
one("ocr","On what date was the Aster bench inspection completed?",d,2,0,"14 March 2026")
compare("Compare the continuous vibration sampling rates of Aster LX and Aster MX.",a,1,0,"125 samples per second",b,1,0,"250 samples per second")
one("followup","And how long is its service warranty?",b,2,0,"18-month",previous="How much memory does the Aster MX have?",scope=(a,b))
neg("What is the Aster LX's battery endurance in hours?",a,b,note="Adapter wattage is reported, battery endurance is not.")
neg("What calendar date is the workshop's second inspection scheduled for?",d,note="Only the completed inspection date appears.")

# 2. Libraries
a=doc("Meadow_Branch_Reader_Guide","Meadow Branch | Borrowing guide",
 ("Loans and renewals",["Meadow Branch lends standard books for 28 calendar days. Reference works remain inside the building.",
 "A Meadow membership permits 12 simultaneous book loans. Digital magazines do not count toward this limit.",
 "The Meadow renewal request is accepted only when another reader has not reserved the book."]),
 ("Collections and access",["Meadow readers can collect a reserved book from the pickup shelf for six working days after notice.",
 "A reader without a membership card may present the membership number and a photo identity document.",
 "The return slot outside Meadow is available even when the main desk is closed."]))
b=doc("Ridge_Branch_Reader_Guide","Ridge Branch | Borrowing guide",
 ("Loans and renewals",["Ridge Branch lends standard books for 35 calendar days. Reference works remain in the reading room.",
 "A Ridge membership permits 8 simultaneous book loans. The limit for films is listed in a separate guide.",
 "Ridge allows one online renewal if the item is not reserved."]),
 ("Collections and access",["Ridge readers have four working days to collect an item after a reservation notice.",
 "The Ridge reading room can be reserved by calling the service desk. Advance payment is not required.",
 "Ridge readers must return oversized items directly to a staff member."]))
c=doc("Regional_Archive_Schedule","Regional library | Archive services",
 ("Service categories",["Archived maps and newspapers require staff retrieval. The handling fee is a fictional accounting amount and is not a subscription.",
 "Readers should specify the collection code when requesting an item."]),
 ("Archive service matrix",["Turnaround times in the table start when the archive desk accepts the request."]),
 table=[["Collection","Turnaround","Handling fee"],["MAP-11","2 days","7 credits"],["NEWS-22","4 days","3 credits"],["PHOTO-33","6 days","12 credits"],["PLAN-44","3 days","9 credits"]])
d=doc("Meadow_Returns_Register","Meadow Branch | Returns register",
 ("Opening batch",["The Meadow return slot batch was logged under reference LB-509. Staff found a damaged transport sleeve.",
 "The morning batch contained 36 items. The afternoon batch was submitted separately."]),
 ("Reconciliation",["The evening reconciliation recorded 57 returned books. The return slot was cleared before closing.",
 "Three damaged sleeves were forwarded to collections staff."]),scan=True)
one("factual","How many simultaneous book loans does a Meadow membership allow?",a,1,1,"12 simultaneous")
one("factual","How many online renewals does Ridge allow for an unreserved item?",b,1,2,"one online renewal")
one("paraphrase","For how long can a Meadow reader leave a requested book on the pickup shelf?",a,2,0,"six working days")
one("paraphrase","How should someone arrange to use Ridge's reading room?",b,2,1,"calling the service desk")
table("What handling fee applies to the PHOTO-33 archive collection?",c,3,"12 credits")
one("ocr","How many returned books were logged during the evening reconciliation at Meadow?",d,2,0,"57 returned books")
compare("Compare the standard book loan period at Meadow and Ridge branches.",a,1,0,"28 calendar days",b,1,0,"35 calendar days")
one("followup","What if it has already been reserved by another reader?",a,1,2,"has not reserved the book",previous="How can I renew a book at Meadow Branch?",scope=(a,b))
neg("What annual membership fee does Meadow Branch charge?",a,b,note="Guide does not specify membership price; archive handling fees are unrelated.")
neg("How many films may a Ridge member borrow simultaneously?",b,note="Book limit is specified but film limit is omitted.")

# 3. Cloud software operations
a=doc("Nimbus_Basic_API_Contract","Nimbus Basic | Service contract",
 ("Submission",["The Nimbus Basic endpoint accepts up to 18 records per submission. Requests exceeding the limit are rejected as a unit.",
 "Nimbus Basic retains request identifiers for 72 hours. A retry with the same identifier returns the earlier status.",
 "The accepted record format is newline-delimited JSON. Binary objects are uploaded to a separate gateway."]),
 ("Worker behavior",["Nimbus Basic permits two active workers per workspace. Extra tasks wait in the queue.",
 "A request with an invalid schema is returned to the client immediately without creating a task.",
 "The Basic worker sends a completion notice by webhook if a callback address was provided."]))
b=doc("Nimbus_Pro_API_Contract","Nimbus Pro | Service contract",
 ("Submission",["The Nimbus Pro endpoint accepts up to 65 records per submission. This maximum is separate from the daily account allowance.",
 "Nimbus Pro retains request identifiers for 120 hours. A repeated request does not create a second task.",
 "The supported structured format is newline-delimited JSON."]),
 ("Worker behavior",["Nimbus Pro permits seven active workers per workspace. Excess tasks are queued.",
 "When a worker exits unexpectedly, the service puts the unfinished task back into the queue.",
 "Nimbus Pro publishes completion notices to the workspace event stream."]))
c=doc("Nimbus_Export_Matrix","Nimbus | Export adapters",
 ("Adapter selection",["The adapter code selects a destination and a retry delay. A delay is not a delivery guarantee.",
 "Retry intervals in this bulletin apply after the first unsuccessful transfer."]),
 ("Adapter reference",["Select the row matching the configured adapter code."]),
 table=[["Adapter","Retry delay","File limit"],["EX-A7","11 seconds","25 MiB"],["EX-B8","19 seconds","45 MiB"],["EX-C9","23 seconds","80 MiB"],["EX-D4","31 seconds","15 MiB"]])
d=doc("Nimbus_Incident_Register","Nimbus | Incident closure record",
 ("Incident opening",["Incident NC-812 was opened after a stalled export. The on-call engineer isolated the affected adapter.",
 "A separate queue remained healthy during the initial review."]),
 ("Closure",["Incident NC-812 was closed at 16:35 UTC after reconciliation of export records.",
 "The incident report does not establish the number of affected end users."]),scan=True)
one("factual","For how many hours does Nimbus Basic retain request identifiers?",a,1,1,"72 hours")
one("factual","How many active workers are permitted in a Nimbus Pro workspace?",b,2,0,"seven active workers")
one("paraphrase","What happens to a Basic submission whose schema is malformed?",a,2,1,"without creating a task")
one("paraphrase","Where does Pro put a job when the process that was running it crashes?",b,2,1,"back into the queue")
table("What file limit is listed for adapter EX-B8?",c,2,"45 MiB")
one("ocr","At what UTC time was NC-812 closed?",d,2,0,"16:35 UTC")
compare("Compare the maximum record count per submission for Nimbus Basic and Nimbus Pro.",a,1,0,"18 records",b,1,0,"65 records")
one("followup","And how long are its request identifiers retained?",b,1,1,"120 hours",previous="How many records does Nimbus Pro accept per submission?",scope=(a,b))
neg("What is Nimbus Pro's daily account allowance in records?",a,b,note="Per-submission count is not a daily limit.")
neg("How many end users were affected by NC-812?",d,note="The record explicitly leaves this quantity unknown.")

# 4. Environmental field observations
a=doc("Lark_Wetland_Study","Lark wetlands | Seasonal observations",
 ("Survey protocol",["The Lark survey visited 24 fixed quadrats during each spring round. Each quadrat was marked on the field map before sampling.",
 "The Lark water sampling depth was 35 centimetres below the surface. Shoreline photographs were taken separately.",
 "Survey teams excluded quadrats where access would damage a nesting area."]),
 ("Recorded observations",["The Lark team recorded 17 distinct plant taxa during spring. The count reflects observed taxa, not a complete inventory.",
 "Before calculating the seasonal index, the Lark team discarded readings taken during equipment calibration.",
 "The Lark field archive retains the original paper observations in addition to digitized records."]))
b=doc("Wren_Wetland_Study","Wren wetlands | Seasonal observations",
 ("Survey protocol",["The Wren survey visited 36 fixed quadrats during each spring round. The sites were revisited in the same order.",
 "The Wren water sampling depth was 55 centimetres below the surface. Surface photographs were taken afterward.",
 "The Wren team recorded a reason whenever a fixed quadrat could not be entered."]),
 ("Recorded observations",["The Wren team recorded 29 distinct plant taxa during spring. Unidentified seedlings were not assigned to a taxon.",
 "For the seasonal index, Wren used the median of repeated valid readings at each quadrat.",
 "The Wren team returned to missed quadrats after the nesting restrictions were lifted."]))
c=doc("Wetland_Station_Inventory","Regional wetland stations | Inventory",
 ("Station use",["Each station has a distinct gauge marker and battery replacement cycle. The station labels are printed on the enclosure.",
 "Marker height is measured from the local reference point, not from sea level."]),
 ("Station register",["The listed height and replacement cycle are for the corresponding station."]),
 table=[["Station","Marker height","Battery cycle"],["WL-21","1.4 m","9 months"],["WL-22","1.8 m","15 months"],["WL-23","2.1 m","12 months"],["WL-24","1.6 m","6 months"]])
d=doc("Wren_Field_Sheet","Wren wetlands | Observer sheet",
 ("Visit details",["Observer sheet WR-304 records a visit to the eastern boardwalk. The team reached the survey marker in the morning.",
 "Wind observations were entered in a separate notebook."]),
 ("Sample handover",["The handover box contained 13 labelled sample vials. The laboratory accepted the box as one batch.",
 "A damaged label was copied to the custody sheet before the box was sealed."]),scan=True)
one("factual","How many fixed quadrats did Lark visit each spring round?",a,1,0,"24 fixed quadrats")
one("factual","How many spring plant taxa were recorded at Wren?",b,2,0,"29 distinct plant taxa")
one("paraphrase","What readings were left out before the Lark seasonal calculation?",a,2,1,"during equipment calibration")
one("paraphrase","How did Wren combine several legitimate measurements from a single quadrat?",b,2,1,"median")
table("What is the battery replacement cycle for station WL-22?",c,2,"15 months")
one("ocr","How many labelled sample vials were in the Wren handover box?",d,2,0,"13 labelled sample vials")
compare("Compare Lark and Wren water sampling depths below the surface.",a,1,1,"35 centimetres",b,1,1,"55 centimetres")
one("followup","How many distinct plant taxa did it record?",a,2,0,"17 distinct plant taxa",previous="How many quadrats did the Lark survey visit?",scope=(a,b))
neg("What was the annual mean nitrate concentration in the Lark wetlands?",a,b,note="Sampling procedure and taxa count do not give nitrate concentrations.")
neg("What wind speed was measured during the WR-304 visit?",d,note="Wind values are in a separate notebook not supplied.")

# 5. Education
a=doc("Elm_Studio_Course_Handbook","Elm studio | Course handbook",
 ("Course organization",["The Elm studio course awards 5 academic credits. Sessions take place in a shared workshop.",
 "The Elm studio final portfolio contributes 45 percent of the course grade. The remainder includes process work and critiques.",
 "The Elm course accepts a maximum of three revision submissions for each assignment."]),
 ("Assessment and access",["Elm students submit a process journal as well as the finished portfolio. The journal contains dated sketches.",
 "The Elm course accepts late work for two working days after a deadline, after which the submission closes.",
 "The Elm workshop supervisor must approve access to materials stored in the restricted cabinet."]))
b=doc("Birch_Studio_Course_Handbook","Birch studio | Course handbook",
 ("Course organization",["The Birch studio course awards 7 academic credits. Group discussion and individual studio sessions are scheduled separately.",
 "The Birch studio final portfolio contributes 60 percent of the course grade. Process work contributes the remainder.",
 "The Birch course accepts a maximum of two revision submissions per assignment."]),
 ("Assessment and access",["Birch students explain their material choices in a short recorded presentation accompanying the final portfolio.",
 "The Birch course accepts late work for five working days after the deadline. A separate extension requires instructor approval.",
 "The Birch workshop permits students to borrow tools only while the supervisor is present."]))
c=doc("Studio_Room_Allocation","Studio facilities | Room allocation table",
 ("Booking system",["The room allocation table sets the capacity and booking duration per room. Capacity counts seated participants.",
 "A room booking does not grant access to the restricted cabinet."]),
 ("Room reference",["Rooms with similar names have different booking periods."]),
 table=[["Room","Seated capacity","Booking slot"],["ST-101","16 seats","50 minutes"],["ST-102","24 seats","80 minutes"],["ST-103","12 seats","110 minutes"],["ST-104","28 seats","65 minutes"]])
d=doc("Elm_Exhibition_Register","Elm studio | Exhibition intake",
 ("Registration",["Exhibition batch ES-621 includes student portfolio labels. The registrar checked the labels against the intake sheet.",
 "A second intake batch was planned for the following week."]),
 ("Display count",["The exhibition registrar approved 38 portfolio displays for the opening. Two other displays were deferred.",
 "A printed map was delivered to the reception desk."]),scan=True)
one("factual","How many academic credits does the Elm studio course award?",a,1,0,"5 academic credits")
one("factual","How many revision submissions may Birch students make per assignment?",b,1,2,"two revision submissions")
one("paraphrase","Besides the completed work, what ongoing record must Elm learners hand in?",a,2,0,"process journal")
one("paraphrase","How do Birch learners communicate why they selected particular materials?",b,2,0,"recorded presentation")
table("How long is the booking slot for room ST-103?",c,3,"110 minutes")
one("ocr","How many portfolio displays were approved for the Elm opening?",d,2,0,"38 portfolio displays")
compare("Compare the proportion of the grade assigned to final portfolios in Elm and Birch.",a,1,1,["45 percent","45%"],b,1,1,["60 percent","60%"])
one("followup","And how many working days late can its assignments be submitted?",a,2,1,"two working days",previous="How many credits does the Elm studio course award?",scope=(a,b))
neg("What is the Elm course's required minimum attendance percentage?",a,b,note="Assessment weighting is not attendance.")
neg("What is the exact opening time of the Elm exhibition?",d,note="Displays were approved for opening but no time was recorded.")

# 6. Transport
a=doc("Delta_Ferry_Operations","Delta ferry | Passenger operations",
 ("Boarding",["The Delta ferry begins boarding 22 minutes before the published departure. Boarding ends when the terminal attendant closes the gate.",
 "The Delta luggage allowance is 14 kilograms per passenger. Oversized items must be declared separately.",
 "Passengers present a printed or digital boarding pass."]),
 ("Service exceptions",["Delta passengers whose sailing is cancelled may move their ticket to the next sailing without an additional fare.",
 "The Delta ticket counter retains unclaimed paper tickets for 16 days.",
 "The Delta ferry does not accept a reservation made for a different operator."]))
b=doc("Echo_Ferry_Operations","Echo ferry | Passenger operations",
 ("Boarding",["The Echo ferry begins boarding 35 minutes before the published departure. Boarding gates may close earlier in bad weather.",
 "The Echo luggage allowance is 18 kilograms per passenger. The bicycle allowance is published separately.",
 "Echo passengers check their boarding pass at the terminal entrance."]),
 ("Service exceptions",["When an Echo sailing is cancelled, passengers may request a refund through the terminal desk.",
 "The Echo ticket counter retains unclaimed paper tickets for 21 days.",
 "The Echo ferry requires a valid reservation before a passenger can join the boarding queue."]))
c=doc("Ferry_Terminal_Access","Regional ferry terminals | Access register",
 ("Terminal facilities",["The published pedestrian approach distance is measured from the information point to the boarding gate.",
 "Waiting area capacities are independent of the ferry passenger count."]),
 ("Terminal reference",["The table identifies terminals by the code on the booking confirmation."]),
 table=[["Terminal","Approach distance","Waiting seats"],["FT-5A","180 metres","36 seats"],["FT-5B","260 metres","48 seats"],["FT-5C","310 metres","55 seats"],["FT-5D","140 metres","28 seats"]])
d=doc("Echo_Terminal_Log","Echo terminal | Dispatch log",
 ("Dispatch preparations",["Dispatch reference EF-712 concerns the afternoon Echo sailing. The duty supervisor checked the passenger record.",
 "The departure board had been updated before the boarding queue formed."]),
 ("Departure record",["The passenger manifest recorded 86 boarded travellers. The final manifest was filed at the terminal desk.",
 "The dispatch record does not include the number of walk-in enquiries."]),scan=True)
one("factual","What is Delta's luggage allowance per passenger?",a,1,1,"14 kilograms")
one("factual","How long does Echo retain unclaimed paper tickets?",b,2,1,"21 days")
one("paraphrase","Can Delta riders reuse a cancelled trip's ticket without paying again, and what does the guide say?",a,2,0,"without an additional fare")
one("paraphrase","Where can an Echo passenger get their money back after a cancelled crossing?",b,2,0,"terminal desk")
table("How many waiting seats are available at terminal FT-5C?",c,3,"55 seats")
one("ocr","How many travellers were recorded as boarded in dispatch EF-712?",d,2,0,"86 boarded travellers")
compare("Compare when boarding opens relative to departure for Delta and Echo ferries.",a,1,0,"22 minutes",b,1,0,"35 minutes")
one("followup","What is its luggage allowance?",b,1,1,"18 kilograms",previous="When does boarding start for the Echo ferry?",scope=(a,b))
neg("How many bicycles is each Echo passenger allowed to carry?",a,b,note="Bicycle allowance is explicitly in a different document.")
neg("How many walk-in enquiries were recorded for EF-712?",d,note="Boarded traveller count is not enquiry count.")

# 7. Research laboratory
a=doc("Copper_Image_Experiment","Copper | Imaging experiment",
 ("Method",["Copper trained a classifier on 8,600 labelled microscopy patches. The source images were separated by specimen before producing patches.",
 "The Copper input image width was 144 pixels. Images were normalized using the training split.",
 "The Copper training process used randomized horizontal reflections. No vertical reflections were used."]),
 ("Results",["The Copper test-set macro F1 score was 0.78. Validation scores were used only to choose the stopping point.",
 "To reduce the effect of uneven class counts, Copper computed the arithmetic mean of the individual class F1 scores.",
 "The Copper model was evaluated on the captured images only; performance under a different microscope was not measured."]))
b=doc("Tin_Image_Experiment","Tin | Imaging experiment",
 ("Method",["Tin trained a classifier on 11,200 labelled microscopy patches. Specimens were separated before patch extraction.",
 "The Tin input image width was 192 pixels. Normalization used the training split.",
 "The Tin training process used random crops during augmentation."]),
 ("Results",["The Tin test-set macro F1 score was 0.84. All reported scores use the held-out specimen partition.",
 "Tin kept near-duplicate images from the same specimen in a single split to reduce contamination between training and evaluation.",
 "Tin selected the stopping point using validation loss."]))
c=doc("Microscopy_Batch_Parameters","Microscopy lab | Batch configuration",
 ("Batch definitions",["The table lists the number of samples per batch and the resize width for a series of archived exercises.",
 "The resize width is the final input dimension, not the physical field of view."]),
 ("Configuration table",["Use the configuration identifier printed in the training log."]),
 table=[["Config","Samples per batch","Resize width"],["MC-17","18 examples","128 px"],["MC-18","26 examples","160 px"],["MC-19","34 examples","224 px"],["MC-20","42 examples","256 px"]])
d=doc("Tin_Experiment_Notebook","Tin | Experiment notebook extract",
 ("Run selection",["The notebook entry refers to experiment TN-441. The training job was submitted to the laboratory workstation.",
 "A trial from the previous day was excluded from the published comparison."]),
 ("Run completion",["Experiment TN-441 completed after 47 training epochs. The model checkpoint was copied to the experiment archive.",
 "The notebook does not record the wall-clock training duration."]),scan=True)
one("factual","How many labelled microscopy patches did Copper train on?",a,1,0,["8,600 labelled","8600 labelled"])
one("factual","What is the input image width in the Tin experiment?",b,1,1,"192 pixels")
one("paraphrase","How was Copper's quality measure constructed so that common classes did not dominate?",a,2,1,"mean of the individual class F1 scores")
one("paraphrase","How did Tin prevent closely related images leaking across partitions?",b,2,1,"same specimen in a single split")
table("What is the resize width in configuration MC-19?",c,3,"224 px")
one("ocr","How many epochs did experiment TN-441 complete?",d,2,0,"47 training epochs")
compare("Compare the held-out test macro F1 scores for Copper and Tin.",a,2,0,"0.78",b,2,0,"0.84")
one("followup","And what augmentation did it use during training?",b,1,2,"random crops",previous="What test score did Tin achieve?",scope=(a,b))
neg("What test macro F1 did Copper obtain under a different microscope?",a,b,note="The reported same-domain score does not establish cross-microscope performance.")
neg("How many seconds of wall-clock training did TN-441 need?",d,note="Epoch count is not elapsed time.")

# 8. Workplace logistics
a=doc("Flint_Store_Inventory_Policy","Flint supply store | Inventory policy",
 ("Ordering",["The Flint store replenishes standard consumables when its remaining stock reaches 26 units.",
 "A Flint purchase request for fewer than 9 units can be approved by the shift supervisor.",
 "The Flint store tracks returned items separately until their condition is checked."]),
 ("Receiving and reconciliation",["Flint performs a physical inventory reconciliation every 14 days. The receiving ledger is checked before discrepancies are reported.",
 "If an incoming package lacks a purchase reference, Flint places it in the unassigned receiving area.",
 "A discrepancy that cannot be resolved is forwarded to the inventory coordinator."]))
b=doc("Slate_Store_Inventory_Policy","Slate supply store | Inventory policy",
 ("Ordering",["The Slate store replenishes standard consumables when its remaining stock reaches 41 units.",
 "A Slate purchase request for fewer than 15 units may be approved by the shift supervisor.",
 "Returned Slate items are held separately until inspection."]),
 ("Receiving and reconciliation",["Slate performs a physical inventory reconciliation every 28 days. Receiving slips are compared with the ledger.",
 "If an incoming package lacks a purchase reference, Slate asks the originating department to establish the reference before accepting delivery.",
 "The Slate coordinator reviews unresolved discrepancies."]))
c=doc("Store_Bin_Assignment","Supply stores | Bin assignment",
 ("Bin reference",["The storage bin code refers to a physical location. A bin's maximum load is not an ordering threshold.",
 "The listed shelf count excludes any temporary storage boxes."]),
 ("Bin table",["Use the exact bin identifier from the location label."]),
 table=[["Bin","Maximum load","Shelf count"],["BIN-61","42 kg","3 shelves"],["BIN-62","67 kg","5 shelves"],["BIN-63","81 kg","4 shelves"],["BIN-64","53 kg","6 shelves"]])
d=doc("Flint_Receiving_Slip","Flint store | Receiving slip",
 ("Delivery reference",["The receiving slip FS-930 relates to a shipment of protective sleeves. The clerk checked the outer packaging.",
 "The shipment's invoice was forwarded to the accounts team."]),
 ("Receiving confirmation",["The receiving clerk accepted 73 undamaged protective sleeves. Damaged packages were counted separately.",
 "The slip was signed after the accepted quantity was transferred to storage."]),scan=True)
one("factual","For purchase requests of how many units may the Flint shift supervisor approve the request?",a,1,1,"fewer than 9 units")
one("factual","How often does Slate perform physical inventory reconciliation?",b,2,0,"28 days")
one("paraphrase","Where does Flint put a delivery if its purchase reference is missing?",a,2,1,"unassigned receiving area")
one("paraphrase","What does Slate require before taking in a delivery without a purchase reference?",b,2,1,"establish the reference")
table("What maximum load does bin BIN-63 support?",c,3,"81 kg")
one("ocr","How many undamaged sleeves were accepted on slip FS-930?",d,2,0,"73 undamaged protective sleeves")
compare("Compare the stock levels that trigger replenishment of standard consumables at Flint and Slate.",a,1,0,"26 units",b,1,0,"41 units")
one("followup","How often does it reconcile physical inventory?",a,2,0,"14 days",previous="What stock level triggers replenishment at Flint?",scope=(a,b))
neg("What is Flint's purchasing budget in credits for the current year?",a,b,note="Quantity-based approval rules are not a budget.")
neg("What unit price did the sleeves on FS-930 cost?",d,note="Invoice is not supplied; accepted quantity cannot establish the price.")

# 9. Fictional financial records
a=doc("Opal_Arts_Trust_Report","Opal arts trust | Simulated operating report",
 ("Reporting period",["Opal reported 7.8 million credits in programme income for fiscal 2025. All values use a fictional accounting unit.",
 "The Opal 2025 total operating expenses were 5.2 million credits. Restricted donations are tracked in a separate reconciliation.",
 "Opal recorded 63 completed community sessions during the year."]),
 ("Operations and outlook",["The Opal board earmarked 1.4 million credits for venue improvements in fiscal 2026. This allocation is not expenditure already incurred.",
 "Opal moved registration to a single central desk so that applicants no longer submitted forms to each venue.",
 "No external audit opinion is presented in this teaching document."]))
b=doc("Pearl_Arts_Trust_Report","Pearl arts trust | Simulated operating report",
 ("Reporting period",["Pearl reported 9.6 million credits in programme income for fiscal 2025. Values use fictional accounting units.",
 "The Pearl 2025 total operating expenses were 6.7 million credits. Restricted donations are tracked outside this total.",
 "Pearl recorded 91 completed community sessions during the year."]),
 ("Operations and outlook",["The Pearl board earmarked 2.3 million credits for venue improvements in fiscal 2026. Actual payments will be reported later.",
 "Pearl introduced a mobile registration desk that visits venues in turn instead of requiring applicants to travel to headquarters.",
 "The Pearl 2026 participation target is not available in this report."]))
c=doc("Arts_Programme_Grant_Register","Arts trusts | Grant allocation register",
 ("Register notes",["The register gives the initial approved allocation and delivery window for fictional programme grants.",
 "The allocation is an authorization, not a statement of cash paid. Each grant has a separate code."]),
 ("Grant table",["Grant codes identify separate projects."]),
 table=[["Grant","Approved allocation","Delivery window"],["AG-31","72,000 credits","5 months"],["AG-32","86,000 credits","8 months"],["AG-33","94,000 credits","11 months"],["AG-34","65,000 credits","7 months"]])
d=doc("Opal_Public_Session_Minutes","Opal arts trust | Session minutes",
 ("Public session",["Meeting OP-404 reviewed venue registration arrangements. The minutes list discussion topics rather than detailed financial transactions.",
 "The committee asked the venue coordinator to collect feedback about check-in."]),
 ("Recorded decision",["The committee approved a pilot with 19 additional workshop sessions. The pilot would be reviewed after the next reporting cycle.",
 "The committee did not fix a venue improvement payment date."]))
one("factual","What were Opal's total operating expenses in fiscal 2025?",a,1,1,"5.2 million credits")
one("factual","How many community sessions did Pearl complete in fiscal 2025?",b,1,2,"91 completed")
one("paraphrase","How did Opal remove the need to register separately at individual venues?",a,2,1,"single central desk")
one("paraphrase","What amount has Pearl set aside, not spent yet, for upgrading venues in fiscal 2026?",b,2,0,"2.3 million credits")
table("What was the approved allocation for grant AG-32?",c,2,["86,000 credits","86000 credits"])
one("factual","How many additional workshop sessions did committee OP-404 approve in the pilot?",d,2,0,"19 additional workshop sessions")
compare("Compare programme income for Opal and Pearl in fiscal 2025.",a,1,0,"7.8 million credits",b,1,0,"9.6 million credits")
one("followup","And what did it earmark for venue improvements in fiscal 2026?",a,2,0,"1.4 million credits",previous="What programme income did Opal report in fiscal 2025?",scope=(a,b))
neg("What was Pearl's actual amount paid for venue improvements during fiscal 2026?",a,b,note="Planned allocation is not actual payments.")
neg("What is the amount of restricted donations received by Opal in fiscal 2025?",a,b,note="Restricted donations are tracked separately without amount.")

# 10. Facilities
a=doc("Cobalt_Community_Hall_Rules","Cobalt community hall | Facility rules",
 ("Booking and layout",["Cobalt Hall has a seating capacity of 84 people in its standard layout.",
 "A Cobalt booking can be made up to 42 days ahead of the requested date. New requests are processed during office hours.",
 "Equipment reservations do not extend the hall booking."]),
 ("Handover and amendments",["Cobalt renters must return the room key to the concierge before leaving the building.",
 "A Cobalt booking can be cancelled without a fee up to 72 hours before its start time.",
 "The hall's chairs must be stacked in the marked storage recess at handover."]))
b=doc("Indigo_Community_Hall_Rules","Indigo community hall | Facility rules",
 ("Booking and layout",["Indigo Hall has a seating capacity of 116 people in its standard layout.",
 "An Indigo booking can be made up to 63 days ahead of the requested date. Requests are confirmed by email.",
 "Indigo renters must request portable display equipment separately."]),
 ("Handover and amendments",["Indigo renters return their room key through the electronic key cabinet next to the exit.",
 "An Indigo booking can be cancelled without a fee up to 96 hours before its start time.",
 "Portable tables must be returned to the marked storage area."]))
c=doc("Community_Hall_Equipment_List","Community halls | Equipment register",
 ("Using the table",["Equipment kits can be reserved separately from either hall. The refundable deposit is not a rental charge.",
 "The kit count is the number of items supplied together."]),
 ("Equipment reference",["Use the kit code stated in the confirmation email."]),
 table=[["Kit","Number supplied","Refundable deposit"],["EQ-71","6 panels","20 credits"],["EQ-72","9 panels","35 credits"],["EQ-73","12 panels","50 credits"],["EQ-74","4 panels","15 credits"]])
d=doc("Indigo_Event_Completion_Record","Indigo Hall | Event completion record",
 ("Booking identification",["Completion record IH-807 is associated with an evening community booking. The supervisor checked the building at handover.",
 "The booking confirmation and payment receipt are stored in different files."]),
 ("Handover observations",["The supervisor counted 104 occupied seats shortly before the event ended.",
 "Four empty equipment cases were returned to the storage area. No attendance fee was recorded on this form."]))
one("factual","How far in advance may Cobalt Hall be booked?",a,1,1,"42 days")
one("factual","How early must an Indigo booking be cancelled to avoid a fee?",b,2,1,"96 hours")
one("paraphrase","Who receives Cobalt renters' keys when they finish using the premises?",a,2,0,"concierge")
one("paraphrase","How do people using Indigo give back the key when they go home?",b,2,0,"electronic key cabinet")
table("What is the refundable deposit for equipment kit EQ-72?",c,2,"35 credits")
one("factual","How many occupied seats did the IH-807 supervisor count?",d,2,0,"104 occupied seats")
compare("Compare the standard seating capacity of Cobalt Hall and Indigo Hall.",a,1,0,"84 people",b,1,0,"116 people")
one("followup","And how far ahead can I book it?",b,1,1,"63 days",previous="What is the Indigo Hall seating capacity?",scope=(a,b))
neg("What is the hourly rental price for Cobalt Hall?",a,b,note="Cancellation windows and capacities do not give rental price.")
neg("How much did attendees pay for the booking IH-807?",d,note="Receipt is separate and the attendance fee is not recorded.")

if __name__=="__main__":
    from collections import Counter
    print(len(DOCS),len(CASES),Counter(c["category"] for c in CASES))
