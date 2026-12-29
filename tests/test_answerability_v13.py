"""Adversarial, dataset-independent checks for question-conditioned reading."""
import json
import pytest
from documind.answering import VerifiedAnswerGenerator,literal_span,span_agrees
from documind.config import Settings
from documind.evidence import EvidenceUnit
from documind.question_policy import Question,compatibility,table_cell
from documind.types import Chunk,Hit

def hit(text,name="source.pdf",page=1,ident="d"):
    return Hit(Chunk(f"{ident}-{page}",ident,name,page,text,0,len(text)),.9,1,.1,.9)

def reason(q,quote,context="",source="source.pdf"):
    return compatibility(Question.parse(q),EvidenceUnit(quote,context),source)[1]

def generator():
    return VerifiedAnswerGenerator(Settings(profile="standard"))

def test_literal_answer_span_boundaries():
    assert literal_span("45 days","The interval is 45 days.")
    assert not literal_span("45","The interval is 145 days.")
    assert not literal_span("fifty","The interval is 45 days.")
    assert not span_agrees("1.5 hours","15 hours")
    assert span_agrees("18 months","The warranty lasts 18 months.")

@pytest.mark.parametrize("q,quote",[
    ("How long is the battery charging time in minutes?","The sensor samples at 45 Hz."),
    ("What is the maximum wireless range in metres?","The battery holds 4000 mAh."),
    ("What is the total tank capacity in litres?","The tank is 68 percent full."),
    ("What is the actual FY2030 capital expenditure?","The planned capital budget is 5 million credits for FY2030."),
    ("What is the transformer model's test accuracy?","The gradient-boosted model scored 89 percent."),
    ("What is the average parking fee per hour?","The policy covers access rather than parking."),
    ("What is the exact ROUGE score?","The model was trained for 52 epochs."),
    ("What is the hardware warranty period?","Items may be returned within 30 days."),
    ("What date is the next inspection scheduled for?","Inspection date: 4 April 2025."),
    ("What is the next West Park inspection date?","The next scheduled East Park inspection is 5 May 2025."),
])
def test_nearby_wrong_attributes_rejected(q,quote):
    assert reason(q,quote) is not None

@pytest.mark.parametrize("q,quote",[
    ("What is the battery charging time in minutes?","Charging takes 45 minutes."),
    ("What is the maximum wireless range in metres?","The wireless range is 30 metres."),
    ("What is the actual FY2030 capital expenditure?","Actual capital expenditure for FY2030 was 5 million credits."),
    ("What is the transformer model's test accuracy?","The transformer model scored 89 percent."),
    ("What is the exact ROUGE score?","The ROUGE score was 0.41."),
    ("What is the hardware warranty period?","The hardware warranty lasts 18 months."),
    ("What date is the next inspection scheduled for?","The next inspection is scheduled for 4 May 2025."),
])
def test_correct_attributes_retained(q,quote):
    assert reason(q,quote) is None

def test_table_route_and_column_exact_binding(monkeypatch):
    source=hit("Table:\nInstrument ID | Calibration interval | Price\nAX-7 | 45 days | 100 credits\nAX-8 | 30 days | 80 credits")
    gen=generator()
    monkeypatch.setattr(gen,"_chat",lambda *a: pytest.fail("Unique row/column lookup must not need model"))
    v=gen.generate("What is the calibration interval for AX-7?",[source])
    assert len(v)==1 and "AX-7 | 45 days" in v[0].text
    assert gen.last_trace[-1]["span"]=="45 days"
    v=gen.generate("What is the purchase price of AX-8?",[source])
    assert "AX-8 | 30 days | 80 credits" in v[0].text
    assert gen.last_trace[-1]["span"]=="80 credits"
    assert not gen.generate("What is the warranty period for AX-7?",[source])

def test_table_identifiers_not_satisfied_by_filename():
    unit=EvidenceUnit("AX-8 | July","Table columns: Instrument ID | Inspection month")
    assert table_cell(Question.parse("Which inspection month for AX-7?"),unit)[1]

def test_comparison_scope_requires_local_identifier():
    q=Question.parse("Compare the warranty periods for AX-7 and BX-8.\nAnswer for the document AX-7_Manual.pdf only.")
    assert q.requested_codes()=={"ax-7"}
    assert compatibility(q,EvidenceUnit("The AX-7 warranty lasts 24 months."),"AX-7_Manual.pdf")[1] is None

def test_followup_prior_subject_and_current_field():
    q=Question.parse("And its return period?\nPrevious question for reference: What is the Rowan R9 hardware warranty?")
    assert "Rowan R9" in q.ranking_query and "warranty" not in q.ranking_query
    assert not q.multiple
    assert compatibility(q,EvidenceUnit("The Rowan R9 warranty lasts 18 months."),"Rowan_R9.pdf")[1]
    assert compatibility(q,EvidenceUnit("Unused Rowan R9 units may be returned within 30 days."),"Rowan_R9.pdf")[1] is None

def test_invalid_reader_output_fail_closed(monkeypatch):
    gen=generator()
    monkeypatch.setattr(gen,"_chat",lambda *a:'{"answers":[{"id":"E99","span":"99 days"}]}')
    assert not gen.generate("What is the interval?",[hit("This interval is 45 days.")])
    assert "malformed" in gen.last_trace[-1]["decision"]

def test_independent_check_must_agree(monkeypatch):
    gen=generator()
    calls=iter(['{"answers":[{"id":"E1","span":"45 days"}]}','{"span":"10 days"}'])
    monkeypatch.setattr(gen,"_chat",lambda *a:next(calls))
    assert not gen.generate("What is the interval?",[hit("The first interval is 45 days and the second is 10 days.")])
    assert any("disagree" in x["decision"] for x in gen.last_trace)

def test_independent_check_rejects_related_quote(monkeypatch):
    gen=generator()
    calls=iter(['{"answers":[{"id":"E1","span":"4000 mAh"}]}','{"span":""}'])
    monkeypatch.setattr(gen,"_chat",lambda *a:next(calls))
    assert not gen.generate("What is the maximum operating speed?",[hit("The battery capacity is 4000 mAh.")])
    assert any("invalid span" in x["decision"] for x in gen.last_trace)

def test_answer_span_is_not_generated_prose(monkeypatch):
    gen=generator()
    calls=iter(['{"answers":[{"id":"E1","span":"45 days"}]}','{"span":"45 days"}'])
    monkeypatch.setattr(gen,"_chat",lambda *a:next(calls))
    claim,=gen.generate("What is the interval?",[hit("The maintenance interval is 45 days.")])
    assert claim.text=="The maintenance interval is 45 days."
    assert gen.last_trace[-1]["decision"]=="accepted"

def test_verified_alternative_not_unchecked_fallback(monkeypatch):
    gen=generator()
    calls=iter(['{"answers":[{"id":"E1","span":"45 days"}]}','{"span":""}','{"span":"30 days"}'])
    monkeypatch.setattr(gen,"_chat",lambda *a:next(calls))
    source=hit("The calibration interval is 45 days. The replacement interval is 30 days.")
    # Generator ranking for a generic "interval" has stable sentence order.
    claim,=gen.generate("What is the interval?",[source])
    assert "30 days" in claim.text
    assert gen.last_trace[-1]["stage"]=="independent_check"

def test_empty_reader_refuses_without_alternate(monkeypatch):
    gen=generator()
    calls=[]
    def chat(*args):
        calls.append(args)
        return '{"answers":[]}'
    monkeypatch.setattr(gen,"_chat",chat)
    assert not gen.generate("What is the speed?",[hit("The battery capacity is 4500 mAh.")])
    assert len(calls)==1

def test_diversity_preserves_retrieved_page_candidates():
    gen=VerifiedAnswerGenerator(Settings(profile="standard",answer_reader_top_n=3))
    a=hit("The temperature is 20 degrees. The temperature is 21 degrees. The temperature is 22 degrees.",page=1)
    b=hit("A climatic measurement was performed at noon.",page=2)
    result=gen.candidates(Question.parse("What is the temperature?"),[a,b])
    assert {c.hit.chunk.page for c in result}=={1,2}

def test_named_measure_and_method_are_not_generic_related_steps():
    assert reason("What mathematical measure compares two vector representations?",
                  "Students compare each sequence with a mean-pooled vector.")
    assert reason("What mathematical measure compares two vector representations?",
                  "Pairs are scored using cosine similarity.") is None
    assert reason("What cryptographic method authenticates notifications?",
                  "Recipients verify signatures before processing events.")
    assert reason("What cryptographic method authenticates notifications?",
                  "Signatures are calculated with HMAC-SHA256.") is None

def test_plural_warranty_period_requires_duration():
    q="Compare the hardware warranty periods."
    assert reason(q,"The manufacturer makes no guarantee under field conditions.")
    assert reason(q,"The hardware warranty lasts 24 months.") is None

def test_unique_relation_bound_candidate_uses_literal_reader_once(monkeypatch):
    gen=generator()
    calls=[]
    def chat(*args):
        calls.append(args)
        return '{"answers":[{"id":"E1","span":"5 million credits"}]}'
    monkeypatch.setattr(gen,"_chat",chat)
    c,=gen.generate("How much was earmarked for next year's capital spending?",
                    [hit("The planned capital budget is 5 million credits.")])
    assert "5 million credits" in c.text
    assert len(calls)==1 and "unique relation" in gen.last_trace[-1]["decision"]
