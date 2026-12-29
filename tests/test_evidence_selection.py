"""Regression tests for v1.2 evidence boundaries, table context and ID selection."""
import json

import pytest

from documind.config import Settings
from documind.evidence import evidence_units, explicitly_missing, matches_answer_shape
from documind.models import OllamaGenerator
from documind.types import Chunk, Hit
from documind.verification import locate_quote

def hit(text, name="manual.pdf", id="c1"):
    return Hit(Chunk(id,"d"+id,name,1,text,0,len(text)),.9,1,.1,.9)

def test_wrapped_sentences_and_exact_offsets():
    text = ("Model | Report\n\nExperimental design\n\nData was split chronologically. "
            "The random seed for model\ninitialization was 37. "
            "Missing readings were marked separately.\n\nReport | 1 / 3")
    units = evidence_units(text)
    quotes = [u.quote for u in units]
    assert "The random seed for model initialization was 37." in quotes
    assert "The random seed for model" not in quotes
    assert "Model | Report" not in quotes
    assert not any("Report | 1 / 3" == q for q in quotes)
    for quote in quotes:
        assert locate_quote(text, quote) is not None

def test_table_rows_have_header_without_citing_duplicate_layout():
    text = ("Register | Calibration\n\nSensor ID Interval Drift limit\n\n"
            "Delta-8 30 days 0.5 percent\n\nTable:\nSensor ID | Interval | Drift limit\n"
            "Delta-8 | 30 days | 0.5 percent")
    row, = evidence_units(text)
    assert row.quote == "Delta-8 | 30 days | 0.5 percent"
    assert row.context == "Table columns: Sensor ID | Interval | Drift limit"
    assert locate_quote(text,row.quote)

def test_nearby_sentence_context_does_not_change_literal_quote():
    text = ("After three consecutive failed badge scans, the reader locks temporarily. "
            "The staff member\nmust contact reception for assistance.")
    a,b = evidence_units(text)
    assert a.quote in b.context
    assert b.quote == "The staff member must contact reception for assistance."
    assert locate_quote(text,b.quote)

def test_select_known_id_and_ignore_model_text(monkeypatch):
    generator = OllamaGenerator(Settings(profile="standard"))
    source = hit("The battery capacity is 4500 mAh.")
    monkeypatch.setattr(generator,"_chat",lambda *args: '{"claims":[{"evidence_id":"E1","text":"9999 mAh"}]}')
    claim, = generator.generate("What is the battery capacity?",[source])
    assert claim.text == source.chunk.text
    assert claim.evidence[0].chunk_id == source.chunk.id
    assert "9999" not in claim.text

@pytest.mark.parametrize("payload", ['{"evidence_ids":["E99"]}',
    '{"evidence_ids":["E1","E99"]}', '{"evidence_ids":"E1"}', '[]', 'invalid JSON',
    '{"evidence_ids":[]}', '{"evidence_ids":["E1","E1","E1","E1","E1"]}'])
def test_invalid_unknown_and_empty_selection_refused(monkeypatch,payload):
    generator = OllamaGenerator(Settings(profile="standard"))
    monkeypatch.setattr(generator,"_chat",lambda *args:payload)
    assert generator.generate("What is the battery capacity?",
                              [hit("The battery capacity is 4500 mAh.")]) == []

def test_explicit_missing_information_filtered_but_yes_no_preserved(monkeypatch):
    source = hit("The guide does not prescribe a maximum number of API calls per minute.")
    generator = OllamaGenerator(Settings(profile="standard"))
    monkeypatch.setattr(generator,"_chat",lambda *args: '{"evidence_ids":["E1"]}')
    assert not generator.generate("How many requests per minute does the API allow?",[source])
    assert generator.generate("Does the guide prescribe a maximum number of API calls?",[source])
    assert not explicitly_missing("The sensor is not waterproof.", "Is the sensor waterproof?")

def test_neural_relevance_floor_and_context_in_candidate_ranking(monkeypatch):
    class Scorer:
        def scores(self,question,views):
            assert question == "Which inspection month is listed?"
            assert any("Table columns: Instrument | Inspection month" in h.chunk.text for h in views)
            return [.01 if "Unrelated" in h.chunk.text else .95 for h in views]
    generator = OllamaGenerator(Settings(profile="standard"),Scorer())
    source = hit("Unrelated sentence discusses gardening.\n\nTable:\n"
                 "Instrument | Inspection month\nREF-308 | September")
    monkeypatch.setattr(generator,"_chat",lambda *args: '{"evidence_ids":["E1"]}')
    claim, = generator.generate("Which inspection month is listed?", [source])
    assert claim.text == "REF-308 | September"

def test_history_and_comparison_scope_are_separate_fields(monkeypatch):
    generator = OllamaGenerator(Settings(profile="standard"))
    def chat(messages):
        data = json.loads(messages[1]["content"])
        assert data["question"] == "And its return period?"
        assert data["previous_question"] == "What is the warranty?"
        assert data["scope"] == "manual.pdf only."
        return '{"evidence_ids":["E1"]}'
    monkeypatch.setattr(generator,"_chat",chat)
    result = generator.generate("And its return period?\nPrevious question for reference: "
        "What is the warranty?\nAnswer for the document manual.pdf only.",
        [hit("The return period is 30 calendar days.")])
    assert result[0].text == "The return period is 30 calendar days."

def test_duration_and_count_shape_guard():
    assert matches_answer_shape("What is the visit duration?", "Visitors may stay for up to 90 minutes.")
    assert not matches_answer_shape("What is the visit duration?", "Reception records visitor names.")
    assert matches_answer_shape("How long is the key remembered?", "The key is remembered for 36 hours.")
    assert matches_answer_shape("How often is the report published?", "The report is published monthly.")
    assert matches_answer_shape("How many units were installed?", "A total of 740 units were installed.")
    assert not matches_answer_shape("How many units were installed?", "Units were installed.")
    assert matches_answer_shape("Does the return period depend on the type?", "The return period depends on the item type.")

def test_shape_guard_prevents_value_free_candidate(monkeypatch):
    generator = OllamaGenerator(Settings(profile="standard"))
    source = hit("Visitors may stay for up to 90 minutes. Reception records visitor names.")
    def chat(messages):
        data = json.loads(messages[1]["content"])
        assert len(data["evidence"]) == 1
        assert "90 minutes" in data["evidence"][0]["quote"]
        return '{"evidence_ids":["E1"]}'
    monkeypatch.setattr(generator,"_chat",chat)
    assert "90 minutes" in generator.generate("What is the visit duration?", [source])[0].text

def test_single_fact_drops_extra_selected_ids(monkeypatch):
    generator = OllamaGenerator(Settings(profile="standard"))
    source = hit("The charger uses a USB-C cable. The package includes a USB-A cable.")
    monkeypatch.setattr(generator,"_chat",lambda *args: '{"evidence_ids":["E1","E2"]}')
    claims = generator.generate("Which cable does the charger use?", [source])
    assert len(claims) == 1 and "USB-C" in claims[0].text

def test_short_serialized_table_row_is_citable_but_not_partial():
    text = "Table:\nItem | Qty\nBlue | 12\nGreen | 18"
    assert locate_quote(text,"Blue | 12")
    assert locate_quote("Blue | 123","Blue | 12") is None
    assert locate_quote("a sentence with Blue | 12 inside","Blue | 12") is None
    assert locate_quote("The number 12 is present.","12") is None

def test_explicit_rate_requires_rate_not_body_size():
    assert matches_answer_shape("How many requests per minute are allowed?", "The quota is 40 requests per minute.")
    assert matches_answer_shape("How many requests per minute are allowed?", "The quota is 40 requests/min.")
    assert not matches_answer_shape("How many requests per minute are allowed?", "The body size is 2 MiB.")

def test_lexical_field_dominance_for_explicit_quantities(monkeypatch):
    generator = OllamaGenerator(Settings(profile="standard"))
    source = hit("A supervised visitor session may last 90 minutes. "
                 "The visitor entry register is retained for 120 days.")
    def chat(messages):
        data = json.loads(messages[1]["content"])
        assert len(data["evidence"]) == 1
        assert "90 minutes" in data["evidence"][0]["quote"]
        return '{"evidence_ids":["E1"]}'
    monkeypatch.setattr(generator,"_chat",chat)
    assert generator.generate("What is the supervised visitor session duration?",[source])

def test_explicit_absence_can_be_selected_as_refusal(monkeypatch):
    generator = OllamaGenerator(Settings(profile="standard"))
    source = hit("The maximum request body size is 2 MiB. "
                 "The guide does not specify the requests per minute quota.")
    def chat(messages):
        data = json.loads(messages[1]["content"])
        assert len(data["evidence"]) == 1
        assert data["evidence"][0]["availability"] == "explicitly missing"
        return '{"evidence_ids":["E1"]}'
    monkeypatch.setattr(generator,"_chat",chat)
    assert not generator.generate("How many requests per minute are allowed?",[source])
