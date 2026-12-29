"""Regression cases based on the synthetic handbook/operations evaluation failures."""
import os
from pathlib import Path

import pytest

from documind.config import Settings
from documind.lexical import numbers
from documind.models import Entailment, Reranker
from documind.types import Chunk, Claim, Evidence, Hit
from documind.verification import Verifier
from conftest import pdf_bytes

BOREAL = (
    "Boreal B4 | Connectivity\n\nBoreal B4 uses Bluetooth 5.2 and supports the Glacier mobile app.\n\n"
    "The water resistance rating is IP68.\n\nThe operating temperature range is -10 to 45 degrees Celsius.\n\n"
    "The internal storage capacity is 128 GB."
)
AURORA = (
    "Aurora A2 | Connectivity\n\nAurora A2 uses Bluetooth 5.3 and supports the Nimbus mobile app.\n\n"
    "The water resistance rating is IP67.\n\nThe operating temperature range is 0 to 40 degrees Celsius.\n\n"
    "The internal storage capacity is 64 GB."
)
WARRANTY = (
    "Boreal B4 | Product handbook\n\nThe Boreal B4 battery capacity is 5200 mAh.\n\n"
    "The Boreal B4 operating time is 24 hours per charge.\n\nThe device is compatible with USB-C charging.\n\n"
    "It weighs 215 grams and includes a one-year hardware warranty."
)
NIMBUS = (
    "Nimbus | Backup policy\n\nThe backup process runs every 6 hours.\n\n"
    "Backup snapshots are stored for 30 days.\n\nThe recovery time objective is 4 hours.\n\n"
    "The recovery point objective is 1 hour."
)
CONTEXT_CASES = [
    (BOREAL, "Boreal B4 has a water resistance rating of IP68.", "The water resistance rating is IP68."),
    (BOREAL, "Boreal B4 has an IP68 water resistance rating.", "The water resistance rating is IP68."),
    (AURORA, "The Aurora internal storage capacity is 64 GB.", "The internal storage capacity is 64 GB."),
    (WARRANTY, "Boreal B4's warranty duration is 1 year for hardware.",
     "It weighs 215 grams and includes a one-year hardware warranty."),
    (WARRANTY, "Boreal B4's warranty duration is 1 year.",
     "It weighs 215 grams and includes a one-year hardware warranty."),
]


def hit_for(text):
    return Hit(Chunk("chunk1", "document1", "synthetic.pdf", 1, text, 0, len(text)), .9, 1, .04, .9)


class ContextModelStub:
    """Known behavior only; the real model is tested separately."""
    def score(self, premise, hypothesis):
        if "Boreal B4" in premise and "Boreal B4" in hypothesis:
            return .97
        if "Aurora A2" in premise and "Aurora" in hypothesis:
            return .97
        return .02


@pytest.fixture
def context_verifier():
    return Verifier(Settings(profile="standard"), ContextModelStub())


def test_number_word_and_identifier_normalization():
    assert numbers("one-year") == numbers("1 year") == {"1"}
    assert numbers("IP68") == {"ip68"}
    assert numbers("IP67") != numbers("IP68")
    assert numbers("twenty-one years") != numbers("1 year")
    assert numbers("one hundred years") != numbers("1 year")


@pytest.mark.parametrize("passage,text,quote", CONTEXT_CASES)
def test_local_context_regression(context_verifier, passage, text, quote):
    hit = hit_for(passage)
    result = context_verifier.verify(Claim(text, [Evidence(hit.chunk.id, quote)]), [hit])
    assert result.status == "supported", result
    assert result.reason == "NLI entailment with same-chunk context"
    c = result.citations[0]
    assert c.quote == quote and c.passage[c.start:c.end] == quote


def test_numeric_guard_not_relaxed_by_context(context_verifier):
    hit = hit_for(BOREAL)
    claim = Claim("Boreal B4 has an IP67 water resistance rating.",
                  [Evidence(hit.chunk.id, "The water resistance rating is IP68.")])
    rejected = context_verifier.verify(claim, [hit])
    assert rejected.status == "unsupported"
    assert "number absent" in rejected.reason
    assert context_verifier.repair_citation(claim, rejected, [hit]) is None


def test_context_does_not_import_numbers_from_neighboring_sentences(context_verifier):
    hit = hit_for(NIMBUS)
    result = context_verifier.verify(Claim("The recovery point objective is 4 hours.",
        [Evidence(hit.chunk.id, "The recovery point objective is 1 hour.")]), [hit])
    assert result.status == "unsupported"  # 4 is elsewhere in the passage, not this quote.


def test_repair_resolves_wrong_sentence_in_same_chunk(context_verifier):
    hit = hit_for(NIMBUS)
    claim = Claim("The recovery point objective is 1 hour.",
                  [Evidence(hit.chunk.id, "The recovery time objective is 4 hours.")])
    original = context_verifier.verify(claim, [hit])
    assert original.status == "unsupported"
    result = context_verifier.repair_citation(claim, original, [hit])
    assert result is not None and result.status == "supported"
    assert result.citations[0].quote == "The recovery point objective is 1 hour."
    assert result.reason.startswith("Corrected same-chunk citation")


def test_no_repair_for_fabricated_evidence_or_outside_chunk(context_verifier):
    hit = hit_for(NIMBUS)
    fake = Claim("The recovery point objective is 1 hour.", [Evidence(hit.chunk.id, "A fabricated sentence.")])
    assert context_verifier.repair_citation(fake, context_verifier.verify(fake, [hit]), [hit]) is None
    wrong_chunk = hit_for("The recovery time objective is 4 hours.")
    actual = Hit(Chunk("other", "other-document", "other.pdf", 1, NIMBUS, 0, len(NIMBUS)), .9, 1, .04, .9)
    claim = Claim("The recovery point objective is 1 hour.",
                  [Evidence(wrong_chunk.chunk.id, wrong_chunk.chunk.text)])
    result = context_verifier.verify(claim, [wrong_chunk, actual])
    assert context_verifier.repair_citation(claim, result, [wrong_chunk, actual]) is None


def test_near_identical_numeric_field_conflict(context_verifier):
    # NLI can be confidently wrong about similar field names.
    class OverconfidentModel:
        def score(self, premise, hypothesis):
            return .991
    verifier = Verifier(Settings(profile="standard"), OverconfidentModel())
    hit = hit_for(NIMBUS)
    false_claim = Claim("The recovery point objective is 4 hours.",
                        [Evidence(hit.chunk.id, "The recovery time objective is 4 hours.")])
    result = verifier.verify(false_claim, [hit])
    assert result.status == "unsupported"
    assert "conflicting numeric value" in result.reason
    assert verifier.repair_citation(false_claim, result, [hit]) is None
    true_claim = Claim("The recovery point objective is 1 hour.",
                       [Evidence(hit.chunk.id, "The recovery point objective is 1 hour.")])
    assert verifier.verify(true_claim, [hit]).status == "supported"


def test_questions_not_factual_claims(context_verifier):
    hit = hit_for(NIMBUS)
    result = context_verifier.verify(Claim("How frequently does the backup process run?",
         [Evidence(hit.chunk.id, "The backup process runs every 6 hours.")]), [hit])
    assert result.status == "unsupported"
    assert "not a factual claim" in result.reason


@pytest.mark.parametrize("quote,score,expected", [
    ("The backup process runs every 6 hours.", .99, True),
    ("Backup snapshots are stored for 30 days.", .99, False),
    ("The backup process runs every 6 hours.", .5, False),
])
def test_frequency_echo_recovery(engine, monkeypatch, quote, score, expected):
    engine.ingest("nimbus.pdf", pdf_bytes(NIMBUS))
    engine.settings.profile = "standard"
    question = "How frequently does the backup process run?"
    monkeypatch.setattr(engine.retriever.reranker, "scores",
                        lambda q, hits: [score if h.chunk.text == quote else 1.0 for h in hits])
    def generate(q, hits):
        selected = next(h for h in hits if quote in h.chunk.text)
        return [Claim(question, [Evidence(selected.chunk.id, quote)])]
    monkeypatch.setattr(engine.generator, "generate", generate)
    answer = engine.ask(question)
    assert answer.refused is not expected, answer
    if expected:
        assert "6 hours" in answer.answer
        assert answer.rejected_claims[0].text == question


@pytest.mark.neural
@pytest.mark.skipif(os.getenv("DOCUMIND_RUN_NEURAL") != "1", reason="Requires downloaded neural models")
def test_real_contextual_nli_regressions():
    """Replay actual generated claims with the real local NLI model."""
    settings = Settings(profile="standard")
    verifier = Verifier(settings, Entailment(settings))
    for passage, text, quote in CONTEXT_CASES:
        hit = hit_for(passage)
        result = verifier.verify(Claim(text, [Evidence(hit.chunk.id, quote)]), [hit])
        assert result.status == "supported", (text, result)
        assert result.entailment >= settings.entailment_threshold
    # Verify the neural sentence relevance used by the frequency recovery.
    hit = hit_for("The backup process runs every 6 hours.")
    relevance = Reranker(settings).scores("How frequently does the backup process run?", [hit])[0]
    assert relevance >= .8, relevance
    # Two high-risk near-neighbor claims must be rejected despite neural confidence.
    hit = hit_for(NIMBUS)
    bad = Claim("The recovery point objective is 4 hours.",
                [Evidence(hit.chunk.id, "The recovery time objective is 4 hours.")])
    assert verifier.verify(bad, [hit]).status == "unsupported"
    hit = hit_for(BOREAL)
    bad = Claim("Aurora A2 has an internal storage capacity of 128 GB.",
                [Evidence(hit.chunk.id, "The internal storage capacity is 128 GB.")])
    assert verifier.verify(bad, [hit]).status == "unsupported"

