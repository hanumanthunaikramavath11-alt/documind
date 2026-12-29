import numpy as np
import pytest
from pydantic import ValidationError

from documind.config import Settings
from documind.models import HashEmbedder, OllamaGenerator
from documind.service import DocuMind, resolve_question
from documind.types import Claim, Evidence
from documind.verification import locate_quote
from conftest import pdf_bytes


def test_configuration_validation():
    with pytest.raises(ValidationError):
        Settings(chunk_words=20, overlap_words=20)


def test_embeddings_determinism_and_cosine():
    embedder = HashEmbedder()
    a = embedder.encode(["battery capacity", "battery capacity", "elephant migration"])
    assert np.allclose(np.linalg.norm(a, axis=1), 1)
    assert np.dot(a[0], a[1]) > np.dot(a[0], a[2])
    assert np.array_equal(a, embedder.encode(["battery capacity", "battery capacity", "elephant migration"]))


@pytest.mark.parametrize("mode", ["semantic", "hybrid"])
def test_retrieval(engine, mode):
    hits = engine.retriever.retrieve("Aurora battery capacity", mode=mode)
    assert hits[0].chunk.document_name == "aurora.pdf"
    assert hits[0].chunk.page == 1
    assert len(hits) == 4


def test_scoping(engine):
    boreal = next(d.id for d in engine.store.documents() if d.name == "boreal.pdf")
    assert all(h.chunk.document_id == boreal for h in engine.retriever.retrieve("battery", [boreal]))
    assert engine.retriever.retrieve("battery", []) == []
    with pytest.raises(ValueError, match="does not exist"):
        engine.ask("battery", document_ids=["invalid"])


def test_persistence_and_delete(engine, settings):
    before = engine.ask("Aurora battery capacity")
    reopened = DocuMind(settings)
    after = reopened.ask("Aurora battery capacity")
    assert before.answer == after.answer
    assert reopened.store.index.ntotal == 4
    doc_id = next(d.id for d in reopened.store.documents() if d.name == "aurora.pdf")
    assert reopened.delete(doc_id)
    assert reopened.store.index.ntotal == 2
    assert reopened.store.pdf(doc_id) is None
    assert not reopened.delete(doc_id)


def test_index_signature(engine, settings):
    settings.chunk_words = 50
    with pytest.raises(ValueError, match="different embedding"):
        DocuMind(settings)


def test_duplicate(engine):
    raw = pdf_bytes("Some completely new content with a short paragraph.")
    doc, duplicate = engine.ingest("one.pdf", raw)
    assert not duplicate
    same, duplicate = engine.ingest("two.pdf", raw)
    assert duplicate and same.id == doc.id and same.name == "one.pdf"


def test_cited_answer(engine):
    result = engine.ask("What is Aurora battery capacity?")
    assert not result.refused and "4500" in result.answer
    citation = result.claims[0].citations[0]
    assert citation.page == 1 and citation.document_name == "aurora.pdf"
    assert citation.passage[citation.start:citation.end] == citation.quote


def test_refusal(engine):
    assert engine.ask("Who won the 2030 chess championship?").refused
    assert engine.ask("battery capacity", document_ids=[]).refused


def test_comparison(engine):
    ans = engine.ask("Compare battery capacity", compare=True)
    assert not ans.refused and "4500" in ans.answer and "5200" in ans.answer
    with pytest.raises(ValueError, match="2–8"):
        engine.ask("Compare", compare=True, document_ids=[engine.store.documents()[0].id])


def test_incomplete_comparison(engine):
    engine.ingest("unrelated.pdf", pdf_bytes("Penguins migrate to colder regions."))
    assert engine.ask("Compare battery capacity", compare=True).refused


def test_followup():
    assert "Previous question" in resolve_question("What about its capacity?", ["Describe Boreal"])
    assert resolve_question("What is Paris?", ["Describe Boreal"]) == "What is Paris?"


def test_claim_verification(engine):
    assert engine.verify_claim("Aurora battery capacity is 4500 mAh.").status == "supported"
    assert engine.verify_claim("Aurora battery capacity is 9900 mAh.").status == "unsupported"


def test_fabricated_quote_and_id(engine):
    hit = engine.retriever.retrieve("Aurora battery capacity")[0]
    assert engine.verifier.verify(Claim("An incorrect quote.", [Evidence(hit.chunk.id, "An incorrect quote.")]),
                                  [hit]).status == "unsupported"
    assert engine.verifier.verify(Claim("Aurora battery capacity is 4500 mAh.",
                                       [Evidence("invalid", "Aurora battery capacity is 4500 mAh.")]),
                                  [hit]).status == "unsupported"
    assert "number absent" in engine.verifier.verify(Claim("Aurora battery capacity is 9900 mAh.",
                                       [Evidence(hit.chunk.id, hit.chunk.text)]), [hit]).reason


def test_whitespace_quote_offsets():
    assert locate_quote("First line\nsecond line here.", "First line second line here.") == (0, 28)
    assert locate_quote("First line second line here.", "first line second line here.") is None


def test_llm_json_alias_parsing(engine, monkeypatch):
    hit = engine.retriever.retrieve("Aurora battery capacity")[0]
    gen = OllamaGenerator(engine.settings)
    monkeypatch.setattr(gen, "_chat", lambda *args: '{"claims":[{"text":"Aurora battery capacity is 4500 mAh.","evidence_id":"E1"}]}')
    claim = gen.generate("capacity", [hit])[0]
    assert claim.evidence[0].chunk_id == hit.chunk.id
    monkeypatch.setattr(gen, "_chat", lambda *args: "invalid JSON")
    assert gen.generate("capacity", [hit]) == []

def test_quote_first_for_supported_incomplete_model_claim(engine, monkeypatch):
    from documind.types import VerifiedClaim, Citation
    original = engine.verifier.verify
    def incomplete(claim, hits):
        v = original(claim, hits)
        return VerifiedClaim("battery capacity", v.status, v.reason, v.citations, v.entailment)
    monkeypatch.setattr(engine.verifier, "verify", incomplete)
    ans = engine.ask("What is Aurora battery capacity?")
    assert "4500 mAh" in ans.answer and ans.claims[0].text == "battery capacity"


def test_standard_rag_verifies_generated_claims(engine, monkeypatch):
    # Use deterministic embeddings and mocked generation to isolate orchestration.
    engine.settings.profile = "standard"
    monkeypatch.setattr(engine.retriever.reranker, "scores", lambda q, hits: [1.0] * len(hits))
    def generate(q, hits):
        hit = next(h for h in hits if "Aurora battery capacity" in h.chunk.text)
        return [Claim("Aurora battery capacity is 4500 mAh.", [Evidence(hit.chunk.id, hit.chunk.text)]),
                Claim("Aurora battery capacity is 9999 mAh.", [Evidence(hit.chunk.id, hit.chunk.text)])]
    monkeypatch.setattr(engine.generator, "generate", generate)
    result = engine.ask("Aurora battery capacity?")
    assert not result.refused and "4500" in result.answer and "9999" not in result.answer
    assert result.rejected_claims[0].status == "unsupported"


def test_standard_comparison_per_document(engine, monkeypatch):
    engine.settings.profile = "standard"
    monkeypatch.setattr(engine.retriever.reranker, "scores", lambda q, hits: [1.0] * len(hits))
    calls = []
    def generate(q, hits):
        assert len({h.chunk.document_id for h in hits}) == 1
        calls.append(q)
        hit = next(h for h in hits if "battery capacity" in h.chunk.text)
        return [Claim(hit.chunk.text, [Evidence(hit.chunk.id, hit.chunk.text)])]
    monkeypatch.setattr(engine.generator, "generate", generate)
    result = engine.ask("Compare battery capacity", compare=True)
    assert len(calls) == 2 and not result.refused and "4500" in result.answer and "5200" in result.answer

def test_comparison_joint_evidence_gate(engine, monkeypatch):
    engine.settings.profile = "standard"
    monkeypatch.setattr(engine.retriever.reranker, "scores", lambda q, hits: [0.01] * len(hits))
    def generate(q, hits):
        hit = next(h for h in hits if "battery capacity" in h.chunk.text)
        return [Claim(hit.chunk.text, [Evidence(hit.chunk.id, hit.chunk.text)])]
    monkeypatch.setattr(engine.generator, "generate", generate)
    result = engine.ask("Compare battery capacity", compare=True)
    assert not result.refused and "4500" in result.answer and "5200" in result.answer
