"""Opt-in real model tests: DOCUMIND_RUN_NEURAL=1 pytest -m neural."""
import os
import pytest
from documind.config import Settings
from documind.models import SentenceEmbedder, Reranker, Entailment
from documind.types import Chunk, Hit

pytestmark = [pytest.mark.neural, pytest.mark.skipif(os.getenv("DOCUMIND_RUN_NEURAL") != "1",
                                                    reason="Requires downloaded neural models")]


def test_real_neural_models():
    s = Settings(profile="standard")
    e = SentenceEmbedder(s).encode(["A dog is running.", "A puppy runs.", "An airplane is landing."])
    assert e.shape == (3, 384)
    assert e[0] @ e[1] > e[0] @ e[2]
    r = Reranker(s)
    hits = [Hit(Chunk(str(i), "doc", "x.pdf", 1, text, 0, len(text)),0,0,0)
            for i,text in enumerate(["Paris is the capital of France.", "A dog is playing."])]
    relevance = r.scores("What is the capital of France?", hits)
    assert relevance[0] > relevance[1]
    nli = Entailment(s)
    assert nli.score("The battery capacity is 4500 mAh.", "The battery holds 4500 mAh.") > 0.85
    assert nli.score("The battery capacity is 4500 mAh.", "The battery holds 9000 mAh.") < 0.5
