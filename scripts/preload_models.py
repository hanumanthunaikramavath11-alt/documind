"""Download and sanity-check all configured neural model weights (CPU)."""
from documind.config import Settings
from documind.models import SentenceEmbedder, Reranker, Entailment
from documind.types import Chunk, Hit


def main():
    settings = Settings(profile="standard")
    vector = SentenceEmbedder(settings).encode(["DocuMind model sanity check"])
    chunk = Chunk("demo", "demo", "demo.pdf", 1, "The document contains a verified fact.", 0, 38)
    result = Reranker(settings).scores("What does the document contain?", [Hit(chunk, 0, 0, 0)])
    score = Entailment(settings).score("The document contains a verified fact.",
                                        "A verified fact is in the document.")
    print(f"Embedding dimension: {vector.shape[1]}; reranker score: {result[0]:.3f}; NLI: {score:.3f}")


if __name__ == "__main__":
    main()
