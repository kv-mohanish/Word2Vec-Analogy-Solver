"""A small, testable adapter for Gensim's analogy operation."""
from math import sqrt

# Explicitly synthetic data: a portable arithmetic example, not learned embeddings.
DEMO_VECTORS = {
    "man": (1, 0, 0), "woman": (1, 1, 0),
    "king": (1, 0, 1), "queen": (1, 1, 1),
    "apple": (-1, 0, 0), "banana": (-1, 1, 0),
}


class DemoVectors:
    def __contains__(self, word):
        return word in DEMO_VECTORS

    def most_similar(self, positive, negative, topn):
        excluded = set(positive + negative)
        vec = [sum(DEMO_VECTORS[w][i] for w in positive) -
               sum(DEMO_VECTORS[w][i] for w in negative)
               for i in range(3)]
        norm = sqrt(sum(v*v for v in vec))
        if not norm:
            raise ValueError("The analogy vector is zero.")
        scores = [(w, sum(a*b for a,b in zip(vec,v)) /
                   (norm*sqrt(sum(x*x for x in v))))
                  for w,v in DEMO_VECTORS.items() if w not in excluded]
        return sorted(scores, key=lambda x: (-x[1], x[0]))[:topn]


def solve(vectors, a, b, c, topn=5):
    words = [w.strip() for w in (a,b,c)]
    if not all(words):
        raise ValueError("Enter all three words.")
    if not 1 <= topn <= 20:
        raise ValueError("Choose 1–20 results.")
    resolved = [w if w in vectors else w.lower() for w in words]
    missing = [w for w in resolved if w not in vectors]
    if missing:
        raise ValueError("Not in vocabulary: " + ", ".join(missing))
    return [(word, float(score)) for word, score in
            vectors.most_similar(positive=[resolved[1],resolved[2]],
                                 negative=[resolved[0]],topn=topn)]
