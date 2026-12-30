"""Offline TF-IDF retrieval with ranked evidence. Requires scikit-learn."""
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

docs = ["Gradient descent minimizes loss using gradients.",
        "Random forests combine decision trees.",
        "FastAPI serves model predictions."]
vectorizer = TfidfVectorizer(stop_words='english')
matrix = vectorizer.fit_transform(docs)


def search(query, limit=3):
    """Return only matching notes, in descending cosine similarity order."""
    if limit < 1:
        raise ValueError("limit must be positive")
    scores = cosine_similarity(vectorizer.transform([query]), matrix)[0]
    ranked = sorted(range(len(scores)), key=lambda i: -scores[i])
    return [{'source': i+1, 'text': docs[i], 'score': float(scores[i])}
            for i in ranked[:limit] if scores[i] > 0]


def retrieve(query):
    hits = search(query, 1)
    return hits[0]['text'] if hits else "No matching evidence"


if __name__ == '__main__':
    hits = search("decision trees and FastAPI")
    assert [item['source'] for item in hits] == [2, 3]
    assert hits[0]['score'] > hits[1]['score'] > 0
    assert retrieve("decision trees") == docs[1]
    assert retrieve("astronomy") == "No matching evidence"
    assert search("the and") == []
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('query', nargs='?', default='decision trees and FastAPI')
    parser.add_argument('--limit', type=int, default=3)
    args = parser.parse_args()
    if args.limit < 1:
        parser.error('--limit must be positive')
    results = search(args.query, args.limit)
    for item in results:
        print(f"[{item['source']}] {item['score']:.3f}  {item['text']}")
    if not results:
        print("No matching evidence")
