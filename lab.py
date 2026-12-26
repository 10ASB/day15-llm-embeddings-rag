# Local retrieval baseline using TF-IDF; no external LLM required
# Install: pip install scikit-learn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
docs=["Gradient descent minimizes loss using gradients.","Random forests combine decision trees.","FastAPI serves model predictions."]
v=TfidfVectorizer()
matrix=v.fit_transform(docs)
def retrieve(query):
    scores=cosine_similarity(v.transform([query]),matrix)[0]
    return docs[scores.argmax()] if scores.max()>0 else "No matching evidence"
print(retrieve("decision trees"))
assert retrieve("decision trees")==docs[1]
assert retrieve("astronomy")=="No matching evidence"
