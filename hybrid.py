import chromadb
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder

client = chromadb.PersistentClient(path="./chroma_db")  # library
collection = client.get_collection("pdf_chunks")  # shelf

data = collection.get()
ids, docs = data["ids"], data["documents"]
id2doc = dict(zip(ids,docs))

def tokenize(text):
    return text.lower().split()

bm25 = BM25Okapi([tokenize(doc) for doc in docs])

def bm25_search(query,k=10):
    scores = bm25.get_scores(tokenize(query))
    top = sorted(range(len(docs)), key=lambda i: scores[i], reverse=True)[:k]
    return [ids[i] for i in top]

def dense_search(query,k=10):
    res = collection.query(query_texts=[query], n_results=k)
    return res["ids"][0]

query = "What is the projects around AI that you have done?"
print("BM25:", bm25_search(query))
print("Dense:", dense_search(query))

def rrf(results_list, k=60):
    scores = {}
    for results in results_list:
        for rank, id in enumerate(results):
            scores[id] = scores.get(id,0) + 1/(k+rank)
    return sorted(scores, key=lambda id: scores[id], reverse=True)[:k]

print(rrf([["A","B","C"], ["C","A","D"]])) 

reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

def rerank(query, cand_ids, top_n=5):
    pairs = [(query, id2doc[i]) for i in cand_ids]
    scores = reranker.predict(pairs)
    ranked = sorted(zip(cand_ids, scores), key=lambda x: x[1], reverse=True)
    return [i for i, _ in ranked[:top_n]]

def hybrid_search(query, k=5):
    fused = rrf([bm25_search(query, k=20), dense_search(query, k=20)])
    return rerank(query, fused[:20], top_n=k)

print("Hybrid:", hybrid_search(query))
