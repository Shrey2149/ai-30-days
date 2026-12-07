from sentence_transformers import SentenceTransformer
import numpy as np
model = SentenceTransformer("all-MiniLM-L6-v2")

sentences = [
    "Virat Kohli scored a century in the final match.",
    "India won the cricket series against Australia.",
    "The bowler took five wickets in the second innings.",
    "I love eating hot samosas with green chutney.",
    "Biryani is the most ordered dish on Swiggy.",
    "Masala chai tastes best on a rainy evening.",
    "Python is a popular language for machine learning.",
    "I fixed a bug in my React component today.",
    "Git merge conflicts are annoying to resolve.",
    "Large language models predict the next token.",
    "It is raining heavily in Mumbai today.",
    "The weather in Delhi is very cold this winter.",
    "Monsoon brings a lot of traffic jams.",
    "I went to the gym and did a push workout.",
    "Running every morning improves your stamina.",
    "Drinking enough water is important for health.",
    "The stock market fell sharply this week.",
    "Bitcoin price dropped after the news.",
    "I am planning a trip to Goa next month.",
    "The train to Pune was delayed by two hours.",
]

vec = model.encode(sentences[0])
print(len(vec))
print(vec[:5])

def search(query,k=3):
    query_vec = model.encode(query)
    vec_full = model.encode(sentences)
    print(len(query_vec))
    cosine = np.dot(vec_full, query_vec)/(np.linalg.norm(query_vec)*np.linalg.norm(vec_full, axis=1))

    top3 = np.argsort(cosine)[::-1][:3]
    for i in top3:
        print(f"{cosine[i]:.3f} : {sentences[i]}")


query = "bad weather"
search(query)





