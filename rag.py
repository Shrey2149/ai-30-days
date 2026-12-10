import chromadb
from chat import ask_llm
import os

client = chromadb.PersistentClient(path="./chroma_db")#library
collection = client.get_collection("pdf_chunks") #shelf

PROMPT = """You are answering questions about a document.
Use ONLY the context below. After each claim, cite the chunk like [1] or [2].
If the answer is not in the context, say: "I don't know based on this document.
Only cite the numbers shown in the context ([1] to [{k}]).
Context:
{context}

Question: {question}
Answer:"""

def retrieve(question,k=4): #finds the 4 most relevant chunks from chroma 
    res = collection.query(query_texts=[question],n_results=k) #vectorises the question and compares it with the vectors of the chunks
    return list(zip(res["documents"][0],res["metadatas"][0],res["distances"][0]))

def build_context(chunks):
    return "\n\n".join(
        f"[{i}] (chunk {meta['chunk']})\n{doc}"
        for i, (doc,meta,_) in enumerate(chunks, start=1)
    )

def answer(question):
    chunks = retrieve(question)
    print(ask_llm(PROMPT.format(context=build_context(chunks),question = question,k=len(chunks))))
    print("\nSources:")
    for i, (_, meta, dist) in enumerate(chunks, 1):
        print(f"[{i}] {os.path.basename(meta['source'])} · chunk {meta['chunk']} · dist={dist:.3f}")

if __name__ == "__main__":
    while True:
        q = input("\nAsk (or 'q'):")
        if(q == "q"):
            break
        answer(q)



