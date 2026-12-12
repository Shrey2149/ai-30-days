import chromadb
from chat import ask_llm
import os
from pdf.chunk import fixed_chunks, load_pdf

client = chromadb.PersistentClient(path="./chroma_db")#library

def ingest(pdf_path):
    text = load_pdf(pdf_path)
    try:
        client.delete_collection("pdf_chunks")
    except:
        pass
    collection = client.get_or_create_collection("pdf_chunks") #shelf
    chunks = fixed_chunks(text)
    collection.upsert(
        ids = [f"chunk-{i}" for i in range(len(chunks))],
        documents = chunks,
        metadatas = [{"source": pdf_path, "chunk": i} for i in range(len(chunks))],
    )
    return len(chunks)

PROMPT = """You are answering questions about a document.
Use ONLY the context below. After each claim, cite the chunk like [1] or [2].
If the answer is not in the context, say: "I don't know based on this document.
Only cite the numbers shown in the context ([1] to [{k}]).
Context:
{context}

Question: {question}
Answer:"""

def retrieve(question,k=4): #finds the 4 most relevant chunks from chroma 
    collection = client.get_or_create_collection("pdf_chunks")
    res = collection.query(query_texts=[question],n_results=k) #vectorises the question and compares it with the vectors of the chunks
    return list(zip(res["documents"][0],res["metadatas"][0],res["distances"][0]))

def build_context(chunks):
    return "\n\n".join(
        f"[{i}] (chunk {meta['chunk']})\n{doc}"
        for i, (doc,meta,_) in enumerate(chunks, start=1)
    )

def answer(question):
    chunks = retrieve(question)
    answer_text = ask_llm(PROMPT.format(context=build_context(chunks),question = question,k=len(chunks)))
    sources = []
    for i, (_, meta, dist) in enumerate(chunks, 1):
        sources.append(f"[{i}] {os.path.basename(meta['source'])} · chunk {meta['chunk']} · dist={dist:.3f}")
    return answer_text, sources

if __name__ == "__main__":
    while True:
        q = input("\nAsk (or 'q'):")
        if(q == "q"):
            break
        ans,src = answer(q)
        print(f"\nAnswer: {ans}")
        print(f"\nSources:")
        for s in src:
            print(f"\n{s}")

