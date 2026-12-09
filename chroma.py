import chromadb
from pdf.chunk import fixed_chunks, load_pdf

PDF = "/Users/shrey.mittal/Desktop/ai-30-days/pdf/Sale_Callout_PRD.pdf"
text = load_pdf(PDF)
chunks = fixed_chunks(text)

client = chromadb.PersistentClient(path = "./chroma_db") #library
collection = client.get_or_create_collection("pdf_chunks") #shelf

collection.upsert(
    ids = [f"chunk-{i}" for i in range(len(chunks))],
    documents = chunks,
    metadatas = [{"source": PDF, "chunk": i} for i in range(len(chunks))],
)
print("Stored:", collection.count())

question = "What is the capital of France?"
res = collection.query(query_texts = [question], n_results=3, where={"chunk": {"$lt": 5}})  #makes the question also in a form of vector and compares it with vectors of the chunks

for doc,meta,dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
    print(f"[chunk {meta['chunk']}] dist={dist:.3f}\n{doc[:300]}\n---")


