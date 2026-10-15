
from retrieval.dense.chroma_retriever import ChromaDenseRetriever

retriever = ChromaDenseRetriever()

print("Collection size:", retriever.count)
query =  "How do i run Raytune hyperparameter optimisation?"

results = retriever.search(
    query=query,
    top_k=5,
)

for result in results:
    print(query)
    print(f"\nRank: {result.rank}")
    print(f"Score: {result.score:.6f}")
    print(f"Chunk ID: {result.chunk_id}")
    print(f"Source: {result.relative_path}")
    print(f"Metadata: {result.metadata}")
    print(result.content[:500])
