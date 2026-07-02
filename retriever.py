import faiss
import pickle
from sentence_transformers import SentenceTransformer

print("Loading model...")

# Load embedding model
model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)

print("Loading FAISS index...")

# Load saved FAISS index
index = faiss.read_index(
    "shl_index.faiss"
)

print("Loading catalog...")

# Load catalog dataframe
catalog = pickle.load(
    open(
        "catalog.pkl",
        "rb"
    )
)

print("Retriever ready")


def retrieve(query, k=10):

    # Convert query into embedding
    query_embedding = model.encode(
        [query]
    )

    # Search nearest matches
    distances, indices = index.search(
        query_embedding,
        k
    )

    results = []

    seen = set()

    for i in indices[0]:

        row = catalog.iloc[i]

        # Avoid duplicate recommendations
        if row["name"] not in seen:

            results.append({

                "name": row["name"],
                "url": row["url"],
                "test_type": row["test_type"]

            })

            seen.add(
                row["name"]
            )

    return results


