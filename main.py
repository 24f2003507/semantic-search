import os
import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()
print("Loaded:", os.getenv("AIPIPE_TOKEN"))
print("Exists:", os.getenv("AIPIPE_TOKEN") is not None)
print("Length:", len(os.getenv("AIPIPE_TOKEN", "")))

client = OpenAI(
    api_key=os.environ["AIPIPE_TOKEN"],
    base_url="https://aipipe.org/openai/v1",
)

app = FastAPI()


class SearchRequest(BaseModel):
    query_id: str
    query: str
    candidates: list[str]

@app.get("/")
def root():
    return {"status": "ok"}

@app.post("/rank")
def semantic_search(req: SearchRequest):
    # Batch all texts into one embedding request
    texts = [req.query] + req.candidates

    response = client.embeddings.create(
        model="text-embedding-3-small",
        input=texts,
    )

    embeddings = [
        item.embedding
        for item in sorted(response.data, key=lambda x: x.index)
    ]

    query_embedding = np.array(embeddings[0])
    candidate_embeddings = np.array(embeddings[1:])

    # Normalize
    query_embedding /= np.linalg.norm(query_embedding)
    candidate_embeddings /= np.linalg.norm(
        candidate_embeddings,
        axis=1,
        keepdims=True,
    )

    # Cosine similarity
    scores = candidate_embeddings @ query_embedding

    # Top 3 indices
    ranking = np.argsort(scores)[::-1][:3].tolist()

    return {"ranking": ranking}