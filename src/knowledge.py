
from dataclasses import dataclass
from typing import List, Tuple
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

@dataclass
class KnowledgeIndex:
    model_name: str
    texts: List[str]
    index: faiss.Index
    embedder: SentenceTransformer

def build_index(
    texts: List[str],
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
) -> KnowledgeIndex:
    embedder = SentenceTransformer(model_name)
    embeddings = embedder.encode(
        texts,
        normalize_embeddings=True,
        show_progress_bar=True
    )
    embeddings = np.asarray(embeddings, dtype="float32")
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)
    return KnowledgeIndex(
        model_name=model_name,
        texts=texts,
        index=index,
        embedder=embedder
    )

def retrieve(
    kb: KnowledgeIndex,
    query: str,
    top_k: int = 5
) -> List[Tuple[str, float]]:
    q_emb = kb.embedder.encode(
        [query],
        normalize_embeddings=True
    )
    q_emb = np.asarray(q_emb, dtype="float32")
    scores, indices = kb.index.search(q_emb, top_k)

    results = []
    for idx, score in zip(indices[0], scores[0]):
        if idx == -1:
            continue
        results.append((kb.texts[idx], float(score)))
    return results

