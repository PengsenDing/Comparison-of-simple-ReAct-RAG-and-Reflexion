import numpy as np
from typing import List, Dict, Tuple
import re

# Simulate a simple knowledge base (Non-Parametric Memory in the paper) [cite: 13, 107]
# Content directly extracted from the RAG paper (Lewis et al., 2020)
KNOWLEDGE_BASE = [
    {"id": 1, "content": "RAG-Sequence Model: Uses the same retrieved document to generate the complete sequence. Technically, it treats the retrieved document as a single latent variable that is marginalized to get the seq2seq probability p(y|x) via a top-K approximation."},
    {"id": 2, "content": "RAG-Token Model: We can draw a different latent document for each target token and marginalize accordingly. This allows the generator to choose content from several documents when producing an answer."},
    {"id": 3, "content": "Retriever: The retrieval component p_eta(z|x) is based on DPR (Dense Passage Retrieval). DPR follows a bi-encoder architecture where d(z) is a dense representation of a document produced by a BERT_BASE document encoder."},
    {"id": 4, "content": "Generator: The generator component p_theta(yi|x, z, y1:i-1) could be modelled using any encoder-decoder. We use BART-large, a pre-trained seq2seq transformer with 400M parameters."},
    {"id": 5, "content": "RAG Model Training: We jointly train the retriever and generator components without any direct supervision on what document should be retrieved. We minimize the negative marginal log-likelihood of each target."},
]

def get_embedding(text: str) -> set:
    """
    Simulates the Query Encoder [cite: 103] from the paper.
    For demonstration without a real model, we use a Set of Keywords to simulate semantic matching.
    In practice, BERT/RoBERTa or other Dense Encoders should be used.
    """
    # Optimized preprocessing: use regex to extract words, remove punctuation, convert to lowercase
    return set(re.findall(r"\w+", text.lower()))

def compute_similarity(query_set: set, doc_set: set) -> float:
    """
    Calculates Jaccard similarity or simple word overlap to simulate MIPS.
    """
    intersection = query_set.intersection(doc_set)
    if not intersection:
        return 0.0
    # Use overlap count as score, slightly biasing towards longer matches
    return len(intersection) / (len(query_set) + len(doc_set) - len(intersection))

def retrieval_augmented_search(query: str) -> str:
    """
    Core retrieval function of RAG.
    Corresponds to the p_eta(z|x) process in the paper [cite: 80].
    It executes Top-K retrieval to find the most relevant documents.
    """
    print(f"📚 Executing [RAG] Vector Retrieval (Simulated DPR): {query}")
    
    # 1. Query Encoding q(x)
    query_vec = get_embedding(query)
    
    # 2. Search Top-K Documents (MIPS)
    # Actually calculating p_eta(z|x) proportional to exp(d(z)^T q(x))
    scored_docs = []
    for doc in KNOWLEDGE_BASE:
        doc_vec = get_embedding(doc["content"]) 
        score = compute_similarity(query_vec, doc_vec)
        scored_docs.append((score, doc["content"]))
    
    # Sort by score and take Top-K (e.g., K=3)
    k = 3
    scored_docs.sort(key=lambda x: x[0], reverse=True)
    
    # Filter out irrelevant documents with score 0 (Optimization from rag_tools_v2.py)
    top_docs = [doc[1] for doc in scored_docs[:k] if doc[0] > 0]
    
    if not top_docs:
        return "No relevant information found in the RAG knowledge base."
    
    # 3. Format Return Results
    # In the paper, Generator receives [x, z] as input.
    # In ReAct Agent, we return z as Observation to the LLM.
    return "\n\n".join([f"[Doc {i+1}]: {content}" for i, content in enumerate(top_docs)])
