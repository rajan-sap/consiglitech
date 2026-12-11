"""
Hybrid Retriever: Metadata + Vector Embeddings
"""
import os
import re
from typing import List, Dict, Any, Optional
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from ingestion.constants import EMBEDDING_MODEL_NAME, VECTOR_DB_PATH
from llm_config import llm_client as client, LLM_MODEL
import chromadb

# Step 1: Implementation of ChromaDB connection
def connect_chromadb(path="./chroma_db"):
    client = chromadb.PersistentClient(path=path)
    collections = client.list_collections()
    return client, collections




# Step 2: Implementation of query decompostion
def decompose_query(query, model=LLM_MODEL):
    """
    Decompose a query into single-shot factual questions using LLM. Returns a list of queries (strings).
    """
    try:
        system_prompt = (
            "You are a helpful assistant that decomposes complex queries into atomic factual questions. "
            "Each decomposed query should be a single, self-contained question that can be answered with a fact."
            "Do not include any metadata or explanations."
            
        )
        # Few-shot example: all content is plain string
        example_user = "Provide a summary of revenue figures for Tesla, BMW, and Ford over the past three years."
        example_assistant = (
            "What was Tesla's revenue for the year 2020?\n"
            "What was Tesla's revenue for the year 2022?\n"
            "What was BMW's revenue for the year 2020?\n"
            "What was BMW's revenue for the year 2022?\n"
            "What was Ford's revenue for the year 2020?\n"
            "What was Ford's revenue for the year 2022?"
        )
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": example_user},
            {"role": "assistant", "content": example_assistant},
            {"role": "user", "content": query},
        ]
        response = client.chat.completions.create(
            model=model,
            messages=messages
        )
        if hasattr(response, "choices") and response.choices:
            content = response.choices[0].message.content
            queries = [line.strip() for line in content.splitlines() if line.strip()]
            queries = [q for q in queries if not q.lower().startswith("error communicating with openai")]
            return queries
        else:
            return []
    except Exception as e:
        return [f"Error communicating with OpenAI: {e}"]

# Step 3: Implementaition of metadata extraction from query
def extract_metadata_from_query(single_shot_query):
    """
    Extract only company, document_type, and year for metadata filtering.
    Handles both News Article and Annual Report cases.
    Default to News Article if no company or annual report is specified.
    """
    # Normalize possessives: "Ford's" -> "Ford"
    query_clean = re.sub(r"'s\b", "", single_shot_query)

    # Extract year (4 consecutive digits)
    year_match = re.search(r"(20\d{2})", query_clean)
    year = year_match.group(1) if year_match else None

    # Extract ALL companies from a known list (not just the first one)
    companies = ["BMW", "Tesla", "Ford"]
    found_companies = [c for c in companies if re.search(rf'\b{re.escape(c)}\b', query_clean, re.IGNORECASE)]
    company = found_companies if found_companies else None  # Return list of companies or None

    # Extract document type (case-insensitive, allow both 'News Article' and 'Annual Report')
    doc_types = ["annual report", "news article"]
    document_type = next((d.title() for d in doc_types if d in query_clean.lower()), None)
    
    # Check for financial keywords that indicate annual report
    financial_keywords = ["revenue", "profit", "income", "financial", "earnings", "balance sheet", "cash flow", "fiscal", "quarterly", "annual"]
    has_financial_keyword = any(kw in query_clean.lower() for kw in financial_keywords)
    
    # If no company found AND no annual report specified, default to News Article
    if company is None and document_type != "Annual Report":
        document_type = "News Article"
    # If company is found with financial keyword, prefer Annual Report
    elif company is not None and has_financial_keyword:
        document_type = "Annual Report"

    return {
        "company": company,
        "document_type": document_type,
        "year": year
    }
   

# Step 4: Implementaiton of context retrieval based on decomposed queries
class Retriever:
    # Helper functions are now imported from utils.py for modularity

    def __init__(self, filtered_ids: Optional[List[str]] = None, query: Optional[str] = None):
        self.embeddings = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL_NAME,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )
        self.vector_store = None
        self.is_available = False

        try:
            chroma_path = os.path.abspath(VECTOR_DB_PATH)
            db_file = os.path.join(chroma_path, "chroma.sqlite3")

            if os.path.exists(chroma_path) and os.path.exists(db_file):
                self.vector_store = Chroma(
                    persist_directory=VECTOR_DB_PATH,
                    embedding_function=self.embeddings,
                    collection_name="documents",
                )
                self.is_available = True
        except Exception:
            self.vector_store = None
            self.is_available = False

        self.filtered_ids = filtered_ids
    


    def _format_results(self, results: list) -> list:
        """Format raw results (doc, score) as dicts."""
        similarity = lambda l2: 1 - (l2 ** 2) / 4  # L2 to cosine similarity
        return [
            {
                "document": doc.page_content,
                "metadata": doc.metadata,
                "cosine_similarity": similarity(score),
            }
            for doc, score in results
        ]


    def search(self, query, k=5, metadata_filter=None):
        """Perform top-k vector search, optionally filtered by metadata."""
        if not self.is_available or self.vector_store is None:
            return []

        try:
            chroma_filter = None
            if metadata_filter:
                filter_to_use = {k: v for k, v in metadata_filter.items() if v is not None}

                company = filter_to_use.get("company")
                if isinstance(company, list):
                    filter_to_use["company"] = company[0] if len(company) == 1 else {"$in": company}

                if len(filter_to_use) == 0:
                    chroma_filter = None
                elif len(filter_to_use) == 1:
                    chroma_filter = filter_to_use
                else:
                    chroma_filter = {"$and": [{k: v} for k, v in filter_to_use.items()]}

            results = self.vector_store.similarity_search_with_score(query, k=k, filter=chroma_filter)
            return self._format_results(results)
        except Exception:
            return []



def retrieve_aggregated_context(query, retriever, document_filter=None):
    """Decompose query, extract metadata, search, and aggregate results."""
    aggregated_context = ""
    decomposed_queries = decompose_query(query)

    for single_query in decomposed_queries:
        metadata_for_query = extract_metadata_from_query(single_query)

        if document_filter:
            metadata_for_query = {**(metadata_for_query or {}), **document_filter}

        results = retriever.search(single_query, k=3, metadata_filter=metadata_for_query)

        for res in results:
            aggregated_context += f"Document: {res['document']}\nMetadata: {res['metadata']}\n\n"

    return aggregated_context
