"""
Hybrid Retriever: Metadata + Vector Embeddings
"""
import os
import re
from typing import List, Dict, Any, Optional
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from ingestion.constants import EMBEDDING_MODEL_NAME, VECTOR_DB_PATH
import chromadb

# Step 1: Implementation of ChromaDB connection
def connect_chromadb(path="./chroma_db"):
    client = chromadb.PersistentClient(path=path)
    collections = client.list_collections()
    return client, collections




# Step 2: Query decomposition lives in generation.generator.plan_query
# (one LLM call that both routes the query and splits it into sub-questions).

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



def _source_label(metadata):
    """Short citation header, e.g. 'Tesla 2023 Annual Report, p.20'."""
    name = " ".join(str(metadata[k]) for k in ("company", "year", "document_type") if metadata.get(k))
    name = name or metadata.get("file_name", "Unknown source")
    page = metadata.get("page_number")
    return f"{name}, p.{page}" if page is not None else name


def retrieve_aggregated_context(query, retriever, document_filter=None, sub_queries=None):
    """Search each sub-question, drop duplicate chunks, and join them into one context string.

    sub_queries: the decomposed questions from plan_query. If None, the query is planned here.
    """
    if sub_queries is None:
        from generation.generator import plan_query  # lazy: avoids a circular import
        sub_queries = plan_query(query) or [query]

    blocks, seen = [], set()
    for single_query in sub_queries:
        metadata_for_query = extract_metadata_from_query(single_query)

        if document_filter:
            metadata_for_query = {**(metadata_for_query or {}), **document_filter}

        for res in retriever.search(single_query, k=3, metadata_filter=metadata_for_query):
            if res["document"] in seen:
                continue
            seen.add(res["document"])
            blocks.append(f"[{_source_label(res['metadata'])}]\n{res['document']}")

    return "\n\n".join(blocks)
