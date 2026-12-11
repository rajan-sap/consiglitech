"""
Unit tests — Metadata Extraction, Search Filters, Context Aggregation

These validate the pure-logic retrieval code in retrieval/retriever.py
(the code the app actually runs): parsing company names, years, and document
types out of queries, turning them into ChromaDB filters, and assembling context.
No LLM calls and no vector store needed.
"""

from unittest.mock import MagicMock

import pytest

pytestmark = pytest.mark.unit


class TestExtractMetadata:
    """Tests for retrieval.retriever.extract_metadata_from_query."""

    def _extract(self, query):
        from retrieval.retriever import extract_metadata_from_query
        return extract_metadata_from_query(query)

    # ── Company detection (always a list, or None) ───────────────────────

    def test_detects_bmw(self):
        assert self._extract("What was BMW's revenue in 2023?")["company"] == ["BMW"]

    def test_detects_ford(self):
        assert self._extract("Summarize Ford's annual report")["company"] == ["Ford"]

    def test_detects_tesla(self):
        assert self._extract("Tesla vehicle deliveries last year")["company"] == ["Tesla"]

    def test_case_insensitive_company(self):
        assert self._extract("What was bmw revenue?")["company"] == ["BMW"]

    def test_detects_multiple_companies(self):
        assert self._extract("Compare BMW's and Ford's EBIT (2023)?")["company"] == ["BMW", "Ford"]

    def test_no_company(self):
        assert self._extract("What is machine learning?")["company"] is None

    # ── Year extraction ──────────────────────────────────────────────────

    def test_extracts_year(self):
        assert self._extract("BMW revenue in 2023")["year"] == "2023"

    def test_extracts_first_year(self):
        assert self._extract("Compare 2021 and 2022 revenue")["year"] == "2021"

    def test_no_year(self):
        assert self._extract("Overall BMW strategy")["year"] is None

    def test_rejects_non_year_numbers(self):
        """4-digit numbers outside 20XX should not be treated as years."""
        assert self._extract("Page 1234 of the report")["year"] is None

    # ── Document type ────────────────────────────────────────────────────

    def test_detects_annual_report(self):
        assert self._extract("BMW annual report highlights")["document_type"] == "Annual Report"

    def test_detects_news_article(self):
        assert self._extract("Latest news article about Ford")["document_type"] == "News Article"

    def test_company_with_financial_keyword_means_annual_report(self):
        assert self._extract("What was Tesla revenue?")["document_type"] == "Annual Report"

    def test_no_company_defaults_to_news(self):
        assert self._extract("What is machine learning?")["document_type"] == "News Article"

    def test_company_without_keyword_has_no_doc_type(self):
        assert self._extract("Overall BMW strategy")["document_type"] is None

    # ── Combined ─────────────────────────────────────────────────────────

    def test_all_fields_present(self):
        meta = self._extract("Ford's annual report for 2022")
        assert meta == {"company": ["Ford"], "year": "2022", "document_type": "Annual Report"}

    def test_empty_query(self):
        meta = self._extract("")
        assert meta["company"] is None
        assert meta["year"] is None


class TestSearchFilter:
    """Retriever.search must turn extracted metadata into a real ChromaDB filter."""

    def _filter_used(self, metadata_filter):
        from retrieval.retriever import Retriever
        r = Retriever.__new__(Retriever)  # skip loading the embedding model
        r.is_available = True
        r.vector_store = MagicMock()
        r.vector_store.similarity_search_with_score.return_value = []
        r.search("q", k=3, metadata_filter=metadata_filter)
        return r.vector_store.similarity_search_with_score.call_args.kwargs["filter"]

    def test_single_company_list_is_applied(self):
        assert self._filter_used({"company": ["BMW"], "year": None, "document_type": None}) == {"company": "BMW"}

    def test_multiple_companies_use_in(self):
        f = self._filter_used({"company": ["BMW", "Ford"], "year": None, "document_type": None})
        assert f == {"company": {"$in": ["BMW", "Ford"]}}

    def test_company_combined_with_year(self):
        f = self._filter_used({"company": ["Ford"], "year": "2022", "document_type": "Annual Report"})
        assert f == {"$and": [{"company": "Ford"}, {"year": "2022"}, {"document_type": "Annual Report"}]}

    def test_string_company_passes_through(self):
        assert self._filter_used({"company": "Ford"}) == {"company": "Ford"}

    def test_empty_filter_is_none(self):
        assert self._filter_used({"company": None, "year": None}) is None


class TestAggregatedContext:
    """retrieve_aggregated_context: dedup + short source labels."""

    def _chunk(self, text, page):
        return {"document": text,
                "metadata": {"company": "Tesla", "year": "2023", "document_type": "Annual Report",
                             "page_number": page, "file_name": "Tesla_Annual_Report_2023.pdf"},
                "cosine_similarity": 0.9}

    def test_duplicate_chunks_appear_once(self):
        from retrieval.retriever import retrieve_aggregated_context
        retriever = MagicMock()
        retriever.search.return_value = [self._chunk("Revenue was $96.8B.", 20), self._chunk("Deliveries rose.", 3)]
        ctx = retrieve_aggregated_context("q", retriever, sub_queries=["Tesla revenue 2023?", "Tesla 2023 revenue?"])
        assert ctx.count("Revenue was $96.8B.") == 1
        assert ctx.count("Deliveries rose.") == 1

    def test_context_has_source_label_not_raw_metadata(self):
        from retrieval.retriever import retrieve_aggregated_context
        retriever = MagicMock()
        retriever.search.return_value = [self._chunk("Revenue was $96.8B.", 20)]
        ctx = retrieve_aggregated_context("q", retriever, sub_queries=["Tesla revenue 2023?"])
        assert ctx == "[Tesla 2023 Annual Report, p.20]\nRevenue was $96.8B."
        assert "file_name" not in ctx
