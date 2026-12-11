"""
Unit tests — Metadata Extraction

These validate the pure-logic retrieval code in retrieval/retriever.py
(the code the app actually runs): parsing company names, years, and document
types out of queries.
No LLM calls and no vector store needed.
"""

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

