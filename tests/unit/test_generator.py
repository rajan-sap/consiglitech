"""
Unit tests — Generator module (mocked LLM)

Tests plan_query, is_general_query, generate_answer (incl. streaming + cache),
and generate_answer_for_uploads
using a mocked OpenAI client. No network or API key required.
"""

import pytest
from unittest.mock import MagicMock, patch

pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def _empty_answer_cache():
    """The answer cache is module-level; keep tests independent."""
    from generation import generator
    generator._answer_cache.clear()
    yield
    generator._answer_cache.clear()


# ── Helpers ─────────────────────────────────────────────────────────────────

def _mock_response(content: str):
    """Build a fake OpenAI ChatCompletion response."""
    msg = MagicMock()
    msg.content = content
    choice = MagicMock()
    choice.message = msg
    resp = MagicMock()
    resp.choices = [choice]
    return resp


# ── Intent Classifier ───────────────────────────────────────────────────────

class TestIsGeneralQuery:

    @patch("generation.generator.client")
    def test_returns_true_for_general(self, mock_client):
        mock_client.chat.completions.create.return_value = _mock_response("GENERAL")
        from generation.generator import is_general_query
        assert is_general_query("Hello") is True

    @patch("generation.generator.client")
    def test_returns_false_for_document(self, mock_client):
        mock_client.chat.completions.create.return_value = _mock_response("DOCUMENT")
        from generation.generator import is_general_query
        assert is_general_query("What was BMW's revenue?") is False

    @patch("generation.generator.client")
    def test_defaults_to_false_on_exception(self, mock_client):
        mock_client.chat.completions.create.side_effect = Exception("timeout")
        from generation.generator import is_general_query
        assert is_general_query("Hello") is False

    @patch("generation.generator.client")
    def test_rejects_unexpected_label(self, mock_client):
        mock_client.chat.completions.create.return_value = _mock_response("MAYBE")
        from generation.generator import is_general_query
        assert is_general_query("test") is False


# ── Query Planning (routing + decomposition in one call) ───────────────────

class TestPlanQuery:

    @patch("generation.generator.client")
    def test_general_returns_none(self, mock_client):
        mock_client.chat.completions.create.return_value = _mock_response("GENERAL")
        from generation.generator import plan_query
        assert plan_query("Hi there") is None

    @patch("generation.generator.client")
    def test_returns_sub_questions(self, mock_client):
        mock_client.chat.completions.create.return_value = _mock_response(
            "What was BMW's revenue in 2022?\n\nWhat was Ford's revenue in 2022?"
        )
        from generation.generator import plan_query
        assert plan_query("Compare BMW and Ford revenue in 2022") == [
            "What was BMW's revenue in 2022?", "What was Ford's revenue in 2022?",
        ]

    @patch("generation.generator.client")
    def test_strips_list_markers(self, mock_client):
        mock_client.chat.completions.create.return_value = _mock_response("1. Q one?\n- Q two?\n* Q three?")
        from generation.generator import plan_query
        assert plan_query("x") == ["Q one?", "Q two?", "Q three?"]

    @patch("generation.generator.client")
    def test_empty_reply_falls_back_to_query(self, mock_client):
        mock_client.chat.completions.create.return_value = _mock_response(None)
        from generation.generator import plan_query
        assert plan_query("Tesla revenue 2023?") == ["Tesla revenue 2023?"]

    @patch("generation.generator.client")
    def test_error_falls_back_to_query(self, mock_client):
        mock_client.chat.completions.create.side_effect = Exception("429")
        from generation.generator import plan_query
        assert plan_query("Tesla revenue 2023?") == ["Tesla revenue 2023?"]

    @patch("generation.generator.client")
    def test_one_llm_call_per_document_answer(self, mock_client):
        """Planning replaced the separate classify + decompose calls: 2 LLM calls total."""
        mock_client.chat.completions.create.side_effect = [
            _mock_response("What was Tesla's revenue in 2023?"),
            _mock_response("Tesla's 2023 revenue was $96.8B."),
        ]
        from generation import generator
        mock_ret = MagicMock(is_available=True)
        mock_ret.search.return_value = [{"document": "Revenue $96.8B", "metadata": {}, "cosine_similarity": 0.9}]
        with patch("generation.generator._get_retriever", return_value=mock_ret):
            generator.generate_answer("What was Tesla's revenue in 2023?")
        assert mock_client.chat.completions.create.call_count == 2


# ── Knowledge Base Generation ───────────────────────────────────────────────

class TestGenerateAnswer:

    @patch("retrieval.retriever.retrieve_aggregated_context", return_value="BMW earned EUR 155B in 2023.")
    @patch("generation.generator._get_retriever")
    @patch("generation.generator.client")
    def test_document_route_calls_retriever(self, mock_client, mock_get_ret, mock_retrieve):
        mock_ret = MagicMock()
        mock_ret.is_available = True
        mock_get_ret.return_value = mock_ret
        mock_client.chat.completions.create.side_effect = [
            _mock_response("DOCUMENT"),
            _mock_response("BMW earned EUR 155 billion in 2023."),
        ]
        from generation.generator import generate_answer
        answer = generate_answer("What was BMW's revenue in 2023?")

        assert isinstance(answer, str)
        assert len(answer) > 0

    @patch("generation.generator.client")
    def test_general_route_skips_retrieval(self, mock_client):
        mock_client.chat.completions.create.side_effect = [
            _mock_response("GENERAL"),
            _mock_response("I am DocIntel, a document intelligence assistant."),
        ]
        from generation.generator import generate_answer
        answer = generate_answer("Who are you?")

        assert isinstance(answer, str)
        assert len(answer) > 0

    @patch("generation.generator.client")
    def test_general_return_details_has_empty_context(self, mock_client):
        mock_client.chat.completions.create.side_effect = [
            _mock_response("GENERAL"),
            _mock_response("Hello!"),
        ]
        from generation.generator import generate_answer
        result = generate_answer("Hi", return_details=True)

        assert isinstance(result, dict)
        assert result["context"] == ""
        assert "answer" in result

    @patch("generation.generator._get_retriever")
    @patch("generation.generator.client")
    def test_unavailable_retriever_returns_message(self, mock_client, mock_get_ret):
        mock_ret = MagicMock()
        mock_ret.is_available = False
        mock_get_ret.return_value = mock_ret
        mock_client.chat.completions.create.return_value = _mock_response("DOCUMENT")

        from generation.generator import generate_answer
        answer = generate_answer("Tesla revenue?")

        assert "not currently available" in answer

    @patch("retrieval.retriever.retrieve_aggregated_context", return_value="  ")
    @patch("generation.generator._get_retriever")
    @patch("generation.generator.client")
    def test_empty_context_returns_helpful_message(self, mock_client, mock_get_ret, mock_retrieve):
        mock_ret = MagicMock()
        mock_ret.is_available = True
        mock_get_ret.return_value = mock_ret
        mock_client.chat.completions.create.return_value = _mock_response("DOCUMENT")

        from generation.generator import generate_answer
        answer = generate_answer("Something obscure?")

        assert "couldn't find" in answer


# ── Upload Generation ───────────────────────────────────────────────────────

class TestGenerateAnswerForUploads:

    @patch("generation.generator.client")
    def test_returns_answer_from_uploaded_docs(self, mock_client):
        mock_client.chat.completions.create.return_value = _mock_response(
            "The report mentions quarterly growth of 12%."
        )
        mock_retriever = MagicMock()
        mock_retriever.search.return_value = [
            {
                "document": "Quarterly growth was 12% year over year.",
                "metadata": {"file_name": "report.pdf", "page_number": 3},
                "cosine_similarity": 0.91,
            }
        ]

        from generation.generator import generate_answer_for_uploads
        answer = generate_answer_for_uploads("What was the quarterly growth?", mock_retriever)

        assert isinstance(answer, str)
        assert len(answer) > 0
        mock_retriever.search.assert_called_once()

    def test_no_results_returns_helpful_message(self):
        mock_retriever = MagicMock()
        mock_retriever.search.return_value = []

        from generation.generator import generate_answer_for_uploads
        answer = generate_answer_for_uploads("Anything?", mock_retriever)

        assert "couldn't find" in answer

    @patch("generation.generator.client")
    def test_uses_k5_for_search(self, mock_client):
        mock_client.chat.completions.create.return_value = _mock_response("Answer.")
        mock_retriever = MagicMock()
        mock_retriever.search.return_value = [
            {"document": "text", "metadata": {"file_name": "a.pdf", "page_number": 1}, "cosine_similarity": 0.9}
        ]

        from generation.generator import generate_answer_for_uploads
        generate_answer_for_uploads("query", mock_retriever)

        mock_retriever.search.assert_called_once_with("query", k=5)


# ── Streaming + Cache ───────────────────────────────────────────────────────

def _stream_chunks(*parts):
    chunks = []
    for p in parts:
        c = MagicMock()
        c.choices = [MagicMock()]
        c.choices[0].delta.content = p
        chunks.append(c)
    return iter(chunks)


class TestStreamingAndCache:

    @patch("generation.generator.client")
    def test_stream_yields_text_and_skips_reasoning_chunks(self, mock_client):
        mock_client.chat.completions.create.side_effect = [
            _mock_response("GENERAL"),
            _stream_chunks(None, "Hello", None, " there!"),  # None = reasoning-only chunk
        ]
        from generation.generator import generate_answer
        assert "".join(generate_answer("Hi", stream=True)) == "Hello there!"

    @patch("generation.generator.client")
    def test_repeat_question_is_served_from_cache(self, mock_client):
        mock_client.chat.completions.create.side_effect = [
            _mock_response("GENERAL"),
            _mock_response("I am DocIntel."),
        ]
        from generation.generator import generate_answer
        first = generate_answer("Who are you?")
        second = generate_answer("  who ARE you? ")  # same question, different spacing/case
        assert first == second == "I am DocIntel."
        assert mock_client.chat.completions.create.call_count == 2  # no extra calls for the repeat

    @patch("generation.generator.client")
    def test_streamed_answer_is_cached(self, mock_client):
        mock_client.chat.completions.create.side_effect = [
            _mock_response("GENERAL"),
            _stream_chunks("Hel", "lo"),
        ]
        from generation.generator import generate_answer
        assert "".join(generate_answer("Hi", stream=True)) == "Hello"
        assert "".join(generate_answer("Hi", stream=True)) == "Hello"
        assert mock_client.chat.completions.create.call_count == 2

    @patch("generation.generator._get_retriever")
    @patch("generation.generator.client")
    def test_fixed_messages_are_not_cached(self, mock_client, mock_get_ret):
        """'Knowledge base unavailable' must not stick once the store comes back."""
        mock_get_ret.return_value = MagicMock(is_available=False)
        mock_client.chat.completions.create.return_value = _mock_response("DOCUMENT")
        from generation import generator
        generator.generate_answer("Tesla revenue?")
        assert generator._answer_cache == {}

    @patch("generation.generator.client")
    def test_upload_stream(self, mock_client):
        mock_client.chat.completions.create.return_value = _stream_chunks("Growth ", "was 12%.")
        mock_retriever = MagicMock()
        mock_retriever.search.return_value = [
            {"document": "text", "metadata": {"file_name": "a.pdf", "page_number": 1}, "cosine_similarity": 0.9}
        ]
        from generation.generator import generate_answer_for_uploads
        assert "".join(generate_answer_for_uploads("q", mock_retriever, stream=True)) == "Growth was 12%."
