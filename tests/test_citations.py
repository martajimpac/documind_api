"""Citations come only from retrieved chunks (SPEC RF-07, CA-13, CA-14)."""

from app.repositories.supabase_repository import RetrievedChunk
from app.services.citations import resolve_citations


def chunk(n: int, document_id: str = "d1", file_name: str = "a.pdf", page: int = 1) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=n, document_id=document_id, file_name=file_name, page_number=page, content=f"text {n}", similarity=0.9
    )


def test_out_of_range_markers_are_removed_from_text_and_citations():
    chunks = [chunk(i, page=i) for i in range(1, 6)]

    text, citations = resolve_citations("Revenue grew [1] and shrank [7].", chunks)

    assert text == "Revenue grew [1] and shrank."
    assert [(c.number, c.page, c.file_name) for c in citations] == [(1, 1, "a.pdf")]
    assert citations[0].excerpt == "text 1"


def test_same_file_and_page_merge_and_markers_are_renumbered_by_appearance():
    chunks = [chunk(1, page=3), chunk(2, document_id="d2", file_name="b.pdf", page=9), chunk(3, page=3)]

    text, citations = resolve_citations("First [2]. Then [1][3].", chunks)

    assert text == "First [1]. Then [2]."
    assert [(c.number, c.document_id, c.page, c.excerpt) for c in citations] == [
        (1, "d2", 9, "text 2"),
        (2, "d1", 3, "text 1"),
    ]


def test_an_answer_without_valid_markers_has_no_citations():
    text, citations = resolve_citations("No markers here.", [chunk(1)])

    assert text == "No markers here."
    assert citations == []


def test_marker_zero_and_non_numeric_brackets():
    text, citations = resolve_citations("A [0] b [x] c [1].", [chunk(1)])

    assert text == "A b [x] c [1]."
    assert len(citations) == 1


def test_full_width_lenticular_markers_are_citations_too():
    # gpt-oss writes 【2】 instead of [2] (rag-chat T-13): the app must still get the citation.
    chunks = [chunk(1, page=1), chunk(2, page=4)]

    text, citations = resolve_citations("Prison terms【2】 and fines 【1】【2】.", chunks)

    assert text == "Prison terms[1] and fines [2][1]."
    assert [(c.number, c.page) for c in citations] == [(1, 4), (2, 1)]
