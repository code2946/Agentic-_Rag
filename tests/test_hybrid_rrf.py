from agentic_rag.search.hybrid import _rrf


def test_rrf_combines_two_lists():
    bm25 = ["a", "b", "c", "d"]
    knn = ["c", "a", "e", "f"]
    scores = _rrf([bm25, knn])
    # "a" appears in both, high in each → should top the ranking
    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    assert ranked[0][0] == "a"
    # "c" also in both but lower in bm25
    assert "c" in {ranked[1][0], ranked[2][0]}
    # items unique to one list still get a score
    assert scores["d"] > 0
    assert scores["e"] > 0


def test_rrf_handles_empty_lists():
    assert _rrf([[], []]) == {}
