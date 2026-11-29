import uuid

from app.retrieval.fusion import reciprocal_rank_fusion
from app.retrieval.types import Candidate

A, B, C = (uuid.UUID(int=n) for n in (1, 2, 3))


def cands(*ids: uuid.UUID) -> list[Candidate]:
    return [Candidate(chunk_id, 1.0) for chunk_id in ids]


def test_empty_input_gives_nothing():
    assert reciprocal_rank_fusion({}) == []
    assert reciprocal_rank_fusion({"lexical": [], "semantic": []}) == []


def test_a_single_list_keeps_its_order_and_scores():
    fused = reciprocal_rank_fusion({"lexical": cands(A, B, C)}, k=60)
    assert [f.chunk_id for f in fused] == [A, B, C]
    assert fused[0].fused_score == 1 / 61
    assert fused[1].fused_score == 1 / 62


def test_a_chunk_found_by_both_methods_beats_one_found_by_a_single_method():
    fused = reciprocal_rank_fusion({"lexical": cands(A, B), "semantic": cands(C, A)}, k=60)
    assert [f.chunk_id for f in fused] == [A, C, B]


def test_ranks_and_original_scores_are_kept():
    lexical = [Candidate(A, 7.5), Candidate(B, 2.0)]
    semantic = [Candidate(C, 0.9), Candidate(A, 0.4)]
    top = reciprocal_rank_fusion({"lexical": lexical, "semantic": semantic})[0]
    assert top.chunk_id == A
    assert (top.lexical_rank, top.semantic_rank) == (1, 2)
    assert (top.lexical_score, top.semantic_score) == (7.5, 0.4)


def test_chunk_missing_from_a_method_has_no_rank_for_it():
    fused = reciprocal_rank_fusion({"lexical": cands(A), "semantic": cands(B)})
    by_id = {f.chunk_id: f for f in fused}
    assert by_id[A].semantic_rank is None and by_id[A].semantic_score is None
    assert by_id[B].lexical_rank is None


def test_repeats_inside_one_list_count_once():
    fused = reciprocal_rank_fusion({"lexical": cands(A, A, B)})
    by_id = {f.chunk_id: f for f in fused}
    assert by_id[A].lexical_rank == 1
    assert by_id[B].lexical_rank == 2


def test_weights_can_favour_one_method():
    unweighted = reciprocal_rank_fusion({"lexical": cands(A), "semantic": cands(B)})
    weighted = reciprocal_rank_fusion(
        {"lexical": cands(A), "semantic": cands(B)}, weights={"semantic": 2.0}
    )
    assert [f.chunk_id for f in unweighted] == [A, B]  # tie, broken by chunk id
    assert [f.chunk_id for f in weighted] == [B, A]


def test_equal_scores_are_ordered_deterministically():
    first = reciprocal_rank_fusion({"lexical": cands(B), "semantic": cands(A)})
    second = reciprocal_rank_fusion({"lexical": cands(A), "semantic": cands(B)})
    assert [f.chunk_id for f in first] == [A, B]
    assert [f.chunk_id for f in second] == [A, B]