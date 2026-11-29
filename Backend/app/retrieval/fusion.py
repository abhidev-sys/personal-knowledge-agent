"""Reciprocal Rank Fusion: merge ranked lists whose scores are not comparable."""
import uuid
from collections.abc import Mapping, Sequence

from app.retrieval.types import Candidate, FusedCandidate


def reciprocal_rank_fusion(
    rankings: Mapping[str, Sequence[Candidate]],
    *,
    k: int = 60,
    weights: Mapping[str, float] | None = None,
) -> list[FusedCandidate]:
    """Each list must be sorted best first. Keys: "lexical" and/or "semantic".

    fused score = sum over lists of weight / (k + rank). A chunk repeated inside one list is
    counted once. Ties are broken by best rank, then by chunk id, so results are deterministic.
    """
    table: dict[uuid.UUID, dict[str, dict[str, float | int]]] = {}
    fused_scores: dict[uuid.UUID, float] = {}
    for name, candidates in rankings.items():
        weight = (weights or {}).get(name, 1.0)
        seen: set[uuid.UUID] = set()
        rank = 0
        for candidate in candidates:
            if candidate.chunk_id in seen:
                continue
            seen.add(candidate.chunk_id)
            rank += 1
            entry = table.setdefault(candidate.chunk_id, {"rank": {}, "score": {}})
            entry["rank"][name] = rank
            entry["score"][name] = candidate.score
            fused_scores[candidate.chunk_id] = fused_scores.get(candidate.chunk_id, 0.0) + weight / (
                k + rank
            )

    fused: list[FusedCandidate] = []
    for chunk_id, entry in table.items():
        ranks = entry["rank"]
        scores = entry["score"]
        fused.append(
            FusedCandidate(
                chunk_id=chunk_id,
                fused_score=fused_scores[chunk_id],
                lexical_rank=int(ranks["lexical"]) if "lexical" in ranks else None,
                semantic_rank=int(ranks["semantic"]) if "semantic" in ranks else None,
                lexical_score=float(scores["lexical"]) if "lexical" in scores else None,
                semantic_score=float(scores["semantic"]) if "semantic" in scores else None,
            )
        )

    def sort_key(item: FusedCandidate) -> tuple[float, int, str]:
        best = min(r for r in (item.lexical_rank, item.semantic_rank) if r is not None)
        return (-item.fused_score, best, str(item.chunk_id))

    fused.sort(key=sort_key)
    return fused