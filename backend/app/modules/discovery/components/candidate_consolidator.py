import logging
from typing import Any, Dict, List

logger = logging.getLogger(__name__)


class CandidateConsolidator:
    """
    Consolidates candidate papers from multiple retrieval queries.
    Deduplicates candidates using canonical DOIs as keys while preserving retrieval provenance.
    """

    def consolidate(self, normalized_candidates: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Deduplicate candidates by canonical DOI and aggregate matched query provenance.

        :param normalized_candidates: List of candidate dicts with normalized DOIs.
        :return: Deduplicated list of candidate dicts with merged matched_query_ids.
        """
        consolidated_map: Dict[str, Dict[str, Any]] = {}

        for candidate in normalized_candidates:
            doi = candidate["doi"]
            if not doi:
                continue

            if doi not in consolidated_map:
                # Copy candidate dictionary and wrap query IDs in a set for unique tracking
                candidate_copy = dict(candidate)
                candidate_copy["matched_query_ids"] = set(candidate.get("matched_query_ids", []))
                candidate_copy["provenance"] = [
                    {
                        "query_id": qid,
                        "source_rank": candidate.get("source_rank", 1),
                        "source_record_reference": candidate.get("source_record_reference"),
                    }
                    for qid in candidate.get("matched_query_ids", [])
                ]
                consolidated_map[doi] = candidate_copy
            else:
                existing = consolidated_map[doi]
                # Merge query IDs and append provenance
                for qid in candidate.get("matched_query_ids", []):
                    existing["matched_query_ids"].add(qid)
                    existing["provenance"].append({
                        "query_id": qid,
                        "source_rank": candidate.get("source_rank", 1),
                        "source_record_reference": candidate.get("source_record_reference"),
                    })

        # Convert set of matched_query_ids back to sorted lists
        result: List[Dict[str, Any]] = []
        for candidate in consolidated_map.values():
            candidate["matched_query_ids"] = sorted(list(candidate["matched_query_ids"]))
            result.append(candidate)

        logger.info(f"Consolidated {len(normalized_candidates)} raw records into {len(result)} unique paper(s).")
        return result

