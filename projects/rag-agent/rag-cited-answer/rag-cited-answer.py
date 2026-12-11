import re

ABSTENTION_ANSWER = "I don't know based on the provided context."
CITATION_PATTERN = r"\[([A-Za-z0-9][A-Za-z0-9_-]*)\]"

def validate_citations(answer, retrieved_ids):
    trimmed = answer.strip()
    if not trimmed:
        return {"answer": ABSTENTION_ANSWER, "citations": []}
    
    raw_citations = re.findall(CITATION_PATTERN, trimmed)
    if not raw_citations:
        return {"answer": ABSTENTION_ANSWER, "citations": []}
    
    retrieved_set = set(retrieved_ids)
    unique_citations = []
    seen = set()
    
    for cid in raw_citations:
        if cid not in retrieved_set:
            return {"answer": ABSTENTION_ANSWER, "citations": []}
        if cid not in seen:
            seen.add(cid)
            unique_citations.append(cid)
            
    return {"answer": trimmed, "citations": unique_citations}