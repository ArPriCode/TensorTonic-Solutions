def build_context(retrieved_chunks, max_words):
    blocks = []
    total_words = 0
    for chunk in retrieved_chunks:
        words = len(chunk["text"].split())
        if total_words + words > max_words:
            break
        blocks.append(f"[{chunk['id']}]\n{chunk['text']}")
        total_words += words
    return "\n\n".join(blocks)