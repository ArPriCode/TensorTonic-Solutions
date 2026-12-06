def chunk_document(text, chunk_size, overlap):
    """
    Returns: normalized overlapping text chunks
    """
    words = text.split()
    if not words:
        return []
    
    step = chunk_size - overlap
    chunks = []
    
    for i in range(0, len(words), step):
        chunk = words[i:i + chunk_size]
        chunks.append(" ".join(chunk))
        if i + chunk_size >= len(words):
            break
            
    return chunks