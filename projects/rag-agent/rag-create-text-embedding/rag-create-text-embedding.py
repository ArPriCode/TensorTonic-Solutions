import math

def create_chunk_embeddings(chunks, token_embeddings, attention_masks):
    results = []
    
    for chunk, tokens, masks in zip(chunks, token_embeddings, attention_masks):
        active_tokens = [vec for vec, m in zip(tokens, masks) if m == 1]
        num_active = len(active_tokens)
        dim = len(active_tokens[0])
        
        mean_vec = [
            sum(vec[d] for vec in active_tokens) / num_active
            for d in range(dim)
        ]
        
        norm = math.sqrt(sum(x * x for x in mean_vec))
        
        if norm > 0:
            embedding = [x / norm for x in mean_vec]
        else:
            embedding = [0.0] * dim
            
        record = dict(chunk)
        record["embedding"] = embedding
        results.append(record)
        
    return results