def average_pooling_2d(X: list, pool_size: int) -> list:
    h_out = len(X) // pool_size
    w_out = len(X[0]) // pool_size
    area = pool_size * pool_size
    
    out = []
    for i in range(h_out):
        row = []
        for j in range(w_out):
            window_sum = 0.0
            for a in range(pool_size):
                for b in range(pool_size):
                    window_sum += X[i * pool_size + a][j * pool_size + b]
            row.append(window_sum / area)
        out.append(row)
        
    return out