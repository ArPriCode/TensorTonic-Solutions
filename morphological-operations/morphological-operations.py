def morphological_op(image: list, kernel: list, operation: str) -> list:
    h, w = len(image), len(image[0])
    kh, kw = len(kernel), len(kernel[0])
    pad_h, pad_w = kh // 2, kw // 2

    padded = [[0] * (w + 2 * pad_w) for _ in range(h + 2 * pad_h)]
    for i in range(h):
        for j in range(w):
            padded[i + pad_h][j + pad_w] = image[i][j]

    active_offsets = [
        (ki, kj)
        for ki in range(kh)
        for kj in range(kw)
        if kernel[ki][kj] == 1
    ]

    output = [[0] * w for _ in range(h)]

    if operation == "erode":
        for i in range(h):
            for j in range(w):
                if all(padded[i + ki][j + kj] == 1 for ki, kj in active_offsets):
                    output[i][j] = 1
    elif operation == "dilate":
        for i in range(h):
            for j in range(w):
                if any(padded[i + ki][j + kj] == 1 for ki, kj in active_offsets):
                    output[i][j] = 1

    return output