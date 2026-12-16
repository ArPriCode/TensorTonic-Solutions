def linear_interpolation(values: list) -> list:
    res = list(values)
    n = len(res)
    i = 0
    while i < n:
        if res[i] is None:
            left = i - 1
            right = i
            while right < n and res[right] is None:
                right += 1
            v_left = res[left]
            v_right = res[right]
            for j in range(left + 1, right):
                res[j] = v_left + ((j - left) / (right - left)) * (v_right - v_left)
            i = right
        else:
            i += 1
    return res