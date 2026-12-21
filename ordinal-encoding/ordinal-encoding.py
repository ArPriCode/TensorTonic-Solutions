def ordinal_encoding(values: list, ordering: list) -> list:
    mapping = {category: index for index, category in enumerate(ordering)}
    return [mapping[value] for value in values]