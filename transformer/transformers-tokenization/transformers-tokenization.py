class SimpleTokenizer:
    def __init__(self):
        self.word_to_id = {}
        self.id_to_word = {}
        self.vocab_size = 0
        self.pad_token = "<PAD>"
        self.unk_token = "<UNK>"
        self.bos_token = "<BOS>"
        self.eos_token = "<EOS>"

    def build_vocab(self, texts: list[str]) -> None:
        self.word_to_id = {
            self.pad_token: 0,
            self.unk_token: 1,
            self.bos_token: 2,
            self.eos_token: 3,
        }
        self.id_to_word = {v: k for k, v in self.word_to_id.items()}

        words = set()
        for text in texts:
            words.update(text.lower().split())

        for idx, word in enumerate(sorted(words), start=4):
            self.word_to_id[word] = idx
            self.id_to_word[idx] = word

        self.vocab_size = len(self.word_to_id)

    def encode(self, text: str) -> list[int]:
        unk_id = self.word_to_id[self.unk_token]
        return [self.word_to_id.get(word, unk_id) for word in text.lower().split()]

    def decode(self, ids: list[int]) -> str:
        return " ".join(self.id_to_word.get(idx, self.unk_token) for idx in ids)