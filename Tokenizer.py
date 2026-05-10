def tokenize(text):

    chars = sorted(list(set(text.lower())))

    stoi = {ch: i for i, ch in enumerate(chars)}
    itos = {i: ch for ch, i in stoi.items()}

    print(f"Vocabulary: {chars}")

    def encode(text):
        return [stoi[ch] for ch in text.lower()]

    def decode(encoded):
        return "".join([itos[i] for i in encoded])

    encoded_list = encode(text)
    print(f"Encoded: {encoded_list}")

    decoded_text = decode(encoded_list)
    print(f"Decoded: {decoded_text}")

tokenize("Srijith is the best")