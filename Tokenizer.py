import pandas as pd
import random
from transformers import AutoTokenizer


def load_text_from_csv(file_path, text_column):
    df = pd.read_csv(file_path)

    text = " ".join(df[text_column].dropna().astype(str).tolist())

    return text


text = load_text_from_csv("train.csv", "text")

tokenizer = AutoTokenizer.from_pretrained("gpt2")

encoded_text = tokenizer.encode(text)

context_length = 100
batch_size = 4

starting_index = random.randint(
    0,
    len(encoded_text) - (batch_size * context_length) - 1
)

for i in range(
    starting_index,
    starting_index + batch_size * context_length,
    context_length
):

    input_seq = encoded_text[i : i + context_length]

    target_seq = encoded_text[i + 1 : i + 1 + context_length]