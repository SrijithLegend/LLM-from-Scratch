import random
import numpy as np
import tensorflow as tf
from transformers import AutoTokenizer
from tokenizer import load_text_from_csv


text = load_text_from_csv("train.csv", "text")

tokenizer = AutoTokenizer.from_pretrained("gpt2")
encoded_text = tokenizer.encode(text)

context_length = 100
batch_size = 4
embedding_dim = 128

split_index = int(0.9 * len(encoded_text))

train_data = encoded_text[:split_index]
val_data = encoded_text[split_index:]


def get_batch(data, batch_size, context_length):
    X = []
    y = []

    for _ in range(batch_size):
        starting_index = random.randint(0, len(data) - context_length - 1)

        input_seq = data[starting_index : starting_index + context_length]
        target_seq = data[starting_index + 1 : starting_index + context_length + 1]

        X.append(input_seq)
        y.append(target_seq)

    return np.array(X), np.array(y)


X_train, y_train = get_batch(train_data, batch_size, context_length)

vocab_size = tokenizer.vocab_size

token_embedding = tf.keras.layers.Embedding(
    input_dim=vocab_size,
    output_dim=embedding_dim
)

position_embedding = tf.keras.layers.Embedding(
    input_dim=context_length,
    output_dim=embedding_dim
)

token_vectors = token_embedding(X_train)

positions = tf.range(start=0, limit=context_length, delta=1)

position_vectors = position_embedding(positions)

final_embeddings = token_vectors + position_vectors

print("X shape:", X_train.shape)
print("Token embedding shape:", token_vectors.shape)
print("Position embedding shape:", position_vectors.shape)
print("Final embedding shape:", final_embeddings.shape)