from embedding import final_embeddings, token_vectors
import keras
import tensorflow as tf
import random


import tensorflow as tf


class SelfAttention(tf.keras.layers.Layer):
    def __init__(self, embedding_dim):
        super().__init__()

        self.query_layer = tf.keras.layers.Dense(embedding_dim)
        self.key_layer = tf.keras.layers.Dense(embedding_dim)
        self.value_layer = tf.keras.layers.Dense(embedding_dim)

    def call(self, x):
        Q = self.query_layer(x)
        K = self.key_layer(x)
        V = self.value_layer(x)

        scores = tf.matmul(Q, K, transpose_b=True)

        dk = tf.cast(tf.shape(K)[-1], tf.float32)
        scores = scores / tf.math.sqrt(dk)

        context_length = tf.shape(x)[1]

        mask = tf.linalg.band_part(
            tf.ones((context_length, context_length)),
            -1,
            0
        )

        scores = tf.where(mask == 0, -1e9, scores)
        attention_weights = tf.nn.softmax(scores, axis=-1)
        output = tf.matmul(attention_weights, V)

        return output