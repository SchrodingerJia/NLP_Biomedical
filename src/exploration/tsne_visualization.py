import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
import random

def visualize(model, max_words=1000, seed=1022):
    """Visualize word embeddings using t-SNE."""
    random.seed(seed)
    vocab = model.wv.index_to_key
    if len(vocab) > max_words:
        vocab = random.sample(vocab, max_words)
    word_vectors = model.wv[vocab]
    tsne = TSNE(n_components=2, random_state=seed, perplexity=75, init='pca', n_iter=1000)
    reduced_embeddings = tsne.fit_transform(word_vectors)
    plt.figure(figsize=(14, 10))
    for i, word in enumerate(vocab):
        x, y = reduced_embeddings[i]
        plt.scatter(x, y, color='blue', s=10)
        plt.text(x + 0.2, y + 0.2, word, fontsize=8, color='gray')
    plt.title("t-SNE Visualization of Word Embeddings")
    plt.show()