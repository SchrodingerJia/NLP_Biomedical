import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
import random

kimi_BME={
    "viruses": ["virus", "coronavirus", "covid-19", "influenza", "2019-ncov", "sars-cov-2", "h5n1", "mers-cov", "norovirus", "hiv-1", "h1n1"],
    "diseases": ["infection", "disease", "pneumonia", "syndrome", "mortality", "cancer", "pathogen", "illness"],
    "proteins": ["protein", "proteins", "antibodies", "spike", "glycoprotein", "capsid", "membrane", "antigen", "antigens", "epitopes"],
    "genes": ["gene", "genes", "genome", "rna", "dna", "receptor", "genetic", "mutation", "mutations"],
    "cells": ["cells", "cell", "host", "cellular", "blood", "serum", "tissue", "antibody", "antibodies"],
    "treatments": ["treatment", "therapy", "vaccine", "vaccines", "antiviral", "care", "diagnosis", "diagnostic", "drug", "drugs"],
    "epidemiology": ["outbreak", "epidemic", "pandemic", "transmission", "quarantine", "prevention", "public", "surveillance", "population", "spread"],
    "research": ["study", "analysis", "data", "research", "model", "models", "sequencing", "clinical", "review", "findings"],
    "symptoms": ["symptoms", "fever", "cough", "dyspnea", "fatigue", "headache", "sore throat", "shortness of breath"],
    "methods": ["methods", "assay", "pcr", "rt-pcr", "sequencing", "imaging", "tools", "test", "tests", "diagnostic"],
    "public_health": ["health", "public", "hospital", "hospitals", "healthcare", "prevention", "quarantine", "epidemiology", "surveillance"],
    "miscellaneous": ["cases", "patients", "human", "novel", "background", "severity", "risk", "control", "management", "response"]
}

def visualize(model, BME=kimi_BME, max_words=1000, seed=1022):
    """Visualize biomedical entity embeddings using t-SNE."""
    random.seed(seed)
    BMEs = [word for words in list(BME.values()) for word in words]
    BME_classes = list(BME.keys())
    vocab = model.wv.index_to_key
    vocab_1 = list(filter(lambda x: x in BMEs, vocab))
    vocab_2 = random.sample(vocab, max_words - len(vocab_1))
    vocab = vocab_1 + vocab_2
    word_vectors = model.wv[vocab]
    if len(vocab) > max_words:
        np.random.seed(seed)
        indices = np.random.choice(len(vocab), max_words, replace=False)
        vocab = [vocab[i] for i in indices]
        word_vectors = word_vectors[indices]
    tsne = TSNE(n_components=2, random_state=seed, perplexity=75, init='pca', n_iter=1000)
    reduced_embeddings = tsne.fit_transform(word_vectors)
    colors = ['pink', 'blue', 'green', 'yellow', 'purple', 'magenta', 'red', 'orange', 'cyan', 'lawngreen', 'olive', 'lightblue']
    colors = dict(zip(BME_classes, colors[:len(BME_classes)]))
    plt.figure(figsize=(14, 10))
    l = {}
    for i, word in enumerate(vocab):
        x, y = reduced_embeddings[i]
        for c in BME_classes:
            if word in BME[c]:
                color = colors[c]
                size = 30
                l[c] = (x, y, color)
                break
            else:
                color = 'gray'
                size = 5
        plt.scatter(x, y, color=color, s=size)
        plt.text(x + 0.2, y + 0.2, word, fontsize=0.3*size, color=color)
    for key, value in l.items():
        plt.scatter(value[0], value[1], color=value[2], s=size, label=key)
    plt.title("t-SNE Visualization of Biomedical Entity Embeddings")
    plt.legend()
    plt.show()