from gensim.models import Word2Vec

def train_model(tokenized_text):
    """Train Skip-gram with Negative Sampling model."""
    tokens = [sent.split(' ') for sent in tokenized_text]
    model = Word2Vec(
        sentences=tokens[:20000],
        vector_size=256,
        window=5,
        sg=1,
        negative=10,
        min_count=2,
        workers=4,
        epochs=10
    )
    vocab = model.wv.index_to_key
    for word in vocab[:5]:
        vector = model.wv[word]
        print(f"Word: {word}, Vector: {vector[:5]}...")
    return model