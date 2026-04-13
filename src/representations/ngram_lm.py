import numpy as np
from collections import defaultdict, Counter
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import svds

class NGramLanguageModel:
    def __init__(self, n, vocab_size=10000, embedding_dim=100):
        self.n = n
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.vocab = {'<UNK>', '<START>', '<END>'}
        self.word_to_id = {}
        self.id_to_word = {}
        self.ngram_counts = defaultdict(lambda: defaultdict(float))
        self.context_counts = defaultdict(float)
        self.word_embeddings = None
        self.context_embeddings = None
        self.alpha = 0.1

    def build_vocab(self, text):
        """Build vocabulary."""
        words = text.split()
        word_counts = Counter(words)
        top_words = sorted(word_counts.items(), key=lambda x: x[1], reverse=True)
        top_words = top_words[:self.vocab_size-3]
        self.vocab.update(word for word, _ in top_words)
        self.word_to_id = {word: idx for idx, word in enumerate(self.vocab)}
        self.id_to_word = {idx: word for word, idx in self.word_to_id.items()}

    def build_cooccurrence_matrix(self, text):
        """Build co-occurrence matrix."""
        words = ['<START>'] + text.split() + ['<END>']
        vocab_size = len(self.vocab)
        rows, cols, data = [], [], []
        for i in range(len(words) - self.n + 1):
            context_words = words[i:i+self.n-1]
            target_word = words[i+self.n-1]
            context_ids = [self.word_to_id.get(w, self.word_to_id['<UNK>']) for w in context_words]
            target_id = self.word_to_id.get(target_word, self.word_to_id['<UNK>'])
            context = tuple(context_ids)
            self.ngram_counts[context][target_id] += 1
            self.context_counts[context] += 1
            for context_id in context_ids:
                rows.append(context_id)
                cols.append(target_id)
                data.append(1.0)
        M = csr_matrix((data, (rows, cols)), shape=(vocab_size, vocab_size))
        row_sums = M.sum(axis=1).A.flatten()
        row_sums[row_sums == 0] = 1
        M = csr_matrix(M / row_sums[:, np.newaxis])
        return M

    def factorize_matrix(self, M):
        """Factorize matrix using SVD."""
        U, S, Vt = svds(M, k=self.embedding_dim)
        S_sqrt = np.sqrt(S)
        self.word_embeddings = U * S_sqrt
        self.context_embeddings = Vt.T * S_sqrt

    def train(self, text):
        """Train the model."""
        self.build_vocab(text)
        M = self.build_cooccurrence_matrix(text)
        self.factorize_matrix(M)

    def get_word_vector(self, word):
        """Get word vector."""
        word_id = self.word_to_id.get(word, self.word_to_id['<UNK>'])
        return self.word_embeddings[word_id]

    def get_context_vector(self, context):
        """Get context vector."""
        context_words = context.split()[-self.n+1:]
        context_ids = [self.word_to_id.get(w, self.word_to_id['<UNK>']) for w in context_words]
        return np.mean([self.context_embeddings[i] for i in context_ids], axis=0)

    def predict_next(self, context):
        """Predict next word."""
        context_vec = self.get_context_vector(context)
        similarities = np.dot(self.word_embeddings, context_vec)
        best_id = np.argmax(similarities)
        best_word = self.id_to_word[best_id]
        exp_similarities = np.exp(similarities - np.max(similarities))
        probability = exp_similarities[best_id] / exp_similarities.sum()
        return best_word, float(probability)

    def generate(self, seed, length=10):
        """Generate text."""
        current = ['<START>'] + seed.split()
        result = current.copy()
        for _ in range(length):
            context = ' '.join(current[-(self.n-1):])
            next_word, _ = self.predict_next(context)
            if next_word == '<END>':
                break
            result.append(next_word)
            current = result[-self.n+1:]
        return ' '.join(result[1:])

    def get_similar_words(self, word, k=5):
        """Find k most similar words."""
        word_vec = self.get_word_vector(word)
        similarities = np.dot(self.word_embeddings, word_vec)
        top_k = np.argsort(similarities)[-k-1:-1][::-1]
        return [(self.id_to_word[i], similarities[i]) for i in top_k]

def train_model(tokenized_text):
    """Train N-gram language model."""
    model = NGramLanguageModel(3)
    model.train(tokenized_text)
    return model