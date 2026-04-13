import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

def analyze(model, target_word="coronavirus", output_file='../output/semantic_similar_words.xlsx'):
    """Analyze semantic similarity words."""
    if target_word.lower() in model.wv:
        target_vector = model.wv[target_word.lower()]
        all_words = model.wv.index_to_key
        similarities = []
        for word in all_words:
            if word != target_word.lower():
                similarity = cosine_similarity([target_vector], [model.wv[word]])[0][0]
                similarities.append((word, similarity))
        sorted_similarities = sorted(similarities, key=lambda x: x[1], reverse=True)
        top_similar_words = sorted_similarities[:10]
        df = pd.DataFrame(top_similar_words, columns=['Word', 'Similarity'])
        df.to_excel(output_file, index=False)
        print(f"Top similar words saved to {output_file}")
        print("Top 10 similar words:")
        for word, similarity in top_similar_words:
            print(f'{word}: {similarity:.5f}')
        return True
    else:
        print(f"{target_word.lower()} not in vocabulary.")
        return False