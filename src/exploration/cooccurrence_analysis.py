import pandas as pd

def analyze(model, target_word='coronavirus', k=10, output_file='../output/cooccurrence_words.xlsx'):
    """Analyze co-occurrence words."""
    if hasattr(model, 'vocab') and target_word in model.vocab:
        cooccurrence_words = model.get_similar_words(target_word, k)
        print("Top 10 similar words:")
        for word, similarity in cooccurrence_words:
            print(f'{word}: {similarity:.5f}')
        df = pd.DataFrame(cooccurrence_words, columns=['Word', 'Similarity'])
        df.to_excel(output_file, index=False)
        print(f"Co-occurrence words saved to {output_file}")
        return True
    else:
        print(f"{target_word} not in vocabulary.")
        return False