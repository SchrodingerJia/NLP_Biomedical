import sys
import os

from projects.reorgnized.NLP_Biomedical.src.exploration import bme_tsne_visualization, cooccurrence_analysis, semantic_similarity
from projects.reorgnized.NLP_Biomedical.src.representations import ngram_lm, skipgram_ns
from projects.reorgnized.NLP_Biomedical.src.tokenization import bpe_tokenizer, nltk_tokenizer, split_tokenizer
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from projects.reorgnized.NLP_Biomedical.data import data_parser
from projects.reorgnized.NLP_Biomedical.src.tokenization import custom_bpe_tokenizer
from projects.reorgnized.NLP_Biomedical.src.representations import bert_mlm
from projects.reorgnized.NLP_Biomedical.src.exploration import tsne_visualization

def main():
    """Main pipeline for the project."""
    print("Starting Biomedical Word Representation Project...")
    
    # Step 1: Parse data
    print("\nStep 1: Parsing data...")
    data_parser.parse_metadata()
    
    # Step 2: Tokenization
    print("\nStep 2: Tokenization...")
    with open("../data/titles_abstracts.txt", 'r', encoding='utf-8') as f:
        content = f.read()
    
    # Track 2.1: Split tokenizer
    result_split = split_tokenizer.tokenize(content)
    
    # Track 2.2: NLTK tokenizer
    result_nltk = nltk_tokenizer.tokenize(content)
    
    # Track 2.3: BPE tokenizer
    result_bpe = bpe_tokenizer.tokenize(content)
    
    # Track 2.4: Custom BPE tokenizer
    result_custom_bpe = custom_bpe_tokenizer.tokenize(content)
    
    # Step 3: Word Representations
    print("\nStep 3: Building word representations...")
    
    # Track 3.1: N-gram Language Model
    model_ngram = ngram_lm.train_model(result_split)
    
    # Track 3.2: Skip-gram with Negative Sampling
    model_skipgram = skipgram_ns.train_model(result_nltk)
    
    # Track 3.3: BERT MLM
    embeddings_bert = bert_mlm.train_model()
    
    # Step 4: Exploration
    print("\nStep 4: Exploring word representations...")
    
    # Track 4.1: t-SNE Visualization
    tsne_visualization.visualize(model_skipgram)
    
    # Track 4.2: Biomedical Entities t-SNE Visualization
    bme_tsne_visualization.visualize(model_skipgram)
    
    # Track 4.3: Co-occurrence Analysis
    cooccurrence_analysis.analyze(model_ngram, target_word='coronavirus')
    
    # Track 4.4: Semantic Similarity Analysis
    semantic_similarity.analyze(model_skipgram, target_word='coronavirus')
    
    print("\nProject completed successfully!")

if __name__ == "__main__":
    main()