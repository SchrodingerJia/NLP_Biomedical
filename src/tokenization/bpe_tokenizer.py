from transformers import AutoTokenizer

def tokenize(content):
    """Tokenize using pre-trained BERT tokenizer."""
    bert_tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
    max_length = 512
    result = []
    for i in range(0, len(content), max_length):
        chunk = content[i : i + max_length]
        tokens = bert_tokenizer.tokenize(chunk)
        result.append(" ".join(tokens))
    with open("../output/bert_tokenized.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(result))
    print("BERT tokenization results saved to `bert_tokenized.txt`")
    return result