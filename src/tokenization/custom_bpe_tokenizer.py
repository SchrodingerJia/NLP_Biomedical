from tokenizers import Tokenizer, models, trainers, pre_tokenizers

def tokenize(content):
    """Train and use a custom BPE tokenizer."""
    print("Training BPE tokenizer...")
    bpe_tokenizer = Tokenizer(models.BPE())
    bpe_tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    trainer = trainers.BpeTrainer(special_tokens=["<unk>", "<pad>", "<s>", "</s>"])
    bpe_tokenizer.train(files=["../data/titles_abstracts.txt"], trainer=trainer)
    bpe_tokenizer.save("../models/biomedical_bpe.json")
    bpe_tokenizer = Tokenizer.from_file("../models/biomedical_bpe.json")
    bpe_tokens = bpe_tokenizer.encode(content)
    with open("../output/bpe_tokenized.txt", "w", encoding="utf-8") as f:
        f.write(" ".join(bpe_tokens.tokens))
    print("BPE tokenization results saved to `bpe_tokenized.txt`")
    return bpe_tokens