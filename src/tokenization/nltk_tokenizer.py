import nltk
from nltk import word_tokenize, sent_tokenize

def tokenize(content):
    """Tokenize using NLTK."""
    nltk.download('punkt', quiet=True)
    sents = sent_tokenize(content)
    interpunctuations = [',', '.', ':', ';', '?', '(', ')', '[', ']', '&', '!', '*', '@', '#', '$', '%', '/', '\\', '—']
    words = []
    for sent in sents:
        sent_t = word_tokenize(sent)
        sent_t = [word.lower() for word in sent_t if word not in interpunctuations]
        words.append(sent_t)
    result = []
    for sent in words:
        result.append(' '.join(sent))
    with open("../output/nlkt_tokenized.txt",'w',encoding='utf-8') as f:
        f.write('\n'.join(result))
    return result