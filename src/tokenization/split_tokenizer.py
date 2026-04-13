import re
import random
from collections import Counter

def tokenize(content):
    """Tokenize using Python's split() method."""
    words = []
    lines = content.split('\n')
    for line in lines:
        words.extend(re.split(r"\W+", line))
    words = [word for word in words if word]
    word_counts = Counter(words)
    weighted_sample = random.choices(list(word_counts.keys()), weights=word_counts.values(), k=20)
    print("Weighted sample:", " ".join(weighted_sample))
    result = ' '.join(words)
    return result