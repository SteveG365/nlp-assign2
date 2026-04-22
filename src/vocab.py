# build the vocabulary
from collections import Counter


MIN_FREQ = 2        # minimum frequency for a token to get added to vocab

def build_frequency(tokens_list):
    """
    Builds the frquency 
    """
    counter = Counter()
    for tok in tokens_list:
        counter.update(tok)
    return counter


def build_vocab(tokens_list, min_freq=2):
    counter = build_frequency(tokens_list)

    # start with special tokens
    word_to_idx = {
        "<pad>": 0,
        "<unk>": 1,
    }

    idx_to_word = {
        0: "<pad>",
        1: "<unk>",
    }

    idx = 2

    for word, freq in counter.items():
        if freq >= min_freq:
            word_to_idx[word] = idx
            idx_to_word[idx] = word
            idx += 1

    return word_to_idx, idx_to_word

def encode_tokens(tokens_list, word_to_idx):
    """
    Function mapping the the dataset into a sequence
    of integers corresponding to the token index.
    """
    encoded = []

    for sentence in tokens_list:
        encoded_sentence = [
            word_to_idx.get(word, word_to_idx["<unk>"])
            for word in sentence
        ]
        encoded.append(encoded_sentence)

    return encoded


def make_cbow_dataset(encoded_sentences, window_size=2):
    """
    A function that converts the encoded sentences into pairings of
    context words and targets
    """
    contexts = []
    targets = []

    for sentence in encoded_sentences:
        if len(sentence) < 2 * window_size + 1: #
            continue

        for i in range(window_size, len(sentence) - window_size):
            target = sentence[i]

            left_context = sentence[i - window_size:i]
            right_context = sentence[i + 1:i + window_size + 1]
            context = left_context + right_context

            contexts.append(context)
            targets.append(target)

    return contexts, targets