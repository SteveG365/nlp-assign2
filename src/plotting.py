# plots.py

from __future__ import annotations
import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
import itertools
import torch.nn.functional as F


def get_embedding_matrix(model):
    """
    Extract embedding matrix from a PyTorch model.
    """
    return model.embedding.weight.detach().cpu().numpy()


def l2_normalise_rows(X, eps = 1e-12):
    """
    L2-normalise each row vector.
    """
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    return X / np.clip(norms, eps, None)


def run_tsne(X, n_components = 2, perplexity = 30, random_state = 42, init: str = "pca"):
    """
    Run t-SNE on an embedding matrix.
    """
    tsne = TSNE(
        n_components=n_components,
        perplexity=perplexity,
        random_state=random_state,
        init=init,
    )
    return tsne.fit_transform(X)


def _prepare_vocab_subset(vocab, top_k: int):
    """
    Return first top_k vocab items.
    """
    top_k = min(top_k, len(vocab))
    indices = list(range(top_k))
    words = vocab[:top_k]
    return indices, words


def plot_tsne_top_k_words(model,vocab, top_k =100, figsize=(12, 12)):
    """
    Plot t-SNE for the first top_k tokens in the vocabulary.
    """
    X = get_embedding_matrix(model)
    X = l2_normalise_rows(X)

    indices, words = _prepare_vocab_subset(vocab, top_k)
    X_subset = X[indices]

    X_2d = run_tsne(X_subset, perplexity=30, random_state=42)

    plt.figure(figsize=figsize)
    plt.scatter(X_2d[:, 0], X_2d[:, 1], s=12)
    for i, word in enumerate(words):
        plt.annotate(word, (X_2d[i, 0], X_2d[i, 1]), fontsize=8)
    plt.xlabel("t-SNE dim 1")
    plt.ylabel("t-SNE dim 2")
    plt.show()




def plot_PCA_2d(model, word_to_idx, idx_to_word, words_to_plot):
    # get embedding matrix: shape (vocab_size, emb_dim)
    embeddings = model.embedding.weight.detach().cpu().numpy()

    valid_words = []
    valid_vectors = []

    for word in words_to_plot:
        if word in word_to_idx:
            idx = word_to_idx[word]
            valid_words.append(word)
            valid_vectors.append(embeddings[idx])

    valid_vectors = np.array(valid_vectors)

    # reduce to 2D
    pca = PCA(n_components=2)
    reduced = pca.fit_transform(valid_vectors)

    # plot
    plt.figure(figsize=(10, 8))
    plt.scatter(reduced[:, 0], reduced[:, 1])

    for i, word in enumerate(valid_words):
        plt.annotate(word, (reduced[i, 0], reduced[i, 1]))

    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.grid(True)
    plt.show()


def plot_tsne_2d(model, word_to_idx, idx_to_word, words_to_plot):

    embeddings = model.embedding.weight.detach().cpu().numpy()

    valid_words = []
    valid_vectors = []

    for word in words_to_plot:
        if word in word_to_idx:
            idx = word_to_idx[word]
            valid_words.append(word)
            valid_vectors.append(embeddings[idx])

    valid_vectors = np.array(valid_vectors)

    tsne = TSNE(n_components=2, random_state=42, perplexity=10)
    reduced = tsne.fit_transform(valid_vectors)

    # plot
    plt.figure(figsize=(10, 8))
    plt.scatter(reduced[:, 0], reduced[:, 1])

    for i, word in enumerate(valid_words):
        plt.annotate(word, (reduced[i, 0], reduced[i, 1]))

    plt.xlabel("x1")
    plt.ylabel("x2")
    plt.grid(True)
    plt.show()


def print_cosine_distances(words, word_to_idx, embedding_layer):
    """
    Prints pairwise cosine distances between selected words.
    """
    valid_words = [w for w in words if w in word_to_idx]
    missing_words = [w for w in words if w not in word_to_idx]

    if missing_words:
        print("Words not in vocabulary:", missing_words)

    # Get embedding matrix
    emb_weights = embedding_layer.weight.data  # shape: (vocab_size, emb_dim)

    print("\nPairwise cosine distances:\n")
    for w1, w2 in itertools.combinations(valid_words, 2):
        i1 = word_to_idx[w1]
        i2 = word_to_idx[w2]

        v1 = emb_weights[i1].unsqueeze(0)   # shape: (1, emb_dim)
        v2 = emb_weights[i2].unsqueeze(0)

        cos_sim = F.cosine_similarity(v1, v2).item()
        cos_dist = 1.0 - cos_sim

        print(f"{w1:15s} <-> {w2:15s} | cosine distance = {cos_dist:.4f}")

