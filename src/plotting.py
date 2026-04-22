# plots.py
"""
Utility plotting functions for visualising learned embeddings.

Designed for PyTorch embedding models (e.g. CBOW) where the embedding
matrix is available as:

    model.embedding.weight

These functions support:
    1. Basic t-SNE of all embeddings
    2. t-SNE of only the top-k most frequent words
    3. t-SNE coloured by hand-defined semantic categories
    4. t-SNE of nearest-neighbour neighbourhoods for selected query words
    5. Comparison of embeddings before vs after training
    6. t-SNE of sentence embeddings coloured by class label

Notes:
- t-SNE is stochastic; set random_state for reproducibility.
- t-SNE preserves local rather than global structure.
- For large vocabularies, always prefer plotting a subset.
"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA


# ---------------------------------------------------------------------
# Core helpers
# ---------------------------------------------------------------------

def get_embedding_matrix(model) -> np.ndarray:
    """
    Extract embedding matrix from a PyTorch model.

    Args:
        model: PyTorch model with attribute `embedding.weight`

    Returns:
        np.ndarray of shape (vocab_size, emb_dim)
    """
    return model.embedding.weight.detach().cpu().numpy()


def l2_normalise_rows(X: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """
    L2-normalise each row vector.

    Args:
        X: array of shape (n, d)
        eps: numerical stability constant

    Returns:
        row-normalised array
    """
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    return X / np.clip(norms, eps, None)


def run_tsne(
    X: np.ndarray,
    n_components: int = 2,
    perplexity: float = 30,
    random_state: int = 42,
    init: str = "pca",
) -> np.ndarray:
    """
    Run t-SNE on an embedding matrix.

    Args:
        X: array of shape (n, d)
        n_components: 2 for 2D plotting
        perplexity: t-SNE perplexity
        random_state: reproducibility seed
        init: initialisation method

    Returns:
        X_2d: array of shape (n, 2)
    """
    tsne = TSNE(
        n_components=n_components,
        perplexity=perplexity,
        random_state=random_state,
        init=init,
    )
    return tsne.fit_transform(X)


def _annotate_points(ax, X_2d: np.ndarray, labels: list[str], max_labels: int | None = None):
    """
    Annotate 2D scatter points with text labels.

    Args:
        ax: matplotlib axis
        X_2d: shape (n, 2)
        labels: list of text labels
        max_labels: if given, only annotate first max_labels points
    """
    n = len(labels) if max_labels is None else min(len(labels), max_labels)
    for i in range(n):
        ax.annotate(labels[i], (X_2d[i, 0], X_2d[i, 1]), fontsize=8, alpha=0.85)


def _prepare_vocab_subset(vocab, top_k: int):
    """
    Return first top_k vocab items.

    Args:
        vocab: list of vocab tokens ordered by index
        top_k: number to keep

    Returns:
        indices, words
    """
    top_k = min(top_k, len(vocab))
    indices = list(range(top_k))
    words = vocab[:top_k]
    return indices, words

def plot_tsne_all_embeddings(
    model,
    figsize=(8, 8),
    perplexity: float = 30,
    random_state: int = 42,
    normalise: bool = True,
    point_size: float = 8,
    title: str = "t-SNE of all embeddings",
):
    """
    Plot t-SNE for all embeddings in the model.

    Args:
        model: PyTorch model with embedding layer
        figsize: figure size
        perplexity: t-SNE perplexity
        random_state: seed
        normalise: whether to L2-normalise embeddings first
        point_size: scatter point size
        title: plot title
    """
    X = get_embedding_matrix(model)
    if normalise:
        X = l2_normalise_rows(X)

    X_2d = run_tsne(X, perplexity=perplexity, random_state=random_state)

    plt.figure(figsize=figsize)
    plt.scatter(X_2d[:, 0], X_2d[:, 1], s=point_size)
    plt.title(title)
    plt.xlabel("t-SNE dim 1")
    plt.ylabel("t-SNE dim 2")
    plt.show()


def plot_tsne_top_k_words(
    model,
    vocab: list[str],
    top_k: int = 500,
    figsize=(12, 12),
    perplexity: float = 30,
    random_state: int = 42,
    normalise: bool = True,
    point_size: float = 12,
    annotate: bool = True,
    title: str = "t-SNE of top-k word embeddings",
):
    """
    Plot t-SNE for the first top_k tokens in the vocabulary.

    Assumes vocab ordering matches embedding row ordering.

    Args:
        model: PyTorch model with embedding layer
        vocab: list of tokens ordered by embedding index
        top_k: number of tokens to show
        figsize: figure size
        perplexity: t-SNE perplexity
        random_state: seed
        normalise: whether to L2-normalise first
        point_size: scatter point size
        annotate: whether to label points
        title: plot title
    """
    X = get_embedding_matrix(model)
    if normalise:
        X = l2_normalise_rows(X)

    indices, words = _prepare_vocab_subset(vocab, top_k)
    X_subset = X[indices]

    X_2d = run_tsne(X_subset, perplexity=perplexity, random_state=random_state)

    plt.figure(figsize=figsize)
    plt.scatter(X_2d[:, 0], X_2d[:, 1], s=point_size)
    if annotate:
        for i, word in enumerate(words):
            plt.annotate(word, (X_2d[i, 0], X_2d[i, 1]), fontsize=8)
    plt.title(title)
    plt.xlabel("t-SNE dim 1")
    plt.ylabel("t-SNE dim 2")
    plt.show()




def plot_tsne_semantic_categories(
    model,
    vocab: list[str],
    category_word_map: dict[str, set[str] | list[str]],
    top_k: int = 500,
    figsize=(12, 10),
    perplexity: float = 30,
    random_state: int = 42,
    normalise: bool = True,
    point_size: float = 18,
    annotate: bool = True,
    default_category: str = "other",
    title: str = "t-SNE of embeddings coloured by semantic category",
):
    """
    Plot t-SNE for top-k vocab items coloured by hand-defined categories.

    Example:
        category_word_map = {
            "business": {"market", "stocks", "oil", "bank"},
            "sports": {"team", "game", "season", "player"},
            "tech": {"software", "internet", "microsoft", "computer"},
            "politics": {"president", "government", "minister", "election"},
        }

    Args:
        model: PyTorch model with embedding layer
        vocab: token list ordered by embedding index
        category_word_map: maps category name -> collection of words
        top_k: number of tokens to include
        figsize: figure size
        perplexity: t-SNE perplexity
        random_state: seed
        normalise: whether to L2-normalise
        point_size: scatter point size
        annotate: whether to annotate points
        default_category: label for uncategorised words
        title: plot title
    """
    X = get_embedding_matrix(model)
    if normalise:
        X = l2_normalise_rows(X)

    indices, words = _prepare_vocab_subset(vocab, top_k)
    X_subset = X[indices]

    # convert all sets/lists to sets for fast lookup
    category_word_map = {
        cat: set(word_list) for cat, word_list in category_word_map.items()
    }

    categories = list(category_word_map.keys()) + [default_category]
    cat_to_id = {cat: i for i, cat in enumerate(categories)}

    point_categories = []
    for word in words:
        assigned = default_category
        for cat, word_set in category_word_map.items():
            if word in word_set:
                assigned = cat
                break
        point_categories.append(cat_to_id[assigned])

    X_2d = run_tsne(X_subset, perplexity=perplexity, random_state=random_state)

    plt.figure(figsize=figsize)
    scatter = plt.scatter(
        X_2d[:, 0],
        X_2d[:, 1],
        c=point_categories,
        s=point_size,
        cmap="tab10",
    )

    if annotate:
        for i, word in enumerate(words):
            plt.annotate(word, (X_2d[i, 0], X_2d[i, 1]), fontsize=8)

    handles, _ = scatter.legend_elements()
    plt.legend(handles, categories, title="Category")
    plt.title(title)
    plt.xlabel("t-SNE dim 1")
    plt.ylabel("t-SNE dim 2")
    plt.show()



def cosine_similarity_matrix(X: np.ndarray, query_vec: np.ndarray) -> np.ndarray:
    """
    Compute cosine similarity between every row in X and query_vec.

    Args:
        X: shape (n, d), assumed normalised or not
        query_vec: shape (d,)

    Returns:
        similarities of shape (n,)
    """
    Xn = l2_normalise_rows(X)
    qn = query_vec / np.clip(np.linalg.norm(query_vec), 1e-12, None)
    return Xn @ qn


def nearest_neighbors(
    embeddings: np.ndarray,
    word: str,
    word2idx: dict[str, int],
    k: int = 10,
):
    """
    Return the k nearest neighbors of a word by cosine similarity.

    Args:
        embeddings: embedding matrix, shape (vocab_size, emb_dim)
        word: query token
        word2idx: token -> index mapping
        k: number of neighbors to return

    Returns:
        list of neighbour indices (excluding the word itself)
    """
    if word not in word2idx:
        raise ValueError(f"Word '{word}' not found in word2idx.")

    idx = word2idx[word]
    sims = cosine_similarity_matrix(embeddings, embeddings[idx])
    order = np.argsort(-sims)

    neighbors = [i for i in order if i != idx][:k]
    return neighbors


def plot_tsne_neighborhoods(
    model,
    vocab: list[str],
    word2idx: dict[str, int],
    query_words: list[str],
    k: int = 10,
    figsize=(12, 10),
    perplexity: float = 20,
    random_state: int = 42,
    normalise: bool = True,
    point_size: float = 30,
    title: str = "t-SNE of local embedding neighbourhoods",
):
    """
    Plot t-SNE of neighborhoods around selected query words.

    Each query word and its nearest neighbours are included. Points are coloured
    by which query word they came from.

    Args:
        model: PyTorch model with embedding layer
        vocab: token list ordered by index
        word2idx: token -> index mapping
        query_words: list of words to inspect
        k: neighbours per query word
        figsize: figure size
        perplexity: t-SNE perplexity
        random_state: seed
        normalise: whether to L2-normalise
        point_size: scatter point size
        title: plot title
    """
    X = get_embedding_matrix(model)
    if normalise:
        X = l2_normalise_rows(X)

    subset_indices = []
    subset_labels = []
    subset_group_ids = []

    for group_id, word in enumerate(query_words):
        if word not in word2idx:
            print(f"Skipping '{word}' because it is not in the vocabulary.")
            continue

        query_idx = word2idx[word]
        nn_indices = nearest_neighbors(X, word, word2idx, k=k)

        all_indices = [query_idx] + nn_indices
        for idx in all_indices:
            subset_indices.append(idx)
            subset_labels.append(vocab[idx])
            subset_group_ids.append(group_id)

    # remove duplicates while preserving first occurrence
    seen = set()
    unique_indices = []
    unique_labels = []
    unique_group_ids = []

    for idx, label, gid in zip(subset_indices, subset_labels, subset_group_ids):
        if idx not in seen:
            seen.add(idx)
            unique_indices.append(idx)
            unique_labels.append(label)
            unique_group_ids.append(gid)

    X_subset = X[unique_indices]
    X_2d = run_tsne(X_subset, perplexity=perplexity, random_state=random_state)

    plt.figure(figsize=figsize)
    scatter = plt.scatter(
        X_2d[:, 0],
        X_2d[:, 1],
        c=unique_group_ids,
        s=point_size,
        cmap="tab10",
    )

    for i, label in enumerate(unique_labels):
        plt.annotate(label, (X_2d[i, 0], X_2d[i, 1]), fontsize=9)

    handles, _ = scatter.legend_elements()
    plt.legend(handles, query_words[:len(handles)], title="Query word")
    plt.title(title)
    plt.xlabel("t-SNE dim 1")
    plt.ylabel("t-SNE dim 2")
    plt.show()


def plot_tsne_before_after_training(
    random_embeddings: np.ndarray,
    trained_embeddings: np.ndarray,
    vocab: list[str] | None = None,
    top_k: int = 300,
    figsize=(16, 7),
    perplexity: float = 30,
    random_state: int = 42,
    normalise: bool = True,
    annotate: bool = False,
    point_size: float = 10,
):
    """
    Compare random embeddings to trained embeddings side by side.

    Args:
        random_embeddings: initial embedding matrix, shape (vocab_size, d)
        trained_embeddings: final embedding matrix, shape (vocab_size, d)
        vocab: optional token list for annotations
        top_k: number of rows to plot
        figsize: figure size
        perplexity: t-SNE perplexity
        random_state: seed
        normalise: whether to normalise first
        annotate: whether to write vocab labels
        point_size: scatter point size
    """
    top_k = min(top_k, random_embeddings.shape[0], trained_embeddings.shape[0])

    X0 = random_embeddings[:top_k]
    X1 = trained_embeddings[:top_k]

    if normalise:
        X0 = l2_normalise_rows(X0)
        X1 = l2_normalise_rows(X1)

    X0_2d = run_tsne(X0, perplexity=perplexity, random_state=random_state)
    X1_2d = run_tsne(X1, perplexity=perplexity, random_state=random_state)

    fig, axes = plt.subplots(1, 2, figsize=figsize)

    axes[0].scatter(X0_2d[:, 0], X0_2d[:, 1], s=point_size)
    axes[0].set_title("Before training")
    axes[0].set_xlabel("t-SNE dim 1")
    axes[0].set_ylabel("t-SNE dim 2")

    axes[1].scatter(X1_2d[:, 0], X1_2d[:, 1], s=point_size)
    axes[1].set_title("After training")
    axes[1].set_xlabel("t-SNE dim 1")
    axes[1].set_ylabel("t-SNE dim 2")

    if annotate and vocab is not None:
        words = vocab[:top_k]
        for i, word in enumerate(words):
            axes[0].annotate(word, (X0_2d[i, 0], X0_2d[i, 1]), fontsize=7)
            axes[1].annotate(word, (X1_2d[i, 0], X1_2d[i, 1]), fontsize=7)

    plt.tight_layout()
    plt.show()


def compute_mean_sentence_embeddings(
    tokenised_sentences: list[list[int]],
    embeddings: np.ndarray,
) -> np.ndarray:
    """
    Compute mean embedding for each tokenised sentence.

    Args:
        tokenised_sentences: list of sentences, each a list of token indices
        embeddings: embedding matrix of shape (vocab_size, emb_dim)

    Returns:
        sentence_embeddings: shape (num_sentences, emb_dim)
    """
    sentence_embs = []

    for sent in tokenised_sentences:
        if len(sent) == 0:
            sentence_embs.append(np.zeros(embeddings.shape[1]))
        else:
            sentence_embs.append(embeddings[sent].mean(axis=0))

    return np.array(sentence_embs)


def plot_tsne_sentence_embeddings(
    model,
    tokenised_sentences: list[list[int]],
    labels: list[int] | np.ndarray,
    figsize=(10, 8),
    perplexity: float = 30,
    random_state: int = 42,
    normalise: bool = True,
    point_size: float = 10,
    title: str = "t-SNE of sentence embeddings",
):
    """
    Plot t-SNE of mean sentence embeddings, coloured by class labels.

    Useful for checking whether sentence-level semantics separate by class.

    Args:
        model: PyTorch model with embedding layer
        tokenised_sentences: list of integer-encoded sentences
        labels: class labels for each sentence
        figsize: figure size
        perplexity: t-SNE perplexity
        random_state: seed
        normalise: whether to normalise sentence embeddings
        point_size: scatter point size
        title: plot title
    """
    embeddings = get_embedding_matrix(model)
    sent_embs = compute_mean_sentence_embeddings(tokenised_sentences, embeddings)

    if normalise:
        sent_embs = l2_normalise_rows(sent_embs)

    X_2d = run_tsne(sent_embs, perplexity=perplexity, random_state=random_state)

    plt.figure(figsize=figsize)
    scatter = plt.scatter(
        X_2d[:, 0],
        X_2d[:, 1],
        c=labels,
        s=point_size,
        cmap="tab10",
    )
    plt.legend(*scatter.legend_elements(), title="Class")
    plt.title(title)
    plt.xlabel("t-SNE dim 1")
    plt.ylabel("t-SNE dim 2")
    plt.show()

def plot_embeddings_2d(model, word_to_idx, idx_to_word, words_to_plot):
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
    plt.title("2D PCA projection of learned word embeddings")
    plt.grid(True)
    plt.show()

if __name__ == "__main__":
    print(
        "This file provides plotting utilities.\n"
        "Import the functions into your notebook or script, e.g.:\n\n"
        "from plots import plot_tsne_top_k_words\n"
    )