import matplotlib.pyplot as plt
import numpy as np
import json
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from soundembeddings import SoundEmbeddings
from seaborn import heatmap
from pathlib import Path

# the 25 most common consonants and 20 most common vowels, according to phoible
core_consonants = ["p", "b", "m", "w", "f", "v", "t", "t̪", "d", "s", "z", "r", "ɾ", "l",
                   "n", "ʃ", "tʃ", "dʒ", "j", "ɲ", "k", "g", "ŋ", "ʔ", "h"]
core_vowels = ["i", "iː", "ĩ", "ɪ", "e", "eː", "ɛ", "a", "aː", "ã",
               "ɨ", "ə", "u", "uː", "ũ", "ʊ", "o", "oː", "õ", "ɔ"]
german_sounds = ["m", "j", "a", "n", "l", "s", "b", "ŋ", "g", "h", "f", "tʃ", "ɛ", "ʃ", "ɔ", "iː", "aː",
                 "z", "uː", "dʒ", "v", "ə", "ts", "eː", "oː", "kʰ", "pʰ", "ʒ", "ɪ", "ʊ", "ɛː", "ç", "œ",
                 "yː", "øː", "pf", "ʏ", "ʀ", "tʰ", "d"]


BASE_DIR = Path(__file__).parent / "figures"


def plot(func):
    def inner(*args, **kwargs):
        plt.cla()
        plt.clf()
        func(*args, **kwargs)
    return inner


@plot
#def cos_similarity_heatmap(vectors, sounds, name):
#    sim_matrix = cosine_similarity(vectors)
#    heatmap(sim_matrix, xticklabels=sounds, yticklabels=sounds)
#    plt.savefig(name)


@plot
def plot_pca(vectors, sounds, name, **kwargs):
    pca = PCA(n_components=2)
    res = pca.fit_transform(vectors)
    plt.scatter(*np.swapaxes(res, 0, 1))
    if title := kwargs.get("title"):
        plt.title(title)
    for sound, coordinates in zip(sounds, res):
        plt.annotate(sound, coordinates)
    plt.savefig(name)


@plot
def plot_tsne(vectors, sounds, name, **kwargs):
    tsne = TSNE(n_components=2, perplexity=5)
    res = tsne.fit_transform(np.array(vectors))
    plt.scatter(*np.swapaxes(res, 0, 1))
    if title := kwargs.get("title"):
        plt.title(title)
    for sound, coordinates in zip(sounds, res):
        plt.annotate(sound, coordinates)
    plt.savefig(name)


@plot
def sim_heatmap(embeddings, sounds, name, **kwargs):
    matrix = np.zeros((len(sounds), len(sounds)))
    for i, sound1 in enumerate(sounds):
        for j, sound2 in enumerate(sounds[i:], i):
            matrix[i, j] = matrix[j, i] = embeddings.similarity(sound1, sound2)
    heatmap(matrix, xticklabels=sounds, yticklabels=sounds)
    if title := kwargs.get("title"):
        plt.title(title)
    plt.savefig(name)


if __name__ == "__main__":
    weights_dir = Path(__file__).parent.parent / "weights"

    for emb_name, fn in [("COPA", "copa.npy"), ("Lexibank", "with_special_chars.npy")]:
        embeddings = SoundEmbeddings(weights_fp=weights_dir / fn)
        #features = list(embeddings.sv.get_vec("a", vectorize=False).keys())
        #matrix = embeddings.weights
        #plot_tsne(matrix, features, "tsne-features.pdf")

        for sample, name in [
                (core_vowels, "corev"),
                (core_consonants, "corec"),
                (core_vowels + core_consonants, "corecv"),
                (german_sounds, "german")]:
            vecs = [embeddings(x) for x in sample]
            sim_heatmap(embeddings, sample, BASE_DIR / f"copa-{name}-heatmap.pdf", title=emb_name)
            plot_pca(vecs, sample, BASE_DIR / f"{emb_name.lower()}-{name}-pca.pdf", title=emb_name)
            plot_tsne(vecs, sample, BASE_DIR / f"{emb_name.lower()}-{name}-tsne.pdf", title=emb_name)

