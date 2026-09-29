import numpy as np
from importlib import resources
from soundvectors import SoundVectors
from pyclts import CLTS


class SoundEmbeddings(object):
    def __init__(self, clts_repos=None, weights_fp=None):
        bipa = CLTS(clts_repos).bipa
        self.sv = SoundVectors(ts=bipa)
        self.weights_fp = weights_fp
        self.weights = np.transpose(self._load_weights())

    def _load_weights(self):
        if self.weights_fp is not None:
            try:
                with open(self.weights_fp, "rb") as f:
                    return np.load(f)
            except FileNotFoundError:
                print(f"File not found: {self.weights_fp}.\nLoading default weights...")

        with resources.files("soundembeddings.data").joinpath("weights.npy").open("rb") as f:
            return np.load(f)

    def embed(self, s):
        vec = self.sv.get_vec(s)
        return np.matmul(vec, self.weights)

    def __call__(self, s):
        return self.embed(s)

    def similarity(self, s1, s2):
        emb1 = self.embed(s1)
        emb2 = self.embed(s2)
        return float(np.dot(emb1, emb2) / (np.linalg.norm(emb1) * np.linalg.norm(emb2)))

    def vector_similarity(self, s1, s2):
        vec1 = self.sv.get_vec(s1)
        vec2 = self.sv.get_vec(s2)
        return float(np.dot(vec1, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2)))
