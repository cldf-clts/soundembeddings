import json
import csv
from collections import defaultdict
from pathlib import Path
from itertools import combinations, product

import numpy as np
from pyclts import CLTS
from sklearn.metrics.pairwise import cosine_distances
from skbio.stats.distance import mantel, DistanceMatrix
from tabulate import tabulate
from soundvectors import SoundVectors
from pycldf import Dataset

from soundembeddings import SoundEmbeddings


BIPA = CLTS().bipa
EMB_DIR = Path(__file__).parent.parent / "weights"
INDEX_DIACHRONICA_CLDF_METADATA = Path(__file__).parent.parent.parent / "indexdiachronica" / "cldf" / "cldf-metadata.json"

def normalize_sounds(emb_dict):
    res = {}
    for s, emb in emb_dict.items():
        s_norm = BIPA[s].s if s in BIPA and hasattr(BIPA[s], "s") else None
        if s_norm is not None:
            res[s_norm] = emb

    return res

def distance_matrix(sounds, emb_dict):
    emb_matrix = []
    for s in sounds:
        try:
            emb_matrix.append(emb_dict[s])
        except KeyError:
            raise KeyError(f"Sound {s} not in embeddings")

    return DistanceMatrix(cosine_distances(emb_matrix))

def load_validation_data(method):
    if method not in ["acoustic", "diachronic", "synchronic"]:
        raise ValueError("Validation method must be either `acoustic`, `diachronic`, or `synchronic`.")
    res = {}
    if method == "acoustic":
        with open("acoustic/similarity_aggregated.csv") as f:
            reader = csv.reader(f, delimiter='\t')
            for row in reader:
                if row[0] == "segment":
                    continue
                sound = BIPA[row[0]].s
                vec = [float(x) for x in row[1:]]
                res[sound] = vec
    elif method == "diachronic":
        ds = Dataset.from_metadata(INDEX_DIACHRONICA_CLDF_METADATA)
        edges = defaultdict(lambda: defaultdict(int))
        sound_to_id = defaultdict(lambda: len(sound_to_id))
        for row in ds.iter_rows("ParameterNetwork"):
            count = row["Count"]
            if count < 2:
                continue
            source_sound = BIPA[row["Source"]].s
            target_sound = BIPA[row["Target"]].s
            edges[source_sound][target_sound] = count
            # populate ids
            _ = sound_to_id[source_sound]
            _ = sound_to_id[target_sound]
        for sound, neighbors in edges.items():
            adj_vector = np.zeros(len(sound_to_id))
            for neighbor, count in neighbors.items():
                adj_vector[sound_to_id[neighbor]] = count
            res[sound] = adj_vector
    elif method == "synchronic":
        edges = defaultdict(lambda: defaultdict(int))
        sound_to_id = defaultdict(lambda: len(sound_to_id))
        with open("synchronic/pb_patterns.csv") as f:
            reader = csv.DictReader(f, delimiter="\t")
            for row in reader:
                input_cell = row["I"]
                output_cell = row["O"]
                if not input_cell or not output_cell or input_cell == "∅" or output_cell == "∅":
                    continue
                inputs = input_cell.split(",")
                outputs = output_cell.split(",")
                if len(input_cell) != len(output_cell):
                    continue
                for input_sound, output_sound in zip(inputs, outputs):
                    try:
                        input_sound = BIPA[input_sound].s
                        output_sound = BIPA[output_sound].s
                        _ = sound_to_id[input_sound]
                        _ = sound_to_id[output_sound]
                        edges[input_sound][output_sound] += 1
                    except Exception as e:
                        continue
        for sound, neighbors in edges.items():
            adj_vector = np.zeros(len(sound_to_id))
            for neighbor, count in neighbors.items():
                adj_vector[sound_to_id[neighbor]] = count
            res[sound] = adj_vector
    return res


if __name__ == "__main__":
    embeddings = []
    models = ["copa-transductive", "lexibank-transductive", "copa-inductive", "lexibank-inductive", "features"]

    with open(EMB_DIR / "copa-transductive.json") as f:
        embeddings.append(normalize_sounds(json.load(f)))
    with open(EMB_DIR / "lexibank-transductive.json") as f:
        embeddings.append(normalize_sounds(json.load(f)))
    sounds = list(embeddings[0].keys())

    se1 = SoundEmbeddings(weights_fp=EMB_DIR / "copa.npy")
    embeddings.append({s: se1(s) for s in sounds})
    se2 = SoundEmbeddings(weights_fp=EMB_DIR / "with_special_chars.npy")
    embeddings.append({s: se2(s) for s in sounds})
    # feature vectors
    sv = SoundVectors(ts=BIPA)
    embeddings.append({s: sv.get_vec(s) for s in sounds})

    ########################################################
    # compare different representations against each other #
    ########################################################
    distance_matrices = [distance_matrix(sounds, emb) for emb in embeddings]
    table = np.ones(shape=(len(embeddings), len(embeddings)))

    for i, j in combinations(range(len(embeddings)), 2):
        corr = mantel(distance_matrices[i], distance_matrices[j])[0]
        table[i][j] = corr
        table[j][i] = corr

    print(tabulate(table, headers=models, showindex=models, tablefmt="fancy_grid"))

    ######################################################
    # evaluate representations against external measures #
    ######################################################
    measures = ["acoustic", "diachronic", "synchronic"]
    table = np.zeros(shape=(len(measures), len(embeddings)))

    for i, measure in enumerate(measures):
        validation_vectors = load_validation_data(measure)
        if len(validation_vectors) == 0:
            continue
        validation_sounds = [s for s in validation_vectors.keys() if s in sounds]
        distance_matrices = [distance_matrix(validation_sounds, emb) for emb in embeddings]
        validation_distance_matrix = distance_matrix(validation_sounds, validation_vectors)
        for j, emb in enumerate(embeddings):
            corr = mantel(validation_distance_matrix, distance_matrices[j])[0]
            table[i][j] = corr
    print(tabulate(table.transpose(), headers=measures, showindex=models, tablefmt="fancy_grid"))
