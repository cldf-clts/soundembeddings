import json
import csv
from collections import defaultdict
from pathlib import Path
from itertools import combinations, product

import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import linkage, dendrogram
from scipy.spatial.distance import squareform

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
EVAL_DATA_DIR = Path(__file__).parent / "data"
INDEX_DIACHRONICA_CLDF_METADATA = EVAL_DATA_DIR / "indexdiachronica" / "cldf" / "cldf-metadata.json"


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

    return DistanceMatrix(cosine_distances(emb_matrix), ids=sounds)

def load_validation_data(method):
    if method not in ["acoustic", "diachronic", "synchronic"]:
        raise ValueError("Validation method must be either `acoustic`, `diachronic`, or `synchronic`.")
    res = {}
    if method == "acoustic":
        with open(EVAL_DATA_DIR / "similarity_aggregated.csv") as f:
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
        with open(EVAL_DATA_DIR / "pb_patterns.csv") as f:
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


def compare_to_reference(sounds, distance_matrices, model_names, reference="features",
                         top_k=20):
    """
    Z-scale the pairwise distances of each matrix and compare the reference
    representation (default: `features`) against every other representation,
    one comparison at a time.

    Returns
    -------
    dict: model name -> list of the `top_k` sound pairs with the largest
    absolute difference in z-scaled distance between the reference and that
    model. Each entry has the keys `pair`, `deviation` (absolute z difference),
    `signed_deviation` (z_reference - z_model), `z_reference` and `z_model`.
    A positive signed deviation means the reference treats the pair as farther
    apart than the other model does.
    """
    if reference not in model_names:
        raise ValueError(f"Reference `{reference}` not in model names.")

    n = len(sounds)
    rows, cols = np.triu_indices(n, k=1)  # each unordered pair once

    def zscale(dm):
        d = np.asarray(dm.data)[rows, cols]
        sd = d.std()
        return (d - d.mean()) / sd if sd > 0 else np.zeros_like(d)

    z = {name: zscale(dm) for name, dm in zip(model_names, distance_matrices)}
    z_ref = z[reference]

    results = {}
    for name in model_names:
        if name == reference:
            continue
        diff = z_ref - z[name]
        order = np.argsort(-np.abs(diff))
        if top_k is not None:
            order = order[:top_k]
        results[name] = [
            {
                "pair": (sounds[rows[k]], sounds[cols[k]]),
                "deviation": float(abs(diff[k])),
                "signed_deviation": float(diff[k]),
                "z_reference": float(z_ref[k]),
                "z_model": float(z[name][k]),
            }
            for k in order
        ]
    return results


def plot_heatmap_with_upgma(sounds, dm, restrict_to=None, title=None,
                            out_path=None, cmap="viridis_r", label_fontsize=7,
                            tree_position="top", heatmap_size=7.0,
                            tree_size=1.5, branch_scale=1.0):
    """
    Plot a UPGMA dendrogram next to a square heatmap of the reordered
    distance matrix.

    Parameters
    ----------
    sounds : list of str
        Sounds in the order used to build `dm`.
    dm : DistanceMatrix
        Distance matrix (with ids) over `sounds`.
    restrict_to : iterable of str, optional
        Only these sounds are displayed (e.g. those covered by the acoustic data).
    title : str, optional
    out_path : str or Path, optional
        If given, the figure is saved there; otherwise it is shown.
    label_fontsize : int
        Font size of the tick labels.
    tree_position : {"top", "left"}
        Whether the dendrogram is placed above or to the left of the heatmap.
    heatmap_size : float
        Side length of the (square) heatmap in inches.
    tree_size : float
        Length of the tree (root to leaves, in inches) at `branch_scale=1`.
    branch_scale : float
        Multiplier for the branch lengths. The tree axis is drawn
        `tree_size * branch_scale` inches long, while the data range stays
        fixed, so values > 1 lengthen the branches and values < 1 shorten them.
        The heatmap itself is unaffected, and the figure grows or shrinks.
    """
    if tree_position not in ("top", "left"):
        raise ValueError("`tree_position` must be either `top` or `left`.")

    keep_set = set(restrict_to) if restrict_to is not None else set(dm.ids)
    keep = [s for s in dm.ids if s in keep_set]  # deterministic order
    if len(keep) < 2:
        raise ValueError("Need at least two sounds to plot.")

    dm = dm.filter(ids=keep, strict=False)
    D = np.asarray(dm.data).astype(float)
    D = (D + D.T) / 2          # guard against floating-point asymmetry
    np.fill_diagonal(D, 0.0)   # cosine distance of a vector to itself may be ~1e-16

    Z = linkage(squareform(D, checks=False), method="average")  # UPGMA

    # ---- layout in inches ----
    H = heatmap_size
    T = tree_size * branch_scale
    label_room = 0.45          # space for tick labels between tree and heatmap
    edge = 0.5                 # space for tick labels on the other edges
    cbar_w, cbar_pad, right = 0.2, 0.3, 0.9
    title_room = 0.4 if title else 0.1

    if tree_position == "top":
        heat_x0, heat_y0 = edge, 0.2
        tree_x0, tree_y0 = heat_x0, heat_y0 + H + label_room
        fig_h = tree_y0 + T + title_room
    else:
        tree_x0 = 0.2
        heat_x0 = tree_x0 + T + label_room
        heat_y0 = 0.2
        tree_y0 = heat_y0
        fig_h = heat_y0 + H + edge + title_room
    cbar_x0 = heat_x0 + H + cbar_pad
    fig_w = cbar_x0 + cbar_w + right

    def rect(x0, y0, w, h):
        return [x0 / fig_w, y0 / fig_h, w / fig_w, h / fig_h]

    fig = plt.figure(figsize=(fig_w, fig_h))
    ax_heat = fig.add_axes(rect(heat_x0, heat_y0, H, H))
    ax_cbar = fig.add_axes(rect(cbar_x0, heat_y0, cbar_w, H))
    if tree_position == "top":
        ax_tree = fig.add_axes(rect(tree_x0, tree_y0, H, T))
    else:
        ax_tree = fig.add_axes(rect(tree_x0, tree_y0, T, H))

    dend = dendrogram(Z, ax=ax_tree, orientation=tree_position, no_labels=True,
                      color_threshold=0, above_threshold_color="black")
    ax_tree.axis("off")

    order = dend["leaves"]
    n = len(order)
    D_ord = D[np.ix_(order, order)]
    ordered_labels = [dm.ids[i] for i in order]

    # scipy places leaf i at coordinate 10 * i + 5 (axis range 0 .. 10 * n);
    # the other axis holds the merge heights (fixed data range)
    max_h = Z[:, 2].max() * 1.02
    if tree_position == "top":
        ax_tree.set_xlim(0, 10 * n)
        ax_tree.set_ylim(0, max_h)
    else:
        # leaf 0 at the top, matching the first heatmap row; root on the left
        ax_tree.set_ylim(10 * n, 0)
        ax_tree.set_xlim(max_h, 0)

    # same coordinates as the dendrogram so cells line up with leaves;
    # square axes + aspect="equal" keep the cells square
    im = ax_heat.imshow(D_ord, cmap=cmap, aspect="equal",
                        extent=(0, 10 * n, 10 * n, 0))

    centers = 10 * np.arange(n) + 5
    ax_heat.set_xticks(centers)
    ax_heat.set_xticklabels(ordered_labels, rotation=0, fontsize=label_fontsize)
    ax_heat.xaxis.tick_top()
    ax_heat.tick_params(axis="x", length=3, pad=2)

    ax_heat.set_yticks(centers)
    ax_heat.set_yticklabels(ordered_labels, fontsize=label_fontsize)
    ax_heat.yaxis.tick_left()
    ax_heat.tick_params(axis="y", length=3, pad=2)

    cbar = fig.colorbar(im, cax=ax_cbar)
    cbar.set_label("cosine distance", fontsize=label_fontsize)
    cbar.ax.tick_params(labelsize=label_fontsize)
    if title:
        fig.suptitle(title, fontsize=label_fontsize)

    if out_path is not None:
        fig.savefig(out_path, bbox_inches="tight")
        plt.close(fig)
    else:
        plt.show()
    return Z, ordered_labels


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
    se2 = SoundEmbeddings(weights_fp=EMB_DIR / "lexibank.npy")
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

    print(tabulate(table, headers=models, showindex=models, tablefmt="latex_booktabs", floatfmt=".2f"))
    print("\n" + 200 * "=" + "\n")

    ##############################################################
    # sound pairs modeled most differently from the feature model #
    ##############################################################
    diffs = compare_to_reference(sounds, distance_matrices, models,
                                 reference="features", top_k=20)
    for name, entries in diffs.items():
        print(f"\nfeatures vs. {name}")
        print(tabulate(
            [[" – ".join(e["pair"]), f"{e['z_reference']:.2f}", f"{e['z_model']:.2f}",
              f"{e['signed_deviation']:+.2f}"] for e in entries],
            headers=["pair", "z (features)", f"z ({name})", "diff"],
            tablefmt="latex_booktabs"))

    ######################################################
    # evaluate representations against external measures #
    ######################################################
    measures = ["acoustic", "diachronic", "synchronic"]
    headers = []
    table = np.zeros(shape=(len(measures), len(embeddings)))
    validation_dms = []

    for i, measure in enumerate(measures):
        validation_vectors = load_validation_data(measure)
        if len(validation_vectors) == 0:
            continue
        validation_sounds = [s for s in validation_vectors.keys() if s in sounds]
        headers.append(f"{measure} ({len(validation_sounds)})")
        measure_dms = [distance_matrix(validation_sounds, emb) for emb in embeddings]
        validation_distance_matrix = distance_matrix(validation_sounds, validation_vectors)
        validation_dms.append(validation_distance_matrix)
        for j, emb in enumerate(embeddings):
            corr = mantel(validation_distance_matrix, measure_dms[j])[0]
            table[i][j] = corr
    print(tabulate(table.transpose(), headers=headers, showindex=models, tablefmt="latex_booktabs", floatfmt=".2f"))

    ###########################################
    # heatmap + UPGMA tree on acoustic sounds #
    ###########################################
    acoustic_sounds = [s for s in load_validation_data("acoustic") if s in sounds]
    print(len(acoustic_sounds))
    for name, dm in zip(models + measures, distance_matrices + validation_dms):
        plot_heatmap_with_upgma(sounds, dm, restrict_to=acoustic_sounds,
                                title=None, tree_position="left",
                                out_path=f"heatmap_upgma_left_{name}.pdf")

    selected_sounds = ['ʔ', 'g', 'a', 'b', 'd', 'dz', 'dʒ', 'e', 'f', 'h', 'i', 'j', 'k', 'kʷ', 'l', 'm', 'n', 'ŋ', 'o', 'p', 'r', 's', 't', 'tʃ', 'ts', 'u', 'v', 'w', 'x', 'z']
    for name, dm in zip(models + measures, distance_matrices + validation_dms):
        plot_heatmap_with_upgma(sounds, dm, restrict_to=selected_sounds,
                                title=None, label_fontsize=15, branch_scale=1.2, tree_position="top",
                                out_path=f"heatmap_upgma_selected_{name}.pdf")
