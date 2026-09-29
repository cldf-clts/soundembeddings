import matplotlib.pyplot as plt
import numpy as np
from soundembeddings import SoundEmbeddings
from pycldf import Dataset
from scipy.stats import spearmanr
from pathlib import Path


INDEX_DIACHRONICA_CLDF_METADATA = Path(__file__).parent.parent.parent.parent / "indexdiachronica" / "cldf" / "cldf-metadata.json"
ds = Dataset.from_metadata(INDEX_DIACHRONICA_CLDF_METADATA)

sound_embeddings = SoundEmbeddings()

similarities = []
counts = []

for row in ds.iter_rows("ParameterNetwork"):
    if row["Count"] < 2:
        continue
    similarities.append(sound_embeddings.similarity(row["Source"], row["Target"]))
    counts.append(row["Count"])

print(spearmanr(similarities, counts))
plt.scatter(similarities, np.log2(np.array(counts)))
plt.show()
