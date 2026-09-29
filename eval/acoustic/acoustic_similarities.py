import csv
from soundembeddings import SoundEmbeddings
from soundvectors import SoundVectors
from pyclts import CLTS
from skbio.stats.distance import mantel, DistanceMatrix
from sklearn.metrics.pairwise import cosine_distances, euclidean_distances


embedder = SoundEmbeddings()

bipa = CLTS().bipa
sv = SoundVectors(ts=bipa)

# the different features encoded in Mielke's data
airflow_features = []
larynx_features = []
acoustic_features = []
vocal_tract_features = []

sound_embeddings = []
sound_vectors = []

with open("similarity_aggregated.csv") as f:
    reader = csv.reader(f, delimiter='\t')
    for row in reader:
        if row[0] == "segment":
            continue
        sound = row[0]
        sound_embeddings.append(embedder(sound))
        sound_vectors.append(sv.get_vec(sound))
        airflow_features.append([row[1], row[3]])
        larynx_features.append([row[2], row[4]])
        acoustic_features.append(row[5:21])
        vocal_tract_features.append(row[21:])


sound_embeddings_matrix = DistanceMatrix(cosine_distances(sound_embeddings))
sound_vectors_matrix = DistanceMatrix(cosine_distances(sound_vectors))
airflow_matrix = DistanceMatrix(cosine_distances(airflow_features))
larynx_matrix = DistanceMatrix(cosine_distances(larynx_features))
acoustic_matrix = DistanceMatrix(cosine_distances(acoustic_features))
vocal_tract_matrix = DistanceMatrix(cosine_distances(vocal_tract_features))


for name_j, matrix_j in zip(["Airflow", "Larynx", "Acoustic", "Vocal Tract"], [airflow_matrix, larynx_matrix, acoustic_matrix, vocal_tract_matrix]):
    for name_i, matrix_i in zip(["Sound Embeddings", "Sound Vectors"], [sound_embeddings_matrix, sound_vectors_matrix]):
        print(f"Correlation between {name_i} and {name_j}: ", mantel(matrix_i, matrix_j))
    print()
