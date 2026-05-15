import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.cluster import KMeans
from sklearn.preprocessing import normalize
import spacy
from collections import defaultdict
from tqdm import tqdm

class Clusterer:
    def __init__(self, model_name="all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(model_name)
        self.nlp = spacy.load("en_core_web_sm")
    # Load spaCy model for structure-based feature extraction

    def extract_structure_features(self, sentence):
        """
        Extract structural features from a sentence.
        Returns a numpy array of features.
        """
        doc = self.nlp(sentence)
        token_count = len(doc)
        token_lengths = [len(token.text) for token in doc if not token.is_punct]
        avg_token_length = np.mean(token_lengths) if token_lengths else 0.0
        pos_counts = {"NOUN": 0, "VERB": 0, "ADJ": 0}
        for token in doc:
            if token.pos_ in pos_counts:
                pos_counts[token.pos_] += 1
        punctuation_count = sum(1 for token in doc if token.is_punct)

        return np.array([
            token_count, avg_token_length,
            pos_counts["NOUN"], pos_counts["VERB"], pos_counts["ADJ"],
            punctuation_count
        ])

    def cluster_sentences(self, sentences, n_clusters=2):
        """
        Clusters sentences based on three different feature representations:
        - structure (using spaCy-extracted features)
        - TFIDF (bag-of-words)
        - semantic (SentenceTransformer embeddings)
        Returns:
        kmeans_models: a dict mapping metric names to their KMeans model,
        features_dict: a dict mapping metric names to the feature arrays,
        sentence_indices: a dict mapping metric names to a dict {cluster_id: [sentence_indices]}.
        """
        print("Extracting structural features...")
        struct_features = np.array([self.extract_structure_features(sent) for sent in tqdm(sentences)])
        
        print("Computing TF-IDF features...")
        tfidf_vectorizer = TfidfVectorizer()
        tfidf_matrix = tfidf_vectorizer.fit_transform(sentences)
        
        print("Computing semantic embeddings...")
        semantic_embeddings = self.model.encode(sentences)
        
        features_dict = {
            "structure": struct_features,
            "TFIDF": tfidf_matrix.toarray(),
            "semantic": semantic_embeddings
        }
        
        kmeans_models = {}
        sentence_indices = {}
        print(f"Clustering sentences into {n_clusters} clusters for each metric...")
        for metric, features in features_dict.items():
            kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10).fit(features)
            kmeans_models[metric] = kmeans
            
            # Build dictionary mapping cluster id to the list of sentence indices in that cluster.
            cluster_dict = defaultdict(list)
            for idx, cluster_id in enumerate(kmeans.labels_):
                cluster_dict[cluster_id].append(idx)
            sentence_indices[metric] = cluster_dict

        return kmeans_models, features_dict, sentence_indices
    def select_typical_sentences(self, sentences, features_dict, kmeans_models, k=2):
        typical_sentences = {metric: {} for metric in features_dict.keys()}

        print(f"Selecting {k} typical sentences per cluster...")

        for metric, features in tqdm(features_dict.items()):

            kmeans = kmeans_models[metric]
            cluster_centers = kmeans.cluster_centers_
            cluster_labels = kmeans.labels_

            if metric == "TFIDF":
                features = normalize(features)
                cluster_centers = normalize(cluster_centers)

            for cluster_id in range(kmeans.n_clusters):

                cluster_indices = np.where(cluster_labels == cluster_id)[0]

                if len(cluster_indices) == 0:
                    continue

                cluster_features = features[cluster_indices]
                centroid = cluster_centers[cluster_id].reshape(1, -1)

                similarities = cosine_similarity(
                    cluster_features,
                    centroid
                ).flatten()

                top_k_indices = cluster_indices[np.argsort(similarities)[-k:]]

                typical_sentences[metric][cluster_id] = [
                    self.model.encode(sentences[i]) for i in top_k_indices
                ]

                # typical_embeddinds = [self.model.encode(sentences[i]) for i in top_k_indices]

        return  typical_sentences

    def compute_similarity(self, new_query, typical_embeddings):
        """
        Compute similarity between a new query and a set of typical sentence embeddings
        (one per cluster) using cosine similarity.
        Returns a dict mapping metric -> dict of {cluster_id: average similarity score}.
        """
        scores = {}
        sem_new = self.model.encode([new_query])
        for metric, cluster_data in typical_embeddings.items():
            scores[metric] = {}
            for cluster_id, emb in cluster_data.items():
                scores[metric][cluster_id] = np.mean(cosine_similarity(sem_new, emb)[0])
        return scores

    def find_best_cluster(self, new_query, typical_embeddings):
        """
        For a given new query, determine the best matching cluster (i.e. with highest similarity)
        for each metric.
        Returns a dict mapping metric -> best cluster id.
        """
        scores = self.compute_similarity(new_query, typical_embeddings)
        best_cluster = {}
        for metric, cluster_scores in scores.items():
            best_cluster_id = max(cluster_scores, key=cluster_scores.get)
            best_cluster[metric] = best_cluster_id
        return best_cluster

