from multiprocessing import context

from ai_agent.agent import AiAgent
from table2graph.t2g_cluster import Clusterer
from preprocess.preprocess import Preprocessor
import dotenv
import os
dotenv.load_dotenv()

os.environ["HF_KEY"] = os.getenv("HF_KEY")
class Pipeline:
    def __init__(self, dataframe, model_name= "mistralai/Mistral-7B-Instruct-v0.2"):
        self.preprocessor = Preprocessor(dataframe)
        self.preprocessor.preprocess()
        self.clusterer = Clusterer()
        self.model_name = model_name
    def run(self, user_query):
        # Step 1: Chunk the table into text
        chunks = self.preprocessor.chunk_table_rows(table_name="my_table", chunk_size=20)

        # Step 2: Extract features and cluster sentences
        # features_dict, sentence_indices = extract_structure_features(chunks)
        kmeans_models, features_dict, sentence_indices = self.clusterer.cluster_sentences(chunks)

        # Step 3: Select typical sentences from each cluster
        typical_sentences = self.clusterer.select_typical_sentences(chunks, features_dict, kmeans_models)

        # Step 4: Find best matching cluster for the user query
        best_clusters = self.clusterer.find_best_cluster(user_query, typical_sentences)

        print("Best matching clusters:", best_clusters)

        # Step 5: Generate response using the AI agent with the context of typical sentences
        retrieved_chunks = "\n".join([
            chunks[idx]
            for metric in best_clusters
            for idx in sentence_indices[metric][best_clusters[metric]]
        ])
                
        print("Retrieved Chunks for Context:\n", retrieved_chunks)
        agent = AiAgent(context=context, model_name=self.model_name)
        
        self.agent.context = retrieved_chunks
        response = self.agent.generate_response(user_query, )
        
        return response