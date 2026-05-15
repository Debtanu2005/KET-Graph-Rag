import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
import os
import dotenv
dotenv.load_dotenv()  # Load environment variables from .env file

os.environ["HF_key"] = os.getenv("HF_KEY")


class AiAgent:
    def __init__(self, context, model_name="TinyLlama/TinyLlama-1.1B-Chat-v1.0"):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float16).to("cuda")
        self.generator = pipeline("text-generation", model=self.model, tokenizer=self.tokenizer, device=0)
        self.context = context

    def generate_response(self, user_query, max_length=512):
        full_prompt = f"""
            You are a helpful AI assistant.

            Use ONLY the given context to answer.

            Context:
                {self.context}

                Question:
                {user_query}

            Answer:
                """
        response = self.generator(full_prompt, max_length=max_length, do_sample=True, temperature=0.7)[0]['generated_text']
        return response[len(full_prompt):].strip()
    
# if __name__ == "__main__":
#     agent = AiAgent(context="paris is the capital of france. it is known for the eiffel tower and its rich history.")
#     user_query = "What is the capital of France?"
#     response = agent.generate_response(user_query)
#     print("AI Agent Response:", response)