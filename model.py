#импорт необходимых библиотек
import os
import torch
from transformers import BitsAndBytesConfig, AutoModelForCausalLM, AutoTokenizer, GenerationConfig
from llama_index.llms.huggingface import HuggingFaceLLM
from llama_index.core import Settings
from llama_index.embeddings.langchain import LangchainEmbedding
from langchain_huggingface import HuggingFaceEmbeddings
from huggingface_hub import login
from dotenv import load_dotenv

#загрузка токена HuggingFace и авторизация
load_dotenv()
HF_TOKEN = os.getenv("HF_TOKEN")
login(HF_TOKEN, add_to_git_credential=True)

#задаём имя модели
MODEL_NAME = "IlyaGusev/saiga_mistral_7b"
#токенизатор
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=False)
#рекомендуемые параметры
generation_config = GenerationConfig.from_pretrained(MODEL_NAME)

#создание LLM
def create_llm():
    return HuggingFaceLLM(
    model_name=MODEL_NAME,
    tokenizer=tokenizer,
    max_new_tokens=1536,
    generate_kwargs = {
        "bos_token_id": generation_config.bos_token_id,
        "eos_token_id": generation_config.eos_token_id,
        "pad_token_id": generation_config.pad_token_id,
        "no_repeat_ngram_size": generation_config.no_repeat_ngram_size,
        "repetition_penalty": generation_config.repetition_penalty,
        "temperature": generation_config.temperature,
        "do_sample": True,
        "top_k": 50,
        "top_p": 0.95
    },
    #messages_to_prompt=messages_to_prompt,
    #completion_to_prompt=completion_to_prompt,
    device_map="auto",
)