from llama_index.core import VectorStoreIndex, SimpleDirectoryReader
from llama_index.core.postprocessor import LLMRerank
from llama_index.core import Settings
from model import create_embed_model, create_llm
from settings import DATA_DIR, CHUNK_SIZE, SIMILARITY_TOP_K

def setup_pipeline():
    documents = SimpleDirectoryReader(DATA_DIR).load_data()
    embed_model = create_embed_model()
    llm = create_llm()
    #настройки индекса
    Settings.llm = llm
    Settings.chunk_size = CHUNK_SIZE
    #создаём индекс и формируем векторное хранилище, а уже сам индекс преобразуем в движок запросов
    index = VectorStoreIndex.from_documents(documents, embed_model=embed_model)
    query_engine = index.as_query_engine(
        similarity_top_k=SIMILARITY_TOP_K,
        node_postprocessors=[
            LLMRerank(
                choice_batch_size=5,    #кол-во документов для промежуточного анализа
                top_n=2,                #сколько документов оставить в итоге
            )
        ],
        )
    return query_engine

def process_query(query_engine, user_query):
    response = query_engine.query(user_query)
    print(response)