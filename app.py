from pipeline import setup_pipeline, process_query

if __name__ == "__main__":
    query_engine = setup_pipeline()
    user_query = input("Введите ваш запрос:\n")
    process_query(query_engine, user_query)