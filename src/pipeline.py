from src.rag.retriever import retrieve_context
from src.llm.qwen_infer import infer
from src.llm.prompt_builder import build_rag_prompt

def run_diagnostics(sensor_data: list[dict]) -> str:
    """
    Fully automated RAG-based diagnostics.
    The LLM analyzes raw JSON directly.
    """

    # Convert raw JSON to text query for retrieval
    retrieval_query = (
        "vehicle sensor trend analysis for engine, brake, and steering failure"
    )

    retrieved_chunks = retrieve_context(retrieval_query)

    prompt = build_rag_prompt(sensor_data, retrieved_chunks)

    diagnosis = infer(prompt)

    return diagnosis
