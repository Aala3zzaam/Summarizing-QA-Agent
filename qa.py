from transformers import pipeline

def load_qa_model():
    qa_model = pipeline(
        "question-answering",
        model="distilbert-base-cased-distilled-squad",
        device_map="auto"
    )
    return qa_model

def answer_question(qa_model, question, context, max_chars=2000, overlap = 200):

    if len(context) <= max_chars:
        answer = qa_model(question = question, context = context)
        return answer['answer'], answer['score']
    
    chunks = []
    start = 0
    while start < len(context):
        end = start + max_chars
        chunk = context[start:end]
        chunks.append(chunk)
        start += max_chars - overlap

    best_answer = None
    best_score = -1

    for chunk in chunks:
        answer = qa_model(question=question, context=chunk)
        if answer['score'] > best_score:
            best_score = answer['score']
            best_answer = answer['answer']
    
    return best_answer, best_score


if __name__ == "__main__":
    sample_context = """
    Artificial Intelligence (AI) refers to the simulation of human intelligence in machines
    that are programmed to think like humans and mimic their actions. The term may also be
    applied to any machine that exhibits traits associated with a human mind such as learning
    and problem-solving. AI is continuously evolving to benefit many different industries.
    """
    sample_question = "What does AI stand for?"

    qa_model = load_qa_model()
    answer, score = answer_question(qa_model, sample_question, sample_context)
    print(f"Answer: {answer} (Confidence: {score:.2f})")

