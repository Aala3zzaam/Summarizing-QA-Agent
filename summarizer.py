from transformers import pipeline

def load_summarizer():
    return pipeline("summarization", model="facebook/bart-large-cnn", device_map="auto")


def summarize_text(summarizer, text, max_chars = 2000, overlap = 200):
    if len(text) < max_chars:
        summary = summarizer(text, max_length = 350, min_length = 50, do_sample= False)
        return summary[0]['summary_text']
    
    chunks = []
    start = 0
    while start < len(text):
        end = start + max_chars
        chunk = text[start:end]
        chunks.append(chunk)
        start += max_chars - overlap

    summaries = []
    for chunk in chunks:
        summary = summarizer(chunk, max_length= 350, min_length = 50, do_sample = False)
        summaries.append(summary)

    combined_text = " ".join(summaries)
    final_summary = summarizer(combined_text, max_length = 350, min_length = 50, do_sample = False)

    return final_summary[0]['summary_text']

if __name__ == "__main__":

    sample_text = """
    Artificial Intelligence (AI) refers to the simulation of human intelligence in machines
    that are programmed to think like humans and mimic their actions. The term may also be
    applied to any machine that exhibits traits associated with a human mind such as learning
    and problem-solving. AI is continuously evolving to benefit many different industries.
    Machines are wired using a cross-disciplinary approach based on mathematics, computer
    science, linguistics, psychology, and more.
    """
    summarizer_model = load_summarizer()
    result = summarize_text(summarizer_model, sample_text)
    print("Summary:\n", result)

