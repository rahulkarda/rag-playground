from src.utils import batch_count_substring

if __name__ == "__main__":
    texts = ["banana", "bandana", "an", "apple"]
    sub = "an"
    counts = batch_count_substring(texts, sub)
    print(f"Substring '{sub}' counts in {texts}:\n{counts}")
