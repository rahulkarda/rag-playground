from src.chunker import batch_count_punctuation

if __name__ == "__main__":
    texts = ["Hello, world!", "No punctuation here", "Wait... what?!", "", None]
    counts = batch_count_punctuation(texts)
    print("Texts:", texts)
    print("Punctuation counts:", counts)
