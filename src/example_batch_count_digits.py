from src.chunker import batch_count_digits

if __name__ == "__main__":
    texts = ["abc123DEF4", "no digits", "99"]
    counts = batch_count_digits(texts)
    print(f"Texts: {texts}")
    print(f"Digit counts: {counts}")
