from src.chunker import batch_count_lowercase

texts = ["abcDEF", "ALLUP", "mixedCase", "", None]
counts = batch_count_lowercase(texts)

for text, count in zip(texts, counts):
    print(f"{repr(text)} -> lowercase count: {count}")
