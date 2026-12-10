from src.utils import batch_strip

if __name__ == "__main__":
    texts = ["  hello  ", "world\n", "\ttest"]
    print("Original:", texts)
    print("Stripped:", batch_strip(texts))
