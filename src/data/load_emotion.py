from datasets import load_dataset

def load_emotion(name: str = "dair-ai/emotion"):
    dataset = load_dataset(name)
    return dataset
