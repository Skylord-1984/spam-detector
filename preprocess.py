import re

def clean(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", " url ", text)  
    text = re.sub(r"[^a-z\s]", " ", text)             
    return re.sub(r"\s+", " ", text).strip()
