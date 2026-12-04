from transformers import AutoTokenizer
import tiktoken
import json

tokenizer_names = ["gpt2", "xlm-roberta-base"]
files = {"Ukrainian": "src/resources/ukrainian.txt", "English": "src/resources/english.txt"}
encoding = tiktoken.get_encoding("o200k_base")

for name in tokenizer_names:
    tokenizer = AutoTokenizer.from_pretrained(name)
    for lang, path in files.items():
        with open(path, encoding="utf-8") as file:
            text = file.read()
        tokens = tokenizer.tokenize(text)
        print(name, lang, len(text), len(tokens), len(tokens) / len(text))

with open("src/resources/pairs.json", encoding="utf-8") as file:
    pairs = json.load(file)

print(len(pairs))
print(pairs[0]["name"])

ua_tokens = len(encoding.encode(pairs[0]["ua"]))
en_tokens = len(encoding.encode(pairs[0]["en"]))
print(ua_tokens, en_tokens, ua_tokens / en_tokens)

for encoding_name in ["o200k_base", "cl100k_base"]:
    encoding = tiktoken.get_encoding(encoding_name)
    for pair in pairs:
        ua_tokens = len(encoding.encode(pair["ua"]))
        en_tokens = len(encoding.encode(pair["en"]))
        print(encoding_name, pair["name"], ua_tokens, en_tokens, round(ua_tokens / en_tokens, 2))