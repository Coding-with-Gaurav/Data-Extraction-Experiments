import csv
import os

# Ensure tiktoken is available
try:
    import tiktoken
except ImportError:
    import subprocess, sys
    subprocess.check_call([sys.executable, "-m", "pip", "install", "tiktoken"])
    import tiktoken

# Paths (relative to the project root)
input_path = os.path.abspath("chunks.csv")
output_path = os.path.abspath("chunks_token_char_counts.csv")

# Tokenizer compatible with OpenAI models
enc = tiktoken.get_encoding("cl100k_base")

with open(input_path, newline="", encoding="utf-8") as infile, \
     open(output_path, "w", newline="", encoding="utf-8") as outfile:
    reader = csv.DictReader(infile)
    writer = csv.DictWriter(outfile, fieldnames=["chunk_id", "token_count", "char_count"])
    writer.writeheader()
    for row in reader:
        text = row.get("chunk_text", "")
        token_count = len(enc.encode(text))
        char_count = len(text)
        writer.writerow({
            "chunk_id": row.get("chunk_id"),
            "token_count": token_count,
            "char_count": char_count,
        })

print(f"✅ Token and character counts written to {output_path}")
