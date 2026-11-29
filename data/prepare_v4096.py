"""Builds data/v4096/train.bin and val.bin for the vocabulary-4096 setting (about 95 MB download, 147 MB output).

    python3 data/prepare_v4096.py                      # downloads the shard into data/raw/
    python3 data/prepare_v4096.py --shard path.parquet # use a local copy

Source: shard_00000.parquet of karpathy/fineweb-edu-100b-shuffle (FineWeb-Edu, ODC-By), pinned to one revision.
Documents 0-511 are validation, the rest training. Each document is preceded by <|endoftext|> (id 0); tokens are uint16.
The tokenizer is the shipped data/v4096/tokenizer.json, so the files match the ones the paper used (token counts in meta.json).
"""
import argparse, hashlib, json, os, urllib.request
import numpy as np, pyarrow.parquet as pq
from tokenizers import Tokenizer

REPO = "karpathy/fineweb-edu-100b-shuffle"
REV = "4c8f30d6756da75362432a4d5569e1b229263b71"
URL = f"https://huggingface.co/datasets/{REPO}/resolve/{REV}/shard_00000.parquet"
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "v4096")

ap = argparse.ArgumentParser(); ap.add_argument("--shard", default=None); a = ap.parse_args()
shard = a.shard or os.path.join(HERE, "raw", "shard_00000.parquet")
if not os.path.exists(shard):
    os.makedirs(os.path.dirname(shard), exist_ok=True); print("downloading", URL)
    urllib.request.urlretrieve(URL, shard + ".part"); os.replace(shard + ".part", shard)
meta = json.load(open(os.path.join(OUT, "meta.json")))
h = hashlib.sha256(open(shard, "rb").read()).hexdigest()
assert h == meta["shard_sha256"], f"shard sha256 {h} differs from {meta['shard_sha256']}"
texts = pq.read_table(shard, columns=["text"]).column("text").to_pylist()
tok = Tokenizer.from_file(os.path.join(OUT, "tokenizer.json")); eot = tok.token_to_id("<|endoftext|>"); assert eot == 0
for name, docs in [("val", texts[:512]), ("train", texts[512:])]:
    parts = []
    for i in range(0, len(docs), 2048):
        parts += [np.array([eot] + e.ids, dtype=np.uint16) for e in tok.encode_batch(docs[i:i + 2048])]
    arr = np.concatenate(parts); arr.tofile(os.path.join(OUT, f"{name}.bin"))
    print(name, len(arr), "tokens; expected", meta[name]["tokens"])
    assert len(arr) == meta[name]["tokens"]
print("wrote", OUT)
