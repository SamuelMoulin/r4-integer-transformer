"""Rebuild the R4b corpus (French Wikipedia, 20231101.fr) and check its SHA-256 fingerprints.

Usage: python prepare_corpus.py [output_dir]
Articles are taken in dataset order as UTF-8 bytes: title, two newlines, text, two newlines.
Train = first articles until >= 4 MiB, validation = next until >= 128 KiB, test = next until >= 128 KiB.
"""
import hashlib, json, os, sys
from datasets import load_dataset

EXPECTED = {"tr": (4223384, "3412a641f4b2087b"), "va": (146949, "867938a945eff027"), "te": (198937, "3b85486c993edb33")}

def main(out="corpus"):
    os.makedirs(out, exist_ok=True)
    ds = load_dataset("wikimedia/wikipedia", "20231101.fr", split="train", streaming=True)
    target = {"tr": 4 << 20, "va": 128 << 10, "te": 128 << 10}; order = ["tr", "va", "te"]
    buf = {k: bytearray() for k in order}; n = {k: 0 for k in order}; i = 0
    for art in ds:
        k = order[i]; buf[k] += (art["title"] + "\n\n" + art["text"] + "\n\n").encode("utf-8"); n[k] += 1
        if len(buf[k]) >= target[k]:
            i += 1
            if i == 3: break
    ok = True
    for k in order:
        data = bytes(buf[k]); h = hashlib.sha256(data).hexdigest()[:16]
        open(os.path.join(out, f"corpus_{k}.bin"), "wb").write(data)
        good = (len(data), h) == EXPECTED[k]; ok &= good
        print(f"{k}: {len(data)} bytes, {n[k]} articles, sha256 {h} {'OK' if good else 'MISMATCH'}")
    json.dump(n, open(os.path.join(out, "corpus_articles.json"), "w"))
    sys.exit(0 if ok else 1)

if __name__ == "__main__":
    main(*sys.argv[1:])
