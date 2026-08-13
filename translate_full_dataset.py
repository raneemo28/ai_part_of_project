import sys
import time
import json
import os
import pandas as pd
from deep_translator import GoogleTranslator

CHECKPOINT_EVERY = 20


def translate_texts(unique_texts, checkpoint_path):
    cache = {}
    if os.path.exists(checkpoint_path):
        with open(checkpoint_path, "r", encoding="utf-8") as f:
            cache = json.load(f)
        print(f"Resumed {len(cache)} cached translations from {checkpoint_path}")

    translator = GoogleTranslator(source="en", target="ar")
    todo = [t for t in unique_texts if t not in cache]
    print(f"{len(todo)} texts left to translate (of {len(unique_texts)} unique)")

    for i, text in enumerate(todo):
        try:
            # Google's endpoint caps input length; chunk long posts.
            if len(text) > 4500:
                parts = [text[j:j+4500] for j in range(0, len(text), 4500)]
                translated = "".join(translator.translate(p) for p in parts)
            else:
                translated = translator.translate(text)
            cache[text] = translated
        except Exception as e:
            print(f"  [warn] failed on item {i}: {e}")
            cache[text] = ""  # leave blank, can retry later
            time.sleep(2)

        if (i + 1) % CHECKPOINT_EVERY == 0:
            with open(checkpoint_path, "w", encoding="utf-8") as f:
                json.dump(cache, f, ensure_ascii=False)
            print(f"  checkpoint saved: {i + 1}/{len(todo)}")

    with open(checkpoint_path, "w", encoding="utf-8") as f:
        json.dump(cache, f, ensure_ascii=False)
    return cache


def main(csv_path):
    df = pd.read_csv(csv_path)
    if "text" not in df.columns:
        raise SystemExit("Expected a 'text' column in this CSV.")

    unique_texts = df["text"].dropna().unique().tolist()
    checkpoint_path = csv_path + ".translation_cache.json"

    cache = translate_texts(unique_texts, checkpoint_path)
    df["text_ar"] = df["text"].map(cache)

    out_path = csv_path.rsplit(".", 1)[0] + "_ar.csv"
    df.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python translate_full_dataset.py <csv_path>")
        sys.exit(1)
    main(sys.argv[1])
