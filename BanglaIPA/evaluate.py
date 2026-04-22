"""
evaluate.py — Standalone WER evaluation for the BanglaIPA G2P model.

Loads the trained model from BanglaIPA_trained/best_model.keras, applies text
normalization to all test words, and reports per-region WER in the format of
Table 1 from the BanglaIPA paper (EACL 2026, arXiv:2601.01778v2).

Usage:
    python evaluate.py
    python evaluate.py --region non-local
    python evaluate.py --region non-local --max 1000
    python evaluate.py --csv results.csv
"""

import argparse
import csv
import json
import os
import platform
import pathlib
import unicodedata as _ud
from ftfy import fix_text as _fix_text

# ── GPU: add pip-installed NVIDIA CUDA libraries to LD_LIBRARY_PATH ──────────
# tensorflow[and-cuda] installs libs under site-packages/nvidia/*/lib/
# LD_LIBRARY_PATH must be set before the process starts, so we re-exec
# this script with the correct environment if it hasn't been set yet.
import site, glob as _glob, sys
_sp = site.getsitepackages()[0]
_nvidia_libs = ':'.join(
    d for d in _glob.glob(f"{_sp}/nvidia/*/lib") if os.path.isdir(d)
)
if _nvidia_libs and _nvidia_libs not in os.environ.get("LD_LIBRARY_PATH", ""):
    os.environ["LD_LIBRARY_PATH"] = (
        _nvidia_libs + ":" + os.environ.get("LD_LIBRARY_PATH", "")
    )
    os.execv(sys.executable, [sys.executable] + sys.argv)

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

# ─── Paths ────────────────────────────────────────────────────────────────────
_on_linux  = (platform.system() == "Linux")
_base      = pathlib.Path("/mnt/d/Thesis/MFA") if _on_linux else pathlib.Path("d:/Thesis/MFA")
TEST_JSON  = str(_base / "G2P/DUAL-IPA/test.json")
MODEL_PATH = str(_base / "BanglaIPA/BanglaIPA_trained/best_model.keras")

# ─── Hyperparameters (must match training) ────────────────────────────────────
EMBED_DIM = 512
NUM_HEADS = 8
FF_DIM    = 2048
DROPOUT   = 0.1
SEQ_LEN   = 64

# ─── Bengali character set ────────────────────────────────────────────────────
BENGALI_CHARS = set([
    'ঁ', 'ং', 'ঃ', 'অ', 'আ', 'ই', 'ঈ', 'উ', 'ঊ', 'ঋ', 'এ', 'ঐ', 'ও', 'ঔ',
    'ক', 'খ', 'গ', 'ঘ', 'ঙ', 'চ', 'ছ', 'জ', 'ঝ', 'ঞ', 'ট', 'ঠ', 'ড', 'ঢ',
    'ণ', 'ত', 'থ', 'দ', 'ধ', 'ন', 'প', 'ফ', 'ব', 'ভ', 'ম', 'য', 'র', 'ল',
    'শ', 'ষ', 'স', 'হ', '়', 'া', 'ি', 'ী', 'ু', 'ূ', 'ৃ', 'ে', 'ৈ', 'ো',
    'ৌ', '্', 'ৎ', 'ৗ', 'ড়', 'ঢ়', 'য়',
    '\u09dc', '\u09dd', '\u09df',   # precomposed ড়, ঢ়, য়
])


def is_bengali_word(word):
    return all(ch in BENGALI_CHARS for ch in word) and len(word) > 0


# ─── Normalization ────────────────────────────────────────────────────────────
_INVISIBLE = '\u200c\u200d\ufeff\u00ad'

_IPA_REMOVE = str.maketrans('', '', ''.join([
    ',', '.', '?', '!', ';', ':', '(', ')', '-', '"', "'", '/', '|',
    '\\', '<', '>', '=', '\u0964', '\u0965',
    '\u09f7',   # Bengali currency numerator
    '\u200d',   # ZWJ
]))


def normalize_bengali(word: str) -> str:
    word = _fix_text(word)
    for ch in _INVISIBLE:
        word = word.replace(ch, '')
    word = _ud.normalize('NFKC', word)
    # Keep Bengali letters/diacritics only — exclude Bengali digits (U+09E6–U+09EF)
    word = ''.join(ch for ch in word if 0x0980 <= ord(ch) <= 0x09FF and not (0x09E6 <= ord(ch) <= 0x09EF))
    return word


def normalize_ipa_ref(ipa_token: str) -> str:
    """Remove all punctuation and noise characters anywhere in an IPA token."""
    return ipa_token.translate(_IPA_REMOVE)


# ─── Vocabulary ───────────────────────────────────────────────────────────────
def get_vocab():
    vb = [
        '', '[UNK]', '[start]', '[end]', 'া', 'র', '্', 'ে', 'ি', 'ন', 'ক',
        'ব', 'স', 'ল', 'ত', 'ম', 'প', 'ু', 'দ', 'ট', 'য়', 'জ', '।', 'ো',
        'গ', 'হ', 'য', 'শ', 'ী', 'ই', 'চ', 'ভ', 'আ', 'ও', 'ছ', 'ষ', 'ড',
        'ফ', 'অ', 'ধ', 'খ', 'ড়', 'উ', 'ণ', 'এ', 'থ', 'ং', 'ঁ', 'ূ', 'ৃ',
        'ঠ', 'ঘ', 'ঞ', 'ঙ', 'ৌ', '\u2018', 'ৎ', 'ঝ', 'ৈ', '়', 'ঢ', 'ঃ',
        'ঈ', '\u200c', 'ৗ', 'a', 'ঐ', 'd', 'w', 'ঋ', 'i', 'e', 't', 's',
        'n', 'm', 'b', '\u201c', 'u', 'r', 'œ', 'o', '\u2013', 'ঊ', 'ঢ়',
        '\u00cd', 'g', 'p', '\xad', 'h', 'c', 'l', 'ঔ', '\u0192',
        '\u201d', '\u00d1', '\u00a1', 'y', 'j', 'f', '\u2192', '\u2014',
        '\u00f8', '\u00e8', '\u00a6', '\u00a5', 'x', 'v', 'k',
    ]
    vipa = [
        '', '[UNK]', '[start]', '[end]', 'ɐ', 'ɾ', 'i', 'o', 'e', '\u032a',
        't', 'n', 'k', 'ɔ', 'ʃ', 'b', 'd', 'l', 'u', 'p', 'm', 'ʰ', 'ɟ',
        '\u0361', '\u032f', 'g', 'ʱ', '।', 'c', 'ʲ', 'h', 's', 'ŋ', 'ɛ',
        'ɽ', '\u0303', 'ʷ', '\u2018', '\u201c', '\u2013', '\u201d', '\u2014',
        'w', 'j', 'ɪ', 'z',   # ɪ (U+026A) and z missing from original vocab
        'f', 'v', 'x', '2',   # loanword phonemes and annotation chars in training data
    ]
    return sorted(list(set(vb + vipa)))


# ─── Transformer architecture (must match train.py exactly) ──────────────────
class PositionalEmbedding(layers.Layer):
    def __init__(self, vocab_size, embed_dim, seq_len, **kwargs):
        super().__init__(**kwargs)
        self.token_emb = layers.Embedding(vocab_size, embed_dim, mask_zero=True)
        self.pos_emb   = layers.Embedding(seq_len, embed_dim)

    def call(self, x):
        length    = tf.shape(x)[-1]
        positions = tf.range(start=0, limit=length, delta=1)
        return self.token_emb(x) + self.pos_emb(positions)

    def compute_mask(self, inputs, mask=None):
        return self.token_emb.compute_mask(inputs)


class TransformerEncoder(layers.Layer):
    def __init__(self, embed_dim, ff_dim, num_heads, dropout=0.1, **kwargs):
        super().__init__(**kwargs)
        self.attn  = layers.MultiHeadAttention(
            num_heads=num_heads, key_dim=embed_dim // num_heads, dropout=dropout)
        self.ff1   = layers.Dense(ff_dim, activation="relu")
        self.ff2   = layers.Dense(embed_dim)
        self.norm1 = layers.LayerNormalization()
        self.norm2 = layers.LayerNormalization()
        self.drop1 = layers.Dropout(dropout)
        self.drop2 = layers.Dropout(dropout)

    def call(self, x, training=False):
        attn_out = self.attn(x, x, training=training)
        x = self.norm1(x + self.drop1(attn_out, training=training))
        ff_out = self.ff2(self.ff1(x))
        x = self.norm2(x + self.drop2(ff_out, training=training))
        return x


class TransformerDecoder(layers.Layer):
    def __init__(self, embed_dim, ff_dim, num_heads, dropout=0.1, **kwargs):
        super().__init__(**kwargs)
        self.self_attn  = layers.MultiHeadAttention(
            num_heads=num_heads, key_dim=embed_dim // num_heads, dropout=dropout)
        self.cross_attn = layers.MultiHeadAttention(
            num_heads=num_heads, key_dim=embed_dim // num_heads, dropout=dropout)
        self.ff1   = layers.Dense(ff_dim, activation="relu")
        self.ff2   = layers.Dense(embed_dim)
        self.norm1 = layers.LayerNormalization()
        self.norm2 = layers.LayerNormalization()
        self.norm3 = layers.LayerNormalization()
        self.drop1 = layers.Dropout(dropout)
        self.drop2 = layers.Dropout(dropout)
        self.drop3 = layers.Dropout(dropout)

    def call(self, x, enc_out, training=False):
        seq_len = tf.shape(x)[1]
        causal_mask = tf.linalg.band_part(
            tf.ones((seq_len, seq_len), dtype=tf.bool), -1, 0)
        attn1 = self.self_attn(x, x, attention_mask=causal_mask, training=training)
        x = self.norm1(x + self.drop1(attn1, training=training))
        attn2 = self.cross_attn(x, enc_out, training=training)
        x = self.norm2(x + self.drop2(attn2, training=training))
        ff_out = self.ff2(self.ff1(x))
        x = self.norm3(x + self.drop3(ff_out, training=training))
        return x


# ─── Inference ────────────────────────────────────────────────────────────────
def word_to_src(word):
    return " ".join(word)


def decode_word(model, bn_vec, ipa_vec, word):
    src     = bn_vec([word_to_src(word)])
    idx2tok = dict(enumerate(ipa_vec.get_vocabulary()))
    decoded = "[start]"
    for i in range(SEQ_LEN):
        tgt = ipa_vec([decoded])[:, :-1]
        pred = model([src, tgt])
        tok = idx2tok[np.argmax(pred[0, i, :])]
        decoded += " " + tok
        if tok in ("[end]", "[UNK]"):
            break
    tokens = decoded.split()
    if tokens[0] == "[start]": tokens = tokens[1:]
    if tokens and tokens[-1] in ("[end]", "[UNK]"): tokens = tokens[:-1]
    return "".join(tokens)


# ─── Model loading ────────────────────────────────────────────────────────────
def load_model_and_vectorizers():
    vocab      = get_vocab()
    vocab_size = len(vocab)

    bn_vec = layers.TextVectorization(
        max_tokens=vocab_size, output_mode="int",
        output_sequence_length=SEQ_LEN, vocabulary=vocab,
        standardize=None, name="bn_vec",
    )
    ipa_vec = layers.TextVectorization(
        max_tokens=vocab_size, output_mode="int",
        output_sequence_length=SEQ_LEN + 1, vocabulary=vocab,
        standardize=None, name="ipa_vec",
    )
    model = keras.models.load_model(
        MODEL_PATH,
        custom_objects={
            "PositionalEmbedding": PositionalEmbedding,
            "TransformerEncoder":  TransformerEncoder,
            "TransformerDecoder":  TransformerDecoder,
        }
    )
    return model, bn_vec, ipa_vec


# ─── Evaluation ───────────────────────────────────────────────────────────────
# Maps data region labels → paper Table 1 labels
REGION_LABELS = {
    "non-local":   "Standard",
    "narail":      "Narail",
    "chittagong":  "Chittagong",
    "kishoreganj": "Kishoreganj",
    "narshingdi":  "Narshingdi",
    "rangpur":     "Rangpur",
    "tangail":     "Tangail",
}

# Paper Table 1 WER targets for reference
PAPER_WER = {
    "non-local":   10.8,
    "chittagong":  12.4,
    "kishoreganj": 12.3,
    "narail":      10.8,
    "narshingdi":  14.3,
    "rangpur":     10.7,
    "tangail":     11.1,
}


def load_train_words(train_json_path):
    """Load all normalized Bengali words from train.json for overlap filtering."""
    words = set()
    with open(train_json_path, encoding="utf-8") as f:
        data = json.load(f)
    for entry in data:
        for bw in entry["text"].split():
            bw = normalize_bengali(bw)
            if bw and is_bengali_word(bw):
                words.add(bw)
    return words


_CSV_FIELDS = ["region", "bengali", "reference", "predicted", "correct"]
_FLUSH_EVERY = 100   # write CSV to disk every N words


def evaluate(test_json_path, model, bn_vec, ipa_vec,
             target_region=None, max_per_region=None, csv_path=None,
             unseen_only=False):
    with open(test_json_path, encoding="utf-8") as f:
        data = json.load(f)

    train_words = set()
    if unseen_only:
        train_json = test_json_path.replace("test.json", "train.json")
        train_words = load_train_words(train_json)
        print(f"  Filtering to unseen words only ({len(train_words):,} train words loaded)")

    region_stats = {}
    total_done   = 0
    buf          = []   # pending CSV rows not yet flushed

    # Open CSV immediately so partial results are saved if interrupted
    csv_file = csv_writer = None
    if csv_path:
        csv_file   = open(csv_path, "w", newline="", encoding="utf-8")
        csv_writer = csv.DictWriter(csv_file, fieldnames=_CSV_FIELDS)
        csv_writer.writeheader()
        csv_file.flush()

    try:
        for entry in data:
            r = entry["region"]
            if target_region and r != target_region:
                continue

            bn_words  = entry["text"].split()
            ipa_words = entry["ipa"].split()
            if len(bn_words) != len(ipa_words):
                continue

            if r not in region_stats:
                region_stats[r] = {"correct": 0, "total": 0}

            for bw_raw, iw_raw in zip(bn_words, ipa_words):
                if max_per_region is not None and region_stats[r]["total"] >= max_per_region:
                    continue

                bw = normalize_bengali(bw_raw)
                if not bw or not is_bengali_word(bw):
                    continue

                if unseen_only and bw in train_words:
                    continue

                iw = normalize_ipa_ref(iw_raw)
                if not iw:
                    continue

                pred    = decode_word(model, bn_vec, ipa_vec, bw)
                correct = (pred == iw)
                region_stats[r]["total"]   += 1
                region_stats[r]["correct"] += int(correct)
                total_done += 1

                if csv_writer:
                    buf.append({
                        "region":    r,
                        "bengali":   bw,
                        "reference": iw,
                        "predicted": pred,
                        "correct":   "Yes" if correct else "No",
                    })

                # Progress print every 500 words
                if total_done % 500 == 0:
                    current_wer = 1 - sum(s["correct"] for s in region_stats.values()) / total_done
                    region_summary = ', '.join(
                        '{}: {:.1%}'.format(REGION_LABELS.get(k, k), 1 - v["correct"] / v["total"])
                        for k, v in region_stats.items() if v["total"]
                    )
                    print("  [{:>6,} words]  running WER: {:.1%}  | {}".format(
                        total_done, current_wer, region_summary))

                # Flush CSV every _FLUSH_EVERY words
                if csv_writer and len(buf) >= _FLUSH_EVERY:
                    csv_writer.writerows(buf)
                    csv_file.flush()
                    buf.clear()

        # Final flush
        if csv_writer and buf:
            csv_writer.writerows(buf)
            csv_file.flush()

    finally:
        if csv_file:
            csv_file.close()
            print(f"  Saved {total_done:,} rows → {csv_path}")

    return region_stats


def print_table(region_stats):
    # Sort: Standard first, then alphabetical
    def sort_key(item):
        return (0 if item[0] == "non-local" else 1, item[0])

    all_correct = all_total = 0
    print(f"\n  {'Paper Label':<14} {'Data Label':<14} {'WER':>8}  "
          f"{'Correct':>8}  {'Total':>8}  {'Paper':>8}")
    print("  " + "─" * 66)

    for data_label, s in sorted(region_stats.items(), key=sort_key):
        paper_label = REGION_LABELS.get(data_label, data_label)
        paper_target = PAPER_WER.get(data_label)
        wer = (1 - s["correct"] / s["total"]) if s["total"] else 0.0
        paper_str = f"{paper_target:.1f}%" if paper_target else "─"
        print(f"  {paper_label:<14} {data_label:<14} {wer:>7.1%}  "
              f"{s['correct']:>8}  {s['total']:>8}  {paper_str:>8}")
        all_correct += s["correct"]
        all_total   += s["total"]

    if all_total:
        overall = 1 - all_correct / all_total
        print("  " + "─" * 66)
        print(f"  {'Mean/Overall':<14} {'':14} {overall:>7.1%}  "
              f"{all_correct:>8}  {all_total:>8}  {'11.4%':>8}")
    print()


# ─── Main ─────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description="Evaluate BanglaIPA G2P model WER per dialect region")
    parser.add_argument("--region", default=None,
        help="Evaluate only this region (e.g. 'non-local' for Standard Bengali)")
    parser.add_argument("--max", type=int, default=None,
        help="Max words per region (default: all)")
    parser.add_argument("--csv", default=None,
        help="Save per-word results to this CSV path")
    parser.add_argument("--unseen", action="store_true",
        help="Evaluate only on words not seen during training (excludes train.json overlap)")
    args = parser.parse_args()

    print("=" * 60)
    print("BanglaIPA — WER Evaluation")
    print("=" * 60)
    print(f"\n  Test data : {TEST_JSON}")
    print(f"  Model     : {MODEL_PATH}")

    if not os.path.exists(TEST_JSON):
        raise FileNotFoundError(f"Test data not found: {TEST_JSON}")
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    print("\n[1/2] Loading model...")
    model, bn_vec, ipa_vec = load_model_and_vectorizers()
    print("  Model loaded.")

    scope = f"region={args.region}" if args.region else "all regions"
    cap   = f", max {args.max} words/region" if args.max else ""
    print(f"\n[2/2] Evaluating ({scope}{cap})...")
    print("  This may take a while for the full test set.\n")

    stats = evaluate(
        TEST_JSON, model, bn_vec, ipa_vec,
        target_region=args.region,
        max_per_region=args.max,
        csv_path=args.csv,
        unseen_only=args.unseen,
    )

    print_table(stats)


if __name__ == "__main__":
    main()
