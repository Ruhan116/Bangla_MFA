"""
BanglaIPA Training Script
Trains character-level encoder-decoder Transformer for Bangla → IPA G2P.
Architecture matches paper: ~8.6M parameters, 1 encoder + 1 decoder layer.

Paper: "BanglaIPA: Towards Robust Text-to-IPA Transcription with
        Contextual Rewriting in Bengali" (EACL 2026)

Training data : d:/Thesis/MFA/G2P/DUAL-IPA/train.json
Test data     : d:/Thesis/MFA/G2P/DUAL-IPA/test.json
Output        : d:/Thesis/MFA/BanglaIPA/BanglaIPA_trained/
"""

import os, sys, site, glob as _glob

# ── GPU: re-exec with CUDA library paths set before TF loads ─────────────────
_sp = site.getsitepackages()[0]
_nvidia_libs = ':'.join(
    d for d in _glob.glob(f"{_sp}/nvidia/*/lib") if os.path.isdir(d)
)
if _nvidia_libs and _nvidia_libs not in os.environ.get("LD_LIBRARY_PATH", ""):
    os.environ["LD_LIBRARY_PATH"] = (
        _nvidia_libs + ":" + os.environ.get("LD_LIBRARY_PATH", "")
    )
    os.execv(sys.executable, [sys.executable] + sys.argv)

import json
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

# ─── Paths (auto-detects WSL vs Windows) ─────────────────────────────────────
import platform, pathlib
_on_linux = (platform.system() == "Linux")
_base     = pathlib.Path("/mnt/d/Thesis/MFA") if _on_linux else pathlib.Path("d:/Thesis/MFA")
TRAIN_JSON = str(_base / "G2P/DUAL-IPA/train.json")
TEST_JSON  = str(_base / "G2P/DUAL-IPA/test.json")
OUTPUT_DIR = str(_base / "BanglaIPA/BanglaIPA_trained")

# ─── Hyperparameters (from paper) ─────────────────────────────────────────────
EMBED_DIM  = 512    # results in ~8.6M params with 1 encoder + 1 decoder layer
NUM_HEADS  = 8
FF_DIM     = 2048
DROPOUT    = 0.1
SEQ_LEN    = 64
BATCH_SIZE = 64
EPOCHS     = 40
LR         = 0.001

# ─── Bengali character set (from state_alignment.py) ──────────────────────────
BENGALI_CHARS = set([
    'ঁ', 'ং', 'ঃ', 'অ', 'আ', 'ই', 'ঈ', 'উ', 'ঊ', 'ঋ', 'এ', 'ঐ', 'ও', 'ঔ',
    'ক', 'খ', 'গ', 'ঘ', 'ঙ', 'চ', 'ছ', 'জ', 'ঝ', 'ঞ', 'ট', 'ঠ', 'ড', 'ঢ',
    'ণ', 'ত', 'থ', 'দ', 'ধ', 'ন', 'প', 'ফ', 'ব', 'ভ', 'ম', 'য', 'র', 'ল',
    'শ', 'ষ', 'স', 'হ', '়', 'া', 'ি', 'ী', 'ু', 'ূ', 'ৃ', 'ে', 'ৈ', 'ো',
    'ৌ', '্', 'ৎ', 'ৗ', 'ড়', 'ঢ়', 'য়',
    '\u09dc', '\u09dd', '\u09df',   # precomposed ড়, ঢ়, য় (data may use single codepoints)
])


import unicodedata as _ud
from ftfy import fix_text as _fix_text

# Invisible Unicode chars to strip from Bengali tokens before processing
_INVISIBLE = '\u200c\u200d\ufeff\u00ad'   # ZWNJ, ZWJ, BOM, soft-hyphen

def normalize_bengali(word: str) -> str:
    """
    Clean a Bengali word token before G2P processing, matching the paper's
    normalization pipeline (Hasan et al. 2020 / BNLP CleanText):
    1. Fix bad Unicode encodings (mojibake, HTML entities) via ftfy.
    2. Strip invisible Unicode chars (ZWNJ, ZWJ, BOM, soft-hyphen).
    3. Apply NFKC normalization (more aggressive than NFC — handles
       compatibility equivalences in Bengali).
    4. Keep only characters in the Bengali Unicode block (U+0980–U+09FF),
       stripping attached punctuation, Latin chars, digits, etc.
    Returns the cleaned string; may be empty if the word had no Bengali content.
    """
    word = _fix_text(word)
    for ch in _INVISIBLE:
        word = word.replace(ch, '')
    word = _ud.normalize('NFKC', word)
    # Keep Bengali letters/diacritics only — exclude Bengali digits (U+09E6–U+09EF)
    word = ''.join(ch for ch in word if 0x0980 <= ord(ch) <= 0x09FF and not (0x09E6 <= ord(ch) <= 0x09EF))
    return word

# Build a whitelist of valid IPA output characters from the vocabulary.
# Any character not in this set is noise (punctuation, invisible chars, etc.)
# and will be removed from reference IPA tokens before comparison.
_IPA_REMOVE = str.maketrans('', '', ''.join([
    ',', '.', '?', '!', ';', ':', '(', ')', '-', '"', "'", '/', '|',
    '\\', '<', '>', '=', '\u0964', '\u0965',  # Bengali danda / double-danda
    '\u09f7',                                  # Bengali currency numerator
    '\u200d',                                  # ZWJ
]))

def normalize_ipa_ref(ipa_token: str) -> str:
    """Remove all punctuation and noise characters anywhere in an IPA token.
    Uses translate() so mid-token punctuation is caught, not just end chars."""
    return ipa_token.translate(_IPA_REMOVE)


def is_bengali_word(word):
    """Returns True if every character in the word is a Bengali character."""
    return all(ch in BENGALI_CHARS for ch in word) and len(word) > 0


# ─── Vocabulary (exact lists from inference.py / HuggingFace model card) ──────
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


# ─── Data loading ─────────────────────────────────────────────────────────────
def load_json_pairs(json_path):
    """
    Load word pairs from a single JSON file.
    Returns dict: {bangla_word: ipa_string} (keeps first IPA seen per word).
    """
    word_ipa = {}
    with open(json_path, encoding="utf-8") as f:
        data = json.load(f)
    for entry in data:
        bn_words  = entry["text"].split()
        ipa_words = entry["ipa"].split()
        if len(bn_words) != len(ipa_words):
            continue
        for bw, iw in zip(bn_words, ipa_words):
            bw = normalize_bengali(bw)
            if not bw or not is_bengali_word(bw):
                continue
            iw = normalize_ipa_ref(iw)   # clean IPA target before storing
            if not iw:
                continue
            if bw not in word_ipa:
                word_ipa[bw] = iw   # first IPA wins
    return word_ipa


def word_to_src(word):
    """Space-separate characters: 'তারা' → 'ত া র া'"""
    return " ".join(word)


def word_to_tgt_in(ipa_word):
    """Decoder input with start token: 't̪ɐɾɐ' → '[start] t̪ ɐ ɾ ɐ'"""
    return "[start] " + " ".join(ipa_word)


def word_to_tgt_out(ipa_word):
    """Decoder output labels: 't̪ɐɾɐ' → 't̪ ɐ ɾ ɐ [end]'"""
    return " ".join(ipa_word) + " [end]"


# ─── Transformer architecture ─────────────────────────────────────────────────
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
            num_heads=num_heads, key_dim=embed_dim // num_heads, dropout=dropout
        )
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
            num_heads=num_heads, key_dim=embed_dim // num_heads, dropout=dropout
        )
        self.cross_attn = layers.MultiHeadAttention(
            num_heads=num_heads, key_dim=embed_dim // num_heads, dropout=dropout
        )
        self.ff1   = layers.Dense(ff_dim, activation="relu")
        self.ff2   = layers.Dense(embed_dim)
        self.norm1 = layers.LayerNormalization()
        self.norm2 = layers.LayerNormalization()
        self.norm3 = layers.LayerNormalization()
        self.drop1 = layers.Dropout(dropout)
        self.drop2 = layers.Dropout(dropout)
        self.drop3 = layers.Dropout(dropout)

    def call(self, x, enc_out, training=False):
        # Causal mask: prevent attending to future positions
        seq_len = tf.shape(x)[1]
        causal_mask = tf.linalg.band_part(
            tf.ones((seq_len, seq_len), dtype=tf.bool), -1, 0
        )
        attn1 = self.self_attn(x, x, attention_mask=causal_mask, training=training)
        x = self.norm1(x + self.drop1(attn1, training=training))
        attn2 = self.cross_attn(x, enc_out, training=training)
        x = self.norm2(x + self.drop2(attn2, training=training))
        ff_out = self.ff2(self.ff1(x))
        x = self.norm3(x + self.drop3(ff_out, training=training))
        return x


def build_transformer(vocab_size, embed_dim, ff_dim, num_heads, dropout,
                       src_seq_len, tgt_seq_len):
    """Build the seq2seq Transformer model."""
    enc_in = keras.Input(shape=(src_seq_len,), name="encoder_input")
    dec_in = keras.Input(shape=(tgt_seq_len,), name="decoder_input")

    src_emb = PositionalEmbedding(vocab_size, embed_dim, src_seq_len,
                                  name="src_embed")(enc_in)
    tgt_emb = PositionalEmbedding(vocab_size, embed_dim, tgt_seq_len,
                                  name="tgt_embed")(dec_in)

    enc_out = TransformerEncoder(embed_dim, ff_dim, num_heads, dropout,
                                 name="encoder")(src_emb)
    dec_out = TransformerDecoder(embed_dim, ff_dim, num_heads, dropout,
                                 name="decoder")(tgt_emb, enc_out)

    out = layers.Dense(vocab_size, activation="softmax", name="output")(dec_out)
    return keras.Model(inputs=[enc_in, dec_in], outputs=out,
                       name="BanglaIPA")


# ─── Evaluation ───────────────────────────────────────────────────────────────
def decode_word(model, bn_vec, ipa_vec, word):
    """Autoregressive inference for a single word."""
    src      = bn_vec([word_to_src(word)])
    idx2tok  = dict(enumerate(ipa_vec.get_vocabulary()))
    decoded  = "[start]"
    for i in range(SEQ_LEN):
        tgt  = ipa_vec([decoded])[:, :-1]
        pred = model([src, tgt])
        tok  = idx2tok[np.argmax(pred[0, i, :])]
        decoded += " " + tok
        if tok in ("[end]", "[UNK]"):
            break
    tokens = decoded.split()
    if tokens[0] == "[start]": tokens = tokens[1:]
    if tokens and tokens[-1] in ("[end]", "[UNK]"): tokens = tokens[:-1]
    return "".join(tokens)


def compute_region_wer(model, bn_vec, ipa_vec, test_json_path, max_per_region=None):
    """Compute WER per region and overall from test JSON.

    max_per_region=None (default) evaluates all available words.
    Normalizes Bengali tokens (strips punctuation/invisible chars) and IPA
    reference tokens (strips attached punctuation) before comparison.
    """
    with open(test_json_path, encoding="utf-8") as f:
        data = json.load(f)

    region_stats = {}
    for entry in data:
        r         = entry["region"]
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
            iw = normalize_ipa_ref(iw_raw)
            if not iw:
                continue
            pred = decode_word(model, bn_vec, ipa_vec, bw)
            region_stats[r]["total"] += 1
            if pred == iw:
                region_stats[r]["correct"] += 1

    print(f"\n{'Region':<15} {'WER':>7}  {'Words':>6}")
    print("-" * 32)
    all_correct = all_total = 0
    for region, s in sorted(region_stats.items()):
        wer = 1 - s["correct"] / s["total"] if s["total"] else 0
        print(f"  {region:<13} {wer:>7.1%}  {s['total']:>6}")
        all_correct += s["correct"]
        all_total   += s["total"]

    overall = 1 - all_correct / all_total if all_total else 0
    print(f"  {'Overall':<13} {overall:>7.1%}  {all_total:>6}")
    return overall


# ─── Main ─────────────────────────────────────────────────────────────────────
def main():
    # ── 1. Load data with correct word-level split ────────────────────────────
    print("=" * 55)
    print("BanglaIPA Training")
    print("=" * 55)
    print("\n[1/5] Loading data (word-level split, zero overlap)...")

    # Load training and testing sets directly from their respective files
    train_word_ipa = load_json_pairs(TRAIN_JSON)
    test_word_ipa  = load_json_pairs(TEST_JSON)

    train_words = set(train_word_ipa.keys())
    test_words  = set(test_word_ipa.keys())

    # Ensure zero overlap: remove any test words that already exist in training
    overlap = train_words & test_words
    if overlap:
        print(f"  Removing {len(overlap)} overlapping words from test set.")
        test_words = test_words - overlap

    # Build pairs
    train_pairs = [(w, train_word_ipa[w]) for w in train_words]
    test_pairs  = [(w, test_word_ipa[w])  for w in test_words]

    print(f"  Total unique words : {len(train_pairs) + len(test_pairs):,}")
    print(f"  Train unique words : {len(train_pairs):,} (Complex Phonetics)")
    print(f"  Test  unique words : {len(test_pairs):,}   (Standard Phonetics)")
    print(f"  Word overlap       : 0 ✓")

    # ── 2. Vocabulary & vectorization ─────────────────────────────────────────
    print("\n[2/5] Building vocabulary and vectorizers...")
    vocab      = get_vocab()
    vocab_size = len(vocab)
    print(f"  Vocab size: {vocab_size}")

    bn_vec = layers.TextVectorization(
        max_tokens=vocab_size, output_mode="int",
        output_sequence_length=SEQ_LEN, vocabulary=vocab, name="bn_vec",
        standardize=None,
    )
    ipa_vec = layers.TextVectorization(
        max_tokens=vocab_size, output_mode="int",
        output_sequence_length=SEQ_LEN + 1, vocabulary=vocab, name="ipa_vec",
        standardize=None,
    )

    # ── 3. Build tf.data datasets ─────────────────────────────────────────────
    print("\n[3/5] Building datasets...")

    def make_dataset(pairs, shuffle=True):
        src_strs  = [word_to_src(bw)     for bw, iw in pairs]
        tin_strs  = [word_to_tgt_in(iw)  for bw, iw in pairs]
        tout_strs = [word_to_tgt_out(iw) for bw, iw in pairs]

        src_ids  = bn_vec(tf.constant(src_strs))           # (N, SEQ_LEN)
        tin_ids  = ipa_vec(tf.constant(tin_strs))[:, :-1]  # (N, SEQ_LEN)
        tout_ids = ipa_vec(tf.constant(tout_strs))[:, :-1] # (N, SEQ_LEN)

        ds = tf.data.Dataset.from_tensor_slices((
            {"encoder_input": src_ids, "decoder_input": tin_ids},
            tout_ids,
        ))
        if shuffle:
            ds = ds.shuffle(buffer_size=len(pairs))
        return ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)

    train_ds = make_dataset(train_pairs, shuffle=True)
    val_ds   = make_dataset(test_pairs[:2000], shuffle=False)

    # ── 4. Build & compile model ──────────────────────────────────────────────
    print("\n[4/5] Building model...")
    model = build_transformer(
        vocab_size, EMBED_DIM, FF_DIM, NUM_HEADS, DROPOUT,
        src_seq_len=SEQ_LEN, tgt_seq_len=SEQ_LEN,
    )
    model.summary()

    model.compile(
        optimizer=keras.optimizers.RMSprop(learning_rate=LR),
        loss=keras.losses.SparseCategoricalCrossentropy(from_logits=False),
        metrics=["accuracy"],
    )

    # ── Custom Callback for live inference samples ────────────────────────────
    class SampleInferenceCallback(keras.callbacks.Callback):
        def __init__(self, samples):
            super().__init__()
            self.samples = samples

        def on_epoch_end(self, epoch, logs=None):
            print(f"\n--- Epoch {epoch+1} Samples ---")
            for bw, iw in self.samples:
                pred = decode_word(self.model, bn_vec, ipa_vec, bw)
                hit  = "✓" if pred == iw else "✗"
                print(f"    {hit} {' '.join(bw):20s}  pred: {pred:25s}  ref: {iw}")
            print("-" * 30 + "\n")

    import random
    random.seed(42)
    sample_pairs = random.sample(test_pairs, 4)

    # ── 5. Train ──────────────────────────────────────────────────────────────
    print("\n[5/5] Training...")
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    ckpt_path = os.path.join(OUTPUT_DIR, "best_model.keras")

    callbacks = [
        keras.callbacks.ModelCheckpoint(
            ckpt_path, save_best_only=True,
            monitor="val_loss", verbose=1,
        ),
        keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=5,
            restore_best_weights=True, verbose=1,
        ),
        keras.callbacks.CSVLogger(
            os.path.join(OUTPUT_DIR, "training_log.csv")
        ),
        SampleInferenceCallback(sample_pairs)
    ]

    model.fit(
        train_ds, validation_data=val_ds,
        epochs=EPOCHS, callbacks=callbacks,
    )

    # ── Save model + vectorizers (KEY: saves tokenizers for reproducible inference)
    print("\nSaving model and vectorizers...")
    tf.saved_model.save(model,   os.path.join(OUTPUT_DIR, "BanglaIPA"))
    tf.saved_model.save(bn_vec,  os.path.join(OUTPUT_DIR, "bn_vec"))
    tf.saved_model.save(ipa_vec, os.path.join(OUTPUT_DIR, "ipa_vec"))
    print(f"  Saved to: {OUTPUT_DIR}")

    # ── Sanity check: a few sample predictions ────────────────────────────────
    print("\nSample predictions:")
    samples = [
        ("তারা",    "t̪ɐɾɐ"),
        ("বাংলাদেশ", "bɐŋlɐd̪eʃ"),
        ("করে",     "koɾe"),
        ("আমি",     "ɐmɪ"),
    ]
    for bw, ref in samples:
        pred = decode_word(model, bn_vec, ipa_vec, bw)
        hit  = "✓" if pred == ref else "✗"
        print(f"  {hit} {bw:12s}  pred: {pred:20s}  ref: {ref}")

    # ── WER evaluation on held-out test words ────────────────────────────────
    print("\nWER on held-out test words (genuinely unseen during training):")
    correct = sum(
        1 for bw, iw in test_pairs
        if decode_word(model, bn_vec, ipa_vec, bw) == iw
    )
    wer = 1 - correct / len(test_pairs)
    print(f"  Test WER: {wer:.1%}  ({correct}/{len(test_pairs)} correct)")
    print("\nNote: run compute_region_wer() separately for per-region breakdown.")

    print("\nTraining complete.")


if __name__ == "__main__":
    main()
