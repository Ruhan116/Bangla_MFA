"""
BanglaIPA Inference Script
Uses the Jakir057/BanglaIPA transformer model from HuggingFace to convert
Bangla text to IPA transcription.
"""
import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.layers import TextVectorization
from huggingface_hub import login, snapshot_download
from dotenv import load_dotenv

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

# ─── Load credentials ────────────────────────────────────────────────────────
load_dotenv()
hf_token = os.getenv("HF_TOKEN")
if not hf_token or hf_token == "your_token_here":
    raise ValueError("Please set a valid HF_TOKEN in the .env file.")

login(hf_token)

# ─── Download / load model ───────────────────────────────────────────────────
print("Downloading model (skipped if already cached)...")
local_dir = snapshot_download(repo_id="Jakir057/BanglaIPA")
MODEL_PATH = os.path.join(local_dir, "BanglaIPA")
print(f"Model path: {MODEL_PATH}\n")

model = tf.saved_model.load(MODEL_PATH)
print("BanglaIPA model loaded.\n")


# ─── Vocabulary ──────────────────────────────────────────────────────────────
def get_vocab():
    """
    Returns the exact vocabulary used during training (Bengali chars + IPA chars
    + special tokens), deduplicated and sorted.
    """
    vb = [
        '', '[UNK]', '[start]', '[end]', 'া', 'র', '্', 'ে', 'ি', 'ন', 'ক',
        'ব', 'স', 'ল', 'ত', 'ম', 'প', 'ু', 'দ', 'ট', 'য়', 'জ', '।', 'ো',
        'গ', 'হ', 'য', 'শ', 'ী', 'ই', 'চ', 'ভ', 'আ', 'ও', 'ছ', 'ষ', 'ড',
        'ফ', 'অ', 'ধ', 'খ', 'ড়', 'উ', 'ণ', 'এ', 'থ', 'ং', 'ঁ', 'ূ', 'ৃ',
        'ঠ', 'ঘ', 'ঞ', 'ঙ', 'ৌ', '\u2018', 'ৎ', 'ঝ', 'ৈ', '়', 'ঢ', 'ঃ',
        'ঈ', '\u200c', 'ৗ', 'a', 'ঐ', 'd', 'w', 'ঋ', 'i', 'e', 't', 's',
        'n', 'm', 'b', '\u201c', 'u', 'r', 'œ', 'o', '–', 'ঊ', 'ঢ়', 'Í',
        'g', 'p', '\xad', 'h', 'c', 'l', 'ঔ', 'ƒ', '\u201d', 'Ñ', '¡', 'y',
        'j', 'f', '→', '—', 'ø', 'è', '¦', '¥', 'x', 'v', 'k',
    ]
    vipa = [
        '', '[UNK]', '[start]', '[end]', 'ɐ', 'ɾ', 'i', 'o', 'e', '\u032a',
        't', 'n', 'k', 'ɔ', 'ʃ', 'b', 'd', 'l', 'u', 'p', 'm', 'ʰ', 'ɟ',
        '\u0361', '\u032f', 'g', 'ʱ', '।', 'c', 'ʲ', 'h', 's', 'ŋ', 'ɛ',
        'ɽ', '\u0303', 'ʷ', '\u2018', '\u201c', '–', '\u201d', '—', 'w', 'j',
    ]
    return sorted(list(set(vb + vipa)))


def get_vectorization():
    vocab = get_vocab()
    vocab_size = len(vocab)
    bn_vec = TextVectorization(
        max_tokens=vocab_size,
        output_mode="int",
        output_sequence_length=64,
        vocabulary=vocab,
    )
    ipa_vec = TextVectorization(
        max_tokens=vocab_size,
        output_mode="int",
        output_sequence_length=65,
        vocabulary=vocab,
    )
    return bn_vec, ipa_vec


# ─── Inference helpers ────────────────────────────────────────────────────────
def word_to_sentence(word: str) -> str:
    """Insert spaces between every character (model input format)."""
    return " ".join(word)


def get_word_ipa(word: str, bn_vec, ipa_vec, banglaipa_model) -> str:
    """Run autoregressive decoding for a single word."""
    spa_vocab = ipa_vec.get_vocabulary()
    idx_to_token = dict(enumerate(spa_vocab))

    tokenized_src = bn_vec([word_to_sentence(word)])
    decoded = "[start]"

    for i in range(64):
        tokenized_tgt = ipa_vec([decoded])[:, :-1]
        preds = banglaipa_model([tokenized_src, tokenized_tgt])
        token = idx_to_token[np.argmax(preds[0, i, :])]
        decoded += " " + token
        if token in ("[end]", "[UNK]"):
            break

    # Strip "[start]" prefix (7 chars) and "[end]" suffix (5 chars)
    tokens = decoded.split()
    # Remove [start] from beginning and [end]/[UNK] from end
    if tokens[0] == "[start]":
        tokens = tokens[1:]
    if tokens and tokens[-1] in ("[end]", "[UNK]"):
        tokens = tokens[:-1]
    return "".join(tokens)


def text_to_ipa(text: str, bn_vec, ipa_vec, banglaipa_model) -> str:
    """Convert a full Bangla sentence to IPA, word by word."""
    words = text.split()
    ipa_parts = []
    for word in words:
        ipa = get_word_ipa(word, bn_vec, ipa_vec, banglaipa_model)
        print(f"  {word}  →  {ipa}")
        ipa_parts.append(ipa)
    return " ".join(ipa_parts)


# ─── Main ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    bn_vec, ipa_vec = get_vectorization()

    test_sentences = [
        "একটি বাছাই করুন",
        "গণিত প্রথম পত্র",
        "বাংলাদেশ উন্নতি করতেছে",
    ]

    for sentence in test_sentences:
        print(f"\nInput:  {sentence}")
        ipa = text_to_ipa(sentence, bn_vec, ipa_vec, model)
        print(f"IPA:    {ipa}")
