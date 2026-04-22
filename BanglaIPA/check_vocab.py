"""
check_vocab.py — Extract all Bengali and IPA characters from training data
and compare against the hardcoded vocabulary in train.py/evaluate.py.
"""
import json
import unicodedata as _ud
from ftfy import fix_text as _fix_text

_INVISIBLE = '\u200c\u200d\ufeff\u00ad'
_IPA_REMOVE = str.maketrans('', '', ''.join([
    ',', '.', '?', '!', ';', ':', '(', ')', '-', '"', "'", '/', '|',
    '\\', '<', '>', '=', '\u0964', '\u0965', '\u09f7', '\u200d',
]))


def normalize_bengali(word):
    word = _fix_text(word)
    for ch in _INVISIBLE:
        word = word.replace(ch, '')
    word = _ud.normalize('NFKC', word)
    word = ''.join(ch for ch in word if 0x0980 <= ord(ch) <= 0x09FF)
    return word


def normalize_ipa_ref(ipa_token):
    return ipa_token.translate(_IPA_REMOVE)


def is_bengali_word(word):
    return all(0x0980 <= ord(ch) <= 0x09FF for ch in word) and len(word) > 0


TRAIN_JSON = '/mnt/d/Thesis/MFA/G2P/DUAL-IPA/train.json'

bn_chars  = set()
ipa_chars = set()

with open(TRAIN_JSON, encoding='utf-8') as f:
    data = json.load(f)

for entry in data:
    bn_words  = entry['text'].split()
    ipa_words = entry['ipa'].split()
    if len(bn_words) != len(ipa_words):
        continue
    for bw_raw, iw_raw in zip(bn_words, ipa_words):
        bw = normalize_bengali(bw_raw)
        if not bw or not is_bengali_word(bw):
            continue
        iw = normalize_ipa_ref(iw_raw)
        if not iw:
            continue
        for ch in bw:
            bn_chars.add(ch)
        for ch in iw:
            ipa_chars.add(ch)

print('=== Bengali chars in training data ===')
for ch in sorted(bn_chars, key=ord):
    print('  U+{:04X}  {}'.format(ord(ch), repr(ch)))
print('Total: {}'.format(len(bn_chars)))

print()
print('=== IPA chars in training data ===')
for ch in sorted(ipa_chars, key=ord):
    print('  U+{:04X}  {:15s}  {}'.format(ord(ch), repr(ch), ch))
print('Total: {}'.format(len(ipa_chars)))

# Current hardcoded vocabs
current_vb = set([
    'া', 'র', '্', 'ে', 'ি', 'ন', 'ক', 'ব', 'স', 'ল', 'ত', 'ম', 'প', 'ু', 'দ',
    'ট', 'য়', 'জ', '।', 'ো', 'গ', 'হ', 'য', 'শ', 'ী', 'ই', 'চ', 'ভ', 'আ', 'ও',
    'ছ', 'ষ', 'ড', 'ফ', 'অ', 'ধ', 'খ', 'ড়', 'উ', 'ণ', 'এ', 'থ', 'ং', 'ঁ', 'ূ',
    'ৃ', 'ঠ', 'ঘ', 'ঞ', 'ঙ', 'ৌ', 'ৎ', 'ঝ', 'ৈ', '়', 'ঢ', 'ঃ', 'ঈ', 'ৗ', 'ঐ',
    'ঋ', 'ঊ', 'ঢ়', 'ঔ',
])
current_vipa = set([
    'ɐ', 'ɾ', 'i', 'o', 'e', '\u032a', 't', 'n', 'k', 'ɔ', 'ʃ', 'b', 'd', 'l',
    'u', 'p', 'm', 'ʰ', 'ɟ', '\u0361', '\u032f', 'g', 'ʱ', '।', 'c', 'ʲ', 'h',
    's', 'ŋ', 'ɛ', 'ɽ', '\u0303', 'ʷ', '\u2018', '\u201c', '\u2013', '\u201d',
    '\u2014', 'w', 'j', 'ɪ', 'z',
])

print()
print('=== Missing Bengali chars from hardcoded vocab ===')
missing_bn = bn_chars - current_vb
if missing_bn:
    for ch in sorted(missing_bn, key=ord):
        print('  U+{:04X}  {}'.format(ord(ch), repr(ch)))
else:
    print('  None — Bengali vocab is complete!')
print('Total missing: {}'.format(len(missing_bn)))

print()
print('=== Missing IPA chars from hardcoded vocab ===')
missing_ipa = ipa_chars - current_vipa
if missing_ipa:
    for ch in sorted(missing_ipa, key=ord):
        print('  U+{:04X}  {:15s}  {}'.format(ord(ch), repr(ch), ch))
else:
    print('  None — IPA vocab is complete!')
print('Total missing: {}'.format(len(missing_ipa)))

print()
print('=== Chars in hardcoded vocab NOT in training data (dead weight) ===')
dead_vipa = current_vipa - ipa_chars
if dead_vipa:
    for ch in sorted(dead_vipa, key=ord):
        print('  U+{:04X}  {:15s}  {}'.format(ord(ch), repr(ch), ch))
else:
    print('  None')
