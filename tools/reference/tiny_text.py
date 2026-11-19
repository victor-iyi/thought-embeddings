"""Makes the tiny text fixtures of `crates/the-text/tests/fixtures` and their PyTorch reference outputs.

It trains two small tokenisers on a fixed corpus (a BERT-uncased-style WordPiece and an XLM-R-style Unigram), builds
a tiny BERT and a tiny XLM-R with random weights large enough for parity to mean something, a model2vec-style static
table and a GloVe-style text file, and writes, with `transformers` in eager attention:

- `bert/`, `xlmr/`: `model.safetensors`, `config.json`, `tokenizer.json`. (The `bert.`-prefixed twin a `BertFor*`
  checkpoint carries is built in the Rust test from `bert/model.safetensors`.)
- `static/`: `model.safetensors` (one `embeddings` tensor), `tokenizer.json`, `config.json`.
- `reference/`: each batch's ids, mask and segment ids, last hidden state and pooled vectors in f32 and f64
  (`<family>_<batch>_<part>.npy`); the static tables' pooled vectors; `tokenizer_cases.json` (the ids of 17 tricky
  strings, checked against `transformers`' fast tokeniser); `glove.txt`; `static_texts.json`.

It also prints the largest difference between eager and SDPA attention on the first batch in f32, PyTorch's
disagreement with itself, which bounds the f32 hidden-state comparison.

Tokeniser training is not reproducible from one run to the next, so a new run writes other fixtures; the committed
ones are one run's, and `bert/entry.toml` is written by hand.

Run it in this tool's own environment:

    cd tools/reference && uv sync --group text && uv run python tiny_text.py --out ../../crates/the-text/tests/fixtures

Example:
    >>> glove_tokens('New York, 2026!')
    ['new', 'york', ',', '2026', '!']
"""

# This script runs in this tool's own environment (`uv sync --group text`), not the package's: torch,
# transformers, tokenizers and safetensors resolve there and not here.
# pyright: reportMissingImports=false

import argparse
import json
import unicodedata
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from safetensors.numpy import save_file as save_numpy
from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers, processors, trainers
from transformers import BertConfig, BertModel, PreTrainedTokenizerFast, XLMRobertaConfig, XLMRobertaModel

CORPUS = [
    'the quick brown fox jumps over the lazy dog',
    'a thought embedding is learned from brain recordings aligned to text',
    'subject invariance compositionality decodability falsifiability',
    'electroencephalography records the electrical activity of the brain',
    'reading natural sentences while eye tracking records fixations',
    'café naïve façade résumé coöperate jalapeño',
    'the participants read movie reviews and wikipedia sentences',
    'query passage retrieval embedding similarity cosine',
    'numbers like 3 14 159 and 2026 appear in text',
    'unbelievable understanding misunderstanding reconstruction',
    'query: passage: query: passage:',
] * 20

TRICKY = [
    'Café au lait',
    unicodedata.normalize('NFD', 'Café au lait'),
    'naïve façade, résumé!',
    'supercalifragilisticexpialidocious',
    'x' * 150,
    'I love 🍕 and 👩‍👩‍👧 emoji 🇬🇧',
    '我爱北京天安门',
    'zero\u200bwidth and\ttabs\nnewlines',
    'e.g., U.S.A.!!! (really?) [brackets] {braces}',
    'İstanbul and ß and ﬁne ligature',
    'Ελληνικά κείμενα',
    '',
    '   ',
    'the brain ' * 40,
    'Ünïcödé ÀÉÎÕÜ',
    ' nbsp　ideographic space',
    'control\x07bell\x00null',
]
"""Strings a tokeniser port gets wrong: normal forms, accents, emoji, CJK, controls, empty, too long."""

SENTS = [
    'how do brains read sentences?',
    'Café naïve résumé',
    'the quick brown fox jumps over the lazy dog and keeps running far away from here',
    'emoji 🍕',
]
"""The sentences of the reference batches."""

PREFIX = 'query: '
STATIC_DIM = 16
GLOVE_DIM = 8


@dataclass(frozen=True, slots=True)
class Padding:
    """How a batch is padded: the pad id and the pad token."""

    pad_id: int
    pad_token: str


BERT_PAD = Padding(0, '[PAD]')
XLMR_PAD = Padding(1, '<pad>')

type Batch = tuple[np.ndarray, np.ndarray, np.ndarray]


def parse_arguments() -> argparse.Namespace:
    """Reads the command line.

    Returns:
        argparse.Namespace: The parsed arguments.
    """
    parser = argparse.ArgumentParser(description='Makes the tiny text fixtures and their PyTorch outputs.')
    parser.add_argument('--out', type=Path, required=True, help='the fixtures folder to write')

    return parser.parse_args()


def wordpiece_tokenizer() -> Tokenizer:
    """A BERT-uncased-style WordPiece tokeniser, configured like e5-base-v2's `tokenizer.json`.

    Returns:
        Tokenizer: The trained tokeniser.
    """
    tok = Tokenizer(models.WordPiece(unk_token='[UNK]', max_input_chars_per_word=100))
    tok.normalizer = normalizers.BertNormalizer(
        clean_text=True, handle_chinese_chars=True, strip_accents=None, lowercase=True
    )
    tok.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    trainer = trainers.WordPieceTrainer(
        vocab_size=400, special_tokens=['[PAD]', '[UNK]', '[CLS]', '[SEP]', '[MASK]'], show_progress=False
    )
    tok.train_from_iterator(CORPUS + TRICKY, trainer=trainer)
    cls, sep = tok.token_to_id('[CLS]'), tok.token_to_id('[SEP]')
    tok.post_processor = processors.TemplateProcessing(
        single='[CLS]:0 $A:0 [SEP]:0',
        pair='[CLS]:0 $A:0 [SEP]:0 $B:1 [SEP]:1',
        special_tokens=[('[CLS]', cls), ('[SEP]', sep)],
    )
    tok.decoder = decoders.WordPiece(prefix='##')

    return tok


def unigram_tokenizer() -> Tokenizer:
    """An XLM-R-style SentencePiece Unigram tokeniser, with NFKC instead of the precompiled character map.

    Returns:
        Tokenizer: The trained tokeniser.
    """
    tok = Tokenizer(models.Unigram())
    tok.normalizer = normalizers.Sequence([normalizers.NFKC(), normalizers.Replace('  ', ' ')])
    tok.pre_tokenizer = pre_tokenizers.Metaspace(replacement='▁', prepend_scheme='always')
    trainer = trainers.UnigramTrainer(
        vocab_size=300, special_tokens=['<s>', '<pad>', '</s>', '<unk>'], unk_token='<unk>', show_progress=False
    )
    tok.train_from_iterator(CORPUS + TRICKY, trainer=trainer)
    tok.post_processor = processors.TemplateProcessing(
        single='<s> $A </s>', pair='<s> $A </s> </s> $B </s>', special_tokens=[('<s>', 0), ('</s>', 2)]
    )
    tok.decoder = decoders.Metaspace(replacement='▁', prepend_scheme='always')

    return tok


def perturb(model: torch.nn.Module) -> None:
    """Replaces the near-trivial default initialisation with weights large enough for parity to mean something.

    Args:
        model (torch.nn.Module): The model, changed in place.
    """
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if 'LayerNorm.weight' in name:
                parameter.copy_(1.0 + 0.2 * torch.randn_like(parameter))
            else:
                parameter.copy_(0.15 * torch.randn_like(parameter))


def encode_batch(
    tok: Tokenizer, texts: list[str], max_length: int, padding: Padding | None, pairs: list[str] | None = None
) -> Batch:
    """Encodes a batch with explicit truncation and, when given, padding to its longest row.

    Args:
        tok (Tokenizer): The tokeniser.
        texts (list[str]): The texts, or the first texts of pairs.
        max_length (int): The truncation length, longest first.
        padding (Padding | None): The padding, or None for an unpadded batch.
        pairs (list[str] | None): The second texts of pairs, if any.

    Returns:
        Batch: The ids, the mask and the segment ids, as int64 arrays.
    """
    tok.no_padding()
    tok.no_truncation()
    tok.enable_truncation(max_length=max_length, strategy='longest_first')
    if padding is not None:
        tok.enable_padding(direction='right', pad_id=padding.pad_id, pad_type_id=0, pad_token=padding.pad_token)
    encodings = tok.encode_batch(list(zip(texts, pairs, strict=True)) if pairs else texts)
    tok.no_padding()
    tok.no_truncation()

    return (
        np.array([encoding.ids for encoding in encodings], dtype=np.int64),
        np.array([encoding.attention_mask for encoding in encodings], dtype=np.int64),
        np.array([encoding.type_ids for encoding in encodings], dtype=np.int64),
    )


def mean_pool(hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """The masked mean over tokens, then unit length (sentence-transformers' Pooling and Normalize).

    Args:
        hidden (torch.Tensor): The last hidden state, `[rows, seq, width]`.
        mask (torch.Tensor): One for a real token, `[rows, seq]`.

    Returns:
        torch.Tensor: One unit vector per row.
    """
    weights = mask.unsqueeze(-1).to(hidden.dtype)
    pooled = (hidden * weights).sum(1) / weights.sum(1).clamp(min=1e-9)

    return torch.nn.functional.normalize(pooled, p=2, dim=1)


def write_references(out: Path, name: str, model: torch.nn.Module, batches: dict[str, Batch]) -> None:
    """Writes each batch's ids, then its last hidden state and pooled vectors in f32 and in f64.

    Args:
        out (Path): The `reference` folder.
        name (str): The family's prefix, `bert` or `xlmr`.
        model (torch.nn.Module): The model, in eager attention.
        batches (dict[str, Batch]): The batches by name.
    """
    for batch, (ids, mask, types) in batches.items():
        np.save(out / f'{name}_{batch}_ids.npy', ids)
        np.save(out / f'{name}_{batch}_mask.npy', mask)
        np.save(out / f'{name}_{batch}_type.npy', types)

    for dtype, tag in ((torch.float32, 'f32'), (torch.float64, 'f64')):
        typed = model.to(dtype).eval()
        for batch, (ids, mask, types) in batches.items():
            with torch.no_grad():
                hidden = typed(
                    input_ids=torch.from_numpy(ids),
                    attention_mask=torch.from_numpy(mask),
                    token_type_ids=torch.from_numpy(types),
                ).last_hidden_state
            np.save(out / f'{name}_{batch}_hidden_{tag}.npy', hidden.numpy())
            np.save(out / f'{name}_{batch}_pooled_{tag}.npy', mean_pool(hidden, torch.from_numpy(mask)).numpy())
    model.to(torch.float32)


def tokenizer_cases(tok: Tokenizer, fast: PreTrainedTokenizerFast) -> list[dict[str, object]]:
    """The ids of every tricky string with and without special tokens, checked against `transformers`.

    Args:
        tok (Tokenizer): The tokeniser.
        fast (PreTrainedTokenizerFast): `transformers`' fast tokeniser over the same file.

    Returns:
        list[dict[str, object]]: One case per string and setting.
    """
    cases: list[dict[str, object]] = []
    for text in TRICKY:
        for special in (True, False):
            ids = tok.encode(PREFIX + text, add_special_tokens=special).ids
            fast_ids = fast(PREFIX + text, add_special_tokens=special)['input_ids']
            if ids != fast_ids:
                raise ValueError(f'{text!r}: tokenizers {ids} and transformers {fast_ids} disagree')
            cases.append({'text': text, 'add_special_tokens': special, 'ids': ids})

    return cases


def glove_tokens(text: str) -> list[str]:
    """Lowercases a text; each run of alphanumerics is a word, every other non-space character a word of its own.

    Args:
        text (str): The text.

    Returns:
        list[str]: The words.
    """
    words: list[str] = []
    word = ''
    for character in text.lower():
        if character.isalnum():
            word += character
            continue
        if word:
            words.append(word)
            word = ''
        if not character.isspace():
            words.append(character)
    if word:
        words.append(word)

    return words


def unit(vector: np.ndarray) -> np.ndarray:
    """Scales a vector to unit length, leaving a zero vector at zero.

    Args:
        vector (np.ndarray): The vector.

    Returns:
        np.ndarray: The scaled vector.
    """
    norm = np.linalg.norm(vector)

    return vector / norm if norm > 0 else vector


def write_tokenizers(out: Path) -> tuple[Tokenizer, Tokenizer]:
    """Trains both tokenisers, saves them, and writes the tricky-string cases.

    Args:
        out (Path): The fixtures folder.

    Returns:
        tuple[Tokenizer, Tokenizer]: The WordPiece and the Unigram tokenisers.
    """
    for folder in ('bert', 'xlmr', 'static', 'reference'):
        (out / folder).mkdir(parents=True, exist_ok=True)

    wordpiece = wordpiece_tokenizer()
    wordpiece.save(str(out / 'bert' / 'tokenizer.json'))
    unigram = unigram_tokenizer()
    unigram.save(str(out / 'xlmr' / 'tokenizer.json'))

    fast_wordpiece = PreTrainedTokenizerFast(tokenizer_file=str(out / 'bert' / 'tokenizer.json'))
    fast_unigram = PreTrainedTokenizerFast(tokenizer_file=str(out / 'xlmr' / 'tokenizer.json'))
    cases = {
        'prefix': PREFIX,
        'wordpiece': tokenizer_cases(wordpiece, fast_wordpiece),
        'unigram': tokenizer_cases(unigram, fast_unigram),
        'normalized_wordpiece': [wordpiece.normalizer.normalize_str(PREFIX + text) for text in TRICKY],
    }
    for kind, tok, padding in (('wordpiece', wordpiece, BERT_PAD), ('unigram', unigram, XLMR_PAD)):
        ids, mask, _ = encode_batch(tok, [PREFIX + text for text in TRICKY], 24, padding)
        cases[f'{kind}_batch'] = {'max_length': 24, 'ids': ids.tolist(), 'mask': mask.tolist()}
    (out / 'reference' / 'tokenizer_cases.json').write_text(
        json.dumps(cases, ensure_ascii=False, indent=1), encoding='utf-8'
    )

    return wordpiece, unigram


def write_bert(out: Path, wordpiece: Tokenizer) -> None:
    """Builds the tiny BERT (e5-base-v2's architecture, shrunk), saves it, and writes its references.

    Args:
        out (Path): The fixtures folder.
        wordpiece (Tokenizer): Its tokeniser.
    """
    batches = {
        'b0': encode_batch(wordpiece, [PREFIX + text for text in SENTS], 32, BERT_PAD),
        'b1': encode_batch(wordpiece, [PREFIX + text for text in SENTS[:3]], 12, BERT_PAD),
        'b2': encode_batch(
            wordpiece,
            [PREFIX + SENTS[0], PREFIX + SENTS[3]],
            24,
            BERT_PAD,
            pairs=['passage: ' + SENTS[2], 'passage: ' + SENTS[1]],
        ),
        'b3': encode_batch(wordpiece, [PREFIX + SENTS[1]], 32, None),
    }
    config = BertConfig(
        vocab_size=wordpiece.get_vocab_size(), hidden_size=64, num_hidden_layers=2, num_attention_heads=4,
        intermediate_size=256, hidden_act='gelu', max_position_embeddings=512, type_vocab_size=2,
        layer_norm_eps=1e-12, pad_token_id=0, position_embedding_type='absolute',
    )  # fmt: skip
    config._attn_implementation = 'eager'
    model = BertModel(config)
    perturb(model)
    model.eval()
    model.save_pretrained(out / 'bert', safe_serialization=True)

    write_references(out / 'reference', 'bert', model, batches)

    sdpa = BertModel.from_pretrained(out / 'bert', attn_implementation='sdpa').eval()
    ids, mask, types = (torch.from_numpy(array) for array in batches['b0'])
    with torch.no_grad():
        eager = model(input_ids=ids, attention_mask=mask, token_type_ids=types).last_hidden_state
        other = sdpa(input_ids=ids, attention_mask=mask, token_type_ids=types).last_hidden_state
    print('eager against sdpa, f32 hidden state, batch b0:', (eager - other).abs().max().item())


def write_xlmr(out: Path, unigram: Tokenizer) -> None:
    """Builds the tiny XLM-R (multilingual-e5's architecture, shrunk) and writes its references.

    Args:
        out (Path): The fixtures folder.
        unigram (Tokenizer): Its tokeniser.
    """
    batches = {
        'b0': encode_batch(unigram, [PREFIX + text for text in SENTS], 32, XLMR_PAD),
        'b1': encode_batch(unigram, [PREFIX + text for text in SENTS[:3]], 12, XLMR_PAD),
        'b3': encode_batch(unigram, [PREFIX + SENTS[1]], 32, None),
    }
    config = XLMRobertaConfig(
        vocab_size=unigram.get_vocab_size(), hidden_size=64, num_hidden_layers=2, num_attention_heads=4,
        intermediate_size=256, hidden_act='gelu', max_position_embeddings=64 + 2, type_vocab_size=1,
        layer_norm_eps=1e-5, pad_token_id=1, bos_token_id=0, eos_token_id=2, position_embedding_type='absolute',
    )  # fmt: skip
    config._attn_implementation = 'eager'
    model = XLMRobertaModel(config)
    perturb(model)
    model.eval()
    model.save_pretrained(out / 'xlmr', safe_serialization=True)
    write_references(out / 'reference', 'xlmr', model, batches)


def write_statics(out: Path, wordpiece: Tokenizer, rng: np.random.Generator) -> None:
    """Writes the model2vec-style table, the GloVe-style file, and both tables' pooled vectors.

    Args:
        out (Path): The fixtures folder.
        wordpiece (Tokenizer): The model2vec table's tokeniser.
        rng (np.random.Generator): The generator of both tables' values.
    """
    table = rng.standard_normal((wordpiece.get_vocab_size(), STATIC_DIM)).astype(np.float32)
    save_numpy({'embeddings': table}, out / 'static' / 'model.safetensors')
    wordpiece.save(str(out / 'static' / 'tokenizer.json'))
    config = {'model_type': 'model2vec', 'hidden_dim': STATIC_DIM, 'normalize': True}
    (out / 'static' / 'config.json').write_text(json.dumps(config))

    texts = [text for text in TRICKY if text.strip()] + SENTS
    pooled = []
    for text in texts:
        ids = wordpiece.encode(text, add_special_tokens=False).ids[:512]
        pooled.append(unit(table[ids].mean(0)) if ids else np.zeros(STATIC_DIM, np.float32))
    np.save(out / 'reference' / 'static_m2v_pooled.npy', np.stack(pooled).astype(np.float32))

    words = sorted({word for sentence in CORPUS + SENTS for word in glove_tokens(sentence)}) + ['. . .', 'new york']
    vectors = {word: rng.standard_normal(GLOVE_DIM).astype(np.float32) for word in words}
    glove = out / 'reference' / 'glove.txt'
    with glove.open('w', encoding='utf-8') as file:
        for word, vector in vectors.items():
            file.write(word + ' ' + ' '.join(repr(float(value)) for value in vector) + '\n')

    # The text round trip is the reference, not the float32 values in memory.
    read_back = {}
    for line in glove.read_text(encoding='utf-8').splitlines():
        fields = line.split(' ')
        read_back[' '.join(fields[:-GLOVE_DIM])] = np.array([float(x) for x in fields[-GLOVE_DIM:]], dtype=np.float32)

    pooled, hits = [], []
    for text in texts:
        found = [word for word in glove_tokens(text) if word in read_back]
        hits.append(len(found))
        mean = np.stack([read_back[word] for word in found]).mean(0) if found else np.zeros(GLOVE_DIM, np.float32)
        pooled.append(unit(mean))
    np.save(out / 'reference' / 'static_glove_pooled.npy', np.stack(pooled).astype(np.float32))
    meta = {'texts': texts, 'glove_hits': hits}
    (out / 'reference' / 'static_texts.json').write_text(json.dumps(meta, ensure_ascii=False), encoding='utf-8')


def main() -> None:
    """Writes every fixture."""
    arguments = parse_arguments()
    torch.manual_seed(0)
    rng = np.random.default_rng(0)

    wordpiece, unigram = write_tokenizers(arguments.out)
    write_bert(arguments.out, wordpiece)
    write_xlmr(arguments.out, unigram)
    write_statics(arguments.out, wordpiece, rng)


if __name__ == '__main__':
    main()
