# tools/data.py
from typing import Iterable, List, Tuple, Dict, Optional
from datasets import load_dataset
from tqdm import tqdm
import os, io, re

# ---- SentencePiece токенизация ----
try:
    import sentencepiece as spm
    _HAS_SPM = True
except Exception:
    _HAS_SPM = False

# fallback для старых чекпоинтов (regex-токенизация слов)
TOKEN_RE = re.compile(r"[A-Za-z]+|[А-Яа-яЁё]+|<sep>|<eos>")

def _word_tokenize(text: str) -> List[str]:
    return TOKEN_RE.findall(text.lower())

# ---- источники данных ----
def stream_wikipedia_ru_en(max_items: int) -> Iterable[str]:
    ru = load_dataset("wikimedia/wikipedia", "20231101.ru", split="train", streaming=True)
    en = load_dataset("wikimedia/wikipedia", "20231101.en", split="train", streaming=True)
    it_ru, it_en = iter(ru), iter(en)
    count = 0
    while count < max_items:
        for it in (it_ru, it_en):
            text = next(it).get("text", "")
            if text:
                yield text
                count += 1
                if count >= max_items:
                    break

def stream_opus_ru_en(max_items: int) -> Iterable[str]:
    ds = load_dataset("Helsinki-NLP/opus-100", "ru-en", split="train", streaming=True)
    count = 0
    for ex in ds:
        tr = ex.get("translation", {})
        ru, en = tr.get("ru", ""), tr.get("en", "")
        if ru and en:
            yield ru + " <sep> " + en + " <eos>"
            count += 1
            if count >= max_items:
                break

# ---- SentencePiece helper’ы ----
def _spm_model_path(cache_dir: str, mode: str, vocab_size: int) -> str:
    os.makedirs(os.path.join(cache_dir, "tokenizers"), exist_ok=True)
    return os.path.join(cache_dir, "tokenizers", f"{mode}_spm{vocab_size}.model")

def _train_spm_if_needed(cache_dir: str, mode: str, vocab_size: int,
                         sample_iter: Iterable[str], sample_items: int,
                         control_symbols: Optional[List[str]] = None,
                         model_type: str = "unigram",
                         character_coverage: float = 1.0) -> bytes:
    """
    Треним SentencePiece на первых sample_items примерах, если модели ещё нет.
    Возвращаем сериализованные bytes модели (всегда читаем с диска).
    """
    if not _HAS_SPM:
        raise SystemExit("Для сабвордов нужен пакет 'sentencepiece': pip install sentencepiece")

    mpath = _spm_model_path(cache_dir, mode, vocab_size)
    if os.path.exists(mpath):
        with open(mpath, "rb") as f:
            return f.read()

    # собираем семпл в временный файл
    txt_path = os.path.join(cache_dir, "tokenizers", f"{mode}_spm_train.txt")
    with open(txt_path, "w", encoding="utf-8") as wf:
        for i, text in enumerate(sample_iter):
            if i >= sample_items: break
            wf.write(text.replace("\n", " ") + "\n")

    ctrl = ",".join(control_symbols or [])
    spm.SentencePieceTrainer.Train(
        input=txt_path,
        model_prefix=mpath[:-6],  # без ".model"
        vocab_size=vocab_size,
        model_type=model_type,
        character_coverage=character_coverage,
        input_sentence_size=sample_items,
        shuffle_input_sentence=True,
        train_extremely_large_corpus=True,
        normalization_rule_name="nmt_nfkc_cf",
        pad_id=0, unk_id=1, bos_id=-1, eos_id=-1,               # управляем сами <eos>
        user_defined_symbols=ctrl if ctrl else ""                # <sep>, <eos> как юзер-символы
    )
    with open(mpath, "rb") as f:
        return f.read()

def _sp_from_bytes(model_bytes: bytes):
    sp = spm.SentencePieceProcessor()
    sp.LoadFromSerializedProto(model_bytes)
    return sp

# ---- основной билд данных ----
def build_tokens_and_vocab(
    mode: str,
    max_items: int,
    vocab_size: int,
    words_override: Optional[List[str]] = None,   # для резюма (не используется с SPM)
    always_include: Optional[List[str]] = None,   # спец-токены: <sep>, <eos>
    cache_dir: str = "cache",
    tokenizer: str = "spm",                       # "spm" | "regex"
    spm_sample_items: int = 50000                 # сколько строк взять для тренировки SPM
) -> Tuple[List[str], Dict[str,int], Dict[int,str], List[int]]:
    """
    Возвращает:
      words: список строковых токенов (pieces) длины V
      vocab: токен -> id
      inv_vocab: id -> токен
      token_ids: единый поток int токенов для обучения
    """
    stream_fn = stream_wikipedia_ru_en if mode == "lm" else stream_opus_ru_en

    if tokenizer == "regex":
        # Старый режим: по словам (оставлено на всякий случай)
        from collections import Counter
        cnt = Counter()
        texts = []
        for text in tqdm(stream_fn(max_items), total=max_items, desc="Counting (regex)", unit="doc"):
            toks = _word_tokenize(text)
            if toks:
                texts.append(toks)
                cnt.update(toks)

        # словарь
        always = set(always_include or [])
        for s in ("<sep>", "<eos>"):
            cnt.setdefault(s, 1); always.add(s)
        cand = [w for w,_ in cnt.most_common(max(0, vocab_size))]
        merged = list(always) + [w for w in cand if w not in always]
        words = sorted(set(merged))
        vocab = {w:i for i,w in enumerate(words)}
        inv_vocab = {i:w for w,i in vocab.items()}

        # ids
        token_ids: List[int] = []
        for toks in tqdm(texts, desc="Encoding (regex)"):
            token_ids.extend([vocab[t] for t in toks if t in vocab])

        if len(token_ids) < 32:
            raise SystemExit("слишком мало токенов (regex)")
        return words, vocab, inv_vocab, token_ids

    # ---- SPM режим ----
    ctrl_syms = []
    for s in (always_include or []):
        if s.startswith("<") and s.endswith(">"):
            ctrl_syms.append(s)

    # 1) обучаем/читаем модель
    spm_bytes = _train_spm_if_needed(
        cache_dir=cache_dir, mode=mode, vocab_size=vocab_size,
        sample_iter=stream_fn(spm_sample_items),
        sample_items=spm_sample_items,
        control_symbols=ctrl_syms,
        model_type="unigram", character_coverage=1.0
    )
    sp = _sp_from_bytes(spm_bytes)

    # 2) строим “словарь” (pieces)
    V = sp.get_piece_size()
    words = [sp.id_to_piece(i) for i in range(V)]
    vocab = {w:i for i,w in enumerate(words)}
    inv_vocab = {i:w for w,i in vocab.items()}

    # 3) кодируем весь поток в ids
    token_ids: List[int] = []
    for text in tqdm(stream_fn(max_items), total=max_items, desc="Encoding (spm)", unit="doc"):
        ids = sp.encode(text, out_type=int)
        token_ids.extend(ids)

    if len(token_ids) < 32:
        raise SystemExit("слишком мало токенов (spm)")
    return words, vocab, inv_vocab, token_ids
