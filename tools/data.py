# tools/data.py
from typing import Iterable, List, Tuple, Dict, Optional
from collections import Counter
from datasets import load_dataset
from tqdm import tqdm
import os, io, re

TOKEN_RE = re.compile(r"[A-Za-z]+|[А-Яа-яЁё]+|<sep>|<eos>")

def tokenize(text: str) -> List[str]:
    return TOKEN_RE.findall(text.lower())

def stream_wikipedia_ru_en(max_items: int) -> Iterable[List[str]]:
    ru = load_dataset("wikimedia/wikipedia", "20231101.ru", split="train", streaming=True)
    en = load_dataset("wikimedia/wikipedia", "20231101.en", split="train", streaming=True)
    it_ru, it_en = iter(ru), iter(en)
    count = 0
    while count < max_items:
        for it in (it_ru, it_en):
            ex = next(it)
            text = ex.get("text", "")
            toks = tokenize(text)
            if toks:
                yield toks + ["<eos>"]
                count += 1
                if count >= max_items:
                    break

def stream_opus_ru_en(max_items: int) -> Iterable[List[str]]:
    ds = load_dataset("Helsinki-NLP/opus-100", "ru-en", split="train", streaming=True)
    count = 0
    for ex in ds:
        tr = ex.get("translation", {})
        ru, en = tr.get("ru", ""), tr.get("en", "")
        if not ru or not en:
            continue
        toks = tokenize(ru) + ["<sep>"] + tokenize(en) + ["<eos>"]
        if toks:
            yield toks
            count += 1
            if count >= max_items:
                break

# ---------- КЭШ ----------

def _cache_dir(mode: str, cache_dir: str) -> str:
    d = os.path.join(cache_dir, mode)
    os.makedirs(d, exist_ok=True)
    return d

def _cache_path(mode: str, cache_dir: str) -> str:
    return os.path.join(_cache_dir(mode, cache_dir), "tokens.txt")

def _read_cached_tokens(mode: str, cache_dir: str, limit: int) -> List[List[str]]:
    path = _cache_path(mode, cache_dir)
    out: List[List[str]] = []
    if not os.path.exists(path):
        return out
    with io.open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= limit: break
            line = line.strip()
            if not line: continue
            out.append(line.split(" "))
    return out

def _append_tokens_to_cache(mode: str, cache_dir: str, batches: List[List[str]]) -> None:
    if not batches: return
    path = _cache_path(mode, cache_dir)
    with io.open(path, "a", encoding="utf-8") as f:
        for toks in batches:
            f.write(" ".join(toks) + "\n")

def _build_vocab_from_counter(cnt: Counter, vocab_size: int, always_include: Optional[List[str]]):
    always = set(always_include or [])
    for s in ("<sep>", "<eos>"):
        cnt.setdefault(s, 1)
        always.add(s)
    # кандидаты по частоте
    candidates = [w for w, _ in cnt.most_common(max(0, vocab_size))]
    merged = list(always) + [w for w in candidates if w not in always]
    # подрезать, если перебор
    if len(merged) > vocab_size:
        need = vocab_size - len(always)
        tail = [w for w, _ in cnt.most_common() if w not in always]
        merged = list(always) + tail[:max(0, need)]
    words = sorted(set(merged))
    vocab = {w: i for i, w in enumerate(words)}
    inv_vocab = {i: w for w, i in vocab.items()}
    return words, vocab, inv_vocab

def build_tokens_and_vocab(
    mode: str,
    max_items: int,
    vocab_size: int,
    words_override: Optional[List[str]] = None,
    always_include: Optional[List[str]] = None,
    cache_dir: str = "cache",
) -> Tuple[List[str], Dict[str, int], Dict[int, str], List[int]]:
    """
    Кэшируем токенизированные примеры построчно (space-separated) в cache/<mode>/tokens.txt.
    1) читаем до max_items из кэша,
    2) если не хватает — стримим недостающее и дописываем,
    3) строим вокаб и token_ids по первым max_items примерам.
    """
    stream_fn = stream_wikipedia_ru_en if mode == "lm" else stream_opus_ru_en

    # 1) читать из кэша
    cached = _read_cached_tokens(mode, cache_dir, limit=max_items)
    need = max_items - len(cached)

    # 2) докачать недостающее
    if need > 0:
        new_items: List[List[str]] = []
        for toks in tqdm(stream_fn(need), total=need, desc=f"Filling cache[{mode}]", unit="doc"):
            new_items.append(toks)
        _append_tokens_to_cache(mode, cache_dir, new_items)
        cached.extend(new_items)

    # sanity
    if not cached:
        raise SystemExit("Кэш пуст и стрим не дал данных. Проверь сеть/параметры.")

    # 3) vocabulary + ids (по ровно max_items примерам)
    data = cached[:max_items]
    cnt = Counter()
    for toks in data:
        cnt.update(toks)

    if words_override is None:
        words, vocab, inv_vocab = _build_vocab_from_counter(cnt, vocab_size, always_include)
    else:
        words = list(words_override)
        if always_include:
            for w in always_include:
                if w not in words:
                    words.append(w)
        words = sorted(set(words))
        vocab = {w: i for i, w in enumerate(words)}
        inv_vocab = {i: w for w, i in vocab.items()}

    token_ids: List[int] = []
    for toks in data:
        token_ids.extend([vocab[t] for t in toks if t in vocab])

    if len(token_ids) < 32:
        raise SystemExit(f"Слишком мало токенов ({len(token_ids)}). Увеличь --max_items или --vocab_size.")

    return words, vocab, inv_vocab, token_ids
