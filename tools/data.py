from typing import Iterable, List, Tuple, Dict
from collections import Counter
from datasets import load_dataset
from .tokenization import tokenize

def stream_wikipedia_ru_en(max_items: int) -> Iterable[List[str]]:
    """Открытый источник для LM: чередуем RU/EN статьи Wikipedia."""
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
                yield toks
                count += 1
                if count >= max_items:
                    break

def stream_opus_ru_en(max_items: int) -> Iterable[List[str]]:
    """Параллельные пары RU <sep> EN <eos> из OPUS-100 (открыт)."""
    ds = load_dataset("Helsinki-NLP/opus-100", "ru-en", split="train", streaming=True)
    count = 0
    for ex in ds:
        tr = ex.get("translation", {})
        ru, en = (tr.get("ru", ""), tr.get("en", ""))
        if not ru or not en:
            continue
        toks = tokenize(ru) + ["<sep>"] + tokenize(en) + ["<eos>"]
        if toks:
            yield toks
            count += 1
            if count >= max_items:
                break

def build_vocab(streams: Iterable[List[str]], vocab_size: int = 8000) -> Tuple[List[str], Dict[str,int], Dict[int,str]]:
    cnt = Counter()
    for toks in streams:
        cnt.update(toks)
    # гарантируем служебные токены
    for s in ("<sep>", "<eos>"):
        if s not in cnt:
            cnt[s] = 1
    words = [w for w, _ in cnt.most_common(vocab_size)]
    words = sorted(set(words))  # стабильный порядок индексов
    vocab = {w: i for i, w in enumerate(words)}
    inv_vocab = {i: w for w, i in vocab.items()}
    return words, vocab, inv_vocab

def build_tokens_and_vocab(mode: str, max_items: int, vocab_size: int,
                           words_override: List[str] = None) -> Tuple[List[str], Dict[str,int], Dict[int,str], List[int]]:
    """Два прохода: 1) собираем тексты, 2) строим словарь (или используем готовый), 3) кодируем."""
    cache: List[List[str]] = []
    stream = stream_wikipedia_ru_en if mode == "lm" else stream_opus_ru_en
    for toks in stream(max_items):
        cache.append(toks)
    if not cache:
        raise SystemExit("Не удалось собрать текст из источника (cache пуст). Проверь сеть или уменьшай --max_items.")

    if words_override is None:
        words, vocab, inv_vocab = build_vocab(cache, vocab_size=vocab_size)
    else:
        words = list(words_override)
        vocab = {w: i for i, w in enumerate(words)}
        inv_vocab = {i: w for w, i in vocab.items()}

    token_ids: List[int] = []
    for toks in cache:
        token_ids.extend([vocab[t] for t in toks if t in vocab])

    if len(token_ids) < 32:
        raise SystemExit(f"Слишком мало токенов ({len(token_ids)}). Увеличь --max_items или vocab_size.")

    return words, vocab, inv_vocab, token_ids
