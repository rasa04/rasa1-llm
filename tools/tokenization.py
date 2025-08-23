import re
from typing import List

TOKEN_RE = re.compile(r"[A-Za-z]+|[А-Яа-яЁё]+|<sep>|<eos>")

def tokenize(text: str) -> List[str]:
    return TOKEN_RE.findall(text.lower())
