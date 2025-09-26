def chunk_text(text: str, sep: str = "\n\n", min_len: int = 40) -> list[str]:
    parts = [p.strip() for p in text.split(sep) if p.strip()]
    out: list[str] = []
    for p in parts:
        if len(p) >= min_len:
            out.append(p)
    return out

