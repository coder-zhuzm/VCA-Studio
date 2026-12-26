"""Read optional local song tags for an editable search hint (no online lookup)."""
from pathlib import Path


def read_lyric_search_tags(path: Path) -> dict[str, str]:
    try:
        from tinytag import TinyTag

        info = TinyTag.get(str(path), image=False)
        out = {}
        for name in ("title", "artist"):
            value = getattr(info, name, None)
            if isinstance(value, str):
                # Ignore control characters; bound metadata and never use it as a path.
                value = " ".join("".join(c for c in value if c.isprintable()).split())[:200]
                if value:
                    out[name] = value
        return out
    except Exception:
        # Optional metadata must never block importing a supported audio file.
        # Older installed environments without TinyTag still use basename hints.
        return {}
