"""Local audio tags are editable search hints, never online requests."""
from pathlib import Path
from io import BytesIO
import struct
import wave

import pytest

from app.services.audio_metadata import read_lyric_search_tags


def _wav(path: Path, tagged: bool = True) -> None:
    buf = BytesIO()
    with wave.open(buf, 'wb') as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(8000)
        w.writeframes(bytes(8000 * 2))
    data = bytearray(buf.getvalue())
    if tagged:
        def chunk(tag: bytes, payload: bytes) -> bytes:
            return tag + struct.pack('<I', len(payload)) + payload + (b'\0' if len(payload) % 2 else b'')
        body = b'INFO' + chunk(b'INAM', b'Test recording\0') + chunk(b'IART', b'Test performer\0')
        data.extend(chunk(b'LIST', body))
        data[4:8] = struct.pack('<I', len(data) - 8)
    path.write_bytes(data)


def test_local_title_artist_tags(tmp_path):
    pytest.importorskip('tinytag')
    p = tmp_path / 'sample.wav'
    _wav(p)
    assert read_lyric_search_tags(p) == {'title': 'Test recording', 'artist': 'Test performer'}


def test_missing_or_corrupt_tag_nonblocking(tmp_path):
    p = tmp_path / 'plain.wav'
    _wav(p, False)
    assert read_lyric_search_tags(p) == {}
    p.write_bytes(b'broken')
    assert read_lyric_search_tags(p) == {}
