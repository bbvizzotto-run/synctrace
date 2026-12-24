import io
import zipfile

import pytest

from src.data.remote_archive import (
    RangeZipReader,
    safe_member_path,
    selected_entry_ranges,
)


class InMemoryRangeReader(RangeZipReader):
    def __init__(self, payload, root):
        super().__init__("https://example.invalid/archive.zip", len(payload), root)
        self.payload, self.requests = payload, []

    def prefetch(self, start, stop):
        self.requests.append((start, stop))
        self.ranges.append((start, stop, self.payload[start:stop]))


def test_prefetched_selected_zip_entries_extract_with_crc_without_reading_other_data(tmp_path):
    memory = io.BytesIO()
    with zipfile.ZipFile(memory, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("person/video/head/001", bytes(range(256)) * 1000)
        archive.writestr("person/video/sa1/001", b"selected jpeg one")
        archive.writestr("person/video/sa1/002", b"selected jpeg two")
    reader = InMemoryRangeReader(memory.getvalue(), tmp_path)
    with zipfile.ZipFile(reader) as archive:
        wanted = [item for item in archive.infolist() if "/sa1/" in item.filename]
        spans = selected_entry_ranges(archive.infolist(), wanted, archive.start_dir)
        for start, stop in spans:
            reader.prefetch(start, stop)
        before = len(reader.requests)
        assert archive.read(wanted[0]) == b"selected jpeg one"
        assert archive.read(wanted[1]) == b"selected jpeg two"
        assert len(reader.requests) == before


@pytest.mark.parametrize("name", ["../escape", "/absolute", "x/../../escape", "C:\\escape", "x\\escape"])
def test_archive_names_cannot_escape_extraction_root(name):
    with pytest.raises(ValueError, match="unsafe"):
        safe_member_path(name)


def test_seek_preserves_standard_file_semantics_and_rejects_invalid_positions(tmp_path):
    reader = InMemoryRangeReader(b"abcdef", tmp_path)
    assert reader.seek(-2, 2) == 4
    assert reader.read() == b"ef"
    assert reader.seek(-3, 1) == 3
    assert reader.read(2) == b"de"
    with pytest.raises(ValueError):
        reader.seek(-1)


def test_http_ranges_require_exact_server_range_and_verify_cached_hash(tmp_path, monkeypatch):
    class Response(io.BytesIO):
        status = 206

        def __init__(self, data):
            super().__init__(data)
            self.headers = {"Content-Range": "bytes 1-3/6"}

    def open_range(request, timeout):
        assert request.get_header("Range") == "bytes=1-3"
        return Response(b"bcd")

    monkeypatch.setattr("urllib.request.urlopen", open_range)
    reader = RangeZipReader("https://example.invalid/archive.zip", 6, tmp_path)
    reader.prefetch(1, 4)
    assert reader.bytes_downloaded == 3
    reader.seek(1)
    assert reader.read(3) == b"bcd"
    (tmp_path / "1_4.bin").write_bytes(b"bad")
    with pytest.raises(ValueError, match="corrupt"):
        RangeZipReader(reader.url, 6, tmp_path).prefetch(1, 4)


@pytest.mark.parametrize("status,content_range,payload", [
    (200, "bytes 1-3/6", b"bcd"), (206, "bytes 0-2/6", b"abc"), (206, "bytes 1-3/6", b"bc")])
def test_http_ranges_reject_whole_files_wrong_offsets_and_truncation(tmp_path, monkeypatch, status, content_range, payload):
    class Response(io.BytesIO):
        pass

    response = Response(payload)
    response.status, response.headers = status, {"Content-Range": content_range}
    monkeypatch.setattr("urllib.request.urlopen", lambda *args, **kwargs: response)
    reader = RangeZipReader("https://example.invalid/archive.zip", 6, tmp_path)
    with pytest.raises(ValueError):
        reader.prefetch(1, 4)
    assert not list(tmp_path.glob("*.bin"))
