"""Sequential byte-range ZIP access with cached, hashed HTTP ranges."""

import hashlib
import http.client
import io
import re
import time
import urllib.error
import urllib.request
from pathlib import Path


class RangeZipReader(io.RawIOBase):
    """Seekable public HTTP object; every request must be a valid 206 range.

    Prefetch complete selected-entry spans before reading members to avoid a
    separate network request for each JPEG. No concurrent downloads are used.
    """

    def __init__(self, url, size, cache_directory):
        super().__init__()
        self.url, self.size, self.position = url, size, 0
        self.directory = Path(cache_directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.ranges = []
        self.bytes_downloaded = 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        position = offset if whence == 0 else self.position + offset if whence == 1 else self.size + offset
        if whence not in {0, 1, 2} or not 0 <= position <= self.size:
            raise ValueError("invalid remote seek")
        self.position = position
        return position

    def prefetch(self, start, stop):
        if not 0 <= start < stop <= self.size or stop - start > 16 * 1024**2:
            raise ValueError("invalid or excessive remote range")
        if any(left <= start and stop <= right for left, right, _ in self.ranges):
            return
        path = self.directory / f"{start}_{stop}.bin"
        checksum = path.with_suffix(".sha256")
        if path.exists():
            data = path.read_bytes()
            if (len(data) != stop - start or not checksum.is_file()
                    or hashlib.sha256(data).hexdigest() != checksum.read_text().strip()):
                raise ValueError("cached HTTP range is corrupt")
        else:
            request = urllib.request.Request(self.url, headers={
                "Range": f"bytes={start}-{stop - 1}", "User-Agent": "SyncTrace-research-dataset-verification/1.0"})
            for attempt in range(4):
                try:
                    with urllib.request.urlopen(request, timeout=60) as response:
                        expected = f"bytes {start}-{stop - 1}/{self.size}"
                        if response.status != 206 or response.headers.get("Content-Range") != expected:
                            raise ValueError("server did not honor the exact requested byte range")
                        data = response.read(stop - start + 1)
                    break
                except (urllib.error.URLError, TimeoutError, http.client.IncompleteRead):
                    if attempt == 3:
                        raise
                    time.sleep(2**attempt)
            if len(data) != stop - start:
                raise ValueError("truncated or oversized HTTP range")
            temporary = path.with_suffix(".part")
            temporary.write_bytes(data)
            checksum.write_text(hashlib.sha256(data).hexdigest() + "\n")
            temporary.replace(path)
            self.bytes_downloaded += len(data)
        self.ranges.append((start, stop, data))

    def read(self, size=-1):
        count = min(self.size - self.position, size if size >= 0 else self.size - self.position)
        if count <= 0:
            return b""
        start, stop = self.position, self.position + count
        for left, right, data in self.ranges:
            if left <= start and stop <= right:
                self.position = stop
                return data[start - left:stop - left]
        self.prefetch(start, stop)
        return self.read(count)


def selected_entry_ranges(infos, selected, directory_offset, max_span=8 * 1024**2):
    ordered = sorted(infos, key=lambda info: info.header_offset)
    ends = {info.header_offset: (ordered[index + 1].header_offset if index + 1 < len(ordered) else directory_offset)
            for index, info in enumerate(ordered)}
    ranges = []
    for info in sorted(selected, key=lambda item: item.header_offset):
        start, stop = info.header_offset, ends[info.header_offset]
        if stop - start > max_span or stop <= start:
            raise ValueError("unexpected ZIP entry size or ordering")
        if ranges and start - ranges[-1][1] <= 65536 and stop - ranges[-1][0] <= max_span:
            ranges[-1] = (ranges[-1][0], stop)
        else:
            ranges.append((start, stop))
    return ranges


def safe_member_path(name):
    if "\\" in name or re.match(r"^[a-zA-Z]:", name):
        raise ValueError("unsafe archive member path")
    path = Path(name)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError("unsafe archive member path")
    return path
