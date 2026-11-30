"""Read uncompressed partner TFRecords with byte offsets, CRCs and pinned GCS generations."""

import functools
import re
import struct
import urllib.request
from pathlib import Path
from urllib.parse import urlsplit


@functools.lru_cache(maxsize=1)
def worker_region():
    # Do not accept an env/CLI assertion about location; reject off-cloud GCS reads.
    request = urllib.request.Request(
        "http://169.254.169.254/computeMetadata/v1/instance/zone",
        headers={"Metadata-Flavor": "Google"},
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(request, timeout=2) as r:
            if r.headers.get("Metadata-Flavor") != "Google":
                raise ValueError("unverified metadata response")
            zone = r.read(512).decode().strip().rsplit("/", 1)[-1]
    except (OSError, ValueError) as exc:
        raise RuntimeError(
            "Refusing GCS reads outside a verified same-region GCE/TPU worker"
        ) from exc
    if not re.fullmatch(r"[a-z]+-[a-z]+\d+-[a-z]", zone):
        raise ValueError(f"Invalid GCE zone: {zone}")
    return zone.rsplit("-", 1)[0]


def validate_location(worker, location, location_type):
    if location_type.lower() != "region" or worker.lower() != location.lower():
        raise ValueError(
            f"Refusing dataset read: worker={worker}, bucket={location}/{location_type}"
        )


@functools.lru_cache(maxsize=32)
def checked_bucket(name):
    from google.cloud import storage

    region = worker_region()
    bucket = storage.Client().get_bucket(name)
    validate_location(region, bucket.location, bucket.location_type)
    return bucket


def local_path(uri):
    path = Path(uri).resolve()
    if (
        "://" in uri
        or uri.startswith("gs:")
        or path.is_relative_to("/gcs")
        or path.is_relative_to("/mnt/gcs")
    ):
        raise ValueError(
            "Use an explicit regional gs:// URI, not a URL or GCS FUSE alias"
        )
    return path


def reader(ref):
    uri = ref["uri"]
    if uri.startswith("gs://"):
        u = urlsplit(uri)
        generation = int(ref["generation"])
        if generation <= 0:
            raise ValueError("A pinned GCS generation is mandatory")
        return (
            checked_bucket(u.netloc)
            .blob(u.path.lstrip("/"), generation=generation)
            .open("rb", chunk_size=8 << 20, if_generation_match=generation)
        )
    return local_path(uri).open("rb")


def checksum(buf):
    import google_crc32c

    x = google_crc32c.value(buf)
    return (((x >> 15) | (x << 17)) + 0xA282EAD8) & 0xFFFFFFFF


def next_record(f):
    header = f.read(12)
    if not header:
        return None
    if len(header) != 12 or checksum(header[:8]) != struct.unpack("<I", header[8:])[0]:
        raise ValueError("Truncated, compressed, or corrupt TFRecord header")
    size = struct.unpack("<Q", header[:8])[0]
    if not 0 < size < 2**31:
        raise ValueError(f"Invalid episode record size: {size}")
    buf, trailer = f.read(size), f.read(4)
    if (
        len(buf) != size
        or len(trailer) != 4
        or checksum(buf) != struct.unpack("<I", trailer)[0]
    ):
        raise ValueError("Truncated or corrupt TFRecord payload")
    return buf
