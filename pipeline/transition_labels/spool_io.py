"""Place reproducible image packs and request bytes on private scratch, never receipts."""

import json
import os
import stat
from pathlib import Path


def target(root, n, *, image_pack=False):
    config = root / "spool-scratch.json"
    if not config.exists():
        return None
    c = json.loads(config.read_text())
    if n < c["start"]:
        return None
    base = Path(c["directory"])
    if not base.is_absolute() or base != base.resolve() or not base.is_dir():
        raise ValueError("Scratch must be an existing physical directory")
    info = base.stat()
    if info.st_uid != os.getuid() or stat.S_IMODE(info.st_mode) != 0o700:
        raise ValueError("Direct spool scratch is not owner-only")
    return base / (
        f"images-{n:06d}.parquet" if image_pack else f"requests-{n:06d}.jsonl"
    )


def install(tmp, p, external):
    if external is None:
        os.replace(tmp, p)
        return
    if (
        external.is_symlink()
        or (p.is_symlink() and p.readlink() != external)
        or (p.exists() and not p.is_symlink())
    ):
        raise ValueError("Conflicting request file on external scratch")
    os.replace(tmp, external)
    if not p.is_symlink():
        try:
            p.symlink_to(external)
        except FileExistsError:
            # Read-only prefetch and on-demand materialization may build the same immutable pack.
            if not p.is_symlink() or p.readlink() != external:
                raise


def release(root, n, p, *, image_pack=False):
    if p.is_symlink():
        actual = p.readlink()
        expected = target(root, n, image_pack=image_pack)
        if expected is None or actual != expected or actual.is_symlink():
            raise ValueError("Refusing to unlink a non-campaign scratch target")
        actual.unlink(missing_ok=True)
    p.unlink(missing_ok=True)
