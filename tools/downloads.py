"""Build small, byte-reproducible archives for standalone hosts."""

from io import BytesIO
from zipfile import ZIP_STORED, ZipFile, ZipInfo


def archive(files):
    out = BytesIO()
    with ZipFile(out, "w", compression=ZIP_STORED) as bundle:
        for target, data in files:
            info = ZipInfo(target)
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            bundle.writestr(info, data)
    return out.getvalue()
