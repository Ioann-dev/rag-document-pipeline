"""Original synthetic document builders. Nothing here reads or embeds third-party content."""

import struct
import zipfile
import zlib
from collections.abc import Callable, Sequence
from io import BytesIO

import docx
from docx.document import Document as DocxDocument
from pypdf import PdfReader, PdfWriter


def _pdf_escape(text: str) -> bytes:
    raw = text.encode("latin-1")
    return raw.replace(b"\\", b"\\\\").replace(b"(", b"\\(").replace(b")", b"\\)")


def make_pdf(
    pages: Sequence[Sequence[str]],
    *,
    image_pages: frozenset[int] = frozenset(),
    javascript: bool = False,
    title: str | None = None,
    author: str | None = None,
) -> bytes:
    """Build a valid PDF. ``pages[i]`` is the list of text lines on page ``i + 1`` (Latin-1)."""
    objects: dict[int, bytes] = {}
    page_ids = [5 + 2 * i for i in range(len(pages))]
    kids = b" ".join(b"%d 0 R" % pid for pid in page_ids)
    open_action = b" /OpenAction << /S /JavaScript /JS (app.alert\\(1\\)) >>" if javascript else b""
    objects[1] = b"<< /Type /Catalog /Pages 2 0 R" + open_action + b" >>"
    objects[2] = b"<< /Type /Pages /Count %d /Kids [%s] >>" % (len(pages), kids)
    objects[3] = (
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
    )
    objects[4] = (
        b"<< /Type /XObject /Subtype /Image /Width 1 /Height 1 /ColorSpace /DeviceGray "
        b"/BitsPerComponent 8 /Length 1 >>\nstream\n\x80\nendstream"
    )
    for index, lines in enumerate(pages):
        page_id, content_id = page_ids[index], page_ids[index] + 1
        xobject = b" /XObject << /Im0 4 0 R >>" if index in image_pages else b""
        objects[page_id] = (
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Resources << /Font << /F1 3 0 R >>%s >> /Contents %d 0 R >>" % (xobject, content_id)
        )
        stream = b"BT /F1 12 Tf 72 720 Td 16 TL\n"
        for line in lines:
            stream += b"(" + _pdf_escape(line) + b") Tj T*\n"
        stream += b"ET\n"
        if index in image_pages:
            stream += b"q 10 0 0 10 72 600 cm /Im0 Do Q\n"
        objects[content_id] = b"<< /Length %d >>\nstream\n%s\nendstream" % (len(stream), stream)
    info_id = max(objects) + 1
    info = b"<<"
    if title:
        info += b" /Title (" + _pdf_escape(title) + b")"
    if author:
        info += b" /Author (" + _pdf_escape(author) + b")"
    objects[info_id] = info + b" >>"

    out = bytearray(b"%PDF-1.4\n")
    offsets: dict[int, int] = {}
    for number in sorted(objects):
        offsets[number] = len(out)
        out += b"%d 0 obj\n%s\nendobj\n" % (number, objects[number])
    xref_at = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (info_id + 1)
    for number in range(1, info_id + 1):
        out += b"%010d 00000 n \n" % offsets[number]
    out += b"trailer\n<< /Size %d /Root 1 0 R /Info %d 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (
        info_id + 1,
        info_id,
        xref_at,
    )
    return bytes(out)


def encrypt_pdf(pdf: bytes, password: str = "pw") -> bytes:
    """Return an RC4-encrypted copy of ``pdf``."""
    writer = PdfWriter(clone_from=PdfReader(BytesIO(pdf)))
    writer.encrypt(password, algorithm="RC4-128")
    out = BytesIO()
    writer.write(out)
    return out.getvalue()


def make_docx(build: Callable[[DocxDocument], None] | None = None) -> bytes:
    """Create a DOCX with python-docx; ``build`` adds content to the empty default document."""
    document = docx.Document()
    if build is not None:
        build(document)
    out = BytesIO()
    document.save(out)
    return out.getvalue()


def tiny_png() -> bytes:
    """A valid 1x1 PNG."""

    def chunk(kind: bytes, payload: bytes) -> bytes:
        body = kind + payload
        return struct.pack(">I", len(payload)) + body + struct.pack(">I", zlib.crc32(body))

    header = struct.pack(">IIBBBBB", 1, 1, 8, 0, 0, 0, 0)
    data = zlib.compress(b"\x00\x80")
    return (
        b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", data) + chunk(b"IEND", b"")
    )


def make_zip(entries: dict[str, bytes], *, compress: bool = True) -> bytes:
    """A ZIP archive with the given entries (used for archive-limit fixtures)."""
    out = BytesIO()
    mode = zipfile.ZIP_DEFLATED if compress else zipfile.ZIP_STORED
    with zipfile.ZipFile(out, "w", mode) as archive:
        for name, data in entries.items():
            archive.writestr(name, data)
    return out.getvalue()


def add_zip_entries(data: bytes, extra: dict[str, bytes]) -> bytes:
    """Return ``data`` (a ZIP/DOCX) with additional entries appended."""
    source = zipfile.ZipFile(BytesIO(data))
    out = BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as archive:
        for info in source.infolist():
            archive.writestr(info.filename, source.read(info.filename))
        for name, payload in extra.items():
            archive.writestr(name, payload)
    return out.getvalue()


def mark_entries_encrypted(data: bytes) -> bytes:
    """Set the 'encrypted' general-purpose flag on every central-directory entry."""
    patched = bytearray(data)
    position = 0
    while (position := patched.find(b"PK\x01\x02", position)) != -1:
        flags = struct.unpack_from("<H", patched, position + 8)[0]
        struct.pack_into("<H", patched, position + 8, flags | 0x1)
        position += 4
    return bytes(patched)
