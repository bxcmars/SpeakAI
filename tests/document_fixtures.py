"""Small document fixtures with selectable text, tables, and an image-only page."""

from base64 import b64encode
from io import BytesIO
import json
from zipfile import ZIP_DEFLATED, ZipFile
from zlib import compress


DOCX_TEXT = "I usually read aloud after class.\n\nReading\tReview\n\nIt helps me notice the words I miss."
PDF_FIRST = "I usually read aloud after class."
PDF_LAST = "It helps me notice the words I miss."


def docx_fixture(document=None):
    content_types = '''<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
      <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
      <Override PartName="/word/document.xml"
        ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>
    </Types>'''
    relationships = '''<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
      <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument"
        Target="word/document.xml"/>
    </Relationships>'''
    if document is None:
        document = '''<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
          <w:body>
            <w:p><w:pPr><w:tabs><w:tab w:val="left" w:pos="720"/></w:tabs></w:pPr>
              <w:r><w:t xml:space="preserve">I usually read </w:t></w:r>
              <w:hyperlink w:anchor="reading"><w:r><w:t>aloud</w:t></w:r></w:hyperlink>
              <w:del><w:r><w:delText>deleted</w:delText></w:r></w:del>
              <w:r><w:t xml:space="preserve"> after class.</w:t></w:r>
            </w:p>
            <w:tbl>
              <w:tr><w:tc><w:p><w:r><w:t>Reading</w:t></w:r></w:p></w:tc>
                <w:tc><w:p><w:r><w:t>Review</w:t></w:r></w:p></w:tc></w:tr>
            </w:tbl>
            <w:sdt><w:sdtContent><w:p><w:r><w:t>It helps me notice the words I miss.</w:t></w:r></w:p></w:sdtContent></w:sdt>
          </w:body>
        </w:document>'''
    file = BytesIO()
    with ZipFile(file, "w", ZIP_DEFLATED) as archive:
        archive.writestr("[Content_Types].xml", content_types)
        archive.writestr("_rels/.rels", relationships)
        archive.writestr("word/document.xml", document)
    return file.getvalue()


def _pdf_text_stream(line):
    literal = line.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)").encode("ascii")
    return b"BT /F1 12 Tf 72 700 Td (" + literal + b") Tj ET"


def pdf_fixture(*lines, compressed=False, form_text=None):
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        b"<< /Type /XObject /Subtype /Image /Width 1 /Height 1 /ColorSpace /DeviceGray "
        b"/BitsPerComponent 8 /Length 1 >>\nstream\n\x00\nendstream",
    ]
    resources = b"/Resources << /Font << /F1 3 0 R >> /XObject << /Im0 4 0 R"
    if form_text is not None:
        stream = compress(_pdf_text_stream(form_text))
        objects.append(
            b"<< /Type /XObject /Subtype /Form /BBox [0 0 612 792] /Resources << /Font << /F1 3 0 R >> >> "
            + f"/Filter /FlateDecode /Length {len(stream)} >>\nstream\n".encode("ascii") + stream + b"\nendstream"
        )
        resources += b" /Fm0 5 0 R"
    resources += b" >> >>"
    pages = []
    for line in lines:
        number = len(objects) + 1
        pages.append(f"{number} 0 R".encode("ascii"))
        objects.append(f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents {number + 1} 0 R "
                       .encode("ascii") + resources + b" >>")
        if line is None:
            stream = b"q 100 0 0 100 72 570 cm /Im0 Do Q"
        else:
            stream = _pdf_text_stream(line)
        if form_text is not None:
            stream += b" /Fm0 Do"
        if compressed:
            stream = compress(stream)
        stream_filter = " /Filter /FlateDecode" if compressed else ""
        objects.append(f"<< /Length {len(stream)}{stream_filter} >>\nstream\n".encode("ascii") + stream + b"\nendstream")
    objects[1] = b"<< /Type /Pages /Count " + str(len(pages)).encode("ascii") + b" /Kids [ " + b" ".join(pages) + b" ] >>"
    result = BytesIO()
    result.write(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets = []
    for i, contents in enumerate(objects, start=1):
        offsets.append(result.tell())
        result.write(f"{i} 0 obj\n".encode("ascii") + contents + b"\nendobj\n")
    xref = result.tell()
    result.write(f"xref\n0 {len(offsets) + 1}\n0000000000 65535 f \n".encode("ascii"))
    for offset in offsets:
        result.write(f"{offset:010d} 00000 n \n".encode("ascii"))
    result.write(f"trailer\n<< /Root 1 0 R /Size {len(offsets) + 1} >>\nstartxref\n{xref}\n%%EOF\n".encode("ascii"))
    return result.getvalue()


if __name__ == "__main__":
    fixtures = {
        "utf8.txt": ("\ufeff" + PDF_FIRST).encode("utf-8"),
        "lesson.DOCX": docx_fixture(),
        "lesson.pdf": pdf_fixture(PDF_FIRST, None, PDF_LAST),
        "scan.pdf": pdf_fixture(None),
    }
    print(json.dumps({name: b64encode(contents).decode("ascii") for name, contents in fixtures.items()}))
