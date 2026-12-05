"""Extract editable article text from local files."""

from io import BytesIO
from pathlib import PureWindowsPath
from xml.etree import ElementTree as ET
from zipfile import BadZipFile, ZipFile
from zlib import error as ZlibError


MAX_IMPORT_BYTES = 10 * 1024 * 1024
_MAX_DOCX_XML = 20 * 1024 * 1024
_MAX_PDF_PAGE_CONTENT = 2 * 1024 * 1024
_MAX_PDF_PAGES = 100
_MAX_TEXT_CHARS = 200_000
_WORD_NAMESPACES = (
    "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}",
    "{http://purl.oclc.org/ooxml/wordprocessingml/main}",
)
_NON_TEXT_WORD_ELEMENTS = frozenset(("pPr", "rPr", "sdtPr", "del", "moveFrom", "drawing", "pict", "object"))


class ArticleImportError(ValueError):
    def __init__(self, message: str, status: int = 422):
        super().__init__(message)
        self.status = status


class _DocumentTree(ET.TreeBuilder):
    def doctype(self, name, public_id, system_id):
        raise ArticleImportError("DOCX 正文包含无法导入的 XML 文档类型。")


def _paragraph_parts(node: ET.Element, ns: str):
    if node.tag == ns + "t":
        yield node.text or ""
    elif node.tag == ns + "tab":
        yield "\t"
    elif node.tag in {ns + "br", ns + "cr"}:
        yield "\n"
    elif node.tag == ns + "noBreakHyphen":
        yield "\u2011"
    elif node.tag.removeprefix(ns) not in _NON_TEXT_WORD_ELEMENTS:
        for child in node:
            yield from _paragraph_parts(child, ns)


def _word_children(node: ET.Element, ns: str):
    for child in node:
        if child.tag in {ns + "sdt", ns + "sdtContent", ns + "customXml", ns + "ins", ns + "moveTo"}:
            yield from _word_children(child, ns)
        else:
            yield child


def _word_blocks(container: ET.Element, ns: str):
    for block in _word_children(container, ns):
        if block.tag == ns + "p":
            text = "".join(_paragraph_parts(block, ns))
            if text.strip():
                yield text
        elif block.tag == ns + "tbl":
            rows = []
            for row in _word_children(block, ns):
                if row.tag == ns + "tr":
                    text = "\t".join("\n".join(_word_blocks(cell, ns)) for cell in _word_children(row, ns)
                                     if cell.tag == ns + "tc")
                    if text.strip():
                        rows.append(text)
            if rows:
                yield "\n".join(rows)


def _docx_text(content: bytes) -> str:
    try:
        with ZipFile(BytesIO(content)) as archive:
            document = archive.getinfo("word/document.xml")
            if document.file_size > _MAX_DOCX_XML:
                raise ArticleImportError("DOCX 正文太大，请拆分文档后再导入。", 413)
            with archive.open(document) as stream:
                parser = ET.XMLParser(target=_DocumentTree())
                root = ET.parse(stream, parser=parser).getroot()
        for ns in _WORD_NAMESPACES:
            if root.tag == ns + "document":
                body = root.find(ns + "body")
                if body is not None:
                    return "\n\n".join(_word_blocks(body, ns))
    except (BadZipFile, ET.ParseError, KeyError, OSError, RuntimeError, ZlibError) as error:
        raise ArticleImportError("无法读取 DOCX，请在 Word 中另存为 DOCX 后重试。") from error
    raise ArticleImportError("DOCX 缺少可读的正文。")


def _pdf_stream_size(stream) -> int:
    size = len(stream.get_data()) if stream is not None else 0
    if size > _MAX_PDF_PAGE_CONTENT:
        raise ArticleImportError("PDF 页面内容过大，请简化页面或粘贴正文。", 413)
    return size


def _check_pdf_contents(page, seen_forms: set[int], remaining: int) -> int:
    remaining -= _pdf_stream_size(page.get_contents())
    pending = [page.get("/Resources")]
    while pending and remaining >= 0:
        resources = pending.pop()
        xobjects = resources.get_object().get("/XObject") if resources is not None else None
        if xobjects is None:
            continue
        for reference in xobjects.get_object().values():
            form = reference.get_object()
            if form.get("/Subtype") != "/Form" or id(form) in seen_forms:
                continue
            # pypdf can omit a form after a decoder error. Check its data before extracting the page.
            seen_forms.add(id(form))
            remaining -= _pdf_stream_size(form)
            if remaining < 0:
                break
            pending.append(form.get("/Resources"))
    if remaining < 0:
        raise ArticleImportError("PDF 页面内容过大，请拆分文档后再导入。", 413)
    return remaining


def _pdf_text(content: bytes) -> tuple[str, list[int]]:
    if not content.startswith(b"%PDF-"):
        raise ArticleImportError("无法读取 PDF，请检查文件是否完整。")
    try:
        from pypdf import PdfReader, apply_configuration
        from pypdf.errors import LimitReachedError, PyPdfError
    except ImportError as error:
        raise ArticleImportError("PDF 解析组件未安装。请检查 SpeakAI 环境，或先粘贴正文。", 503) from error

    pages, skipped = [], []
    characters = 0
    limits = dict(
        maximum_declared_stream_length=MAX_IMPORT_BYTES,
        array_based_stream_maximum_output_length=_MAX_PDF_PAGE_CONTENT,
        zlib_maximum_output_length=_MAX_PDF_PAGE_CONTENT,
        brotli_maximum_output_length=_MAX_PDF_PAGE_CONTENT,
        jbig2_maximum_output_length=_MAX_PDF_PAGE_CONTENT,
        lzw_maximum_output_length=_MAX_PDF_PAGE_CONTENT,
        run_length_maximum_output_length=_MAX_PDF_PAGE_CONTENT,
    )
    try:
        with apply_configuration(**limits), PdfReader(BytesIO(content)) as reader:
            if reader.is_encrypted:
                raise ArticleImportError("这个 PDF 有密码保护，请先保存为无密码的副本。")
            if len(reader.pages) > _MAX_PDF_PAGES:
                raise ArticleImportError(f"PDF 超过 {_MAX_PDF_PAGES} 页，请拆分后再导入。", 413)
            seen_forms = set()
            remaining = MAX_IMPORT_BYTES
            for number, page in enumerate(reader.pages, start=1):
                remaining = _check_pdf_contents(page, seen_forms, remaining)
                text = page.extract_text().strip()
                if not text:
                    skipped.append(number)
                    continue
                characters += len(text) + (2 if pages else 0)
                if characters > _MAX_TEXT_CHARS:
                    raise ArticleImportError("正文太长，请拆分文档后再导入。", 413)
                pages.append(text)
    except ArticleImportError:
        raise
    except LimitReachedError as error:
        raise ArticleImportError("PDF 页面内容过大，请拆分、简化页面或粘贴正文。", 413) from error
    except (PyPdfError, ZlibError, OSError, AttributeError, KeyError, TypeError, ValueError, OverflowError, RuntimeError) as error:
        raise ArticleImportError("无法提取 PDF 文字，请检查文件或粘贴正文。") from error
    if not pages:
        raise ArticleImportError("PDF 没有可提取的文字。扫描件可先转成文本，再粘贴正文。")
    return "\n\n".join(pages), skipped


def preview_document(filename: str, content: bytes) -> dict:
    extension = PureWindowsPath(filename).suffix.lower()
    skipped_pages = []
    if extension == ".txt":
        try:
            text = content.decode("utf-8-sig")
        except UnicodeDecodeError as error:
            raise ArticleImportError("请将 TXT 文件保存为 UTF-8 编码。") from error
    elif extension == ".docx":
        text = _docx_text(content)
    elif extension == ".pdf":
        text, skipped_pages = _pdf_text(content)
    else:
        raise ArticleImportError("请上传 TXT、DOCX 或文本型 PDF。", 415)
    if not text.strip():
        raise ArticleImportError(f"{extension[1:].upper()} 文件没有可导入的正文。")
    if len(text) > _MAX_TEXT_CHARS:
        raise ArticleImportError("正文太长，请拆分文档后再导入。", 413)
    preview = {"filename": filename, "text": text}
    if skipped_pages:
        preview["skipped_pages"] = skipped_pages
    return preview
