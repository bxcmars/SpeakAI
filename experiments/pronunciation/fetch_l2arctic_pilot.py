"""Local bounded extraction of the fixed L2-ARCTIC benchmark pilot."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from hashlib import sha256
from pathlib import Path, PurePosixPath
from urllib.request import Request, urlopen
import io
import json
import re
import time
import zipfile


REPOSITORY = 'https://huggingface.co/datasets/chikingsley/l2-arctic-release-v5.0'
REVISION = 'cc02fd37197966e5de11ad737f7affd577c61992'
SPEAKERS = ('ABA', 'ASI', 'BWC', 'ERMS', 'HJK', 'HQTV')
ROOT = Path('local/data/pronunciation/public/l2-arctic-pilot')
HOLDOUT = ('EBVS', 'HKK', 'LXC', 'MBMPS', 'NCC', 'NJS', 'PNV', 'RRBI', 'SKA',
           'SVBI', 'THV', 'TLV', 'TNI', 'TXHC', 'YBAA', 'YDCK', 'YKWK', 'ZHAA')
HOLDOUT_ROOT = ROOT.with_name('l2-arctic-holdout')
PILOT_PROMPTS = {'arctic_a0003', 'arctic_a0005', 'arctic_a0006'}


class RangeFile(io.RawIOBase):
    def __init__(self, url):
        self.url = url
        self.position = 0
        self.byte_count, self.tail_start, self.tail = self._range('-65400')
        self.transferred = len(self.tail)
        self.start, self.block = 0, b''

    def _range(self, span):
        request = Request(self.url, headers={'Range': f'bytes={span}', 'Accept-Encoding': 'identity'})
        for attempt in range(4):
            try:
                return self._request(request)
            except OSError:
                if attempt == 3:
                    raise
                time.sleep(2 ** attempt)

    def _request(self, request):
        with urlopen(request, timeout=35) as response:
            found = re.fullmatch(r'bytes (\d+)-(\d+)/(\d+)', response.headers.get('Content-Range', ''))
            if response.status != 206 or not found:
                raise ValueError(f'Byte ranges not honored for {self.url}')
            start, stop, total = map(int, found.groups())
            length = stop - start + 1
            if length > 2_000_000:
                raise ValueError(f'Remote read exceeds local pilot cap: {length}')
            content = response.read(length + 1)
        if len(content) != length:
            raise ValueError('Incomplete archive range')
        return total, start, content

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=io.SEEK_SET):
        anchor = (0, self.position, self.byte_count)[whence]
        if anchor + offset < 0:
            raise OSError('Seek before start of archive')
        self.position = anchor + offset
        return self.position

    def read(self, size=-1):
        start = self.position
        end = self.byte_count if size < 0 else min(self.byte_count, start + size)
        if end <= start:
            return b''
        if start >= self.tail_start:
            result = self.tail[start - self.tail_start:end - self.tail_start]
        elif self.start <= start and end <= self.start + len(self.block):
            result = self.block[start - self.start:end - self.start]
        else:
            # Read a ZIP local header, name and compressed member in one request.
            stop = min(self.byte_count, max(end, start + getattr(self, 'prefetch', 0)))
            total, returned, block = self._range(f'{start}-{stop - 1}')
            if total != self.byte_count or returned != start or len(block) != stop - start:
                raise ValueError('Unexpected archive range')
            self.transferred += len(block)
            self.start, self.block = start, block
            result = block[:end-start]
        self.position = end
        return result


def acquire_speaker(speaker, root):
    url = f'{REPOSITORY}/resolve/{REVISION}/{speaker}.zip'
    source = RangeFile(url)
    with zipfile.ZipFile(source) as archive:
        paths = {str(PurePosixPath(name)): name for name in archive.namelist()}
        annotations = [PurePosixPath(entry) for entry in sorted(paths)
                       if PurePosixPath(entry).parent.name == 'annotation' and entry.endswith('.TextGrid')]
        cases = []
        selected = annotations[:3]
        if speaker in HOLDOUT:
            selected = [item for item in annotations if item.stem not in PILOT_PROMPTS][:6]
            if len(selected) != 6:
                raise ValueError(f'Incomplete manual annotation set for {speaker}')
        for annotation in selected:
            stem = annotation.stem
            if not re.fullmatch(r'arctic_[a-z]\d{4}', stem):
                raise ValueError(f'Unexpected L2-ARCTIC sample name: {stem}')
            key = f'{speaker}_{stem}'
            file_names = {kind: str(annotation.parent.parent / dirname / (stem + extension))
                          for kind, dirname, extension in (('audio', 'wav', '.wav'),
                                                            ('text', 'transcript', '.txt'),
                                                            ('annotation', 'annotation', '.TextGrid'))}
            record = {'id': key, 'speaker': speaker, 'source_url': url}
            for kind, name in file_names.items():
                info = archive.getinfo(paths[name])
                source.prefetch = info.compress_size + 512
                suffix = PurePosixPath(name).suffix
                target = root / (key + suffix)
                if target.exists() and speaker in HOLDOUT:
                    data = target.read_bytes()
                    if len(data) != info.file_size or zipfile.crc32(data) != info.CRC:
                        raise ValueError(f'Local member differs from pinned ZIP: {target}')
                else:
                    data = archive.read(info)
                if target.exists() and data != target.read_bytes():
                    raise ValueError(f'{target} does not match its archived source')
                if not target.exists():
                    target.write_bytes(data)
                record[kind + '_path'] = target.name
                record[kind + '_sha256'] = sha256(data).hexdigest()
            cases.append(record)
        print(speaker, len(cases), source.transferred, flush=True)
        return cases, source.transferred


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--holdout', action='store_true')
    args = parser.parse_args(argv)
    speakers = HOLDOUT if args.holdout else SPEAKERS
    args.output = args.output or (HOLDOUT_ROOT if args.holdout else ROOT)
    if args.holdout and args.output.resolve() == ROOT.resolve():
        parser.error('Use a separate directory for the speaker holdout')
    args.output.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=6) as pool:
        outputs = list(pool.map(partial(acquire_speaker, root=args.output), speakers))
    receipt = {'revision': REVISION, 'license': 'CC-BY-NC-4.0', 'source': REPOSITORY,
               'selection': ('first 6 sorted manual annotations excluding pilot prompts per new speaker'
                             if args.holdout else 'first 3 sorted manual annotations per predefined L1 speaker'),
               'bytes_transferred': sum(total for _, total in outputs),
               'cases': [item for cases, _ in outputs for item in cases]}
    temp = args.output / 'manifest.json.tmp'
    temp.write_text(json.dumps(receipt, indent=2) + '\n', encoding='utf-8')
    temp.replace(args.output / 'manifest.json')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
