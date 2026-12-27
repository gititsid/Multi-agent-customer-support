"""Ingest the BareONN PDFs into the Pinecone knowledge base (namespace settings.kb_namespace).

    uv run python -m app.knowledge.ingest data/docs [--force]

Each PDF is converted to Markdown with pymupdf4llm, cleaned, split on ## and ### headings and
stored as chunks with IDs '{slug}#0000', '{slug}#0001', ... The slug and title come from the file
name. A file whose sha256 matches the `documents` table is skipped. A changed file overwrites
its chunks and deletes any chunk IDs left over from the previous version. Renaming or deleting
a PDF leaves its old chunks in Pinecone; remove those by hand.
"""
import argparse
import hashlib
import re
import sys
from pathlib import Path

from app import db
from app.config import settings
from app.services import embeddings, vectorstore

MAX_CHARS = 1500      # target chunk body size
MIN_CHARS = 400       # never emit a chunk smaller than this just to respect MAX_CHARS
OVERLAP_CHARS = 200   # prose carried into the next chunk of the same section
UPSERT_BATCH = 100

# File-name phrase -> topic, stored as chunk metadata. Retrieval searches every topic; it does not filter on this.
TOPICS = (
    ('product usage', 'product'),
    ('bundles', 'payment'),
    ('returns', 'returns'),
    ('shipping', 'shipping'),
    ('cancellation', 'cancellation'),
    ('verification', 'verification'),
    ('company profile', 'company'),
)

_NOISE = re.compile(r'^(=== Document parser messages ===|Warning: RapidOCR is missing.*|'
                    r'Using Tesseract for OCR processing\.?)$')
_FOOTER = re.compile(r'^BareONN — .* \(Doc \d+\)$')
_PAGE = re.compile(r'^Page \d+ of \d+$')
_HEADING = re.compile(r'^(#{2,3}) (.+)$')


def parse_pdf(path):
    import pymupdf4llm
    # Text PDFs: no OCR (so no Tesseract dependency). The layout engine drops page footers.
    return pymupdf4llm.to_markdown(str(path), use_ocr=False, footer=False)


def clean(md):
    """Remove parser messages, page footers and page numbers; trim trailing spaces and blank runs."""
    lines = [line.rstrip() for line in md.splitlines()]
    kept = [line for line in lines if not (_NOISE.match(line) or _FOOTER.match(line) or _PAGE.match(line))]
    return re.sub(r'\n{3,}', '\n\n', '\n'.join(kept)).strip() + '\n'


def slugify(name):
    return re.sub(r'[^a-z0-9]+', '-', name.lower()).strip('-')


def doc_meta(md, path):
    path = Path(path)
    code = re.search(r'\((POL-[A-Z]+-\d+)\)', md)
    version = re.search(r'Version:\s*([\d.]+)', md)
    effective = re.search(r'Effective Date:\s*([A-Z][a-z]+ \d{1,2}, \d{4})', md)
    name = path.stem.lower()
    return {'slug': slugify(path.stem), 'title': path.stem,
            'doc_code': code.group(1) if code else None,
            'doc_type': path.parent.name,
            'topic': next((topic for phrase, topic in TOPICS if phrase in name), 'general'),
            'version': version.group(1) if version else None,
            'effective_date': effective.group(1) if effective else None}


def _sections(md):
    """Yield (label, body lines) for the text before the first ## and for every ## / ### section."""
    label, parent, body = 'Introduction', None, []
    for line in md.splitlines():
        heading = _HEADING.match(line)
        if not heading:
            body.append(line)
            continue
        yield label, body
        text = heading.group(2).strip()
        if len(heading.group(1)) == 2:
            parent = label = text
        else:
            label = f'{parent} › {text}' if parent else text
        body = []
    yield label, body


def _blocks(lines):
    """Paragraphs separated by blank lines. Markdown tables contain no blank lines, so a table is one block."""
    blocks, current = [], []
    for line in lines + ['']:
        if line.strip():
            current.append(line)
        elif current:
            blocks.append('\n'.join(current))
            current = []
    return blocks


def _overlap(block):
    if block.startswith('|'):
        return []
    if len(block) <= OVERLAP_CHARS:
        return [block]
    tail = block[-OVERLAP_CHARS:]
    return [tail[tail.find(' ') + 1:]] if ' ' in tail else [tail]


def _windows(blocks):
    """Pack whole blocks into windows of about MAX_CHARS, carrying a little prose into the next window.

    A split only happens when both sides would hold at least MIN_CHARS, so a short trailing
    paragraph (e.g. a table caption) stays with the table instead of becoming its own chunk.
    """
    windows, current, size = [], [], 0
    remaining = sum(len(b) for b in blocks)
    for block in blocks:
        if current and size + len(block) > MAX_CHARS and size >= MIN_CHARS and remaining >= MIN_CHARS:
            windows.append(current)
            current = _overlap(current[-1])
            size = sum(len(b) for b in current)
        current.append(block)
        size += len(block)
        remaining -= len(block)
    if current:
        windows.append(current)
    return windows


def chunk(md, title):
    """Split cleaned Markdown into chunks prefixed with the document title and section label."""
    chunks = []
    for section, lines in _sections(md):
        for window in _windows(_blocks(lines)):
            chunks.append({'section': section, 'text': f'{title} — {section}\n\n' + '\n\n'.join(window)})
    return chunks


def ingest(root='data/docs', namespace=None, force=False):
    namespace = namespace or settings.kb_namespace
    idx = vectorstore.index()
    results = []
    for path in sorted(Path(root).rglob('*.pdf')):
        file_hash = hashlib.sha256(path.read_bytes()).hexdigest()
        slug = slugify(path.stem)
        existing = db.get_document(slug)
        if existing and existing['file_hash'] == file_hash and not force:
            results.append({'file': str(path), 'slug': slug, 'status': 'skipped', 'chunks': existing['chunk_count']})
            continue

        md = clean(parse_pdf(path))
        meta = doc_meta(md, path)
        chunks = chunk(md, meta['title'])
        if not chunks:
            raise ValueError(f'No text extracted from {path}')
        ids = [f'{slug}#{n:04d}' for n in range(len(chunks))]
        vectors = embeddings.embed_batch([c['text'] for c in chunks], 'RETRIEVAL_DOCUMENT')
        # Pinecone rejects null metadata values, so missing fields (e.g. doc_code) are left out.
        base = {k: meta[k] for k in ('title', 'doc_code', 'doc_type', 'topic') if meta[k] is not None}
        records = [{'id': vid, 'values': vec, 'metadata': {'doc_slug': slug, **base, 'section': c['section'], 'text': c['text']}}
                   for vid, vec, c in zip(ids, vectors, chunks)]
        for start in range(0, len(records), UPSERT_BATCH):
            idx.upsert(vectors=records[start:start + UPSERT_BATCH], namespace=namespace)

        current = set(ids)
        stale = [vid for page in idx.list(prefix=f'{slug}#', namespace=namespace) for vid in page if vid not in current]
        for start in range(0, len(stale), 1000):
            idx.delete(ids=stale[start:start + 1000], namespace=namespace)
        # Record the hash last, so an interrupted run re-ingests this file next time.
        db.upsert_document({**meta, 'file_hash': file_hash, 'chunk_count': len(chunks)})
        results.append({'file': str(path), 'slug': slug, 'status': 'ingested', 'chunks': len(chunks), 'removed': len(stale)})
    return results


def main(argv=None):
    parser = argparse.ArgumentParser(description='Ingest BareONN PDFs into the Pinecone knowledge base.')
    parser.add_argument('root', nargs='?', default='data/docs', help='folder searched recursively for *.pdf')
    parser.add_argument('--force', action='store_true', help='re-embed files even when they have not changed')
    args = parser.parse_args(argv)
    if not any(Path(args.root).rglob('*.pdf')):
        print(f'No PDF files found under {args.root}', file=sys.stderr)
        return 1
    db.migrate()
    for r in ingest(args.root, force=args.force):
        removed = f", {r['removed']} old chunks deleted" if r.get('removed') else ''
        print(f"{r['status']:>8}  {r['slug']}  ({r['chunks']} chunks{removed})")
    print(f'Namespace: {settings.kb_namespace} in index {settings.pinecone_index}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
