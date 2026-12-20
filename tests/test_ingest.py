from pathlib import Path

import pytest

from app.knowledge import ingest as kb

FIXTURE = (Path(__file__).parent / 'fixtures' / 'returns_policy_excerpt.md').read_text()
RETURNS_PDF = 'BareONN Returns, Refunds & Hygiene Policy.pdf'
PROFILE_MD = ('COMPANY PROFILE & KNOWLEDGE BASE OVERVIEW • DOC 00 \n\n# BareONN \n\n'
              '## 1. About BareONN \n\nBareONN is a men’s self-care company based in Mumbai. \n')


def test_clean_strips_parser_messages_footers_and_page_numbers():
    text = kb.clean(FIXTURE)
    for noise in ('Document parser messages', 'RapidOCR', 'Tesseract', 'Page 1 of 5',
                  'BareONN — Returns, Refunds & Hygiene Policy (Doc 02)'):
        assert noise not in text
    assert '\n\n\n' not in text
    assert '## 3. Non-Returnable Items & Mandatory Exceptions' in text
    assert '- Products returned after the 7-day return window has closed.' in text


def test_doc_meta_reads_code_topic_and_version():
    meta = kb.doc_meta(kb.clean(FIXTURE), Path('data/docs/policies') / RETURNS_PDF)
    assert meta == {'slug': 'bareonn-returns-refunds-hygiene-policy',
                    'title': 'BareONN Returns, Refunds & Hygiene Policy', 'doc_code': 'POL-RET-02',
                    'doc_type': 'policies', 'topic': 'returns', 'version': '1.0',
                    'effective_date': 'November 1, 2026'}


def test_doc_meta_without_a_policy_code():
    meta = kb.doc_meta(PROFILE_MD, Path('data/docs/faq/BareONN Company Profile.pdf'))
    assert (meta['doc_code'], meta['doc_type'], meta['topic']) == (None, 'faq', 'company')


def test_chunks_carry_title_and_section():
    chunks = kb.chunk(kb.clean(FIXTURE), 'Returns Policy')
    sections = list(dict.fromkeys(c['section'] for c in chunks))
    assert sections == ['Introduction',
                        '1. Overview & Personal Care Hygiene Standard',
                        '2. Standard Returns (Unopened & Sealed Products)',
                        '2. Standard Returns (Unopened & Sealed Products) › Reverse Pickup & Handling Fee for Voluntary Returns',
                        '3. Non-Returnable Items & Mandatory Exceptions',
                        '3. Non-Returnable Items & Mandatory Exceptions › Zero-Cost Exceptions (Defective, Wrong, or Near-Expiry Items)']
    for c in chunks:
        assert c['text'].startswith(f"Returns Policy — {c['section']}\n\n")
        assert not c['text'].splitlines()[2].startswith('##')


def test_a_table_is_never_split_across_chunks():
    chunks = kb.chunk(kb.clean(FIXTURE), 'Returns Policy')
    with_table = [c for c in chunks if '|Issue Category|' in c['text']]
    assert len(with_table) == 1
    assert '|Manufacturing /<br>Formula Defect|' in with_table[0]['text']


def test_a_table_longer_than_the_limit_stays_whole():
    rows = '\n'.join(f'|Row {i}|{"x" * 60}|' for i in range(60))
    md = f'## Big table\n\n|Name|Value|\n|---|---|\n{rows}\n'
    chunks = kb.chunk(md, 'Doc')
    assert len(chunks) == 1 and chunks[0]['text'].count('|Row ') == 60


def test_long_prose_is_split_with_overlap():
    paragraphs = [f'Paragraph {i} ' + ' '.join(f'word{i}x{j}' for j in range(40)) for i in range(10)]
    chunks = kb.chunk('## Long section\n\n' + '\n\n'.join(paragraphs) + '\n', 'Doc')
    assert len(chunks) > 1
    for previous, current in zip(chunks, chunks[1:]):
        last_words = previous['text'].split()[-5:]
        assert ' '.join(last_words) in current['text']
    for c in chunks:
        assert len(c['text']) <= kb.MAX_CHARS + kb.OVERLAP_CHARS + 400


def test_parse_pdf_reads_text_without_ocr(tmp_path):
    import pymupdf
    pdf = tmp_path / 'Sample.pdf'
    doc = pymupdf.open()
    doc.new_page().insert_text((72, 72), 'Standard returns are accepted within 7 calendar days.')
    doc.save(pdf)
    assert 'within 7 calendar days' in kb.parse_pdf(pdf)


# Full ingestion runs against the test database, the fake index and fake embeddings.

@pytest.fixture
def docs(tmp_path, monkeypatch):
    """A docs folder whose PDFs 'parse' to fixture Markdown, so tests don't depend on PDF layout."""
    texts = {RETURNS_PDF: FIXTURE, 'BareONN Company Profile.pdf': PROFILE_MD}
    (tmp_path / 'policies').mkdir()
    (tmp_path / 'faq').mkdir()
    (tmp_path / 'policies' / RETURNS_PDF).write_bytes(b'returns v1')
    (tmp_path / 'faq' / 'BareONN Company Profile.pdf').write_bytes(b'profile v1')
    monkeypatch.setattr(kb, 'parse_pdf', lambda path: texts[Path(path).name])
    return type('Docs', (), {'root': tmp_path, 'texts': texts})


def test_ingest_stores_chunks_with_stable_ids_and_metadata(db, fakes, docs):
    results = kb.ingest(docs.root)
    assert [r['status'] for r in results] == ['ingested', 'ingested']
    ids = fakes.index.ids('kb-v1')
    slug = 'bareonn-returns-refunds-hygiene-policy'
    returns_ids = [i for i in ids if i.startswith(slug + '#')]
    assert returns_ids == [f'{slug}#{n:04d}' for n in range(len(returns_ids))]
    meta = fakes.index.metadata('kb-v1', f'{slug}#0002')
    assert meta['topic'] == 'returns' and meta['doc_code'] == 'POL-RET-02' and meta['doc_type'] == 'policies'
    assert meta['section'].startswith('2. Standard Returns') and meta['text'].startswith(meta['title'])
    assert 'doc_code' not in fakes.index.metadata('kb-v1', 'bareonn-company-profile#0000')
    assert {c['task_type'] for c in fakes.gemini.calls} == {'RETRIEVAL_DOCUMENT'}
    assert len(fakes.gemini.calls) == 2  # one batch per document

    from app.db import get_document
    row = get_document(slug)
    assert row['chunk_count'] == len(returns_ids) and row['doc_code'] == 'POL-RET-02'


def test_second_run_skips_unchanged_files(db, fakes, docs):
    kb.ingest(docs.root)
    calls = len(fakes.gemini.calls)
    results = kb.ingest(docs.root)
    assert [r['status'] for r in results] == ['skipped', 'skipped']
    assert len(fakes.gemini.calls) == calls


def test_force_reingests_unchanged_files(db, fakes, docs):
    kb.ingest(docs.root)
    assert [r['status'] for r in kb.ingest(docs.root, force=True)] == ['ingested', 'ingested']


def test_changed_file_replaces_its_chunks_and_removes_leftovers(db, fakes, docs):
    kb.ingest(docs.root)
    slug = 'bareonn-returns-refunds-hygiene-policy'
    before = [i for i in fakes.index.ids('kb-v1') if i.startswith(slug)]
    profile_before = [i for i in fakes.index.ids('kb-v1') if i.startswith('bareonn-company-profile')]

    docs.texts[RETURNS_PDF] = ('# Returns, Refunds & Hygiene Policy\n\n## 2. Standard Returns\n\n'
                               'Returns are accepted within 10 calendar days.\n')
    (docs.root / 'policies' / RETURNS_PDF).write_bytes(b'returns v2')
    results = {r['slug']: r for r in kb.ingest(docs.root)}

    after = [i for i in fakes.index.ids('kb-v1') if i.startswith(slug)]
    assert results[slug]['status'] == 'ingested' and results[slug]['removed'] == len(before) - len(after)
    assert len(after) < len(before)
    assert 'within 10 calendar days' in fakes.index.metadata('kb-v1', after[-1])['text']
    assert [i for i in fakes.index.ids('kb-v1') if i.startswith('bareonn-company-profile')] == profile_before
    assert results['bareonn-company-profile']['status'] == 'skipped'


def test_cli_reports_each_file(db, fakes, docs, capsys):
    assert kb.main([str(docs.root)]) == 0
    out = capsys.readouterr().out
    assert 'ingested' in out and 'bareonn-returns-refunds-hygiene-policy' in out


def test_cli_fails_when_no_pdfs_are_found(db, fakes, tmp_path, capsys):
    assert kb.main([str(tmp_path)]) == 1
    assert 'No PDF files' in capsys.readouterr().err
