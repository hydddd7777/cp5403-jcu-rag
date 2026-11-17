from src.rag import chunk_words,make_chunks
import pytest

def test_overlap_and_complete_coverage():
    chunks=list(chunk_words(' '.join(map(str,range(231))),100,20))
    assert [(a,b) for a,b,_ in chunks]==[(0,100),(80,180),(160,231)]
    assert set(' '.join(c[2] for c in chunks).split())==set(map(str,range(231)))

def test_invalid_overlap():
    with pytest.raises(ValueError): list(chunk_words('a b',10,10))

def test_provenance():
    chunks=make_chunks()
    assert len({c['id'] for c in chunks})==len(chunks)
    assert all(c['url'].startswith('https://www.jcu.edu.au/') for c in chunks)
    assert all(0<c['word_end']-c['word_start']<=100 for c in chunks)

def test_no_empty_chunk():
    assert list(chunk_words(''))==[]
