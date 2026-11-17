from src.rag import Application

class RetrievalStub:
    def __init__(self,score):self.score=score
    def retrieve(self,question,rerank=False):
        return [dict(id='doc:0',text='Evidence',title='Document',url='https://www.jcu.edu.au/')],dict(max_cosine=self.score)
class GeneratorStub:
    def __init__(self):self.calls=[]
    def answer(self,question,chunks):
        self.calls.append((question,chunks));return 'Answer [1] [9]'
def app(score):
    result=Application.__new__(Application)
    result.retriever=RetrievalStub(score);result.generator=GeneratorStub();return result

def test_gate_does_not_generate_an_unsupported_answer():
    a=app(.1);result=a.ask('Unknown','rag')
    assert result['gated'] and not a.generator.calls
    assert 'not have enough evidence' in result['answer']

def test_baseline_receives_no_evidence():
    a=app(.9);result=a.ask('Question','baseline')
    assert a.generator.calls==[('Question',None)]
    assert result['chunks']==[] and result['invalid_citations']==[1,9]

def test_citations_map_only_to_supplied_evidence():
    result=app(.9).ask('Question','rerank')
    assert result['cited_chunks']==['doc:0']
    assert result['invalid_citations']==[9]

