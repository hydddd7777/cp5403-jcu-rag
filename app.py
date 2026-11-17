"""Run with: streamlit run app.py"""
import streamlit as st
from src.rag import Application
st.set_page_config(page_title='JCU Assignment Extension and Submission Assistant',page_icon='📚',layout='wide')
st.title('JCU Assignment Extension and Submission Assistant')
st.write('Ask about assignment extensions, supporting evidence, submission guidance and late penalties. Inspect the official source passages with every retrieved answer.')
st.caption('CP5403 research prototype · English questions · Not an official JCU service · Check current source pages before acting')
with st.expander('How this works'):
    st.write('1. Your question is matched to relevant text passages. 2. The local language model reads those passages. 3. The answer and source evidence appear below.')
    st.write('Basic RAG is the main application. Reranking is an optional experiment that sorts candidate passages again before the model reads them. Direct LLM is the comparison without retrieved documents.')

@st.cache_resource
def load_app(): return Application()

variant=st.selectbox('Method',['rag','rerank','baseline'],format_func=lambda v:{'rerank':'RAG with reranking (optional improvement)','rag':'Basic RAG (start here)','baseline':'Direct LLM (comparison)'}[v])
st.caption('Examples: How long is a JCU short term extension? · What evidence is required? · What is the daily late penalty for a graded assessment?')
question=st.text_input('Your question',placeholder='How long is a short term extension?')
if st.button('Find answer',type='primary') and question.strip():
    with st.spinner('Loading local models and checking evidence…'):
        try: result=load_app().ask(question,variant)
        except Exception as exc:
            st.error(f'Local model unavailable: {exc}. Follow README setup instructions. No substitute answer was generated.')
            st.stop()
    st.subheader('Answer')
    st.write(result['answer'])
    st.caption(f'Response: {result["seconds"]:.2f} seconds · {variant}')
    for i,c in enumerate(result['chunks'],1):
        with st.expander(f'[{i}] {c["title"]}'):
            st.write(c['text'])
            st.markdown(f'[Open official source]({c["url"]})')
            st.caption(f'Chunk {c["id"]}; cosine {c["cosine"]:.3f}')
    st.download_button('Download answer and evidence',__import__('json').dumps(result,indent=2),'answer.json','application/json')
