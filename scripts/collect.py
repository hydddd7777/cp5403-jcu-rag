"""Download a fixed allowlist of public JCU pages; save auditable snapshots."""
from pathlib import Path
import hashlib, json, re, datetime
import requests
from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parents[1]
SOURCES = [
 ('special_consideration', 'https://www.jcu.edu.au/students/assessment-and-results/special-consideration'),
 ('special_procedure', 'https://www.jcu.edu.au/policy/academic-governance/student-experience/special-consideration-procedure'),
 ('assessment_procedure', 'https://www.jcu.edu.au/policy/academic-governance/learning-and-teaching/learning-outcomes-and-assessment-procedure'),
 ('submission_advice', 'https://www.jcu.edu.au/learn/guides/assessment-advice'),
]

def select_scope(sid,text):
    """Explicit, auditable assignment-related excerpts from each source."""
    if sid=='special_consideration':
        return text.split('This option is only available to you',1)[0].strip()
    if sid=='special_procedure':
        return text.split('\n3\nReschedule',1)[0].strip()
    if sid=='assessment_procedure':
        return text[text.index('3.12.2 '):text.index('3.13 ')].strip()
    return text.strip()

def collect():
    records=[]
    for sid, url in SOURCES:
        response=requests.get(url, timeout=60, headers={'User-Agent':'CP5403 educational research corpus/1.0'})
        response.raise_for_status()
        soup=BeautifulSoup(response.content,'html.parser')
        title=soup.find('h1').get_text(' ',strip=True)
        main=soup.find('main') or soup.find(attrs={'role':'main'})
        if main is None: raise RuntimeError(f'No main content: {url}')
        for tag in main.select('script,style,nav,header,footer,form,button'):
            tag.decompose()
        text=main.get_text('\n',strip=True)
        if sid=='special_consideration':
            text=text[text.index('This page provides information'):]
        elif sid=='submission_advice':
            text=text[text.index('JCU adopts an'):]
        else:
            text=text.split('Print Friendly\n',1)[1]
        text=re.split(r'\nAdministration\n',text)[0]
        text=re.sub(r'\n{3,}','\n\n',text)
        text=select_scope(sid,text)
        (ROOT/'data/raw'/f'{sid}.html').write_bytes(response.content)
        (ROOT/'data/processed'/f'{sid}.txt').write_text(text)
        records.append(dict(id=sid,title=title,url=url,final_url=response.url,
           retrieved_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
           scope='assignment extensions, evidence, submission and late penalties',
           sha256=hashlib.sha256(response.content).hexdigest(),
           text_sha256=hashlib.sha256(text.encode()).hexdigest(),words=len(text.split())))
        print(sid,len(text.split()),flush=True)
    (ROOT/'data/sources.json').write_text(json.dumps(records,indent=2))

if __name__=='__main__': collect()
