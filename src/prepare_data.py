"""Parse the original SemEval 2013 Task 7 XML release without relabeling outcomes.

Usage: python src/prepare_data.py --archive ../research/data/semeval-5way.zip
The code accepts ZIP archives that wrap the release in further directories.
"""
from pathlib import Path
import argparse, collections, hashlib, io, json, re, zipfile
import xml.etree.ElementTree as ET
import pandas as pd

def norm(s):
    return re.sub(r'\s+', ' ', s or '').strip()

def text_of(node):
    return norm(' '.join(node.itertext())) if node is not None else ''

def nested_files(buf, prefix=''):
    with zipfile.ZipFile(buf) as z:
        for name in sorted(z.namelist()):
            if name.endswith('/') or '__MACOSX' in name: continue
            if name.lower().endswith('.xml'):
                yield prefix+name, z.read(name)
            elif name.lower().endswith('.zip'):
                yield from nested_files(io.BytesIO(z.read(name)), prefix+name+'/')

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--archive',type=Path, required=True)
    ap.add_argument('--out',type=Path,default=Path('data')); a=ap.parse_args(); a.out.mkdir(parents=True,exist_ok=True)
    rows=[]; skipped=[]
    for name, raw in nested_files(a.archive):
        low=name.lower()
        # Core provides the canonical plain-text answers. Extra repeats records
        # with linguistic annotations; reliability contains independent rater files.
        if '/core/' not in low: continue
        if '5way' not in low and '5-way' not in low and '3way' in low: continue
        try: q=ET.fromstring(raw)
        except ET.ParseError:
            skipped.append(name); continue
        if q.tag!='question':
            skipped.append(name); continue
        corpus='beetle' if 'beetle' in low else 'scientsbank' if ('scientsbank' in low or 'scients' in low) else None
        if not corpus: raise ValueError('Cannot infer corpus '+name)
        if 'unseen-answers' in low or 'unseen_answers' in low or '/ua/' in low: split='ua'
        elif 'unseen-questions' in low or 'unseen_questions' in low or '/uq/' in low: split='uq'
        elif 'unseen-domains' in low or 'unseen_domains' in low or '/ud/' in low: split='ud'
        elif 'train' in low: split='train'
        else: raise ValueError('Cannot infer split '+name)
        refs=[text_of(x) for x in q.findall('./referenceAnswers/referenceAnswer')]
        qid=q.get('id',Path(name).stem)
        for idx,ans in enumerate(q.findall('./studentAnswers/studentAnswer')):
            label=ans.get('accuracy') or ans.get('label')
            if label not in {'correct','partially_correct_incomplete','contradictory','irrelevant','non_domain','incorrect'}:
                raise ValueError(f'Unknown label {label!r} in {name}')
            sid=ans.get('id',str(idx)); answer=text_of(ans)
            rows.append(dict(record_id=f'{corpus}/{split}/{qid}/{sid}',corpus=corpus,split=split,question_id=qid,
                answer_id=sid,question=text_of(q.find('questionText')),reference_answers=json.dumps(refs,ensure_ascii=False),
                student_answer=answer,original_label=label,y=int(label=='correct'),source_file=name,
                domain=q.get('module',''),answer_attributes=json.dumps(ans.attrib,sort_keys=True)))
    df=pd.DataFrame(rows)
    if df.empty: raise ValueError('No parsed records')
    if df.record_id.duplicated().any():
        duplicates=df[df.record_id.duplicated(False)].sort_values('record_id')
        duplicates.to_csv(a.out/'duplicate_record_ids.csv',index=False)
        raise ValueError('Duplicate record identifiers; inspect source release layout before selecting version')
    # Exact answer/question overlap is disclosed rather than silently removed from the official split.
    df['content_hash']=[hashlib.sha256((q+'\0'+s).encode()).hexdigest() for q,s in zip(df.question,df.student_answer)]
    df.to_csv(a.out/'records.csv',index=False)
    counts=df.groupby(['corpus','split']).agg(responses=('y','size'),questions=('question_id','nunique'),correct=('y','sum')).reset_index()
    counts.to_csv(a.out/'dataset_counts.csv',index=False)
    duplicates=[]
    for corpus, d in df.groupby('corpus'):
        train_hash=set(d.loc[d.split=='train','content_hash'])
        for split,s in d.groupby('split'):
            duplicates.append(dict(corpus=corpus,split=split,within_split_exact_duplicates=int(s.content_hash.duplicated().sum()),
                train_overlap_responses=int(s.content_hash.isin(train_hash).sum()) if split!='train' else 0))
    pd.DataFrame(duplicates).to_csv(a.out/'duplicate_audit.csv',index=False)
    manifest={'source_url':'https://github.com/myrosia/semeval-2013-task7','archive_sha256':hashlib.sha256(a.archive.read_bytes()).hexdigest(),
       'record_count':len(df),'records_sha256':hashlib.sha256((a.out/'records.csv').read_bytes()).hexdigest(),
       'binary_mapping':'correct=1; all other original labels=0','skipped_xml':skipped,
       'student_identifier_caution':'answer_id is retained exactly; it is not asserted to identify a globally unique learner.',
       'data_license':'Creative Commons Attribution-ShareAlike 3.0 Unported',
       'source_commit':'5157c69f914e8c581045c03e98f96398d40a91b8',
       'selection':'Core XML files only; Extra annotation mirrors and reliability rater files are not benchmark records.'}
    (a.out/'data_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(counts.to_string(index=False)); print(json.dumps(manifest,indent=2))
if __name__=='__main__': main()
