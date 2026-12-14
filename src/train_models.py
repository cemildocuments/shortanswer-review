"""Frozen lexical/semantic graders and strictly question-held-out predictions.

Hyperparameters are selected using source training questions only. Four outer
folds generate calibration predictions, each with a nested three-fold tuning
loop. Final test predictions use a classifier fit on all source train records.
"""
from pathlib import Path
import argparse, hashlib, json, os, platform, re, time
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ.setdefault(key,'6')
os.environ.setdefault('TOKENIZERS_PARALLELISM','false')
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold
from sklearn.metrics import log_loss,accuracy_score,roc_auc_score
from threadpoolctl import threadpool_limits

CS=[0.01,0.1,1.0]

def lexical_stats(d):
    out=[]
    for _,row in d.iterrows():
        s=set(re.findall(r'\w+',row.student_answer.lower())); refs=json.loads(row.reference_answers)
        r=set(re.findall(r'\w+',' '.join(refs).lower())); q=set(re.findall(r'\w+',row.question.lower()))
        sn=len(s);rn=len(r); overlap=len(s&r)
        out.append([overlap/max(sn,1),overlap/max(rn,1),overlap/max(len(s|r),1),
            np.log1p(sn),np.log1p(rn),sn/max(rn,1), len(s&q)/max(sn,1),
            float(bool(s&{'no','not','never','nothing','none'})),float(bool(r&{'no','not','never','nothing','none'}))])
    return np.asarray(out,dtype=np.float64)

def lexical_fit(train):
    vect=TfidfVectorizer(ngram_range=(1,2),max_features=15000,min_df=2,sublinear_tf=True)
    refs=train.reference_answers.apply(lambda s:' '.join(json.loads(s)))
    vect.fit(pd.concat([train.student_answer,refs],ignore_index=True))
    return vect

def lexical_transform(d,vect):
    s=vect.transform(d.student_answer); r=vect.transform(d.reference_answers.apply(lambda x:' '.join(json.loads(x))))
    delta=s-r;delta.data=np.abs(delta.data)
    stats=lexical_stats(d);cos=np.asarray(s.multiply(r).sum(axis=1))
    return sp.hstack([s,delta,s.multiply(r),sp.csr_matrix(np.hstack([stats,cos]))],format='csr')

def get_semantic_features(d,cache,model_path,device):
    import torch
    from sentence_transformers import SentenceTransformer
    torch.set_num_threads(6)
    texts=sorted(set(d.student_answer)|set(x for refs in d.reference_answers for x in json.loads(refs)))
    digest=hashlib.sha256('\n'.join(texts).encode()).hexdigest()
    file=cache/'embeddings.npz'; cache.mkdir(parents=True,exist_ok=True)
    if file.exists():
        old=np.load(file,allow_pickle=False)
        if str(old['digest'])!=digest: raise ValueError('Embedding cache does not match dataset')
        em=old['embeddings']
    else:
        encoder=SentenceTransformer(model_path,device=device,revision=None if Path(model_path).exists() else '44eb4044493a3c34bc6d7faae1a71ec76665ebc6')
        em=encoder.encode(texts,batch_size=64,normalize_embeddings=True,show_progress_bar=True,convert_to_numpy=True)
        np.savez_compressed(file,embeddings=em,digest=np.array(digest))
    ix={s:i for i,s in enumerate(texts)}; feats=[]
    for _,row in d.iterrows():
        s=em[ix[row.student_answer]]; refs=json.loads(row.reference_answers)
        if not refs: raise ValueError('Missing reference answer')
        rr=np.asarray([em[ix[r]] for r in refs]); sims=rr@s; r=rr[np.argmax(sims)]
        feats.append(np.r_[np.abs(s-r),s*r,np.max(sims)])
    x=np.hstack([np.asarray(feats),lexical_stats(d)])
    return x,{'name':'sentence-transformers/all-MiniLM-L6-v2','revision':Path(model_path).name if Path(model_path).exists() else '44eb4044493a3c34bc6d7faae1a71ec76665ebc6',
              'embedding_dimension':int(em.shape[1]),'feature_dimension':int(x.shape[1]),'unique_embedded_texts':len(texts),'text_digest':digest,'device':device}

def make_features(model,train,test,semantic):
    if model=='lexical':
        vect=lexical_fit(train);return lexical_transform(train,vect),lexical_transform(test,vect)
    return semantic[train.index],semantic[test.index]

def fit_predict(x,y,xt,c):
    sc=StandardScaler(with_mean=not sp.issparse(x)); x=sc.fit_transform(x);xt=sc.transform(xt)
    clf=LogisticRegression(C=c,max_iter=2000,solver='liblinear',random_state=2407)
    clf.fit(x,y);return clf.predict_proba(xt)[:,1]

def select_c(model,d,semantic):
    losses={c:[] for c in CS}
    folds=GroupKFold(n_splits=min(3,d.question_id.nunique()))
    for tr,va in folds.split(d,groups=d.question_id):
        a,b=d.iloc[tr],d.iloc[va];x,xt=make_features(model,a,b,semantic)
        for c in CS: losses[c].append(log_loss(b.y,fit_predict(x,a.y,xt,c),labels=[0,1]))
    means={str(c):float(np.mean(v)) for c,v in losses.items()}
    best=min(CS,key=lambda c:(means[str(c)],c))
    return best,means

def prediction_frame(d,p,model,fold):
    cols=['record_id','corpus','split','question_id','answer_id','original_label','y','content_hash']
    out=d[cols].copy();out['model']=model;out['p_correct']=p;out['pred']=(p>=0.5).astype(int);out['fold']=fold
    return out

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--data',type=Path,default=Path('data'));ap.add_argument('--cache',type=Path,default=Path('cache'))
    ap.add_argument('--encoder',default='sentence-transformers/all-MiniLM-L6-v2');ap.add_argument('--device',default='cpu')
    ap.add_argument('--models',nargs='+',default=['lexical','semantic']);a=ap.parse_args()
    start=time.time(); d=pd.read_csv(a.data/'records.csv',keep_default_na=False)
    d['y']=d.y.astype(int);sem=None;meta={}
    if 'semantic' in a.models:sem,meta=get_semantic_features(d,a.cache,a.encoder,a.device)
    pred=[];cal=[];logs=[]
    with threadpool_limits(limits=6):
      for corpus,dd in d.groupby('corpus',sort=True):
        train=dd[dd.split=='train'];test=dd[dd.split!='train']
        for model in a.models:
          for fold,(tr,va) in enumerate(GroupKFold(n_splits=4).split(train,groups=train.question_id)):
            aa,bb=train.iloc[tr],train.iloc[va];c,loss=select_c(model,aa,sem)
            x,xt=make_features(model,aa,bb,sem);p=fit_predict(x,aa.y,xt,c)
            cal.append(prediction_frame(bb,p,model,fold));logs.append(dict(corpus=corpus,model=model,fold=fold,C=c,validation_logloss=loss,train_questions=aa.question_id.nunique(),holdout_questions=bb.question_id.nunique()))
            print(corpus,model,'outer',fold,'C',c,'accuracy',accuracy_score(bb.y,p>=.5),flush=True)
          c,loss=select_c(model,train,sem);x,xt=make_features(model,train,test,sem);p=fit_predict(x,train.y,xt,c)
          pred.append(prediction_frame(test,p,model,-1));logs.append(dict(corpus=corpus,model=model,fold='final',C=c,validation_logloss=loss,train_questions=train.question_id.nunique()))
          pd.concat(pred).to_csv(a.data/'predictions.csv',index=False,float_format='%.12g')
          pd.concat(cal).to_csv(a.data/'calibration_predictions.csv',index=False,float_format='%.12g')
          print(corpus,model,'complete',flush=True)
    pp=pd.concat(pred);mm=[]
    for keys,frame in pp.groupby(['corpus','split','model']):
        mm.append(dict(zip(['corpus','split','model'],keys),n=len(frame),accuracy=accuracy_score(frame.y,frame.pred),auc=roc_auc_score(frame.y,frame.p_correct),log_loss=log_loss(frame.y,frame.p_correct)))
    pd.DataFrame(mm).to_csv(a.data/'classifier_metrics.csv',index=False)
    manifest={'seed':2407,'outer_folds':4,'inner_folds':3,'C_grid':CS,'selection_metric':'mean held-question fold log loss','training':logs,'encoder':meta,'elapsed_seconds':time.time()-start,
       'software':{k:__import__(k).__version__ for k in ['numpy','pandas','scipy','sklearn','torch','sentence_transformers']},'cpu_threads':6,
       'interpretation':'Reference-label classification; no causal learning-effect or independent human-rater equivalence claim.'}
    (a.data/'model_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(pd.DataFrame(mm).to_string(index=False),flush=True)
if __name__=='__main__':main()
