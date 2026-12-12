"""Offline Stage-2 E0 text availability, frozen-image clinical CV, and prompt retrieval."""
from collections import Counter
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import struct
import warnings

import numpy as np


REVISION = '5c067a5e8e188a45161a06a07714253c2cba38d2'
WEIGHTS = Path('/data2/primus-baseline/weights/model.safetensors')
FOLD = Path('/home/root123/ddw/primus-baseline/experiments/fold0-data/Dataset220_KiTS2023/splits_final.json')
CLASSES = ('tumor', 'cyst', 'kidney', 'background')
TASKS = ('cyst', 'ccrcc', 'isup_high')
PROMPTS = (
    ('tumor', 'A CT scan showing a solid renal cell carcinoma mass.'),
    ('tumor', 'A solid tumor is present in the kidney.'),
    ('cyst', 'A CT scan showing a simple renal cyst.'),
    ('cyst', 'There is a fluid-filled cyst in the kidney.'),
    ('kidney', 'A CT scan showing normal renal parenchyma.'),
    ('kidney', 'Normal kidney tissue is visible.'),
    ('background', 'A CT scan showing nonrenal abdominal tissue such as liver or spleen.'),
    ('background', 'Background abdominal tissue outside the kidney is visible.'),
)


def _canonical_hash(value):
    return hashlib.sha256(json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def _text_header():
    with WEIGHTS.open('rb') as stream:
        header_bytes = struct.unpack('<Q',stream.read(8))[0]
        if header_bytes < 2 or header_bytes > 64 * 1024**2:
            raise ValueError('Invalid safetensors header length')
        header = json.loads(stream.read(header_bytes))
    tensors = {k:v for k,v in header.items() if k.startswith('text_encoder.')}
    layers = sorted({int(k.split('.')[4]) for k in tensors if k.startswith('text_encoder.backbone.encoder.layer.')})
    wanted = ('backbone.embeddings.word_embeddings.weight','backbone.embeddings.position_embeddings.weight',
              'backbone.embeddings.token_type_embeddings.weight','backbone.encoder.layer.0.intermediate.dense.weight',
              'pooler.attn.in_proj_weight','pooler.attn.out_proj.weight')
    return {'path':str(WEIGHTS),'file_bytes':WEIGHTS.stat().st_size,'checkpoint_tensor_count':len(header)-int('__metadata__' in header),
            'text_tensor_count':len(tensors),'backbone_tensor_count':sum(k.startswith('text_encoder.backbone.') for k in tensors),
            'pooler_tensor_count':sum(k.startswith('text_encoder.pooler.') for k in tensors),'dtype':sorted({d['dtype'] for d in tensors.values()}),
            'backbone_layers':layers,'shapes':{k:tensors['text_encoder.'+k]['shape'] for k in wanted if 'text_encoder.'+k in tensors},
            'tokenizer_metadata_present':any('tokeniz' in str(k).lower() for k in (header.get('__metadata__') or {}))}


def encode_prompts(device):
    """A missing official vocabulary is reported before any GPU or surrogate-text operation."""
    prompts = [{'index':i,'category':category,'text':text} for i,(category,text) in enumerate(PROMPTS)]
    likely = [WEIGHTS.parent,Path('/data2/hf_cache/hub'),Path.home()/'.cache/huggingface/hub',
              Path.home()/'ddw/models',Path.home()/'.cache/modelscope/hub']
    for name in ('HF_HOME','HF_HUB_CACHE','TRANSFORMERS_CACHE'):
        if os.environ.get(name):
            p = Path(os.environ[name]);likely.extend((p,p/'hub'))
    likely.extend(Path('/data2/primus-baseline/loop-v2')/s for s in ('cache/hf','stage1/cache/hf','stage2/cache/hf'))
    roots=list(dict.fromkeys(likely))
    candidates={}
    for base in roots:
        snapshot=base/'models--microsoft--colipri'/'snapshots'/REVISION
        if snapshot.is_dir():
            candidates[str(snapshot)]=sorted(str(p.relative_to(snapshot)) for p in snapshot.rglob('*') if p.is_file() and
                p.name in ('tokenizer.json','vocab.txt','tokenizer_config.json','special_tokens_map.json','text_encoder.py','config.json','pooling.py'))
    try:
        header=_text_header(); weight_error=None
    except (OSError,ValueError,struct.error) as exc:
        header=None;weight_error=f'{type(exc).__name__}: {exc}'
    status='official_text_tokenizer_unavailable'
    reason=('The official checkpoint contains learned text embeddings but no verified token-to-ID mapping. '
            'No original tokenizer, authenticated identical vocabulary for these prompts, or official text preprocessing and pooling configuration was found in the inspected offline caches.')
    if candidates:
        status='official_text_assets_require_provenance_verification'
        reason='A local snapshot directory exists. Its tokenizer identity, normalization, padding/attention masks and official text-pooling code have not been verified together.'
    if header is None:
        status='official_checkpoint_header_unavailable';reason=weight_error
    return None,{'status':'unavailable','reason_code':status,'reason':reason,'source':'microsoft/colipri',
                 'revision':REVISION,'requested_device':str(device),'classes':list(CLASSES),'prompts':prompts,
                 'prompt_sha256':_canonical_hash(prompts),'checkpoint':header,'checked_roots':[str(p) for p in roots],
                 'official_snapshot_candidates':candidates,'installed_packages':{n:importlib.util.find_spec(n) is not None for n in ('transformers','tokenizers','colipri')},
                 'attested_local_search':'A6000s project, project environment and data cache, system HF cache, user HF/module/ModelScope caches and user models directory were checked read-only.',
                 'tokenization':None,'special_tokens':None,'text_attention_mask':None,'text_pooling':None,
                 'text_forward_count':0,'replacement_embeddings_used':False}


def _array(value):
    if hasattr(value,'detach'):
        value=value.detach().float().cpu().numpy()
    return np.asarray(value)


def _label(value):
    if value is None or (isinstance(value,(float,np.floating)) and np.isnan(value)):
        return None
    if isinstance(value,(bool,int,float,np.integer,np.bool_,np.floating)) and value in (0,1):
        return int(value)
    raise ValueError(f'Unexpected clinical label {value!r}; expected a binary value or missing')


def _inputs(embeddings,records):
    x = _array(embeddings)
    if x.ndim!=2 or x.shape!=(len(records),768) or not np.issubdtype(x.dtype,np.number):
        raise ValueError(f'Expected one 768-dimensional pooled vector per record, got {x.shape}')
    cases={'train':set(),'val':set()}; seen=set()
    for r in records:
        split,category,case=r['split'],r['category'],r['case']
        if split not in cases or category not in CLASSES or not isinstance(case,str) or not case:
            raise ValueError(f'Unexpected split, category or patient ID in {r!r}')
        if split=='train' and category!='tumor':
            raise ValueError('Clinical probes require tumor-centered train crops')
        ident=(split,case,category)
        if ident in seen:raise ValueError(f'Duplicate center category for one patient: {ident}')
        seen.add(ident);cases[split].add(case)
    if cases['train'] & cases['val']:
        raise ValueError('Fold-0 train and validation patients overlap')
    expected={'train':391,'val':98};registry=False
    if FOLD.is_file():
        manifest=json.loads(FOLD.read_text())[0]
        for split in ('train','val'):
            original=set(manifest[split]);errors=cases[split]-original
            if len(original)!=expected[split] or errors:
                raise ValueError(f'Manifest mismatch for {split}: {sorted(errors)}')
        registry=True
    return x,{'n_train_patients':len(cases['train']),'expected_train_patients':391,
              'n_val_patients':len(cases['val']),'expected_val_patients':98,'official_split_checked':registry}


def _clinical(x,records,cohort):
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score,roc_auc_score
    from sklearn.model_selection import StratifiedKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from threadpoolctl import threadpool_limits
    indices=sorted((i for i,r in enumerate(records) if r['split']=='train' and r['category']=='tumor'),key=lambda i:records[i]['case'])
    out={'status':'complete','tasks':{},'cohort':cohort,'protocol':{'patient_unit':'one tumor-centered crop per fold-0 train patient',
         'folds':5,'splitter':'StratifiedKFold(shuffle=True, random_state=17) on eligible patients sorted by case ID, separately per task',
         'missing':'exclude missing target for that task only','standardization':'per-feature mean and standard deviation fitted only on training patients of each fold',
         'input':'raw frozen AttentionPool1D image embeddings; float64 fold fit; no per-row normalization',
         'classifier':'L2-regularized logistic regression, lbfgs','C':1.0,'max_iter':1000,'tol':1e-4,'class_weight':None,
         'threshold':0.5,'std_ddof':1,'score_units':'fractions','validation_patients_in_model_selection_or_fitting':0}}
    for task in TASKS:
        available=[];misc=[];yy=[]
        for i in indices:
            y=_label((records[i].get('clinical') or {}).get(task))
            if y is None:misc.append(records[i]['case']);continue
            available.append(i);yy.append(y)
        y=np.asarray(yy,dtype=np.int64);ids=np.array([records[i]['case'] for i in available],dtype=object)
        counts=np.bincount(y,minlength=2)
        row={'status':'complete','n':len(available),'n_positive':int(counts[1]),'n_negative':int(counts[0]),
             'missing_label_n':len(misc),'missing_label_cases':misc,'train_patients_without_available_crop':391-len(indices),
             'cohort_sha256':_canonical_hash(list(zip(ids.tolist(),yy))),'folds':[],'auroc':None,'balanced_accuracy':None}
        out['tasks'][task]=row
        if int(counts.min())<5:
            row.update(status='unavailable',reason='Fewer than five patients in at least one target class');continue
        features=np.ascontiguousarray(x[available],dtype=np.float64)
        if not np.isfinite(features).all():
            row.update(status='unavailable',reason='Nonfinite pooled features on the fixed eligible cohort');continue
        folds=StratifiedKFold(n_splits=5,shuffle=True,random_state=17)
        with threadpool_limits(limits=1):
            for number,(train,test) in enumerate(folds.split(features,y),1):
                estimator=make_pipeline(StandardScaler(),LogisticRegression(C=1.0,solver='lbfgs',max_iter=1000,tol=1e-4,random_state=17))
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter('always',ConvergenceWarning)
                    estimator.fit(features[train],y[train])
                prob=estimator.predict_proba(features[test])[:,1]
                pred=(prob>=0.5).astype(np.int64)
                row['folds'].append({'fold':number,'train_n':int(train.size),'test_n':int(test.size),
                    'train_positive':int(y[train].sum()),'test_positive':int(y[test].sum()),'test_cases':ids[test].tolist(),
                    'auroc':float(roc_auc_score(y[test],prob)),'balanced_accuracy':float(balanced_accuracy_score(y[test],pred)),
                    'iterations':int(estimator[-1].n_iter_[0]),'convergence_warning':any(issubclass(w.category,ConvergenceWarning) for w in caught)})
        row['fold_assignment_sha256']=_canonical_hash([f['test_cases'] for f in row['folds']])
        for metric in ('auroc','balanced_accuracy'):
            vals=[f[metric] for f in row['folds']]
            row[metric]={'mean':float(np.mean(vals)),'std':float(np.std(vals,ddof=1))}
    if not all(value['status']=='complete' for value in out['tasks'].values()):
        out['status']='partial'
    return out


def _zero_shot(x,records,text,info,cohort):
    from sklearn.metrics import roc_auc_score
    order=sorted((i for i,r in enumerate(records) if r['split']=='val'),key=lambda i:(records[i]['case'],CLASSES.index(records[i]['category'])))
    labels=np.asarray([records[i]['category'] for i in order],dtype=object)
    vcounts=Counter(labels);counts={c:int(vcounts[c]) for c in CLASSES}
    out={'status':'unavailable','classes':list(CLASSES),'val_crop_counts':counts,'n_val_crops':len(order),
         'n_val_patients':cohort['n_val_patients'],'text_provenance':info,'top1_accuracy':None,'macro_ovr_auroc':None,
         'text_to_image':None,'protocol':{'patient_class_limit':1,'gallery':'all available GT-category-centered fold-0 validation crops only',
         'label_scope':'category of the sampled center, multiple anatomical findings may occur within a 160-cubed field of view',
         'class_prototype':'unit-normalized mean of normalized fixed prompt vectors for each class',
         'classification':'cosine to each prototype, top1 on available crops; ties follow declared class order',
         'auroc':'unweighted four-class mean of one-vs-rest binary AUCs on raw cosine scores',
         'retrieval':'each individual prompt ranks all validation crops by cosine; relevant means equal center category. R@K is the fraction of queries with any relevant crop in the first K. Mean fraction of all class-relevant crops recovered is given separately.',
         'retrieval_ties':'stable order by patient ID and then declared category','score_units':'fractions'}}
    if text is None:
        out.update(reason_code=info.get('reason_code','text_embeddings_unavailable'),reason=info.get('reason','No verified official text vectors supplied'));return out
    prompts=info.get('prompts',[]);expected=[(p['category'],p['text']) for p in prompts]
    if expected!=list(PROMPTS):raise ValueError('Text row order or prompts differ from the predeclared common prompt set')
    t=np.asarray(_array(text),dtype=np.float64);images=np.asarray(x[order],dtype=np.float64)
    if t.shape!=(len(prompts),768):raise ValueError(f'Expected {len(prompts)} official text rows; got {t.shape}')
    if any(v==0 for v in counts.values()):out['reason']='At least one gallery class has no eligible crop';return out
    tn=np.linalg.norm(t,axis=1);xn=np.linalg.norm(images,axis=1)
    if not np.isfinite(tn).all() or not np.isfinite(xn).all() or np.any(tn==0) or np.any(xn==0):
        out['reason']='Nonfinite or zero vector in the fixed text or image gallery';return out
    t=t/tn[:,None];images=images/xn[:,None]
    pc=np.asarray([p['category'] for p in prompts]);prototypes=np.stack([t[pc==c].mean(0) for c in CLASSES]);pn=np.linalg.norm(prototypes,axis=1)
    if np.any(pn==0):out['reason']='At least one fixed class prototype has zero norm';return out
    scores=images@(prototypes/pn[:,None]).T
    gt=np.asarray([CLASSES.index(c) for c in labels]);pred=scores.argmax(axis=1)
    per_class={c:{'n':counts[c],'auroc':float(roc_auc_score(gt==i,scores[:,i])),
                  'top1_recall':float(np.mean(pred[gt==i]==i))} for i,c in enumerate(CLASSES)}
    entries=[];sim=images@t.T
    for i,prompt in enumerate(prompts):
        rank=np.argsort(-sim[:,i],kind='stable');c=prompt['category'];entry={**prompt,'relevant_gallery_n':counts[c],
            'top5':[{'case':records[order[j]]['case'],'category':str(labels[j]),'cosine':float(sim[j,i])} for j in rank[:5]]}
        for k in (1,5):
            relevant=int(np.sum(labels[rank[:k]]==c))
            entry[f'hit_at_{k}']=bool(relevant);entry[f'fraction_relevant_at_{k}']=relevant/counts[c]
        entries.append(entry)
    retrieval={'per_prompt':entries,'queries':len(entries),'gallery_crops':len(order)}
    for k in (1,5):
        retrieval[f'r_at_{k}']=float(np.mean([r[f'hit_at_{k}'] for r in entries]));retrieval[f'mean_fraction_relevant_at_{k}']=float(np.mean([r[f'fraction_relevant_at_{k}'] for r in entries]))
    out.update(status='complete',top1_accuracy=float(np.mean(pred==gt)),macro_ovr_auroc=float(np.mean([per_class[c]['auroc'] for c in CLASSES])),
               per_class=per_class,confusion_true_rows_predicted_columns=np.bincount(gt*4+pred,minlength=16).reshape(4,4).tolist(),text_to_image=retrieval)
    return out


def score(embeddings,records,text,text_info):
    x,cohort=_inputs(embeddings,records)
    clinical=_clinical(x,records,cohort)
    return {'zero_shot':_zero_shot(x,records,text,text_info,cohort),'clinical':clinical}
