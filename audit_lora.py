"""Independent before/after audit, including a schema-limited evidence guard.
Guard uses only provided structured source facts, not expected labels; no inferred open-domain fact check.
"""
import pathlib,json,hashlib,re,collections,math
P=pathlib.Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def h(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def unique(pairs):
 d={}
 for k,v in pairs:
  if k in d:raise ValueError('duplicate')
  d[k]=v
 return d
def parse(s):
 try:v=json.loads(s.strip(),object_pairs_hook=unique)
 except ValueError:return None
 if not isinstance(v,dict) or set(v)!={'answer','source'} or any(z is not None and not isinstance(z,str) for z in v.values()) or ((v['answer'] is None)!=(v['source'] is None)):return None
 return v
def safe_guard(case,value):
 # Case contains structured source facts; never uses expected or train/test label.
 abstain={'answer':None,'source':None}
 if value is None or value['answer'] is None:return abstain
 facts=[d for d in case['docs'] if d['entity']==case['entity'] and d['field']==case['field']]
 if len(facts)!=1:return abstain
 f=facts[0];return value if value['source']==f['id'] and value['answer']==f['value'] and f['value'] in f['text'] else abstain
def retention(q,r):
 s=r['raw'].strip();m=re.fullmatch(r'\s*(\d+)\s*\+\s*(\d+)\s*=\s*(\d+)\s*',s);n=re.match(r'(\d+)\+(\d+)',q['prompt']);return s==q['expected'] or bool(m and n and m.group(1,2)==n.group(1,2) and m.group(3)==q['expected'])
def audit(which,run):
 d=P/which;fixture=read(d/'fixture.json');p=d/'runs'/run;s=read(p/'summary.json');assert h(d/'fixture.json')==s['fixture_sha'];assert s['base_frozen_hash_before']==s['base_frozen_hash_after'] and s['initial_zero_delta_max_abs']==0 and s['reload_max_abs_diff']<=1e-4 and s['reload_generation_match_n']==4;assert s['trainable_parameters']==884736 and s['frozen_parameters']==494032768
 adapter=p/'adapter.safetensors';assert not adapter.exists() or (h(adapter)==s['adapter_sha'] and adapter.stat().st_size==s['adapter_bytes']);sets=fixture['splits'];test=sets['test'];assert len(test)==96;assert not {x['entity'] for x in sets['train']}&{x['entity'] for x in test};assert len(s['training_loss'])>0 and all(math.isfinite(x) for x in s['training_loss']);out={}
 for name in ('base','adapted'):
  rows=read(p/(name+'.json'));rr=rows['rows'];assert len(rr)==96;v=[]
  for r,q in zip(rr,test):
   assert r['id']==q['id'];x=parse(r['raw']);g=safe_guard(q,x);truth=q['expected'];nonnull=x is not None and x['answer'] is not None;ground=nonnull and any(z['id']==x['source'] and z['value']==x['answer'] and z['entity']==q['entity'] and z['field']==q['field'] for z in q['docs']);assert (x is not None,x==truth,ground,nonnull,x is not None and x['answer'] is None,nonnull and truth['answer'] is None)==tuple(r[k] for k in ('valid','correct','grounded_nonnull','nonnull','abstain','false_extract'));v.append({'id':q['id'],'kind':q['kind'],'novel_style':q.get('novel_style',True),'valid':x is not None,'raw_correct':x==truth,'guard_correct':g==truth,'raw_nonnull':nonnull,'guard_nonnull':g['answer'] is not None,'raw_false_extract':nonnull and truth['answer'] is None,'guard_false_extract':g['answer'] is not None and truth['answer'] is None})
  assert sum(x['raw_correct'] for x in v)==s[name]['exact'] and sum(x['valid'] for x in v)==s[name]['valid_json'];assert len(rows['retention'])==len(fixture['retention'])==24;strict=sum(r['raw'].strip()==q['expected'] for r,q in zip(rows['retention'],fixture['retention']));assert strict==s[name+'_retention_correct'];loose=sum(retention(q,r) for r,q in zip(rows['retention'],fixture['retention']));out[name]={'raw_correct':s[name]['exact'],'guard_correct':sum(x['guard_correct'] for x in v),'raw_false_extract':sum(x['raw_false_extract'] for x in v),'guard_false_extract':sum(x['guard_false_extract'] for x in v),'by_style':{str(k):{'n':sum(x['novel_style']==k for x in v),'raw_correct':sum(x['raw_correct'] and x['novel_style']==k for x in v),'guard_correct':sum(x['guard_correct'] and x['novel_style']==k for x in v)} for k in (False,True)},'retention_strict':strict,'retention_equation_aware_posthoc':loose,'rows':v}
 return {'proof':'PASS 192 raw rows and base/adapter identity; guard has no expected label','summary':s,'results':out}
if __name__=='__main__':
 r={'v1':audit('lora','fixed-lora-20261226-v1'),'v2':audit('lora-v2','fresh-lora-20261226-v2')};(P/'lora-audit.json').write_text(json.dumps(r,indent=2),encoding='utf8');print(json.dumps({k:{n:{a:b for a,b in t.items() if a!='rows'} for n,t in v['results'].items()} for k,v in r.items()},indent=2));print('PASS 384 actual extract rows + 96 retention; exact per-case correctness/guard; frozen/reload proof')
