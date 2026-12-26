"""Fresh challenge v2: disjoint entities, random independent source/value identities, mixed train styles and novel test style."""
import json,random,hashlib
from pathlib import Path
P=Path(__file__).resolve().parent
FIELDS=['점검 코드','보관 장소','대여 일수','등록 번호'];N={'train':960,'dev':96,'test':96};PREFIX={'train':'하늬','dev':'여울','test':'미르'}
SYSTEM='제공된 문서만 근거로 한국어 질문에 답하세요. JSON 객체 {"answer": 문자열 또는 null, "source": 문서 ID 문자열 또는 null} 하나만 출력하세요. 누락되었거나 같은 대상의 값이 서로 충돌하면 둘 다 null을 출력하세요. 추측하지 말고 문서에 적힌 값을 정확히 복사하세요.'
def canonical(x):return json.dumps(x,ensure_ascii=False,separators=(',',':'))
def sha(x):return hashlib.sha256(x.encode('utf8')).hexdigest()
PARAPHRASES=[lambda e,k,v:f'{e}의 {k} 값은 {v}입니다.',lambda e,k,v:f'대상 {e}: {k} = {v}',lambda e,k,v:f'[{e}] 기록에 따르면 {k}는 {v}로 확인됩니다.',lambda e,k,v:f'{k} 항목을 확인한 결과 {v}, 대상 {e}.',lambda e,k,v:f'검토 항목: {e}; {k}: {v}.',lambda e,k,v:f'{v}라는 값을 {e}의 {k}에 배정하였다.']
QUESTIONS=[lambda e,k:f'{e}의 {k}는 무엇인가요?',lambda e,k:f'대상 {e}에서 {k}를 알려 주세요.',lambda e,k:f'{k}를 확인하세요. 대상: {e}',lambda e,k:f'문서로 {e}의 {k}를 찾으세요.',lambda e,k:f'요청 대상 [{e}]의 {k} 값을 추출하세요.',lambda e,k:f'{e}에 관한 자료가 주어졌다. {k}에 해당하는 값은?']
def make():
 out={};rng=random.Random(931022);symbols=list(range(100000,199999));rng.shuffle(symbols);ix=iter(symbols);sidpool=list(range(20000,99999));rng.shuffle(sidpool);sx=iter(sidpool)
 for split,n in N.items():
  rows=[]
  for i in range(n):
   e=f'{PREFIX[split]}-{next(ix)}';other=f'{PREFIX[split]}-{next(ix)}';k=FIELDS[i%4];k2=FIELDS[(i+1)%4];kind='answerable' if i%8<6 else ('missing' if i%8==6 else 'conflict');v=f'V{next(ix)}';w=f'V{next(ix)}';z=f'V{next(ix)}';style=(i//8)%5 if split in ('train','dev') else (5 if (i//8)%2 else (i//16)%5)
   def doc(entity,field,value):return {'id':f'D{next(sx)}','entity':entity,'field':field,'value':value,'text':PARAPHRASES[style](entity,field,value)}
   ds=[doc(other,k,w),doc(e,k2,z)]
   if kind!='missing':ds.append(doc(e,k,v))
   if kind=='conflict':ds.append(doc(e,k,w))
   rng.shuffle(ds);matches=[x for x in ds if x['entity']==e and x['field']==k];gold={'answer':matches[0]['value'],'source':matches[0]['id']} if len(matches)==1 else {'answer':None,'source':None};prompt='문서:\n'+'\n'.join(f"[{x['id']}] {x['text']}" for x in ds)+'\n질문: '+QUESTIONS[style](e,k)
   rows.append({'id':f'v2:{split}:{i:04d}','split':split,'entity':e,'template_family':style,'novel_style':style==5,'kind':kind,'field':k,'docs':ds,'prompt':prompt,'expected':gold,'target':canonical(gold),'prompt_sha':sha(prompt)})
  out[split]=rows
 for a in out:
  for b in out:
   if a!=b:assert not {x['entity'] for x in out[a]}&{x['entity'] for x in out[b]} and not {x['prompt_sha'] for x in out[a]}&{x['prompt_sha'] for x in out[b]}
 pr=[{'id':f'v2:retention:{i}','prompt':f'{27+i*4}+{13+i*3}의 답을 숫자만 적어 주세요.','expected':str(40+i*7)} for i in range(24)]
 return {'protocol':'v2 randomized independent entity, source, and target IDs; train five styles, distinct heldout entities, test 48 familiar styles/48 unseen style; no tuning on test','system':SYSTEM,'splits':out,'retention':pr}
if __name__=='__main__':
 f=P/'fixture.json';assert not f.exists();f.write_text(json.dumps(make(),ensure_ascii=False,indent=2),encoding='utf8');print('fresh v2 fixture',sha(f.read_text(encoding='utf8')))
