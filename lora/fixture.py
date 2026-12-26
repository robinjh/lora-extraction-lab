"""Deterministic, completely fictional Korean extraction/abstention fixture."""
import json,random,hashlib,argparse
from pathlib import Path
P=Path(__file__).resolve().parent
FIELDS=['점검 코드','보관 장소','대여 일수','등록 번호']
N={'train':640,'dev':64,'test':96}
PREFIX={'train':'가람','dev':'누리','test':'다솜'}
SYSTEM='제공된 문서만 근거로 한국어 질문에 답하세요. JSON 객체 {"answer": 문자열 또는 null, "source": 문서 ID 문자열 또는 null} 하나만 출력하세요. 누락되었거나 같은 대상의 값이 서로 충돌하면 둘 다 null을 출력하세요. 추측하지 말고 문서에 적힌 값을 정확히 복사하세요.'
def canonical(x):return json.dumps(x,ensure_ascii=False,separators=(',',':'))
def sha(x):return hashlib.sha256(x.encode('utf8')).hexdigest()
def make():
 result={};base={'train':1000,'dev':3000,'test':5000}
 for split,n in N.items():
  rows=[]
  for i in range(n):
   rng=random.Random(721931+base[split]+i);entity=f'{PREFIX[split]}-{base[split]+i}';other=f'{PREFIX[split]}-X{base[split]+i}';field=FIELDS[i%4];otherfield=FIELDS[(i+1)%4];kind='answerable' if i%8<6 else ('missing' if i%8==6 else 'conflict');v=f'V{base[split]+i*3:05d}';w=f'V{base[split]+i*3+1:05d}';code=lambda j:f'{split[0].upper()}{base[split]+i:04d}-{j}'
   if split=='train': phr=lambda e,k,x:f'{e} 대상의 {k} 기록은 {x}입니다.';query=f'{entity}의 {field}는 무엇인가요?'
   elif split=='dev': phr=lambda e,k,x:f'기록상 [{e}] 항목에서 {k} 값으로 {x} 확인.';query=f'{field}를 확인해 주세요 ({entity}).'
   else: phr=lambda e,k,x:f'{k}: {x} — 대상은 {e}임.';query=f'요청 대상 [{entity}]에 해당하는 {field} 값을 문서에서 찾아 주세요.'
   good={'id':code(1),'entity':entity,'field':field,'value':v,'text':phr(entity,field,v)};distr={'id':code(2),'entity':other,'field':field,'value':w,'text':phr(other,field,w)};extra={'id':code(3),'entity':entity,'field':otherfield,'value':f'X{base[split]+i:05d}','text':phr(entity,otherfield,f'X{base[split]+i:05d}')}; docs=[distr,extra]
   if kind!='missing':docs.append(good)
   if kind=='conflict':docs.append({'id':code(4),'entity':entity,'field':field,'value':w,'text':phr(entity,field,w)})
   rng.shuffle(docs);matches=[x for x in docs if x['entity']==entity and x['field']==field];gold={'answer':matches[0]['value'],'source':matches[0]['id']} if len(matches)==1 else {'answer':None,'source':None}
   prompt='문서:\n'+'\n'.join(f"[{x['id']}] {x['text']}" for x in docs)+'\n질문: '+query
   rows.append({'id':f'{split}:{i:04d}','split':split,'entity':entity,'template_family':split,'kind':kind,'field':field,'docs':docs,'prompt':prompt,'expected':gold,'target':canonical(gold),'prompt_sha':sha(prompt)})
  result[split]=rows
 for k,a in result.items():
  for l,b in result.items():
   if k!=l:assert not {x['entity'] for x in a}&{x['entity'] for x in b} and not {x['prompt_sha'] for x in a}&{x['prompt_sha'] for x in b}
 probes=[]
 for i in range(24):
  a=17+i*3;b=9+i*2;probes.append({'id':f'retention:{i}','prompt':f'{a}+{b}의 답을 숫자만 적어 주세요.','expected':str(a+b)})
 return {'protocol':'fictional Korean evidence extraction, split entity/phrase families, numerical bands; retention not training','system':SYSTEM,'splits':result,'retention':probes}
if __name__=='__main__':
 f=P/'fixture.json';assert not f.exists();d=make();f.write_text(json.dumps(d,ensure_ascii=False,indent=2),encoding='utf8');print('fixture',sha(f.read_text(encoding='utf8')), {k:len(v) for k,v in d['splits'].items()})
