"""Frozen BF16 LoRA, exact public model, no remote code or inference API.''"""
import argparse,sys,os,hashlib,json,random,statistics,time,math,subprocess,collections
from pathlib import Path
P=Path(__file__).resolve().parent
ASSETS=P.parent/'lora'
sys.path.insert(0,str(ASSETS/'deps'));os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1';os.environ['HF_HUB_DISABLE_TELEMETRY']='1'
import numpy as np,torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoTokenizer,AutoModelForCausalLM
from safetensors.torch import save_file,load_file
from fixture import SYSTEM,make,sha
SEED=20261226;R=8;ALPHA=16.;DROPOUT=.05;LR=1e-4;EPOCHS=1;BATCH=4;ACCUM=2;MAXSEQ=384;MAXNEW=96

def load_json(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def fsha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding='utf8')
def safety(idle=False):
 s=subprocess.check_output(['nvidia-smi','--query-gpu=memory.used,utilization.gpu,temperature.gpu','--format=csv,noheader,nounits'],text=True).strip().splitlines()[0];a,b,c=map(float,s.split(','));
 if a>14500 or c>82 or (idle and (a>1600 or b>5)):raise RuntimeError(f'GPU guard {a}/{b}/{c}')
 return [a,b,c]
class LoRALinear(nn.Module):
 def __init__(self,base):
  super().__init__();self.base=base;w=base.weight;self.A=nn.Parameter(torch.empty(R,w.shape[1],device=w.device,dtype=torch.float32));self.B=nn.Parameter(torch.zeros(w.shape[0],R,device=w.device,dtype=torch.float32));nn.init.kaiming_uniform_(self.A,a=math.sqrt(5));self.drop=nn.Dropout(DROPOUT)
 def forward(self,x):return self.base(x)+F.linear(F.linear(self.drop(x),self.A.to(x.dtype)),self.B.to(x.dtype))*(ALPHA/R)
def inject(m):
 for p in m.parameters():p.requires_grad_(False)
 names=[]
 for k,v in list(m.named_modules()):
  if k.split('.')[-1] in ('q_proj','v_proj','o_proj') and isinstance(v,nn.Linear):
   parent,leaf=k.rsplit('.',1);setattr(m.get_submodule(parent),leaf,LoRALinear(v));names.append(k)
 assert len(names)==72, names;return names
def base_hash(m):
 h=hashlib.sha256();count=0
 for k,p in m.named_parameters():
  if not p.requires_grad:
   h.update(k.encode());h.update(p.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes());count+=p.numel()
 return h.hexdigest(),count
def adapter_dict(m):return {k:v.detach().cpu().contiguous() for k,v in m.named_parameters() if v.requires_grad}
def messages(row,answer=False):
 msg=[{'role':'system','content':SYSTEM},{'role':'user','content':row['prompt']}]
 if answer:msg.append({'role':'assistant','content':row['target']})
 return msg
def encoded(t,row):
 pre=t.apply_chat_template(messages(row),tokenize=True,add_generation_prompt=True);full=t.apply_chat_template(messages(row,True),tokenize=True,add_generation_prompt=False);assert full[:len(pre)]==pre and len(full)>len(pre) and len(full)<=MAXSEQ
 return full,[-100]*len(pre)+full[len(pre):]
def train_batch(items,pad,dev):
 n=max(len(x[0]) for x in items);i=[];l=[];a=[]
 for tok,lab in items:
  pad_n=n-len(tok);i.append(tok+[pad]*pad_n);l.append(lab+[-100]*pad_n);a.append([1]*len(tok)+[0]*pad_n)
 return {'input_ids':torch.tensor(i,device=dev),'labels':torch.tensor(l,device=dev),'attention_mask':torch.tensor(a,device=dev)}
def clean_pairs(pairs):
 d={}
 for k,v in pairs:
  if k in d:raise ValueError('duplicate key')
  d[k]=v
 return d
def parse(s):
 try:v=json.loads(s.strip(),object_pairs_hook=clean_pairs)
 except (ValueError,TypeError):return None
 if not isinstance(v,dict) or set(v)!={'answer','source'} or not all(x is None or isinstance(x,str) for x in v.values()) or ((v['answer'] is None)!=(v['source'] is None)):return None
 return v
def grade(row,s):
 v=parse(s);supported=False
 if v is not None:
  if v['answer'] is None:supported=True
  else:supported=any(x['id']==v['source'] and x['value']==v['answer'] and x['entity']==row['entity'] and x['field']==row['field'] for x in row['docs'])
 return {'valid':v is not None,'correct':v==row['expected'],'grounded_nonnull':v is not None and v['answer'] is not None and supported,'nonnull':v is not None and v['answer'] is not None,'abstain':v is not None and v['answer'] is None,'false_extract':v is not None and row['expected']['answer'] is None and v['answer'] is not None}
def generate(m,t,rows,retention=False):
 m.eval();out=[];start=time.perf_counter();t.padding_side='left'
 for i in range(0,len(rows),8):
  part=rows[i:i+8];prompts=[t.apply_chat_template([{'role':'user','content':x['prompt']}] if retention else messages(x),tokenize=False,add_generation_prompt=True) for x in part];batch=t(prompts,return_tensors='pt',padding=True,add_special_tokens=False).to('cuda');before=batch['input_ids'].shape[1]
  with torch.inference_mode():g=m.generate(**batch,max_new_tokens=16 if retention else MAXNEW,do_sample=False,use_cache=True,pad_token_id=t.pad_token_id)
  raw=t.batch_decode(g[:,before:],skip_special_tokens=True)
  for x,s in zip(part,raw):out.append({'id':x['id'],'raw':s,**({'correct':s.strip()==x['expected']} if retention else grade(x,s))})
  safety();print('eval','retention' if retention else 'extract',i+len(part),'/',len(rows),flush=True)
 return out,time.perf_counter()-start
def summarize(rows,truth):
 return {'n':len(rows),'valid_json':sum(x['valid'] for x in rows),'exact':sum(x['correct'] for x in rows),'grounded_nonnull':sum(x['grounded_nonnull'] for x in rows),'nonnull':sum(x['nonnull'] for x in rows),'abstain_correct':sum(x['correct'] and t['expected']['answer'] is None for x,t in zip(rows,truth)),'abstain_gold_n':sum(t['expected']['answer'] is None for t in truth),'false_extract':sum(x['false_extract'] for x in rows),'by_kind':{k:{'correct':sum(x['correct'] and t['kind']==k for x,t in zip(rows,truth)),'n':sum(t['kind']==k for t in truth)} for k in ('answerable','missing','conflict')}}
def main():
 a=argparse.ArgumentParser();a.add_argument('--live',action='store_true');a.add_argument('--run-id',default='fresh-lora-20261226-v2');args=a.parse_args();d=load_json(P/'fixture.json');assert d==make();model_manifest=load_json(ASSETS/'model-verified.json');assert all(fsha(ASSETS/'model'/r['file'])==r['sha256'] for r in model_manifest);t=AutoTokenizer.from_pretrained(ASSETS/'model',local_files_only=True,trust_remote_code=False);sets=d['splits'];enc=[encoded(t,x) for x in sets['train']];dev_enc=[encoded(t,x) for x in sets['dev']];assert all(l[:sum(z==-100 for z in l)]==[-100]*sum(z==-100 for z in l) and l[-1]!=-100 for _,l in enc);assert len({x['entity'] for x in sets['train']}&{x['entity'] for x in sets['test']})==0;print('masked samples',len(enc),'max length',max(map(lambda x:len(x[0]),enc)),flush=True)
 if not args.live:return
 safety(True);assert torch.cuda.is_available() and torch.cuda.is_bf16_supported();torch.manual_seed(SEED);np.random.seed(SEED);random.seed(SEED);torch.cuda.manual_seed_all(SEED);torch.backends.cuda.matmul.allow_tf32=False
 dest=P/'runs'/args.run_id;dest.mkdir(parents=True,exist_ok=False);state=dest/'state.json';write(state,{'phase':'loading','pid':os.getpid()});torch.cuda.reset_peak_memory_stats();m=AutoModelForCausalLM.from_pretrained(ASSETS/'model',local_files_only=True,trust_remote_code=False,use_safetensors=True,torch_dtype=torch.bfloat16).to('cuda');m.eval();m.config.use_cache=False
 test=sets['test'];ret=d['retention'];for_eval=t.apply_chat_template(messages(test[0]),tokenize=True,add_generation_prompt=True);probe=torch.tensor([for_eval],device='cuda')
 with torch.inference_mode():logit0=m(probe).logits[:,-1].float().cpu()
 names=inject(m);m.eval();h0,count=base_hash(m);ad0=adapter_dict(m);trainable=sum(v.numel() for v in ad0.values());assert all(p.dtype==torch.bfloat16 for p in m.parameters() if not p.requires_grad) and all(p.dtype==torch.float32 for p in m.parameters() if p.requires_grad);assert all(torch.count_nonzero(v)==0 for k,v in ad0.items() if k.endswith('.B'))
 with torch.inference_mode():l0=m(probe).logits[:,-1].float().cpu()
 delta=float((l0-logit0).abs().max());assert delta==0
 write(state,{'phase':'base heldout','pid':os.getpid()});baseline,bt=generate(m,t,test);ret0,rt0=generate(m,t,ret,True);write(dest/'base.json',{'rows':baseline,'retention':ret0,'wall_s':bt,'retention_wall_s':rt0})
 opt=torch.optim.AdamW([p for p in m.parameters() if p.requires_grad],lr=LR,weight_decay=.01);rng=np.random.default_rng(SEED);loss=[];steps=0;torch.cuda.reset_peak_memory_stats();training_start=time.perf_counter();board=[];total_steps=len(enc)*EPOCHS//(BATCH*ACCUM)
 for ep in range(EPOCHS):
  m.train();permutation=rng.permutation(len(enc));opt.zero_grad(set_to_none=True)
  for j in range(0,len(enc),BATCH):
   ii=[enc[k] for k in permutation[j:j+BATCH]];b=train_batch(ii,t.pad_token_id,'cuda');z=m(**b).loss;assert torch.isfinite(z);(z/ACCUM).backward();loss.append(float(z.detach()))
   if (j//BATCH+1)%ACCUM==0:
    steps+=1;torch.nn.utils.clip_grad_norm_([v for v in m.parameters() if v.requires_grad],1.0); factor=min(1.,steps/16)*(0.1+.9*.5*(1+math.cos(math.pi*min(1.,max(0.,(steps-16)/(total_steps-16))))));opt.param_groups[0]['lr']=LR*factor;opt.step();opt.zero_grad(set_to_none=True)
    if steps==1 or steps%10==0:board.append(safety());write(state,{'phase':'training','pid':os.getpid(),'steps':steps,'total_steps':total_steps,'recent_loss':statistics.mean(loss[-20:])});print('train',steps,'/',total_steps,'loss',statistics.mean(loss[-20:]),flush=True)
  # Dev teacher-forced validation only; no model selection or test tuning.
  m.eval();vals=[]
  with torch.inference_mode():
   for j in range(0,len(dev_enc),BATCH):vals.append(float(m(**train_batch(dev_enc[j:j+BATCH],t.pad_token_id,'cuda')).loss))
  print('dev loss',ep+1,statistics.mean(vals),flush=True);write(dest/f'epoch-{ep+1}.json',{'dev_loss':statistics.mean(vals),'steps':steps})
 torch.cuda.synchronize();duration=time.perf_counter()-training_start;peak=torch.cuda.max_memory_allocated()/2**20;assert steps==total_steps;h1,n1=base_hash(m);assert (h1,n1)==(h0,count);ad=adapter_dict(m);assert all(not torch.equal(ad[k],ad0[k]) for k in ad);save_file(ad,dest/'adapter.safetensors');write(dest/'adapter_config.json',{'revision':'7ae557604adf67be50417f59c2c2f167def9a775','rank':R,'alpha':ALPHA,'dropout':DROPOUT,'target_names':names,'base_frozen_sha256':h0,'trainable_params':trainable,'precision':'BF16 frozen base / FP32 LoRA trainable, not QLoRA'})
 m.eval();write(state,{'phase':'adapted heldout','pid':os.getpid(),'steps':steps});after,at=generate(m,t,test);ret1,rt1=generate(m,t,ret,True);write(dest/'adapted.json',{'rows':after,'retention':ret1,'wall_s':at,'retention_wall_s':rt1});
 with torch.inference_mode():parity=m(probe,use_cache=False).logits[:,-1].float().cpu()
 del opt,m;torch.cuda.empty_cache();fresh=AutoModelForCausalLM.from_pretrained(ASSETS/'model',local_files_only=True,trust_remote_code=False,use_safetensors=True,torch_dtype=torch.bfloat16).to('cuda');fresh_names=inject(fresh);assert fresh_names==names;sd=load_file(dest/'adapter.safetensors');assert set(sd)==set(ad);fresh.load_state_dict(sd,strict=False);fresh.eval();assert base_hash(fresh)==(h0,count)
 with torch.inference_mode():again=fresh(probe,use_cache=False).logits[:,-1].float().cpu()
 diff=float((parity-again).abs().max());assert diff<=1e-4;reload,_=generate(fresh,t,test[:4]);assert [x['raw'] for x in reload]==[x['raw'] for x in after[:4]];del fresh;torch.cuda.empty_cache();last=safety()
 summary={'fixture_sha':fsha(P/'fixture.json'),'source_model_sha':next(x['sha256'] for x in model_manifest if x['file']=='model.safetensors'),'base_frozen_hash_before':h0,'base_frozen_hash_after':h1,'frozen_parameters':count,'trainable_parameters':trainable,'lora_modules':len(names),'initial_zero_delta_max_abs':delta,'reload_max_abs_diff':diff,'reload_generation_match_n':4,'adapter_bytes':(dest/'adapter.safetensors').stat().st_size,'adapter_sha':fsha(dest/'adapter.safetensors'),'steps':steps,'train_wall_s':duration,'train_peak_allocated_mib':peak,'board_samples':board,'training_loss':loss,'base':summarize(baseline,test),'adapted':summarize(after,test),'base_retention_correct':sum(x['correct'] for x in ret0),'adapted_retention_correct':sum(x['correct'] for x in ret1),'retention_n':len(ret),'base_wall_s':bt,'adapted_wall_s':at,'last_board':last,'limits':'Korean synthetic extraction with held-out entity, template and numeric bands; no arbitrary user data, no general ability or QLoRA claim; one seed, limited probes; no test driven training changes'};write(dest/'summary.json',summary);write(state,{'phase':'complete','pid':os.getpid()});print(json.dumps({k:summary[k] for k in ('base','adapted','base_retention_correct','adapted_retention_correct','steps','train_wall_s','train_peak_allocated_mib')},ensure_ascii=False),flush=True)
if __name__=='__main__':main()

