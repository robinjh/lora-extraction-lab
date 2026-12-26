"""Development-only diagnostic of the fixed v1 adapter; no additional training."""
from train import *
d=load_json(P/'fixture.json');dest=P/'runs'/'fixed-lora-20261226-v1';s=load_json(dest/'summary.json');safety(True);tok=AutoTokenizer.from_pretrained(P/'model',local_files_only=True,trust_remote_code=False);m=AutoModelForCausalLM.from_pretrained(P/'model',local_files_only=True,trust_remote_code=False,use_safetensors=True,torch_dtype=torch.bfloat16).to('cuda');inject(m);m.load_state_dict(load_file(dest/'adapter.safetensors'),strict=False);assert base_hash(m)[0]==s['base_frozen_hash_before'];m.eval();samples={'train_diagnostic':d['splits']['train'][::20],'dev':d['splits']['dev']};out={}
for k,rows in samples.items():
 a,t=generate(m,tok,rows);out[k]={'rows':a,'metrics':summarize(a,rows),'wall_s':t};print(k,out[k]['metrics'],flush=True)
del m;torch.cuda.empty_cache();write(dest/'diagnostic.json',out)
