import json,pathlib,hashlib,sys,urllib.request,subprocess,argparse
P=pathlib.Path(__file__).resolve().parent
PINS=['transformers==4.57.6','tokenizers==0.22.2','huggingface-hub==0.36.0','safetensors==0.7.0','regex==2025.11.3','tqdm==4.67.1']
def digest(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
 a=argparse.ArgumentParser();a.add_argument('--download',action='store_true',help='explicit official public downloads, project-local only');args=a.parse_args();m=json.loads((P/'model-manifest.json').read_text(encoding='utf-8-sig'));verified=json.loads((P/'model-verified.json').read_text());locks=json.loads((P/'wheel-lock-portable.json').read_text());model=P/'model';wheel=P/'wheelhouse';deps=P/'deps';assert m['revision']=='7ae557604adf67be50417f59c2c2f167def9a775' and m['repo']=='Qwen/Qwen2.5-0.5B-Instruct' and m['license']=='apache-2.0'
 if args.download:
  model.mkdir(exist_ok=True);wheel.mkdir(exist_ok=True)
  subprocess.run([sys.executable,'-m','pip','--isolated','--disable-pip-version-check','download','--only-binary=:all:','--no-deps','--index-url','https://pypi.org/simple','--dest',str(wheel),*PINS],check=True)
  assert {x.name for x in wheel.glob('*.whl')}=={r['file'] for r in locks}
  for r in locks:assert digest(wheel/r['file'])==r['sha256']
  subprocess.run([sys.executable,'-m','pip','--isolated','--disable-pip-version-check','install','--no-index','--no-deps','--target',str(deps),'--find-links',str(wheel),*PINS],check=True)
  for r in verified:
   f=model/r['file'];url=f'https://huggingface.co/{m["repo"]}/resolve/{m["revision"]}/{r["file"]}';
   if f.exists():assert digest(f)==r['sha256'];continue
   partial=f.with_suffix(f.suffix+'.partial')
   with urllib.request.urlopen(url) as src,partial.open('xb') as dst:
    if not src.geturl().startswith('https://'):raise ValueError('non HTTPS redirect')
    while True:
     b=src.read(2**20)
     if not b:break
     dst.write(b)
   assert partial.stat().st_size==r['bytes'] and digest(partial)==r['sha256'];partial.rename(f)
 for r in verified:assert (model/r['file']).is_file() and (model/r['file']).stat().st_size==r['bytes'] and digest(model/r['file'])==r['sha256']
 for r in locks:assert (wheel/r['file']).is_file() and digest(wheel/r['file'])==r['sha256']
 print('PASS 9 pinned model source files and 6 official wheel hashes')
if __name__=='__main__':main()
