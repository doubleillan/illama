"""Install a complete release into a new directory. Never stop services or move weights."""
from pathlib import Path
import argparse,datetime,hashlib,json,os,shutil,subprocess,sys

def digest(path):
 with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def verify(bundle):
 manifest=json.loads((bundle/'manifest.json').read_text(encoding='utf-8'))
 app=(bundle/'app').resolve()
 for rel,h in manifest['files'].items():
  p=(app/rel).resolve()
  if not p.is_relative_to(app) or not p.is_file() or digest(p)!=h:raise RuntimeError('Integrity failure: '+rel)
 return manifest

def existing_data(root):
 for rel in ['connection-data','dist/connection-data']:
  p=root/rel
  if (p/'connections.json').is_file():return p
 raise RuntimeError('Existing connections.json was not found in the selected installation.')

def migrate_settings(old,root):
 old=old.resolve();source=existing_data(old);dest=root/'connection-data';dest.mkdir()
 config=json.loads((source/'connections.json').read_text(encoding='utf-8-sig'))
 if not isinstance(config,dict) or set(config.get('profiles',{}))!={'front','back'}:raise RuntimeError('Invalid existing PC settings.')
 for profile in config['profiles'].values():
  profile['engine']=str(root/'build-illama-cuda/illama.exe')
  profile['prefix-dir']=str(dest/'prefixes')
 (dest/'connections.json').write_text(json.dumps(config,ensure_ascii=False,indent=2),encoding='utf-8')
 copied=['connections.json']
 for p in (source/'native-profiles').glob('*.json'):
  if p.is_symlink():raise RuntimeError('Refusing linked configuration: '+p.name)
  cfg=json.loads(p.read_text(encoding='utf-8-sig'))
  if not isinstance(cfg,dict) or not isinstance(cfg.get('args'),list):raise RuntimeError('Invalid native profile: '+p.name)
  cfg['exe']=str(root/'build-illama-cuda/illama.exe');cfg['cwd']=str(root)
  cfg['lib_dirs']=[str(root/'runtime/cuda'),str(root/'build-illama-cuda')]
  # Model, tokenizer, MTP and pack paths remain at their original locations.
  out=dest/'native-profiles'/p.name;out.parent.mkdir(exist_ok=True)
  out.write_text(json.dumps(cfg,ensure_ascii=False,indent=2),encoding='utf-8');copied.append('native-profiles/'+p.name)
 # Legacy model roots stay discoverable even when the new application lives elsewhere.
 locations=[]
 old_rules=source/'model-locations.json'
 if old_rules.is_file():locations=json.loads(old_rules.read_text(encoding='utf-8-sig')).get('locations',[])
 for folder,label in [(old/'models','previous-install'),(old.parent/'Strata/model-data','legacy-strata'),(old.parent/'kllama.cpp/models','legacy-kllama'),(old.parent/'llama.cpp/models','legacy-llama')]:
  if folder.is_dir():locations.append({'old':str(folder),'new':'models/'+label})
 if locations:
  (dest/'model-locations.json').write_text(json.dumps({'locations':locations},ensure_ascii=False,indent=2),encoding='utf-8');copied.append('model-locations.json')
 chat=old.parent/'LLM/ollama_mobile_data'
 old_runtime=old/'runtime-config.json'
 if old_runtime.is_file():
  previous=json.loads(old_runtime.read_text(encoding='utf-8-sig'))
  chat=Path(previous.get('chat_data') or chat)
 return copied,chat

def install(bundle,root,old=None):
 bundle=bundle.resolve();root=root.expanduser().resolve()
 manifest=verify(bundle)
 if root.exists() and any(root.iterdir()):raise RuntimeError('The destination is not empty. Choose a NEW installation folder: '+str(root))
 if root==Path(root.anchor) or root.is_relative_to(bundle):raise RuntimeError('Unsafe installation destination.')
 if old:
  old=old.expanduser().resolve()
  if root.is_relative_to(old) or old.is_relative_to(root):raise RuntimeError('New and old installation folders must be separate.')
  existing_data(old)
 root.parent.mkdir(parents=True,exist_ok=True)
 required=sum((bundle/'app'/rel).stat().st_size for rel in manifest['files'])
 if shutil.disk_usage(root.parent).free<required+512*1024**2:raise RuntimeError('Not enough free space for the application.')
 root.mkdir(exist_ok=True)
 # A failed attempt is retained for diagnosis. No deletion, process termination or rollback of user files.
 for rel in manifest['files']:
  source=bundle/'app'/rel;target=root/rel;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,target)
  if digest(target)!=manifest['files'][rel]:raise RuntimeError('Installed hash mismatch: '+rel)
 copied=[];chat=root/'chat-data'
 if old:copied,chat=migrate_settings(old,root)
 (root/'runtime-config.json').write_text(json.dumps({'chat_data':str(chat)},ensure_ascii=False,indent=2),encoding='utf-8')
 # The portable launcher always uses the included interpreter and its ABI-matched packages.
 python=root/'runtime/python/python.exe'
 proc=subprocess.run([str(python),'-B',str(root/'packaging/check_runtime.py')],cwd=root,capture_output=True,encoding='utf-8',errors='replace',creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
 if proc.returncode:raise RuntimeError('Runtime preflight failed: '+proc.stdout[-2000:]+proc.stderr[-2000:])
 receipt={'version':manifest['version'],'installed_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'root':str(root),
  'engine_sha256':manifest['engine_sha256'],'settings_from':str(old) if old else None,'settings_copied':copied,'chat_data':str(chat),
  'runtime_preflight':json.loads(proc.stdout),'model_files_moved':False,'server_started':False,'remote_installation_verified':False,'real_model_inference_tested':False}
 (root/'installation-receipt.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding='utf-8')
 return receipt

def main():
 p=argparse.ArgumentParser();p.add_argument('--bundle',type=Path,default=Path(__file__).resolve().parent);p.add_argument('--root',type=Path);p.add_argument('--migrate',type=Path);p.add_argument('--verify-only',action='store_true');a=p.parse_args()
 if a.verify_only:print(json.dumps({'verified':True,'version':verify(a.bundle)['version']}));return
 if not a.root:p.error('--root is required')
 print(json.dumps(install(a.bundle,a.root,a.migrate),ensure_ascii=False,indent=2))
if __name__=='__main__':
 try:main()
 except Exception as e:print('Installation stopped: '+str(e),file=sys.stderr);sys.exit(1)
