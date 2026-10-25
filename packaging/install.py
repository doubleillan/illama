"""Install a complete release in illama; preserve model paths and back up replaced files."""
from pathlib import Path
import argparse,datetime,hashlib,json,os,shutil,subprocess,sys,tempfile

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
 old=old.resolve();source=existing_data(old);dest=root/'connection-data';dest.mkdir(exist_ok=True)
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
  if folder==root/'models':continue
  if folder.is_dir():locations.append({'old':str(folder),'new':'models/'+label})
 if locations:
  (dest/'model-locations.json').write_text(json.dumps({'locations':locations},ensure_ascii=False,indent=2),encoding='utf-8');copied.append('model-locations.json')
 chat=old.parent/'LLM/ollama_mobile_data'
 old_runtime=old/'runtime-config.json'
 if old_runtime.is_file():
  previous=json.loads(old_runtime.read_text(encoding='utf-8-sig'))
  chat=Path(previous.get('chat_data') or chat)
 return copied,chat

def active_processes(root):
 if os.name!='nt':return []
 code="$ErrorActionPreference='Stop'; [Console]::OutputEncoding=[System.Text.UTF8Encoding]::new($false); @(Get-CimInstance Win32_Process | Where-Object { $_.Name -match 'python|illama|ds41_cluster' } | Select-Object ProcessId,ExecutablePath,CommandLine) | ConvertTo-Json -Compress"
 run=subprocess.run(['powershell','-NoProfile','-Command',code],capture_output=True,encoding='utf-8',errors='replace',creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0),check=True)
 rows=json.loads(run.stdout) if run.stdout.strip() else []
 if isinstance(rows,dict):rows=[rows]
 needle=str(root).lower();active=[]
 for row in rows or []:
  if row['ProcessId']==os.getpid():continue
  if needle in (row.get('ExecutablePath') or '').lower() or needle in (row.get('CommandLine') or '').lower():active.append(row['ProcessId'])
 return active

def is_installation(root):
 return any((root/rel).is_file() for rel in ['illama.py','tools/v41/cluster/pc_connect.py','dist/client/pc_connect.py'])

def put(source,target):
 """Replace directory entries atomically, without modifying another hard link's contents."""
 target.parent.mkdir(parents=True,exist_ok=True)
 fd,name=tempfile.mkstemp(prefix='.illama-install-',dir=target.parent);os.close(fd)
 temporary=Path(name)
 try:shutil.copy2(source,temporary);os.replace(temporary,target)
 finally:temporary.unlink(missing_ok=True)

def install(bundle,root,old=None):
 bundle=bundle.resolve();root=root.expanduser().resolve()
 manifest=verify(bundle)
 occupied=root.exists() and any(root.iterdir())
 if occupied and not is_installation(root):raise RuntimeError('The destination is not empty and is not an illama installation: '+str(root))
 if root==Path(root.anchor) or root.is_relative_to(bundle):raise RuntimeError('Unsafe installation destination.')
 if occupied and old is None:
  try:existing_data(root);old=root
  except RuntimeError:pass
 if old:
  old=old.expanduser().resolve()
  if old!=root and (root.is_relative_to(old) or old.is_relative_to(root)):raise RuntimeError('Installation folders must not be nested.')
  existing_data(old)
  # Validate imported settings before modifying program files.
  settings=json.loads((existing_data(old)/'connections.json').read_text(encoding='utf-8-sig'))
  if not isinstance(settings,dict) or set(settings.get('profiles',{}))!={'front','back'}:raise RuntimeError('Invalid existing PC settings.')
 root.parent.mkdir(parents=True,exist_ok=True)
 required=sum((bundle/'app'/rel).stat().st_size for rel in manifest['files'])
 backup_bytes=sum((root/rel).stat().st_size for rel in manifest['files'] if (root/rel).is_file()) if occupied else 0
 if shutil.disk_usage(root.parent).free<required+backup_bytes+512*1024**2:raise RuntimeError('Not enough free space for the application and backup.')
 # Resolve all paths before any application change. The payload never owns model/user data directories.
 for rel in manifest['files']:
  target=(root/rel).resolve()
  if not target.is_relative_to(root) or Path(rel).parts[0] in {'models','connection-data','chat-data'}:raise RuntimeError('Unsafe application path: '+rel)
 if occupied:
  active=active_processes(root)
  if active:raise RuntimeError('Close illama on this PC before installing. Active PIDs: '+str(active))
 root.mkdir(exist_ok=True)
 backup=root/'connection-data/updates'/('full-'+datetime.datetime.now().strftime('%Y%m%d-%H%M%S-%f')) if occupied else None
 configs={root/'runtime-config.json',root/'installation-receipt.json',root/'connection-data/connections.json',root/'connection-data/model-locations.json'}
 configs.update((root/'connection-data/native-profiles').glob('*.json'))
 if old:configs.update(root/'connection-data/native-profiles'/p.name for p in (existing_data(old)/'native-profiles').glob('*.json'))
 for target in configs:
  if not target.resolve().is_relative_to(root):raise RuntimeError('Unsafe configuration path: '+str(target))
 overwritten={};new_files=[];changed=[]
 for target in [*(root/rel for rel in manifest['files']),*configs]:
  if target.exists():
   if backup:
    saved=backup/'files'/target.relative_to(root);saved.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(target,saved)
    if digest(saved)!=digest(target):raise RuntimeError('Backup hash mismatch: '+str(target))
    overwritten[target]=saved
  else:new_files.append(target)
 copied=[];chat=root/'chat-data'
 try:
  for rel in manifest['files']:
   target=root/rel;changed.append(target);put(bundle/'app'/rel,target)
   if digest(target)!=manifest['files'][rel]:raise RuntimeError('Installed hash mismatch: '+rel)
  if old:copied,chat=migrate_settings(old,root)
  elif (root/'runtime-config.json').is_file():chat=Path(json.loads((root/'runtime-config.json').read_text(encoding='utf-8-sig')).get('chat_data') or chat)
  (root/'runtime-config.json').write_text(json.dumps({'chat_data':str(chat)},ensure_ascii=False,indent=2),encoding='utf-8')
  preflight=check_runtime(root)
 except Exception:
  # Undo only exact application/configuration files recorded above, never scan or delete model files.
  if backup:
   for target,saved in overwritten.items():put(saved,target)
  for target in new_files:
   if target.is_file() and target.resolve().is_relative_to(root):target.unlink()
  raise
 receipt={'version':manifest['version'],'installed_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'root':str(root),
  'engine_sha256':manifest['engine_sha256'],'backup':str(backup) if backup else None,'settings_from':str(old) if old else None,'settings_copied':copied,'chat_data':str(chat),
  'runtime_preflight':preflight,'model_files_moved':False,'server_started':False,'remote_installation_verified':False,'real_model_inference_tested':False}
 (root/'installation-receipt.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding='utf-8')
 if backup:(backup/'receipt.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding='utf-8')
 return receipt

def check_runtime(root):
 # The portable launcher always uses the included interpreter and its ABI-matched packages.
 python=root/'runtime/python/python.exe'
 proc=subprocess.run([str(python),'-B',str(root/'packaging/check_runtime.py')],cwd=root,capture_output=True,encoding='utf-8',errors='replace',creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
 if proc.returncode:raise RuntimeError('Runtime preflight failed: '+proc.stdout[-2000:]+proc.stderr[-2000:])
 return json.loads(proc.stdout)

def main():
 p=argparse.ArgumentParser();p.add_argument('--bundle',type=Path,default=Path(__file__).resolve().parent);p.add_argument('--root',type=Path,default=Path.home()/'AI/illama');p.add_argument('--migrate',type=Path);p.add_argument('--verify-only',action='store_true');a=p.parse_args()
 if a.verify_only:print(json.dumps({'verified':True,'version':verify(a.bundle)['version']}));return
 if not a.root:p.error('--root is required')
 print(json.dumps(install(a.bundle,a.root,a.migrate),ensure_ascii=False,indent=2))
if __name__=='__main__':
 try:main()
 except Exception as e:print('Installation stopped: '+str(e),file=sys.stderr);sys.exit(1)
