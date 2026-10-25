"""Build the offline Windows distribution from this source tree and verified runtime inputs."""
from pathlib import Path
import argparse,hashlib,importlib.metadata as metadata,json,os,shutil,subprocess,sys,zipfile
from packaging.requirements import Requirement
from packaging.markers import default_environment
from packaging.utils import canonicalize_name

ROOT=Path(__file__).resolve().parents[1]
VERSION=json.loads((ROOT/'release/provenance.json').read_text())['version']
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def copy(source,dest):dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,dest)
def copy_tree(source,dest,skip=()):
 for b,ds,fs in os.walk(source):
  ds[:]=[d for d in ds if d not in {'.git','__pycache__','node_modules',*skip}]
  for name in fs:
   p=Path(b)/name
   if p.suffix in {'.pyc','.pyo'}:continue
   copy(p,dest/p.relative_to(source))
def runtime_packages(destination):
 env=default_environment();env['extra']=''
 queue=['numpy','transformers','tokenizers','jinja2','markupsafe','regex','psutil','Pillow','jsonschema','referencing']
 try:metadata.distribution('pypdf');queue.append('pypdf')
 except metadata.PackageNotFoundError:
  try:metadata.distribution('PyPDF2');queue.append('PyPDF2')
  except metadata.PackageNotFoundError:pass
 done={}
 while queue:
  name=canonicalize_name(queue.pop())
  if name in done:continue
  dist=metadata.distribution(name);done[name]=dist.version
  for text in dist.requires or []:
   req=Requirement(text)
   if req.marker and not req.marker.evaluate(env):continue
   other=metadata.distribution(req.name)
   if req.specifier and other.version not in req.specifier:raise RuntimeError('Installed dependency conflict: '+text+' (found '+other.version+')')
   queue.append(req.name)
  base=Path(dist.locate_file('')).resolve()
  for f in dist.files or []:
   p=Path(dist.locate_file(f)).resolve()
   if not p.is_file() or not p.is_relative_to(base) or p.suffix in {'.pyc','.pyo'} or '__pycache__' in p.parts:continue
   copy(p,destination/p.relative_to(base))
 return dict(sorted(done.items()))
def main():
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--engine',type=Path,required=True);p.add_argument('--python-root',type=Path,required=True);p.add_argument('--cuda-dir',type=Path,required=True);p.add_argument('--fallback-packages',type=Path);a=p.parse_args()
 if sys.version_info[:2]!=(3,11):raise RuntimeError('Run the packager using CPython 3.11 x64; its installed dependency closure is bundled.')
 out=a.output.resolve()
 if out.exists():raise RuntimeError('Output must not already exist: '+str(out))
 out.mkdir(parents=True);bundle=out/'bundle';app=bundle/'app';app.mkdir(parents=True)
 # Application files only. C++/CUDA source is distributed separately in Git and a source archive.
 for rel in ['chat','serve','tools/v41/cluster','runtime/native-data','third_party/python']:
  copy_tree(ROOT/rel,app/rel)
 for rel in ['illama.py','start_illama.py','unified_ui.py','diagnostics.py','illama 실행.cmd','README.md','LICENSE']:
  copy(ROOT/rel,app/rel)
 (app/'packaging').mkdir()
 for name in ['launch.py','check_runtime.py']:copy(ROOT/'packaging'/name,app/'packaging'/name)
 for name in ['gguf_reader.py','strata_tokenizer.py','gguf_writer.py']:copy(ROOT/'tools'/name,app/'tools'/name)
 for path in (ROOT/'docs').glob('ILLAMA*.md'):copy(path,app/'docs'/path.name)
 copy(a.engine,app/'build-illama-cuda/illama.exe')
 expected=json.loads((ROOT/'release/provenance.json').read_text())['engine_sha256']
 if sha(a.engine)!=expected:raise RuntimeError('Engine differs from release provenance. Update and verify provenance explicitly before packaging.')
 for name in ['cudart64_13.dll','cublas64_13.dll','cublasLt64_13.dll']:
  copy(a.cuda_dir/'bin/x64'/name,app/'runtime/cuda'/name)
 for rel in ['EULA.txt']:
  copy(a.cuda_dir/rel,app/'licenses/NVIDIA-CUDA-EULA.txt')
 copy(ROOT/'LICENSE',app/'licenses/illama-MIT.txt');copy(ROOT/'deps/kllama/LICENSE',app/'licenses/llama.cpp-MIT.txt')
 python=app/'runtime/python'
 for name in ['python.exe','pythonw.exe','python3.dll','python311.dll','vcruntime140.dll','vcruntime140_1.dll','LICENSE.txt']:
  copy(a.python_root/name,python/name)
 copy_tree(a.python_root/'DLLs',python/'DLLs')
 copy_tree(a.python_root/'Lib',python/'Lib',{'site-packages','test','tests','idlelib','tkinter','turtledemo','ensurepip'})
 packages=runtime_packages(python/'Lib/site-packages')
 if a.fallback_packages:copy_tree(a.fallback_packages,app/'third_party/python')
 # A trailing separator matters: Windows CPython 3.11 strips the last bare '..' otherwise.
 (python/'python311._pth').write_text('Lib\nDLLs\nLib/site-packages\n../../\n../../third_party/python\n',encoding='ascii')
 copy(a.python_root/'LICENSE.txt',app/'licenses/Python-3.11.txt')
 copy(ROOT/'packaging/install.py',bundle/'install.py')
 (bundle/'설치.cmd').write_text('@echo off\r\nchcp 65001 >nul\r\nset "PYTHONUTF8=1"\r\n"%~dp0app\\runtime\\python\\python.exe" -B "%~dp0install.py" --bundle "%~dp0." %*\r\npause\r\n',encoding='utf-8')
 copy(ROOT/'README.md',bundle/'README.md')
 manifest={'version':VERSION,'engine_sha256':sha(a.engine),'cuda_architectures':['120'],'python_packages':packages,
  'files':{p.relative_to(app).as_posix():sha(p) for p in sorted(app.rglob('*')) if p.is_file()}}
 (bundle/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
 (ROOT/'release/python-runtime-lock.txt').write_text('\n'.join(k+'=='+v for k,v in packages.items())+'\n')
 name='illama-'+VERSION+'-windows-x64-sm120'
 archive=out/(name+'.zip')
 with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
  for f in sorted(bundle.rglob('*')):
   if f.is_file():z.write(f,f.relative_to(bundle).as_posix())
 with zipfile.ZipFile(archive) as z:
  if z.testzip():raise RuntimeError('ZIP CRC failure')
 csc=Path(os.environ.get('WINDIR',r'C:\Windows'))/'Microsoft.NET/Framework64/v4.0.30319/csc.exe'
 installer=out/(name+'-setup.exe')
 subprocess.run([str(csc),'/nologo','/target:winexe','/platform:x64','/optimize+',
  '/reference:System.Windows.Forms.dll','/reference:System.Drawing.dll','/reference:System.IO.Compression.dll','/reference:System.IO.Compression.FileSystem.dll',
  '/resource:'+str(archive)+',illama.package.zip','/out:'+str(installer),str(ROOT/'packaging/Installer.cs')],check=True)
 receipt={'version':VERSION,'files':len(manifest['files']),'uncompressed_bytes':sum((app/f).stat().st_size for f in manifest['files']),
  'artifacts':{x.name:{'bytes':x.stat().st_size,'sha256':sha(x)} for x in [archive,installer]},'real_model_inference_tested':False,'remote_installation_verified':False}
 (out/'package-receipt.json').write_text(json.dumps(receipt,indent=2))
 print(json.dumps(receipt,indent=2))
if __name__=='__main__':main()
