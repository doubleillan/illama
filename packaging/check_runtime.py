"""Read-only package/import check; never create a controller or load model weights."""
from pathlib import Path
import importlib,json,sys,ctypes,os
ROOT=Path(__file__).resolve().parents[1]
if ROOT not in [Path(p).resolve() for p in sys.path if p]:raise RuntimeError('Portable Python does not include the application root in sys.path')
sys.path[:0]=[str(ROOT),str(ROOT/'chat'),str(ROOT/'tools/v41/cluster'),str(ROOT/'tools')]
modules=['jinja2','markupsafe','regex','numpy','jsonschema','psutil','PIL','transformers','tokenizers','pc_connect','model_frontend','model_tokenizer','gguf_reader','illama_chat','serve.server']
result={}
for name in modules:
 m=importlib.import_module(name);result[name]=str(Path(m.__file__).resolve().relative_to(ROOT))
if os.name=='nt':
 cookie=os.add_dll_directory(str(ROOT/'runtime/cuda'))
 for name in ['cudart64_13.dll','cublas64_13.dll','cublasLt64_13.dll']:ctypes.WinDLL(str(ROOT/'runtime/cuda'/name))
print(json.dumps({'python':sys.version.split()[0],'imports':result,'cuda_dll_load':os.name=='nt','model_loaded':False}))
