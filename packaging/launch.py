"""Use the portable release without depending on the system Python installation."""
from pathlib import Path
import json,os,runpy,sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
config=ROOT/'runtime-config.json'
settings=json.loads(config.read_text(encoding='utf-8-sig')) if config.is_file() else {}
os.environ.setdefault('ILLAMA_CHAT_DATA',str(settings.get('chat_data') or ROOT/'chat-data'))
os.environ['PATH']=os.pathsep.join([str(ROOT/'runtime/cuda'),str(ROOT/'runtime/python'),os.environ.get('PATH','')])
sys.argv=[str(ROOT/'start_illama.py'),*sys.argv[1:]]
runpy.run_path(str(ROOT/'start_illama.py'),run_name='__main__')
