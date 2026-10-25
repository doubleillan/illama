"""Small regression suite for installation boundaries; uses synthetic settings only."""
from pathlib import Path
import importlib.util,json,tempfile,unittest
spec=importlib.util.spec_from_file_location('installer',Path(__file__).with_name('install.py'))
installer=importlib.util.module_from_spec(spec);spec.loader.exec_module(installer)
class InstallationBoundaries(unittest.TestCase):
 def test_compact_registry_paths_keys_and_old_files_preserved(self):
  with tempfile.TemporaryDirectory() as temp:
   base=Path(temp);old=base/'old';data=old/'dist/connection-data';data.mkdir(parents=True)
   cfg={'profiles':{'front':{'model':'E:/models/front.gguf'},'back':{'model':'F:/models/back.gguf'}},'worker':{'key':'fixture-only'},'nodes':[]}
   p=data/'connections.json';p.write_text(json.dumps(cfg));before=p.read_bytes()
   new=base/'new';new.mkdir();copied,chat=installer.migrate_settings(old,new)
   out=json.loads((new/'connection-data/connections.json').read_text())
   self.assertEqual(p.read_bytes(),before);self.assertEqual(out['worker'],cfg['worker'])
   self.assertEqual(out['profiles']['front']['model'],'E:/models/front.gguf')
   self.assertEqual(out['profiles']['back']['engine'],str(new/'build-illama-cuda/illama.exe'))
   self.assertEqual(copied,['connections.json']);self.assertEqual(chat,old.parent/'LLM/ollama_mobile_data')
 def test_migration_requires_registry(self):
  with tempfile.TemporaryDirectory() as temp:
   with self.assertRaisesRegex(RuntimeError,'connections.json'):installer.existing_data(Path(temp))
 def test_native_weights_are_not_rebased(self):
  with tempfile.TemporaryDirectory() as temp:
   base=Path(temp);old=base/'old';data=old/'connection-data';native=data/'native-profiles';native.mkdir(parents=True)
   (data/'connections.json').write_text(json.dumps({'profiles':{'front':{},'back':{}}}))
   model=str(old/'models/keep.gguf')
   (native/'model.json').write_text(json.dumps({'args':['--native',model],'tokenizer':'E:/tokenizer','exe':'old.exe'}))
   new=base/'new';new.mkdir();installer.migrate_settings(old,new)
   cfg=json.loads((new/'connection-data/native-profiles/model.json').read_text())
   self.assertEqual(cfg['args'],['--native',model]);self.assertEqual(cfg['tokenizer'],'E:/tokenizer')
   self.assertEqual(cfg['exe'],str(new/'build-illama-cuda/illama.exe'))
if __name__=='__main__':unittest.main()
