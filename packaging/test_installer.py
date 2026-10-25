"""Small regression suite for installation boundaries; uses synthetic settings only."""
from pathlib import Path
import importlib.util,json,tempfile,unittest
from unittest.mock import patch
spec=importlib.util.spec_from_file_location('installer',Path(__file__).with_name('install.py'))
installer=importlib.util.module_from_spec(spec);spec.loader.exec_module(installer)
class InstallationBoundaries(unittest.TestCase):
 def tiny_bundle(self,base):
  bundle=base/'bundle';app=bundle/'app';app.mkdir(parents=True)
  files={'illama.py':'new application','unified_ui.py':'new UI'}
  for rel,text in files.items():(app/rel).write_text(text)
  (bundle/'manifest.json').write_text(json.dumps({'version':'fixture','engine_sha256':'fixture','files':{rel:installer.digest(app/rel) for rel in files}}))
  return bundle
 def existing(self,base):
  root=base/'illama';data=root/'dist/connection-data';data.mkdir(parents=True)
  (root/'dist/client').mkdir();(root/'dist/client/pc_connect.py').write_text('old compact manager')
  (root/'illama.py').write_text('old application')
  (root/'models').mkdir();weight=root/'models/deepseek.gguf';weight.write_bytes(b'preserve model bytes')
  (data/'connections.json').write_text(json.dumps({'profiles':{'front':{'model':str(weight)},'back':{'model':'E:/back.gguf'}},'worker':{'key':'fixture-key'}}))
  return root,weight
 def test_same_illama_path_keeps_models_and_backs_up_program(self):
  with tempfile.TemporaryDirectory() as temp:
   base=Path(temp);bundle=self.tiny_bundle(base);root,weight=self.existing(base)
   with patch.object(installer,'active_processes',return_value=[]),patch.object(installer,'check_runtime',return_value={'ok':True}):receipt=installer.install(bundle,root)
   self.assertEqual(root.name,'illama');self.assertEqual(weight.read_bytes(),b'preserve model bytes')
   self.assertEqual((root/'illama.py').read_text(),'new application')
   self.assertEqual((Path(receipt['backup'])/'files/illama.py').read_text(),'old application')
   cfg=json.loads((root/'connection-data/connections.json').read_text())
   self.assertEqual(cfg['profiles']['front']['model'],str(weight));self.assertEqual(cfg['worker']['key'],'fixture-key')
 def test_running_installation_is_not_changed(self):
  with tempfile.TemporaryDirectory() as temp:
   base=Path(temp);bundle=self.tiny_bundle(base);root,weight=self.existing(base)
   with patch.object(installer,'active_processes',return_value=[123]):
    with self.assertRaisesRegex(RuntimeError,'Active PIDs'):installer.install(bundle,root)
   self.assertEqual((root/'illama.py').read_text(),'old application');self.assertFalse((root/'connection-data').exists())
 def test_failed_runtime_restores_old_program_and_removes_only_new_files(self):
  with tempfile.TemporaryDirectory() as temp:
   base=Path(temp);bundle=self.tiny_bundle(base);root,weight=self.existing(base)
   with patch.object(installer,'active_processes',return_value=[]),patch.object(installer,'check_runtime',side_effect=RuntimeError('fixture runtime failure')):
    with self.assertRaisesRegex(RuntimeError,'fixture runtime failure'):installer.install(bundle,root)
   self.assertEqual((root/'illama.py').read_text(),'old application');self.assertFalse((root/'unified_ui.py').exists())
   self.assertEqual(weight.read_bytes(),b'preserve model bytes');self.assertTrue((root/'dist/connection-data/connections.json').exists())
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
