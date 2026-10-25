import hashlib
import io
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch
import stage_weights as S

FIXTURE=Path(r'C:\Users\yy200\AI\illama\test-output\mini-mixed.gguf')

class DownloadTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(dir=Path(__file__).parent)
        self.root=Path(self.temp.name)
        self.info=dict(local=str(FIXTURE),bytes=FIXTURE.stat().st_size,sha256=S.file_sha(FIXTURE))
    def tearDown(self): self.temp.cleanup()
    def test_exact_selected_tensors_resume_and_identity(self):
        plan=S.make_plan(self.info,0,3,chunk_bytes=65536)
        S.download(plan,self.root,max_jobs=5)
        first=(self.root/'chunks.jsonl').read_bytes()
        S.download(plan,self.root)
        self.assertTrue((self.root/'chunks.jsonl').read_bytes().startswith(first))
        out=self.root/plan['output_name']; meta,_,tensors,start=S.parse(S.Source(dict(local=str(out),bytes=out.stat().st_size)))
        self.assertEqual(meta['illama.stage.source_sha256'],self.info['sha256'])
        self.assertEqual(meta['strata.v41.partial_layers'],[0,1,2])
        self.assertNotIn('output.weight',[t['name'] for t in tensors])
        self.assertFalse(any(t['name'].startswith('blk.3.') for t in tensors))
        with FIXTURE.open('rb') as source,out.open('rb') as compact:
            for t in plan['tensors']:
                source.seek(t['source_offset']); compact.seek(start+t['offset'])
                self.assertEqual(source.read(t['bytes']),compact.read(t['bytes']))
        receipt=json.loads(out.with_suffix('.gguf.stage.json').read_text())
        self.assertEqual(receipt['file_sha256'],S.file_sha(out))
        S.download(plan,self.root)  # Idempotent completed run.
    def test_corrupt_resume_fails_preserving_partial(self):
        plan=S.make_plan(self.info,0,3,65536); S.download(plan,self.root,max_jobs=1)
        p=self.root/(plan['output_name']+'.partial')
        with p.open('r+b') as f: f.seek(plan['jobs'][0]['offset']); b=f.read(1); f.seek(-1,1); f.write(bytes([b[0]^1]))
        before=S.file_sha(p)
        with self.assertRaisesRegex(ValueError,'checksum'): S.download(plan,self.root)
        self.assertEqual(before,S.file_sha(p))
    def test_back_has_no_embedding(self):
        plan=S.make_plan(self.info,3,6)
        names=[t['name'] for t in plan['tensors']]
        self.assertIn('output.weight',names); self.assertNotIn('token_embd.weight',names)
        self.assertFalse(any(n.startswith('blk.2.') for n in names))
    def test_range_response_and_part_boundary(self):
        blob=b'abcdefghij'; requested=[]
        info=dict(repo='test/model',revision='a'*40,bytes=10,parts=[dict(path='a',start=0,size=4),dict(path='b',start=4,size=6)])
        class Response(io.BytesIO):
            status=206
            def __init__(self,data,header): super().__init__(data); self.headers={'Content-Range':header}
        def get(req,timeout):
            lo,hi=map(int,req.headers['Range'][6:].split('-')); part='a' if '/a?' in req.full_url else 'b'
            base,size=(0,4) if part=='a' else (4,6); requested.append((part,lo,hi))
            return Response(blob[base+lo:base+hi+1],f'bytes {lo}-{hi}/{size}')
        with patch.object(S.urllib.request,'urlopen',get): self.assertEqual(S.Source(info).read(2,6),b'cdefgh')
        self.assertEqual(requested,[('a',2,3),('b',0,3)])
        bad=Response(b'huge','bytes 0-3/4'); bad.status=200
        with patch.object(S.urllib.request,'urlopen',return_value=bad):
            with self.assertRaisesRegex(ValueError,'ignored'): S.Source(info).read(0,2)
    def test_changed_plan_rejected(self):
        plan=S.make_plan(self.info,0,3); plan['lo']=1
        with self.assertRaisesRegex(ValueError,'plan changed'): S.download(plan,self.root)

if __name__=='__main__': unittest.main()
