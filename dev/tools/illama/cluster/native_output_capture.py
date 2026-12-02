"""Explicitly armed one-request output capture. Never stores prompts or schemas."""
from pathlib import Path
import json, os, time, uuid

class OutputCapture:
    def __init__(self, folder, record):
        self.folder=folder; self.count=0; self.size=0; self.closed=False
        self.max_tokens=record.get('max_tokens',16384); self.max_bytes=8*1024*1024
        self.tokens=(folder/'tokens.jsonl').open('xb',buffering=0)
        self.raw=(folder/'raw-output.txt').open('xb',buffering=0)
        self.event({'event':'started','time':time.time(),'max_tokens':self.max_tokens})
    def event(self, value):
        self.tokens.write((json.dumps(value,ensure_ascii=True)+'\n').encode())
    def token(self, token, tokenizer):
        raw=tokenizer.token_bytes(token)
        if self.count>=self.max_tokens or self.size+len(raw)>self.max_bytes:
            raise RuntimeError('One-time output capture limit reached; captured prefix preserved.')
        self.event({'event':'token','n':self.count,'id':token})
        self.raw.write(raw);self.count+=1;self.size+=len(raw)
    def finish(self, done, error=None):
        if self.closed:return
        self.closed=True
        try:self.event({'event':'closed','time':time.time(),'tokens':self.count,'bytes':self.size,'engine_done':done,'error_type':error})
        finally:self.raw.close();self.tokens.close()

def begin(data, body):
    nonce=body.get('illama_capture_output')
    if nonce is None:return None
    if not isinstance(nonce,str) or not 16<=len(nonce)<=128:
        raise ValueError('Invalid one-time output capture ID.')
    folder=Path(data)/'native-output-capture';arm=folder/'arm.json'
    try:record=json.loads(arm.read_text(encoding='utf8'))
    except FileNotFoundError:raise ValueError('One-time output capture is not armed.') from None
    if record.get('nonce')!=nonce or not time.time()<record.get('expires_at',0):
        raise ValueError('One-time output capture is expired or does not match.')
    limit=record.get('max_tokens',16384)
    if type(limit) is not int or not 1<=limit<=1048576:raise ValueError('Invalid capture token limit.')
    run=folder/('capture-'+uuid.uuid4().hex);run.mkdir()
    # Rename removes the arm atomically. A second matching request cannot record.
    os.replace(arm,run/'authorization.json')
    return OutputCapture(run,record)