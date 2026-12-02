"""Model-independent sequential encoder lifetime and bounded RAM-only embeddings."""
from collections import OrderedDict
from dataclasses import dataclass
import hashlib,json,struct,subprocess,threading,os,queue,atexit

_runtime_encoders={}
_runtime_encoders_lock=threading.Lock()
def track_encoder(process,request):
    # Store only module/device identity, never image payloads.
    with _runtime_encoders_lock:
        _runtime_encoders[process.pid]={'process':process,'weights':request.get('weights'),'device':request.get('device')}
def untrack_encoder(process):
    with _runtime_encoders_lock:_runtime_encoders.pop(process.pid,None)
def runtime_encoders():
    with _runtime_encoders_lock:return list(_runtime_encoders.values())

def load_mode(options):
    value=options.get('mmproj-load-mode','sequential')
    if value not in ('sequential','resident'):raise ValueError('이미지 적재 방식을 다시 선택하십시오.')
    return value

def finite_rows(data,offset,count=None):
    size=len(data)-offset if count is None else count*4
    try:
        import numpy as np
        return bool(np.isfinite(np.frombuffer(data,offset=offset,count=size//4,dtype='<f4')).all())
    except ImportError:
        import math
        return all(math.isfinite(x[0]) for x in struct.iter_unpack('<f',memoryview(data)[offset:offset+size]))


@dataclass(frozen=True)
class ImageEmbedding:
    data: bytes
    rows: int
    width: int
    nx: int
    ny: int
    image_sha256: str

    @classmethod
    def parse(cls, data, image):
        if data[:4]==b'MVE1':
            if len(data)<16:raise ValueError('Short mtmd image record')
            magic,version,d,count=struct.unpack_from('<4I',data);at=16;total=0
            if version!=1 or not 0<d<=32768 or not 0<count<=4096:raise ValueError('Invalid mtmd image header')
            for _ in range(count):
                if at+16>len(data):raise ValueError('Short mtmd chunk')
                kind,flags,n,meta=struct.unpack_from('<4I',data,at);at+=16
                if flags>3 or meta>16*1024*1024 or n>65536:raise ValueError('Invalid mtmd chunk')
                at+=meta;size=n*d*4
                if at+size>len(data):raise ValueError('Short mtmd rows')
                if not finite_rows(data,at,n*d):raise ValueError('Nonfinite mtmd embedding')
                at+=size;total+=n
            if at!=len(data) or not total:raise ValueError('Invalid mtmd record size')
            return cls(bytes(data),total,d,total,1,hashlib.sha256(image).hexdigest())
        if len(data)<20:raise ValueError('Short image embedding')
        magic,n,nx,ny,d=struct.unpack_from('<5i',data)
        if magic!=0x31455653 or not 0<n<=65536 or not 0<d<=65536 or nx<1 or ny<1 or nx*ny!=n or len(data)!=20+n*d*4:
            raise ValueError('Invalid image embedding shape')
        # Reject NaN and infinity before an engine sees the data.
        if not finite_rows(data,20):raise ValueError('Nonfinite image embedding')
        return cls(bytes(data),n,d,nx,ny,hashlib.sha256(image).hexdigest())


def _default_cache_bytes():
    raw = os.environ.get('ILLAMA_VISION_CACHE_MB', '').strip()
    if raw:
        try:
            mb = int(raw)
            if mb >= 16: return mb * 1024 * 1024
        except ValueError:
            pass
    return 1024 * 1024 * 1024


def _cache_identity_bytes(encoder_identity):
    # Share cached embeddings across sequential and resident modes when weights/device/settings match.
    clean = {k: v for k, v in encoder_identity.items() if k != 'load_mode'} if isinstance(encoder_identity, dict) else encoder_identity
    return json.dumps(clean, sort_keys=True, separators=(',', ':')).encode()


class EmbeddingRAM:
    def __init__(self,maximum_bytes=None):
        self.maximum_bytes=maximum_bytes if maximum_bytes is not None else _default_cache_bytes()
        self.entries=OrderedDict();self.bytes=0;self.lock=threading.Lock()
    def get(self,key):
        with self.lock:
            value=self.entries.get(key)
            if value is not None:self.entries.move_to_end(key)
            return value
    def put(self,key,value):
        size=sum(len(x.data) for x in value)
        if size>self.maximum_bytes:return
        with self.lock:
            old=self.entries.pop(key,None)
            if old:self.bytes-=sum(len(x.data) for x in old)
            while self.entries and self.bytes+size>self.maximum_bytes:
                _,old=self.entries.popitem(last=False);self.bytes-=sum(len(x.data) for x in old)
            self.entries[key]=tuple(value);self.bytes+=size
    def clear(self):
        with self.lock:
            count=len(self.entries);freed=self.bytes
            self.entries.clear();self.bytes=0
            return {'cleared_entries':count,'freed_bytes':freed}
    def stats(self):
        with self.lock:
            return {'entries':len(self.entries),'used_bytes':self.bytes,'limit_bytes':self.maximum_bytes}
    def image_key(self,encoder_identity,image):
        return hashlib.sha256(_cache_identity_bytes(encoder_identity)+hashlib.sha256(image).digest()).hexdigest()
    def get_image(self,encoder_identity,image):
        hit=self.get(self.image_key(encoder_identity,image))
        return hit[0] if hit else None
    def put_image(self,encoder_identity,image,artifact):
        self.put(self.image_key(encoder_identity,image),(artifact,))


class SequentialVision:
    """Owner supplies the shared inference lock; the default remains sequential."""
    def __init__(self,cache=None):
        self.cache=cache or EmbeddingRAM();self.resident=None;self.resident_key=None;self.guard=threading.RLock()
        atexit.register(self.close)
    def close(self):
        with self.guard:
            old,self.resident=self.resident,None;self.resident_key=None
            if old is not None:old.close()
    def matches(self,command,request):
        return bool(self.resident and self.resident.alive and self.resident_key==json.dumps({'command':command,'request':request},sort_keys=True))
    def ensure_resident(self,command,request,trace=lambda *_:None):
        key=json.dumps({'command':command,'request':request},sort_keys=True)
        with self.guard:
            if self.matches(command,request):return
            self.close()
            process=ResidentEncoder(command,request)
            self.resident,self.resident_key=process,key
            trace('encoder_resident_ready',{'pid':process.process.pid,'device':request.get('device')})
    def _lookup_and_dedup(self,images,encoder_identity):
        resolved=[None]*len(images)
        missing_images=[]
        missing_hashes={}
        missing_slots=[]
        for i,img in enumerate(images):
            hit=self.cache.get_image(encoder_identity,img)
            if hit is not None:
                resolved[i]=hit
            else:
                h=hashlib.sha256(img).hexdigest()
                if h not in missing_hashes:
                    missing_hashes[h]=len(missing_images)
                    missing_images.append(img)
                missing_slots.append((i,missing_hashes[h]))
        return resolved,missing_images,missing_slots
    def _validate_and_store(self,encoder_identity,missing_images,encoded):
        if len(encoded)!=len(missing_images):raise ValueError('Encoder image count differs')
        for artifact,image in zip(encoded,missing_images):
            if artifact.image_sha256!=hashlib.sha256(image).hexdigest():raise ValueError('Image identity differs')
            self.cache.put_image(encoder_identity,image,artifact)
    def prepare(self,images,encoder_identity,encode_process,unload_body,load_body,trace=lambda *_:None):
        # Identity includes encoder weights, preprocessing and output contract.
        key=hashlib.sha256(_cache_identity_bytes(encoder_identity)+b''.join(hashlib.sha256(x).digest() for x in images)).hexdigest()
        resolved,missing_images,missing_slots=self._lookup_and_dedup(images,encoder_identity)
        if encoder_identity.get('load_mode','sequential')=='resident':
            trace('load_body_begin');load_body();trace('body_loaded')
            if self.resident is None or not self.resident.alive:raise RuntimeError('함께 적재할 이미지 인코더가 준비되지 않았습니다.')
            if missing_images:
                encoded=tuple(self.resident.encode(missing_images))
                self._validate_and_store(encoder_identity,missing_images,encoded)
                for idx,m_idx in missing_slots:resolved[idx]=encoded[m_idx]
            else:trace('ram_cache_hit')
            artifacts=tuple(resolved)
            trace('encoder_retained',{'pid':self.resident.process.pid,'images':len(artifacts),'ram_bytes':sum(len(x.data) for x in artifacts)})
            return key,artifacts
        self.close()
        if missing_images:
            trace('unload_body_begin');unload_body();trace('body_unloaded')
            encoded=tuple(encode_process(missing_images))
            # encode_process must return only AFTER its process has exited.
            self._validate_and_store(encoder_identity,missing_images,encoded)
            for idx,m_idx in missing_slots:resolved[idx]=encoded[m_idx]
            trace('encoder_exited',{'images':len(missing_images),'ram_bytes':sum(len(x.data) for x in encoded)})
        else:trace('ram_cache_hit')
        artifacts=tuple(resolved)
        trace('load_body_begin');load_body();trace('body_loaded')
        return key,artifacts
    def preencode(self,images,encoder_identity,encode_process,unload_body,load_body=None,resident_runner=None,batch_size=16,trace=lambda *_:None):
        resolved,missing_images,missing_slots=self._lookup_and_dedup(images,encoder_identity)
        cached_count=len(images)-len(missing_slots)
        encoded_bytes=0
        if missing_images:
            is_resident = (encoder_identity.get('load_mode', 'sequential') == 'resident'
                           and resident_runner is not None
                           and self.matches(*resident_runner))
            if is_resident:
                encoded=[]
                for off in range(0,len(missing_images),batch_size):
                    chunk=missing_images[off:off+batch_size]
                    part=tuple(self.resident.encode(chunk))
                    self._validate_and_store(encoder_identity,chunk,part)
                    encoded.extend(part)
                encoded_bytes=sum(len(x.data) for x in encoded)
            else:
                self.close()
                trace('unload_body_begin');unload_body();trace('body_unloaded')
                if resident_runner is not None and len(missing_images)>batch_size:
                    cmd,req=resident_runner
                    temp=ResidentEncoder(cmd,req)
                    encoded=[]
                    try:
                        for off in range(0,len(missing_images),batch_size):
                            chunk=missing_images[off:off+batch_size]
                            part=tuple(temp.encode(chunk))
                            self._validate_and_store(encoder_identity,chunk,part)
                            encoded.extend(part)
                    finally:
                        temp.close()
                else:
                    encoded=list(encode_process(missing_images))
                    self._validate_and_store(encoder_identity,missing_images,encoded)
                encoded_bytes=sum(len(x.data) for x in encoded)
                trace('encoder_exited',{'images':len(missing_images),'ram_bytes':encoded_bytes,'preencode':True})
            for idx,m_idx in missing_slots:resolved[idx]=encoded[m_idx]
        else:
            trace('ram_cache_hit',{'preencode':True,'images':len(images)})
        if load_body is not None:
            trace('load_body_begin');load_body();trace('body_loaded')
        stats=self.cache.stats()
        return {
            'total':len(images),'unique_encoded':len(missing_images),'cached':cached_count,
            'ram_bytes':sum(len(x.data) for x in resolved if x is not None),
            'encoded_bytes':encoded_bytes,
            'cache_entries':stats['entries'],'cache_used_bytes':stats['used_bytes'],'cache_limit_bytes':stats['limit_bytes'],
            'model_loaded':load_body is not None,
        }


def run_encoder(command,request,images,timeout=1800):
    """One owned encoder process; stdout carries binary records, no embedding files."""
    process=subprocess.Popen(command,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,
                             creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    try:
        import standalone_layout
        standalone_layout.contain_process(process)
    except Exception:
        pass
    track_encoder(process,request)
    try:out,err=process.communicate(json.dumps(request).encode(),timeout=timeout)
    except BaseException:
        process.kill();process.communicate();raise
    finally:untrack_encoder(process)
    if process.returncode:raise RuntimeError('Image encoder failed: '+err.decode('utf-8','replace')[-2000:])
    return parse_output(out,images)

def parse_output(out,images):
    if out[:4]!=b'SVB1' or len(out)<8:raise ValueError('Invalid encoder output')
    count=struct.unpack_from('<I',out,4)[0];at=8;result=[]
    if count!=len(images):raise ValueError('Encoder output count differs')
    for image in images:
        if at+8>len(out):raise ValueError('Short encoder record')
        size=struct.unpack_from('<Q',out,at)[0];at+=8
        if size>256*1024*1024 or at+size>len(out):raise ValueError('Invalid encoder record length')
        result.append(ImageEmbedding.parse(out[at:at+size],image));at+=size
    if at!=len(out):raise ValueError('Trailing encoder output')
    return tuple(result)

def read_exact(stream,size):
    out=bytearray()
    while len(out)<size:
        chunk=stream.read(size-len(out))
        if not chunk:raise EOFError('Image encoder pipe closed')
        out.extend(chunk)
    return bytes(out)

def read_frame(stream):
    size=struct.unpack('<Q',read_exact(stream,8))[0]
    if size>256*1024*1024:raise ValueError('Image encoder frame too large')
    return read_exact(stream,size)

class ResidentEncoder:
    def __init__(self,command,request,timeout=1800):
        self.guard=threading.RLock();self.frames=queue.Queue();self.errors=bytearray();self.timeout=timeout
        self.process=subprocess.Popen([*command,'--resident'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        try:
            import standalone_layout
            standalone_layout.contain_process(self.process)
        except Exception:
            pass
        track_encoder(self.process,request)
        def output():
            try:
                while True:self.frames.put(read_frame(self.process.stdout))
            except BaseException as e:self.frames.put(e)
        def errors():
            try:
                while True:
                    data=self.process.stderr.read(1024)
                    if not data:break
                    self.errors.extend(data)
                    if len(self.errors)>8192:del self.errors[:-8192]
            except (OSError,ValueError):pass
        threading.Thread(target=output,daemon=True).start();threading.Thread(target=errors,daemon=True).start()
        try:
            self.send(request)
            if self.receive()!=b'READY':raise RuntimeError('Image encoder readiness failed')
        except BaseException:self.close();raise
    @property
    def alive(self):return self.process.poll() is None
    def send(self,value):self.process.stdin.write(json.dumps(value).encode()+b'\n');self.process.stdin.flush()
    def receive(self):
        try:value=self.frames.get(timeout=self.timeout)
        except queue.Empty:raise TimeoutError('Image encoder timed out')
        if isinstance(value,BaseException):raise RuntimeError('Image encoder exited: '+self.errors.decode('utf-8','replace')[-2000:]) from value
        if value.startswith(b'ERR:'):raise RuntimeError(value[4:].decode('utf-8','replace'))
        return value
    def encode(self,images):
        import base64
        with self.guard:
            try:
                self.send({'images':[base64.b64encode(x).decode() for x in images]})
                return parse_output(self.receive(),images)
            except BaseException:self.close();raise
    def close(self):
        with self.guard:
            p=self.process
            if p.poll() is None:
                try:self.send({'quit':True});p.wait(timeout=5)
                except (OSError,ValueError,subprocess.TimeoutExpired):
                    p.kill();p.wait(timeout=10)
            for stream in (p.stdin,p.stdout,p.stderr):
                try:stream.close()
                except (OSError,ValueError):pass
            untrack_encoder(p)
