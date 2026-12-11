"""Download pinned VGGT-Omega 416 reproduction weights from public ModelScope."""
import hashlib
import json
from pathlib import Path
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
REPOSITORY = 'facebook/VGGT-Omega'
REVISION = '40b83ae0801ec4f55144a23cc85fda35c1915881'
FILENAME = 'vggt_omega_1b_416_reproduce.pt'
SIZE = 4576703488
SHA256 = 'e900833330eb0e570e10543e6108d0dd704fa7c8dbc32738a645987875298896'
API = 'https://modelscope.cn/api/v1/models/' + REPOSITORY


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8*1024**2), b''):
            h.update(block)
    return h.hexdigest()


def main():
    folder = ROOT/'.cache/weights/vggt-omega-modelscope416'
    report = ROOT/'reports/omega_modelscope_20261104/download.json'
    folder.mkdir(parents=True, exist_ok=True)
    report.parent.mkdir(parents=True, exist_ok=True)
    target, partial = folder/FILENAME, folder/(FILENAME+'.partial')
    record = dict(provider='modelscope', repository=REPOSITORY, revision=REVISION,
                  filename=FILENAME, expected_bytes=SIZE, expected_sha256=SHA256,
                  path=str(target), variant='416 reproduction, not 512 or text-aligned',
                  status='starting', gpu_used=False)
    start = time.time()
    try:
        with urllib.request.urlopen(API+'/repo/files?Revision='+REVISION+'&Recursive=true', timeout=60) as response:
            metadata = json.load(response)
        entry = next(x for x in metadata['Data']['Files'] if x['Path']==FILENAME)
        assert entry['Size']==SIZE and entry['Sha256']==SHA256
        (folder/'modelscope_file_metadata.json').write_text(json.dumps(entry, indent=2)+'\n')
        if target.exists():
            if target.stat().st_size!=SIZE or digest(target)!=SHA256:
                raise ValueError('Existing final checkpoint failed verification; it will not be overwritten')
        else:
            url = API+'/repo?Revision='+REVISION+'&FilePath='+FILENAME
            for attempt in range(6):
                offset = partial.stat().st_size if partial.exists() else 0
                if offset>SIZE:
                    raise ValueError('Oversized partial checkpoint retained for inspection')
                if offset==SIZE:
                    break
                headers = {'Range': 'bytes=%d-'%offset} if offset else {}
                try:
                    with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=90) as response:
                        if offset and response.status!=206:
                            raise RuntimeError('Server did not honor resume range; partial retained')
                        if response.status==206:
                            assert response.headers['Content-Range'].startswith('bytes %d-'%offset)
                            assert response.headers['Content-Range'].endswith('/%d'%SIZE)
                        last = time.monotonic()
                        with partial.open('ab' if offset else 'wb') as stream:
                            while True:
                                block = response.read(8*1024**2)
                                if not block:
                                    break
                                stream.write(block)
                                offset += len(block)
                                if offset>SIZE:
                                    raise ValueError('Download exceeded pinned size')
                                if time.monotonic()-last>20:
                                    stream.flush()
                                    record.update(status='downloading', downloaded_bytes=offset)
                                    report.write_text(json.dumps(record, indent=2)+'\n')
                                    print('DOWNLOAD', offset, '/', SIZE, flush=True)
                                    last = time.monotonic()
                    if partial.stat().st_size!=SIZE:
                        raise OSError('Incomplete response')
                    break
                except (OSError, TimeoutError):
                    if attempt==5:
                        raise
                    print('Download interrupted; resumable retry', attempt+2, flush=True)
                    time.sleep(min(2**attempt, 16))
            if partial.stat().st_size!=SIZE or digest(partial)!=SHA256:
                raise ValueError('Downloaded checkpoint failed pinned size/SHA256; partial retained')
            partial.rename(target)
        for name in ['README.md', 'LICENSE.txt']:
            with urllib.request.urlopen(API+'/repo?Revision='+REVISION+'&FilePath='+name, timeout=60) as response:
                (folder/name).write_bytes(response.read())
        record.update(status='downloaded_verified', bytes=target.stat().st_size, sha256=SHA256,
                      elapsed_seconds=time.time()-start)
    except BaseException as error:
        record.update(status='failed', error_type=type(error).__name__, elapsed_seconds=time.time()-start)
        report.write_text(json.dumps(record, indent=2)+'\n')
        raise
    report.write_text(json.dumps(record, indent=2)+'\n')
    print(json.dumps(record, indent=2), flush=True)


if __name__=='__main__':
    main()
