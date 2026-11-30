"""Fetch the exact original 50-image subsets, without downloading entire archives."""
from pathlib import Path, PurePosixPath
import csv, struct, zlib, time, zipfile
from concurrent.futures import ThreadPoolExecutor
import requests
from remotezip import RemoteZip

BASE = Path(__file__).resolve().parent
DATA = BASE / 'datasets' / 'original_subsets'
URLS = {
 'mit_images': 'https://people.csail.mit.edu/tjudd/WherePeopleLook/ALLSTIMULI.zip',
 'mit_maps': 'https://people.csail.mit.edu/tjudd/WherePeopleLook/ALLFIXATIONMAPS.zip',
 'cat': 'http://saliency.mit.edu/trainSet.zip',
}

LOCAL = {URLS['mit_images']: BASE/'datasets'/'MIT1003'/'ALLSTIMULI.zip', URLS['mit_maps']: BASE/'datasets'/'MIT1003'/'ALLFIXATIONMAPS.zip', URLS['cat']: BASE/'datasets'/'CAT2000'/'trainSet.zip'}
def index(url):
    if zipfile.is_zipfile(LOCAL[url]):
        with zipfile.ZipFile(LOCAL[url]) as z: return {x.filename:x for x in z.infolist()}
    with RemoteZip(url) as z: return {x.filename:x for x in z.infolist()}

def fetch(url, info, dest):
    if dest.exists() and dest.stat().st_size==info.file_size and zlib.crc32(dest.read_bytes())==info.CRC: return
    if zipfile.is_zipfile(LOCAL[url]):
        with zipfile.ZipFile(LOCAL[url]) as z: data=z.read(info.filename)
        dest.parent.mkdir(parents=True,exist_ok=True); dest.write_bytes(data); return
    start=info.header_offset
    end=start+30+len(info.filename.encode('utf-8'))+len(info.extra)+info.compress_size+4096-1
    for attempt in range(4):
        try:
            with requests.get(url,headers={'Range':f'bytes={start}-{end}'},timeout=40,stream=True) as r:
                r.raise_for_status()
                if r.status_code!=206: raise ValueError('Server did not honor Range')
                raw=r.content
            assert raw[:4]==b'PK\x03\x04'
            name_len,extra_len=struct.unpack_from('<HH',raw,26)
            offset=30+name_len+extra_len
            payload=raw[offset:offset+info.compress_size]
            data=zlib.decompress(payload,-15) if info.compress_type==8 else payload if info.compress_type==0 else None
            if data is None or len(data)!=info.file_size or zlib.crc32(data)!=info.CRC: raise ValueError('ZIP integrity mismatch')
            dest.parent.mkdir(parents=True,exist_ok=True); dest.write_bytes(data); return
        except Exception:
            if attempt==3: raise
            time.sleep(1+attempt)

def prepare_original_subsets():
    items={}; tasks=[]
    with ThreadPoolExecutor(max_workers=3) as pool: indices=dict(zip(URLS,pool.map(index,URLS.values())))
    for dataset in ('MIT1003','CAT2000'):
        rows=list(csv.DictReader((BASE/'results_no_salicon'/dataset/'scores_per_image.csv').open(encoding='utf-8-sig')))
        items[dataset]=[]
        for row in rows:
            image_id=row['image_id']; category=row['category']
            if dataset=='MIT1003':
                name=next(n for n in indices['mit_images'] if PurePosixPath(n).parent.as_posix()=='ALLSTIMULI' and PurePosixPath(n).stem==image_id and PurePosixPath(n).suffix.lower() in ('.jpg','.jpeg','.png'))
                keys=[('mit_images',name),('mit_maps',f'ALLFIXATIONMAPS/{image_id}_fixMap.jpg'),('mit_maps',f'ALLFIXATIONMAPS/{image_id}_fixPts.jpg')]
            else:
                stem=image_id[len(category)+1:]
                keys=[('cat',next(n for n in indices['cat'] if n.startswith(f'trainSet/{folder}/{category}/{stem}.') and PurePosixPath(n).suffix.lower() in exts)) for folder,exts in [('Stimuli',('.jpg','.jpeg','.png')),('FIXATIONMAPS',('.jpg','.png')),('FIXATIONLOCS',('.mat',))]]
            paths=[]
            for key,name in keys:
                dest=DATA/dataset/name; paths.append(dest); tasks.append((URLS[key],indices[key][name],dest))
            items[dataset].append(dict(image_id=image_id,category=category,image_path=paths[0],sal_path=paths[1],fix_path=paths[2]))
    priority=['i2277207572','i2273330095','BlackWhite/053','LineDrawing/039','i1275003744']
    tasks.sort(key=lambda t:not any(x in t[1].filename for x in priority))
    with ThreadPoolExecutor(max_workers=10) as pool:
        futures=[pool.submit(fetch,*task) for task in tasks]
        for i,f in enumerate(futures,1):
            f.result()
            if i%20==0 or i==len(futures): print(f'Original subset files verified: {i}/{len(futures)}',flush=True)
    return items

if __name__=='__main__': prepare_original_subsets()

