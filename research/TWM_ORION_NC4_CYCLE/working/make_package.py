"""Rebuild one full TWM ORION NC4 archive with the complete upstream history.
Run from the source tree; QA must already have passed. Excludes only transient pycache.
"""
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED,ZIP_STORED
import os,hashlib,json,sys
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT.parent/'TWM_ORION_NC4_COMPLETE_2026-11-06.zip'

def get_files():
    for f in sorted(ROOT.rglob('*')):
        if not f.is_file() or '__pycache__' in f.parts or f.suffix=='.pyc' or f.name=='MANIFEST_SHA256.txt':continue
        yield f

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
paths=list(get_files())
manifest=''.join(f'{sha(p)}  {p.relative_to(ROOT).as_posix()}\n' for p in paths)
(ROOT/'MANIFEST_SHA256.txt').write_text(manifest)
paths.append(ROOT/'MANIFEST_SHA256.txt')
with ZipFile(OUT,'w',allowZip64=True,compression=ZIP_DEFLATED,compresslevel=1) as z:
    for p in paths:
        z.write(p,arcname=f'{ROOT.name}/{p.relative_to(ROOT).as_posix()}',compress_type=ZIP_STORED if p.suffix in ('.zip','.pt','.7z','.npz') else ZIP_DEFLATED)
with ZipFile(OUT) as z:
    bad=z.testzip();assert bad is None,bad
    names=z.namelist();assert len(names)==len(paths)
    base=ROOT.name+'/'
    rec=z.read(base+'MANIFEST_SHA256.txt').decode()
    for line in rec.splitlines():
        digest,filename=line.split('  ',1)
        assert hashlib.sha256(z.read(base+filename)).hexdigest()==digest,filename
print(json.dumps({'archive':str(OUT),'bytes':OUT.stat().st_size,'entries':len(paths),'manifest_files':len(paths)-1,'archive_sha256':sha(OUT)},indent=2))
