"""Install a hash-verified CPU tokenizer into the D-drive task tools only."""
import hashlib
import importlib
import json
import os
from pathlib import Path
import sys
import urllib.request
import zipfile

VERSION='0.22.1'
ROOT=Path(__file__).resolve().parents[4]
INSTALL=ROOT/'.tools/lib'/f'tokenizers-{VERSION}'
WHEELS=ROOT/'.tools/wheels'


def digest(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def verify():
    manifest=json.loads((INSTALL/'installation.json').read_text(encoding='utf-8'))
    if manifest['version']!=VERSION:raise ValueError('Tokenizer version mismatch')
    for name,expected in manifest['files'].items():
        path=(INSTALL/name).resolve()
        if not path.is_relative_to(INSTALL.resolve()) or digest(path)!=expected:
            raise ValueError('Tokenizer installed file differs')
    return manifest


def install():
    if (INSTALL/'installation.json').exists():
        verify();print('Pinned CPU tokenizer already verified');return
    if INSTALL.exists() and any(INSTALL.iterdir()):raise FileExistsError('Partial dependency directory; refusing overwrite')
    name=f'tokenizers-{VERSION}-cp39-abi3-win_amd64.whl'
    request=urllib.request.Request(f'https://pypi.org/pypi/tokenizers/{VERSION}/json',headers={'User-Agent':'course-PCFG-research'})
    with urllib.request.urlopen(request,timeout=45) as response:metadata=json.load(response)
    entry=next(row for row in metadata['urls'] if row['filename']==name)
    WHEELS.mkdir(parents=True,exist_ok=True);archive=WHEELS/name
    if not archive.exists():
        with urllib.request.urlopen(entry['url'],timeout=60) as incoming,archive.open('wb') as saved:
            while block:=incoming.read(1024*1024):saved.write(block)
    if digest(archive)!=entry['digests']['sha256']:raise ValueError('Official wheel SHA256 mismatch')
    files={}
    INSTALL.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(archive) as package:
        for row in package.infolist():
            if row.is_dir():continue
            destination=(INSTALL/row.filename).resolve()
            if not destination.is_relative_to(INSTALL.resolve()):raise ValueError('Unsafe archive member')
            data=package.read(row)
            destination.parent.mkdir(parents=True,exist_ok=True);destination.write_bytes(data)
            files[row.filename]=hashlib.sha256(data).hexdigest()
    manifest={'version':VERSION,'filename':name,'download_url':entry['url'],'pypi_url':f'https://pypi.org/project/tokenizers/{VERSION}/','wheel_sha256':entry['digests']['sha256'],'files':files,'dependencies_installed':False,'pretrained_model_downloaded':False}
    with (INSTALL/'installation.json').open('w',encoding='utf-8',newline='\n') as stream:json.dump(manifest,stream,indent=2);stream.write('\n')
    verify()
    print(json.dumps({'version':VERSION,'wheel_sha256':manifest['wheel_sha256'],'installed_files':len(files),'all_under_D_workspace':INSTALL.is_relative_to(ROOT)}))


def load():
    verify()
    os.environ['TOKENIZERS_PARALLELISM']='false'
    os.environ['RAYON_NUM_THREADS']='1'
    if str(INSTALL) not in sys.path:sys.path.insert(0,str(INSTALL))
    package=importlib.import_module('tokenizers')
    if package.__version__!=VERSION or not Path(package.__file__).resolve().is_relative_to(INSTALL.resolve()):
        raise ValueError('Unexpected tokenizer import')
    return package


if __name__=='__main__':install()
