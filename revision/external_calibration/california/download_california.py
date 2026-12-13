"""Download the MetaSense data package needed by prepare_california.py and the EPA NO2 files."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import stat
from urllib.parse import quote

import requests

BASE = 'https://raw.githubusercontent.com/metasenseorg/MetaSense/910cfdc1d05b2f8ad89ce27a9594ee73def6cd37/'

def fetch(url, digest, path):
    if path.exists():
        with path.open('rb') as fh:
            actual=hashlib.file_digest(fh,'sha256').hexdigest()
        if actual != digest:
            raise ValueError(f'Existing file has unexpected checksum: {path}')
        return
    part=path.with_suffix(path.suffix+'.partial')
    with requests.get(url,timeout=(20,180),stream=True) as r:
        r.raise_for_status()
        with part.open('wb') as fh:
            shutil.copyfileobj(r.raw,fh)
    with part.open('rb') as fh:
        actual=hashlib.file_digest(fh,'sha256').hexdigest()
    if actual != digest:
        raise ValueError(f'Source has changed: {url}. Obtained SHA256 {actual}; expected {digest}.')
    part.rename(path)
    path.chmod(stat.S_IREAD)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--raw',type=Path,required=True)
    opt=parser.parse_args()
    opt.raw.mkdir(parents=True,exist_ok=True)
    folder=Path(__file__).resolve().parent
    for item in json.loads((folder/'source_manifest.json').read_text(encoding='utf-8-sig')):
        src=item['source']
        if '/Reference Data/' in src and not src.endswith('/README.txt'):
            continue
        fetch(BASE+quote(src),item['sha256'],opt.raw/Path(src).name)
    for item in json.loads((folder/'aqs_manifest.json').read_text(encoding='utf-8-sig')):
        fetch(item['source'],item['sha256'],opt.raw/item['name'])

if __name__=='__main__':
    main()

