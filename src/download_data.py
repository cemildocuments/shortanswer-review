"""Download the pinned original benchmark and verify byte identity before parsing."""
from pathlib import Path
import argparse, hashlib, urllib.request
URL='https://raw.githubusercontent.com/myrosia/semeval-2013-task7/5157c69f914e8c581045c03e98f96398d40a91b8/semeval-5way.zip'
SHA256='57c14e5c260d8cfd774f3fb954985d94bcfa3407029bfe585179650b907dbf9b'
def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=Path('data/original/semeval-5way.zip'));a=p.parse_args()
    a.out.parent.mkdir(parents=True,exist_ok=True)
    if not a.out.exists():
        with urllib.request.urlopen(URL,timeout=120) as response:
            data=response.read()
        if hashlib.sha256(data).hexdigest()!=SHA256:raise ValueError('Archive checksum mismatch')
        a.out.write_bytes(data)
    if hashlib.sha256(a.out.read_bytes()).hexdigest()!=SHA256:raise ValueError('Archive checksum mismatch')
    print(str(a.out),SHA256)
if __name__=='__main__':main()
