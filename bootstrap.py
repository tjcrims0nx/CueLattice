"""Download the two pinned 15M assets if needed, verifying both before use."""
from larger import WEIGHT,TOKEN,ASSETS
import hashlib,urllib.request
def ensure(name,url,digest):
    path=ASSETS/name
    ASSETS.mkdir(exist_ok=True)
    data=path.read_bytes() if path.exists() else urllib.request.urlopen(url,timeout=120).read()
    if hashlib.sha256(data).hexdigest()!=digest:raise ValueError('Unexpected bytes '+name)
    if not path.exists():path.write_bytes(data)
    print(name,'verified')
if __name__=='__main__':
    ensure('stories15M.bin','https://huggingface.co/karpathy/tinyllamas/resolve/58e1696980dcbdf80b2dfe876819104a174f5e78/stories15M.bin',WEIGHT)
    ensure('tokenizer.bin','https://raw.githubusercontent.com/karpathy/llama2.c/master/tokenizer.bin',TOKEN)
