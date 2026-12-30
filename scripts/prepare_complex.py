"""Only the pinned public JSONL and local model files. Do not execute dataset code."""
from prepare_transfer import ROOT,fetch
from external78.data import URL,FILE,DIGEST

if __name__=="__main__":
    fetch(URL,ROOT/FILE,DIGEST)
