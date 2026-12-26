"""Download only explicitly listed model files, with resumable, SHA-checked fetches."""
import sys
from prepare_transfer import ROOT, TALK, ZIP, fetch, FILES, REV
from toolrouting.models import MODELS


def prepare(ids):
    fetch(f"https://codeload.github.com/microsoft/ToolTalk/zip/{TALK}",ROOT/"tooltalk.zip",ZIP)
    for num,key in (("68","smol"),("69","g"),("70","q")):
        if num not in ids:
            continue
        model = (dict(name="HuggingFaceTB/SmolLM2-1.7B-Instruct",revision=REV,files=FILES)
                 if key=="smol" else MODELS[key])
        for file,digest in model["files"].items():
            url = f"https://huggingface.co/{model['name']}/resolve/{model['revision']}/{file}"
            fetch(url,ROOT/key/file,digest)


if __name__=="__main__":
    prepare(sys.argv[1:])
