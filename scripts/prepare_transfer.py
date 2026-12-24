"""Install pinned public inputs; verify checksums before use. Study 61 imports the pinned simulator."""
import hashlib
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]/"data/cache/transfer"
REV = "31b70e2e869a7173562077fd711b654946d38674"
TALK = "e05f4ce6132c80ed33392b81535b077d56ab28fd"
FILES = {
 "config.json":"994f50b16abb4ae00880baefe03c10260b5bd608d2bf586f7056ca05a534feea",
 "generation_config.json":"87b916edaaab66b3899b9d0dd0752727dff6666686da0504d89ae0a6e055a013",
 "special_tokens_map.json":"2b7379f3ae813529281a5c602bc5a11c1d4e0a99107aaa597fe936c1e813ca52",
 "tokenizer.json":"9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c",
 "tokenizer_config.json":"4ec77d44f62efeb38d7e044a1db318f6a939438425312dfa333b8382dbad98df",
 "model.safetensors":"f55217be716b6a997b97b9d8d7eb6fad02e00858f5010ec24f64603c3a98a0e8",
}
ZIP = "287fc2347c8d0f9ef00ce82ccb65dc1470f65ae1ca2eaab96426c0d5ebbfa6bc"


BERT_REV = "12040accade4e8a0f71eabdb258fecc2e7e948be"
BERT_FILES = {
  "config.json": "69c94b0222d5d1f4b0ad027ca7416cdafb98378cbbb8305d0bf47c9365c60c83",
  "vocab.txt": "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3",
  "tokenizer_config.json": "a025160ef0431f1a392f6f050c1310f4c5d9fb6f275932dbccba73c4d214bf10",
  "tokenizer.json": "ce64fce797c24f68df90b40a3f74f579b336a493db14bd583fd520ea0d8c9a98",
  "model.safetensors": "5e3f1108e3cb34ee048634875d8482665b65ac713291a7e32396fb18f6ff0063"
}


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(2**20), b''):
            h.update(chunk)
    return h.hexdigest()


def fetch(url, dest, expected):
    if dest.exists() and digest(dest)==expected:
        return
    print("Загрузка", dest.name,flush=True)
    dest.parent.mkdir(parents=True,exist_ok=True)
    partial = dest.with_name(dest.name+".part")
    for attempt in range(8):
        if partial.exists() and digest(partial)==expected:
            partial.replace(dest)
            return
        resume = ["-C","-"] if partial.exists() and partial.stat().st_size else []
        r = subprocess.run(["curl","-fsSL","--proto","=https","--connect-timeout","40",
                            "--speed-limit","1024","--speed-time","120",*resume,"-o",str(partial),url])
        if r.returncode==0 and partial.exists() and digest(partial)==expected:
            partial.replace(dest)
            return
        # A completed but invalid file or a rejected range cannot be resumed.
        if r.returncode in (0,33,36):
            partial.unlink(missing_ok=True)
        time.sleep(min(2**attempt,20))
    raise RuntimeError(f"Download or checksum failed for {dest.name}")


if __name__=="__main__":
    if {"52","57","58","59","61","63"} & set(sys.argv[1:]):
        fetch(f"https://codeload.github.com/microsoft/ToolTalk/zip/{TALK}",ROOT/"tooltalk.zip",ZIP)
    if {"51","52","56"} & set(sys.argv[1:]):
        for file,expected in FILES.items():
            fetch(f"https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B-Instruct/resolve/{REV}/{file}",
                  ROOT/"smol"/file,expected)
    if "61" in sys.argv[1:]:
        for file,expected in BERT_FILES.items():
            fetch(f"https://huggingface.co/distilbert/distilbert-base-uncased/resolve/{BERT_REV}/{file}",
                  ROOT/"distilbert"/file,expected)
