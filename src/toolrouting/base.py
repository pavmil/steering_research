"""Reproducible ToolTalk blocks, on the immutable 59 split."""
from importlib.metadata import version as pkg_version
from pathlib import Path
import json
import platform

from steering_paper import crossfit as C
from steering_paper.crossfit import A, N, T, Store, sha, file_sha, _csv
from steering_tool_feedback.backends.base import Prompt
from steering_tool_feedback.backends.hf import HFBackend, pick_device, pick_dtype
from steering_tool_feedback.windows import prepare_prompt
from .models import MODELS

Q3, Q25 = C.MODELS
SMOL, GRANITE, Q35 = N.F.SMOL, MODELS["g"]["name"], MODELS["q"]["name"]
GRID = {65:Q25,66:Q3,68:SMOL,69:GRANITE,70:Q35}
BOOKS = {64:"inline_check",65:"qwen25_grid",66:"qwen3_grid",67:"first_step",
         68:"smol_grid",69:"granite_grid",70:"qwen35_grid",71:"paired_report"}
EXTRA = {SMOL:("smol",15,N.F.SMOL_REV),GRANITE:("g",26,MODELS["g"]["revision"]),
         Q35:("q",23,MODELS["q"]["revision"])}
SIZES = (16,32,64)
SEEDS = (5901,5902)
FOLDS = (0,1,2)


def revision(model):
    if model in EXTRA:
        return EXTRA[model][-1]
    if model=="mock":
        return "mock"
    from huggingface_hub import try_to_load_from_cache
    cached = try_to_load_from_cache(model,"config.json")
    if not isinstance(cached,str):
        raise ValueError(f"Local model missing: {model}")
    return Path(cached).parent.name


def version():
    return sha([C.version(),[(p.name,file_sha(p)) for p in sorted(Path(__file__).parent.glob("*.py"))],
                platform.python_version(),platform.machine(),platform.system(),platform.release(),
                [(key,pkg_version(key)) for key in ("torch","transformers","peft","numpy","scikit-learn")]])


class HistoryBackend(HFBackend):
    """For non-59 architectures use the same explicit JSON prefix and serialized observed history."""
    def prompt(self,messages,essential_field,tools,meta=None,k_post=4):
        if messages[-1]["role"]!="tool":
            raise ValueError("expected a tool observation")
        system = messages[0]["content"]+' Use JSON {"name": "FUNCTION", "arguments": {}}. Functions: '+', '.join(
            t["function"]["name"] for t in tools)
        history = json.dumps(messages[1:],ensure_ascii=False,separators=(",",":"))
        msgs = [dict(role="system",content=system),dict(role="user",content="Observed history:\n"+history)]
        prepared = prepare_prompt(self.tok,msgs,tools=None,template_kwargs=self.template_kwargs,locate=False)
        return Prompt(key=sha(prepared.input_ids),windows={},n_tokens=len(prepared.input_ids),
                      messages=msgs,tools=None,prepared=prepared,meta={})

    def _system_prefix(self,*args,**kwargs):
        # No assumptions about chat-template prefix stability or hybrid cache slicing.
        return 0,None


def load_extra(root,cfg):
    import torch
    from transformers import AutoModelForCausalLM,AutoTokenizer
    key,layer,rev = EXTRA[cfg.name]
    folder = root/"data/cache/transfer"/key
    device = pick_device(cfg.device)
    dtype = pick_dtype(cfg.dtype,device)
    tok = AutoTokenizer.from_pretrained(folder,local_files_only=True)
    klass = AutoModelForCausalLM
    if cfg.name==Q35:
        from transformers import Qwen3_5ForCausalLM
        klass = Qwen3_5ForCausalLM
    model,info = klass.from_pretrained(folder,dtype=dtype,local_files_only=True,output_loading_info=True)
    missing = set(info["missing_keys"])-{"lm_head.weight"}
    if missing or info.get("mismatched_keys") or info.get("error_msgs"):
        raise ValueError(f"incomplete model: {str(info)[:750]}")
    if model.get_output_embeddings().weight.data_ptr()!=model.get_input_embeddings().weight.data_ptr():
        if "lm_head.weight" in info["missing_keys"]:
            raise ValueError("untied language head")
    model.to(device).eval()
    torch.set_grad_enabled(False)
    be = HistoryBackend(model,tok,cfg.name,device,cfg.enable_thinking,cfg.max_new_tokens,
                        cfg.action_prefix,cfg.action_suffix)
    be.model_key += "|"+rev+"|json_v1"
    if layer>=be.n_layers:
        raise ValueError("invalid intervention layer")
    return be


def make(n,model,root,tag,size,seed=5901,cls=N.Guard):
    cfg = N.config(40,220,seed,size,model)
    cfg.name = f"routes-{n}-{model.split('/')[-1]}-{tag}"
    cfg.notebook = f"notebooks/{n}_{BOOKS[n]}.ipynb"
    cfg.transfer.seed = 6201 if n==67 else 5901
    cfg.episode.enabled = n==67
    cfg.eval.methods = ["baseline","linmap"]
    cfg.notes = f"№{n}, {tag}. Разведка, test закрыт."
    if n!=67:
        cfg.decision.mode = "generate"
        cfg.lora.train_dtype = "bfloat16"
        cfg.lora.seed = seed
        cfg.data.extra_train_pairs = 0
        cfg.eval.methods.append("lora")
        cfg.notes += " ToolTalk, идентификаторы в data.json."
    if model==Q25:
        cfg.act.layers = [23]
    if model in EXTRA:
        cfg.act.layers = [EXTRA[model][1]]
        cfg.model.action_prefix = '{"name": "'
        cfg.model.action_suffix = '", "arguments": {}}'
        cfg.model.enable_thinking = False
        if model==Q35:
            cfg.model.dtype = "bfloat16"
    e = cls(cfg,root=root,verbose=False)
    e.store.cache_root = e.dir/"cache"
    e.episodes_by_tag,e.predictors,e.shifts = {},{},{}
    if model in EXTRA:
        e._backend = load_extra(e.store.root,cfg.model)
    return e


def stop_prefix_ids(tok,canonical,tool_ids):
    """Cover every possible first piece of respond, including res + pond.

    The ToolTalk tokenizers are byte-level BPE. The ASCII pieces are literals
    in the vocabulary. The name starts immediately after a JSON opening quote.
    """
    prefixes = {T.STOP[:n] for n in range(1,len(T.STOP)+1)}
    if any(name.startswith(T.STOP[0]) for name in T.NAMES):
        raise ValueError("respond and tool prefixes overlap")
    vocab = tok.get_vocab()
    ids = {i for piece,i in vocab.items()
           if piece in prefixes or piece.startswith(T.STOP+'"')}
    if canonical not in ids or vocab.get(T.STOP[0]) not in ids or ids.intersection(tool_ids):
        raise ValueError("unsupported tokenization of respond")
    return tuple(sorted(ids))


def prepare(e,train,test,fold):
    signature = C.prepare(e,train,test,fold)
    model = e.cfg.model.name
    e._save_json("protocol.json",dict(version=version(),split=signature,revision=revision(model),
        serializer="json_v1" if model in EXTRA else "59",layer=e.cfg.act.layers[0],
        train_size=len(train),pool_size=64,fold=fold,seed=e.cfg.lora.seed))
    if model!="mock":
        be = e.backend
        p = be.prompt(train[0][1],None,T.tools())
        ids = [A.train_example(be,p,k)[1][0] for k in [*T.NAMES,T.STOP]]
        if ids[-1] in ids[:-1]:
            raise ValueError("respond first token aliases another tool")
        be.respond_id = ids[-1]
        be.stop_prefix_ids = stop_prefix_ids(be.tok,ids[-1],ids[:-1])
        be.respond_tokens = A.train_example(be,p,T.STOP)[1]
    return signature
