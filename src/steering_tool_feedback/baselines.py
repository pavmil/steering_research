"""Методы для сравнения в полной форме — по коду и рецептам авторов (решение Павла 2026-11-17, JOURNAL).

В ноутбуке 14 методы для сравнения были упрощены до одной позиции и одного слоя (interventions.py: reft, clas,
psr, linact*). Здесь — их полные версии. Все учатся на тех же примерах, что LoRA (меняющие пары train, обе ветки;
вход — промпт оценки, цель — верный вызов в формате шаблона), веса модели заморожены; отбор — на val тем же
правилом, что у LoRA.

reft_full — LoReFT из pyreft (github.com/stanfordnlp/pyreft, коммит dafd099): модули LoreftIntervention
    h + Rᵀ(W·h + b − R·h), R с ортонормированными строками, на выходе блоков выбранных слоёв (block_output);
    позиции — первые и последние p токенов промпта (get_intervention_locations, share_weights). Обучение по CE
    токенов ответа, рецепт examples/loreft/train.py: AdamW, линейное расписание с разогревом, weight decay (без
    смещений), dropout вмешательства, накопление градиента, обрезка нормы 1.0 (HF Trainer по умолчанию).
    Отличия: модули ставит в позиции наш ModuleHook, а не pyvene (прямой проход и градиенты совпадают — тесты);
    модули считаются на CPU (ортогональная параметризация на MPS — ~14 с за вычисление R); pyreft добавляет в начало примера pad-токен под маской
    внимания (заглушка для промптов короче 2p) — у нас промпты > 700 токенов, заглушка не нужна.
clas_full — CLAS (2604.24693; код по ссылке статьи github.com/bhdsc/CLAS на 2026-11-17 недоступен): на выходе
    КАЖДОГО блока, на КАЖДОМ токене h ← h + (c_l·[h; 1])·d_l; d_l — единичная разность средних последнего токена
    позитивных и негативных примеров; c_l с нуля, AdamW по NLL токенов ответа, эффективный батч 10, лучшая эпоха
    по loss на отложенной части train. Отличия: направление RFM (основное у авторов) не реализовано — разность
    средних (один из трёх вариантов статьи); weight decay в статье не указан — 0.
psr_full — PSR (github.com/Nokia-Bell-Labs/steer-like-the-llm, FocusedSteeringModule, лучшая конфигурация
    default_model_configs.py): h ← h + u·ReLU(h·w + b)·z на выходе блока, позиции answer_only (с последнего токена
    ввода и весь ответ); цель — MSE до остаточного потока модели с промптом на ВСЕХ слоях по токенам ответа (PSI,
    нормирована на значение до обучения) + 0.1·ReLU(1 − Σ ReLU(h·w + b)); AdamW lr 1e-3, wd 1e-6, линейное
    расписание без разогрева, 15 эпох, батч 1; только положительные примеры (учитель решил верно). S-PSR — один
    слой, A-PSR — все.
linact_full — Linear-AcT (github.com/apple/ml-act, linear_ot.yaml): по каждому нейрону выхода
    post_attention_layernorm ВСЕХ слоёв a ← λ(ω·a + β) + (1 − λ)·a там, где a строго внутри диапазона источника
    (q_0_100), на всех токенах; ω, β — МНК по отсортированным выборкам (LinearProj.optimize) усреднённых по
    токенам ответов; слои оцениваются последовательно, с уже включёнными картами предыдущих (incremental: incr);
    выборки уравниваются по размеру (balanced_data).
"""

from __future__ import annotations

import time
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Callable, Iterator, Sequence

import numpy as np

from . import steering as ST

PYREFT_COMMIT = "dafd0995a366d7b47160a337dcc388eda7431821"


# --------------------------------------------------------------------------
# Позиции и хуки
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Positions:
    """Позиции вмешательства: явный набор (LoReFT) и/или все позиции с from_pos (PSR: с последнего токена
    ввода; CLAS, Linear-AcT: с нуля). Позиции абсолютные; продолжения при оценке попадают в from_pos."""

    explicit: tuple[int, ...] = ()
    from_pos: int | None = None

    @property
    def start(self) -> int:
        xs = list(self.explicit) + ([self.from_pos] if self.from_pos is not None else [])
        if not xs:
            raise ValueError("пустой набор позиций")
        return min(xs)

    @property
    def is_all(self) -> bool:
        return self.from_pos == 0

    def mask(self, pos: Any) -> Any:
        import torch

        m = torch.zeros(pos.shape, dtype=torch.bool, device=pos.device)
        if self.explicit:
            ex = torch.tensor(sorted(set(self.explicit)), dtype=pos.dtype, device=pos.device)
            m |= (pos[:, None] == ex[None, :]).any(-1)
        if self.from_pos is not None:
            m |= pos >= self.from_pos
        return m

    def count(self, lo: int, hi: int) -> int:
        """Сколько позиций из [lo, hi) покрыто."""
        ex = {p for p in self.explicit if lo <= p < hi}
        if self.from_pos is None:
            return len(ex)
        f0 = max(lo, self.from_pos)
        return max(0, hi - f0) + sum(1 for p in ex if p < f0)


def positions_for(rule: str, n_prompt: int) -> Positions:
    """rule: 'fl:<p>' — первые и последние p токенов промпта (как pyreft.get_intervention_locations при
    share_weights: first_n = min(n // 2, p)); 'answer' — с последнего токена промпта (PSR answer_only);
    'all' — все токены."""
    if rule == "all":
        return Positions(from_pos=0)
    if rule == "answer":
        return Positions(from_pos=n_prompt - 1)
    if rule.startswith("fl:"):
        p = int(rule[3:])
        f = min(n_prompt // 2, p)
        return Positions(explicit=tuple(range(f)) + tuple(range(n_prompt - f, n_prompt)))
    raise ValueError(f"неизвестное правило позиций {rule!r}")


class ModuleHook:
    """Модуль-вмешательство x[n, d] → x' на выходе блока (site='block') или подмодуля слоя (например,
    'post_attention_layernorm') в позициях positions. Батч 1; позиции — из модели (cache_position /
    position_ids), без счётчика. Подмодули слоя позиций не получают — там допустимы только «все токены»."""

    def __init__(self, layer: int, fn: Callable[[Any], Any], positions: Positions, site: str = "block"):
        if site != "block" and not positions.is_all:
            raise ValueError(f"на {site!r} позиции не приходят из модели — только правило 'all'")
        self.layer, self.fn, self.positions, self.site = layer, fn, positions, site
        self._handle: Any = None
        self.n_applied = 0
        self.positions_source: str | None = None

    def attach(self, model: Any) -> None:
        if self._handle is not None:
            raise RuntimeError("hook already attached")
        mod = ST.get_layers(model)[self.layer]
        if self.site != "block":
            mod = getattr(mod, self.site)
        self._handle = mod.register_forward_hook(self._hook, with_kwargs=True)

    def detach(self) -> None:
        if self._handle is not None:
            self._handle.remove()
            self._handle = None

    def _hook(self, _module, args, kwargs, out):
        import torch

        hidden, rest = ST._split_output(out)
        bs, seq = hidden.shape[0], hidden.shape[1]
        if bs != 1:
            raise RuntimeError("ModuleHook supports batch=1 only")
        if self.positions.is_all:
            mask = torch.ones(seq, dtype=torch.bool, device=hidden.device)
            self.positions_source = "all"
        else:
            pos, src = ST._positions_from_call(args, kwargs, seq)
            if pos is None:
                raise RuntimeError("позиции не пришли из модели: вмешательство по позициям невозможно")
            self.positions_source = src
            mask = self.positions.mask(pos.to(hidden.device))
        n = int(mask.sum())
        if n == 0:
            return out
        h = hidden.clone()
        h[:, mask, :] = self.fn(h[:, mask, :].float()).to(h.dtype)
        self.n_applied += n
        return ST._rejoin_output(h, rest)


class ModuleHookGroup:
    def __init__(self, hooks: list[ModuleHook]):
        self.hooks = hooks

    @property
    def n_applied(self) -> int:
        """Позиций на слой; -1, если слои отработали по-разному."""
        vals = {h.n_applied for h in self.hooks}
        return vals.pop() if len(vals) == 1 else -1

    @property
    def positions_source(self) -> str | None:
        srcs = {h.positions_source for h in self.hooks}
        return "counter" if "counter" in srcs else next(iter(srcs - {None}), None)

    def set_positions(self, positions: Positions) -> None:
        for h in self.hooks:
            h.positions = positions


@contextmanager
def module_hooks(model: Any, parts: Sequence[tuple[int, str, Callable]], positions: Positions
                 ) -> Iterator[ModuleHookGroup]:
    hooks = [ModuleHook(L, fn, positions, site) for L, site, fn in parts]
    for h in hooks:
        h.attach(model)
    try:
        yield ModuleHookGroup(hooks)
    finally:
        for h in hooks:
            h.detach()


# --------------------------------------------------------------------------
# Модули из сохранённых массивов (оценка)
# --------------------------------------------------------------------------

KINDS = ("loreft", "clas", "psr", "linact")
RULES = {"loreft": None, "clas": "all", "psr": "answer", "linact": "all"}
SITES = {"loreft": "block", "clas": "block", "psr": "block", "linact": "post_attention_layernorm"}


def make_fn(kind: str, arrays: dict[str, np.ndarray], strength: float, device: Any) -> Callable:
    """x[n, d] (float32) → x'. strength: LoReFT и CLAS — множитель поправки (у авторов 1), PSR — u,
    Linear-AcT — λ."""
    import torch

    t = {k: torch.as_tensor(np.asarray(v), dtype=torch.float32, device=device) for k, v in arrays.items()}
    s = float(strength)
    if kind == "loreft":
        R, W, b = t["R"], t["W"], t["b"]              # R: [d, r] (столбцы ортонормированы), W: [r, d], b: [r]
        return lambda x: x + s * ((x @ W.T + b - x @ R) @ R.T)
    if kind == "clas":
        c, d = t["c"], t["d"]                          # c: [d + 1], d: [d] (единичный)
        return lambda x: x + s * (x @ c[:-1] + c[-1])[..., None] * d
    if kind == "psr":
        w, b, z = t["w"], t["b"], t["z"]               # w, z: [d], b: [1]
        return lambda x: x + s * torch.relu(x @ w + b)[..., None] * z
    if kind == "linact":
        om, be, lo, hi = t["omega"], t["beta"], t["qlo"], t["qhi"]

        def fn(x):
            m = ((x > lo) & (x < hi)).to(x.dtype)
            z = s * (om * x + be) + (1 - s) * x
            return m * z + (1 - m) * x
        return fn
    raise ValueError(kind)


def n_trainable(payload: dict) -> int:
    """Подгоняемые параметры: LoReFT — R, W, b по слоям; CLAS — c; PSR — w, b, z; Linear-AcT — ω, β."""
    n = 0
    for p in payload["parts"]:
        a = p["arrays"]
        n += {"loreft": lambda: a["R"].size + a["W"].size + a["b"].size, "clas": lambda: a["c"].size,
              "psr": lambda: a["w"].size + a["b"].size + a["z"].size,
              "linact": lambda: a["omega"].size + a["beta"].size}[payload["kind"]]()
    return int(n)


def payload_id(payload: dict) -> str:
    """Хеш модулей (вид, правило позиций, место, слои и массивы) — id для кэша решений."""
    import hashlib
    import json

    h = hashlib.sha256(json.dumps([payload["kind"], payload["rule"], payload["site"]]).encode())
    for p in payload["parts"]:
        h.update(str(int(p["layer"])).encode())
        for k in sorted(p["arrays"]):
            h.update(k.encode())
            h.update(np.ascontiguousarray(p["arrays"][k], dtype=np.float32).tobytes())
    return h.hexdigest()[:12]


def save_payload(path: Any, payload: dict) -> None:
    import json

    arrs = {f"{i}__{k}": np.asarray(v) for i, p in enumerate(payload["parts"]) for k, v in p["arrays"].items()}
    meta = {k: v for k, v in payload.items() if k != "parts"}
    meta["layers"] = [p["layer"] for p in payload["parts"]]
    np.savez(path, __meta__=json.dumps(meta), **arrs)


def load_payload(path: Any) -> dict:
    import json

    z = np.load(path, allow_pickle=False)
    meta = json.loads(str(z["__meta__"]))
    parts = [{"layer": L, "arrays": {}} for L in meta.pop("layers")]
    for k in z.files:
        if k == "__meta__":
            continue
        i, name = k.split("__", 1)
        parts[int(i)]["arrays"][name] = z[k]
    return {**meta, "parts": parts}


# --------------------------------------------------------------------------
# Общая часть обучения
# --------------------------------------------------------------------------


@contextmanager
def _frozen(model: Any) -> Iterator[None]:
    """Веса модели заморожены на время обучения вмешательства; прежние флаги восстанавливаются."""
    was = [(p, p.requires_grad) for p in model.parameters()]
    for p, _ in was:
        p.requires_grad_(False)
    try:
        yield
    finally:
        for p, r in was:
            p.requires_grad_(r)


def _linear_schedule(opt: Any, total: int, warmup: int) -> Any:
    import torch

    def f(step: int) -> float:
        if step < warmup:
            return step / max(1, warmup)
        return max(0.0, (total - step) / max(1, total - warmup))
    return torch.optim.lr_scheduler.LambdaLR(opt, f)


def _ce_on_answer(model: Any, tensor: Callable, prompt: Sequence[int], answer: Sequence[int]) -> Any:
    """CE токенов ответа: вход — промпт + ответ без последнего токена; логиты только на позициях ответа."""
    import torch

    ids = list(prompt) + list(answer[:-1])
    out = model(input_ids=tensor(ids), logits_to_keep=len(answer))
    return torch.nn.functional.cross_entropy(
        out.logits[0].float(), torch.tensor(list(answer), dtype=torch.long, device=out.logits.device))


# --------------------------------------------------------------------------
# LoReFT (pyreft)
# --------------------------------------------------------------------------


def register_pyvene(model: Any) -> None:
    """pyvene 0.1.8 не знает Qwen3; имена модулей Qwen3 совпадают с Qwen2 (model.layers[i], self_attn, mlp),
    поэтому регистрируются схемы Qwen2. Остальные модели — только если pyvene их знает сам."""
    from pyvene.models import intervenable_modelcard as mc

    t = type(model)
    if t in mc.type_to_module_mapping:
        return
    if not t.__name__.startswith("Qwen3"):
        raise RuntimeError(f"pyvene не знает {t.__name__}: нужна схема модулей")
    from pyvene.models.qwen2.modelings_intervenable_qwen2 import (qwen2_lm_type_to_dimension_mapping,
                                                                 qwen2_lm_type_to_module_mapping)
    mc.type_to_module_mapping[t] = qwen2_lm_type_to_module_mapping
    mc.type_to_dimension_mapping[t] = qwen2_lm_type_to_dimension_mapping


def _loreft_class():
    import pyreft

    class Loreft32(pyreft.LoreftIntervention):
        """LoreftIntervention в float32 при модели в fp16/bf16: вход приводится к float32, выход — к dtype
        модели. Формула и параметризация — pyreft без изменений."""

        def forward(self, base, source=None, subspaces=None):
            return super().forward(base.float(), source, subspaces).to(base.dtype)
    return Loreft32


def _on_cpu(mod: Any) -> Callable:
    """Модуль на CPU внутри хука на другом устройстве (переносы дифференцируемы)."""
    return lambda x: mod(x.to("cpu")).to(x.device)


def loreft_arrays(iv: Any) -> dict[str, np.ndarray]:
    """R, W, b из обученного pyreft.LoreftIntervention (R — веса rotate_layer после параметризации)."""
    return {"R": iv.rotate_layer.weight.detach().float().cpu().numpy(),
            "W": iv.learned_source.weight.detach().float().cpu().numpy(),
            "b": iv.learned_source.bias.detach().float().cpu().numpy()}


def train_loreft_pyreft(be: Any, examples: Sequence[tuple[list[int], list[int]]], layers: Sequence[int],
                        rank: int, positions: int, lr: float, epochs: int, weight_decay: float = 0.0,
                        dropout: float = 0.0, warmup_ratio: float = 0.1, grad_accum: int = 16,
                        max_grad_norm: float = 1.0, seed: int = 0,
                        save_epochs: Sequence[int] = ()) -> tuple[dict[int, dict], dict[str, Any]]:
    """LoReFT: модули pyreft.LoreftIntervention (параметризация, инициализация, dropout — как у авторов), рецепт
    examples/loreft/train.py. examples — (промпт, ответ) как у LoRA; CE токенов ответа.

    Позиции ставит наш ModuleHook, а не pyvene; модули считаются на CPU: ортогональная параметризация pyreft
    (householder_product) на MPS — ~14 с за вычисление R, и через pyvene прямой проход Qwen3-1.7B шёл ~45 с.
    Совпадение прямого прохода и градиентов с pyvene проверяют tests/test_baselines.py. Возвращает {эпоха: payload} для save_epochs
    и последней эпохи и сведения об обучении."""
    import torch

    from torch.nn.utils import parametrize

    model = be.model
    torch.manual_seed(seed)
    d = int(be.hidden_size)
    Loreft32 = _loreft_class()
    # Модули — на CPU: ортогональная параметризация (householder_product) на MPS считается ~14 с за раз, на CPU
    # ~0.02 с; через модуль идут только 2p позиций слоя, перенос на CPU и обратно дёшев и дифференцируем.
    ivs = [Loreft32(embed_dim=d, low_rank_dimension=int(rank), dropout=float(dropout),
                    dtype=torch.float32) for _ in layers]
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    saves = sorted(set(int(e) for e in save_epochs) | {int(epochs)})
    out: dict[int, dict] = {}
    losses: list[float] = []
    named = [(n, q) for iv in ivs for n, q in iv.named_parameters() if q.requires_grad]
    decay = [q for n, q in named if "bias" not in n]
    no_decay = [q for n, q in named if "bias" in n]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": float(weight_decay)},
                             {"params": no_decay, "weight_decay": 0.0}], lr=float(lr))
    steps_per_epoch = -(-len(examples) // grad_accum)
    total = steps_per_epoch * int(epochs)
    sched = _linear_schedule(opt, total, int(round(warmup_ratio * total)))
    for iv in ivs:
        iv.train()                                    # dropout вмешательства (у pyvene модули тоже в train)
    parts = [(int(L), "block", _on_cpu(iv)) for L, iv in zip(layers, ivs)]
    rule = f"fl:{int(positions)}"
    with _frozen(model), module_hooks(model, parts, positions_for(rule, len(examples[0][0]))) as group:
        with torch.enable_grad():
            for ep in range(1, int(epochs) + 1):
                ep_loss = []
                order = rng.permutation(len(examples))
                for j, i in enumerate(order):
                    prompt, answer = examples[i]
                    group.set_positions(positions_for(rule, len(prompt)))
                    with parametrize.cached():            # R считается раз на шаг, а не на каждый вызов
                        loss = _ce_on_answer(model, be._tensor, prompt, answer)
                        (loss / grad_accum).backward()
                    ep_loss.append(float(loss.detach()))
                    if (j + 1) % grad_accum == 0 or j == len(order) - 1:
                        torch.nn.utils.clip_grad_norm_([q for _, q in named], max_grad_norm)
                        opt.step()
                        sched.step()
                        opt.zero_grad(set_to_none=True)
                losses.append(float(np.mean(ep_loss)))
                if ep in saves:
                    out[ep] = {"kind": "loreft", "rule": rule, "site": "block",
                               "parts": [{"layer": int(L), "arrays": loreft_arrays(iv)} for L, iv in zip(layers, ivs)],
                               "train_seconds": round(time.perf_counter() - t0, 1), "epoch": ep}
    info = {"train_seconds": round(time.perf_counter() - t0, 1), "epoch_losses": [round(x, 4) for x in losses],
            "n_examples": len(examples), "pyreft_commit": PYREFT_COMMIT}
    return out, info


# --------------------------------------------------------------------------
# CLAS (2604.24693)
# --------------------------------------------------------------------------


def train_clas_full(be: Any, examples: Sequence[tuple[list[int], list[int]]], directions: dict[int, np.ndarray],
                    lr: float, lr_bias: float, epochs: int = 8, grad_accum: int = 10, val_frac: float = 0.1,
                    weight_decay: float = 0.0, seed: int = 0) -> tuple[dict, dict[str, Any]]:
    """c_l ∈ R^{d+1} с нуля на каждом слое из directions, вмешательство на каждом токене; NLL токенов ответа.
    val_frac примеров отложено для выбора лучшей эпохи по loss (как у авторов)."""
    import torch

    model = be.model
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    layers = sorted(int(L) for L in directions)
    dev = be.device
    dirs = {L: torch.as_tensor(np.asarray(directions[L], np.float64) / max(np.linalg.norm(directions[L]), 1e-12),
                               dtype=torch.float32, device=dev) for L in layers}
    cw = {L: torch.nn.Parameter(torch.zeros(be.hidden_size, device=dev)) for L in layers}
    cb = {L: torch.nn.Parameter(torch.zeros(1, device=dev)) for L in layers}

    def fn_for(L):
        return lambda x: x + (x @ cw[L] + cb[L])[..., None] * dirs[L]

    idx = rng.permutation(len(examples))
    n_val = max(1, int(round(val_frac * len(examples)))) if len(examples) > 1 else 0
    val_i, tr_i = idx[:n_val], idx[n_val:]
    opt = torch.optim.AdamW([{"params": list(cw.values()), "lr": float(lr)},
                             {"params": list(cb.values()), "lr": float(lr_bias)}], weight_decay=float(weight_decay))
    t0 = time.perf_counter()
    best: tuple[float, int, dict] | None = None
    tr_losses, val_losses = [], []
    parts = [(L, "block", fn_for(L)) for L in layers]
    with _frozen(model), module_hooks(model, parts, Positions(from_pos=0)):
        for ep in range(1, int(epochs) + 1):
            ep_loss = []
            with torch.enable_grad():
                order = rng.permutation(tr_i)
                for j, i in enumerate(order):
                    loss = _ce_on_answer(model, be._tensor, *examples[i])
                    (loss / grad_accum).backward()
                    ep_loss.append(float(loss.detach()))
                    if (j + 1) % grad_accum == 0 or j == len(order) - 1:
                        opt.step()
                        opt.zero_grad(set_to_none=True)
            tr_losses.append(float(np.mean(ep_loss)))
            with torch.no_grad():
                vl = float(np.mean([float(_ce_on_answer(model, be._tensor, *examples[i])) for i in val_i])) \
                    if n_val else tr_losses[-1]
            val_losses.append(vl)
            if best is None or vl < best[0]:
                best = (vl, ep, {L: (cw[L].detach().float().cpu().numpy().copy(),
                                     cb[L].detach().float().cpu().numpy().copy()) for L in layers})
    assert best is not None
    payload = {"kind": "clas", "rule": "all", "site": "block", "epoch": best[1],
               "parts": [{"layer": L, "arrays": {"c": np.concatenate([best[2][L][0], best[2][L][1]]),
                                                 "d": dirs[L].cpu().numpy()}} for L in layers]}
    info = {"train_seconds": round(time.perf_counter() - t0, 1), "epoch_losses": [round(x, 4) for x in tr_losses],
            "val_losses": [round(x, 4) for x in val_losses], "best_epoch": best[1],
            "n_examples": len(tr_i), "n_val_examples": int(n_val)}
    return payload, info


# --------------------------------------------------------------------------
# PSR (Nokia-Bell-Labs/steer-like-the-llm)
# --------------------------------------------------------------------------


@contextmanager
def _record_blocks(model: Any, layers: Sequence[int], store: dict[int, Any]) -> Iterator[None]:
    """Выходы блоков (с графом) — для MSE до потока учителя. Регистрируются после хуков вмешательства,
    поэтому видят уже изменённый выход."""
    handles = []

    def mk(L):
        def hook(_m, _a, out):
            store[L] = ST._split_output(out)[0]
        return hook
    for L in layers:
        handles.append(ST.get_layers(model)[L].register_forward_hook(mk(L)))
    try:
        yield
    finally:
        for h in handles:
            h.remove()


def _psr_centroid_targets(be, samples, layers):
    """Цели для ошибок учителя: как linmap_mix, в позиции перед именем действия на каждом слое."""
    import torch

    from .interventions import contrast_targets

    states = []
    with torch.no_grad():
        for ids, _, _, _, _ in samples:
            rec = {}
            with _record_blocks(be.model, layers, rec):
                be.model(input_ids=be._tensor(ids), logits_to_keep=1)
            states.append(torch.stack([rec[L][0, -1].detach().float() for L in layers]).cpu().numpy())
    # contrast_targets сохраняет исходное состояние, если база права; центроиды только по train.
    H = np.stack(states).reshape(len(samples), -1)
    D = contrast_targets(H, [r[3] for r in samples], [r[2] for r in samples])
    targets = (H + D).astype(np.float32).reshape(len(samples), len(layers), -1)
    out = []
    for target, (ids, start, _, _, teacher_ok) in zip(targets, samples):
        if not teacher_ok:
            hs = torch.as_tensor(target, device=be.device)
            out.append((ids, start, len(ids) - 1, [row[None, :] for row in hs]))
    return out


def train_psr_full(be: Any, examples: Sequence[tuple[list[int], list[int], list[int]]], layers: Sequence[int],
                   epochs: int = 15, lr: float = 1e-3, weight_decay: float = 1e-6, reg: float = 0.1,
                   seed: int = 0, centroid_examples: Sequence[tuple[list[int], int, str, bool, bool]] = ()
                   ) -> tuple[dict, dict[str, Any]]:
    """examples — (промпт ученика, промпт учителя, ответ): только положительные. Модуль на каждом слое из layers:
    z (steering_proj), w, b (steering_location_fit_proj); u = 1 при обучении, b_m нет (use_steering_coeff_bias=False).
    Потеря — PSI по всем слоям на отрезке [последний токен ввода, конец) + reg·ReLU(1 − Σ fit)."""
    import torch

    model = be.model
    n_layers = int(be.n_layers)
    all_layers = list(range(n_layers))
    torch.manual_seed(seed)
    d = int(be.hidden_size)
    dev = be.device
    mods = {}
    for L in layers:
        z = torch.nn.Linear(d, 1, bias=False).to(dev)
        loc = torch.nn.Linear(d, 1, bias=True).to(dev)
        mods[int(L)] = (z, loc)
    params = [p for z, loc in mods.values() for p in (*z.parameters(), *loc.parameters())]
    fits: dict[int, Any] = {}

    def fn_for(L):
        z, loc = mods[L]

        def fn(x):
            f = torch.relu(loc(x))[..., 0]          # [1, n]
            fits[L] = f
            return x + f[..., None] * z.weight[0]
        return fn

    # поток учителя на отрезке ответа: без градиента, один раз
    t0 = time.perf_counter()
    training = []  # (вход ученика, начало вмешательства, начало участка потери, цели по слоям)
    with torch.no_grad():
        for s_ids, t_ids, ans in examples:
            rec: dict[int, Any] = {}
            with _record_blocks(model, all_layers, rec):
                model(input_ids=be._tensor(list(t_ids) + list(ans)), logits_to_keep=1)
            a = len(t_ids) - 1
            # clone: срез — вид на весь выход слоя; у float32-модели .float() не копирует, и кэш держал бы
            # все ~900 позиций × все слои × все примеры (прогон 20261125-033620 ушёл в подкачку, 34 ГБ)
            targets = [rec[L][0, a:].detach().float().clone() for L in all_layers]
            training.append((list(s_ids) + list(ans), len(s_ids) - 1, len(s_ids) - 1, targets))
    if any(not row[4] for row in centroid_examples):
        training.extend(_psr_centroid_targets(be, centroid_examples, all_layers))
    t_teacher = time.perf_counter() - t0
    teacher_bytes = int(sum(x.numel() * x.element_size() for _, _, _, ts in training for x in ts))

    def psi_loss(k: int) -> tuple[Any, Any]:
        ids, start, a, target = training[k]
        rec: dict[int, Any] = {}
        group.set_positions(Positions(from_pos=start))
        with _record_blocks(model, all_layers, rec):
            model(input_ids=be._tensor(ids), logits_to_keep=1)
        psi = sum(((rec[L][0, a:].float() - target[i]) ** 2).mean(-1).mean() for i, L in enumerate(all_layers))
        r = sum(reg * torch.relu(1 - fits[L].sum()) for L in mods) if reg else 0.0
        return psi, r

    rng = np.random.default_rng(seed)
    parts = [(L, "block", fn_for(L)) for L in mods]
    psi_losses = []
    with _frozen(model), module_hooks(model, parts, Positions(from_pos=0)) as group:
        with torch.no_grad():
            psi0 = float(np.mean([float(psi_loss(k)[0]) for k in range(len(training))]))
        opt = torch.optim.AdamW(params, lr=float(lr), weight_decay=float(weight_decay))
        sched = _linear_schedule(opt, int(epochs) * len(training), 0)
        with torch.enable_grad():
            for _ in range(int(epochs)):
                ep = []
                for k in rng.permutation(len(training)):
                    psi, r = psi_loss(int(k))
                    loss = psi / max(psi0, 1e-12) + r
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
                    sched.step()
                    ep.append(float(psi.detach()) / max(psi0, 1e-12))
                psi_losses.append(float(np.mean(ep)))
    payload = {"kind": "psr", "rule": "answer", "site": "block",
               "parts": [{"layer": L, "arrays": {"w": loc.weight[0].detach().float().cpu().numpy(),
                                                 "b": loc.bias.detach().float().cpu().numpy(),
                                                 "z": z.weight[0].detach().float().cpu().numpy()}}
                         for L, (z, loc) in mods.items()]}
    info = {"train_seconds": round(time.perf_counter() - t0, 1), "teacher_seconds": round(t_teacher, 1),
            "teacher_cache_bytes": teacher_bytes, "psi_before": round(psi0, 6), "epoch_psi_normalized": [round(x, 4) for x in psi_losses],
            "n_examples": len(training), "n_teacher": len(examples), "n_fallback": len(training) - len(examples)}
    return payload, info


# --------------------------------------------------------------------------
# Linear-AcT (apple/ml-act)
# --------------------------------------------------------------------------


def linear_ot_1d(src: np.ndarray, dst: np.ndarray, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """LinearProj.optimize по отсортированным выборкам каждого нейрона (solve_ot_1d): β = Σx̄ȳ / Σx̄², α = ȳ − β·x̄
    (у авторов к x добавляется шум 1e-8 против деления на ноль). Возвращает (ω = β, β = α)."""
    x = np.sort(np.asarray(src, np.float64), axis=0)
    y = np.sort(np.asarray(dst, np.float64), axis=0)
    if x.shape != y.shape:
        raise ValueError("Linear-AcT: выборки источника и цели должны быть одного размера (balanced_data)")
    mx, my = x.mean(0, keepdims=True), y.mean(0, keepdims=True)
    x = x + 1e-8 * np.random.default_rng(seed).standard_normal(x.shape)
    xb, yb = x - mx, y - my
    w = (xb * yb).sum(0) / (xb ** 2).sum(0)
    b = my[0] - w * mx[0]
    return w, b


class _Stop(Exception):
    pass


def _pooled_norm_output(be: Any, ids: Sequence[int], layer: int, parts: Sequence[tuple]) -> np.ndarray:
    """Среднее по токенам выхода post_attention_layernorm слоя layer при включённых картах parts;
    прогон обрывается после этого слоя."""
    import torch

    got: dict[str, Any] = {}

    def hook(_m, _a, out):
        got["x"] = out[0].float().mean(0).cpu().numpy()
        raise _Stop

    h = getattr(ST.get_layers(be.model)[layer], "post_attention_layernorm").register_forward_hook(hook)
    try:
        with torch.no_grad(), module_hooks(be.model, parts, Positions(from_pos=0)):
            be.model(input_ids=be._tensor(list(ids)), logits_to_keep=1)
    except _Stop:
        pass
    finally:
        h.remove()
    return got["x"]


def fit_linact_full(be: Any, src: Sequence[Sequence[int]], dst: Sequence[Sequence[int]], seed: int = 0,
                    layers: Sequence[int] | None = None) -> tuple[dict, dict[str, Any]]:
    """Linear-AcT по всем слоям последовательно. src / dst — входы (токены) двух множеств; уравниваются по
    размеру случайной подвыборкой. Карты предыдущих слоёв при съёме — с силой 1 (как у авторов)."""
    rng = np.random.default_rng(seed)
    n = min(len(src), len(dst))
    src = [src[i] for i in sorted(rng.choice(len(src), n, replace=False))]
    dst = [dst[i] for i in sorted(rng.choice(len(dst), n, replace=False))]
    layers = list(range(int(be.n_layers))) if layers is None else list(layers)
    t0 = time.perf_counter()
    parts_payload: list[dict] = []
    hooks: list[tuple] = []
    for L in layers:
        xs = np.stack([_pooled_norm_output(be, ids, L, hooks) for ids in src])
        ys = np.stack([_pooled_norm_output(be, ids, L, hooks) for ids in dst])
        om, bt = linear_ot_1d(xs, ys, seed)
        arr = {"omega": om.astype(np.float32), "beta": bt.astype(np.float32),
               "qlo": xs.min(0).astype(np.float32), "qhi": xs.max(0).astype(np.float32)}
        parts_payload.append({"layer": int(L), "arrays": arr})
        hooks.append((int(L), "post_attention_layernorm", make_fn("linact", arr, 1.0, be.device)))
    payload = {"kind": "linact", "rule": "all", "site": "post_attention_layernorm", "parts": parts_payload}
    return payload, {"fit_seconds": round(time.perf_counter() - t0, 1), "n_per_set": n}


# --------------------------------------------------------------------------
# Направления CLAS
# --------------------------------------------------------------------------


def mean_difference(pos: np.ndarray, neg: np.ndarray) -> np.ndarray:
    """Единичная разность средних позитивных и негативных состояний (ориентирована на позитивные)."""
    v = np.asarray(pos, np.float64).mean(0) - np.asarray(neg, np.float64).mean(0)
    return v / max(np.linalg.norm(v), 1e-12)
