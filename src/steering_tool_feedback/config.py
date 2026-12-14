"""Конфиг эксперимента: один объект, который полностью описывает прогон.

Новый эксперимент = новый ноутбук с другим набором переопределений:

    cfg = ExperimentConfig.make(
        name="h2-baseline-qwen3-1.7b",
        hypothesis="H2",
        overrides={"model.name": "Qwen/Qwen3-1.7B", "data.n_tasks": 160},
    )

Хеш конфига (`cfg.hash()`) — ключ кэшей и часть run_id; при любом изменении
параметров результаты не перепутаются со старыми. Поля `name`, `notes` и
`notebook` и `hypothesis` в хеш не входят: они описывают прогон, а не меняют вычисления.
"""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

WINDOW_KINDS = ("tool_content", "field_read", "post_message", "pre_action", "action_point")
SHAMS = ("random_direction", "permuted_coords", "layer_shift", "window_shift")

DEFAULT_STRONG_PROMPT = (
    "Before choosing your next action, re-read the most recent tool result. "
    "Base the next action strictly on what that result says. If it contradicts "
    "your current plan (for example, something is unavailable or access is denied), "
    "change the plan accordingly instead of continuing as before."
)


@dataclass
class ModelCfg:
    name: str = "mock"                 # HF id, локальная папка или "mock"
    device: str = "auto"               # auto | cpu | mps | cuda
    dtype: str = "auto"                # auto | float32 | float16 | bfloat16
    enable_thinking: bool | None = False   # в chat template, если он это понимает
    max_new_tokens: int = 96           # только для decision.mode="generate"
    action_prefix: str | None = None   # если формат вызова не определился из шаблона
    action_suffix: str | None = None


@dataclass
class DataCfg:
    generator: str = "v3"              # v2 — явный смысл ответа; v3 — смысл относительно цели;
                                       # g1 — глобальный срез H4′ (правило ask_user, контрольные пары)
    goal_tasks: int = 0  # дополнительные пары со сменой цели в пилоте v3
    extra_train_pairs: int = 0  # продолжение потока v3 после исходного разбиения
    n_tasks: int = 120
    seed: int = 0
    split: tuple[float, float, float] = (0.5, 0.2, 0.3)
    stratify_pair_type: bool = False   # делить train/val/test внутри каждого типа пары (для g1)
    use_tools_schema: bool = True
    k_post: int = 4


@dataclass
class DecisionCfg:
    # scored   — выбор действия по log-prob вызова каждого инструмента сразу после
    #            промпта (без рассуждения). Детерминированно и быстро: основной режим.
    # generate — модель генерирует ответ (с рассуждением, если оно включено),
    #            действие извлекается парсером. Медленно; для финальной проверки.
    mode: str = "scored"
    n_trials: int = 1                  # для generate с семплированием (pass^k)
    temperature: float = 0.0           # 0 = жадно


@dataclass
class ProbeCfg:
    layers: list[int] | str = "auto"   # "auto" = ~6 слоёв равномерно по глубине
    n_auto_layers: int = 6
    windows: list[str] = field(default_factory=lambda: ["field_read", "post_message", "pre_action"])


@dataclass
class SteerCfg:
    layers: list[int] | str = "auto"   # "auto" = лучшие по probe (top_k_layers)
    top_k_layers: int = 3
    windows: list[str] = field(default_factory=lambda: ["field_read", "post_message", "pre_action"])
    alphas: list[float] = field(default_factory=lambda: [0.25, 0.5, 1.0, 2.0, 4.0])
    normalize: bool = True
    min_class_examples: int = 4        # минимум верных И неверных решений на train для CAA
    max_specificity_drop: float = 0.05 # допустимое падение специфичности на val (METRICS.md)


@dataclass
class EpisodeCfg:
    # Многошаговый эпизод от точки решения пары (episodes.py). Первое решение —
    # то же, что в одношаговом протоколе; дальше среда исполняет действия агента.
    enabled: bool = True
    max_steps: int = 4                 # бюджет решений агента в эпизоде
    arg_tokens: int = 40               # сколько токенов модель пишет на аргументы вызова
    on_val: bool = True                # эпизоды и на val (картина до test), не только на test


@dataclass
class LoraCfg:
    # LoRA/SFT на ТЕХ ЖЕ данных, что и вектор steering: меняющие пары train,
    # обе ветки; цель — верный вызов. Гиперпараметры выбираются на val (grid).
    rank: int = 8
    lora_alpha: int = 16
    dropout: float = 0.05
    target_modules: list[str] = field(default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj"])
    grid: list[dict] = field(default_factory=lambda: [{"lr": 1e-4, "epochs": 2},
                                                      {"lr": 3e-4, "epochs": 2}])
    grad_accum: int = 4
    train_dtype: str = "float32"       # обучение адаптера; оценка — в dtype модели
    seed: int = 0


@dataclass
class GateCfg:
    # Обучаемый гейт: логистическая регрессия на активациях в окне вмешательства
    # предсказывает «база ошибётся». Обучается на train (меняющие + инвариантные
    # пары), порог — на val. На входе только активации промпта: без oracle-метки,
    # парной ветки и будущего.
    thresholds: list[float] = field(default_factory=lambda: [0.3, 0.5, 0.7])
    C: float = 0.1


@dataclass
class TactCfg:
    # Адаптация TACT (2605.05980, TACT-Gate/Cap): ось «игнорирует ответ (overacting)
    # vs верно» по train, вмешательство в точке действия на top-K слоях, только
    # если проекция выходит из полосы k·σ откалиброванных шагов.
    window: str = "action_point"
    k: float = 2.0
    lambdas: list[float] = field(default_factory=lambda: [0.5, 1.0, 1.5, 2.0])
    layer_frac: float = 0.15           # TACT: 10 из 64 слоёв; у нас доля от n_layers
    min_layers: int = 2


@dataclass
class ActCfg:
    # Вмешательства в точке вызова (interventions.py): линейное в закрытой форме (с LoRA-учителем
    # и без), LoReFT, CAST. Слои "auto" — доли глубины (на 28 слоях: 16, 18, 20, 22, 24, 26).
    layers: list[int] | str = "auto"
    layer_fracs: list[float] = field(default_factory=lambda: [0.57, 0.64, 0.71, 0.79, 0.86, 0.93])
    ranks: list[int] = field(default_factory=lambda: [4, 8, 16])
    alphas: list[float] = field(default_factory=lambda: [0.5, 1.0, 1.5])
    n_pcs: int = 32
    ridge: float = 10.0
    reft_layer_fracs: list[float] = field(default_factory=lambda: [0.64, 0.79, 0.93])
    reft_rank: int = 4
    reft_lr: float = 2e-3
    reft_epochs: int = 3
    # Сетка LoReFT: [{"rank": 4, "lr": 2e-3, "epochs": 3}, ...]; пусто — одна конфигурация выше.
    reft_grid: list[dict] = field(default_factory=list)
    # Методы для сравнения в точке вызова (RELATED_WORK, «Методы для сравнения»; решение 2026-11-14):
    # linact* — Linear-AcT (сила act_alphas); psr — PSR (Adam psr_steps шагов, psr_lr; сила psr_alphas);
    # clas — CLAS (слои clas_layer_fracs, сетка clas_lrs, lr смещения clas_lr_bias, clas_epochs эпох).
    act_alphas: list[float] = field(default_factory=lambda: [0.25, 0.5, 0.75, 1.0, 1.5])
    psr_alphas: list[float] = field(default_factory=lambda: [0.5, 1.0, 1.5, 2.0, 3.0])
    psr_steps: int = 1000
    psr_lr: float = 1e-2
    clas_layer_fracs: list[float] = field(default_factory=lambda: [0.64, 0.79, 0.93])
    clas_lrs: list[float] = field(default_factory=lambda: [1e-3, 3e-3])
    clas_lr_bias: float = 0.1
    clas_epochs: int = 3
    clas_alphas: list[float] = field(default_factory=lambda: [0.5, 1.0, 1.5])
    cast_behavior_fracs: list[float] = field(default_factory=lambda: [0.57, 0.71, 0.86])
    cast_alphas: list[float] = field(default_factory=lambda: [0.5, 1.0, 2.0])
    # linmap_prompt: учитель — та же модель с двухшаговым промптом (methods.TWO_STEP) или с
    # одношаговым методом-промптом: policy_prompt — правило глобального среза g1 в system (H4′).
    teacher: str = "explicit_state"
    # *_stack: все слои layers сразу; бюджет ранга R = stack_rank × число слоёв и сила A — по слоям
    # на симплексе: uniform (поровну) или importance (по приросту одного слоя на val, SimplexLoRA).
    stack_allocs: list[str] = field(default_factory=lambda: ["uniform", "importance"])
    stack_alphas: list[float] = field(default_factory=lambda: [1.0, 1.5, 2.0, 3.0])
    stack_rank: int = 8
    # Отбор (JOURNAL, решение 2026-10-31): "val" — успех на val; "val+loto" — среднее успеха на val и
    # на отложенном типе требований внутри train (карта подгоняется без задач этого типа, оценка — на
    # них; по типам из loto_kinds, результат объединяется). Ограничение на специфичность — на val.
    select: str = "val"
    loto_kinds: list[str] = field(default_factory=lambda: ["deadline", "quantity", "budget"])


@dataclass
class FullCfg:
    # Методы для сравнения в полной форме (baselines.py; решение Павла 2026-11-17 — по коду и рецептам
    # авторов, а не упрощённые версии в одной позиции). Данные — те же, что у LoRA; градиентные методы
    # учатся на копии модели в train_dtype (как LoRA); выбор — на val тем же правилом.
    train_dtype: str = "float32"
    seed: int = 0
    # LoReFT (pyreft, examples/loreft): слои "all" | k (равномерно по глубине) | список; позиции f{p}+l{p}
    # со share_weights; ранг, dropout вмешательства, wd без смещений, разогрев, обрезка нормы 1.0.
    # reft_save_epochs — промежуточные чекпойнты того же прогона (эпоха — гиперпараметр, как у LoRA).
    reft_grid: list[dict] = field(default_factory=lambda: [{"layers": "all", "lr": 9e-4}, {"layers": "all", "lr": 3e-3}])
    reft_rank: int = 8
    reft_positions: int = 7
    reft_epochs: int = 6
    reft_save_epochs: list[int] = field(default_factory=lambda: [2, 4])
    reft_dropout: float = 0.05
    reft_weight_decay: float = 0.0
    reft_warmup_ratio: float = 0.1
    reft_grad_accum: int = 8
    # CLAS: все слои, все токены; c с нуля; лучшая эпоха — по loss на отложенной части train.
    clas_grid: list[dict] = field(default_factory=lambda: [{"lr": 3e-3, "lr_bias": 3e-3},
                                                           {"lr": 3e-3, "lr_bias": 0.5}])
    clas_epochs: int = 8
    clas_grad_accum: int = 10
    clas_val_frac: float = 0.1
    # PSR (FocusedSteeringModule): S-PSR — по одному слою из psr_layer_fracs, A-PSR — все слои.
    psr_layer_fracs: list[float] = field(default_factory=lambda: [0.5])
    psr_epochs: int = 15
    psr_lr: float = 1e-3
    psr_weight_decay: float = 1e-6
    psr_reg: float = 0.1
    psr_strengths: list[float] = field(default_factory=lambda: [0.5, 1.0, 1.5, 2.0])
    # Linear-AcT: сила λ
    linact_strengths: list[float] = field(default_factory=lambda: [0.25, 0.5, 0.75, 1.0])


@dataclass
class TransferCfg:
    # Разведка переноса (Experiment.transfer): методы, выбранные на val, на задачах с типами
    # требований, которых не было в train (unseen), и со знакомыми типами на свежем seed (seen).
    n_tasks: int = 100
    seed: int = 101
    seen: list[str] = field(default_factory=lambda: ["deadline", "quantity", "budget"])
    unseen: list[str] = field(default_factory=lambda: ["rating", "warranty"])
    episode_methods: list[str] = field(default_factory=lambda: ["baseline", "steering", "lora"])


@dataclass
class EvalCfg:
    methods: list[str] = field(default_factory=lambda: ["baseline", "strong_prompt", "steering"])
    shams: list[str] = field(default_factory=lambda: list(SHAMS))
    strong_prompt: str = DEFAULT_STRONG_PROMPT
    n_boot: int = 10_000
    h2_max_sensitivity: float = 0.9    # выше — ошибок после ответа мало, разрыва нет (H2 против)
    reopen_test_reason: str | None = None  # повторное открытие test — только с причиной


@dataclass
class ExperimentConfig:
    name: str = "unnamed"
    hypothesis: str = "explore"        # H1 | H2 | H3 | H4 | explore
    notebook: str = ""
    notes: str = ""
    model: ModelCfg = field(default_factory=ModelCfg)
    data: DataCfg = field(default_factory=DataCfg)
    decision: DecisionCfg = field(default_factory=DecisionCfg)
    probe: ProbeCfg = field(default_factory=ProbeCfg)
    steer: SteerCfg = field(default_factory=SteerCfg)
    episode: EpisodeCfg = field(default_factory=EpisodeCfg)
    lora: LoraCfg = field(default_factory=LoraCfg)
    gate: GateCfg = field(default_factory=GateCfg)
    tact: TactCfg = field(default_factory=TactCfg)
    act: ActCfg = field(default_factory=ActCfg)
    full: FullCfg = field(default_factory=FullCfg)
    transfer: TransferCfg = field(default_factory=TransferCfg)
    eval: EvalCfg = field(default_factory=EvalCfg)

    _DESCRIPTIVE = ("name", "hypothesis", "notes", "notebook")

    # ------------------------------------------------------------------
    @classmethod
    def make(cls, name: str | None = None, hypothesis: str | None = None,
             overrides: dict[str, Any] | None = None, base: str | Path | None = None,
             **top: Any) -> "ExperimentConfig":
        """Базовый конфиг (по умолчанию или из YAML) + переопределения.

        overrides — точечные ключи: {"model.name": "...", "steer.alphas": [1, 2]}
        или вложенные словари: {"model": {"name": "..."}}.
        name / hypothesis перекрывают значения из YAML, только если заданы.
        """
        cfg = load_yaml(base) if base else cls()
        if name is not None:
            cfg.name = name
        if hypothesis is not None:
            cfg.hypothesis = hypothesis
        for k, v in top.items():
            _set(cfg, k, v)
        for k, v in _flatten(overrides or {}).items():
            _set(cfg, k, v)
        cfg.validate()
        return cfg

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    def compute_dict(self) -> dict[str, Any]:
        """То, что влияет на вычисления (без описательных полей)."""
        d = self.to_dict()
        for k in self._DESCRIPTIVE:
            d.pop(k, None)
        if not d["data"]["extra_train_pairs"]:
            d["data"].pop("extra_train_pairs")
        if not d["data"]["goal_tasks"]:
            d["data"].pop("goal_tasks")  # сохранить хеш прежних конфигураций
        d["eval"].pop("reopen_test_reason", None)   # причина — описание, не параметр
        return d

    def hash(self) -> str:
        blob = json.dumps(self.compute_dict(), sort_keys=True, default=str)
        return hashlib.sha256(blob.encode()).hexdigest()[:10]

    def diff_from_default(self) -> dict[str, tuple[Any, Any]]:
        """Что поменяли относительно конфига по умолчанию — для журнала."""
        base = _flatten(ExperimentConfig().compute_dict())
        cur = _flatten(self.compute_dict())
        return {k: (base.get(k), v) for k, v in cur.items() if base.get(k) != v}

    def validate(self) -> None:
        if self.decision.mode not in ("scored", "generate"):
            raise ValueError("decision.mode must be 'scored' or 'generate'")
        if abs(sum(self.data.split) - 1.0) > 1e-9:
            raise ValueError("data.split must sum to 1")
        for w in list(self.probe.windows) + list(self.steer.windows):
            if w not in WINDOW_KINDS:
                raise ValueError(f"unknown window {w!r}; choose from {WINDOW_KINDS}")
        for s in self.eval.shams:
            if s not in SHAMS:
                raise ValueError(f"unknown sham {s!r}; choose from {SHAMS}")
        if self.decision.mode == "scored" and self.decision.n_trials != 1:
            raise ValueError("scored mode is deterministic: decision.n_trials must be 1")
        if self.decision.n_trials > 1 and self.decision.temperature <= 0:
            raise ValueError("n_trials > 1 needs temperature > 0, otherwise trials are identical")
        if self.data.extra_train_pairs < 0 or (self.data.extra_train_pairs and
                                              (self.data.generator != "v3" or self.data.goal_tasks)):
            raise ValueError("extra_train_pairs requires standard v3 and a nonnegative count")
        if self.data.goal_tasks < 0 or (self.data.goal_tasks and self.data.generator != "v3"):
            raise ValueError("data.goal_tasks must be nonnegative and requires v3 when enabled")
        if self.data.generator not in ("v2", "v3", "g1"):
            raise ValueError("data.generator must be 'v2', 'v3' or 'g1'")
        if self.data.generator == "g1" and self.episode.enabled:
            raise ValueError("g1 (глобальный срез): многошаговые эпизоды не определены — ask_user "
                             "завершает эпизод. Поставьте episode.enabled=False (docs/METRICS.md).")
        if self.tact.window not in WINDOW_KINDS:
            raise ValueError(f"unknown tact.window {self.tact.window!r}")
        if self.episode.max_steps < 1:
            raise ValueError("episode.max_steps must be >= 1")
        if self.full.train_dtype not in ("float32", "float16", "bfloat16"):
            raise ValueError("full.train_dtype must be float32, float16 or bfloat16")
        for g in self.full.reft_grid:
            if "lr" not in g or set(g) - {"layers", "lr", "rank", "positions", "epochs"}:
                raise ValueError(f"full.reft_grid entries: lr and optional layers/rank/positions/epochs, got {g}")
        for g in self.full.clas_grid:
            if set(g) != {"lr", "lr_bias"}:
                raise ValueError(f"full.clas_grid entries need exactly lr and lr_bias, got {g}")
        for g in self.lora.grid:
            if set(g) - {"lr", "epochs"} or not {"lr", "epochs"} <= set(g):
                raise ValueError(f"lora.grid entries need exactly lr and epochs, got {g}")

    def save_yaml(self, path: str | Path) -> None:
        import yaml

        Path(path).write_text(yaml.safe_dump(self.to_dict(), allow_unicode=True, sort_keys=False))


def load_yaml(path: str | Path) -> ExperimentConfig:
    import yaml

    raw = yaml.safe_load(Path(path).read_text()) or {}
    cfg = ExperimentConfig()
    for k, v in _flatten(raw).items():
        _set(cfg, k, v)
    cfg.validate()
    return cfg


# --------------------------------------------------------------------------


_SECTIONS = ("model", "data", "decision", "probe", "steer", "episode", "lora", "gate", "tact",
             "act", "full", "transfer", "eval")


def _flatten(d: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict) and (k in _SECTIONS or prefix):
            out.update(_flatten(v, key + "."))
        else:
            out[key] = v
    return out


def _set(cfg: ExperimentConfig, dotted: str, value: Any) -> None:
    parts = dotted.split(".")
    obj: Any = cfg
    for p in parts[:-1]:
        if not hasattr(obj, p):
            raise KeyError(f"unknown config section {p!r} in {dotted!r}")
        obj = getattr(obj, p)
    leaf = parts[-1]
    if not dataclasses.is_dataclass(obj) or leaf not in {f.name for f in dataclasses.fields(obj)}:
        raise KeyError(f"unknown config key {dotted!r}")
    if isinstance(getattr(obj, leaf), tuple) and isinstance(value, list):
        value = tuple(value)
    setattr(obj, leaf, copy.deepcopy(value))
