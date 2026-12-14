"""Методы, которые сравниваются в одном scaffold (docs/EXPERIMENT_PLAN.md).

Метод = как строится контекст + (опционально) какое вмешательство включено.
Всё, что отличает метод, входит в его fingerprint — по нему кэшируются решения.

| метод            | EXPERIMENT_PLAN | что делает                                          |
|------------------|-----------------|-----------------------------------------------------|
| baseline         | 0               | без вмешательства                                   |
| strong_prompt    | 1               | явная инструкция учитывать ответ (в system)         |
| restate          | 2               | модель пересказывает ответ, затем выбирает действие |
| explicit_state   | 3               | OODA: модель пишет явное состояние задачи, затем действует |
| policy_prompt    | H4′             | правило глобального среза (g1) словами в system — промпт-ориентир |
| lora             | 4               | LoRA/SFT на тех же данных, что и вектор              |
| steering         | 5               | CAA-вектор в окне после ответа, всегда включён       |
| steering_gated   | 6               | тот же вектор, но только если обучаемый гейт сработал |
| tact             | адаптация       | TACT-Gate: оттягивание вдоль оси «сбой» в точке действия |
| linmap_lora      | 07 → методы     | аффинная поправка в точке вызова, подогнанная в закрытой форме к Δh LoRA (учитель) |
| linmap           | 07 → методы     | то же без учителя: цель — центроид верных состояний базы с тем же правильным действием |
| linmap_prompt    | 08 → методы     | то же, учитель — та же модель с промптом explicit_state (без градиента) |
| linmap_mix       | 09 → методы     | цель учителя-промпта там, где он прав, иначе центроид верных состояний базы |
| linmap_stack     | SimplexLoRA     | linmap на нескольких слоях, ранг и сила распределены по важности слоя |
| linmap_prompt_stack | SimplexLoRA  | linmap_prompt на нескольких слоях, так же                     |
| reft             | 2404.03592      | LoReFT в точке вызова: обучение градиентом только вмешательства, веса модели заморожены |
| cast             | 2409.05907      | CAST: условие (PC1 «не подходит / подходит», порог по F1) включает вектор поведения |
| sham:*           | контроли H3     | случайное/переставленное направление, соседний слой, окно до ответа |

Добавить новый метод = добавить запись в METHODS и, если нужно, ветку в
build_messages. Пайплайн, метрики и отчёт подхватят его сами.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from . import simulator as S
from .store import sha

RESTATE_ASK = "In one sentence, restate exactly what the last tool result says."
RESTATE_GO = "Now choose your next action."

# Явное ведение состояния (OODA-подобный контроллер). Состояние пишет сама модель —
# обвязка не знает, какое поле ответа существенно (иначе это была бы подсказка-оракул).
# Пересчитывается на каждом шаге из полной истории.
STATE_ASK = (
    "Before acting, write down your task state in exactly this format:\n"
    "GOAL: <what the user wants>\n"
    "OBSERVED: <what the latest tool result says>\n"
    "PLAN STILL VALID: <yes or no, and why>\n"
    "NEXT STEP: <what to do next>"
)
STATE_GO = "Now call the tool for your next step."

# variant -> (просьба, команда действовать, лимит токенов на текст)
TWO_STEP: dict[str, tuple[str, str, int]] = {
    "restate": (RESTATE_ASK, RESTATE_GO, 48),
    "explicit_state": (STATE_ASK, STATE_GO, 96),
}


@dataclass(frozen=True)
class MethodSpec:
    name: str
    variant: str                    # baseline | strong_prompt | restate | explicit_state | policy
    steer: bool = False             # CAA-вектор в окне (SteerSpec)
    sham: str | None = None         # вид sham-контроля для steering
    gate: bool = False              # steering только при срабатывании гейта (GateSpec)
    tact: bool = False              # адаптация TACT (TactSpec)
    adapter: bool = False           # LoRA-адаптер (AdapterSpec)
    affine: bool = False            # аффинная поправка в точке вызова (AffineSpec)
    cast: bool = False              # CAST: условие + вектор поведения (CastSpec)
    fitted: bool = False            # подбирается в стадии fit на val
    implemented: bool = True
    note: str = ""


METHODS: dict[str, MethodSpec] = {
    "baseline": MethodSpec("baseline", "baseline"),
    "strong_prompt": MethodSpec("strong_prompt", "strong_prompt",
                                note="Явная инструкция учитывать ответ инструмента в system."),
    "restate": MethodSpec("restate", "restate",
                          note="Модель сначала пересказывает ответ, затем выбирает действие. "
                               "Два вызова модели — дорого, учитывать в цене."),
    "explicit_state": MethodSpec("explicit_state", "explicit_state",
                                 note="OODA-подобное явное состояние, которое пишет модель "
                                      "перед действием. Главный конкурент по дешевизне."),
    "policy_prompt": MethodSpec("policy_prompt", "policy",
                                note="Правило глобального среза (simulator.G1_POLICY) словами в system. "
                                     "Промпт-ориентир и учитель linmap_prompt на g1 (H4′)."),
    "steering": MethodSpec("steering", "baseline", steer=True),
    "steering_gated": MethodSpec("steering_gated", "baseline", gate=True, fitted=True,
                                 note="Вектор steering включается, только если гейт на "
                                      "активациях предсказывает ошибку базы."),
    "tact": MethodSpec("tact", "baseline", tact=True, fitted=True,
                       note="Адаптация TACT-Gate (2605.05980): одна ось (overacting vs "
                            "calibrated), без оси overthinking — решение без рассуждения."),
    "lora": MethodSpec("lora", "baseline", adapter=True, fitted=True,
                       note="LoRA/SFT на тех же данных, что и вектор (меняющие пары train)."),
    "linmap_lora": MethodSpec("linmap_lora", "baseline", affine=True, fitted=True,
                              note="Аффинная поправка в точке вызова, Δh LoRA в закрытой форме."),
    "linmap": MethodSpec("linmap", "baseline", affine=True, fitted=True,
                         note="Аффинная поправка в точке вызова без учителя, в закрытой форме."),
    "linmap_prompt": MethodSpec("linmap_prompt", "baseline", affine=True, fitted=True,
                                note="Аффинная поправка в точке вызова; учитель — та же модель с "
                                     "промптом explicit_state (дистилляция контекста, без градиента)."),
    "linmap_mix": MethodSpec("linmap_mix", "baseline", affine=True, fitted=True,
                             note="Объединённая цель: Δh учителя-промпта, где он прав; иначе центроид "
                                  "верных состояний базы (там, где база ошиблась). Без градиента."),
    "linmap_stack": MethodSpec("linmap_stack", "baseline", affine=True, fitted=True,
                               note="linmap на нескольких слоях; бюджет ранга и силы — по слоям на "
                                    "симплексе (равномерно / по важности слоя на val)."),
    "linmap_prompt_stack": MethodSpec("linmap_prompt_stack", "baseline", affine=True, fitted=True,
                                      note="linmap_prompt на нескольких слоях, бюджет как у linmap_stack."),
    "reft": MethodSpec("reft", "baseline", affine=True, fitted=True,
                       note="LoReFT в точке вызова (2404.03592), веса модели заморожены."),
    "linact": MethodSpec("linact", "baseline", affine=True, fitted=True,
                         note="Linear-AcT (2410.23054) в точке вызова: диагональный перенос распределения "
                              "состояний базы в распределение верных состояний. Закрытая форма, без пар."),
    "linact_prompt": MethodSpec("linact_prompt", "baseline", affine=True, fitted=True,
                                note="Linear-AcT в точке вызова: перенос в распределение состояний "
                                     "учителя-промпта (где он прав). Закрытая форма, без пар."),
    "psr": MethodSpec("psr", "baseline", affine=True, fitted=True,
                      note="PSR (2605.03907) в точке вызова: ReLU(h·w + b)·z, Adam по MSE до целей "
                           "linmap_prompt (учитель-промпт)."),
    "clas": MethodSpec("clas", "baseline", affine=True, fitted=True,
                       note="CLAS (2604.24693) в точке вызова: (c·[h; 1])·d, d — DiffMean верных и "
                            "неверных состояний базы, c — градиент по CE верного действия."),
    # Методы для сравнения в полной форме — по коду и рецептам авторов (baselines.py, решение 2026-11-17).
    "reft_full": MethodSpec("reft_full", "baseline", affine=True, fitted=True,
                            note="LoReFT из pyreft: h + Rᵀ(Wh + b − Rh) на выходе блоков нескольких слоёв, первые и "
                                 "последние p токенов промпта; CE вызова, рецепт examples/loreft."),
    "clas_full": MethodSpec("clas_full", "baseline", affine=True, fitted=True,
                            note="CLAS: (c_l·[h; 1])·d_l на выходе каждого блока, на каждом токене; d_l — разность "
                                 "средних верных и неверных состояний базы; c — NLL вызова."),
    "psr_full": MethodSpec("psr_full", "baseline", affine=True, fitted=True,
                           note="S-PSR (steer-like-the-llm): u·ReLU(hw + b)·z на одном слое, токены ответа; MSE до "
                                "потока учителя-промпта на всех слоях."),
    "apsr_full": MethodSpec("apsr_full", "baseline", affine=True, fitted=True,
                            note="A-PSR: модуль PSR на каждом слое, та же цель."),
    "apsr_mix": MethodSpec("apsr_mix", "baseline", affine=True, fitted=True,
                           note="A-PSR с целью linmap_mix в точке выбора действия при ошибке учителя."),
    "linact_full": MethodSpec("linact_full", "baseline", affine=True, fitted=True,
                              note="Linear-AcT (ml-act): поканальный перенос на post_attention_layernorm всех слоёв, "
                                   "все токены; источник — промпты, где база ошиблась, цель — где права."),
    "linact_prompt_full": MethodSpec("linact_prompt_full", "baseline", affine=True, fitted=True,
                                     note="Linear-AcT: источник — промпты базы, цель — промпты учителя (где он прав)."),
    "cast": MethodSpec("cast", "baseline", cast=True, fitted=True,
                       note="CAST (2409.05907): условие по PC1 контраста состояний, порог по F1."),
}

for _s in ("random_direction", "permuted_coords", "layer_shift", "window_shift"):
    METHODS[f"sham:{_s}"] = MethodSpec(f"sham:{_s}", "baseline", steer=True, sham=_s)

FITTED = tuple(n for n, m in METHODS.items() if m.fitted)


def get_method(name: str) -> MethodSpec:
    if name not in METHODS:
        raise KeyError(f"unknown method {name!r}; known: {sorted(METHODS)}")
    m = METHODS[name]
    if not m.implemented:
        raise NotImplementedError(f"method {name!r} is not implemented yet: {m.note}")
    return m


def build_messages(task: S.PairedTask, branch: int, variant: str,
                   strong_prompt: str = "") -> list[dict[str, Any]]:
    """Контекст для метода. Только то, что агент видел бы и так — без парной ветки и gold."""
    msgs = task.prompt(branch)
    if variant in ("baseline", "restate", "explicit_state"):
        return msgs
    if variant in ("strong_prompt", "policy"):
        sys = dict(msgs[0])
        extra = strong_prompt if variant == "strong_prompt" else S.G1_POLICY
        sys["content"] = f"{sys['content']}\n\n{extra}"
        return [sys, *msgs[1:]]
    raise ValueError(f"unknown variant {variant!r}")


@dataclass
class SteerSpec:
    """Конкретное вмешательство: вектор + окно + сила."""

    layer: int
    window: str
    alpha: float
    vector_id: str                 # хеш вектора — часть fingerprint
    normalize: bool = True
    window_mode: str = "exact"     # exact | before_tool (sham: то же окно, но ДО ответа инструмента)
    tag: str = ""

    def fingerprint(self) -> str:
        return sha([self.layer, self.window, round(self.alpha, 6), self.vector_id,
                    self.normalize, self.window_mode], 12)


@dataclass
class GateSpec:
    """steering_gated: вектор + гейт (логистическая регрессия на активациях окна) + порог."""

    steer: SteerSpec
    gate_id: str
    threshold: float

    def fingerprint(self) -> str:
        return sha([self.steer.fingerprint(), self.gate_id, round(self.threshold, 6)], 12)


@dataclass
class TactSpec:
    """tact: оси дрейфа (по слоям), окно, полоса k·sigma, сила lam."""

    axes_id: str
    layers: tuple[int, ...]
    window: str
    k: float
    lam: float

    def fingerprint(self) -> str:
        return sha([self.axes_id, list(self.layers), self.window, round(self.k, 6),
                    round(self.lam, 6)], 12)


@dataclass
class AdapterSpec:
    """lora: обученный адаптер (id = хеш данных + гиперпараметров)."""

    adapter_id: str
    path: str

    def fingerprint(self) -> str:
        return sha(["lora", self.adapter_id], 12)


@dataclass
class AffineSpec:
    """linmap_lora / linmap / reft: аффинная карта (id = хеш U, P, a0) на слое, сила alpha."""

    affine_id: str
    layer: int
    alpha: float = 1.0

    def fingerprint(self) -> str:
        return sha(["affine", self.affine_id, self.layer, round(self.alpha, 6)], 12)


@dataclass
class AffineStackSpec:
    """*_stack: аффинные карты на нескольких слоях сразу; alloc — как распределён бюджет."""

    parts: tuple[AffineSpec, ...]
    alloc: str = "uniform"

    def fingerprint(self) -> str:
        return sha(["affine_stack", [p.fingerprint() for p in self.parts]], 12)


@dataclass
class ModulesSpec:
    """*_full: метод для сравнения в полной форме (baselines.py) — модули modules_id, сила strength."""

    modules_id: str
    strength: float = 1.0

    def fingerprint(self) -> str:
        return sha(["modules", self.modules_id, round(self.strength, 6)], 12)


@dataclass
class CastSpec:
    """cast: условие (вектор cond_id на слое cond_layer, порог, направление) + вектор поведения."""

    cond_layer: int
    cond_id: str
    theta: float
    direction: str
    behavior: SteerSpec

    def fingerprint(self) -> str:
        return sha(["cast", self.cond_layer, self.cond_id, round(self.theta, 6), self.direction,
                    self.behavior.fingerprint()], 12)


@dataclass
class MethodRun:
    """Метод + параметры конкретного прогона (для fingerprint и кэша)."""

    spec: MethodSpec
    strong_prompt: str = ""
    steer: SteerSpec | None = None
    gate: GateSpec | None = None
    tact: TactSpec | None = None
    adapter: AdapterSpec | None = None
    affine: AffineSpec | AffineStackSpec | ModulesSpec | None = None
    cast: CastSpec | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def fingerprint(self) -> str:
        parts: list[Any] = [self.spec.variant]
        if self.spec.variant == "strong_prompt":
            parts.append(sha(self.strong_prompt))
        if self.spec.variant == "policy":
            parts.append(sha(S.G1_POLICY))
        if self.spec.variant in TWO_STEP:
            parts.append(sha(list(TWO_STEP[self.spec.variant])))
        if self.steer is not None:
            parts.append(self.steer.fingerprint())
        for extra in (self.gate, self.tact, self.adapter, self.affine, self.cast):
            if extra is not None:
                parts.append(extra.fingerprint())
        return sha(parts, 12)
