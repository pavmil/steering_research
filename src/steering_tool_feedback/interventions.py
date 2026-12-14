"""Вмешательства в активации в точке решения (JOURNAL, 2026-10-30): приблизиться к LoRA без
градиентного обучения весов модели.

Диагностика 07: эффект LoRA передаётся через одну позицию — последний токен перед именем действия
(«точка вызова», call_point) — на слоях 22+; изменение, которое делает LoRA, в основном постоянный
сдвиг плюс линейная функция состояния базы. Поэтому все методы здесь — аффинная поправка в одной
позиции одного слоя:  h ← h + α·(h·U·P + a0),  U ∈ R^{d×r}, P ∈ R^{r×d} (ранг r).

linmap_lora — Δh = h_LoRA − h_база, подогнанный в закрытой форме (PCA → ridge → ранг r): LoRA как учитель.
linmap      — без учителя: цель для неверного решения базы — центроид верных состояний с тем же
              правильным действием; для верного — ноль. Та же подгонка в закрытой форме.
linmap_prompt — учитель-промпт: Δh = h(та же модель с промптом explicit_state) − h(база) там, где
              учитель решил верно. Дистилляция контекста в активации без градиента.
linmap_mix  — цель учителя-промпта, где он прав; иначе цель linmap.
*_stack     — те же цели на нескольких слоях сразу; ранг и сила распределены по слоям на симплексе
              (равномерно или по важности слоя — идея SimplexLoRA, 2610.37206).
reft        — LoReFT (Wu et al., 2404.03592): h + Rᵀ(W h + b − R h), R с ортонормированными строками,
              обучается градиентом по CE имени верного действия; при выводе — та же аффинная форма.
linact, linact_prompt — Linear-AcT (2410.23054): диагональный перенос распределения состояний базы в
              распределение верных состояний / состояний учителя, закрытая форма, без пар.
psr         — PSR (2605.03907): ReLU(h·w + b)·z, Adam по MSE до целей linmap_prompt.
clas        — CLAS (2604.24693): (c·[h; 1])·d, d — DiffMean, c — градиент по CE верного действия.
CAST        — Lee et al. (2409.05907): вектор условия (1-я главная компонента центрированного контраста
              «не подходит / подходит»), проверка sim(h, tanh(proj_c h)) против порога θ (слой, θ и
              направление — по F1 на train), вектор поведения добавляется, только если условие сработало.

Здесь — подгонка (numpy / torch); применение — хуки steering.AffineHook и механизм гейта пайплайна.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np


@dataclass
class AffineMap:
    """δ(h) = h·U·P + a0 (строки — позиции). Ранг ≤ r = U.shape[1].
    С гейтом (PSR): δ(h) = ReLU(h·gate_w + gate_b)·(h·U·P + a0)."""

    U: np.ndarray      # [d, r]
    P: np.ndarray      # [r, d]
    a0: np.ndarray     # [d]
    info: dict
    gate_w: np.ndarray | None = None     # [d]
    gate_b: float = 0.0
    hard_gate: bool = False

    def __call__(self, h: np.ndarray) -> np.ndarray:
        h = np.asarray(h, dtype=np.float64)
        out = h @ self.U @ self.P + self.a0
        if self.gate_w is not None:
            score = h @ self.gate_w + self.gate_b
            out = out * ((score > 0) if self.hard_gate else np.maximum(score, 0.0))[..., None]
        return out

    @property
    def rank(self) -> int:
        return int(self.U.shape[1])

    def n_params(self) -> int:
        """Подгоняемые параметры. Метод, чья карта хранится с лишними частями (диагональ Linear-AcT —
        плотной d×d, нулевые U/P у PSR, ReFT и CLAS через U·P), пишет своё число в info["n_params"]."""
        if "n_params" in self.info:
            return int(self.info["n_params"])
        g = 0 if self.gate_w is None else self.gate_w.size + 1
        return int(self.U.size + self.P.size + self.a0.size + g)


def fit_affine(H: np.ndarray, D: np.ndarray, rank: int, n_pcs: int = 32, ridge: float = 10.0,
               seed: int = 0, sample_weight: np.ndarray | None = None) -> AffineMap:
    """Закрытая форма: D ≈ δ(H). Стандартизация → PCA(n_pcs) → ridge → проекция на rank главных
    направлений предсказаний. Всё аффинно, поэтому сворачивается в δ(h) = h·U·P + a0."""
    from sklearn.decomposition import PCA
    from sklearn.linear_model import Ridge

    H = np.asarray(H, dtype=np.float64)
    D = np.asarray(D, dtype=np.float64)
    m, s = H.mean(0), H.std(0) + 1e-6
    Z = (H - m) / s
    k = max(1, min(n_pcs, len(H) - 1, H.shape[1]))
    pca = PCA(n_components=k, random_state=seed).fit(Z)
    # Keep the feature basis fixed for the ablation. Mean-one weights preserve ridge strength.
    if sample_weight is not None:
        w = np.asarray(sample_weight, dtype=float)
        if w.shape != (len(H),) or not np.isfinite(w).all() or np.any(w <= 0):
            raise ValueError("weights must be positive, one per example")
        sample_weight = w / w.mean()
    reg = Ridge(alpha=ridge).fit(pca.transform(Z), D, sample_weight=sample_weight)
    Y = reg.predict(pca.transform(Z))
    mu = np.average(Y, axis=0, weights=sample_weight)
    residual = Y - mu
    if sample_weight is not None:
        residual *= np.sqrt(sample_weight[:, None])
    _u, _sv, vt = np.linalg.svd(residual, full_matrices=False)
    P = vt[: max(1, min(rank, vt.shape[0]))]                     # [r, d]
    # ŷ(h) = ((h − m)/s − pca.mean_)·Cᵀ·coefᵀ + intercept;  проекция: mu + (ŷ − mu)·Pᵀ·P
    L = (np.diag(1.0 / s) @ pca.components_.T @ reg.coef_.T)    # [d, d_out]
    U = L @ P.T                                                  # [d, r]
    y0 = ((-m / s) - pca.mean_) @ pca.components_.T @ reg.coef_.T + reg.intercept_
    a0 = mu + (y0 - mu) @ P.T @ P
    r2 = float(1 - np.sum((D - (H @ U @ P + a0)) ** 2) / max(np.sum(D ** 2), 1e-12))
    return AffineMap(U.astype(np.float32), P.astype(np.float32), a0.astype(np.float32),
                     {"rank": int(P.shape[0]), "n_pcs": k, "ridge": ridge, "train_r2": r2, "n": len(H)})


def contrast_targets(H: np.ndarray, correct: Sequence[bool], gold: Sequence[str]) -> np.ndarray:
    """Цель без учителя: для неверного решения — центроид верных состояний с тем же правильным
    действием минус текущее состояние; для верного — ноль (не трогать то, что уже работает).
    Действие без единого верного примера — центроид всех верных."""
    H = np.asarray(H, dtype=np.float64)
    ok = np.asarray(correct, dtype=bool)
    g = np.asarray(gold)
    if not ok.any():
        raise ValueError("no correct base decisions to aim at")
    allc = H[ok].mean(0)
    cent = {a: (H[ok & (g == a)].mean(0) if np.any(ok & (g == a)) else allc) for a in set(g)}
    D = np.zeros_like(H)
    for i in np.where(~ok)[0]:
        D[i] = cent[g[i]] - H[i]
    return D


def teacher_targets(H: np.ndarray, H_teacher: np.ndarray, teacher_ok: Sequence[bool]) -> np.ndarray:
    """Цель от учителя-промпта: Δh = h(учитель) − h(база) там, где учитель решил верно; иначе ноль
    (не переносить ошибки учителя). Учитель — та же модель с другим промптом, градиента нет."""
    H = np.asarray(H, dtype=np.float64)
    D = np.asarray(H_teacher, dtype=np.float64) - H
    D[~np.asarray(teacher_ok, dtype=bool)] = 0.0
    return D


def mix_targets(D_teacher: np.ndarray, D_contrast: np.ndarray, teacher_ok: Sequence[bool]) -> np.ndarray:
    """Объединённая цель (linmap_mix): цель учителя-промпта там, где он решил верно; иначе — цель
    без учителя (центроид верных состояний базы; ноль, где база и так права). Учитель-промпт лучше
    переносится на новые типы требований, центроид — точнее на знакомых (JOURNAL, прогон 09)."""
    ok = np.asarray(teacher_ok, dtype=bool)[:, None]
    return np.where(ok, np.asarray(D_teacher, dtype=np.float64), np.asarray(D_contrast, dtype=np.float64))


# --------------------------------------------------------------------------
# Контроли зависимости от состояния (HYPOTHESES H3, контроли; замечание тимлида 2026-11-04):
# работает ли именно то, что поправка зависит от h и привязана к своему примеру
# --------------------------------------------------------------------------


def constant_map(am: AffineMap, H: np.ndarray) -> AffineMap:
    """Постоянная поправка: средний сдвиг карты по состояниям train, без части h·U·P."""
    d = am.U.shape[0]
    a0 = am(H).mean(0)
    return AffineMap(np.zeros((d, 1), np.float32), np.zeros((1, d), np.float32), a0.astype(np.float32),
                     {"control": "const", "n": len(H)})


def rotated_map(am: AffineMap, seed: int) -> AffineMap:
    """Случайная поправка той же нормы: δ(h)·Q, Q — случайная ортогональная матрица (равномерно по O(d)).
    Для каждого h норма поправки та же, что у карты, и так же зависит от состояния; направление — случайное."""
    d = am.P.shape[1]
    q, r = np.linalg.qr(np.random.default_rng(seed).standard_normal((d, d)))
    q *= np.sign(np.diag(r))
    return AffineMap(am.U, (am.P.astype(np.float64) @ q).astype(np.float32),
                     (am.a0.astype(np.float64) @ q).astype(np.float32), {"control": "rand", "seed": seed})


def permuted_targets(D: np.ndarray, groups: Sequence[Any] | None = None, seed: int = 0,
                     derange: bool = False) -> np.ndarray:
    """Переставленные соответствия: ненулевые цели перемешиваются между строками (внутри групп, если
    заданы — например, по правильному действию). Набор целей тот же, связь «это состояние → эта цель»
    разорвана. Нулевые цели (учитель ошибся / база и так права) остаются на месте. groups — одномерный
    список хешируемых меток (составную группу передавать строкой, например "ask_user|deadline").

    derange=True — случайный цикл вместо случайной перестановки: в группе из ≥ 2 строк ни одна не
    сохраняет свою цель (в малых группах обычная перестановка часто оставляет строку на месте).
    Строка из группы размера 1 остаётся на месте в обоих режимах; долю сдвинутых — moved_share."""
    D = np.asarray(D, dtype=np.float64)
    out = D.copy()
    active = np.where(np.any(D != 0, axis=1))[0]
    g = np.zeros(len(D), dtype=object) if groups is None else np.asarray(groups, dtype=object)
    if g.ndim != 1 or len(g) != len(D):
        raise ValueError(f"groups: нужен одномерный список длины {len(D)}, получено {g.shape}")
    rng = np.random.default_rng(seed)
    for key in sorted(set(g[active]), key=str):
        idx = active[g[active] == key]
        if derange:
            perm = rng.permutation(idx)
            out[perm] = D[np.roll(perm, -1)]
        else:
            out[idx] = D[rng.permutation(idx)]
    return out


def moved_share(D: np.ndarray, Dp: np.ndarray) -> float:
    """Доля ненулевых целей, которые после перестановки сменились (контроль perm* слабее, если мала)."""
    D, Dp = np.asarray(D), np.asarray(Dp)
    active = np.any(D != 0, axis=1)
    if not active.any():
        return float("nan")
    return float(np.mean(np.any(~np.isclose(Dp[active], D[active]), axis=1)))


# --------------------------------------------------------------------------
# Методы для сравнения в точке вызова (docs/RELATED_WORK.md, «Методы для сравнения»; решение
# 2026-11-14). Адаптации к нашей постановке: одна позиция и один слой, те же данные, что у linmap.
# --------------------------------------------------------------------------


def act_target_states(H: np.ndarray, D: np.ndarray, kind: str) -> np.ndarray:
    """Выборка цели для Linear-AcT из тех же (H, D), что у linmap: contrast — верные состояния базы
    (строки без цели); prompt — состояния учителя там, где он прав (h + Δh)."""
    H, D = np.asarray(H, dtype=np.float64), np.asarray(D, dtype=np.float64)
    active = np.any(D != 0, axis=1)
    if kind == "contrast":
        return H[~active]
    if kind == "prompt":
        return (H + D)[active]
    raise ValueError(f"Linear-AcT: цель {kind!r} не поддержана (contrast | prompt)")


def fit_linear_act(src: np.ndarray, tgt: np.ndarray) -> AffineMap:
    """Linear-AcT (Rodriguez et al., 2410.23054): по каждому измерению a ↦ ω·a + β — линейный перенос
    распределения источника в распределение цели. Оценка по упорядоченным выборкам (квантили на общей
    сетке); пары «пример → цель» не используются. ω — наклон МНК отсортированной цели по отсортированному
    источнику (в статье в знаменателе напечатана сумма квадратов цели, это наклон обратного переноса).
    Отличия от статьи: одна позиция и один слой вместо статистики, усреднённой по токенам, на всех
    слоях; карта не ограничена диапазоном источника. δ(h) = (ω − 1)·h + β — диагональная карта."""
    A, B = np.asarray(src, dtype=np.float64), np.asarray(tgt, dtype=np.float64)
    if len(A) < 2 or len(B) < 2:
        raise ValueError("Linear-AcT: нужно хотя бы по два примера источника и цели")
    m = min(len(A), len(B))
    q = (np.arange(m) + 0.5) / m
    qa, qb = np.quantile(A, q, axis=0), np.quantile(B, q, axis=0)
    ca, cb = qa - qa.mean(0), qb - qb.mean(0)
    w = (ca * cb).sum(0) / np.maximum((ca ** 2).sum(0), 1e-12)
    beta = qb.mean(0) - w * qa.mean(0)
    d = A.shape[1]
    return AffineMap(np.diag(w - 1).astype(np.float32), np.eye(d, dtype=np.float32), beta.astype(np.float32),
                     {"kind": "linear_act", "n_src": len(A), "n_tgt": len(B), "n_params": 2 * d})


def fit_psr(H: np.ndarray, D: np.ndarray, steps: int = 1000, lr: float = 1e-2, seed: int = 0) -> AffineMap:
    """PSR (Heyman, Vandeputte, 2605.03907), S-PSR в одной позиции: δ(h) = ReLU(h·w + b)·z — одно
    направление z, сила зависит от состояния. Градиент (Adam по всему набору) по MSE до целей D —
    тех же (H, D), что у linmap_prompt. В статье — MSE до активаций модели с промптом на слое и выше,
    на всех токенах ответа, только положительные примеры. Возвращает карту с гейтом: U = 0, a0 = z."""
    import torch

    torch.manual_seed(seed)
    Hn, Dn = np.asarray(H, dtype=np.float64), np.asarray(D, dtype=np.float64)
    m, s = Hn.mean(0), Hn.std(0) + 1e-6
    Z = torch.tensor((Hn - m) / s, dtype=torch.float32)
    T = torch.tensor(Dn, dtype=torch.float32)
    d = Z.shape[1]
    w = torch.nn.Parameter(0.01 * torch.randn(d) / d ** 0.5)
    b = torch.nn.Parameter(torch.tensor(1.0))
    z = torch.nn.Parameter(torch.tensor(Dn.mean(0), dtype=torch.float32))
    opt = torch.optim.Adam([w, b, z], lr=lr)
    with torch.enable_grad():
        for _ in range(steps):
            loss = ((torch.relu(Z @ w + b)[:, None] * z - T) ** 2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    wz = w.detach().double().numpy()
    gw = wz / s                                          # Z·w + b = h·(w/s) + (b − (m/s)·w)
    gb = float(b.detach()) - float((m / s) @ wz)
    am = AffineMap(np.zeros((d, 1), np.float32), np.zeros((1, d), np.float32),
                   z.detach().numpy().astype(np.float32), {"kind": "psr", "steps": steps, "lr": lr, "n_params": 2 * d + 1},
                   gw.astype(np.float32), gb)
    am.info["train_r2"] = float(1 - np.sum((Dn - am(Hn)) ** 2) / max(np.sum(Dn ** 2), 1e-12))
    am.info["gate_open"] = float(np.mean(Hn @ gw + gb > 0))
    return am


# --------------------------------------------------------------------------
# Несколько слоёв: бюджет по важности (идея SimplexLoRA, 2610.37206)
# --------------------------------------------------------------------------


def simplex_weights(scores: Sequence[float]) -> np.ndarray:
    """Доли слоёв на симплексе (ω ≥ 0, Σω = 1) пропорционально неотрицательной части важности.
    Все нули — равномерно. В SimplexLoRA важность учится коротким прогревом; здесь она без
    обучения (прирост одного слоя на val)."""
    s = np.clip(np.asarray(scores, dtype=np.float64), 0.0, None)
    if s.sum() <= 0:
        return np.full(len(s), 1.0 / max(len(s), 1))
    return s / s.sum()


def allocate(weights: Sequence[float], rank_budget: int, alpha_total: float,
             max_rank: int) -> list[tuple[int, int, float]]:
    """Бюджет по слоям: ранг r_i = round(R·ω_i) (не больше max_rank), сила α_i = A·ω_i.
    Возвращает (индекс, ранг, сила) для слоёв с ненулевым рангом; Σα по ним ≤ A."""
    out = []
    for i, w in enumerate(np.asarray(weights, dtype=np.float64)):
        r = int(min(max_rank, round(rank_budget * w)))
        if r > 0:
            out.append((i, r, float(alpha_total * w)))
    return out


# --------------------------------------------------------------------------
# CAST
# --------------------------------------------------------------------------


def pc1_direction(pos: np.ndarray, neg: np.ndarray) -> np.ndarray:
    """1-я главная компонента центрированного контраста (CAST): центр μ = (среднее pos + среднее neg)/2;
    знак — от neg к pos. Единичная норма."""
    pos, neg = np.asarray(pos, dtype=np.float64), np.asarray(neg, dtype=np.float64)
    mu = (pos.mean(0) + neg.mean(0)) / 2
    X = np.concatenate([pos - mu, neg - mu])
    _u, _s, vt = np.linalg.svd(X, full_matrices=False)
    v = vt[0]
    if (pos.mean(0) - neg.mean(0)) @ v < 0:
        v = -v
    return v / np.linalg.norm(v)


def cast_similarity(h: np.ndarray, c: np.ndarray) -> np.ndarray:
    """sim(h, tanh(proj_c h)) — как в CAST (2409.05907): косинус состояния и сжатой проекции.

    Знаковонезависима: tanh нечётна, поэтому h·tanh(proj_c h) ≥ 0 — мера выравнивания h с c
    (величины проекции), а не стороны. Классы разделяются, если их проекции различаются по модулю —
    у настоящих скрытых состояний так и есть (большая средняя компонента).
    """
    h = np.atleast_2d(np.asarray(h, dtype=np.float64))
    c = np.asarray(c, dtype=np.float64)
    proj = (h @ c)[:, None] * c[None, :] / (c @ c)
    t = np.tanh(proj)
    num = np.sum(h * t, axis=1)
    den = np.linalg.norm(h, axis=1) * np.linalg.norm(t, axis=1) + 1e-12
    return num / den


def cast_condition(sim: np.ndarray, labels: Sequence[int], n_grid: int = 50) -> dict:
    """Порог θ и направление (> или <) по максимуму F1 на train — как в CAST."""
    y = np.asarray(labels, dtype=int)
    best = {"f1": -1.0}
    for theta in np.quantile(sim, np.linspace(0.02, 0.98, n_grid)):
        for direction in (">", "<"):
            pred = sim > theta if direction == ">" else sim < theta
            tp, fp, fn = np.sum(pred & (y == 1)), np.sum(pred & (y == 0)), np.sum(~pred & (y == 1))
            f1 = 2 * tp / max(2 * tp + fp + fn, 1)
            if f1 > best["f1"]:
                best = {"theta": float(theta), "direction": direction, "f1": float(f1)}
    return best


def cast_fires(sim: float, cond: dict) -> bool:
    return bool(sim > cond["theta"]) if cond["direction"] == ">" else bool(sim < cond["theta"])


# --------------------------------------------------------------------------
# LoReFT
# --------------------------------------------------------------------------


def _train_at_call_point(be: Any, mod: Any, opt: Any, examples: Sequence[tuple[list[int], list[int]]],
                         layer: int, epochs: int, seed: int) -> list[float]:
    """Обучение маленького модуля-поправки в точке вызова одного слоя: CE имени верного действия,
    веса модели заморожены, по одному примеру в случайном порядке. Возвращает средний loss эпох."""
    import torch

    from . import steering as ST

    state = {"pos": -1}

    def hook(_m, _a, out):
        h, rest = ST._split_output(out)
        pos = state["pos"]
        if pos < 0 or h.shape[1] <= pos:
            return out
        x = h[:, pos, :]
        delta = mod(x.float().cpu()).to(device=h.device, dtype=h.dtype)
        h = h.clone()
        h[:, pos, :] = x + delta
        return ST._rejoin_output(h, rest)

    frozen = [p for p in be.model.parameters() if p.requires_grad]
    for p in frozen:
        p.requires_grad_(False)
    handle = ST.get_layers(be.model)[layer].register_forward_hook(hook)
    rng = np.random.default_rng(seed)
    losses: list[float] = []
    try:
        with torch.enable_grad():
            for _ in range(epochs):
                ep = []
                for i in rng.permutation(len(examples)):
                    ids, tgt = examples[i]
                    state["pos"] = len(ids) - 1
                    out = be.model(input_ids=be._tensor(list(ids) + list(tgt[:-1])),
                                   logits_to_keep=len(tgt))
                    logits = out.logits[0].float()
                    loss = torch.nn.functional.cross_entropy(
                        logits, torch.tensor(tgt, dtype=torch.long, device=logits.device))
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
                    ep.append(float(loss.detach()))
                losses.append(float(np.mean(ep)))
    finally:
        handle.remove()
        for p in frozen:
            p.requires_grad_(True)
    return losses


def train_clas(be: Any, examples: Sequence[tuple[list[int], list[int]]], layer: int, direction: np.ndarray,
               lr: float, lr_bias: float, epochs: int, seed: int = 0) -> tuple[AffineMap, dict]:
    """CLAS (2604.24693) в точке вызова одного слоя: δ(h) = (c·[h; 1])·d — направление d задано
    (единичное), коэффициенты c = (c_w, c_b) с нуля обучаются градиентом по CE имени верного действия;
    веса модели заморожены. В статье — каждый токен после каждого блока, NLL ответа.
    Аффинная форма для вывода: U = c_wᵀ, P = dᵀ, a0 = c_b·d (ранг 1)."""
    import time

    import torch

    t0 = time.perf_counter()
    torch.manual_seed(seed)
    dvec = np.asarray(direction, dtype=np.float64)
    dvec = dvec / max(np.linalg.norm(dvec), 1e-12)
    dt = torch.tensor(dvec, dtype=torch.float32)
    d = be.hidden_size

    class CLAS(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.c = torch.nn.Parameter(torch.zeros(d))
            self.cb = torch.nn.Parameter(torch.zeros(()))

        def forward(self, h):                          # h: [1, d] float32 на CPU
            return (h @ self.c + self.cb)[:, None] * dt

    mod = CLAS().float()
    opt = torch.optim.AdamW([{"params": [mod.c], "lr": lr}, {"params": [mod.cb], "lr": lr_bias}],
                            weight_decay=0.0)
    losses = _train_at_call_point(be, mod, opt, examples, layer, epochs, seed)
    cw = mod.c.detach().double().numpy()
    cb = float(mod.cb.detach())
    am = AffineMap(cw[:, None].astype(np.float32), dvec[None, :].astype(np.float32), (cb * dvec).astype(np.float32),
                   {"rank": 1, "layer": layer, "lr": lr, "lr_bias": lr_bias, "epochs": epochs, "n_params": d + 1})
    info = {"train_seconds": round(time.perf_counter() - t0, 1),
            "epoch_losses": [round(x, 4) for x in losses], "n_trainable": d + 1, "n_examples": len(examples)}
    return am, info


def train_loreft(be: Any, examples: Sequence[tuple[list[int], list[int]]], layer: int, rank: int,
                 lr: float, epochs: int, seed: int = 0) -> tuple[AffineMap, dict]:
    """LoReFT в точке вызова одного слоя: h + Rᵀ(W h + b − R h), R — ортонормированные строки
    (параметризация orthogonal). Обучение — CE имени верного действия; веса модели заморожены.

    examples — (ids промпта + префикса вызова, токены имени действия). Возвращает аффинную форму
    для вывода: δ(h) = h·(Wᵀ − Rᵀ)·R + b·R, и сведения о цене обучения.
    """
    import time

    import torch
    from torch.nn.utils import parametrizations

    t0 = time.perf_counter()
    torch.manual_seed(seed)
    d = be.hidden_size

    class LoReFT(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.R = torch.nn.Linear(d, rank, bias=False)
            parametrizations.orthogonal(self.R)
            self.W = torch.nn.Linear(d, rank)

        def forward(self, h):                          # h: [1, d] float32 на CPU
            Rw = self.R.weight
            return (self.W(h) - h @ Rw.T) @ Rw         # Rᵀ(W h + b − R h)

    mod = LoReFT().float()                             # маленький модуль живёт на CPU
    opt = torch.optim.AdamW(mod.parameters(), lr=lr, weight_decay=0.0)
    losses = _train_at_call_point(be, mod, opt, examples, layer, epochs, seed)
    with torch.no_grad():
        R = mod.R.weight.detach().double().numpy()           # [r, d]
        W = mod.W.weight.detach().double().numpy()           # [r, d]
        b = mod.W.bias.detach().double().numpy()             # [r]
    am = AffineMap((W.T - R.T).astype(np.float32), R.astype(np.float32), (b @ R).astype(np.float32),
                   {"rank": rank, "layer": layer, "lr": lr, "epochs": epochs,
                    "n_params": int(sum(p.numel() for p in mod.parameters()))})
    info = {"train_seconds": round(time.perf_counter() - t0, 1),
            "epoch_losses": [round(x, 4) for x in losses],
            "n_trainable": int(sum(p.numel() for p in mod.parameters())), "n_examples": len(examples)}
    return am, info
