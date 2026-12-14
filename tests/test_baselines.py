"""Методы для сравнения в полной форме (baselines.py): позиции, хуки, совпадение с pyreft, обучение на малой Qwen3."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from steering_tool_feedback import baselines as BL  # noqa: E402


class TinyBe:
    """Минимальный бэкенд: малая случайная Qwen3 на CPU."""

    def __init__(self, n_layers: int = 4, seed: int = 0):
        from transformers import Qwen3Config, Qwen3ForCausalLM

        cfg = Qwen3Config(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=n_layers,
                          num_attention_heads=4, num_key_value_heads=2, head_dim=8)
        torch.manual_seed(seed)
        self.model = Qwen3ForCausalLM(cfg).eval()
        self.hidden_size, self.n_layers, self.device = 32, n_layers, "cpu"

    def _tensor(self, ids):
        return torch.tensor([list(ids)], dtype=torch.long)


def _examples(n=12, seed=0, lp=20, la=4):
    rng = np.random.default_rng(seed)
    return [(list(rng.integers(0, 64, lp)), list(rng.integers(0, 64, la))) for _ in range(n)]


def test_positions_rules_and_count():
    p = BL.positions_for("fl:3", 20)
    assert p.explicit == (0, 1, 2, 17, 18, 19) and p.start == 0
    assert BL.positions_for("fl:7", 6).explicit == (0, 1, 2, 3, 4, 5)        # first_n = min(n // 2, p)
    a = BL.positions_for("answer", 20)
    assert a.from_pos == 19 and a.start == 19 and not a.is_all
    assert BL.positions_for("all", 5).is_all
    with pytest.raises(ValueError):
        BL.positions_for("x", 5)
    for pos in (p, a, BL.Positions(explicit=(3, 30), from_pos=10)):
        for lo, hi in ((0, 25), (5, 40), (19, 22)):
            m = pos.mask(torch.arange(lo, hi))
            assert int(m.sum()) == pos.count(lo, hi)


def test_positions_match_pyreft():
    pyreft = pytest.importorskip("pyreft")
    for n, p in ((40, 7), (9, 7), (30, 5)):
        locs = pyreft.get_intervention_locations(last_position=n, first_n=p, last_n=p, pad_mode="first",
                                                 num_interventions=2, share_weights=True)
        want = sorted(x for x in locs[0] if x >= 0)
        assert sorted(BL.positions_for(f"fl:{p}", n).explicit) == want


def test_module_hook_rejects_positional_rule_off_block():
    with pytest.raises(ValueError):
        BL.ModuleHook(0, lambda x: x, BL.positions_for("answer", 5), site="post_attention_layernorm")


def test_loreft_hook_equals_pyvene_forward():
    pyreft = pytest.importorskip("pyreft")
    be = TinyBe()
    BL.register_pyvene(be.model)
    Loreft32 = BL._loreft_class()
    layers, rank, p = (1, 3), 2, 3
    torch.manual_seed(1)
    reps = [{"layer": L, "component": "block_output", "low_rank_dimension": rank,
             "intervention": Loreft32(embed_dim=32, low_rank_dimension=rank, dtype=torch.float32)} for L in layers]
    reft = pyreft.get_reft_model(be.model, pyreft.ReftConfig(representations=reps), set_device=True)
    ivs = list(reft.interventions.values())
    with torch.no_grad():
        for iv in ivs:                                    # не нулевое вмешательство
            iv.learned_source.weight.normal_(0, 0.5)
            iv.learned_source.bias.normal_(0, 0.5)
    ids = list(np.random.default_rng(0).integers(0, 64, 16))
    locs = pyreft.get_intervention_locations(last_position=len(ids), first_n=p, last_n=p, pad_mode="first",
                                             num_interventions=len(layers), share_weights=True)
    with torch.no_grad():
        base = be.model(input_ids=be._tensor(ids)).logits
        _, cf = reft({"input_ids": be._tensor(ids)}, unit_locations={"sources->base": (None, [[x] for x in locs])})
        parts = [(L, "block", BL.make_fn("loreft", BL.loreft_arrays(iv), 1.0, "cpu")) for L, iv in zip(layers, ivs)]
        with BL.module_hooks(be.model, parts, BL.positions_for(f"fl:{p}", len(ids))) as g:
            ours = be.model(input_ids=be._tensor(ids)).logits
    assert (cf.logits - base).abs().max() > 1e-3                 # вмешательство что-то меняет
    assert torch.allclose(ours, cf.logits, atol=1e-5)
    assert g.n_applied == 2 * p and g.positions_source in ("cache_position", "position_ids")


def test_loreft_gradients_equal_pyvene():
    """Обучение через наш хук даёт тот же loss и те же градиенты модулей pyreft, что pyvene с labels."""
    pyreft = pytest.importorskip("pyreft")
    be = TinyBe()
    BL.register_pyvene(be.model)
    Loreft32 = BL._loreft_class()
    layers, rank, p = (0, 2), 2, 3
    torch.manual_seed(2)
    ivs = [Loreft32(embed_dim=32, low_rank_dimension=rank, dtype=torch.float32) for _ in layers]
    with torch.no_grad():
        for iv in ivs:
            iv.learned_source.weight.normal_(0, 0.5)
    reps = [{"layer": L, "component": "block_output", "low_rank_dimension": rank, "intervention": iv}
            for L, iv in zip(layers, ivs)]
    prompt, answer = _examples(1, seed=5)[0]
    ids = prompt + answer
    with BL._frozen(be.model):
        reft = pyreft.get_reft_model(be.model, pyreft.ReftConfig(representations=reps), set_device=True)
        locs = pyreft.get_intervention_locations(last_position=len(prompt), first_n=p, last_n=p, pad_mode="first",
                                                 num_interventions=2, share_weights=True)
        with torch.enable_grad():
            _, cf = reft({"input_ids": be._tensor(ids)}, unit_locations={"sources->base": (None, [[x] for x in locs])},
                         labels=torch.tensor([[-100] * len(prompt) + answer]))
            cf.loss.backward()
        ref_loss = float(cf.loss.detach())
        ref = [q.grad.clone() for iv in ivs for q in iv.parameters()]
        for iv in ivs:
            iv.zero_grad()
    with BL._frozen(be.model), BL.module_hooks(be.model, [(L, "block", iv) for L, iv in zip(layers, ivs)],
                                               BL.positions_for(f"fl:{p}", len(prompt))):
        with torch.enable_grad():
            loss = BL._ce_on_answer(be.model, be._tensor, prompt, answer)
            loss.backward()
    ours = [q.grad for iv in ivs for q in iv.parameters()]
    assert abs(float(loss) - ref_loss) < 1e-5
    assert all(torch.allclose(a, b, atol=1e-6) for a, b in zip(ours, ref))


def test_loreft_training_and_payload_roundtrip(tmp_path):
    pytest.importorskip("pyreft")
    be = TinyBe()
    out, info = BL.train_loreft_pyreft(be, _examples(), [1, 3], 2, 3, 1e-2, 3, grad_accum=4, save_epochs=(1,))
    assert sorted(out) == [1, 3] and info["epoch_losses"][-1] < info["epoch_losses"][0]
    pay = out[3]
    assert pay["rule"] == "fl:3" and [x["layer"] for x in pay["parts"]] == [1, 3]
    R = pay["parts"][0]["arrays"]["R"]
    assert np.allclose(R.T @ R, np.eye(2), atol=1e-4)            # ортонормированные столбцы (параметризация pyreft)
    assert BL.n_trainable(pay) == 2 * (32 * 2 + 2 * 32 + 2)
    BL.save_payload(tmp_path / "x.npz", pay)
    back = BL.load_payload(tmp_path / "x.npz")
    assert back["rule"] == pay["rule"] and np.allclose(back["parts"][1]["arrays"]["W"], pay["parts"][1]["arrays"]["W"])
    assert all(p.requires_grad for p in be.model.parameters())     # флаги модели восстановлены


def test_clas_zero_init_is_identity_and_training():
    be = TinyBe()
    ex = _examples()
    dirs = {L: np.random.default_rng(L).normal(size=32) for L in range(4)}
    arrays = {"c": np.zeros(33, np.float32), "d": BL.mean_difference(np.ones((2, 32)), np.zeros((2, 32)))}
    ids = ex[0][0]
    with torch.no_grad():
        base = be.model(input_ids=be._tensor(ids)).logits
        with BL.module_hooks(be.model, [(L, "block", BL.make_fn("clas", arrays, 1.0, "cpu")) for L in range(4)],
                             BL.Positions(from_pos=0)) as g:
            same = be.model(input_ids=be._tensor(ids)).logits
    assert torch.allclose(base, same) and g.n_applied == len(ids) and g.positions_source == "all"
    pay, info = BL.train_clas_full(be, ex, dirs, 1e-2, 1e-2, epochs=3, grad_accum=4)
    assert info["epoch_losses"][-1] < info["epoch_losses"][0]
    assert 1 <= info["best_epoch"] <= 3 and info["n_val_examples"] == 1 and info["n_examples"] == 11
    assert [p["layer"] for p in pay["parts"]] == [0, 1, 2, 3] and BL.n_trainable(pay) == 4 * 33
    assert np.isclose(np.linalg.norm(pay["parts"][0]["arrays"]["d"]), 1.0)


def test_psr_formula_and_training():
    w, b, z = np.ones(4, np.float32), np.array([-1.0], np.float32), np.arange(4, dtype=np.float32)
    fn = BL.make_fn("psr", {"w": w, "b": b, "z": z}, 2.0, "cpu")
    x = torch.tensor([[1.0, 0, 0, 0], [1.0, 1, 1, 0]])
    want = x + 2 * torch.relu(x.sum(-1) - 1)[:, None] * torch.arange(4.0)
    assert torch.allclose(fn(x), want)
    be = TinyBe()
    rng = np.random.default_rng(3)
    ex = [(s, list(rng.integers(0, 64, 26)), a) for s, a in _examples(6)]
    pay, info = BL.train_psr_full(be, ex, [1, 2], epochs=4, lr=1e-2)
    assert info["epoch_psi_normalized"][-1] < info["epoch_psi_normalized"][0]
    # кэш учителя — только отрезок ответа (последний токен ввода + 4 токена ответа) на 4 слоях, float32
    assert info["teacher_cache_bytes"] == 6 * 4 * 5 * 32 * 4
    assert pay["rule"] == "answer" and BL.n_trainable(pay) == 2 * (32 + 1 + 32)


def test_linear_ot_and_linact_fit():
    rng = np.random.default_rng(0)
    src = rng.normal(size=(50, 3))
    w, b = BL.linear_ot_1d(src, 2 * src[rng.permutation(50)] + 1)
    assert np.allclose(w, 2, atol=1e-5) and np.allclose(b, 1, atol=1e-5)
    with pytest.raises(ValueError):
        BL.linear_ot_1d(src, src[:10])
    fn = BL.make_fn("linact", {"omega": np.full(2, 2.0), "beta": np.ones(2), "qlo": np.zeros(2), "qhi": np.full(2, 5.0)},
                    0.5, "cpu")
    x = torch.tensor([[1.0, 6.0]])                     # второй — вне диапазона источника: не трогается
    assert torch.allclose(fn(x), torch.tensor([[0.5 * 3 + 0.5 * 1, 6.0]]))
    be = TinyBe()
    ex = _examples(10)
    pay, info = BL.fit_linact_full(be, [s for s, _ in ex[:6]], [s for s, _ in ex[6:]])
    assert info["n_per_set"] == 4 and [p["layer"] for p in pay["parts"]] == [0, 1, 2, 3]
    a = pay["parts"][0]["arrays"]
    assert np.all(a["qlo"] <= a["qhi"]) and BL.n_trainable(pay) == 4 * 64
    with torch.no_grad():                               # карты применимы ко всем токенам на всех слоях
        parts = [(p["layer"], "post_attention_layernorm", BL.make_fn("linact", p["arrays"], 1.0, "cpu"))
                 for p in pay["parts"]]
        with BL.module_hooks(be.model, parts, BL.Positions(from_pos=0)) as g:
            be.model(input_ids=be._tensor(ex[0][0]))
    assert g.n_applied == len(ex[0][0])


def _tiny_qwen3(vocab: int):
    from transformers import Qwen3Config, Qwen3ForCausalLM

    cfg = Qwen3Config(vocab_size=vocab, hidden_size=32, intermediate_size=64, num_hidden_layers=4,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=8, max_position_embeddings=4096)
    torch.manual_seed(0)
    return Qwen3ForCausalLM(cfg).eval()


def _payload(kind: str, d: int, layers, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    f = np.float32
    parts = []
    for L in layers:
        if kind == "loreft":
            a = {"R": np.linalg.qr(rng.normal(size=(d, 2)))[0].astype(f), "W": rng.normal(0, .5, (2, d)).astype(f),
                 "b": rng.normal(0, .5, 2).astype(f)}
        elif kind == "clas":
            a = {"c": rng.normal(0, .3, d + 1).astype(f), "d": BL.mean_difference(rng.normal(size=(3, d)), np.zeros((3, d)))}
        elif kind == "psr":
            a = {"w": rng.normal(0, .5, d).astype(f), "b": np.array([0.5], f), "z": rng.normal(0, .5, d).astype(f)}
        else:
            a = {"omega": rng.uniform(.5, 1.5, d).astype(f), "beta": rng.normal(0, .3, d).astype(f),
                 "qlo": np.full(d, -3, f), "qhi": np.full(d, 3, f)}
        parts.append({"layer": L, "arrays": a})
    return {"kind": kind, "rule": {"loreft": "fl:3", "clas": "all", "psr": "answer", "linact": "all"}[kind],
            "site": BL.SITES[kind], "parts": parts}


@pytest.mark.parametrize("kind", ["loreft", "clas", "psr", "linact"])
def test_hf_scoring_with_modules_matches_reference(chatml_tokenizer, kind):
    """Скоринг бэкенда с модулями (prefill + продолжения по одному, кэш системного хода где можно) совпадает
    с эталоном: полный прогон «промпт + префикс + кандидат» под теми же хуками; число позиций сходится."""
    from steering_tool_feedback import simulator as S
    from steering_tool_feedback.backends import ResolvedModules
    from steering_tool_feedback.backends.hf import HFBackend

    be = HFBackend(_tiny_qwen3(len(chatml_tokenizer)), chatml_tokenizer, "tiny", "cpu")
    task = [t for t in S.build_pilot_set(30, seed=0) if t.pair_type == "changing"][0]
    p = be.prompt(task.prompt(1), task.essential_field(1), S.tools_schema())
    pay = _payload(kind, be.hidden_size, [1, 3])
    steer = ResolvedModules(BL.payload_id(pay), pay, 0.8)
    base = be.decide(p, "scored", None, 0.0, 0).scores
    d = be.decide(p, "scored", steer, 0.0, 0)
    ids = list(p.prepared.input_ids)
    pos = BL.positions_for(pay["rule"], len(ids))
    parts = [(x["layer"], pay["site"], BL.make_fn(kind, x["arrays"], 0.8, "cpu")) for x in pay["parts"]]
    full = ids + be._prefix_ids()
    for a, c in be._candidates().items():
        with torch.no_grad(), BL.module_hooks(be.model, parts, pos):
            out = be.model(input_ids=be._tensor(full + c)).logits[0].float()
        lps = torch.log_softmax(out, -1)
        ref = float(sum(lps[len(full) - 1 + i, c[i]] for i in range(len(c))))
        assert abs(ref - d.scores[a]) < 1e-3, (kind, a, ref, d.scores[a])
    assert max(abs(base[k] - d.scores[k]) for k in base) > 1e-4            # модули что-то меняют
    assert d.hook_applied > 0 and d.positions_source in ("all", "cache_position", "position_ids")
    if kind == "loreft":
        assert d.hook_applied == 6
    with pytest.raises(NotImplementedError):
        be.decide(p, "generate", steer, 0.0, 0)
    with pytest.raises(NotImplementedError):
        be.decide(p, "scored", steer, 0.0, 0, with_args=True)


def test_hf_train_full_uses_copy(chatml_tokenizer):
    """Обучение — на копии модели в float32: веса модели оценки не меняются, флаги requires_grad тоже."""
    from steering_tool_feedback import simulator as S
    from steering_tool_feedback.backends.hf import HFBackend

    be = HFBackend(_tiny_qwen3(len(chatml_tokenizer)), chatml_tokenizer, "tiny", "cpu")
    tasks = [t for t in S.build_pilot_set(30, seed=0) if t.pair_type == "changing"][:3]
    ps = [be.prompt(t.prompt(1), t.essential_field(1), S.tools_schema()) for t in tasks]
    from steering_tool_feedback import episodes as E
    ex = []
    for t, p in zip(tasks, ps):
        g = sorted(t.branch(1).allowed_actions)[0]
        ex.append(be.sft_example(p, g, E.Env(t, 1).canonical_arguments(g)))
    before = {k: v.clone() for k, v in be.model.state_dict().items()}
    flags = [q.requires_grad for q in be.model.parameters()]
    pay, info = be.train_full("clas", ex, {L: np.ones(be.hidden_size) for L in range(4)}, 1e-2, 1e-2, epochs=2,
                              grad_accum=2)
    assert pay["kind"] == "clas" and info["n_examples"] == 2
    assert all(torch.equal(before[k], v) for k, v in be.model.state_dict().items())
    assert [q.requires_grad for q in be.model.parameters()] == flags
    lin, li = be.train_full("linact", [x for x, _ in ex[:2]], [x for x, _ in ex[1:]])
    assert li["n_per_set"] == 2 and len(lin["parts"]) == 4


def test_hybrid_teacher_and_centroid_targets():
    be = TinyBe()
    ex = _examples(4)
    point_ids = [s + a[:1] for s, a in ex]
    samples = [(ids, len(s) - 1, "order", i < 2, i == 0)
               for i, (ids, (s, a)) in enumerate(zip(point_ids, ex))]
    layers = list(range(be.n_layers))
    targets = BL._psr_centroid_targets(be, samples, layers)
    assert len(targets) == 3
    with torch.no_grad():
        states = []
        for ids in point_ids[:2]:
            rec = {}
            with BL._record_blocks(be.model, layers, rec):
                be.model(input_ids=be._tensor(ids), logits_to_keep=1)
            states.append(rec[1][0, -1].clone())
    assert torch.allclose(targets[0][3][1][0], states[1], atol=1e-6)
    assert torch.allclose(targets[1][3][1][0], (states[0] + states[1]) / 2, atol=1e-6)
    s, a = ex[0]
    pay, info = BL.train_psr_full(be, [(s, s + [1], a)], layers, epochs=1, centroid_examples=samples)
    assert (info["n_examples"], info["n_teacher"], info["n_fallback"]) == (4, 1, 3)
    assert pay["rule"] == "answer" and len(pay["parts"]) == be.n_layers
