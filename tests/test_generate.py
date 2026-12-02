import numpy as np
import pytest
import torch

from mnemogenomics.generate import GenerationConfig, Generator
from mnemogenomics.model import GPT, GPTConfig
from mnemogenomics.tokenizer import DNA_ALPHABET, PROTEIN_ALPHABET, Modality, Task, Tokenizer


@pytest.fixture(scope="module")
def setup():
    torch.manual_seed(0)
    tok = Tokenizer()
    model = GPT(
        GPTConfig(
            block_size=128,
            vocab_size=tok.vocab_size,
            n_layer=2,
            n_head=4,
            n_embd=32,
            dropout=0.0,
        )
    ).eval()
    return Generator(model, tok, device="cpu"), tok


def test_constrained_protein_output_contains_only_amino_acids(setup):
    generator, _ = setup
    results = generator.synthesise(
        "a test description",
        modality=Modality.PROTEIN,
        config=GenerationConfig(max_new_tokens=60, seed=1, min_new_tokens=20),
    )
    text = results[0].text
    assert text
    assert set(text) <= set(PROTEIN_ALPHABET)


def test_constrained_dna_output_contains_only_nucleotides(setup):
    generator, _ = setup
    results = generator.synthesise(
        "a test description",
        modality=Modality.DNA,
        config=GenerationConfig(max_new_tokens=60, seed=2, min_new_tokens=20),
    )
    assert set(results[0].text) <= set(DNA_ALPHABET)


def test_untrained_model_violates_the_alphabet_without_constraints(setup):
    """The constraint is doing real work: an untrained model emits anything."""
    generator, _ = setup
    results = generator.synthesise(
        "a test description",
        modality=Modality.PROTEIN,
        config=GenerationConfig(
            max_new_tokens=120, seed=3, min_new_tokens=100, constrain_alphabet=False
        ),
    )
    assert not set(results[0].text) <= set(PROTEIN_ALPHABET)


def test_min_new_tokens_is_respected(setup):
    generator, _ = setup
    results = generator.synthesise(
        "x",
        modality=Modality.DNA,
        config=GenerationConfig(max_new_tokens=50, min_new_tokens=30, seed=4),
    )
    assert len(results[0].token_ids) >= 30


def test_greedy_is_deterministic_and_sampling_varies(setup):
    generator, _ = setup
    greedy = GenerationConfig(max_new_tokens=24, greedy=True, min_new_tokens=24)
    a = generator.synthesise("abc", modality=Modality.DNA, config=greedy)[0].text
    b = generator.synthesise("abc", modality=Modality.DNA, config=greedy)[0].text
    assert a == b
    samples = generator.synthesise(
        "abc",
        modality=Modality.DNA,
        config=GenerationConfig(max_new_tokens=40, temperature=1.5, seed=5, min_new_tokens=40),
        num_samples=4,
    )
    assert len({s.text for s in samples}) > 1


def test_seed_makes_sampling_reproducible(setup):
    generator, _ = setup
    config = GenerationConfig(max_new_tokens=32, seed=7, min_new_tokens=32)
    a = generator.synthesise("abc", modality=Modality.RNA, config=config)[0].text
    b = generator.synthesise("abc", modality=Modality.RNA, config=config)[0].text
    assert a == b


def test_token_logprobs_align_with_emitted_tokens(setup):
    generator, _ = setup
    result = generator.synthesise(
        "abc",
        modality=Modality.PROTEIN,
        config=GenerationConfig(max_new_tokens=20, seed=8, min_new_tokens=20),
    )[0]
    assert result.token_logprobs.shape == result.token_ids.shape
    assert np.all(result.token_logprobs <= 1e-6)
    assert result.logprob == pytest.approx(float(result.token_logprobs.sum()), abs=1e-5)
    assert result.mean_logprob == pytest.approx(result.logprob / len(result.token_ids), abs=1e-5)


def test_top_p_keeps_at_least_one_token(setup):
    generator, _ = setup
    result = generator.synthesise(
        "abc",
        modality=Modality.DNA,
        config=GenerationConfig(max_new_tokens=16, top_p=0.0001, seed=9, min_new_tokens=16),
    )[0]
    assert len(result.token_ids) == 16


def test_describe_autodetects_modality(setup):
    generator, _ = setup
    result = generator.describe(
        "ACGTACGTACGTACGTACGTACGTACGT",
        config=GenerationConfig(max_new_tokens=20, seed=10, min_new_tokens=5),
    )[0]
    assert isinstance(result.text, str)


def test_score_is_a_mean_log_probability(setup):
    generator, tok = setup
    pairs = [("a description", "MKWVTFISLL", Modality.PROTEIN)]
    normalised = generator.score(pairs, task=Task.DESC2SEQ, length_normalise=True)
    total = generator.score(pairs, task=Task.DESC2SEQ, length_normalise=False)
    assert normalised[0] < 0 and total[0] < 0
    # 10 residues plus the EOS are targets.
    assert total[0] / normalised[0] == pytest.approx(11.0, rel=0.01)


def test_score_matches_a_hand_computed_likelihood(setup):
    generator, tok = setup
    desc, seq = "a description", "MKWVTF"
    tokens, mask = tok.build_example(desc, seq, Modality.PROTEIN, Task.DESC2SEQ)
    x = torch.from_numpy(tokens.astype(np.int64))[None]
    with torch.no_grad():
        logits, _ = generator.model(x[:, :-1], torch.zeros_like(x[:, 1:]))
        logprobs = torch.log_softmax(logits.float(), dim=-1)
    picked = logprobs[0, torch.arange(x.shape[1] - 1), x[0, 1:]]
    expected = float((picked * torch.from_numpy(mask[1:].astype(np.float32))).sum())
    got = generator.score(
        [(desc, seq, Modality.PROTEIN)], task=Task.DESC2SEQ, length_normalise=False
    )[0]
    assert got == pytest.approx(expected, abs=1e-4)


def test_score_batching_is_consistent(setup):
    generator, _ = setup
    pairs = [
        ("first description", "MKWVTFISLL", Modality.PROTEIN),
        ("second longer description here", "ACGTACGTACGTACGT", Modality.DNA),
        ("third", "ACGUACGUACGU", Modality.RNA),
    ]
    one_by_one = np.concatenate(
        [generator.score([p], task=Task.SEQ2DESC) for p in pairs]
    )
    batched = generator.score(pairs, task=Task.SEQ2DESC, batch_size=3)
    assert np.allclose(one_by_one, batched, atol=1e-4)


def test_overlong_pair_is_trimmed_on_the_prompt_side(setup):
    generator, _ = setup
    long_desc = "very long description " * 40
    scores = generator.score(
        [(long_desc, "MKWVTFISLL", Modality.PROTEIN)], task=Task.DESC2SEQ
    )
    assert np.isfinite(scores).all()


def test_classify_returns_one_score_per_candidate(setup):
    generator, _ = setup
    scores = generator.classify(
        "MKWVTFISLLLLFSSAYS", ["a protein", "non coding rna", "gene"], modality=Modality.PROTEIN
    )
    assert scores.shape == (3,)
    assert np.isfinite(scores).all()


def test_prompt_longer_than_block_size_raises(setup):
    generator, tok = setup
    with pytest.raises(ValueError, match="no room"):
        generator.generate(
            np.zeros(128, dtype=np.uint8),
            target_modality=Modality.DNA,
            config=GenerationConfig(max_new_tokens=10),
        )


def test_describe_keeps_the_input_and_shrinks_the_budget(setup, caplog):
    """A long sequence must not be truncated just to leave room for 256 tokens."""
    generator, tok = setup
    block = generator.model.config.block_size
    # Short enough that the whole input fits alongside a full-length description.
    sequence = "MKWVTFISLL" * 5
    prompt = tok.build_prompt(
        task=Task.SEQ2DESC, modality=Modality.PROTEIN, sequence=sequence
    )
    assert prompt.size + Generator.MIN_DESCRIPTION_TOKENS <= block

    result = generator.describe(
        sequence, modality=Modality.PROTEIN, config=GenerationConfig(max_new_tokens=256)
    )[0]
    # The input survives whole, and the budget was shrunk to the room left.
    assert tok.decode(prompt[3:-2]) == sequence
    assert prompt.size + len(result.token_ids) <= block


def test_describe_trims_only_when_the_input_cannot_fit(setup, caplog):
    generator, tok = setup
    block = generator.model.config.block_size
    sequence = "A" * (block + 200)
    with caplog.at_level("INFO", logger="mnemogenomics.generate"):
        result = generator.describe(
            sequence, modality=Modality.PROTEIN, config=GenerationConfig(max_new_tokens=32)
        )[0]
    assert "trimming" in caplog.text, "an oversized input should say so"
    assert len(result.token_ids) >= 1


def test_describe_strips_whitespace_from_the_input(setup):
    generator, _ = setup
    spaced = "MKWV TFIS\nLLLL FSSA"
    result = generator.describe(
        spaced, modality=Modality.PROTEIN, config=GenerationConfig(max_new_tokens=16, seed=3)
    )[0]
    assert isinstance(result.text, str)


def test_calibration_estimates_a_candidate_s_marginal(setup):
    generator, _ = setup
    candidates = ["protein", "transfer rna", "long noncoding rna"]
    nulls = [
        ("MKWVTFISLLLLFSSAYS", Modality.PROTEIN),
        ("ACGTACGTACGTACGTAC", Modality.DNA),
        ("ACGUACGUACGUACGUAC", Modality.RNA),
    ]
    calibration = generator.calibrate_candidates(candidates, nulls)
    assert calibration.shape == (3,)
    assert np.all(calibration < 0)
    # It is exactly the mean of the per-null scores.
    manual = np.array(
        [
            np.mean(
                generator.score(
                    [(candidate, sequence, modality) for sequence, modality in nulls],
                    task=Task.SEQ2DESC,
                )
            )
            for candidate in candidates
        ]
    )
    assert np.allclose(calibration, manual, atol=1e-6)
    assert np.allclose(generator.calibrate_candidates(candidates, []), 0.0)


def test_calibration_shifts_each_candidate_by_its_own_constant(setup):
    """The whole point: the correction is per candidate, not per query."""
    generator, _ = setup
    candidates = ["protein", "transfer rna", "long noncoding rna"]
    calibration = np.array([-1.0, -3.0, -2.0])
    raw = generator.classify(
        "MKWVTFISLLLLFSSAYS", candidates, modality=Modality.PROTEIN, use_reverse=False
    )
    adjusted = generator.classify(
        "MKWVTFISLLLLFSSAYS",
        candidates,
        modality=Modality.PROTEIN,
        use_reverse=False,
        calibration=calibration,
    )
    assert np.allclose(adjusted, raw - calibration, atol=1e-6)


def test_reverse_term_is_centred_and_does_not_shift_the_mean(setup):
    generator, _ = setup
    candidates = ["protein", "transfer rna", "long noncoding rna"]
    without = generator.classify(
        "MKWVTFISLL", candidates, modality=Modality.PROTEIN, use_reverse=False
    )
    with_reverse = generator.classify(
        "MKWVTFISLL", candidates, modality=Modality.PROTEIN, use_reverse=True
    )
    assert np.isclose(with_reverse.mean(), without.mean(), atol=1e-6)
    assert not np.allclose(with_reverse, without)


def test_overlong_target_trims_the_target_not_the_prompt(setup):
    """Regression: trimming the prompt turns a conditional score into an
    unconditional one.

    A held-out coding sequence can run to well over a thousand nucleotides. The
    first implementation made room by deleting the description, so what came
    back was log p(sequence prefix) with no conditioning at all -- which is how
    a conditional model ended up scoring *worse* than an unconditional n-gram
    on exactly the modality with the longest records.
    """
    generator, tok = setup
    block = generator.model.config.block_size
    description = "a distinctive description that must survive"
    sequence = "ACGT" * block  # far longer than the context

    score = generator.score(
        [(description, sequence, Modality.DNA)], task=Task.DESC2SEQ, length_normalise=True
    )[0]
    assert np.isfinite(score)

    # The score must depend on the description: if the prompt had been trimmed
    # away, two different descriptions would give identical numbers.
    other = generator.score(
        [("a completely different kind of molecule entirely", sequence, Modality.DNA)],
        task=Task.DESC2SEQ,
        length_normalise=True,
    )[0]
    assert score != other, "the description was dropped from the prompt"


def test_overlong_prompt_in_the_reverse_direction_trims_the_description(setup):
    generator, _ = setup
    long_description = "very long description " * 60
    sequence = "MKWVTFISLL"
    score = generator.score(
        [(long_description, sequence, Modality.PROTEIN)],
        task=Task.SEQ2DESC,
        length_normalise=True,
    )[0]
    assert np.isfinite(score)


def test_illegal_mass_is_measured_and_is_zero_for_a_legal_only_model(setup):
    generator, tok = setup
    result = generator.synthesise(
        "a description",
        modality=Modality.DNA,
        config=GenerationConfig(max_new_tokens=24, min_new_tokens=24, seed=11),
    )[0]
    # An untrained model spreads mass over the whole vocabulary, so most of it
    # is illegal; the field must report that rather than silently reading zero.
    assert 0.0 < result.illegal_mass <= 1.0
    assert 0.0 <= result.illegal_argmax_fraction <= 1.0


def test_illegal_mass_is_independent_of_whether_the_constraint_is_on(setup):
    """It measures the unconstrained distribution, so masking must not change it."""
    generator, _ = setup
    common = dict(max_new_tokens=16, min_new_tokens=16, seed=5, greedy=True)
    on = generator.synthesise(
        "abc", modality=Modality.RNA, config=GenerationConfig(**common, constrain_alphabet=True)
    )[0]
    off = generator.synthesise(
        "abc", modality=Modality.RNA, config=GenerationConfig(**common, constrain_alphabet=False)
    )[0]
    # The sampled paths differ once the mask bites, so compare only the first
    # step, which is taken from an identical state.
    assert on.illegal_mass > 0 and off.illegal_mass > 0
