import numpy as np
import pytest

from mnemogenomics.tokenizer import (
    DNA_ALPHABET,
    PROTEIN_ALPHABET,
    Modality,
    Task,
    Tokenizer,
)


@pytest.fixture(scope="module")
def tok() -> Tokenizer:
    return Tokenizer()


def test_vocabulary_fits_uint8_and_is_deterministic(tok):
    assert tok.vocab_size <= 256
    assert Tokenizer().vocab == tok.vocab


def test_roundtrip_protein(tok):
    seq = "MVLSPADKTNVKAAWGKVGAHAGEYGAEALERMFLSFPTTKTYFPHF"
    ids = tok.encode(seq, modality=Modality.PROTEIN)
    assert ids.dtype == np.uint8
    assert tok.decode(ids) == seq


def test_roundtrip_dna_case_folding(tok):
    ids = tok.encode("acgtACGTn", modality=Modality.DNA)
    assert tok.decode(ids) == "ACGTACGTN"


def test_description_lowercased(tok):
    ids = tok.encode("Hemoglobin Subunit Alpha", modality=Modality.TEXT)
    assert tok.decode(ids) == "hemoglobin subunit alpha"


def test_illegal_residue_maps_to_ambiguity_not_unk(tok):
    # 'U' is legal in RNA and protein but not DNA.
    ids = tok.encode("ACGU", modality=Modality.DNA)
    assert tok.decode(ids) == "ACGN"
    ids = tok.encode("ACGU", modality=Modality.RNA)
    assert tok.decode(ids) == "ACGU"


def test_unknown_text_character_maps_to_unk(tok):
    ids = tok.encode("café → x", modality=Modality.TEXT)
    assert tok.unk_id in ids.tolist()


@pytest.mark.parametrize("task", list(Task))
@pytest.mark.parametrize("modality", [Modality.DNA, Modality.RNA, Modality.PROTEIN])
def test_example_layout_and_loss_mask(tok, task, modality):
    desc = "a test description"
    seq = "ACGACGACG" if modality is not Modality.PROTEIN else "MKWVTFISLL"
    tokens, mask = tok.build_example(desc, seq, modality, task)

    assert tokens[0] == tok.bos_id
    assert tokens[1] == tok.task_ids[task]
    assert tokens[-1] == tok.eos_id
    assert mask[-1]  # the EOS is a target
    assert not mask[0]  # the prompt is not
    # Exactly one separator, and the mask flips immediately after the marker
    # that follows it.
    sep_positions = np.flatnonzero(tokens == tok.sep_id)
    assert sep_positions.size == 1
    flip = int(np.flatnonzero(mask)[0])
    assert flip == int(sep_positions[0]) + 2

    target = tok.decode(tokens[mask][:-1])
    expected = seq if task is Task.DESC2SEQ else desc
    assert target == expected


def test_prompt_is_prefix_of_example(tok):
    desc, seq = "hemoglobin subunit alpha", "MVLSPADK"
    tokens, mask = tok.build_example(desc, seq, Modality.PROTEIN, Task.DESC2SEQ)
    prompt = tok.build_prompt(
        task=Task.DESC2SEQ, modality=Modality.PROTEIN, description=desc
    )
    assert np.array_equal(prompt, tokens[: prompt.size])
    assert prompt.size == int(np.flatnonzero(mask)[0])


def test_allowed_ids_exclude_other_alphabets(tok):
    mask = tok.allowed_ids(Modality.DNA)
    assert mask[tok.stoi["A"]]
    assert not mask[tok.stoi["Q"]]  # glutamine is not a nucleotide
    assert mask[tok.eos_id]
    assert not tok.allowed_ids(Modality.DNA, allow_eos=False)[tok.eos_id]
    protein = tok.allowed_ids(Modality.PROTEIN)
    for residue in PROTEIN_ALPHABET:
        assert protein[tok.stoi[residue]]
    for base in DNA_ALPHABET:
        if base not in PROTEIN_ALPHABET:
            assert not protein[tok.stoi[base]]


def test_save_load_roundtrip(tok, tmp_path):
    path = tmp_path / "tokenizer.json"
    tok.save(path)
    loaded = Tokenizer.load(path)
    assert loaded.vocab == tok.vocab
    assert loaded.modality_ids == tok.modality_ids


def test_load_rejects_wrong_version(tok, tmp_path):
    import json

    path = tmp_path / "tokenizer.json"
    payload = tok.to_dict()
    payload["vocab_version"] = 99
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="vocab_version"):
        Tokenizer.load(path)
