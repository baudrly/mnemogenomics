import pytest

from mnemogenomics.headers import normalise_text, parse_header


def test_uniprot():
    header = (
        ">sp|P69905|HBA_HUMAN Hemoglobin subunit alpha OS=Homo sapiens OX=9606 "
        "GN=HBA1 PE=1 SV=2"
    )
    parsed = parse_header(header)
    assert parsed.dialect == "uniprot"
    assert parsed.accession == "P69905"
    assert parsed.name == "HBA_HUMAN"
    assert parsed.description == "Hemoglobin subunit alpha"
    assert parsed.organism == "Homo sapiens"
    assert parsed.taxon_id == "9606"
    assert parsed.gene == "HBA1"
    assert parsed.evidence == "evidence at protein level"
    assert parsed.extra["version"] == "2"
    rendered = parsed.render()
    assert "hemoglobin subunit alpha" in rendered
    assert "gene hba1" in rendered
    assert "organism homo sapiens" in rendered


def test_uniprot_multiword_organism_and_no_gene():
    header = (
        "tr|A0A1B2C3|A0A1B2C3_9ZZZZ Uncharacterized protein "
        "OS=Saccharomyces cerevisiae (strain S288c) OX=559292 PE=4 SV=1"
    )
    parsed = parse_header(header)
    assert parsed.organism == "Saccharomyces cerevisiae (strain S288c)"
    assert parsed.gene == ""
    # Boilerplate is dropped from the rendered description.
    assert "uncharacterized" not in parsed.render()


def test_ensembl():
    header = (
        "YBR024W_mRNA cds chromosome:R64-1-1:II:289445:290350:1 gene:YBR024W "
        "gene_biotype:protein_coding transcript_biotype:protein_coding "
        "gene_symbol:SCO2 description:Protein anchored to mitochondrial inner "
        "membrane [Source:SGD;Acc:S000000228]"
    )
    parsed = parse_header(header)
    assert parsed.dialect == "ensembl"
    assert parsed.gene == "SCO2"
    assert parsed.biotype == "protein coding"
    assert parsed.description == "Protein anchored to mitochondrial inner membrane"
    assert parsed.extra["assembly"] == "R64-1-1"
    assert parsed.extra["gene_id"] == "YBR024W"
    assert "[source" not in parsed.render()


def test_ensembl_ncrna():
    header = (
        "LSR1 sgd:known chromosome:R64-1-1:II:680688:681862:-1 gene:LSR1 "
        "gene_biotype:snRNA transcript_biotype:snRNA"
    )
    parsed = parse_header(header)
    assert parsed.biotype == "snRNA"
    assert "snrna" in parsed.render()


def test_trnascan():
    header = (
        "Homo_sapiens_tRNA-Ala-AGC-1-1 (tRNAscan-SE ID: chr6.trna60) "
        "chr6:28794577-28794649 (+) Ala (AGC) 73 bp Sc: 72.4"
    )
    parsed = parse_header(header)
    assert parsed.dialect == "trnascan"
    assert parsed.organism == "Homo sapiens"
    assert parsed.biotype == "tRNA"
    assert parsed.extra["score"] == "72.4"
    assert parsed.extra["strand"] == "+"
    assert "anticodon agc" in parsed.render()


def test_trnascan_strain_is_separated_from_binomial():
    header = (
        "Escherichia_coli_str_K_12_substr_MG1655_tRNA-eColiLys-TTT-1-1 "
        "(tRNAscan-SE ID: chr.trna9) chr:780554-780629 (+) Lys (TTT) 76 bp Sc: 94.9"
    )
    parsed = parse_header(header)
    assert parsed.organism == "Escherichia coli"
    assert "K 12" in parsed.extra["strain"]


def test_ncbi_refseq():
    header = "NM_000518.5 Homo sapiens hemoglobin subunit beta (HBB), mRNA"
    parsed = parse_header(header)
    assert parsed.dialect == "ncbi"
    assert parsed.accession == "NM_000518.5"
    assert parsed.organism == "Homo sapiens"
    assert parsed.gene == "HBB"
    assert parsed.biotype == "mrna"
    assert "hemoglobin subunit beta" in parsed.render()


def test_generic_fallback_never_raises():
    for header in [">", ">x", "no_accession_here", ">  ", ">a|b|c|d|e"]:
        parsed = parse_header(header)
        assert parsed.dialect == "generic"
        assert isinstance(parsed.render(), str)


def test_bracketed_organism():
    parsed = parse_header("ABC12345 some hypothetical thing [Drosophila melanogaster]")
    assert parsed.organism == "Drosophila melanogaster"


def test_normalise_text_folds_unicode_and_space():
    assert normalise_text("  Café\tdu  MONDE\n") == "cafe du monde"


@pytest.mark.parametrize(
    "header",
    [
        ">sp|P69905|HBA_HUMAN Hemoglobin subunit alpha OS=Homo sapiens OX=9606 GN=HBA1 PE=1 SV=2",
        "NM_000518.5 Homo sapiens hemoglobin subunit beta (HBB), mRNA",
    ],
)
def test_rendered_description_is_within_text_alphabet(header):
    from mnemogenomics.tokenizer import Modality, Tokenizer

    tok = Tokenizer()
    rendered = parse_header(header).render()
    ids = tok.encode(rendered, modality=Modality.TEXT)
    assert tok.unk_id not in ids.tolist()
