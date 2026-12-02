"""Structured FASTA header parsing.

The original proof of concept treated a header as an opaque string and tried to
strip accessions with a pile of regexes.  That throws away exactly the
information the model needs: the major sequence databases emit *key=value*
headers, and the keys (organism, gene, biotype, evidence level) are the labels
that make description<->sequence conditioning a meaningful supervised signal.

This module recognises the four header dialects that cover essentially all public
bulk FASTA downloads, keeps the structured fields, and renders a normalised
natural-language description from them.  An unrecognised header still parses: it
falls back to accession stripping plus normalisation, and is flagged
``dialect="generic"`` so that a corpus can be filtered on parse quality.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from typing import Final

__all__ = ["ParsedHeader", "parse_header", "normalise_text", "render_description"]

# --------------------------------------------------------------------- helpers

_WS_RE: Final = re.compile(r"\s+")
_CTRL_RE: Final = re.compile(r"[\x00-\x1f\x7f]")

#: Phrases that carry no functional information and only teach the model to
#: parrot database boilerplate.  Removed *after* the structured fields have been
#: extracted, so nothing informative is lost.
_BOILERPLATE: Final = re.compile(
    r"\b(?:"
    r"predicted|putative|probable|hypothetical\s+protein|unnamed\s+protein\s+product"
    r"|uncharacterized\s+protein|low[- ]quality\s+protein"
    r"|partial\s+cds|complete\s+cds|complete\s+genome|whole\s+genome\s+shotgun\s+sequence"
    r"|mrna\s+sequence|cdna\s+sequence|genomic\s+sequence"
    r"|transcript\s+variant\s+\w+|isoform\s+\w+(?:\s+precursor)?"
    r")\b",
    re.IGNORECASE,
)

_SOURCE_TAG: Final = re.compile(r"\[source:[^\]]*\]", re.IGNORECASE)
_BRACKET_ORG: Final = re.compile(r"\[([A-Z][a-z]+ [a-z][a-z0-9. ]+)\]\s*$")


def normalise_text(text: str) -> str:
    """Fold to the tokenizer's text alphabet: NFKD, lower-case, collapse space."""
    text = unicodedata.normalize("NFKD", text)
    text = text.encode("ascii", "ignore").decode("ascii")
    text = _CTRL_RE.sub(" ", text)
    text = text.replace("_", " ")
    return _WS_RE.sub(" ", text).strip().lower()


# ------------------------------------------------------------------ the record


@dataclass(slots=True)
class ParsedHeader:
    """Structured view of one FASTA header."""

    raw: str
    accession: str = ""
    name: str = ""
    description: str = ""
    organism: str = ""
    taxon_id: str = ""
    gene: str = ""
    biotype: str = ""
    evidence: str = ""
    extra: dict[str, str] = field(default_factory=dict)
    dialect: str = "generic"

    @property
    def is_structured(self) -> bool:
        return self.dialect != "generic"

    def render(self, *, include_organism: bool = True, include_gene: bool = True) -> str:
        return render_description(
            self, include_organism=include_organism, include_gene=include_gene
        )


def render_description(
    parsed: ParsedHeader, *, include_organism: bool = True, include_gene: bool = True
) -> str:
    """Render a normalised one-line description from the structured fields.

    The field order is fixed (function, biotype, gene, organism) so that the model
    sees a consistent grammar and can learn to attend to a stable position for,
    say, the organism.  Empty fields are dropped rather than emitted as filler.
    """
    parts: list[str] = []
    desc = _BOILERPLATE.sub(" ", parsed.description)
    desc = normalise_text(desc)
    if desc:
        parts.append(desc)
    if parsed.biotype:
        bt = normalise_text(parsed.biotype)
        if bt and bt not in desc:
            parts.append(bt)
    if include_gene and parsed.gene:
        parts.append(f"gene {normalise_text(parsed.gene)}")
    if include_organism and parsed.organism:
        parts.append(f"organism {normalise_text(parsed.organism)}")
    out = normalise_text("; ".join(p for p in parts if p))
    return out


# ------------------------------------------------------------------- dialects

# sp|P69905|HBA_HUMAN Hemoglobin subunit alpha OS=Homo sapiens OX=9606 GN=HBA1 PE=1 SV=2
_UNIPROT_ID: Final = re.compile(r"^(?:sp|tr)\|([A-Z0-9]+(?:[-.]\d+)?)\|(\S+)\s*(.*)$")
_UNIPROT_KV: Final = re.compile(r"\b(OS|OX|GN|PE|SV|OH)=(.*?)(?=\s+(?:OS|OX|GN|PE|SV|OH)=|$)")

_UNIPROT_PE: Final = {
    "1": "evidence at protein level",
    "2": "evidence at transcript level",
    "3": "inferred from homology",
    "4": "predicted",
    "5": "uncertain",
}

# YBR024W_mRNA cds chromosome:R64-1-1:II:289445:290350:1 gene:YBR024W
# gene_biotype:protein_coding transcript_biotype:protein_coding gene_symbol:SCO2
# description:Protein anchored to ... [Source:SGD;Acc:S000000228]
_ENSEMBL_KV: Final = re.compile(
    r"\b(gene|transcript|gene_biotype|transcript_biotype|gene_symbol|description|chromosome|scaffold|supercontig)"
    r":(.*?)(?=\s+(?:gene|transcript|gene_biotype|transcript_biotype|gene_symbol|description|chromosome|scaffold|supercontig):|$)"
)

# Homo_sapiens_tRNA-Ala-AGC-1-1 (tRNAscan-SE ID: chr6.trna60) chr6:28794577-28794649 (+) Ala (AGC) 73 bp Sc: 72.4
_TRNA_ID: Final = re.compile(
    r"^(?P<org>[A-Za-z0-9_.]+?)_tRNA-(?P<aa>[A-Za-z]+)-(?P<anticodon>[A-Z?]+)-(?P<a>\d+)-(?P<b>\d+)\b"
)
_TRNA_SCORE: Final = re.compile(r"\bSc:\s*([\d.]+)")
_TRNA_LOC: Final = re.compile(r"\b((?:chr|scaffold|contig)[\w.]*):(\d+)-(\d+)\s*\(([+-])\)")

# NCBI: NM_000518.5 Homo sapiens hemoglobin subunit beta (HBB), mRNA
_NCBI_ID: Final = re.compile(
    r"^(?:(?:gi\|\d+\|\w+\|)?(?:lcl\|)?)"
    r"(?P<acc>[A-Z]{1,4}_?\d{4,}(?:\.\d+)?|[A-Z]\d{5}(?:\.\d+)?)\s+(?P<rest>.*)$"
)
_NCBI_TAIL_BIOTYPE: Final = re.compile(
    r",\s*(mRNA|non-coding RNA|ncRNA|transcript variant [\w]+|complete cds|partial cds|rRNA|tRNA|misc_RNA)"
    r"\s*$",
    re.IGNORECASE,
)
_NCBI_GENE_PAREN: Final = re.compile(r"\(([A-Za-z0-9._-]{1,15})\)\s*(?:,|$)")

# Genus + species, optionally followed by an explicit infraspecific rank.  The
# trailing word is *not* absorbed greedily: in "Homo sapiens hemoglobin subunit
# beta" the third word belongs to the description, not to the organism.
_LATIN_BINOMIAL: Final = re.compile(
    r"^([A-Z][a-z]+\s+[a-z][a-z-]+(?:\s+(?:subsp\.|var\.|f\.|sp\.)\s+[a-z][a-z-]+)?)\b"
)

#: Organisms whose Latin binomial appears as a leading token in NCBI-style
#: headers.  Matching on the binomial grammar rather than a fixed list keeps this
#: general; the list below only provides the common-name aliases.
_COMMON_NAMES: Final = {
    "homo sapiens": "human",
    "mus musculus": "mouse",
    "saccharomyces cerevisiae": "budding yeast",
    "escherichia coli": "e. coli",
    "drosophila melanogaster": "fruit fly",
    "arabidopsis thaliana": "thale cress",
    "caenorhabditis elegans": "nematode",
    "danio rerio": "zebrafish",
    "rattus norvegicus": "rat",
    "schizosaccharomyces pombe": "fission yeast",
}


def _strip_underscores(org: str) -> str:
    return _WS_RE.sub(" ", org.replace("_", " ")).strip()


def _parse_uniprot(header: str) -> ParsedHeader | None:
    m = _UNIPROT_ID.match(header)
    if m is None:
        return None
    accession, name, rest = m.group(1), m.group(2), m.group(3)
    fields = {k: v.strip() for k, v in _UNIPROT_KV.findall(rest)}
    # The free-text protein name is whatever precedes the first key=value pair.
    cut = len(rest)
    first = re.search(r"\b(?:OS|OX|GN|PE|SV|OH)=", rest)
    if first is not None:
        cut = first.start()
    out = ParsedHeader(
        raw=header,
        accession=accession,
        name=name,
        description=rest[:cut].strip(),
        organism=fields.get("OS", ""),
        taxon_id=fields.get("OX", ""),
        gene=fields.get("GN", ""),
        biotype="protein",
        evidence=_UNIPROT_PE.get(fields.get("PE", ""), ""),
        dialect="uniprot",
    )
    if "SV" in fields:
        out.extra["version"] = fields["SV"]
    if "OH" in fields:
        out.extra["host"] = fields["OH"]
    return out


def _parse_ensembl(header: str) -> ParsedHeader | None:
    if ":" not in header:
        return None
    fields = {k: v.strip() for k, v in _ENSEMBL_KV.findall(header)}
    if not ({"gene", "gene_biotype", "transcript_biotype"} & fields.keys()):
        return None
    tokens = header.split(None, 1)
    accession = tokens[0]
    description = _SOURCE_TAG.sub("", fields.get("description", "")).strip()
    biotype = fields.get("transcript_biotype") or fields.get("gene_biotype", "")
    out = ParsedHeader(
        raw=header,
        accession=accession,
        name=fields.get("gene_symbol", ""),
        description=description,
        gene=fields.get("gene_symbol") or fields.get("gene", ""),
        biotype=biotype.replace("_", " "),
        dialect="ensembl",
    )
    for key in ("chromosome", "scaffold", "supercontig"):
        if key in fields:
            out.extra["locus"] = fields[key]
            # chromosome:R64-1-1:II:289445:290350:1 -> assembly + region
            bits = fields[key].split(":")
            if len(bits) >= 2:
                out.extra["assembly"] = bits[0]
            break
    if "gene" in fields:
        out.extra["gene_id"] = fields["gene"]
    return out


def _parse_trna(header: str) -> ParsedHeader | None:
    m = _TRNA_ID.match(header)
    if m is None:
        return None
    org = _strip_underscores(m.group("org"))
    # tRNAscan organism prefixes are verbose, e.g.
    # "Escherichia coli str K 12 substr MG1655"; keep the binomial for the
    # organism field and the remainder as a strain note.
    binomial = _LATIN_BINOMIAL.match(org)
    strain = ""
    if binomial is not None:
        strain = org[binomial.end() :].strip()
        org = binomial.group(1)
    aa, anticodon = m.group("aa"), m.group("anticodon")
    out = ParsedHeader(
        raw=header,
        accession=header.split(None, 1)[0],
        name=f"tRNA-{aa}-{anticodon}",
        description=f"transfer rna charged with {aa} anticodon {anticodon}",
        organism=org,
        biotype="tRNA",
        dialect="trnascan",
    )
    if strain:
        out.extra["strain"] = strain
    score = _TRNA_SCORE.search(header)
    if score is not None:
        out.extra["score"] = score.group(1)
    loc = _TRNA_LOC.search(header)
    if loc is not None:
        out.extra["locus"] = f"{loc.group(1)}:{loc.group(2)}-{loc.group(3)}"
        out.extra["strand"] = loc.group(4)
    return out


def _parse_ncbi(header: str) -> ParsedHeader | None:
    m = _NCBI_ID.match(header)
    if m is None:
        return None
    rest = m.group("rest").strip()
    biotype = ""
    bt = _NCBI_TAIL_BIOTYPE.search(rest)
    if bt is not None:
        biotype = bt.group(1)
        rest = rest[: bt.start()].strip()
    organism = ""
    org = _LATIN_BINOMIAL.match(rest)
    if org is not None:
        organism = org.group(1)
        rest = rest[org.end() :].strip()
    else:
        bracket = _BRACKET_ORG.search(rest)
        if bracket is not None:
            organism = bracket.group(1)
            rest = rest[: bracket.start()].strip()
    gene = ""
    gm = _NCBI_GENE_PAREN.search(rest)
    if gm is not None and gm.group(1).upper() == gm.group(1):
        gene = gm.group(1)
        rest = (rest[: gm.start()] + " " + rest[gm.end() :]).strip()
    return ParsedHeader(
        raw=header,
        accession=m.group("acc"),
        description=rest.strip(" ,;"),
        organism=organism,
        gene=gene,
        biotype=biotype.lower(),
        dialect="ncbi",
    )


_GENERIC_ACC: Final = re.compile(r"^[A-Za-z0-9|_.:-]+(?=\s)")


def _parse_generic(header: str) -> ParsedHeader:
    accession = ""
    rest = header
    tokens = header.split(None, 1)
    if len(tokens) == 2 and any(c.isdigit() for c in tokens[0]):
        accession, rest = tokens[0], tokens[1]
    elif len(tokens) == 1:
        accession, rest = tokens[0], ""
    organism = ""
    bracket = _BRACKET_ORG.search(rest)
    if bracket is not None:
        organism = bracket.group(1)
        rest = rest[: bracket.start()].strip()
    return ParsedHeader(
        raw=header,
        accession=accession,
        description=rest.strip(),
        organism=organism,
        dialect="generic",
    )


_PARSERS = (_parse_uniprot, _parse_ensembl, _parse_trna, _parse_ncbi)


def parse_header(header: str) -> ParsedHeader:
    """Parse a FASTA header into structured fields.

    Never raises: an unrecognised header is returned with ``dialect="generic"``.
    """
    header = header.lstrip(">").strip()
    header = _CTRL_RE.sub(" ", header)
    for parser in _PARSERS:
        try:
            out = parser(header)
        except Exception:  # a malformed header must not abort a 500k-record scan
            out = None
        if out is not None:
            return out
    return _parse_generic(header)


def common_name(organism: str) -> str:
    """Map a Latin binomial to its common name, or return it unchanged."""
    return _COMMON_NAMES.get(normalise_text(organism), organism)
