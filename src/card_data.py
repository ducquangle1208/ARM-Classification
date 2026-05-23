from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from src.labels import normalize_label


VALID_AMINO_ACIDS = set("ACDEFGHIKLMNPQRSTVWY")


@dataclass(frozen=True)
class FastaRecord:
    accession: str
    aro_id: str
    description: str
    sequence: str


def read_metadata(path: Path) -> dict[str, dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        return {row["Protein Accession"].strip(): row for row in reader}


def read_fasta(path: Path) -> Iterable[FastaRecord]:
    header: str | None = None
    chunks: list[str] = []

    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if header is not None:
                    yield _parse_record(header, "".join(chunks))
                header = line
                chunks = []
            else:
                chunks.append(line)

    if header is not None:
        yield _parse_record(header, "".join(chunks))


def build_dataset_rows(
    metadata_path: Path,
    fasta_path: Path,
    min_length: int = 30,
) -> list[dict[str, str | int]]:
    metadata = read_metadata(metadata_path)
    seen_sequences: set[str] = set()
    rows: list[dict[str, str | int]] = []

    for record in read_fasta(fasta_path):
        meta = metadata.get(record.accession)
        if meta is None:
            continue

        sequence = clean_sequence(record.sequence)
        label = normalize_label(meta["Resistance Mechanism"])

        if label is None:
            continue
        if len(sequence) < min_length:
            continue
        if sequence in seen_sequences:
            continue

        seen_sequences.add(sequence)
        rows.append(
            {
                "protein_accession": record.accession,
                "aro_id": record.aro_id,
                "description": record.description,
                "sequence": sequence,
                "sequence_length": len(sequence),
                "amr_gene_family": meta["AMR Gene Family"],
                "drug_class": meta["Drug Class"],
                "resistance_mechanism": meta["Resistance Mechanism"],
                "label": label,
            }
        )

    return rows


def clean_sequence(sequence: str) -> str:
    sequence = re.sub(r"\s+", "", sequence.upper())
    return "".join(char for char in sequence if char in VALID_AMINO_ACIDS)


def _parse_record(header: str, sequence: str) -> FastaRecord:
    match = re.match(r">[^|]*\|([^|]+)\|(ARO:\d+)\|(.+)", header)
    if not match:
        raise ValueError(f"Unsupported FASTA header: {header}")

    return FastaRecord(
        accession=match.group(1).strip(),
        aro_id=match.group(2).strip(),
        description=match.group(3).strip(),
        sequence=sequence,
    )
