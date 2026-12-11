"""Record normalization and bigram incidence vectors.

The declared fields of a record are lowercased, restricted to [a-z0-9],
concatenated without a separator and split into bigrams once, so bigrams may
cross field boundaries. Every encoder and attack in this repository uses this
preprocessing.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

import numpy as np

from .config import ALPHABET, CANONICAL_NUM_BITS, CANONICAL_Q


BIGRAMS = tuple(left + right for left in ALPHABET for right in ALPHABET)
BIGRAM_INDEX = {value: index for index, value in enumerate(BIGRAMS)}


@dataclass(frozen=True)
class NormalizationRules:
    lowercase: bool = True
    alphanumeric_only: bool = True
    strip_whitespace: bool = True

    def normalize(self, value: Any) -> str:
        text = "" if value is None else str(value)
        if self.lowercase:
            text = text.lower()
        if self.strip_whitespace:
            text = "".join(text.split())
        if self.alphanumeric_only:
            text = "".join(character for character in text if character in ALPHABET)
        return text


Column = str | int


@dataclass(frozen=True)
class DatasetSpec:
    quasi_identifier_columns: tuple[Column, ...]
    record_id_column: Column | None = None
    q: int = CANONICAL_Q
    normalization: NormalizationRules = field(default_factory=NormalizationRules)
    column_normalizers: Mapping[Column, Callable[[Any], str]] = field(
        default_factory=dict, compare=False, repr=False,
    )

    def __post_init__(self) -> None:
        if not self.quasi_identifier_columns:
            raise ValueError("at least one quasi-identifier column is required")
        if int(self.q) != CANONICAL_Q:
            raise ValueError("PluribuS uses bigrams (q=2)")


@dataclass(frozen=True)
class CanonicalRecord:
    record_id: str
    normalized_fields: tuple[str, ...]
    qgrams: tuple[str, ...]
    qgram_indices: tuple[int, ...]

    @property
    def normalized_record(self) -> str:
        return "".join(self.normalized_fields)


@dataclass(frozen=True)
class AdaptedDataset:
    records: tuple[CanonicalRecord, ...]
    spec: DatasetSpec

    def __len__(self) -> int:
        return len(self.records)

    @property
    def ids(self) -> tuple[str, ...]:
        return tuple(record.record_id for record in self.records)

    @property
    def index_sets(self) -> tuple[tuple[int, ...], ...]:
        return tuple(record.qgram_indices for record in self.records)

    @property
    def strings(self) -> tuple[str, ...]:
        return tuple(record.normalized_record for record in self.records)

    def plain_matrix(self) -> tuple[np.ndarray, np.ndarray]:
        """Bigram incidence matrix (records x 1,296) and the number of bigrams per record."""
        matrix = np.zeros((len(self.records), CANONICAL_NUM_BITS), dtype=np.uint8)
        weights = np.zeros(len(self.records), dtype=np.int16)
        for row, record in enumerate(self.records):
            if record.qgram_indices:
                matrix[row, np.asarray(record.qgram_indices, dtype=np.int32)] = 1
            weights[row] = len(record.qgram_indices)
        return matrix, weights


class DatasetAdapter:
    """Convert tabular rows (mappings, sequences or a DataFrame) into bigram sets."""

    def __init__(self, spec: DatasetSpec):
        self.spec = spec

    def _normalize_column(self, column: Column, value: Any) -> str:
        normalizer = self.spec.column_normalizers.get(column)
        if normalizer is not None:
            return self.spec.normalization.normalize(normalizer(value))
        return self.spec.normalization.normalize(value)

    def adapt(self, dataset: Any) -> AdaptedDataset:
        rows: Iterable[Any] = (dataset.to_dict(orient="records")
                               if hasattr(dataset, "to_dict") and hasattr(dataset, "columns") else dataset)
        canonical: list[CanonicalRecord] = []
        seen_ids: set[str] = set()
        for row_index, row in enumerate(rows):
            record_id = (str(row_index) if self.spec.record_id_column is None
                         else str(row[self.spec.record_id_column]))
            if record_id in seen_ids:
                raise ValueError(f"duplicate record identifier: {record_id!r}")
            seen_ids.add(record_id)

            fields = tuple(self._normalize_column(column, row[column])
                           for column in self.spec.quasi_identifier_columns)
            joined = "".join(fields)
            grams = {joined[index:index + self.spec.q]
                     for index in range(max(0, len(joined) - self.spec.q + 1))}
            qgrams = tuple(sorted(gram for gram in grams if gram in BIGRAM_INDEX))
            canonical.append(CanonicalRecord(
                record_id=record_id, normalized_fields=fields, qgrams=qgrams,
                qgram_indices=tuple(BIGRAM_INDEX[gram] for gram in qgrams),
            ))
        if not canonical:
            raise ValueError("dataset contains no records")
        return AdaptedDataset(records=tuple(canonical), spec=self.spec)

    def adapt_tsv(self, path: str | Path, *, delimiter: str = "\t") -> AdaptedDataset:
        with Path(path).open(newline="") as handle:
            return self.adapt(tuple(csv.DictReader(handle, delimiter=delimiter)))
