"""The PluribuS encoder: complemented input followed by keyed PS rounds.

A record's bigram set is mapped to a balanced input vector [x | 1 - x], where
x is either a keyed 540-bit binary MinHash sketch ("minhash") or the 1,296-bit
bigram incidence vector ("incidence"). Each round applies a keyed permutation
of all bits and then independent keyed weight-preserving S-boxes of width b to
consecutive blocks. All keyed material derives from one secret key.
"""

from __future__ import annotations

import hashlib
import os
import secrets
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from functools import lru_cache
from itertools import chain
from typing import Iterable, MutableSequence, Sequence, TypeVar

import numba as nb
import numpy as np

from pluribus_helpers.config import ALPHABET, CANONICAL_NUM_BITS, MAX_CONCRETE_SBOX_WIDTH, MINHASH_SKETCH_BITS, PluribuSConfig


BIGRAMS = tuple(left + right for left in ALPHABET for right in ALPHABET)
BIGRAM_INDEX_OF = {bigram: index for index, bigram in enumerate(BIGRAMS)}
SECRET_KEY_BYTES = 32
# The key schedule and its BLAKE2 personalization labels are fixed constants:
# changing them changes every encoding.
KEY_SCHEDULE_VERSION = "blake2b-counter-v1"

_T = TypeVar("_T")


def generate_secret_key() -> bytes:
    """Generate a fresh 256-bit key from the operating system CSPRNG."""
    return secrets.token_bytes(SECRET_KEY_BYTES)


def _canonical_key_bytes(key: str | int | bytes) -> bytes:
    """Encode the supported key types without cross-type ambiguity."""
    if isinstance(key, bytes):
        if not key:
            raise ValueError("key bytes must not be empty")
        return b"bytes\x00" + key
    if isinstance(key, str):
        if not key:
            raise ValueError("key string must not be empty")
        return b"str\x00" + key.encode("utf-8")
    if isinstance(key, int):
        return b"int\x00" + str(key).encode("ascii")
    raise TypeError("key must be a non-empty string, an integer, or non-empty bytes")


def _derive_root_key(key: str | int | bytes) -> bytes:
    return hashlib.blake2b(_canonical_key_bytes(key), digest_size=32, person=b"LRE-root-v1").digest()


@lru_cache(maxsize=None)
def _sbox_weight_classes(width: int) -> tuple[tuple[int, ...], ...]:
    return tuple(tuple(value for value in range(1 << width) if value.bit_count() == weight)
                 for weight in range(width + 1))


def _weight_preserving_sbox(width: int, rng) -> np.ndarray:
    """A uniform bijection within each Hamming-weight class of width-bit words."""
    table = np.arange(1 << width, dtype=np.int32)
    for source_values in _sbox_weight_classes(width):
        destinations = list(source_values)
        rng.shuffle(destinations)
        table[np.asarray(source_values, dtype=np.int32)] = destinations
    return table


@contextmanager
def _numba_threads(workers: int):
    """Run Numba kernels on at most ``workers`` threads."""
    previous = nb.get_num_threads()
    nb.set_num_threads(max(1, min(int(workers), nb.config.NUMBA_NUM_THREADS)))
    try:
        yield
    finally:
        nb.set_num_threads(previous)


@nb.njit(parallel=True, cache=True)
def _minhash_kernel(offsets, flat, ranks_t, labels, sentinel, out):
    """Write each record's sketch to out[:, :m] and, if out is 2m wide, its complement to out[:, m:]."""
    m = ranks_t.shape[1]
    complement = out.shape[1] == 2 * m
    for row in nb.prange(offsets.shape[0] - 1):
        minima = np.full(m, sentinel, ranks_t.dtype)
        for position in range(offsets[row], offsets[row + 1]):
            ranks = ranks_t[flat[position]]
            for coordinate in range(m):
                if ranks[coordinate] < minima[coordinate]:
                    minima[coordinate] = ranks[coordinate]
        for coordinate in range(m):
            bit = labels[coordinate, minima[coordinate]]
            out[row, coordinate] = bit
            if complement:
                out[row, m + coordinate] = 1 - bit


@nb.njit(parallel=True, cache=True)
def _rounds_kernel(values, perms, tables, widths):
    """Apply permutation-then-S-box rounds to every row of ``values`` in place."""
    num_bits = values.shape[1]
    for row in nb.prange(values.shape[0]):
        current = values[row].copy()
        following = np.empty(num_bits, np.uint8)
        for round_index in range(perms.shape[0]):
            width = widths[round_index]
            permutation = perms[round_index]
            table = tables[round_index]
            for block in range(num_bits // width):
                first = block * width
                value = 0
                for offset in range(width):
                    value = (value << 1) | (current[permutation[first + offset]] & 1)
                output = table[block, value]
                for offset in range(width):
                    following[first + offset] = (output >> (width - 1 - offset)) & 1
            current, following = following, current
        values[row] = current


class _Blake2bCounterRandom:
    """Deterministic keyed random stream: BLAKE2b as a PRF over a 128-bit counter.

    Sampling uses rejection, shuffling uses Fisher-Yates.
    """

    _BLOCK_SIZE = 64
    _MAX_COUNTER = 1 << 128

    def __init__(self, stream_key: bytes) -> None:
        if len(stream_key) != 32:
            raise ValueError("stream_key must contain exactly 32 bytes")
        self._stream_key = stream_key
        self._counter = 0
        self._buffer = b""

    def _next_block(self) -> bytes:
        if self._counter >= self._MAX_COUNTER:
            raise OverflowError("keyed random stream exhausted")
        block = hashlib.blake2b(self._counter.to_bytes(16, "big"), key=self._stream_key,
                                digest_size=self._BLOCK_SIZE, person=b"LRE-stream-v1").digest()
        self._counter += 1
        return block

    def _read(self, size: int) -> bytes:
        remaining = int(size)
        if remaining < 0:
            raise ValueError("size must be non-negative")
        output = bytearray()
        while remaining:
            if not self._buffer:
                self._buffer = self._next_block()
            take = min(remaining, len(self._buffer))
            output.extend(self._buffer[:take])
            self._buffer = self._buffer[take:]
            remaining -= take
        return bytes(output)

    def randbelow(self, upper_bound: int) -> int:
        """Uniform integer in [0, upper_bound) without modulo bias."""
        upper = int(upper_bound)
        if upper <= 0:
            raise ValueError("upper_bound must be positive")
        width = max(1, ((upper - 1).bit_length() + 7) // 8)
        sample_space = 1 << (8 * width)
        rejection_limit = sample_space - (sample_space % upper)
        while True:
            candidate = int.from_bytes(self._read(width), "big")
            if candidate < rejection_limit:
                return candidate % upper

    def shuffle(self, values: MutableSequence[_T]) -> None:
        for index in range(len(values) - 1, 0, -1):
            other = self.randbelow(index + 1)
            values[index], values[other] = values[other], values[index]


class _BinaryMinHash:
    """Keyed binary MinHash: per coordinate, a permutation of the bigram universe and one-bit labels."""

    def __init__(self, universe_size, num_bits, *, rank_rng, label_rng):
        ranks = np.empty((num_bits, universe_size), dtype=np.min_scalar_type(universe_size - 1))
        for row in ranks:
            permutation = list(range(universe_size))
            rank_rng.shuffle(permutation)
            row[:] = permutation

        # Rank universe_size is a sentinel for the empty set.
        shape = (num_bits, universe_size + 1)
        count = num_bits * (universe_size + 1)
        packed_labels = np.frombuffer(label_rng._read((count + 7) // 8), dtype=np.uint8)
        labels = np.unpackbits(packed_labels, count=count).reshape(shape)

        self.num_bits, self.universe_size = num_bits, universe_size
        ranks.setflags(write=False)
        labels.setflags(write=False)
        self.ranks = ranks
        self.labels = labels
        # Kernel layout: one contiguous rank row per bigram, wide enough for the sentinel.
        self._ranks_t = np.ascontiguousarray(ranks.T, dtype=np.min_scalar_type(universe_size))
        self._ranks_t.setflags(write=False)

    def transform(self, index_sets, *, workers=1, complement=False):
        """Sketch the given bigram-index sets; append 1 - sketch if ``complement``."""
        index_sets = tuple(index_sets)
        offsets = np.zeros(len(index_sets) + 1, dtype=np.int64)
        try:
            np.cumsum(np.fromiter(map(len, index_sets), np.int64, len(index_sets)), out=offsets[1:])
            values = np.fromiter(chain.from_iterable(index_sets), np.float64, offsets[-1])
        except (TypeError, ValueError) as error:
            raise ValueError("Each bigram set must be a one-dimensional sequence") from error
        flat = values.astype(np.int64)
        if flat.size and (not np.array_equal(flat, values)
                          or flat.min() < 0 or flat.max() >= self.universe_size):
            raise ValueError("Bigram indices must be integers in the declared universe")
        signatures = np.empty((len(index_sets), (2 if complement else 1) * self.num_bits), dtype=np.uint8)
        with _numba_threads(workers):
            _minhash_kernel(offsets, flat, self._ranks_t, self.labels, self.universe_size, signatures)
        return signatures


class PluribuSEncoder:
    """Keyed PluribuS encoder for one configuration.

    >>> encoder = PluribuSEncoder(key="secret", config=PluribuSConfig(sbox_width=3, rounds=8))
    >>> encoder.encode_dataset(["alice smith berlin", "alice smyth berlin"]).shape
    (2, 1080)
    """

    def __init__(self, *, key: str | int | bytes, config: PluribuSConfig,
                 dataset_workers: int | None = None) -> None:
        self.config = config
        self.alphabet = ALPHABET
        self.bigrams = BIGRAMS
        self.index_of = BIGRAM_INDEX_OF
        self.plaintext_num_bits = int(config.num_bits)
        self.num_bits = config.output_num_bits
        self.output_num_bits = self.num_bits
        self.rounds = int(config.rounds)
        self.sbox_width = config.sbox_width
        self.round_widths = config.round_widths
        self.dataset_workers = (max(1, int(dataset_workers)) if dataset_workers is not None
                                else max(1, os.cpu_count() or 1))
        self.key_schedule_version = KEY_SCHEDULE_VERSION

        root_key = _derive_root_key(key)
        self._minhash = None
        if config.input_mode == "minhash":
            self._minhash = _BinaryMinHash(
                self.plaintext_num_bits, MINHASH_SKETCH_BITS,
                rank_rng=self._domain_random(root_key, "minhash-ranks"),
                label_rng=self._domain_random(root_key, "minhash-labels"),
            )
        self._perms = tuple(self._build_permutation(root_key, round_index) for round_index in range(self.rounds))
        self._sbox_tables = tuple(self._build_sbox_tables(root_key, round_index)
                                  for round_index in range(self.rounds))
        del root_key

        self._kernel_rounds = None
        if self.rounds:
            tables = np.zeros((self.rounds, self.num_bits // min(self.round_widths),
                               1 << max(self.round_widths)), dtype=np.int32)
            for round_index, table in enumerate(self._sbox_tables):
                tables[round_index, :table.shape[0], :table.shape[1]] = table
            self._kernel_rounds = (np.stack(self._perms), tables, np.asarray(self.round_widths, dtype=np.int64))

    # ----- key schedule -------------------------------------------------------------------

    @staticmethod
    def _domain_random(root_key: bytes, component: str, *indices: int) -> _Blake2bCounterRandom:
        """An independent deterministic random stream for one component of the key schedule."""
        component_bytes = component.encode("ascii")
        digest = hashlib.blake2b(key=root_key, digest_size=32, person=b"LRE-domain-v1")
        digest.update(len(component_bytes).to_bytes(2, "big"))
        digest.update(component_bytes)
        digest.update(len(indices).to_bytes(2, "big"))
        for index in indices:
            value = int(index)
            if value < 0:
                raise ValueError("domain indices must be non-negative")
            digest.update(value.to_bytes(8, "big"))
        return _Blake2bCounterRandom(digest.digest())

    def _build_permutation(self, root_key: bytes, round_index: int) -> np.ndarray:
        rng = self._domain_random(root_key, "permutation", round_index)
        permutation = list(range(self.num_bits))
        rng.shuffle(permutation)
        return np.asarray(permutation, dtype=np.int32)

    def _build_sbox_tables(self, root_key: bytes, round_index: int) -> np.ndarray:
        width = self.round_widths[round_index]
        tables = np.empty((self.num_bits // width, 1 << width), dtype=np.int32)
        for block_index in range(len(tables)):
            rng = self._domain_random(root_key, "sbox", round_index, block_index)
            tables[block_index] = _weight_preserving_sbox(width, rng)
        return tables

    @classmethod
    def keyed_permutation(cls, *, key: str | int | bytes, num_bits: int, round_index: int = 0) -> np.ndarray:
        """The encoder's permutation of one round, for any vector length."""
        if not isinstance(num_bits, (int, np.integer)) or num_bits < 1:
            raise ValueError("num_bits must be a positive integer")
        rng = cls._domain_random(_derive_root_key(key), "permutation", round_index)
        permutation = list(range(num_bits))
        rng.shuffle(permutation)
        return np.asarray(permutation, dtype=np.int32)

    @classmethod
    def keyed_sbox_table(cls, *, key: str | int | bytes, width: int, round_index: int = 0,
                         block_index: int = 0) -> np.ndarray:
        """One S-box of the encoder as a lookup table, also for widths that do not tile a vector."""
        if not isinstance(width, (int, np.integer)) or not 2 <= width <= MAX_CONCRETE_SBOX_WIDTH:
            raise ValueError(f"S-box width must be an integer in [2, {MAX_CONCRETE_SBOX_WIDTH}]")
        rng = cls._domain_random(_derive_root_key(key), "sbox", round_index, block_index)
        return _weight_preserving_sbox(int(width), rng)

    @property
    def sbox_tables(self) -> tuple[np.ndarray, ...]:
        return self._sbox_tables

    @property
    def permutations(self) -> tuple[np.ndarray, ...]:
        return self._perms

    # ----- input mapping ------------------------------------------------------------------

    @staticmethod
    @lru_cache(maxsize=1 << 15)
    def _cached_string_to_bigram_indices(text: str) -> tuple[int, ...]:
        normalized = "".join(character for character in text.lower() if character in ALPHABET)
        if len(normalized) < 2:
            return ()
        return tuple(sorted({BIGRAM_INDEX_OF[normalized[index:index + 2]]
                             for index in range(len(normalized) - 1)}))

    def string_to_bigram_indices(self, text: str) -> np.ndarray:
        """Sorted bigram indices of a string after lowercasing and keeping [a-z0-9]."""
        return np.asarray(self._cached_string_to_bigram_indices(text), dtype=np.int32)

    def _entry_to_indices(self, entry: str | Sequence[int]) -> np.ndarray:
        if isinstance(entry, str):
            return self.string_to_bigram_indices(entry)
        return np.asarray(sorted(set(map(int, entry))), dtype=np.int32)

    def _entries_to_index_sets(self, entries: list[object]) -> list[np.ndarray]:
        if len(entries) < 256 or self.dataset_workers <= 1:
            return [self._entry_to_indices(entry) for entry in entries]
        with ThreadPoolExecutor(max_workers=min(self.dataset_workers, len(entries))) as pool:
            return list(pool.map(self._entry_to_indices, entries))

    def input_vectors(self, index_sets: Sequence[Sequence[int] | np.ndarray]) -> np.ndarray:
        """Map bigram-index sets to the balanced round input [x | 1 - x]."""
        if self._minhash is not None:
            return self._minhash.transform(index_sets, workers=self.dataset_workers, complement=True)
        plain = np.zeros((len(index_sets), self.plaintext_num_bits), dtype=np.uint8)
        for row, indices in enumerate(index_sets):
            if len(indices):
                plain[row, np.asarray(indices, dtype=np.int32)] = 1
        return np.concatenate((plain, 1 - plain), axis=1)

    # ----- rounds -------------------------------------------------------------------------

    @staticmethod
    @lru_cache(maxsize=None)
    def _sbox_bit_helpers(width: int) -> tuple[np.ndarray, np.ndarray]:
        shifts = np.arange(width - 1, -1, -1, dtype=np.uint32)
        return (1 << shifts), shifts

    @classmethod
    def apply_sbox_tables(cls, values: np.ndarray, tables: np.ndarray, *, width: int) -> np.ndarray:
        """Apply one S-box table per consecutive block of ``width`` bits (NumPy reference)."""
        num_bits = values.shape[-1]
        bit_weights, unpack_shifts = cls._sbox_bit_helpers(width)
        blocks = values.reshape(*values.shape[:-1], num_bits // width, width).astype(np.uint32, copy=False)
        inputs = (blocks * bit_weights).sum(axis=-1, dtype=np.uint32)
        outputs = tables[np.arange(tables.shape[0]), inputs]
        bits = ((outputs[..., None] >> unpack_shifts) & 1).astype(np.uint8)
        return bits.reshape(values.shape)

    def _apply_rounds(self, values: np.ndarray, start: int, stop: int) -> np.ndarray:
        values = np.asarray(values)
        if values.shape[-1] != self.num_bits:
            raise ValueError(f"expected vectors of {self.num_bits} bits, got shape {values.shape}")
        output = np.array(values.reshape(-1, self.num_bits), dtype=np.uint8, order="C")
        if stop > start:
            perms, tables, widths = self._kernel_rounds
            with _numba_threads(self.dataset_workers):
                _rounds_kernel(output, perms[start:stop], tables[start:stop], widths[start:stop])
        return output.reshape(values.shape)

    def apply_round(self, values: np.ndarray, round_index: int) -> np.ndarray:
        """Apply round ``round_index`` to one vector or a batch of rows; returns a new uint8 array."""
        if not 0 <= round_index < self.rounds:
            raise ValueError("round_index must name a configured round")
        return self._apply_rounds(values, round_index, round_index + 1)

    def apply_rounds(self, values: np.ndarray) -> np.ndarray:
        """Apply every configured round to one vector or a batch of rows."""
        return self._apply_rounds(values, 0, self.rounds)

    # ----- encoding -----------------------------------------------------------------------

    def encode(self, record: str | Sequence[int]) -> np.ndarray:
        """Encode one record, given as a string or a set of bigram indices."""
        return self.encode_dataset([record])[0]

    def encode_dataset(self, dataset: Iterable[object]) -> np.ndarray:
        """Encode records given as strings or bigram-index sets; returns a boolean matrix."""
        index_sets = self._entries_to_index_sets(list(dataset))
        return self._apply_rounds(self.input_vectors(index_sets), 0, self.rounds).astype(bool, copy=False)

    def encode_adapted_dataset(self, dataset: object) -> np.ndarray:
        """Encode a pluribus_helpers.dataset.AdaptedDataset."""
        index_sets = getattr(dataset, "index_sets", None)
        if index_sets is None:
            raise TypeError("dataset must expose canonical index_sets")
        return self.encode_dataset(index_sets)
