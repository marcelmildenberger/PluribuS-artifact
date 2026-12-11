"""PluribuS parameters: input mode, S-box width and round count."""

from dataclasses import asdict, dataclass, replace
from numbers import Integral
from typing import Literal


ALPHABET = "abcdefghijklmnopqrstuvwxyz0123456789"
CANONICAL_Q = 2
CANONICAL_NUM_BITS = len(ALPHABET) ** CANONICAL_Q
MINHASH_SKETCH_BITS = 540
MAX_CONCRETE_SBOX_WIDTH = 18
SAUL_OUTPUT_BITS = 1024
SAUL_ENCODED_DICE_CUTOFF = 0.85
# Reference match rule on plaintext records: Dice > 0.85.
PLAINTEXT_DICE_THRESHOLD = 0.85
# Seed of the linkage cohorts and of the keys and samples in the paper figures.
RESEARCH_SEED = 1337


@dataclass(frozen=True)
class PluribuSConfig:
    """S-box widths of the rounds applied to a complemented input.

    An integer ``sbox_width`` is used in every one of ``rounds`` rounds (one by
    default). A tuple gives one width per round in application order. Zero
    rounds leaves the complemented input unchanged.

    ``input_mode`` "minhash" complements a binary MinHash sketch of
    MINHASH_SKETCH_BITS bits (1,080 output bits). "incidence" (one-hot)
    complements all 1,296 bigram indicators (2,592 output bits). Every width
    must divide the output length.
    """

    sbox_width: int | tuple[int, ...] = 3
    rounds: int | None = None
    input_mode: Literal["minhash", "incidence"] = "minhash"

    def __post_init__(self):
        if self.input_mode not in ("minhash", "incidence"):
            raise ValueError("input_mode must be 'minhash' or 'incidence'")
        explicit_schedule = isinstance(self.sbox_width, (tuple, list))
        widths = tuple(self.sbox_width) if explicit_schedule else (self.sbox_width,)
        if any(isinstance(width, bool) or not isinstance(width, Integral)
               or not 2 <= width <= MAX_CONCRETE_SBOX_WIDTH for width in widths):
            raise ValueError(f"each sbox_width must be an integer in [2, {MAX_CONCRETE_SBOX_WIDTH}]")
        if any(self.output_num_bits % width for width in widths):
            raise ValueError("every sbox_width must divide output_num_bits")
        widths = tuple(map(int, widths))

        rounds = self.rounds
        if rounds is None:
            rounds = len(widths) if explicit_schedule else 1
        if isinstance(rounds, bool) or not isinstance(rounds, Integral) or rounds < 0:
            raise ValueError("rounds must be a nonnegative integer")
        if explicit_schedule and rounds != len(widths):
            raise ValueError("rounds must equal the explicit schedule length")
        object.__setattr__(self, "rounds", int(rounds))
        object.__setattr__(self, "sbox_width", widths if explicit_schedule else widths[0])

    @property
    def round_widths(self) -> tuple[int, ...]:
        if isinstance(self.sbox_width, tuple):
            return self.sbox_width
        return (self.sbox_width,) * self.rounds

    @property
    def num_bits(self):
        """Number of bigram incidence coordinates."""
        return CANONICAL_NUM_BITS

    @property
    def output_num_bits(self):
        if self.input_mode == "minhash":
            return 2 * MINHASH_SKETCH_BITS
        return 2 * CANONICAL_NUM_BITS

    def with_rounds(self, rounds):
        """Repeat a constant width, or keep a prefix of an explicit schedule."""
        if isinstance(self.sbox_width, tuple):
            return replace(self, sbox_width=self.sbox_width[:rounds], rounds=rounds)
        return replace(self, rounds=rounds)

    def to_dict(self):
        return asdict(self)
