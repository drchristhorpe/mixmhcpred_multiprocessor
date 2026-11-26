"""
Allele naming.

Three forms of the same allele are in play, and each has exactly one job:

    allele number      HLA-A*02:01     what a human writes, and what is reported
    MixMHCpred name    A0201           what -a takes, and what the output columns are named
    allele slug        hla_a_02_01     folder names, and the allele_slug column

A caller may supply any of the three, mixed freely within one run, so everything
here is about resolving whatever was supplied onto all of them.

Two things make this more than string manipulation.

    MixMHCpred drops the locus prefix. It calls HLA-A*02:01 'A0201', with no
    'HLA-', so its own names collide with nothing but are also not what anyone
    writes down. The slug is therefore always built from the number, never from
    the MixMHCpred name: that is what keeps `hla_a_02_01` the folder name here
    as well as in netmhcpan_multiprocessor, so the two tools' outputs for one
    allele sit side by side and join on one column.

    Not every allele it accepts is one it was trained on. 143 alleles have
    fitted PWMs in `lib/alleles_list.txt`. The other ~19,000 in
    `lib/MHC_I_sequences.txt` are predicted pan-allelically from the binding
    site sequence, which is both slower and less certain. Both are perfectly
    valid to ask for, but which one you got is worth knowing, so it is resolved
    here and carried on the allele rather than left for the reader of a paper
    to guess at.

The authoritative mapping is those two files, read once per run from the
resolved install. Resolving against them rather than against string rules is
what makes the non-human names work - BoLA-102301, Mamu-B00801, H2-Kb - and it
turns a typo into an error in the first second of a run rather than a failure
forty minutes into one.
"""

import difflib
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from mixmhcpred_multiprocessor.errors import MixMHCpredRunError, UnknownAlleleError


# Human class I, as MixMHCpred spells it: a locus letter and four or five
# digits, e.g. A0201, B5701, E01100. The first two digits are the allele group
# and the rest the protein, which is what lets 'A0201' be read back as
# 'HLA-A*02:01'. Only the loci that actually appear in lib/MHC_I_sequences.txt.
MIXMHCPRED_HUMAN = re.compile(r'^([ABCEFG])([0-9]{2})([0-9]{2,3})$')

# The same allele written the way people write it, which is also the form the
# slug is built from. The locus may carry a digit (DRB1, and the non-human
# BoLA-1) and the second field runs to five digits for the long tail.
STARRABLE_ALLELE = re.compile(r'^([A-Za-z]+-[A-Za-z]+[0-9]?)\*?([0-9]{2,3}):([0-9]{2,5})$')

# The slug forms, read back for the fallback path that has no allele lists to
# consult. Deliberately limited to the shapes that can be read back
# unambiguously: 'hla_a_02_01' and 'hla_a02_01' are both HLA-A*02:01, but
# 'bola_102301' could divide its digits almost anywhere.
HLA_SLUG = re.compile(r'^hla_([a-z]{1,4}[0-9]?)_?([0-9]{2,3})_([0-9]{2,5})$')
MOUSE_SLUG = re.compile(r'^h_2_([a-z][a-z0-9]*)$')

# Mouse, where MixMHCpred and netMHCpan disagree about one hyphen: 'H2-Kb'
# against 'H-2-Kb'. The netMHCpan spelling is adopted as the number, so the two
# packages slug mouse alleles the same way and their outputs still join.
MIXMHCPRED_MOUSE = re.compile(r'^H2-(.+)$')


@dataclass(frozen=True)
class ResolvedAllele:
    """
    One allele in every form this package needs, and how it will be predicted.

    Attributes:
        number (str): the allele number, e.g. 'HLA-A*02:01'. For a name with no
            starred form, such as 'BoLA-102301', MixMHCpred's own spelling.
        mixmhcpred_name (str): the name MixMHCpred's -a option takes, e.g.
            'A0201'. It is also what its output columns are named after, so it
            is how a batch of alleles is told apart in one results table.
        slug (str): the slug used for folder names and the allele_slug column.
        trained (bool): True if MixMHCpred has a fitted motif for this allele,
            False if its motif will be predicted pan-allelically from the
            binding site sequence. Both work; the second is slower and less
            certain, and is worth reporting rather than discovering later.
    """
    number: str
    mixmhcpred_name: str
    slug: str
    trained: bool = True

    @property
    def basis(self) -> str:
        """str: 'trained' or 'pan-allelic', for a summary line."""
        return 'trained' if self.trained else 'pan-allelic'


def slugify(text: str) -> str:
    """
    Reduce a name to a lowercase, underscore-separated slug safe for a path.

    Args:
        text (str): the text to slugify.

    Returns:
        str: the slug, e.g. 'HLA-A*02:01' becomes 'hla_a_02_01'.

    Note:
        Character for character the same rule netmhcpan_multiprocessor uses, so
        one allele slugs to one folder name in both packages.
    """
    slug_char = '_'
    to_replace = [' ', '-', '.', ',', '[', ']', '{', '}', '(', ')', '/', '\\', '*', ':']
    for replace_me in to_replace:
        if replace_me in text:
            text = text.replace(replace_me, slug_char)
    while slug_char * 2 in text:
        text = text.replace(slug_char * 2, slug_char)
    text = text.strip(slug_char)
    return text.lower()


def to_allele_number(mixmhcpred_name: str) -> str:
    """
    Convert a MixMHCpred allele name to the number form a human would write.

    Args:
        mixmhcpred_name (str): a name as MixMHCpred lists it, e.g. 'A0201'.

    Returns:
        str: the allele number, e.g. 'HLA-A*02:01'. Mouse gains netMHCpan's
            hyphen, 'H2-Kb' becoming 'H-2-Kb'. A name with no unambiguous
            starred form, such as 'BoLA-102301' or 'Atfu-G2201', is returned
            unchanged: the locus and field boundaries cannot be recovered from
            the digits alone, and inventing them would only break the lookup.
    """
    human = MIXMHCPRED_HUMAN.match(mixmhcpred_name)
    if human:
        locus, group, protein = human.groups()
        return f"HLA-{locus}*{group}:{protein}"
    mouse = MIXMHCPRED_MOUSE.match(mixmhcpred_name)
    if mouse:
        return f"H-2-{mouse.group(1)}"
    return mixmhcpred_name


def to_mixmhcpred_name(allele_number: str) -> str:
    """
    Convert an allele number to the name MixMHCpred's -a option expects.

    Args:
        allele_number (str): the allele number, e.g. 'HLA-A*02:01'.

    Returns:
        str: the MixMHCpred name, e.g. 'A0201'. Mouse loses MixMHCpred's hyphen,
            'H-2-Kb' becoming 'H2-Kb'. Anything else is returned with its
            separators stripped, which is what MixMHCpred's own argument
            handling does to it in any case.

    Note:
        This is the fallback used when no allele list is available. With one,
        resolution goes through the list and this is never consulted, which is
        what makes the non-human names work.
    """
    name = allele_number.strip()
    if name.upper().startswith('HLA-'):
        name = name[4:]
    elif name.upper().startswith('H-2-'):
        name = f"H2-{name[4:]}"
    return name.replace('*', '').replace(':', '')


def list_alleles(lib_folder: Path | str) -> tuple[tuple[str, bool], ...]:
    """
    Read the alleles a MixMHCpred install can predict.

    Args:
        lib_folder (Path | str): the install's `lib/` folder.

    Returns:
        tuple[tuple[str, bool], ...]: every allele name MixMHCpred accepts,
            paired with True if it has a fitted motif and False if its motif
            would be predicted from sequence. Trained alleles come first, in
            the order `alleles_list.txt` holds them.

    Raises:
        MixMHCpredRunError: if either allele file is missing or empty.
    """
    return _list_alleles_cached(str(lib_folder))


@lru_cache(maxsize=4)
def _list_alleles_cached(lib_folder: str) -> tuple[tuple[str, bool], ...]:
    # Cached on the lib folder: between them the two files run to ~19,500 names
    # and 3.6 MB, and neither changes for a given install, so reading them once
    # per process is plenty.
    lib = Path(lib_folder)
    trained = _read_first_column(lib / 'alleles_list.txt')
    predictable = _read_first_column(lib / 'MHC_I_sequences.txt')

    trained_set = set(trained)
    return tuple(
        [(name, True) for name in trained]
        # A trained allele also has a sequence, so it appears in both files.
        # Listing it once, as trained, is what makes the pairing meaningful.
        + [(name, False) for name in predictable if name not in trained_set]
    )


def _read_first_column(allele_file: Path) -> list[str]:
    # Both files are tab-separated with a header row and the allele in the first
    # column. Read by hand rather than through pandas: this is two string splits
    # per line, and it keeps allele resolution free of the predictor's own
    # dependencies so that `validate_alleles` works in a harness-only install.
    try:
        lines = allele_file.read_text(errors='replace').splitlines()
    except OSError as missing:
        raise MixMHCpredRunError(f"Could not read MixMHCpred's allele list {allele_file}: {missing}") from missing

    names = []
    for line in lines[1:]:
        name = line.split('\t', 1)[0].split(None, 1)[0] if line.strip() else ''
        if name:
            names.append(name)
    if not names:
        raise MixMHCpredRunError(f"MixMHCpred's allele list {allele_file} holds no alleles")
    return names


def build_allele_index(lib_folder: Path | str) -> dict[str, tuple[str, bool]]:
    """
    Build a lookup from allele slug to MixMHCpred name and training status.

    Args:
        lib_folder (Path | str): the install's `lib/` folder.

    Returns:
        dict[str, tuple[str, bool]]: every allele the install can predict, keyed
            by slug and holding its MixMHCpred name and whether it is trained.
            Each allele is indexed under the slug of its MixMHCpred name, the
            slug of its starred number, and the slug of the unstarred form
            netMHCpan lists it under - so 'a0201', 'hla_a_02_01' and
            'hla_a02_01' all resolve to the same allele.

    Raises:
        MixMHCpredRunError: if the allele lists could not be read.
    """
    index: dict[str, tuple[str, bool]] = {}
    for name, trained in list_alleles(lib_folder):
        number = to_allele_number(name)
        entry = (name, trained)
        # setdefault, not assignment: where two listed names collapse onto one
        # slug the first in MixMHCpred's own order wins, which keeps the mapping
        # stable from run to run - and puts the trained allele first, since the
        # trained list is read first.
        for spelling in (name, number, number.replace('*', '')):
            index.setdefault(slugify(spelling), entry)
    return index


def resolve_allele(
    value: str,
    allele_index: dict[str, tuple[str, bool]] | None = None,
) -> ResolvedAllele:
    """
    Resolve one supplied allele onto every form, given any one of them.

    Args:
        value (str): an allele number such as 'HLA-A*02:01', a MixMHCpred name
            such as 'A0201', or a slug such as 'hla_a_02_01'.
        allele_index (dict[str, tuple[str, bool]] | None): the lookup from
            build_allele_index. None resolves by string rules alone, which
            covers HLA class I and mouse but cannot report whether the allele is
            trained - and so reports nothing, rather than guessing.

    Returns:
        ResolvedAllele: the allele in number, MixMHCpred and slug form.

    Raises:
        UnknownAlleleError: if the value is empty, or names no allele
            MixMHCpred can predict.
    """
    value = value.strip()
    if not value:
        raise UnknownAlleleError("An allele was supplied as an empty string")

    # slugify() is idempotent and maps every input form onto a key the index
    # holds, so one lookup covers 'HLA-A*02:01', 'A0201' and 'hla_a_02_01'.
    slug = slugify(value)
    if allele_index is not None:
        found = allele_index.get(slug)
        if found is None:
            raise UnknownAlleleError(_unknown_allele_message(value, slug, allele_index))
        name, trained = found
        return _resolved_from_mixmhcpred_name(name, trained)

    return _resolve_without_index(value)


def resolve_alleles(
    values: list[str] | tuple[str, ...],
    lib_folder: Path | str | None = None,
    validate: bool = True,
) -> list[ResolvedAllele]:
    """
    Resolve every supplied allele, dropping duplicates and keeping the given order.

    Args:
        values (list[str] | tuple[str, ...]): allele numbers, MixMHCpred names
            and/or slugs, mixed freely.
        lib_folder (Path | str | None): the install's `lib/` folder, needed when
            validating.
        validate (bool): check each allele against MixMHCpred's own allele
            lists. False resolves by string rules alone, which covers HLA class
            I and mouse but needs no install.

    Returns:
        list[ResolvedAllele]: one entry per distinct allele, in the order supplied.

    Raises:
        UnknownAlleleError: if no alleles were supplied, or one cannot be resolved.
        MixMHCpredRunError: if validating and the allele lists could not be read.
    """
    if not values:
        raise UnknownAlleleError("No alleles were supplied")

    allele_index = build_allele_index(lib_folder) if validate and lib_folder else None

    resolved: dict[str, ResolvedAllele] = {}
    for value in values:
        allele = resolve_allele(value, allele_index)
        # Keyed by slug so 'HLA-A*02:01', 'A0201' and 'hla_a_02_01' in one call
        # are the single run they obviously mean, rather than three runs writing
        # the same output file three times.
        resolved.setdefault(allele.slug, allele)
    return list(resolved.values())


def _resolved_from_mixmhcpred_name(mixmhcpred_name: str, trained: bool) -> ResolvedAllele:
    number = to_allele_number(mixmhcpred_name)
    # The slug always comes from the number, never from the MixMHCpred name, so
    # that it matches the slug netmhcpan_multiprocessor writes for the same
    # allele - 'hla_a_02_01', not 'a0201'.
    return ResolvedAllele(
        number=number,
        mixmhcpred_name=mixmhcpred_name,
        slug=slugify(number),
        trained=trained,
    )


def _resolve_without_index(value: str) -> ResolvedAllele:
    # Without the lists there is no way to know whether a motif was fitted, so
    # the conservative answer is 'pan-allelic': it is the one that prompts a
    # reader to check, and the one that is true of the great majority of the
    # names MixMHCpred accepts.
    starred = STARRABLE_ALLELE.match(value)
    if starred:
        locus, group, protein = starred.groups()
        number = f"{locus}*{group}:{protein}"
        return ResolvedAllele(
            number=number,
            mixmhcpred_name=to_mixmhcpred_name(number),
            slug=slugify(number),
            trained=False,
        )

    # A slug. Read back through its own pattern rather than by undoing
    # slugify(), because the underscore stands for a hyphen, a star and a colon
    # at once and only the shape says which was which.
    slugged = HLA_SLUG.match(slugify(value))
    if slugged:
        locus, group, protein = slugged.groups()
        number = f"HLA-{locus.upper()}*{group}:{protein}"
        return ResolvedAllele(
            number=number,
            mixmhcpred_name=to_mixmhcpred_name(number),
            slug=slugify(number),
            trained=False,
        )
    mouse_slug = MOUSE_SLUG.match(slugify(value))
    if mouse_slug:
        number = f"H-2-{mouse_slug.group(1).capitalize()}"
        return ResolvedAllele(
            number=number,
            mixmhcpred_name=to_mixmhcpred_name(number),
            slug=slugify(number),
            trained=False,
        )

    # A MixMHCpred name. to_allele_number() recovers the starred form for the
    # shapes where that is unambiguous, which is also what makes the slug match
    # the one netmhcpan_multiprocessor would write.
    if MIXMHCPRED_HUMAN.match(value) or MIXMHCPRED_MOUSE.match(value):
        number = to_allele_number(value)
        return ResolvedAllele(
            number=number,
            mixmhcpred_name=value,
            slug=slugify(number),
            trained=False,
        )

    raise UnknownAlleleError(
        f"Cannot resolve allele {value!r} without MixMHCpred's allele lists. "
        "Rule-based resolution covers human class I and mouse only, e.g. 'HLA-A*02:01', "
        "'A0201', 'hla_a_02_01' or 'H-2-Kb'. Supply a MixMHCpred install with validation "
        "enabled to use any other allele."
    )


def _unknown_allele_message(value: str, slug: str, allele_index: dict[str, tuple[str, bool]]) -> str:
    suggestions = difflib.get_close_matches(slug, allele_index, n=5, cutoff=0.7)
    message = f"MixMHCpred cannot predict the allele {value!r}"
    if suggestions:
        # Suggested in the form the user is most likely to want to type back.
        close = ', '.join(sorted({to_allele_number(allele_index[each][0]) for each in suggestions}))
        message = f"{message}. Did you mean: {close}?"
    return message
