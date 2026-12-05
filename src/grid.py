"""GRID helpers: transcript from filename, and the speaker split from the milestone."""
from pathlib import Path

# GRID filename = 6 chars: command, color, preposition, letter, digit, adverb.
_CMD = {"b": "bin", "l": "lay", "p": "place", "s": "set"}
_COLOR = {"b": "blue", "g": "green", "r": "red", "w": "white"}
_PREP = {"a": "at", "b": "by", "i": "in", "w": "with"}
_DIGIT = {"z": "zero", "1": "one", "2": "two", "3": "three", "4": "four",
          "5": "five", "6": "six", "7": "seven", "8": "eight", "9": "nine"}
_ADV = {"a": "again", "n": "now", "p": "please", "s": "soon"}

TEST_SPEAKERS = {"s1", "s2", "s20", "s22"}
VAL_SPEAKERS = {"s3", "s4"}


def transcript(path) -> str:
    c = Path(path).stem.lower()
    return " ".join([_CMD[c[0]], _COLOR[c[1]], _PREP[c[2]], c[3], _DIGIT[c[4]], _ADV[c[5]]]).upper()


def split_of(path) -> str:
    spk = Path(path).parent.name
    return "test" if spk in TEST_SPEAKERS else "val" if spk in VAL_SPEAKERS else "train"


def list_clips(root="data/GRID", split=None):
    # Skip macOS "._*" resource-fork files that sit next to the real clips.
    clips = sorted(p for p in Path(root).glob("s*/*.mpg") if not p.name.startswith("._"))
    return [p for p in clips if split is None or split_of(p) == split]


if __name__ == "__main__":
    for s in ("train", "val", "test"):
        c = list_clips(split=s)
        print(s, len(c), c[0].name if c else "", transcript(c[0]) if c else "")
