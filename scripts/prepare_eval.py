"""Reproduce the clean MetaMathQA holdout using only the Python standard library.

--check verifies the original calibration and both holdout files offline.
Add --json to also replay selection using a local copy of MetaMathQA-395K.json.
Without --check, create new files from --json or the pinned Hugging Face source.
"""

import argparse
import hashlib
import json
import unicodedata
import urllib.request
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data"
REV = "aa4f34d3d2d3231299b5b03d9b3e5a20da45aa18"
SOURCE = f"https://huggingface.co/datasets/meta-math/MetaMathQA/resolve/{REV}/MetaMathQA-395K.json"
PREFIX_BYTES = 32 * 1024 * 1024
PREFIX_SHA = "81e86530523a3f863a3c43f1234963cc1220aaf3485cd7d91f70138900d92202"
PUBLISHED, EXCLUDED, COUNT = 2001, 20001, 128
CALIBRATION_SHA = {
    PUBLISHED: "a081cc3f219bb13fe97601f2e272db8799bba5ab1eb74a01d67cfab1135761e5",
    EXCLUDED: "9d49dc235af10937bb32d00e74eb7b88d108970090497de29ed884bce4067dd8",
}
TEXT = "eval_science_clean.txt"
MANIFEST = "eval_science_clean.manifest.json"
EXPECTED = {
    TEXT: "d6007a7dda1f611b28a8a04d3d4714f08e793660611a27de3bb65e9eaca072c2",
    MANIFEST: "da4511ecb9fd3cecd077890528ec1c1aad94df9b73e4ef0fa7a301aeb3e84c95",
}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def source_rows(path):
    if path:
        stream = path.open("rb")
    else:
        request = urllib.request.Request(SOURCE, headers={"Range": f"bytes=0-{PREFIX_BYTES - 1}"})
        stream = urllib.request.urlopen(request, timeout=120)
    with stream:
        prefix = stream.read(PREFIX_BYTES)
    if sha(prefix) != PREFIX_SHA:
        raise ValueError(f"Wrong dataset or incomplete prefix. Expected the first 32 MiB of {SOURCE}")

    # The verified prefix ends inside a later record. Only decode the rows needed.
    text = prefix.decode("utf-8")
    decode = json.JSONDecoder().raw_decode
    pos = 1  # opening '['
    while pos < len(text):
        while text[pos] in ", \t\r\n":
            pos += 1
        row, pos = decode(text, pos)
        yield row


def build(path):
    questions, answers = set(), set()
    calibration = hashlib.sha256()
    records, pairs = [], []
    for number, row in enumerate(source_rows(path), 1):
        original = normalize(row["original_question"])
        keys = {normalize(row["query"]), original}
        answer = normalize(row["response"])
        pair = f"User: {row['query']}\nAssistant: {row['response']}\n\n".encode()
        if number <= EXCLUDED:
            calibration.update(pair)
            if number in CALIBRATION_SHA and calibration.hexdigest() != CALIBRATION_SHA[number]:
                raise ValueError(f"Cannot reconstruct the {number:,}-record calibration prefix.")
        else:
            # Block shared source problems and answers across splits and within the holdout.
            if "" in keys or not answer or keys & questions or answer in answers:
                continue
            if any("\nUser: " in s or "\nAssistant: " in s for s in (row["query"], row["response"])):
                continue
            pairs.append(pair)
            records.append({
                "row": number,
                "type": row["type"],
                "original_question_sha256": sha(original.encode()),
                "record_sha256": sha(pair),
            })
            if len(records) == COUNT:
                break
        questions.update(keys)
        answers.add(answer)

    content = b"".join(pairs)
    manifest = {
        "source": SOURCE,
        "prefix_bytes": PREFIX_BYTES,
        "prefix_sha256": PREFIX_SHA,
        # This field always describes the published model, even after a longer local rebuild.
        "calibration_sha256": CALIBRATION_SHA[PUBLISHED],
        "published_calibration_rows": PUBLISHED,
        "excluded_train_rows_inclusive_1_based": [1, EXCLUDED],
        "method": ("First eligible records in source order. Block query and original_question in "
                   "a shared set, also block duplicate responses. NFKC, casefold, collapse whitespace."),
        "num_records": len(records),
        "eval_sha256": sha(content),
        "records": records,
    }
    return {TEXT: content, MANIFEST: (json.dumps(manifest, indent=2) + "\n").encode()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify existing files without writing")
    parser.add_argument("--json", type=Path, help="Pinned source JSON or its first 32 MiB")
    parser.add_argument("--out", type=Path, default=DATA, help="Holdout directory (default: repo data/)")
    args = parser.parse_args()
    try:
        calibration = sha((DATA / "science_calibration.txt").read_bytes())
        if calibration not in CALIBRATION_SHA.values():
            parser.error("Unrecognized calibration. Recheck the split against your actual calibration rows.")
        if not args.check and any((args.out / name).exists() for name in EXPECTED):
            parser.error("Refusing to overwrite holdout files. Use --check or choose another --out directory.")

        replay = build(args.json) if args.json or not args.check else None
        for name, expected in EXPECTED.items():
            if replay and sha(replay[name]) != expected:
                parser.error(f"Regenerated {name} differs from the published split.")
            if args.check and sha((args.out / name).read_bytes()) != expected:
                parser.error(f"Checksum mismatch for {args.out / name}.")
        if not args.check:
            args.out.mkdir(parents=True, exist_ok=True)
            for name, data in replay.items():
                with (args.out / name).open("xb") as out:
                    out.write(data)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(f"{'Verified' if args.check else 'Created'} {COUNT} records and manifest in {args.out}.")


if __name__ == "__main__":
    main()
