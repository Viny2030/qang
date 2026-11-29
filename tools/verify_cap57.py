from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from qang import __version__, qprereg_v019, qv019_fronts
from qang.qfalsify import file_sha256, register

EXPECTED_CODE = "d4965293eda116e572fe6d21f90ea6766dc03b8d733c9c40c583d86b7646ce2d"
EXPECTED_V018 = "599700e9abc781a6dfbe6c534b550e0aa55c92331e38d679e67867ab49b7cee7"
EXPECTED_PAYLOADS = {
    "T01": "291fa74ffe0953521dd2f5b6feaecf24963813578fd3984dcb6253617076a84a",
    "T02": "6ee6090b071d1418af27a413bd433a1580777c77ee0481b5646f391f2992c013",
    "T03": "3f9cc67ebff0ad18c81256f138e2b350896d941689d2ade4f5b8ec2dbbadbf8f",
    "T04": "aa53c6dd8a5b05f5a29487130aa7ddfc63385efacc02b7bd2089dfae619ac1a6",
    "T05": "69caa3f5ea274f94e0bf3fe354adc36593b7ab6cfd9b707e9beb7004d519b816",
    "T06": "b2a9dc32da9df8ff73815a3eff03ffac79983e20f1f91618677fce47247e9deb",
    "T07": "e54f6cfe36427a9e3ae06f176d5ae3c7c7285484a04104fef6ba43e814b8c6fc",
    "T08": "39d7b2a75e30882f83648ee5ef8c8057c3dca174346200ee189e58e1071a8a79",
    "T09": "37e9ed08eae22c2bf246b75aaf490a88166e8adff63f4e3f9d76e4ce93937341",
    "T10": "e02f21780c5dc9b882772596d5c5626b25fe99111c5ecce3fe46f09f68b5ed91",
    "T11": "269c347a38d9931534d2a85a23ee6f08dfa1943183c82680aa8ea0b88e05b503",
    "T12": "87e2b3c40a6c42e9fe21dc4ccf6b26b5a93136bfbb58051b7da73d7959d46049",
    "T13": "12cf9de22cafa94c13388389f889bd2a79f65bc20f88267cc4777a1952880604",
    "T14": "1d56d3e7165a4ec8617b4322090f7507163067327bf0686955d1b95d2f2db706",
    "T15": "92d61028c57e368ffb001f2770cd8c9a7b29275bd4b9cb792a5f1e6c8e04f173",
    "T16": "ce276a4820d15f2aeaf76a33dde275d691df24ac36cd83431837708b616ce399",
    "T17": "d94f90a81ef6eb9e74ef53d5e9b01455d5ce34a237b2cbed4bf55ef642b56498",
    "T18": "6b2b7f793a69e356319b894dba9d5e078688618c8738cd3f3fbc0fe3aa3e817f",
    "T19": "b1e394c1153f569ca183ac24894e4c9cbfd450ca3938ad0b99a27f28b68a59ad",
    "T20": "32fc93c68e43faa87dca2709520130ed04451fd49b453bf2564a2ee713dd8b81",
    "T21": "6cf5c3418289ec02ff8d0320d7de8e13d486af41bda10eee2123752e3fdb7e4d",
    "T22": "b522a97bc40c1980421b25add6f2de6e7d04a3ece90ea8c05f47062518bebc62",
    "T23": "0aa90c55e2ce4c92af6436f91a20057aea2b3d40e7a664291d107e3407dcdfc9",
    "T24": "97a99d068c2bc0a3385c2e3a426fe74288c63223fbf3cb2837c3f55b4f81c85d",
    "T25": "320417b09cfbac70f427034ee3e6d5c0b622b602ca124ca47bf41f9168a2183d",
    "T26": "be471145a59155b48562c02b44dacfb0122c0d8467bd52fe71f9eb6c0c4d2ad6",
}
EXPECTED_FILES = {
    "qang/qaudit.py": "efaa975e0d423490a4936455124f9ecb18c2fe75e1921234fe427474fc30e486",
    "qang/qbayes_noniid.py": "d6092a74fd7511ea596af86c36f3112371d789b5c6c98dbdf35406ff8b93a5ef",
    "qang/qdemarc_rel.py": "543446518bdf10ccdcdb944e86edc1132c81998a28716bcbab7b85dcce11df47",
    "qang/qestim_nonlinear.py": "c0c413e021addd1453201995923ac04240b7d0cc10ec0dcc392e25c63cc609d6",
    "qang/qneutrino_uhe.py": "4f6bd469fb4022288529265102a78cf5fe9048675b1f61cddde2c32f4374d078",
    "qang/qprereg_v019.py": EXPECTED_CODE,
    "qang/qtwostream.py": "60a0aef09c18c37f82e99b708400e71685246735730140ddfc17f08a2ec7c385",
    "qang/qv019_fronts.py": "a68e0c2dc1a275a7004201917cfa23eb5a82e5b66cf3e8e269bbc401c7e758d6",
    "tests/test_qprereg_v019.py": "353c2a29b3059721a4162e041c70a8f4a8affc468bd6eeeb270ffddf2a7d603e",
    "tests/test_qresearch_v019.py": "50c9527eb28ca44aebc6db70ef9bf799d8a0d0534e185dd1730cc28eab63f134",
    "tests/test_qv019_fronts.py": "f7e21df5d3d25b32733215444919be87f6721d4155b8b76baa64cb47f0b896b8",
    "tools/verify_v019.py": "ac517b74e188263cbe1182f77ac7291752f4d0580c54500bcddac519a198bf9e",
}
INDEX_HEADING = re.compile(r"^### (?:Capítulo|Chapter) (\d+)\.", re.MULTILINE)


def check() -> list[str]:
    errors = []
    expected_topics = tuple(f"T{index:02d}" for index in range(1, 27))
    if tuple(qprereg_v019.topics()) != expected_topics:
        errors.append("v019 topics are not T01-T26")
    if __version__ != "0.19.0":
        errors.append(f"version is {__version__}, expected 0.19.0")
    if file_sha256(str(ROOT / "qang/qprereg_v018.py")) != EXPECTED_V018:
        errors.append("v018 frozen digest changed")
    for topic, digest in EXPECTED_PAYLOADS.items():
        payload = qprereg_v019.prediction(topic)
        if register(payload) != digest:
            errors.append(f"{topic}: payload digest changed")
        if payload["direction"] not in {"gain", "no_gain", "against"}:
            errors.append(f"{topic}: invalid direction")
        if payload["control_offset_qga"] != 50 or payload["alpha"] != 0.05:
            errors.append(f"{topic}: control or alpha changed")
    if qprereg_v019.prediction("T24")["n_total"] != 10000000:
        errors.append("T24 n_total is not 10000000")
    if set(qv019_fronts.FRONT_FUNCS) != set(expected_topics) - {"T01", "T02", "T08", "T12", "T20", "T26"}:
        errors.append("FRONT_FUNCS does not cover the remaining twenty topics")
    prereg_lines = [line.split() for line in (ROOT / "examples/data/v019.prereg").read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(prereg_lines) != 26:
        errors.append(f"v019 prereg has {len(prereg_lines)} rows, expected 26")
    for row in prereg_lines:
        if len(row) != 5 or row[0] not in EXPECTED_PAYLOADS:
            errors.append(f"malformed prereg row {row[:1]}")
            continue
        if row[1] != EXPECTED_PAYLOADS[row[0]]:
            errors.append(f"{row[0]}: prereg payload digest mismatch")
        if row[2] != EXPECTED_CODE or row[3] != "qang/qprereg_v019.py":
            errors.append(f"{row[0]}: prereg code reference mismatch")
    manifest_lines = [line.split() for line in (ROOT / "examples/data/v019.manifest").read_text(encoding="utf-8").splitlines() if line.strip()]
    manifest = {row[0]: row[1] for row in manifest_lines if len(row) == 2}
    if manifest != EXPECTED_FILES:
        errors.append("v019 manifest does not match the expected twelve artifacts")
    for relpath, digest in EXPECTED_FILES.items():
        if file_sha256(str(ROOT / relpath)) != digest:
            errors.append(f"{relpath}: artifact digest changed")
    for relpath in ("pyproject.toml", "qang/__init__.py", ".zenodo.json", "CITATION.cff"):
        if "0.19.0" not in (ROOT / relpath).read_text(encoding="utf-8"):
            errors.append(f"{relpath}: missing 0.19.0")
    from check_indices import check as check_index

    errors.extend(check_index())
    for lang in ("es", "en"):
        index = (ROOT / "book" / f"INDICE_MAESTRO_{lang.upper()}.md").read_text(encoding="utf-8")
        indexed = {int(number) for number in INDEX_HEADING.findall(index)}
        missing = sorted(set(range(51, 60)) - indexed)
        if missing:
            errors.append(f"{lang}: index missing chapters {missing}")
        for number in (57, 58, 59):
            chapter = ROOT / "book" / lang / f"qjax{number}.qmd"
            anchor = f"qjax{number}-en" if lang == "en" else f"qjax{number}"
            if not chapter.exists() or anchor not in chapter.read_text(encoding="utf-8"):
                errors.append(f"{lang}: qjax{number} missing or unanchored")
        appendix = ROOT / "book" / lang / ("apendice_j.qmd" if lang == "es" else "appendix_j.qmd")
        text = appendix.read_text(encoding="utf-8") if appendix.exists() else ""
        for topic, digest in EXPECTED_PAYLOADS.items():
            if f"| {topic} |" not in text or digest not in text:
                errors.append(f"{lang}: appendix J missing {topic}")
        for row_id in ("H57.1", "H58.1", "H59.1"):
            if row_id not in (ROOT / "book" / lang / "qjax57.qmd").read_text(encoding="utf-8") + (ROOT / "book" / lang / "qjax58.qmd").read_text(encoding="utf-8") + (ROOT / "book" / lang / "qjax59.qmd").read_text(encoding="utf-8"):
                errors.append(f"{lang}: appendix H row {row_id} missing")
    return errors


def main() -> int:
    errors = check()
    if errors:
        for error in errors:
            print(f"ERROR: {error}")
        return 1
    print(f"cap57: OK ({len(EXPECTED_PAYLOADS)} payloads, {len(EXPECTED_FILES)} artifacts, index 51-59)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
