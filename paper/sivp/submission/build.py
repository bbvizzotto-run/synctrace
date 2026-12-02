"""Compile, package and audit a submission candidate without submitting it."""

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
REVISED = HERE.parent / "revised"
BUILD = ROOT / "experiments/workspaces/paper_build/submission_candidate"


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compile_tex(executable, source, directory, output, style_path=None):
    output.mkdir(parents=True, exist_ok=True)
    environment = os.environ.copy()
    if style_path:
        # Current-directory inputs must take precedence over the archived draft.
        environment["TEXINPUTS"] = "." + os.pathsep + str(style_path) + os.pathsep
    for _ in range(2):
        with (output / (source.stem + "_build.log")).open("w") as stream:
            subprocess.run([executable, "-interaction=nonstopmode", "-halt-on-error",
                            "-output-directory=" + str(output), str(source)], cwd=directory,
                           env=environment, stdout=stream, stderr=subprocess.STDOUT, check=True)
    log = (output / (source.stem + "_build.log")).read_text()
    if any(word in log for word in ("undefined", "Overfull", "Warning:")):
        raise ValueError(f"unresolved LaTeX warning in {source.name}; inspect {output}")
    target = output / (source.stem + ".pdf")
    text = subprocess.run(["pdftotext", "-layout", str(target), "-"], check=True,
                          capture_output=True, text=True).stdout
    return target, text


def archive(path, files):
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as target:
        for name, data in sorted(files.items()):
            if "/" in name or Path(name).suffix in {".pt", ".mp4", ".avi", ".wav"}:
                raise ValueError("source package must be flat and contain no weights or media")
            info = zipfile.ZipInfo(name, date_time=(2026, 12, 2, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            target.writestr(info, data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdflatex", default=str(ROOT / "experiments/workspaces/paper_build/texlive/.TinyTeX/bin/x86_64-linux/pdflatex"))
    args = parser.parse_args()
    # Preserve argv[0]: pdfLaTeX may be a symlink whose basename selects format.
    pdflatex = os.path.abspath(args.pdflatex)
    BUILD.mkdir(parents=True, exist_ok=True)
    source = (HERE / "main.tex").read_text()
    if "Working draft" in source or "must be checked before submission" in source:
        raise ValueError("editorial draft labels remain in the candidate")
    cited = {key for group in re.findall(r"\\cite\{([^}]+)\}", source) for key in group.split(",")}
    references = set(re.findall(r"\\bibitem\{([^}]+)\}", source))
    if cited != references:
        raise ValueError("cited/listed references differ")
    evidence = json.loads((REVISED / "evidence_manifest.json").read_text())
    for name, expected in evidence["sources"].items():
        if sha256(ROOT / "experiments/results" / name) != expected:
            raise ValueError("underlying experimental evidence changed")
    for name, expected in evidence["outputs"].items():
        if sha256(REVISED / "generated" / name) != expected:
            raise ValueError("shared manuscript asset changed")
    manuscript, text = compile_tex(pdflatex, HERE / "main.tex", HERE, BUILD / "main", REVISED)
    pages = [page for page in text.split("\f") if page.strip()]
    references_page = next(i + 1 for i, page in enumerate(pages) if "References" in page)
    if len(pages) > 10 or (len(pages) == 10 and references_page > 9):
        raise ValueError("candidate does not satisfy conservative total-page rule")
    if "Working draft" in text or "RQ1" not in text or "NumPy" not in text:
        raise ValueError("wrong manuscript version was compiled")
    supplement, _ = compile_tex(pdflatex, HERE / "supplement.tex", HERE, BUILD / "supplement")
    shutil.copy2(manuscript, HERE / "manuscript_submission_candidate.pdf")
    shutil.copy2(supplement, HERE / "supplementary_material.pdf")
    files = {"main.tex": source.replace("../revised/generated/", "").encode(),
             "authors.tex": (HERE / "authors.tex").read_bytes(), "sn-jnl.cls": (REVISED / "sn-jnl.cls").read_bytes()}
    for path in (REVISED / "generated").iterdir():
        files[path.name] = path.read_bytes()
    source_zip = HERE.parent / "synctrace_sivp_sources_20261202.zip"
    archive(source_zip, files)
    package_check = BUILD / "flat_package"
    package_check.mkdir(exist_ok=True)
    for name, data in files.items():
        (package_check / name).write_bytes(data)
    _, flat_text = compile_tex(pdflatex, package_check / "main.tex", package_check, BUILD / "flat_pdf")
    if flat_text != text:
        raise ValueError("flat source package does not reproduce manuscript text")
    numerical_files = {path.name: path.read_bytes() for path in (HERE / "analysis").iterdir()
                       if path.is_file() and path.suffix in {".csv", ".json", ".md", ".py"}
                       and path.name != "export_external_scores.py"}
    numerical_zip = HERE.parent / "synctrace_sivp_numerical_companion_20261202.zip"
    archive(numerical_zip, numerical_files)
    numerical_check = BUILD / "numerical_package"
    numerical_check.mkdir(exist_ok=True)
    for name, data in numerical_files.items():
        (numerical_check / name).write_bytes(data)
    process = subprocess.run([sys.executable, str(numerical_check / "reproduce_external.py")],
                             check=True, capture_output=True, text=True)
    (BUILD / "statistical_reproduction.log").write_text(process.stdout)
    if "PASS:" not in process.stdout:
        raise ValueError("numerical package did not validate its statistics")
    abstract = re.search(r"\\abstract\{(.*?)\}\n", source, re.DOTALL).group(1)
    keywords = re.search(r"\\keywords\{(.*?)\}", source, re.DOTALL).group(1).split(",")
    if not 150 <= len(abstract.split()) <= 250 or not 4 <= len(keywords) <= 6:
        raise ValueError("abstract or keyword count outside journal requirements")
    result = {"status": "technically_validated_candidate_not_submitted", "pages_total": len(pages),
              "references_start_page": references_page, "abstract_words": len(abstract.split()),
              "keywords": len(keywords), "references_all_cited": len(references), "figures": 2, "tables": 3,
              "latex_warnings": 0, "overfull_boxes": 0, "flat_package_text_matches": True,
              "numerical_package_reproduces_external_results": True,
              "main_tex_sha256": sha256(HERE / "main.tex"),
              "manuscript_sha256": sha256(HERE / "manuscript_submission_candidate.pdf"),
              "supplement_sha256": sha256(HERE / "supplementary_material.pdf"),
              "source_zip_sha256": sha256(source_zip), "numerical_zip_sha256": sha256(numerical_zip),
              "human_submission_confirmations": "see_readiness_and_submission_fields_not_inferred"}
    (HERE / "build_validation.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
