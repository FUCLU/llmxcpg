"""Exercise real CPG import, paths, interacters and backward slicing before loading Q."""
import argparse
from pathlib import Path
import tempfile

from reproduction.pipeline import construct_slice, joern_script, read_json, run_joern


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--joern", required=True)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="llmxcpg-joern-check-") as tmp:
        directory = Path(tmp)
        source = directory / "source"
        source.mkdir()
        code = '#include <string.h>\nvoid copy(char *input) {\n  char buffer[8];\n  strcpy(buffer, input);\n}\n'
        (source / "probe.c").write_text(code, encoding="utf-8")
        queries = ['val source = cpg.method.nameExact("copy").parameter.nameExact("input").l',
                   'val sink = cpg.call.nameExact("strcpy").argument(2).l',
                   'sink.iterator.reachableByFlows(source.iterator).l']
        output = directory / "paths.json"
        script = directory / "check.sc"
        script.write_text(joern_script(source, queries, output), encoding="utf-8")
        log = directory / "joern.log"
        try:
            run_joern([str(Path(args.joern).resolve()), "-J-Xmx3G", "--script", str(script)], directory, log, 600)
            paths = read_json(output)
            assert paths, "Probe produced no real dataflow paths."
            assert all(path["interacters"] and path["slice_nodes"] for path in paths)
            assert all(construct_slice(code, path)[0] for path in paths)
        except Exception:
            if log.exists():
                print(log.read_text(encoding="utf-8", errors="replace"))
            raise
    print("PASS: real Joern CPG + reachableByFlows + interacters + backward slice. No LLM used in this installation check.")


if __name__ == "__main__":
    main()
