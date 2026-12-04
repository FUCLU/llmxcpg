"""Install the pinned Joern CLI and Java on the Linux Kaggle runtime."""
import json
import os
from pathlib import Path
import subprocess
import urllib.request
import zipfile

from reproduction.session import file_digest


def main():
    if os.name == "nt":
        raise RuntimeError("Run this setup on Kaggle/Linux, not Windows. It does not install system tools on your local PC.")
    homes = sorted(Path("/usr/lib/jvm").glob("java-21-openjdk*"))
    if not homes:
        subprocess.run(["apt-get", "update", "-qq"], check=True)
        subprocess.run(["apt-get", "install", "-y", "-qq", "openjdk-21-jdk-headless"], check=True)
        homes = sorted(Path("/usr/lib/jvm").glob("java-21-openjdk*"))
    if not homes:
        raise RuntimeError("JDK 21 was not installed.")
    os.environ["JAVA_HOME"] = str(homes[0])
    os.environ["PATH"] = str(homes[0] / "bin") + os.pathsep + os.environ["PATH"]
    target = Path("/tmp/llmxcpg_joern")
    executable = target / "joern-cli/joern"
    url = "https://github.com/joernio/joern/releases/download/v4.0.408/joern-cli.zip"
    if not executable.exists():
        target.mkdir(parents=True, exist_ok=True)
        archive_path = target / "joern-cli.zip"
        print("Downloading Joern 4.0.408", flush=True)
        urllib.request.urlretrieve(url, archive_path)
        with zipfile.ZipFile(archive_path) as archive:
            for info in archive.infolist():
                destination = (target / info.filename).resolve()
                if not destination.is_relative_to(target.resolve()):
                    raise ValueError("Unsafe path in Joern distribution.")
            archive.extractall(target)
            for info in archive.infolist():
                path = target / info.filename
                mode = info.external_attr >> 16
                if path.is_file() and mode:
                    path.chmod(mode & 0o777)
        if not executable.is_file():
            raise RuntimeError("Joern distribution layout changed; expected joern-cli/joern.")
        metadata = {"version": "4.0.408", "url": url,
                    "sha256": file_digest(archive_path), "java_home": str(homes[0])}
        (target / "installation.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    executable.chmod(executable.stat().st_mode | 0o111)
    print("JAVA_HOME:", homes[0], "\nJOERN:", executable)


if __name__ == "__main__":
    main()
