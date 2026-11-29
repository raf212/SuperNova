#!/usr/bin/env python3
"""Generate clangd commands from an existing SuperNova CMake build.

    python install-files/build-IntelliSenseCompDB.py
    python install-files/build-IntelliSenseCompDB.py "x"

Paths are relative to the repository root. The default directory is
build-supernova-windows, build-supernova-linux or build-acpp-macos.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import ntpath
import os
import re
import shlex
import shutil
import sys
import tempfile
from pathlib import Path, PureWindowsPath

from supernova_install.adaptivecpp import prefix_of
from supernova_install.common import HOST, ROOT, InstallError, build_path, read_cache, root_path
from supernova_install.toolchain import windows_environment

# Quoted includes are resolved relative to the ORIGINAL header, not the
# generated location. This matters for SuperNova's ../Runtime/... includes.
QUOTED_INCLUDE = re.compile(r'(^[ \t]*#[ \t]*include[ \t]*)"([^"\r\n]+)"', re.MULTILINE)
TPP_SUFFIXES = {".tpp"}
DRIVER = re.compile(r"^(?:(?:[a-z0-9_.]+-)*(?:clang(?:\+\+|-cl)?|gcc|g\+\+|cc|c\+\+)(?:-[0-9.]+)?|cl)(?:\.exe)?$", re.I)
CL_DRIVER = {"cl", "cl.exe", "clang-cl", "clang-cl.exe"}


def windows_split(command: str) -> list[str]:
    """Split CMake/MSVC Windows command lines without POSIX backslash escaping.

    Follows MS CRT argument quoting: 2n backslashes before a quote produce
    n backslashes and toggle quoting; 2n+1 produce n and a literal quote.
    """
    out: list[str] = []
    i = 0
    n = len(command)
    while i < n:
        while i < n and command[i] in " \t\r\n":
            i += 1
        if i == n:
            break
        chars = []
        quoted = False
        while i < n:
            if command[i] in " \t\r\n" and not quoted:
                break
            if command[i] == "\\":
                start = i
                while i < n and command[i] == "\\":
                    i += 1
                slash_count = i - start
                if i < n and command[i] == '"':
                    chars.append("\\" * (slash_count // 2))
                    if slash_count % 2:
                        chars.append('"')
                        i += 1
                    elif quoted and i + 1 < n and command[i + 1] == '"':
                        chars.append('"')
                        i += 2
                    else:
                        quoted = not quoted
                        i += 1
                else:
                    chars.append("\\" * slash_count)
                continue
            if command[i] == '"':
                if quoted and i + 1 < n and command[i + 1] == '"':
                    chars.append('"')
                    i += 2
                else:
                    quoted = not quoted
                    i += 1
                continue
            chars.append(command[i])
            i += 1
        out.append("".join(chars))
    return out


def arguments_of(entry: dict, platform: str) -> list[str]:
    if isinstance(entry.get("arguments"), list):
        return [str(arg) for arg in entry["arguments"]]
    command = entry.get("command")
    if not isinstance(command, str):
        raise ValueError(f"Missing 'arguments' or 'command' for {entry.get('file')}")
    return windows_split(command) if platform == "windows" else shlex.split(command)


def basename(path: str, platform: str) -> str:
    return ntpath.basename(path) if platform == "windows" else os.path.basename(path)


def normpath(path: str, platform: str) -> str:
    if platform == "windows":
        return ntpath.normcase(ntpath.normpath(path.replace("/", "\\")))
    return os.path.normpath(path)


def compiler_start(args: list[str], platform: str) -> int:
    candidates = [i for i, arg in enumerate(args)
                  if DRIVER.fullmatch(basename(arg, platform))]
    if not candidates:
        raise ValueError(f"No supported C++ compiler in: {args[:5]}")
    # An AdaptiveCpp launcher may mention clang++ earlier as an argument and
    # then launch it again. The last complete driver token is the real one.
    # Exclude later driver-looking flag values in ordinary compiler commands.
    return 0 if candidates[0] == 0 else candidates[-1]


def cl_style(args: list[str], platform: str) -> bool:
    name = basename(args[0], platform).lower()
    return (name in CL_DRIVER or name.startswith("clang-cl-") or
            "--driver-mode=cl" in args[1:])


def convert_entry(entry: dict, platform: str, clang: str | None) -> tuple[dict, bool, bool]:
    args = arguments_of(entry, platform)
    if not args:
        raise ValueError(f"Empty compiler command for {entry.get('file')}")
    start = compiler_start(args, platform)
    args = args[start:]
    was_cl = basename(args[0], platform).lower() in {"cl", "cl.exe"}
    if was_cl:
        # clangd supports the clang-cl driver mode. Crucially, just changing
        # cl.exe to clang++.exe WITHOUT this flag misinterprets /TP, /D, /I etc.
        if platform != "windows":
            raise ValueError("MSVC cl.exe commands are only supported on Windows")
        if not clang:
            raise ValueError("MSVC commands need clang-cl or clang++. Install LLVM and "
                             "add it to PATH, or pass --clang PATH.")
        if "clang-cl" in basename(clang, platform).lower():
            args = [clang, *args[1:]]
        else:
            args = [clang, "--driver-mode=cl", *args[1:]]

    result = {k: v for k, v in entry.items() if k not in {"command", "arguments"}}
    result["arguments"] = args
    return result, start > 0, was_cl


def source_argument_index(args: list[str], entry: dict, platform: str) -> int:
    filename = str(entry["file"])
    target = normpath(filename, platform)
    base = basename(filename, platform).lower()
    matches = [i for i, arg in enumerate(args)
               if normpath(arg, platform) == target]
    if len(matches) == 1:
        return matches[0]
    # CMake can spell the source path relative to the entry's working directory.
    directory = str(entry.get("directory", ""))
    candidate = []
    for i, arg in enumerate(args):
        if basename(arg, platform).lower() != base:
            continue
        absolute = (ntpath.join(directory, arg) if platform == "windows"
                    else os.path.join(directory, arg))
        if normpath(absolute, platform) == target:
            candidate.append(i)
    if len(candidate) == 1:
        return candidate[0]
    raise ValueError(f"Cannot locate unique source argument for {filename}")


def find_owners(root: Path) -> dict[Path, tuple[Path, str]]:
    headers = root / "core" / "headers"
    owners: dict[Path, tuple[Path, str]] = {}
    for header in sorted(headers.rglob("*.hpp")):
        original = header.read_text(encoding="utf-8-sig")
        matches: list[Path] = []
        for match in QUOTED_INCLUDE.finditer(original):
            include = match.group(2)
            if PureWindowsPath(include).suffix.lower() not in TPP_SUFFIXES:
                continue
            # Include directives in the checked-in source use forward slashes.
            tpp = (header.parent / include.replace("\\", "/")).resolve()
            if not tpp.is_file():
                raise ValueError(f"Header {header} references missing template {include}")
            if tpp in owners or tpp in matches:
                raise ValueError(f"Template {tpp} has multiple owners")
            matches.append(tpp)
        # Each owner prelude is a copy of its complete header EXCEPT the one
        # self-inclusion being analyzed, and with local includes rebased.
        for tpp in matches:
            def rewrite(match: re.Match[str]) -> str:
                name = match.group(2)
                path = (header.parent / name.replace("\\", "/")).resolve()
                if path == tpp:
                    # Preserve line structure; don't accidentally alter a whole
                    # #if section or invent definitions.
                    return match.group(1) + '"__SUPERNOVA_CLANGD_SELF_INCLUDE_REMOVED__"'  # replaced below
                if path.is_file():
                    return match.group(1) + '"' + path.as_posix() + '"'
                return match.group(0)
            prelude = QUOTED_INCLUDE.sub(rewrite, original)
            # Replace only the synthetic target include directive with a blank
            # (not an invalid include). Keep the newline for useful diagnostics.
            prelude = re.sub(
                r'^[ \t]*#[ \t]*include[ \t]*"__SUPERNOVA_CLANGD_SELF_INCLUDE_REMOVED__"[^\r\n]*',
                '// clangd: owning template supplied as main file',
                prelude, flags=re.MULTILINE,
            )
            owners[tpp] = header, prelude
    return owners


def pick_source(sources: list[dict], root: Path, header: Path, platform: str) -> dict:
    headers = root / "core" / "headers"
    rel = header.relative_to(headers)
    expected = root / "core" / "src" / rel.with_suffix(".cpp")
    # The nearest target, where possible, has the same defines/includes as the
    # original header owner. In particular SuperNova's numerics need ACPP flags.
    exact = [e for e in sources if normpath(str(e["file"]), platform) ==
             normpath(str(expected), platform)]
    if exact:
        return exact[0]
    sibling = [e for e in sources if normpath(str(e["file"]), platform).rsplit("\\" if platform == "windows" else "/", 1)[0] ==
               normpath(str(expected.parent), platform)]
    if sibling:
        return next((e for e in sibling if basename(str(e["file"]), platform).lower() ==
                     "numericalresedency.cpp"), sibling[0])
    raise ValueError(f"No matching or same-directory .cpp command for {header}; cannot infer flags safely")


def make_tpp_entry(base: dict, tpp: Path, prelude: Path,
                   platform: str) -> dict:
    args = list(base["arguments"])
    idx = source_argument_index(args, base, platform)
    args.pop(idx)
    # The output/dep-file settings of the original .cpp are inappropriate for
    # a stand-alone clangd syntax view of a template definition file.
    stripped: list[str] = []
    uses_cl = cl_style(args, platform)
    i = 0
    while i < len(args):
        a = args[i]
        if a in {"-o", "-MF", "-MT", "-MQ", "-MJ"} and i + 1 < len(args):
            i += 2
            continue
        if uses_cl and re.match(r"^/(?:Fo|Fd|Fe|Fi)(?:.*)$", a):
            # /FI (force include) differs from /Fi (preprocess output).
            i += 2 if a in {"/Fo", "/Fd", "/Fe", "/Fi"} and i + 1 < len(args) else 1
            continue
        stripped.append(a)
        i += 1
    args = stripped
    if uses_cl:
        args += ["/TP", "/FI" + str(prelude), str(tpp)]
    else:
        # Force parsing templates as C++ even though .tpp is not a built-in
        # language extension in clang/clangd.
        args += ["-x", "c++", "-include", str(prelude), str(tpp)]
    return {"directory": base["directory"], "file": str(tpp), "arguments": args}


def atomic_write(path: Path, contents: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=f".{path.name}-", dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(contents)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def editor_clang(explicit, build, root, platform):
    if explicit:
        candidate = root_path(explicit, root)
        if candidate.is_file():
            return str(candidate)
        raise ValueError(f"Requested editor Clang does not exist: {candidate}")
    if platform != "windows":
        return None
    directory = read_cache(build).get("AdaptiveCpp_DIR")
    prefixes = [prefix_of(Path(directory))] if directory else []
    for prefix in prefixes:
        if prefix:
            for name in ("clang-cl.exe", "clang++.exe"):
                candidate = prefix / "bin" / name
                if candidate.is_file():
                    return str(candidate)
    return shutil.which("clang-cl") or shutil.which("clang++")


def add_windows_sdk_paths(entries):
    # clangd is often started by a GUI that has not run vcvars64. Record
    # the SDK include directories from the build environment explicitly.
    affected = [entry for entry in entries
                if basename(entry["arguments"][0], "windows").lower().startswith("clang")]
    if not affected:
        return
    try:
        include = windows_environment(os.environ.copy()).get("INCLUDE", "")
    except InstallError as error:
        print(f"WARNING: Could not resolve MSVC/SDK include directories. {error}", file=sys.stderr)
        return
    paths = [path for path in dict.fromkeys(include.split(";")) if path and Path(path).is_dir()]
    for entry in affected:
        args = entry["arguments"]
        flag = "-imsvc" if cl_style(args, "windows") else "-isystem"
        args.extend(value for path in paths for value in (flag, path))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("directory", nargs="?", help="Build directory containing compile_commands.json")
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--platform", choices=("auto", "windows", "linux", "macos"), default="auto")
    parser.add_argument("--clang", help="Clang path for converting MSVC compiler commands")
    parser.add_argument("--no-activate", action="store_true", help="Do not update .vscode/compile_commands.json")
    opts = parser.parse_args()
    root = opts.root.resolve()
    platform = HOST if opts.platform == "auto" else opts.platform
    if platform not in {"linux", "macos", "windows"}:
        raise ValueError(f"Unsupported platform: {platform}")
    build = build_path(opts.directory, platform, root)
    original = build / "compile_commands.json"
    if build == build_path(None, platform, root):
        editor_name = f"build-supernova-{platform}"
    else:
        digest = hashlib.sha256(str(build).encode("utf-8")).hexdigest()[:10]
        editor_name = f"{platform}-{build.name}-{digest}"
    generated_dir = root / ".vscode" / f"{editor_name}-intellisense"
    generated = generated_dir / "compile_commands.json"
    active = root / ".vscode" / "compile_commands.json"
    if original.resolve() in {active.resolve(), generated.resolve()}:
        raise ValueError("Choose the CMake build directory, not an editor output directory.")
    if not original.is_file():
        raise ValueError(f"Missing {original}\nConfigure SuperNova with Ninja and -DCMAKE_EXPORT_COMPILE_COMMANDS=ON first.")
    database = json.loads(original.read_text(encoding="utf-8-sig"))
    if not isinstance(database, list) or not database:
        raise ValueError(f"Compilation database must be a non-empty list: {original}")
    clang = editor_clang(opts.clang, build, root, platform)
    sources: list[dict] = []
    unwrapped = 0
    msvc = 0
    for original_entry in database:
        if not isinstance(original_entry, dict) or not isinstance(original_entry.get("file"), str):
            raise ValueError("A compilation database entry is not a valid object")
        if PureWindowsPath(original_entry["file"]).suffix.lower() in TPP_SUFFIXES:
            continue  # Ignore old artificial .tpp entries, recreate accurately.
        if not isinstance(original_entry.get("directory"), str):
            raise ValueError(f"Missing working directory for {original_entry['file']}")
        entry, removed, cl = convert_entry(original_entry, platform, clang)
        if platform == HOST and not Path(entry["file"]).is_absolute():
            entry["file"] = str((Path(entry["directory"]) / entry["file"]).resolve())
        unwrapped += int(removed)
        msvc += int(cl)
        sources.append(entry)
    if not sources:
        raise ValueError(f"No C++ compiler commands in {original}")
    if platform == HOST == "windows":
        add_windows_sdk_paths(sources)
    owners = find_owners(root)
    if not owners:
        raise ValueError(f"No header-owned .tpp files found below {root / 'core/headers'}")
    generated_entries = []
    for tpp, (header, contents) in sorted(owners.items()):
        base = pick_source(sources, root, header, platform)
        owner = header.relative_to(root / "core" / "headers")
        digest = hashlib.sha256(str(tpp).encode("utf-8")).hexdigest()[:10]
        prelude = generated_dir / "_tpp_declaration_preambles" / owner.parent / f"{owner.stem}-{digest}.hpp"
        generated_entries.append(make_tpp_entry(base, tpp, prelude, platform))
        atomic_write(prelude, "// Generated for clangd only.\n" + contents)

    output = json.dumps(sources + generated_entries, indent=2, ensure_ascii=False) + "\n"
    atomic_write(generated, output)
    if not opts.no_activate:
        atomic_write(active, output)
    print(f"Platform                : {platform}")
    print(f"Source build DB         : {original} (unchanged)")
    print(f"Editor compilation DB   : {generated}")
    print(f"Normal compile commands : {len(sources)}")
    print(f"Template .tpp commands  : {len(generated_entries)}")
    print(f"Launcher prefixes       : {unwrapped}")
    print(f"MSVC -> clang-cl mode   : {msvc}")
    print(f"Active editor DB        : {'untouched' if opts.no_activate else root / '.vscode/compile_commands.json'}")
    if msvc:
        print("WARNING: Input DB uses MSVC cl.exe; consider reconfiguring the CMake build ",
              "with AdaptiveCpp clang++.exe so SYCL defines/flags are accurate.", file=sys.stderr)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        sys.exit(1)
