# SuperNova editor setup — VS Code and IntelliSense

[Home](../readme.md) · [Installer reference](../install-files/readme.md) · [Tests](../core/tests/readme.md)

The editor database is machine-local: it contains real compiler, SDK, include,
source and working-directory paths. Do not copy it between Windows and WSL or
between checkouts. The Python generator and workspace settings are portable.

From the repository root, generate a native CPU + Boost.Test editor configuration
without compiling SuperNova (CMake and a C++20 compiler are still required):

```bash
python IntelliSenseCompDB.py editor-build --configure
```

This calls the normal installer in `--build-tests --check` mode, then creates
the active `.vscode/compile_commands.json`. Boost headers are reused or downloaded
by CMake; no Boost binaries are installed. A folder name is relative to the
checkout, even when invoked from another working directory.

For an AdaptiveCpp build, pass installer options after `--`:

```bash
python IntelliSenseCompDB.py editor-acpp --configure -- --cpu-acpp --gpu-acpp
python IntelliSenseCompDB.py editor-cuda --configure -- --backend cuda
```

The requested device probes must pass. To reuse an existing installation,
supply `--acpp-prefix PATH` after `--`. Add `--no-fetch-boost` after `--` for
offline configuration with existing Boost headers. Use a new folder if the
compiler changes. For a oneMath build, generate the database from the configured build
folder. The generator checks the installed oneMath headers in the core compiler commands. For a missing package see the [oneMath guide](../external/onemath.md#troubleshoot-onemath).
For an existing matching build, regenerate without configuring:

```bash
python IntelliSenseCompDB.py editor-build
python IntelliSenseCompDB.py editor-build --no-activate
```

With no directory the tool uses `build-supernova-windows`,
`build-supernova-linux`, or `build-supernova-macos`. The direct script
`install-files/IntelliSenseCompDB.py` accepts the same arguments.
The normal installer also refreshes the database after successful configuration,
including `--check`, unless `--no-intellisense` is supplied.

Each build has a separate editor snapshot under `.vscode/*-intellisense/`,
including the generated `.tpp` preambles. Only the active database is used by
the workspace settings. Switching configurations replaces it, unless
`--no-activate` is supplied. The original CMake database is never changed.
Test commands retain the real Boost include root, test header root and
definitions from CMake. A production-only build intentionally has no test
commands. The generator rejects foreign/stale CMake cache paths instead of
guessing replacements.

Open the repository root in VS Code on the same OS that configured the build.
For WSL, open it using Remote - WSL (`code .` from WSL). The repository workspace settings
select clangd and disable Microsoft's competing C++ language engine. Install
clangd on that host, then run **clangd: Restart language server** after switching
builds. If you prefer Microsoft's C/C++ extension, disable clangd for the
workspace and change `C_Cpp.intelliSenseEngine` to `default`; its configuration
points to the same active database. A separate Clang executable is optional
for MSVC commands; `--clang PATH` can explicitly select one. Nonstandard
compiler installations may need a local clangd `--query-driver` allowlist for
the exact trusted compiler.

Generated database files and template preambles should not be committed.
`.vscode/.gitignore` ignores new generated files; if these files are already
tracked, remove them from the Git index separately without deleting your
local copies. Keep workspace settings tracked.

## Generator arguments

| Option | Meaning |
| --- | --- |
| `directory` | Existing or new CMake build folder, relative to repo root or absolute. |
| `--configure` | Configure a test-enabled local build before generating editor commands. |
| `--no-activate` | Preserve the current active database; write only the per-build snapshot. |
| `--clang PATH` | Select the local editor Clang executable. |
| `--root PATH` | Explicit checkout root (advanced; use the wrapper from that checkout normally). |
| `--platform auto/windows/linux/macos` | Default auto; explicit platform must match the host. |
| `--` | With `--configure`, forward subsequent installer options. |
| `--help` | Show generator usage. |

## Troubleshooting

| Symptom | Action |
| --- | --- |
| `StaticAsserts.hpp` or Boost headers not found | Generate with `--configure` or use an existing test-enabled build; confirm the active database contains test entries. |
| Wrong platform, compiler or missing local source | Regenerate on the host running VS Code using a new local build directory. Do not edit absolute paths by hand. |
| `.tpp` errors | Use the generated editor database, not the raw CMake database. Inspect the owning header and generated preamble. |
| Duplicate squiggles | Enable just one C++ language engine. |
| Stale diagnostics | Check clangd output for the selected compilation database; restart language server. |
| Windows and WSL share checkout | Each OS needs separate build folders. The shared active database represents only one host at a time. Regenerate on switching hosts; do not use it concurrently. |

For binding source IntelliSense, configure a binding-enabled build using the [bindings guide](../core/bindings/readme.md), then select that build in the generator. The editor uses the actual compiler flags, not a manually assembled global include list. A configuration that excludes tests/bindings cannot provide their real compile commands.
