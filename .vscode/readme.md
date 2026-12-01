# VS Code and compilation database

[Home](../readme.md) · [Installer flags](../install-files/readme.md) · [Core CMake options](../core/readme.md#cmake-targets-and-configuration)

Open the checkout in VS Code on the host that configured the build. On WSL, use the WSL extension to open the Linux checkout. Choose clangd or Microsoft's C/C++ extension and point it at `.vscode/compile_commands.json`.

## Generate or switch the database

The installer generates the editor database after a successful CMake configure. To activate a different configured build, run the command for your host:

```text
python IntelliSenseCompDB.py build-supernova-windows
python IntelliSenseCompDB.py build-supernova-linux
```

Use `--configure` to configure a new database or `--no-activate` to generate without switching the active one. The helper's `--help` lists compiler and platform overrides. Ninja builds use their original database in the build directory.

## Troubleshooting

- If no database exists, check that CMake configured a Ninja build and emitted `compile_commands.json`.
- If Windows paths appear in WSL diagnostics, regenerate with the Linux build directory from WSL.
- If SYCL headers are missing, activate the AdaptiveCpp build's database and check its compiler and prefix. See [AdaptiveCpp setup](../external/AdaptiveCpp.md).
