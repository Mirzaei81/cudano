# cuda_gpt_pascal

This is the cuda_gpt_pascal project.

# Building and installing

See the [BUILDING](BUILDING.md) document.

## Configuring CUDA on Windows

The CMake configuration uses `where.exe nvcc` to locate CUDA in the `PATH` of
the PowerShell or Command Prompt session that runs CMake. This lets you choose
the toolkit per session without editing CMake files or setting a permanent
environment variable.

Before configuring, add the desired toolkit's `bin` directory to the current
PowerShell session (replace the version if needed):

```powershell
$env:Path = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6\bin;$env:Path"
where.exe nvcc
cmake -S . -B build
cmake --build build --config Release
```

`where.exe nvcc` should print the full path to the compiler CMake will use. If
you already configured `build` with a different CUDA toolkit, configure in a
new build directory or explicitly replace the cached compiler setting:

```powershell
cmake -S . -B build-cuda126 -DCMAKE_CUDA_COMPILER="C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6\bin\nvcc.exe"
```

Passing `CMAKE_CUDA_COMPILER` explicitly takes precedence over session PATH
discovery.

# Contributing

See the [CONTRIBUTING](CONTRIBUTING.md) document.

# Licensing

<!--
Please go to https://choosealicense.com/licenses/ and choose a license that
fits your needs. The recommended license for a project of this type is the
GNU AGPLv3.
-->
