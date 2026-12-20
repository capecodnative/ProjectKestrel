# Run the same CR3 benchmark in a separate process with a private ONNX Runtime.
[CmdletBinding()]
param([switch]$Offline, [switch]$PrepareOnly, [ValidateRange(1,100)][int]$Repeat = 1,
      [ValidateRange(1,5)][int]$Prefetch = 3, [switch]$DisableTF32, [switch]$SamIO)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$build = Join-Path $root 'analyzer\build'
$python = Join-Path $build 'fp5-venv\Scripts\python.exe'
$decoder = Join-Path $build 'fp5-perf-decoder'
$wheels = Join-Path $build 'cuda-wheels'
$runtime = Join-Path $build 'cuda-1.25.1'
$oldPath = $env:PYTHONPATH
$oldData = $env:LOCALAPPDATA
$oldPrecision = $env:NVIDIA_TF32_OVERRIDE
$oldSamIO = $env:KESTREL_CUDA_SAM_IO
if (!(Test-Path -LiteralPath $python) -or !(Test-Path -LiteralPath $decoder)) {
    throw 'The FP5 build environment and corrected RAW decoder are required.'
}
if (!(Test-Path -LiteralPath "$runtime\ready.txt")) {
    if (!$Offline) {
        & $python -m pip download --only-binary=:all: -d $wheels 'onnxruntime-gpu[cuda,cudnn]==1.25.1'
        if ($LASTEXITCODE) { throw 'CUDA package download failed.' }
    }
    $ort = Join-Path $wheels 'onnxruntime_gpu-1.25.1-cp311-cp311-win_amd64.whl'
    if ((Get-FileHash -LiteralPath $ort).Hash -ne '5c2d00d7b62c098e5d0c720ae9e81dcb3143a4285516a43e39c4997fa9fcc1f3') {
        throw 'Unexpected ONNX Runtime wheel checksum.'
    }
    # Keep NumPy and the rest of the analysis stack identical to DirectML.
    $packages = @($ort) + @(Get-ChildItem -LiteralPath $wheels -Filter 'nvidia_*.whl' -File |
        ForEach-Object { $_.FullName })
    if ($packages.Count -lt 2) { throw 'Missing NVIDIA runtime wheels.' }
    & $python -m pip install --no-index --no-deps --target $runtime --upgrade @packages
    if ($LASTEXITCODE) { throw 'Isolated runtime install failed.' }
    Set-Content -LiteralPath "$runtime\ready.txt" -Value '1.25.1'
}
if ($PrepareOnly) { return }
try {
    $env:PYTHONPATH = "$runtime;$decoder"
    if ($DisableTF32) { $env:NVIDIA_TF32_OVERRIDE = '0' }
    if ($SamIO) { $env:KESTREL_CUDA_SAM_IO = '1' }
    $env:LOCALAPPDATA = (New-Item -ItemType Directory -Force -Path "$build\perf3-settings").FullName
    & $python -u "$PSScriptRoot\bench_subjects.py" "$root\test_imgs_single" "$root\test_imgs_multi" --cuda --repeat $Repeat --prefetch $Prefetch
    if ($LASTEXITCODE) { throw 'CUDA benchmark failed. Do not use partial timings.' }
} finally {
    $env:PYTHONPATH = $oldPath
    $env:LOCALAPPDATA = $oldData
    $env:NVIDIA_TF32_OVERRIDE = $oldPrecision
    $env:KESTREL_CUDA_SAM_IO = $oldSamIO
}
