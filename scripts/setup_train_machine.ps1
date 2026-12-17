[CmdletBinding()]
param(
    [string]$Python = 'py',
    [string]$CudaIndex = 'https://download.pytorch.org/whl/cu126'
)
$ErrorActionPreference = 'Stop'
Push-Location (Split-Path -Parent $PSScriptRoot)
try {
    $venv = '.\.venv\Scripts\python.exe'
    if (-not (Test-Path -LiteralPath $venv)) {
        if ($Python -eq 'py') {
            & py -3 -m venv .venv
        } else {
            & $Python -m venv .venv
        }
        if ($LASTEXITCODE) { throw 'Python venv creation failed' }
    }
    & $venv -m pip install --upgrade pip
    if ($LASTEXITCODE) { throw 'pip upgrade failed' }
    & $venv -m pip install --upgrade 'torch>=2.6' --index-url $CudaIndex
    if ($LASTEXITCODE) { throw 'CUDA PyTorch installation failed' }
    & $venv -m pip install -e '.[rl,test]'
    if ($LASTEXITCODE) { throw 'Project installation failed' }
    & $venv -c "import torch; print(torch.__version__, torch.version.cuda); assert torch.cuda.is_available(), 'CUDA unavailable'; print(torch.cuda.get_device_name(0)); print(torch.ones(1, device='cuda'))"
    if ($LASTEXITCODE) { throw 'Check NVIDIA driver and CUDA wheel compatibility' }
} finally {
    Pop-Location
}
