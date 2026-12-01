param(
    [switch]$SkipPackages,
    [string]$UvPath
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$kair = Join-Path $PSScriptRoot 'upstream/KAIR'
$expectedCommit = 'fc1732f4a4514e42ce15e5b3a1e18c828af47a1e'
$venv = Join-Path $PSScriptRoot '.venv'
$venvPython = Join-Path $venv 'Scripts/python.exe'

# A linked worktree shares Git metadata with the original checkout. Reuse
# its already installed tools and cached packages when available.
$sharedRoot = $root
$commonDir = & git -C $root rev-parse --path-format=absolute --git-common-dir 2>$null
if ($LASTEXITCODE -eq 0 -and $commonDir) {
    $sharedRoot = Split-Path -Parent $commonDir
}

if ($UvPath) {
    if (-not (Test-Path -LiteralPath $UvPath -PathType Leaf)) {
        throw "uv executable not found: $UvPath"
    }
    $uv = (Resolve-Path -LiteralPath $UvPath).Path
} else {
    $command = Get-Command uv -CommandType Application -ErrorAction SilentlyContinue
    if ($command) {
        $uv = $command.Source
    } else {
        $candidates = @(
            (Join-Path $root 'metrics/.tools/uv/uv.exe'),
            (Join-Path $sharedRoot 'metrics/.tools/uv/uv.exe'),
            (Join-Path $sharedRoot 'src/.tools/uv/uv.exe')
        )
        $uv = $candidates | Where-Object { Test-Path -LiteralPath $_ -PathType Leaf } | Select-Object -First 1
    }
}
if (-not $uv) {
    throw 'uv was not found. Install it with: winget install --id astral-sh.uv --exact. Restart the terminal, or provide -UvPath <path-to-uv.exe>.'
}

Write-Host "Using uv: $uv"
& $uv --version
if ($LASTEXITCODE -ne 0) { throw 'uv could not be executed.' }

$sharedCache = Join-Path $sharedRoot 'src/.uv-cache'
$reuseCache = $sharedRoot -ne $root -and (Test-Path -LiteralPath $sharedCache -PathType Container)
$env:UV_CACHE_DIR = if ($reuseCache) { $sharedCache } else { Join-Path $PSScriptRoot '.uv-cache' }
Write-Host "Using uv cache: $env:UV_CACHE_DIR"

if (-not (Test-Path -LiteralPath $kair)) {
    New-Item -ItemType Directory -Path (Split-Path -Parent $kair) -Force | Out-Null
    $sharedKair = Join-Path $sharedRoot 'src/upstream/KAIR'
    if ($sharedRoot -ne $root -and (Test-Path -LiteralPath (Join-Path $sharedKair '.git'))) {
        Write-Host "Reusing local KAIR checkout: $sharedKair"
        & git clone --no-checkout --no-hardlinks $sharedKair $kair
    } else {
        & git clone --no-checkout https://github.com/cszn/KAIR.git $kair
    }
    if ($LASTEXITCODE -ne 0) { throw 'KAIR clone failed.' }
    & git -C $kair checkout --detach $expectedCommit
    if ($LASTEXITCODE -ne 0) { throw 'KAIR pinned checkout failed.' }
}
$commit = & git -C $kair rev-parse HEAD
if ($LASTEXITCODE -ne 0 -or $commit -ne $expectedCommit) {
    throw "KAIR must be at $expectedCommit (found $commit)."
}

if (-not (Test-Path -LiteralPath $venvPython -PathType Leaf)) {
    $basePython = Join-Path $sharedRoot 'metrics/.venv/Scripts/python.exe'
    $pythonOption = if (Test-Path -LiteralPath $basePython -PathType Leaf) { $basePython } else { '3.11' }
    & $uv venv $venv --python $pythonOption
    if ($LASTEXITCODE -ne 0) { throw 'Virtual environment setup failed.' }
}
if (-not $SkipPackages) {
    $installArgs = @('pip', 'install', '--python', $venvPython, '--torch-backend=cu128', '-r', (Join-Path $PSScriptRoot 'requirements.txt'))
    $installed = $false
    if ($reuseCache) {
        Write-Host 'Trying the shared package cache first (offline)...'
        & $uv @installArgs --offline
        $installed = $LASTEXITCODE -eq 0
    }
    if (-not $installed) {
        & $uv @installArgs
        if ($LASTEXITCODE -ne 0) { throw 'Package install failed.' }
    }
    & $venvPython -c 'import torch; print(torch.__version__, torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)'
    if ($LASTEXITCODE -ne 0) { throw 'Python environment validation failed.' }
} else {
    & $venvPython --version
    if ($LASTEXITCODE -ne 0) { throw 'Python environment validation failed.' }
    Write-Host 'Package installation was skipped.'
}
