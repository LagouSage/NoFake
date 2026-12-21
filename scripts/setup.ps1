# Run as a separate PowerShell process. No elevation or profile edits needed.
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
$root = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $root
$runtime = Join-Path $root 'workspace\.runtime'
$python = Join-Path $root '.venv\Scripts\python.exe'
$stamp = Join-Path $root 'workspace\.nofake-setup-v1'
$env:PYTHONUTF8 = '1'
$env:PYTHONNOUSERSITE = '1'
$env:PYTHONPATH = $null
$env:PYTHONHOME = $null
$env:VIRTUAL_ENV = $null
$env:UV_SYSTEM_PYTHON = $null
$env:UV_TARGET = $null
$env:UV_PREFIX = $null
$env:PIP_CONFIG_FILE = 'nul'

function Assert-DownloadsAllowed {
    if ($env:NOFAKE_OFFLINE -eq '1') {
        throw 'Offline mode: NoFake needs Python or additional packages. Run setup online first.'
    }
}

function Get-NoFakeUv {
    # Base64 of the official SHA-256 checksums for the two uv release archives.
    $arch = $env:PROCESSOR_ARCHITEW6432
    if (!$arch) { $arch = $env:PROCESSOR_ARCHITECTURE }
    switch ($arch) {
        'AMD64' { $target = 'x86_64'; $expected = 'RZnl/Kt/TrHBUkwurQqV+CWXG10yAVzcIkdxk7S34n8=' }
        'ARM64' { $target = 'aarch64'; $expected = 'hJkCdIZwb0OgaLSE6P8izC6v6E2SB9pG3oSIMlRP9AQ=' }
        default { throw 'Automatic Python setup requires Windows x64 or ARM64.' }
    }
    $url = "https://github.com/astral-sh/uv/releases/download/0.14.0/uv-$target-pc-windows-msvc.zip"
    $zip = Join-Path $runtime ('uv-' + [guid]::NewGuid() + '.zip')
    $exe = [IO.Path]::ChangeExtension($zip, 'exe')
    Write-Host 'Downloading uv 0.14.0 for this project...'
    [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
    try {
        Invoke-WebRequest -UseBasicParsing -Uri $url -OutFile $zip -TimeoutSec 180
        $sha = [Security.Cryptography.SHA256]::Create()
        $stream = [IO.File]::OpenRead($zip)
        try { $digest = [Convert]::ToBase64String($sha.ComputeHash($stream)) }
        finally { $stream.Dispose(); $sha.Dispose() }
        if ($digest -cne $expected) { throw 'uv checksum mismatch. Download rejected.' }
        Add-Type -AssemblyName System.IO.Compression.FileSystem
        $archive = [IO.Compression.ZipFile]::OpenRead($zip)
        try { [IO.Compression.ZipFileExtensions]::ExtractToFile($archive.GetEntry('uv.exe'), $exe) }
        finally { $archive.Dispose() }
    } finally { [IO.File]::Delete($zip) }
    return $exe
}

function Invoke-NoFakeUv {
    if (!$script:uv) { $script:uv = Get-NoFakeUv }
    & $script:uv --no-config @args
    if ($LASTEXITCODE -ne 0) { throw 'uv failed. Check the download and platform details above.' }
}

foreach ($path in @('workspace', $runtime, $stamp, "$runtime\python", "$runtime\cache", "$runtime\pip-cache",
        "$runtime\bin", '.venv', '.venv\Scripts', '.venv\pyvenv.cfg', $python)) {
    $item = Get-Item -LiteralPath $path -Force -ErrorAction SilentlyContinue
    if ($item -and ($item.Attributes -band [IO.FileAttributes]::ReparsePoint)) {
        throw "Refusing a linked setup path. Check $path"
    }
}

$env:UV_PYTHON_NO_REGISTRY = '1'
$env:UV_PYTHON_INSTALL_REGISTRY = '0'
$env:UV_PYTHON_INSTALL_DIR = Join-Path $runtime 'python'
$env:UV_PYTHON_BIN_DIR = Join-Path $runtime 'bin'
$env:UV_CACHE_DIR = Join-Path $runtime 'cache'
$env:PIP_CACHE_DIR = Join-Path $runtime 'pip-cache'
$uv = $null
try {
    $fresh = !(Test-Path -LiteralPath '.venv')
    if ($fresh) {
        Assert-DownloadsAllowed
        [IO.Directory]::CreateDirectory($runtime) | Out-Null
        $compatible = $false
        foreach ($installed in (Get-Command python.exe -CommandType Application -All -ErrorAction SilentlyContinue)) {
            if ($installed.Source -match '\\WindowsApps\\') { continue }
            & $installed.Source -I -B -c 'import sys, venv, ensurepip; sys.exit(sys.version_info[:2] != (3, 13) or sys.maxsize < 2**32)'
            $compatible = $LASTEXITCODE -eq 0
            if ($compatible) { break }
        }
        if ($compatible) {
            Write-Host 'Creating .venv with the available Python 3.13...'
            & $installed.Source -I -B -m venv .venv
            if ($LASTEXITCODE -ne 0) { throw 'Could not create .venv from Python 3.13.' }
        } else {
            Write-Host 'Preparing a private Python 3.13 in workspace/.runtime...'
            Invoke-NoFakeUv venv --managed-python --python 3.13 --no-project .venv
        }
    }

    if (!(Test-Path -LiteralPath $python -PathType Leaf) -or
        !(Select-String -LiteralPath '.venv\pyvenv.cfg' -Pattern '^\s*include-system-site-packages\s*=\s*false\s*$' -Quiet)) {
        throw 'Existing .venv is not an isolated Python environment. Preserve it and use a fresh NoFake folder.'
    }
    & $python -I -B -c "import sys,pathlib; sys.exit(sys.prefix == sys.base_prefix or not pathlib.Path(sys.prefix).samefile('.venv'))"
    if ($LASTEXITCODE -ne 0) { throw 'Invalid local Python. Existing .venv was left in place.' }

    if (!$fresh) { & $python -B -X utf8 nofake.py check }
    if ($fresh -or $LASTEXITCODE -ne 0) {
        Assert-DownloadsAllowed
        Write-Host 'Installing the pinned NoFake dependencies in .venv...'
        [IO.Directory]::CreateDirectory($runtime) | Out-Null
        & $python -I -B -c "import importlib.util,sys; sys.exit(importlib.util.find_spec('pip') is None)"
        if ($LASTEXITCODE -eq 0) {
            & $python -I -B -X utf8 -m pip --isolated --disable-pip-version-check --cache-dir $env:PIP_CACHE_DIR install --only-binary=:all: -r requirements.txt
            if ($LASTEXITCODE -ne 0) { throw 'Package installation failed. See the pip message above.' }
        } else {
            Invoke-NoFakeUv pip install --python $python --only-binary :all: -r requirements.txt
        }
        & $python -B -X utf8 nofake.py check
        if ($LASTEXITCODE -ne 0) { throw 'Dependency checks failed.' }
    }
    & $python -B -X utf8 nofake.py init
    if ($LASTEXITCODE -ne 0) { throw 'Workspace initialization failed.' }
    if (!(Test-Path -LiteralPath $stamp -PathType Leaf)) {
        & $python -B -X utf8 nofake.py demo
        if ($LASTEXITCODE -ne 0) { throw 'Synthetic demo failed. Re-run setup after resolving the error.' }
        if (!(Test-Path -LiteralPath $stamp)) { [IO.File]::Open($stamp, 'CreateNew').Dispose() }
    }
    Write-Host "NoFake ready. Use $python"
} finally {
    if ($uv) { [IO.File]::Delete($uv) }
}
