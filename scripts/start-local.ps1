param(
    [ValidateSet('start', 'stop', 'restart', 'status')]
    [string]$Action = 'start'
)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$data = Join-Path $root 'local'
$runtime = Join-Path $data 'runtime'
$release = Join-Path $runtime 'current.txt'
$project = $root
if (Test-Path -LiteralPath $release) {
    $version = (Get-Content -LiteralPath $release -Raw).Trim()
    if ($version -notmatch '^[a-f0-9]{40}$') { throw 'Invalid SpeakAI release ID.' }
    $project = Join-Path $data "releases\$version"
}
$interpreter = Join-Path $runtime 'python.txt'
$python = if (Test-Path -LiteralPath $interpreter) { (Get-Content -LiteralPath $interpreter -Raw -Encoding UTF8).Trim() } else { 'python' }
$previous = $env:SPEAKAI_LOCAL_DIR
$oldPath = $env:PATH
Push-Location -LiteralPath $project
try {
    $env:SPEAKAI_LOCAL_DIR = $data
    if ($python -ne 'python') {
        $prefix = Split-Path -Parent $python
        $env:PATH = "$prefix;$prefix\Library\bin;$oldPath"
    }
    & $python -X utf8 -B -s -m scripts.local_service ($Action.ToLowerInvariant())
    exit $LASTEXITCODE
} finally {
    $env:SPEAKAI_LOCAL_DIR = $previous
    $env:PATH = $oldPath
    Pop-Location
}
