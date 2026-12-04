param(
    [ValidateRange(1, 65535)]
    [int]$Port = 8765
)

$ErrorActionPreference = 'Stop'
$project = Split-Path -Parent $PSScriptRoot

Push-Location -LiteralPath $project
try {
    & python -B -m uvicorn server.main:app --host 127.0.0.1 --port $Port
    exit $LASTEXITCODE
} finally {
    Pop-Location
}
