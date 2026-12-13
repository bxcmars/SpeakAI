param(
    [ValidateRange(1, 65535)]
    [Parameter(Mandatory)][int]$Port
)

$ErrorActionPreference = 'Stop'
if (-not $env:SPEAKAI_LOCAL_DIR -or -not $env:SPEAKAI_DB_PATH -or $Port -eq 8765) {
    throw 'Use isolated test data and a non-product socket.'
}
$project = Split-Path -Parent $PSScriptRoot

Push-Location -LiteralPath $project
try {
    & python -B -m uvicorn server.main:app --host 127.0.0.1 --port $Port
    exit $LASTEXITCODE
} finally {
    Pop-Location
}
