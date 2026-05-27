$ErrorActionPreference = "Stop"

$root = Resolve-Path (Join-Path $PSScriptRoot "..")
$destination = Join-Path $root "neural_recurrence_mcts_source.zip"

$excludeDirectoryNames = @("results", "models", "__pycache__", ".git")
$excludeFileNames = @("nohup.out")
$excludeExtensions = @(".log", ".pt", ".pyc", ".zip")

$files = Get-ChildItem -LiteralPath $root -Recurse -File -Force | Where-Object {
    $relative = Resolve-Path -LiteralPath $_.FullName -Relative
    $parts = $relative -split "[\\/]+"
    $hasExcludedDirectory = $false
    foreach ($part in $parts) {
        if ($excludeDirectoryNames -contains $part) {
            $hasExcludedDirectory = $true
            break
        }
    }
    -not $hasExcludedDirectory -and
    -not ($excludeFileNames -contains $_.Name) -and
    -not ($excludeExtensions -contains $_.Extension)
}

if (-not $files) {
    throw "No files selected for archive."
}

Compress-Archive -LiteralPath $files.FullName -DestinationPath $destination -Force
Write-Host "Wrote $destination"
