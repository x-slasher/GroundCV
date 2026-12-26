# Remove GroundCV's shortcut and built files on Windows. Asks before deleting your profile
# (stored CV, facts, answers). Leaves Ollama, its models and the other programs in place.
#
#   powershell -ExecutionPolicy Bypass -File .\uninstall.ps1            remove, asking about the profile
#   powershell -ExecutionPolicy Bypass -File .\uninstall.ps1 -DryRun    print what would be removed
param([switch]$DryRun)
$ErrorActionPreference = 'Stop'

$Root = $PSScriptRoot
$HomeDir = if ($env:GROUNDCV_HOME) { $env:GROUNDCV_HOME } else { Join-Path $env:USERPROFILE '.groundcv' }
$HomeDir = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($HomeDir)
$startup = if ($env:GROUNDCV_TESTING -eq '1' -and $env:GROUNDCV_TEST_STARTUP) { $env:GROUNDCV_TEST_STARTUP }
else { [Environment]::GetFolderPath('Startup') }
$script:left = $false

function Remove-Path([string]$path) {
    if (-not (Test-Path -LiteralPath $path)) { return }
    Write-Output "  > delete $path"
    if ($DryRun) { return }
    Remove-Item -LiteralPath $path -Recurse -Force -ErrorAction SilentlyContinue
    if (Test-Path -LiteralPath $path) {
        Write-Output "  Could not delete all of it. Close programs that use it and run this again."
        $script:left = $true
    }
}

Write-Output '== Program and shortcut'
if ($env:OS -eq 'Windows_NT') {
    $running = @(Get-CimInstance Win32_Process -Filter "Name = 'pythonw.exe'" |
        Where-Object { $_.CommandLine -match '-m core\.background groundcv' })
    if ($running.Count) {
        Write-Output '  > stop GroundCV'
        if (-not $DryRun) {
            $running | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
            Start-Sleep 2
        }
    }
}
Remove-Path (Join-Path $startup 'GroundCV.lnk')
Remove-Path (Join-Path $HomeDir 'server.log')

Write-Output '== Built files'
foreach ($part in 'frontend/dist', 'frontend/node_modules', 'backend/.venv') { Remove-Path (Join-Path $Root $part) }

Write-Output "== Your profile ($HomeDir)"
if (Test-Path -LiteralPath $HomeDir) {
    Write-Host '  Delete your stored CV, facts, answers and downloaded ONNX models? [y/N] ' -NoNewline
    $reply = [Console]::In.ReadLine()
    Write-Host ''
    if ("$reply" -match '^(y|yes)$') { Remove-Path $HomeDir }
    else { Write-Output "  Kept. Delete it later with: Remove-Item -Recurse -Force `"$HomeDir`"" }
}

Write-Output '== Other programs'
Write-Output '  Ollama and its models, LibreOffice, Node.js and uv (with the Python it downloaded) were left'
Write-Output '  in place. To remove the models:'
Write-Output '    ollama rm gemma4:e4b qwen3-embedding:0.6b'
if ($script:left) { exit 1 }
exit 0
