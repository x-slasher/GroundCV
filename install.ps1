# GroundCV installer for Windows 11 (DECISIONS 53 to 57). Linux and Mac: install.sh.
#
#   powershell -ExecutionPolicy Bypass -File .\install.ps1            install, asking first
#   powershell -ExecutionPolicy Bypass -File .\install.ps1 -Yes       answer yes to every question
#   powershell -ExecutionPolicy Bypass -File .\install.ps1 -DryRun    print every step, change nothing
#
# Ollama must already be installed; if it is missing this script says where to get it and stops.
# Models are downloaded only after asking (shows the size first). No administrator rights are
# needed, but Windows may ask for them when winget installs LibreOffice or Node.js.
# Keep this file plain ASCII and working in Windows PowerShell 5.1, which comes with Windows.
param([switch]$Yes, [switch]$DryRun)
$ErrorActionPreference = 'Stop'

$Root = $PSScriptRoot
$Backend = Join-Path $Root 'backend'    # Python project (uv)
$Frontend = Join-Path $Root 'frontend'  # web app (npm)
$HomeDir = if ($env:GROUNDCV_HOME) { $env:GROUNDCV_HOME } else { Join-Path $env:USERPROFILE '.groundcv' }
$HomeDir = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($HomeDir)
$ChatModel = if ($env:GROUNDCV_MODEL) { $env:GROUNDCV_MODEL } else { 'gemma4:e4b' }
$EmbedModel = if ($env:GROUNDCV_EMBED_MODEL) { $env:GROUNDCV_EMBED_MODEL } else { 'qwen3-embedding:0.6b' }
$MinFreeGB = 12
$GoodMemoryGB = 16
$MinBuild = 22000  # the first Windows 11
$NodeNeeded = '20.19 or newer in version 20, or 22.12 or newer,'  # as the locked Vite; see Test-Node
$Address = 'http://127.0.0.1:8080'

function Step($text) { Write-Output "`n== $text" }
function Stop-Install([string[]]$lines) {
    $lines | ForEach-Object { Write-Output "  $_" }
    exit 1
}
function Run([string]$program, [string[]]$arguments) {
    # Print the command; run it unless this is a dry run. A failure stops the install.
    Write-Output "  > $program $($arguments -join ' ')"
    if ($DryRun) { return }
    & $program @arguments
    if ($LASTEXITCODE -ne 0) { Stop-Install "That step failed (code $LASTEXITCODE). Fix it and run this again." }
}
function Get-Answer([string]$question) {
    # $true for yes. -Yes answers yes without reading anything.
    if ($Yes) { return $true }
    Write-Host "  $question [y/N] " -NoNewline
    $reply = [Console]::In.ReadLine()
    Write-Host ''
    return "$reply" -match '^(y|yes)$'
}
function Find-Program([string]$name) {
    $found = Get-Command $name -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($found) { return $found.Source }
    return $null
}
function Get-Output([string]$program, [string[]]$arguments) {
    # What a program prints, or nothing when it fails. PowerShell 5.1 turns a program's own error
    # text into an exception under 'Stop'.
    $ErrorActionPreference = 'Continue'
    try { $lines = & $program @arguments 2>$null } catch { return $null }
    if ($LASTEXITCODE -ne 0) { return $null }
    if ($null -eq $lines) { return '' }
    return $lines
}
function Update-Path {
    # A program that was just installed is on the PATH of new windows only.
    if ($env:OS -ne 'Windows_NT') { return }
    # Each folder once: cmd finds no program at all when the PATH gets longer than 8191 characters.
    $parts = @($env:Path) + @('Machine', 'User' | ForEach-Object { [Environment]::GetEnvironmentVariable('Path', $_) })
    $seen = @{}  # does not tell upper and lower case apart
    $env:Path = @(($parts -join ';') -split ';' | Where-Object {
        $folder = $_.Trim().TrimEnd('\')
        if ($folder -and -not $seen.ContainsKey($folder)) { $seen[$folder] = $true; $true }
    }) -join ';'
}
function Get-ModelSize([string]$model) {
    switch ($model) {
        'gemma4:e4b' { '6.6 GB' }
        'qwen3.5:4b' { '3.3 GB' }
        'qwen3-embedding:0.6b' { '0.6 GB' }
        default { 'unknown size' }
    }
}
function Test-Node([string]$version) {
    # $true if this Node.js can build the web app.
    if ($version -notmatch '^(\d+)\.(\d+)') { return $false }
    $major = [int]$Matches[1]; $minor = [int]$Matches[2]
    return (($major -eq 20 -and $minor -ge 19) -or ($major -eq 22 -and $minor -ge 12) -or $major -gt 22)
}
function Assert-NotSynced([string]$path, [string]$what) {
    # OneDrive would send the data to the cloud and hold files open while they are written.
    foreach ($folder in @($env:OneDrive, $env:OneDriveConsumer, $env:OneDriveCommercial)) {
        if (-not $folder) { continue }
        $folder = $folder.TrimEnd('\', '/')
        $inside = $path.StartsWith($folder + [IO.Path]::DirectorySeparatorChar, [StringComparison]::OrdinalIgnoreCase)
        if ($inside -or $path -eq $folder) {
            Stop-Install "$what is inside OneDrive, which copies it to the cloud.",
                "Move it, for example to $(Join-Path $env:USERPROFILE 'groundcv'), and run this again."
        }
    }
}
function Get-GroundCV {
    # The running GroundCV that this installer started, if any.
    if ($env:OS -ne 'Windows_NT') { return @() }
    return @(Get-CimInstance Win32_Process -Filter "Name = 'pythonw.exe'" |
        Where-Object { $_.CommandLine -match '-m core\.background groundcv' })
}

Step 'Checking the system'
$chip = if ($env:PROCESSOR_ARCHITEW6432) { $env:PROCESSOR_ARCHITEW6432 } else { $env:PROCESSOR_ARCHITECTURE }
$build = [Environment]::OSVersion.Version.Build
if ($env:GROUNDCV_TESTING -eq '1' -and $env:GROUNDCV_TEST_BUILD) { $build = [int]$env:GROUNDCV_TEST_BUILD }
if ($chip -ne 'AMD64') { Stop-Install "GroundCV needs a PC with an Intel or AMD processor (found: $chip)." }
if ($build -lt $MinBuild) { Stop-Install "GroundCV needs Windows 11 (found: build $build)." }
Write-Output "  OS: Windows 11, build $build ($chip)"
Assert-NotSynced $Root 'The project folder'
Assert-NotSynced $HomeDir 'The GroundCV data folder'
$drive = New-Object IO.DriveInfo ([IO.Path]::GetPathRoot($HomeDir))
$free = [math]::Floor($drive.AvailableFreeSpace / 1GB)
Write-Output "  Free disk space: $free GB"
if ($free -lt $MinFreeGB) { Stop-Install "GroundCV needs about $MinFreeGB GB free (models included)." }
try {
    $memory = [math]::Round((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory / 1GB)
    Write-Output "  Memory: $memory GB"
    if ($memory -lt $GoodMemoryGB) {
        Write-Output "  Note: $GoodMemoryGB GB or more is recommended. With less, GroundCV may be slow or"
        Write-Output '  the language model may not start.'
    }
} catch { Write-Output '  Memory: unknown' }

Step 'Ollama'
$ollama = Find-Program 'ollama'
if (-not $ollama -and $env:LOCALAPPDATA) {
    $own = Join-Path $env:LOCALAPPDATA 'Programs\Ollama\ollama.exe'
    if (Test-Path -LiteralPath $own) { $ollama = $own }
}
if (-not $ollama) {
    Stop-Install 'Ollama is not installed. Get it from its official page and open it once:',
        '  https://ollama.com/download', 'Then run this installer again.'
}
$listed = Get-Output $ollama @('list')
if ($null -eq $listed) { Stop-Install 'Ollama is not running. Open the Ollama app, then run this installer again.' }
Write-Output "  Found: $(Get-Output $ollama @('--version') | Select-Object -First 1)"

Step 'System packages'
function Install-Package([string]$id) {
    if (-not (Find-Program 'winget')) {
        if ($DryRun) { Write-Output '  winget is missing.' }
        else {
            Stop-Install 'winget is missing. Install "App Installer" from the Microsoft Store and run this again,',
                "or install $id yourself."
        }
    }
    Run 'winget' @('install', '--id', $id, '--exact', '--source', 'winget',
        '--accept-package-agreements', '--accept-source-agreements')
    if (-not $DryRun) { Update-Path }
}
# Node.js first: without it the install stops here, before anything large is downloaded.
$nodePlanned = $false  # a dry run that would have installed Node.js
if (-not (Find-Program 'node')) {
    if (Get-Answer 'Install Node.js with winget and accept its licence? It builds the web app.') {
        Install-Package 'OpenJS.NodeJS.LTS'
        $nodePlanned = [bool]$DryRun
    } elseif (-not $DryRun) { Stop-Install 'GroundCV cannot be installed without Node.js.' }
}
$nodeFound = if (Find-Program 'node') { "$(Get-Output 'node' @('-p', 'process.versions.node'))" } else { '0' }
if (Test-Node $nodeFound) { Write-Output "  Node.js: $nodeFound" }
elseif (-not $nodePlanned) {
    $problem = @('Your Node.js is missing, too old or does not start.', "Node.js $NodeNeeded is needed.",
        'Install a newer one (for example from https://nodejs.org), open a new window and run this again.')
    if ($DryRun) { $problem | ForEach-Object { Write-Output "  $_" } } else { Stop-Install $problem }
}
$office = Find-Program 'soffice'
foreach ($folder in @($env:ProgramW6432, $env:ProgramFiles, $(if ($env:LOCALAPPDATA) { Join-Path $env:LOCALAPPDATA 'Programs' }))) {
    if ($office -or -not $folder) { continue }
    $own = Join-Path $folder 'LibreOffice\program\soffice.exe'
    if (Test-Path -LiteralPath $own) { $office = $own }
}
if ($office) { Write-Output '  LibreOffice: installed.' }
elseif (Get-Answer 'Install LibreOffice with winget and accept its licence? It makes the PDFs.') {
    Install-Package 'TheDocumentFoundation.LibreOffice'
} else { Write-Output '  Skipped LibreOffice. Without it GroundCV cannot make PDFs or check the layout.' }

Step 'uv (Python package manager)'
if (Find-Program 'uv') { Write-Output "  Found: $(Get-Output 'uv' @('--version'))" }
elseif (Get-Answer 'Install uv with winget and accept its licence?') {
    Install-Package 'astral-sh.uv'
    if (-not $DryRun -and -not (Find-Program 'uv')) {
        Stop-Install 'uv is installed, but this window cannot see it yet. Open a new one and run this again.'
    }
} else { Stop-Install 'GroundCV cannot be installed without uv.' }

Step 'Language models (Ollama)'
$installed = @($listed | ForEach-Object { ("$_" -split '\s+')[0] })
foreach ($model in @($ChatModel, $EmbedModel)) {
    $size = Get-ModelSize $model
    if ($installed -contains $model) { Write-Output "  ${model}: installed." }
    elseif ($DryRun -and $Yes) { Write-Output "  Would download $model ($size)." }
    elseif (Get-Answer "Download $model ($size)?") { Run $ollama @('pull', $model) }
    else { Write-Output "  Skipped $model. GroundCV needs it before it can analyse a CV." }
}

Step 'Python dependencies'
# Windows cannot replace files of a program that is running.
$running = @(Get-GroundCV)  # PowerShell 5.1 gives no count for a single result
if ($running.Count) {
    Write-Output '  Stopping the GroundCV that is running.'
    if (-not $DryRun) { $running | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }; Start-Sleep 2 }
}
Write-Output '  uv downloads its own copy of Python if this PC has none from 3.12 to 3.14.'
Write-Output '  Optional: the MCP server lets an MCP assistant use GroundCV (groundcv mcp).'
Write-Output '  Results it returns go to that assistant, which may run in the cloud.'
$sync = @('sync', '--project', $Backend, '--no-dev')
if (-not $Yes -and (Get-Answer 'Install the optional MCP server?')) { $sync += @('--extra', 'mcp') }
Run 'uv' $sync

Step 'ONNX models (reranker and grounding check)'
$download = @('run', '--no-sync', '--project', $Backend, 'python', (Join-Path $Backend 'scripts/download_models.py'))
if ($Yes) { $download += '--yes' }
if ($DryRun) { $download += '--dry-run' }
Run 'uv' $download

Step 'Web app'
Run 'npm.cmd' @('--prefix', $Frontend, 'ci', '--no-audit', '--no-fund')
Run 'npm.cmd' @('--prefix', $Frontend, 'run', 'build')

Step 'Starting with Windows'
$pythonw = Join-Path $Backend '.venv\Scripts\pythonw.exe'
$arguments = '-m core.background groundcv'
if ($env:GROUNDCV_HOME) { $arguments += " --home `"$HomeDir`"" }
$startup = if ($env:GROUNDCV_TESTING -eq '1' -and $env:GROUNDCV_TEST_STARTUP) { $env:GROUNDCV_TEST_STARTUP }
else { [Environment]::GetFolderPath('Startup') }
$shortcut = Join-Path $startup 'GroundCV.lnk'
Write-Output "  Shortcut: $shortcut"
Write-Output "  Starts: $pythonw $arguments"
if (-not $DryRun) {
    $link = (New-Object -ComObject WScript.Shell).CreateShortcut($shortcut)
    $link.TargetPath = $pythonw
    $link.Arguments = $arguments
    $link.WorkingDirectory = $Backend
    $link.Description = 'GroundCV (local CV tailoring assistant)'
    $link.Save()
    Start-Process -FilePath $shortcut
    $answers = $false
    # A clock, not a count: on Windows each refused try takes about two seconds itself.
    $clock = [Diagnostics.Stopwatch]::StartNew()
    while (-not $answers -and $clock.Elapsed.TotalSeconds -lt 90) {
        try { $null = Invoke-WebRequest -Uri $Address -UseBasicParsing -TimeoutSec 2; $answers = $true }
        catch { Start-Sleep 1 }
    }
    if (-not $answers) {
        Stop-Install 'GroundCV did not start. Its log may say why:', "  $(Join-Path $HomeDir 'server.log')"
    }
}
Write-Output '  GroundCV starts when you sign in to Windows.'

Step 'Done'
Write-Output "  Open $Address in your browser."
if (-not $DryRun -and $env:GROUNDCV_TESTING -ne '1') { Start-Process $Address }
exit 0
