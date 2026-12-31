# moe-cache installer for Windows (PowerShell 5.1 or newer). No administrator rights, no telemetry, nothing outside your own profile.
#
#   One line:    irm https://github.com/IbrahimSiddiqui007/moe-cache/releases/latest/download/install.ps1 | iex
#   Read first:  irm https://github.com/IbrahimSiddiqui007/moe-cache/releases/latest/download/install.ps1 -OutFile install.ps1
#                notepad install.ps1        (read it)
#                powershell -ExecutionPolicy Bypass -File .\install.ps1
#
# What it does:
#   1. checks that Python 3.8 or newer is installed (it never installs Python for you) and says how to get it if not
#   2. downloads the Windows zip of this release and SHA256SUMS-windows, and REFUSES (installs nothing) when the hash does not match (SUMS come from the same release: that finds a damaged download, it does not prove who built it) or when `gh attestation verify` cannot confirm the build (-YesUnverified to go on anyway; check the build with gh attestation verify)
#   3. unpacks it to %LOCALAPPDATA%\moe-cache\kit (llama.cpp is inside the zip)
#   4. writes a small command, %LOCALAPPDATA%\moe-cache\bin\moe-cache.cmd, and adds that bin folder to YOUR user PATH (never the machine PATH)
#   5. prints the version and how to undo it
# Run it again to update in place (same version: it only repairs the command and the PATH entry; -Force reinstalls).
#
#   -Uninstall   remove exactly what it added: the kit folder, the kit's own Python (<root>\python), the command, the PATH entry (only when this installer added it), the record.
#                Your models, your settings (the moe-cache folder under your user cache; for an install in its own -Root: <root>\cache) and every other file stay.
#   -DryRun      print what it would do and stop
#   -Version X   install release X (default: the release this file belongs to; run from a checkout: the newest)
#   -Root DIR    install somewhere else (default %LOCALAPPDATA%\moe-cache). A NEW install in another folder keeps its own settings, key and chats in DIR\cache\moe-cache
#                (not shared with other kits); an install that already exists keeps using the cache it had.
#   -NoPath      do not touch the PATH
#   -RequireAttestation  refuse to install unless gh verified the build attestation (the strict mode; same as $env:MOE_CACHE_REQUIRE_ATTESTATION='1'). Without it a missing gh (not installed / too old /
#                not logged in / GitHub unreachable) does NOT stop the install: the sha256 check runs, the output says the attestation was not checked and how to check it by hand. A verification that ran and FAILED always refuses.
#   -YesUnverified  kept for old command lines: only changes the wording to a warning (the install no longer needs it). The sha256 check is never skipped.
#   -BaseUrl U   where the release files are (a folder or an https address; default this release's GitHub download address)
# With `| iex` no flags can be given: use the read-first form above, or  & ([scriptblock]::Create((irm URL))) -Uninstall
[CmdletBinding()]
param(
    [string]$Version = '@VERSION@',
    [string]$Root = '',
    [string]$BaseUrl = '',
    [switch]$Uninstall,
    [switch]$DryRun,
    [switch]$NoPath,
    [switch]$Force,
    [switch]$YesUnverified,
    [switch]$RequireAttestation
)

# Windows PowerShell 5.1 started from PowerShell 7 (the installed updater of v0.3.x does it: `moe-cache update --apply` run in a pwsh 7 terminal) inherits pwsh 7's PSModulePath, finds
# pwsh 7's Core copies of its own modules first and then fails with "Get-FileHash is not recognized" (seen on CI, RELEASE-1853). Remove only pwsh 7's entries (\PowerShell\7...\, \PowerShell\Modules);
# a 5.1 window that holds none (also `irm | iex` run in the user's own window) is not touched, so nothing leaks into it.
if ($PSVersionTable.PSVersion.Major -lt 6 -and $env:PSModulePath) {
    $mods = @($env:PSModulePath -split ';' | Where-Object { $_ })
    $keep = @($mods | Where-Object { $_ -notmatch '(?i)\\PowerShell\\(?:7[^\\]*\\|Modules)' })
    if ($keep.Count -ne $mods.Count) {
        if ($keep -notcontains (Join-Path $PSHOME 'Modules')) { $keep += (Join-Path $PSHOME 'Modules') }
        $env:PSModulePath = $keep -join ';'
        Import-Module Microsoft.PowerShell.Utility -ErrorAction SilentlyContinue
    }
}
# RELEASE-1853: NJAE_X is the name users set; MOE_CACHE_X is the same setting (NJAE wins)
Get-ChildItem Env: | Where-Object { $_.Name -like 'NJAE_*' } | ForEach-Object { Set-Item -Path ('Env:MOE_CACHE_' + $_.Name.Substring(5)) -Value $_.Value }
$Repo = 'IbrahimSiddiqui007/moe-cache'
$Marker = 'rem moe-cache command written by install.ps1'

function Say([string]$m) { Write-Host $m }

# PACKAGING-832 item 20: Windows PowerShell 5.1's Remove-Item -Recurse can follow a junction inside the tree and empty its target. [IO.Directory]::Delete removes a junction itself, never what it points to.
function Remove-Tree([string]$p, [switch]$Quiet) {
    if (-not (Test-Path -LiteralPath $p)) { return }
    try { [IO.Directory]::Delete($p, $true) } catch {
        try { & "$env:SystemRoot\System32\cmd.exe" /d /c rmdir /s /q "`"$p`"" 2>&1 | Out-Null } catch { }      # read-only files: rmdir also does not follow junctions
        if ((Test-Path -LiteralPath $p) -and -not $Quiet) { throw "could not remove $p ($($_.Exception.Message))" }
    }
}

# LAUNCHER-2009: renaming a folder fails with "Access to the path ... is denied" while another program still holds a file inside it; right after python.exe has run from
# a fresh copy a virus scan or the indexer often does (windows.yml run 52862507743, the unpack Move of python\3.15.3.part). Try again with a short back-off, say so once.
# Only a sharing / access error is tried again: a missing folder or an existing target fails at once. $OnRetry: tests only (release the held file).
function Move-DirRetry([string]$From, [string]$To, [int]$Tries = 8, [int]$DelayMs = 250, [scriptblock]$OnRetry) {
    for ($i = 1; $true; $i++) {
        try { [IO.Directory]::Move($From, $To); return } catch {
            $ex = $_.Exception; while ($ex.InnerException -and -not ($ex -is [UnauthorizedAccessException] -or $ex -is [IO.IOException])) { $ex = $ex.InnerException }      # a .NET call from PowerShell arrives wrapped (MethodInvocationException): look at what is inside (windows.yml 52866975027: the held folder was not retried because of this)
            # held = an access or sharing error; a missing source, a path too long and an existing target are not
            $win32 = $ex.HResult -band 0xFFFF      # 17 = another drive (a rename cannot cross volumes), 183 = the target exists, 206 = path too long: tries cannot change any of them
            $retryable = ($ex -is [UnauthorizedAccessException]) -or (($ex -is [IO.IOException]) -and -not ($ex -is [IO.DirectoryNotFoundException] -or $ex -is [IO.FileNotFoundException] -or $ex -is [IO.PathTooLongException]) -and (@(17, 183, 206) -notcontains $win32))
            if (-not $retryable -or $i -ge $Tries) { throw }
            if ($i -eq 1) { Say "njae install: $From is held by another program (a virus scan?): trying again for a few seconds" }
            if ($OnRetry) { & $OnRetry }
            Start-Sleep -Milliseconds ([Math]::Min($DelayMs * [Math]::Pow(2, $i - 1), 2000))
        }
    }
}

function Get-UserPathRaw {
    $k = [Microsoft.Win32.Registry]::CurrentUser.OpenSubKey('Environment')
    try { return [string]$k.GetValue('Path', '', [Microsoft.Win32.RegistryValueOptions]::DoNotExpandEnvironmentNames) } finally { $k.Close() }
}

function Set-UserPathRaw([string]$value) {
    $k = [Microsoft.Win32.Registry]::CurrentUser.OpenSubKey('Environment', $true)
    try { $k.SetValue('Path', $value, [Microsoft.Win32.RegistryValueKind]::ExpandString) } finally { $k.Close() }
    # tell running programs (new terminals) that the environment changed; failure only means "open a new terminal"
    try {
        if (-not ('MoeCache.NativeEnv' -as [type])) {
            Add-Type -Namespace MoeCache -Name NativeEnv -MemberDefinition '[System.Runtime.InteropServices.DllImport("user32.dll", SetLastError=true, CharSet=System.Runtime.InteropServices.CharSet.Auto)] public static extern System.IntPtr SendMessageTimeout(System.IntPtr h, uint m, System.UIntPtr w, string l, uint f, uint t, out System.UIntPtr r);'
        }
        $r = [UIntPtr]::Zero
        [void][MoeCache.NativeEnv]::SendMessageTimeout([IntPtr]0xffff, 0x1A, [UIntPtr]::Zero, 'Environment', 2, 3000, [ref]$r)
    } catch { }
}

function Split-PathList([string]$p) { return @($p -split ';' | Where-Object { $_ -ne '' }) }
function Same-Dir([string]$a, [string]$b) { return ([Environment]::ExpandEnvironmentVariables($a).TrimEnd('\') -ieq [Environment]::ExpandEnvironmentVariables($b).TrimEnd('\')) }      # %LOCALAPPDATA%\... entries in the registry count (AUD-058)

function Find-Python {
    # MOE_CACHE_PYTHON, then the py launcher, then a python.exe that really runs (the one Windows ships without Python only opens the Store)
    $cands = @()
    if ($env:MOE_CACHE_PYTHON) { $cands += , @($env:MOE_CACHE_PYTHON.Trim().Trim('"')) }   # quotes typed into the value are not part of the path
    foreach ($n in 'py', 'python') {
        $c = Get-Command $n -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
        if ($c) { if ($n -eq 'py') { $cands += , @($c.Source, '-3') } else { $cands += , @($c.Source) } }
    }
    foreach ($c in $cands) {
        try {
            $exe = $c[0]; $rest = @($c | Select-Object -Skip 1)
            $out = & $exe @rest -c "import sys; print('%d.%d' % sys.version_info[:2]); sys.exit(0 if sys.version_info >= (3, 8) else 3)" 2>$null
            if ($LASTEXITCODE -eq 0) { return @{ Exe = $exe; Args = $rest; Version = ($out | Select-Object -First 1) } }
        } catch { }
    }
    return $null
}

function Install-KitPython([string]$kitDir, [string]$root) {
    # PACKAGING-1753 (plan rev 2 option (d)): the kit's python\ is copied to <root>\python\<VERSION>\ (outside kit\, so a later update can swap kit\
    # while the control page, the server or the on-demand listener runs from this Python). Its ._pth lists the installed kit's bin\ and planner\ RELATIVE to
    # itself (..\..\kit\bin: an absolute path in an ASCII file broke on a profile with a non-ASCII user name, critic 9435bc08 F1); the copy is proven to run, then marked complete last. An existing complete copy of the same version is reused as is.
    # Returns @{Exe; Args; Version; Kit = $true}, or $null when the kit carries no python\ (an older release: the system Python path stays).
    $vf = Join-Path $kitDir 'python\VERSION'
    if (-not (Test-Path -LiteralPath $vf)) { return $null }
    $v = ([IO.File]::ReadAllText($vf)).Trim()
    if ($v -notmatch '^3\.[0-9]+\.[0-9]+$') { throw "REFUSED: $vf names '$v', not a Python version" }
    $tag = ($v -split '\.')[0] + ($v -split '\.')[1]
    $pyRoot = Join-Path $root 'python'; $dst = Join-Path $pyRoot $v; $part = "$dst.part"
    if (-not (Test-Path -LiteralPath (Join-Path $dst '.moe-cache-complete')) -or -not (Test-Path -LiteralPath (Join-Path $dst 'python.exe'))) {   # reused only when complete AND its python.exe is there (critic 4722ec16 N2)
        if (Test-Path -LiteralPath $dst) { Remove-Tree $dst }
        if (Test-Path -LiteralPath $part) { Remove-Tree $part }
        [void](New-Item -ItemType Directory -Force -Path $pyRoot)
        Copy-Item -LiteralPath (Join-Path $kitDir 'python') -Destination $part -Recurse -ErrorAction Stop
        $pth = @("python$tag.zip", '.', '..\..\kit\bin', '..\..\kit\planner') -join "`r`n"
        [IO.File]::WriteAllText((Join-Path $part "python$tag._pth"), "# njae install: no site-packages, no PYTHONPATH; the kit's bin\ and planner\ relative to this file`r`n$pth`r`n", (New-Object Text.ASCIIEncoding))
        $out = & (Join-Path $part 'python.exe') -c "import sys, gguf_plan, moe_cache_preset; print('%d.%d.%d' % sys.version_info[:3])" 2>$null
        if ($LASTEXITCODE -ne 0 -or ($out | Select-Object -First 1) -ne $v) { Remove-Tree $part -Quiet; throw "REFUSED: the kit's Python $v did not run from $part (got '$out'). If your antivirus removed python.exe, allow it and run this again. The previous install is untouched." }
        [GC]::Collect(); [GC]::WaitForPendingFinalizers()      # no handle of ours may be left on the copy (none was found: python.exe above has ended, every file we wrote is closed)
        Move-DirRetry $part $dst
        [IO.File]::WriteAllText((Join-Path $dst '.moe-cache-complete'), "$v`r`n")
    }
    # older version folders go when no process runs from them (a running one stays until the next install)
    foreach ($d in @(Get-ChildItem -LiteralPath $pyRoot -Directory -ErrorAction SilentlyContinue | Where-Object { $_.Name -ne $v })) {
        $busy = @(Get-Process -ErrorAction SilentlyContinue | Where-Object { $_.Path -and $_.Path.StartsWith($d.FullName + '\', [StringComparison]::OrdinalIgnoreCase) })
        if (-not $busy.Count) { Remove-Tree $d.FullName -Quiet }
    }
    return @{ Exe = (Join-Path $dst 'python.exe'); Args = @(); Version = $v; Kit = $true }
}

function Get-File([string]$base, [string]$name, [string]$dest) {
    if (Test-Path -LiteralPath $base -PathType Container) { Copy-Item -LiteralPath (Join-Path $base $name) -Destination $dest -ErrorAction Stop; return }
    $u = $base.TrimEnd('/') + '/' + $name
    # WINDOWS-193 (Codex fd421d2c): behind a proxy that asks for a sign-in, Windows PowerShell 5.1 sends no credentials by itself (HTTP 407). For THIS request only, and only
    # when the proxy this host would use has no credentials of its own, send the signed-in Windows user's; the process-wide proxy setting is left as it is.
    $px = $null
    try { $dp = [Net.WebRequest]::DefaultWebProxy; if ($dp -and -not $dp.Credentials) { $pu = $dp.GetProxy([Uri]$u); if ($pu -and $pu.AbsoluteUri -ne ([Uri]$u).AbsoluteUri) { $px = $pu } } } catch { }
    try {
        if ($px) { Invoke-WebRequest -Uri $u -OutFile $dest -UseBasicParsing -Proxy $px -ProxyUseDefaultCredentials -ErrorAction Stop }
        else { Invoke-WebRequest -Uri $u -OutFile $dest -UseBasicParsing -ErrorAction Stop }
    } catch { throw "could not download $u ($($_.Exception.Message))" }
}

function Expand-Kit([string]$zipPath, [string]$stage) {
    # every entry must sit under one top folder (the kit folder) and stay inside $stage; the top folder is dropped
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    $stageFull = [IO.Path]::GetFullPath($stage).TrimEnd('\') + '\'
    # WINDOWS-193: a path over the old 260-character limit makes the unpack fail with a raw .NET error half way; say it first, with the two ways out (a shorter -Root, or Windows long paths)
    $maxPath = 248; if ($env:MOE_CACHE_MAX_PATH -match '^\d+$') { $maxPath = [int]$env:MOE_CACHE_MAX_PATH }      # MOE_CACHE_MAX_PATH: tests only
    # Codex fd421d2c: the registry flag alone is not enough: the program must opt in too. PowerShell 7 (pwsh) does; Windows PowerShell 5.1 does not, so it keeps the guard.
    $longOk = $false; try { $longOk = ($PSVersionTable.PSVersion.Major -ge 6) -and ([int](Get-ItemPropertyValue -LiteralPath 'HKLM:\SYSTEM\CurrentControlSet\Control\FileSystem' -Name LongPathsEnabled -ErrorAction Stop) -eq 1) -and -not $env:MOE_CACHE_MAX_PATH } catch { }
    # the guard is 248, not 260: Windows' old limit is 260 for a file but 248 for a folder, and every folder of the kit is created too (critic 7d636f2a low 3: the text said 260 only)
    $deep = "REFUSED: the install folder is too deep: Windows stops at 260 characters for a file and 248 for a folder, and this installer keeps every path under $maxPath. Use a shorter folder (-Root C:\moe-cache), or PowerShell 7 with Windows long paths on (LongPathsEnabled). Nothing was installed."
    $zip = [IO.Compression.ZipFile]::OpenRead($zipPath)
    try {
        $n = 0; $total = 0
        foreach ($e in $zip.Entries) {
            $parts = @($e.FullName.Replace('\', '/').Split('/') | Where-Object { $_ -ne '' })
            if ($parts.Count -lt 1) { continue }
            if ($parts -contains '..' -or $e.FullName -match '^[A-Za-z]:' -or $e.FullName.StartsWith('/') -or $e.FullName.StartsWith('\')) { throw "REFUSED: the zip has an unsafe path ($($e.FullName))" }
            # PACKAGING-832 item 18: names Windows treats specially (NTFS alternate stream 'x:s', device names CON/NUL/AUX/COM1.., trailing dot or space) and a size cap (zip bomb)
            foreach ($pt in ($parts | Select-Object -Skip 1)) {
                if ($pt -match '[:<>"|?*]' -or $pt -match '[. ]$' -or $pt -match '^(?i)(CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])(\..*)?$') { throw "REFUSED: the zip has a name Windows treats specially ($($e.FullName))" }
            }
            $total += $e.Length; if ($total -gt 3GB) { throw 'REFUSED: the zip unpacks to more than 3 GB' }
            if ($parts.Count -lt 2) { if ($e.Name -eq '') { continue } else { throw "REFUSED: the zip has a file outside its folder ($($e.FullName))" } }
            $sub = ($parts | Select-Object -Skip 1) -join '\'
            # the length is checked before GetFullPath, which itself throws a raw PathTooLongException on an old host (Codex fd421d2c)
            if (($stageFull.Length + $sub.Length) -ge $maxPath -and -not $longOk) { throw ($deep -replace 'too deep:', "too deep: $stageFull$sub is $($stageFull.Length + $sub.Length) characters and") }
            try { $dest = [IO.Path]::GetFullPath((Join-Path $stage $sub)) } catch [IO.PathTooLongException] { throw $deep }
            if (-not $dest.StartsWith($stageFull, [StringComparison]::OrdinalIgnoreCase)) { throw "REFUSED: the zip has a path that leaves the folder ($($e.FullName))" }
            if ($dest.Length -ge $maxPath -and -not $longOk) { throw ($deep -replace 'too deep:', "too deep: $dest is $($dest.Length) characters and") }      # the same text as above: long paths need PowerShell 7 too
            if ($e.Name -eq '') { [void](New-Item -ItemType Directory -Force -Path $dest); continue }
            [void](New-Item -ItemType Directory -Force -Path (Split-Path $dest))
            [IO.Compression.ZipFileExtensions]::ExtractToFile($e, $dest, $true)
            $n++
        }
        if ($n -eq 0) { throw 'REFUSED: the zip is empty' }
    } finally { $zip.Dispose() }
}

function Install-MoeCache {
    $ErrorActionPreference = 'Stop'
    $ProgressPreference = 'SilentlyContinue'      # Invoke-WebRequest is many times faster in Windows PowerShell without its progress bar
    try { [Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12 } catch { }
    # WINDOWS-193: proxy sign-in credentials are given per download in Get-File (Codex fd421d2c: the process-wide proxy is not replaced)
    if (-not $Root) {
        if (-not $env:LOCALAPPDATA) { throw 'LOCALAPPDATA is not set: pass -Root DIR' }
        $Root = Join-Path $env:LOCALAPPDATA 'moe-cache'
    }
    $Root = [IO.Path]::GetFullPath($Root)
    $kit = Join-Path $Root 'kit'; $bin = Join-Path $Root 'bin'; $shim = Join-Path $bin 'moe-cache.cmd'; $rec = Join-Path $Root 'install.json'
    $old = $null; $kitExistedBefore = Test-Path -LiteralPath $kit      # LAUNCHER-1222 item 5: a kit with no usable record is an existing install, not a new one
    if (Test-Path -LiteralPath $rec) { try { $old = Get-Content -LiteralPath $rec -Raw -Encoding UTF8 | ConvertFrom-Json } catch { $old = $null } }

    if ($Uninstall) {
        if (-not $old) { Say "njae: nothing to remove: $rec does not exist (this installer added nothing under $Root)"; return 0 }
        if ($DryRun) { Say "install.ps1: would remove $kit, $shim, the PATH entry $bin$(if ($old.added_path) { '' } else { ' (not added by us: stays)' }) and $rec"; return 0 }
        if (Test-Path -LiteralPath $kit) { Remove-Tree $kit; Say "removed $kit" }
        $pyU = Join-Path $Root 'python'; if (Test-Path -LiteralPath $pyU) { Remove-Tree $pyU; Say "removed $pyU (the kit's own Python)" }
        $kitPrevU = Join-Path $Root 'kit.prev'; if (Test-Path -LiteralPath $kitPrevU) { Remove-Tree $kitPrevU; Say "removed $kitPrevU" }
        if ((Test-Path -LiteralPath $shim) -and ((Get-Content -LiteralPath $shim -Raw) -like "*$Marker*")) { Remove-Item -LiteralPath $shim -Force; Say "removed $shim" }
        $njaeU = Join-Path $bin 'njae.cmd'; if ((Test-Path -LiteralPath $njaeU) -and ((Get-Content -LiteralPath $njaeU -Raw) -like "*$Marker*")) { Remove-Item -LiteralPath $njaeU -Force; Say "removed $njaeU" }
        if ($old.added_path -and -not $NoPath) {
            $list = Split-PathList (Get-UserPathRaw)
            $keep = @($list | Where-Object { -not (Same-Dir $_ $old.bin) })
            if ($keep.Count -ne $list.Count) { Set-UserPathRaw ($keep -join ';'); Say "removed $($old.bin) from your user PATH" }
            $env:Path = ((Split-PathList $env:Path) | Where-Object { -not (Same-Dir $_ $old.bin) }) -join ';'
        }
        Remove-Item -LiteralPath $rec -Force
        foreach ($d in $bin, $Root) { if ((Test-Path -LiteralPath $d) -and -not (Get-ChildItem -LiteralPath $d -Force)) { Remove-Item -LiteralPath $d -Force } }
        $keptCache = if ($old.own_cache) { (Join-Path $Root 'cache\moe-cache') } else { $realCache = 'moe-cache'; ('the ' + $realCache + ' folder under your user cache, and the njae link beside it if you made one') }      # the real folder keeps its old name: njae is only a link to it
        Say "njae was removed. Kept: your models and your settings ($keptCache), and any other file you put in these folders."
        return 0
    }

    $py = Find-Python      # PACKAGING-1753: no longer refused here: a kit that brings its own Python (python\) needs none; an older kit without it is refused after the unpack
    function Say-NoPython {
        Say 'Python 3.8 or newer is needed and was not found (a python.exe that only opens the Microsoft Store does not count).'
        Say '  Get it with:   winget install Python.Python.3.12'
        Say '  or from:       https://www.python.org/downloads/   (tick "Add python.exe to PATH")'
        Say 'Then open a NEW terminal and run this installer again. Nothing was installed.'
    }
    if (-not $BaseUrl -and $env:MOE_CACHE_BASE_URL) { $BaseUrl = $env:MOE_CACHE_BASE_URL }
    if ($Version -like '@*@') {       # run from a checkout, not from a release: take the newest release (not a pre-release or draft: the same one `releases/latest` gives; PACKAGING-832 item 17)
        try { $rels = Invoke-RestMethod -Uri "https://api.github.com/repos/$Repo/releases?per_page=10" -Headers @{ 'User-Agent' = 'moe-cache-install' } } catch { throw "could not ask GitHub for the newest release ($($_.Exception.Message)); pass -Version X.Y.Z" }
        $Version = ($rels | Where-Object { -not $_.draft -and -not $_.prerelease } | Select-Object -First 1).tag_name
        if (-not $Version) { throw 'GitHub lists no release; pass -Version X.Y.Z' }
    }
    $Version = $Version.TrimStart('v')
    if ($Version -notmatch '^[0-9]+\.[0-9]+\.[0-9]+([.-][A-Za-z0-9]+)*$') { throw "odd version '$Version'" }
    $name = "moe-cache-v$Version-windows-x64"
    if (-not $BaseUrl) { $BaseUrl = "https://github.com/$Repo/releases/download/v$Version" }
    # RELEASE-686: a plain-http mirror is refused (only this machine may use http), as install.sh and `update --apply` do
    if ($BaseUrl -match '^(?i)http://' -and $BaseUrl -notmatch '^(?i)http://(127\.0\.0\.1|localhost|\[::1\])([:/]|$)') { throw "REFUSED: the download address $BaseUrl is not https (-BaseUrl / NJAE_BASE_URL may be https, a folder or this machine)" }
    # PACKAGING-832 item 9: a UNC path (\\host\share or //host/share) makes Windows send the user's NTLM sign-in to that host; only a local folder (drive letter) or an address is allowed
    if ($BaseUrl -match '^(\\\\|//)' -or $BaseUrl -match '^(?i)(file:|ftp:)') { throw "REFUSED: the download address $BaseUrl is a network share or not http(s) (-BaseUrl / NJAE_BASE_URL may be https or a folder on this PC)" }
    if ($BaseUrl -match '^(?i)https?://[^/]*@') { throw "REFUSED: the download address $BaseUrl has a user part (user@host)" }
    Say "njae $Version for Windows: installing into $Root ($(if ($py) { "Python $($py.Version) found; the kit's own Python is used when the release brings one" } else { "no Python found: the kit's own Python is used when the release brings one" }))"
    if ($DryRun) { Say "install.ps1: would download $BaseUrl/$name.zip and SHA256SUMS-windows, check the hash, unpack to $kit, write $shim$(if (-not $NoPath) { " and add $bin to your user PATH" })"; return 0 }

    # preflight: what can refuse runs before anything is downloaded or touched
    if ((Test-Path -LiteralPath $shim) -and -not ((Get-Content -LiteralPath $shim -Raw) -like "*$Marker*")) { throw "$shim exists and is not ours: left alone. Nothing was installed." }
    if ((Test-Path -LiteralPath $kit) -and -not $old -and -not (Test-Path -LiteralPath (Join-Path $kit '.moe-cache-complete'))) { throw "$kit already exists and was not created by this installer: left alone (AUD-052). Choose another folder with -Root. Nothing was installed." }
    $failAt = $env:MOE_CACHE_INSTALL_FAIL_AT      # tests only: stop at a named step to prove the rollback
    function Fail-At($step) { if ($failAt -eq $step) { throw "test failure injected at $step" } }
    $kitOld = Join-Path $Root 'kit.old'; $stage = Join-Path $Root 'kit.part'
    $same = $old -and $old.version -eq $Version -and (Test-Path -LiteralPath (Join-Path $kit 'bin\moe_cache.py')) -and (Test-Path -LiteralPath (Join-Path $kit '.moe-cache-complete')) -and -not $Force      # the marker is written last into the staged kit: a kit without it is not trusted
    $njaeWritten = $false; $oldNjaeText = $null; $swapped = $false; $shimTouched = $false; $oldShimText = $null; $recWritten = $false; $pathApplied = $false; $oldRecText = $null
    if (Test-Path -LiteralPath $shim) { $oldShimText = [IO.File]::ReadAllText($shim) }
    if (Test-Path -LiteralPath $rec) { $oldRecText = [IO.File]::ReadAllText($rec) }
    try {
    if ($same) {
        Say "njae $Version is already installed here: repairing the command and the PATH entry only (-Force reinstalls)"
    } else {
        $tmp = Join-Path ([IO.Path]::GetTempPath()) ('moe-cache-install-' + [Guid]::NewGuid().ToString('N').Substring(0, 8))
        [void](New-Item -ItemType Directory -Force -Path $tmp)
        try {
            Say '1/3 download (nothing is installed until the hash matches)'
            Get-File $BaseUrl 'SHA256SUMS-windows' (Join-Path $tmp 'SHA256SUMS-windows')
            # LAUNCHER-1945 (v0.4.1): a release lists the kit under two names (njae-v...-windows-x64.zip and moe-cache-v...-windows-x64.zip, same bytes; the
            # old name stays for old installers). The njae name is taken when SHA256SUMS-windows has a line for it, else the old name. Only the download
            # name differs: Expand-Kit drops the zip's top folder whatever it is called, so nothing else depends on it.
            $njaeName = "njae-v$Version-windows-x64"
            foreach ($l in Get-Content -LiteralPath (Join-Path $tmp 'SHA256SUMS-windows')) {
                if ($l -match '^\s*[0-9A-Fa-f]{64}\s+\*?(\S+)\s*$' -and $Matches[1] -eq "$njaeName.zip") { $name = $njaeName; break }
            }
            Get-File $BaseUrl "$name.zip" (Join-Path $tmp "$name.zip")
            $want = $null
            foreach ($line in Get-Content -LiteralPath (Join-Path $tmp 'SHA256SUMS-windows')) {
                if ($line -match '^\s*([0-9A-Fa-f]{64})\s+\*?(\S+)\s*$' -and $Matches[2] -eq "$name.zip") { $want = $Matches[1]; break }
            }
            if (-not $want) { throw "REFUSED: SHA256SUMS-windows has no line for $name.zip. Nothing was installed." }
            $got = (Get-FileHash -LiteralPath (Join-Path $tmp "$name.zip") -Algorithm SHA256).Hash
            if ($got -ine $want) { throw "REFUSED: the download's sha256 ($got) is not the one in SHA256SUMS-windows ($want). Nothing was installed." }
            Say "sha256 matches SHA256SUMS-windows ($want)   (from the same release: this finds a damaged download, it does not prove who built it)$(if ($BaseUrl -ne "https://github.com/$Repo/releases/download/v$Version") { " (the file and its SHA256SUMS-windows both come from ${BaseUrl}: that server is trusted)" })"
            # RELEASE-686: who built the zip is checked with `gh attestation verify`; when that cannot be done the install stops unless the user asked for it
            $attWhy = ''; $attOk = $false; $attFailed = $false
            $gh = Get-Command gh -ErrorAction SilentlyContinue
            if (-not $gh) { $attWhy = 'gh (the GitHub command line tool) is not installed' }
            else {
                # NOT gated on `gh auth status`: it exits 1 when any saved account has a bad token although the active one works (seen on the PC: a
                # second, expired account), and its report goes to stderr, which Windows PowerShell 5.1 turns into a terminating error under
                # $ErrorActionPreference = 'Stop'. The verify call decides: its exit code is all that counts, its text only names the reason.
                if ($true) {
                    # --signer-workflow: only an attestation made by this repository's release workflow counts (packages.yml pins it the same way)
                    $prevEap = $ErrorActionPreference; $ErrorActionPreference = 'Continue'
                    try { $vout = (& $gh.Source attestation verify (Join-Path $tmp "$name.zip") -R $Repo --signer-workflow "$Repo/.github/workflows/release.yml" --source-ref "refs/tags/v$Version" 2>&1 | Out-String) } finally { $ErrorActionPreference = $prevEap }
                    $vcode = $LASTEXITCODE
                    $vtail = $vout.Trim(); if ($vtail.Length -gt 300) { $vtail = $vtail.Substring($vtail.Length - 300) }
                    if ($vcode -eq 0) { $attOk = $true }
                    elseif ($vout -match '(?i)HTTP 404|no attestations? found|verification failed|failed to verify|does not match|did not match|no matching attestation') { $attFailed = $true; $attWhy = "gh attestation verify FAILED: $vtail" }      # PACKAGING-1627 F3: a gh that RAN and said no is checked FIRST (real gh 2.107: a file without an attestation prints "HTTP 404: Not Found")
                    elseif ($vout -match '(?i)unknown flag') { $attWhy = 'this gh is too old for --source-ref (update gh, then try again)' }      # it has the attestation command but not the flag: the check could not run
                    elseif ($vout -match '(?i)unknown command|unknown subcommand|no such command|is not a (gh )?command') { $attWhy = 'this gh is too old: it has no `attestation` command (update gh, then try again)' }      # the check could not run: -YesUnverified may go on
                    elseif ($vout -match '(?i)no such host|dial tcp|i/o timeout|timed out|timeout|connection (refused|reset)|network is unreachable|could not resolve|temporary failure|tls handshake|no route to host|offline|HTTP 5\d\d|rate limit|unexpected EOF') { $attWhy = "gh could not reach GitHub to verify (network): $vtail" }      # the check could not run: -YesUnverified may go on
                    elseif ($vout -match '(?i)gh auth login|not logged in|authentication required|requires authentication|HTTP 401|bad credentials|GH_TOKEN') { $attWhy = 'gh has no working login (not logged in, or its token is invalid or expired): the attestation check needs a working `gh auth login` (see: gh auth status)' }
                    else { $attFailed = $true; $attWhy = "gh attestation verify FAILED: $vtail" }
                }
            }
            if ($attFailed) {
                Say 'checked:     sha256 of the download against SHA256SUMS-windows of the same release (finds a damaged download)'
                Say "NOT checked: who built the file (build attestation): $attWhy"
                throw 'REFUSED: the build attestation was checked and FAILED. Nothing was installed. A check that could not run (gh missing, not logged in, GitHub unreachable) does not stop an install; a failed one always does and nothing overrides it.'
            }
            if ($attOk) { Say "checked: build attestation verified (gh): built by this repository's release workflow" }
            else {
                Say 'checked:     sha256 of the download against SHA256SUMS-windows of the same release (finds a damaged download)'
                Say "NOT checked: who built the file (build attestation): $attWhy"
                if ($RequireAttestation -or $env:MOE_CACHE_REQUIRE_ATTESTATION -eq '1') { throw 'REFUSED: -RequireAttestation / NJAE_REQUIRE_ATTESTATION=1 is set and the build attestation could not be checked. Nothing was installed. Log in with gh and run this again. Check by hand: gh attestation verify FILE -R IbrahimSiddiqui007/moe-cache' }
                elseif ($YesUnverified -or $env:MOE_CACHE_ALLOW_UNVERIFIED -eq '1' -or $env:MOE_CACHE_SKIP_ATTESTATION -eq '1') { Say 'WARNING: continuing without the build attestation because -YesUnverified / NJAE_ALLOW_UNVERIFIED=1 was given.' }
                else { Say 'njae: installing on the sha256 check alone (it finds a damaged download; a release changed by someone with access to it would not be caught). To check the build as well: install gh, run gh auth login, then gh attestation verify FILE -R IbrahimSiddiqui007/moe-cache on the downloaded file; -RequireAttestation makes the installer insist on it.' }
            }
            Say '2/3 unpack (into a temporary folder; the old kit stays until the new one is complete)'
            if (Test-Path -LiteralPath $stage) { Remove-Tree $stage }
            [void](New-Item -ItemType Directory -Force -Path $stage)
            try { Expand-Kit (Join-Path $tmp "$name.zip") $stage } catch { Remove-Tree $stage -Quiet; throw }
            if (-not (Test-Path -LiteralPath (Join-Path $stage 'bin\moe_cache.py'))) { Remove-Tree $stage; throw 'REFUSED: the zip has no bin\moe_cache.py. Nothing was installed.' }
            # RELEASE-1104: more than the launcher must be there. Antivirus programs quarantine unsigned DLLs / exes right after the unpack; an install that reports success without them fails later with a puzzling message.
            $required = @('bin\moe_cache.py', 'moe-cache.exe', 'ggml-moe-cache-api3.dll', 'llama\llama-server.exe')
            $missing = @($required | Where-Object { -not (Test-Path -LiteralPath (Join-Path $stage $_)) })
            if ($missing.Count) { Remove-Tree $stage -Quiet; throw ("REFUSED: after unpacking, the kit is missing: " + ($missing -join ', ') + ". If your antivirus (Windows Security, Defender) removed or quarantined a file, restore it or add an exception for the install folder and run this again; otherwise the zip is incomplete. Nothing was installed.") }
            if (-not $py -and -not (Test-Path -LiteralPath (Join-Path $stage 'python\VERSION'))) { Remove-Tree $stage -Quiet; Say-NoPython; throw 'REFUSED: this release brings no Python of its own and none was found. Nothing was installed.' }
            [IO.File]::WriteAllText((Join-Path $stage '.moe-cache-complete'), "$Version`r`n")
            Fail-At 'unpack'
            # swap by renames ([IO.Directory]::Move is a real rename; Move-Item falls back to copy + delete when the rename is refused and then leaves a half kit behind, seen on Windows CI): kit -> kit.old (fails at once when a running llama-server / python holds a file in it, and then nothing has changed),
            # kit.part -> kit; the old kit is deleted last, after the command and the record are written
            try {
                if (Test-Path -LiteralPath $kitOld) { Remove-Tree $kitOld }
                # no Move-DirRetry here on purpose: a held old kit (a running llama-server or python in it) must fail loudly and at once, with nothing changed, never wait and then maybe swap under a running server
                if (Test-Path -LiteralPath $kit) { [IO.Directory]::Move($kit, $kitOld) }
                try { Move-DirRetry $stage $kit } catch { if ((Test-Path -LiteralPath $kitOld) -and -not (Test-Path -LiteralPath $kit)) { [IO.Directory]::Move($kitOld, $kit) }; throw }
                $swapped = $true
            } catch {
                throw "could not replace $kit ($($_.Exception.Message)). Close a running njae server or llama-server and run this again. The previous install is untouched."
            }
            Fail-At 'swap'
        } finally { Remove-Tree $tmp -Quiet; if (Test-Path -LiteralPath $stage) { Remove-Tree $stage -Quiet } }
    }

    $kitPy = Install-KitPython $kit $Root
    if ($kitPy) { $py = $kitPy; Say "Python: the kit's own Python $($py.Version) in $(Split-Path -Parent $py.Exe) (set NJAE_PYTHON to use yours)" }
    elseif ($py) { Say "Python: your Python $($py.Version) ($($py.Exe))" }
    else { Say-NoPython; throw 'REFUSED: no Python to run njae with.' }
    Say '3/3 the njae command'
    [void](New-Item -ItemType Directory -Force -Path $bin)
    $cmd = @(
        '@echo off',
        ($Marker + ' (remove: install.ps1 -Uninstall)'),
        'setlocal',
        'set "NJAE_INVOKED_AS=@AS@"',
        'set "KIT=%~dp0..\kit"',
        'if defined NJAE_PYTHON set "MOE_CACHE_PYTHON=%NJAE_PYTHON%"',
        'set "PY=%MOE_CACHE_PYTHON%"',
        'rem a path with a space (C:\Program Files\...) runs only quoted; quotes the user typed into the value are taken off first',
        'if defined PY set "PY=%PY:"=%"',
        'if defined PY set "PY="%PY%""',
        'if defined PY goto run',
        'rem the kit''s own Python (PACKAGING-1753): the installed copy in ..\python\<VERSION>, then the kit''s python\; your Python only through NJAE_PYTHON (or the old MOE_CACHE_PYTHON)',
        'set "PYV="',
        'if exist "%KIT%\python\VERSION" set /p PYV=<"%KIT%\python\VERSION"',
        'if defined PYV if exist "%~dp0..\python\%PYV%\.moe-cache-complete" if exist "%~dp0..\python\%PYV%\python.exe" set "PY="%~dp0..\python\%PYV%\python.exe""',
        'if defined PY goto run',
        'if exist "%KIT%\python\python.exe" set "PY="%KIT%\python\python.exe""',
        'if defined PY goto run',
        'for /f "delims=" %%P in (''%SystemRoot%\System32\where.exe $PATH:py.exe 2^>nul'') do if not defined PY (',
        '  "%%~fP" -3 -c "import sys" >nul 2>nul && set "PY="%%~fP" -3"',
        ')',
        'if defined PY goto run',
        'for /f "delims=" %%P in (''%SystemRoot%\System32\where.exe $PATH:python.exe 2^>nul'') do if not defined PY (',
        '  "%%~fP" -c "import sys" >nul 2>nul && set "PY="%%~fP""',
        ')',
        'if defined PY goto run',
        'echo Python 3.8 or newer is needed: https://www.python.org/downloads/ ^(tick "Add python.exe to PATH"^)',
        'exit /b 1',
        ':run',
        'if exist "%KIT%\bin\moe_cache_entry.py" (',
        '  %PY% "%KIT%\bin\moe_cache_entry.py" %*',
        ') else (',
        '  %PY% "%KIT%\bin\moe_cache.py" %*',
        ')',
        'exit /b %errorlevel%'
    ) -join "`r`n"
    $shimTouched = $true
    $asOld = 'moe-cache'      # LAUNCHER-1947: the shim says which command name started the program (the launcher pops NJAE_INVOKED_AS at once)
    [IO.File]::WriteAllText($shim, $cmd.Replace('@AS@', $asOld) + "`r`n", (New-Object Text.ASCIIEncoding))
    # RELEASE-1853: the command is njae.cmd; moe-cache.cmd (above) keeps working. Same marker, so -Uninstall removes both; a foreign njae.cmd is left alone.
    $njaeShim = Join-Path $bin 'njae.cmd'
    if (-not (Test-Path -LiteralPath $njaeShim) -or ((Get-Content -LiteralPath $njaeShim -Raw) -like "*$Marker*")) { if (Test-Path -LiteralPath $njaeShim) { $oldNjaeText = [IO.File]::ReadAllText($njaeShim) }; $njaeWritten = $true; [IO.File]::WriteAllText($njaeShim, $cmd.Replace('@AS@', 'njae') + "`r`n", (New-Object Text.ASCIIEncoding)) }
    Fail-At 'shim'

    $added = $false
    if ($old -and $old.added_path) { $added = $true }       # an earlier run added it: still ours
    $needPath = $false
    if (-not $NoPath) {
        $list = Split-PathList (Get-UserPathRaw)
        if (-not ($list | Where-Object { Same-Dir $_ $bin })) { $needPath = $true; $added = $true }
    }
    # LAUNCHER-1222 item 5: an install in its own -Root keeps its own launcher cache (<root>\cache\moe-cache; bin\moe_cache.py reads this flag, so the shim, the Startup link and the Start-menu / .bat paths all agree).
    # An install that already exists keeps what it had (a record without the flag = it uses the shared user cache: nothing moves under anyone); a new one is isolated when its root is not the default.
    $defaultRoot = if ($env:LOCALAPPDATA) { [IO.Path]::GetFullPath((Join-Path $env:LOCALAPPDATA 'moe-cache')) } else { '' }
    if ($old) { $ownCache = [bool](($old.PSObject.Properties.Name -contains 'own_cache') -and $old.own_cache) }
    elseif ($kitExistedBefore) { $ownCache = $false }
    else { $ownCache = [bool]($Root.TrimEnd('\') -ine $defaultRoot.TrimEnd('\')) }
    # an older kit (-Version X) ignores the flag and would use the user cache while the record says otherwise: only a kit that reads it gets it
    $kitPy = Join-Path $kit 'bin\moe_cache.py'
    if ($ownCache -and -not ((Test-Path -LiteralPath $kitPy) -and (Select-String -LiteralPath $kitPy -SimpleMatch 'own_cache_base' -Quiet))) { $ownCache = $false }
    $json = [ordered]@{ version = $Version; root = $Root; kit = $kit; bin = $bin; command = $shim; added_path = $added; own_cache = $ownCache }
    $recWritten = $true
    [IO.File]::WriteAllText($rec, ($json | ConvertTo-Json), (New-Object Text.UTF8Encoding($false)))
    Fail-At 'record'
    if ($needPath) { $pathApplied = $true; Set-UserPathRaw ((@($list) + $bin) -join ';'); Say "added $bin to your user PATH (new terminals see it)" }
    if (-not $NoPath -and -not ((Split-PathList $env:Path) | Where-Object { Same-Dir $_ $bin })) { $env:Path = $env:Path.TrimEnd(';') + ';' + $bin }
    Fail-At 'path'
    } catch {
        # roll back to the previous install: the old kit, command and record come back, what this run added goes
        $msg = $_.Exception.Message
        try {
            if ($pathApplied) { Set-UserPathRaw ((Split-PathList (Get-UserPathRaw) | Where-Object { -not (Same-Dir $_ $bin) }) -join ';') }
            if ($recWritten) { if ($null -ne $oldRecText) { [IO.File]::WriteAllText($rec, $oldRecText, (New-Object Text.UTF8Encoding($false))) } else { Remove-Item -LiteralPath $rec -Force -ErrorAction SilentlyContinue } }
            if ($njaeWritten) { if ($null -ne $oldNjaeText) { [IO.File]::WriteAllText($njaeShim, $oldNjaeText, (New-Object Text.ASCIIEncoding)) } else { Remove-Item -LiteralPath $njaeShim -Force -ErrorAction SilentlyContinue } }
            if ($shimTouched) { if ($null -ne $oldShimText) { [IO.File]::WriteAllText($shim, $oldShimText, (New-Object Text.ASCIIEncoding)) } else { Remove-Item -LiteralPath $shim -Force -ErrorAction SilentlyContinue } }
            if ($swapped) {
                if (Test-Path -LiteralPath $kit) { Remove-Tree $kit }
                if (Test-Path -LiteralPath $kitOld) { [IO.Directory]::Move($kitOld, $kit) }
            }
            if (Test-Path -LiteralPath $stage) { Remove-Tree $stage -Quiet }
            foreach ($d in $bin, $Root) { if ((Test-Path -LiteralPath $d) -and -not (Get-ChildItem -LiteralPath $d -Force)) { Remove-Item -LiteralPath $d -Force -ErrorAction SilentlyContinue } }
        } catch { $msg += " (and the rollback hit: $($_.Exception.Message))" }
        throw "$msg`nStopped: the previous install (if any) was put back and the half-done files were removed."
    }
    if (Test-Path -LiteralPath $kitOld) {
        if ($env:MOE_CACHE_KEEP_PREVIOUS -eq '1') {      # set by `moe_cache.py update --apply`: the kit that was installed stays as kit.prev, for a roll back
            $kitPrev = Join-Path $Root 'kit.prev'
            try { if (Test-Path -LiteralPath $kitPrev) { Remove-Tree $kitPrev }; [IO.Directory]::Move($kitOld, $kitPrev) } catch { Say "note: could not keep the previous kit ($($_.Exception.Message))" }
        } else { Remove-Tree $kitOld -Quiet }      # last, best effort
    }

    $shown = (& $shim --version 2>&1 | Select-Object -First 1)
    Say ''
    Say "installed: $shown$(if ($old -and $old.version -ne $Version) { " (was $($old.version))" })"
    Say "  files:   $kit"
    # LAUNCHER-1222 (1): with -NoPath nothing was checked or added, and the old text said 'was already there' when the folder was not on the PATH at all
    $onPath = [bool]((Split-PathList (Get-UserPathRaw)) | Where-Object { Same-Dir $_ $bin })
    $pathWords = if ($NoPath -and -not $onPath) { "NOT on your user PATH (-NoPath): type the full path above, or add $bin to the PATH yourself" }
                 elseif ($added -and -not $NoPath) { 'folder added to your user PATH by this installer' }
                 elseif ($onPath) { 'folder on your user PATH: was already there' }
                 else { 'folder not on your user PATH' }
    Say "  command: $shim   ($pathWords)"
    $userCache = Join-Path $(if ($env:XDG_CACHE_HOME) { $env:XDG_CACHE_HOME } else { Join-Path $env:USERPROFILE '.cache' }) 'moe-cache'      # the launcher reads XDG_CACHE_HOME first (bin/moe_cache.py CACHE_DIR)
    Say ("  cache:   " + $(if ($ownCache) { (Join-Path $Root 'cache\moe-cache') + '   (this install keeps its own settings, key and chats)' } else { "your user cache ($userCache): settings, key and chats" }))
    if ($ownCache -and -not $old) {
        if ((Test-Path -LiteralPath (Join-Path $userCache 'api.key')) -or (Test-Path -LiteralPath (Join-Path $userCache 'ui.json'))) {
            Say "  note:    settings, key and chats you made with another kit are in $userCache; this install starts with its own empty cache. Copy what you want from there."
        }
    }
    Say '  undo:    powershell -ExecutionPolicy Bypass -File install.ps1 -Uninstall      (removes exactly the above; your models stay)'
    Say ('           or, without the file:  & ([scriptblock]::Create((irm https://github.com/' + $Repo + '/releases/latest/download/install.ps1))) -Uninstall')
    Say ''
    Say 'Next:  njae launch     (a guided start: checks this PC, suggests a model, starts the server)'
    # LAUNCHER-1947: the old updaters run THIS script from the new release, so the notice is printed here; NJAE_NO_NOTICE=1 silences it
    if ($env:NJAE_NO_NOTICE -ne '1' -and ($old -or $kitExistedBefore)) { $oldCmd = 'moe-cache'; Say ('njae: ' + $oldCmd + ' is now njae; run "njae migrate" to see what to change (both names keep working; silence: NJAE_NO_NOTICE=1)') }
    Say '       (a terminal that was already open needs to be closed and opened again to find the command)'
    return 0
}

$rc = 1
try { $rc = Install-MoeCache } catch { Write-Host ("njae install: " + $_.Exception.Message) -ForegroundColor Red; $rc = 1 }
if ($PSCommandPath) { exit $rc }      # run as a file: the exit code. Under `| iex` we must not close the user's terminal.
