#!/usr/bin/env python3
"""WINDOWS-193 (Codex fd421d2c): install.ps1 source checks that run on Linux too (the behaviour runs in tests/install_ps1_test.ps1 on the Windows CI):
the proxy credentials are scoped to one download and never replace the process-wide proxy; the long-path guard is skipped only on PowerShell 7 with the
registry flag, and the path length is checked before GetFullPath (which throws a raw PathTooLongException on an old host)."""
import os, re, sys
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
src = open(os.path.join(R, "install.ps1"), encoding="utf-8").read()
code = "\n".join(l.split("#", 1)[0] if not l.lstrip().startswith("#") else "" for l in src.splitlines())
bad = 0
def check(ok, m):
    global bad
    print(("  ok   " if ok else "  FAIL ") + m); bad += (not ok)
check("DefaultWebProxy =" not in code and "GetSystemWebProxy" not in code, "the process-wide proxy is never replaced")
gf = code[code.index("function Get-File"):code.index("function Expand-Kit")]
check("-ProxyUseDefaultCredentials" in gf and "-not $dp.Credentials" in gf and "-Proxy $px" in gf, "Get-File: default credentials only for this request, only when the proxy has none")
ek = code[code.index("function Expand-Kit"):code.index("function Install-MoeCache")]
check(re.search(r"\$longOk = \(\$PSVersionTable\.PSVersion\.Major -ge 6\) -and", ek) is not None, "the long-path guard is skipped only on PowerShell 6+ with LongPathsEnabled")
i_len, i_full = ek.find("($stageFull.Length + $sub.Length) -ge $maxPath"), ek.find("[IO.Path]::GetFullPath((Join-Path $stage $sub))")
check(0 <= i_len < i_full and "catch [IO.PathTooLongException] { throw $deep }" in ek, "the length is checked before GetFullPath, and its PathTooLongException becomes the same refusal")
# critic 7d636f2a low 3: the refusal text names both limits and the PowerShell 7 need, and both refusals use it
check("260 characters for a file and 248 for a folder" in src and "keeps every path under $maxPath" in src, "install.ps1: the too-deep text names the 260 / 248 limits and the guard's own figure")
check(src.count("throw ($deep -replace 'too deep:'") == 2 and "Windows stops at 260. Use a shorter" not in src, "install.ps1: both length refusals give the same text (PowerShell 7 named in both)")

# LAUNCHER-1945: the zip is downloaded under the njae name when SHA256SUMS-windows lists it, else the old name; the line check and the attestation use the same $name
i_pick, i_get = code.find('$njaeName = "njae-v$Version-windows-x64"'), code.find('Get-File $BaseUrl "$name.zip"')
check(0 <= i_pick < i_get and '$name = $njaeName' in code and 'Get-File $BaseUrl \'SHA256SUMS-windows\'' in code[:i_get], "install.ps1: the njae zip name is picked from SHA256SUMS-windows before the zip is downloaded")
print(f"install.ps1 wiring: {bad} problem(s)"); sys.exit(1 if bad else 0)
