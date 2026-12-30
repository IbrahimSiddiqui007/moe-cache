@echo off
rem moe-cache control page for Windows: double-click this file (or a Start-menu shortcut to it). Opens the page at http://127.0.0.1:8070 (this
rem machine and this user only: the address carries a per-run token).
rem   moe-cache-ui.bat [--ui-port N] [--llama-server PATH] [--no-browser]     options go to "moe_cache.py ui"
rem   moe-cache-ui.bat --shortcut                                            adds "moe-cache" to your Start menu (and nothing else)
rem Finds: Python (MOE_CACHE_PYTHON, else the kit's own Python (installed copy, then the kit's python\), else the py launcher, else a real python.exe), the plugin DLL (MOE_CACHE_LIB, else ggml-moe-cache-api4.dll / ggml-moe-cache-api3.dll /
rem ggml-moe-cache.dll next to this file or one folder up (the kit), else build\win-api4, build\win-api3 or build\win), llama-server (LLAMA_SERVER, else on the PATH,
rem else C:\llama\llama-server.exe). Set any of these variables yourself to override. Programs are started by their full path, from this folder.
setlocal
cd /d "%~dp0" || (echo Cannot change to the folder of this file. & pause & exit /b 1)
set "HERE=%~dp0"
set "SYS32=%SystemRoot%\System32"
set "WHERE=%SYS32%\where.exe"
rem (SystemRoot has no spaces: where.exe is called unquoted, as for /f mangles a command line that starts with a quote). $PATH: searches the PATH
rem only: a plain "where" also looks in the current folder (this file's), where a planted py.exe or llama-server.exe (Downloads) would win

if /i [%1]==[--shortcut] goto shortcut
if /i [%1]==["--shortcut"] goto shortcut

rem RELEASE-1853: the NJAE_ names win; every MOE_CACHE_ name still works
if defined NJAE_PYTHON set "MOE_CACHE_PYTHON=%NJAE_PYTHON%"
if defined NJAE_LIB set "MOE_CACHE_LIB=%NJAE_LIB%"
set "PY=%MOE_CACHE_PYTHON%"
rem a path with a space (C:\Program Files\...) runs only quoted; quotes the user typed into the value are taken off first
if defined PY set "PY=%PY:"=%"
if defined PY set "PY="%PY%""
if defined PY goto have_python
rem PACKAGING-1753: the kit's own Python. install.ps1 copies the kit's python\ to <install root>\python\<VERSION>\ (outside kit\, so an update can swap kit\
rem while it runs) and marks it complete last; a kit run in place (zip, scoop, winget) uses its own python\. Your Python wins only through MOE_CACHE_PYTHON.
set "PYV="
if exist "%HERE%..\python\VERSION" set /p PYV=<"%HERE%..\python\VERSION"
if defined PYV if exist "%HERE%..\..\python\%PYV%\.moe-cache-complete" if exist "%HERE%..\..\python\%PYV%\python.exe" set "PY="%HERE%..\..\python\%PYV%\python.exe""
if defined PY goto have_python
if exist "%HERE%..\python\python.exe" set "PY="%HERE%..\python\python.exe""
if defined PY goto have_python
rem the py launcher, by its full path
for /f "delims=" %%P in ('%WHERE% $PATH:py.exe 2^>nul') do if not defined PY (
  "%%~fP" -3 -c "import sys; sys.exit(sys.version_info < (3, 8))" >nul 2>nul && set "PY="%%~fP" -3"
)
if defined PY goto have_python
rem a python.exe that really runs: the one Windows ships without Python only opens the Store
for /f "delims=" %%P in ('%WHERE% $PATH:python.exe 2^>nul') do if not defined PY (
  "%%~fP" -c "import sys; sys.exit(sys.version_info < (3, 8))" >nul 2>nul && set "PY="%%~fP""
)
if defined PY goto have_python
echo Python 3.8 or newer is needed: install it from https://www.python.org/downloads/ (tick "Add python.exe to PATH"), then start this again.
if [%1]==[] pause
exit /b 1

:have_python
rem --version / -V: the launcher answers (the control page has no such option); other arguments go to "moe_cache.py ui"
if /i [%1]==[--version] goto version
if /i [%1]==["--version"] goto version
if /i [%1]==[-V] goto version
if /i [%1]==["-V"] goto version
if defined MOE_CACHE_LIB goto have_lib
for %%F in ("%HERE%ggml-moe-cache-api4.dll" "%HERE%..\ggml-moe-cache-api4.dll" "%HERE%ggml-moe-cache-api3.dll" "%HERE%..\ggml-moe-cache-api3.dll" "%HERE%ggml-moe-cache.dll" "%HERE%..\ggml-moe-cache.dll" "%HERE%..\build\win-api4\ggml-moe-cache.dll" "%HERE%..\build\win-api3\ggml-moe-cache.dll" "%HERE%..\build\win\ggml-moe-cache.dll") do (
  if not defined MOE_CACHE_LIB if exist "%%~fF" set "MOE_CACHE_LIB=%%~fF"
)
:have_lib
if defined MOE_CACHE_LIB (echo plugin: "%MOE_CACHE_LIB%") else (echo plugin: not found next to this file or in build\win*: the launcher looks itself; set MOE_CACHE_LIB to the DLL)

rem llama-server: the launcher looks itself (LLAMA_SERVER also as stored in the registry, the page's saved path, PATH, C:\llama*, Downloads, ...); the page asks when there is none
if defined LLAMA_SERVER echo llama-server: "%LLAMA_SERVER%"

rem the working folder leaves the kit before Python starts (PACKAGING-1753: an update renames kit\, which Windows refuses while a process has its cwd there)
cd /d "%USERPROFILE%"
%PY% "%HERE%moe_cache.py" ui %*
rem pause (so a double-clicked window can be read) only when no arguments were given: a script that passes arguments must not wait for a key
if errorlevel 1 if [%1]==[] pause
exit /b

:version
%PY% "%HERE%moe_cache.py" --version
exit /b

:shortcut
rem the paths reach PowerShell through the environment, never inside its command text (a folder name with a quote, or a typographic one, would end
rem the string there and run the rest as code)
set "SELF=%~f0"
"%SYS32%\WindowsPowerShell\v1.0\powershell.exe" -NoProfile -Command "$s=(New-Object -ComObject WScript.Shell).CreateShortcut([Environment]::GetFolderPath('Programs')+'\moe-cache.lnk'); $s.TargetPath=$env:SELF; $s.WorkingDirectory=$env:HERE; $s.Description='moe-cache control page'; if (Test-Path ($env:HERE+'\moe-cache.ico')) { $s.IconLocation=($env:HERE+'\moe-cache.ico') }; $s.Save()"
if errorlevel 1 (echo Could not create the shortcut. & pause & exit /b 1)
echo Added "moe-cache" to the Start menu.
exit /b 0
