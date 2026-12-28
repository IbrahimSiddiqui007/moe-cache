@echo off
rem njae-ui.bat: the new name of moe-cache-ui.bat (RELEASE-1853); the old name keeps working.
call "%~dp0moe-cache-ui.bat" %*
exit /b %errorlevel%
