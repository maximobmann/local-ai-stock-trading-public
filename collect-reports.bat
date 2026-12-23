@echo off
cd /d "%~dp0"
echo This downloads public company reports from the SEC, a US government agency.
echo The SEC asks download programs for a contact email. It is sent only to the SEC and is not saved.
echo.
set /p SEC_CONTACT=Type your email and press Enter: 
".venv\Scripts\python.exe" collect_filings.py
pause
