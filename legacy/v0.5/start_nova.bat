@echo off
setlocal

echo ------------------------------- >> %USERPROFILE%\nova_startup.log
echo Startup script initiated at %DATE% %TIME% >> %USERPROFILE%\nova_startup.log

REM Check if Ollama is already running
tasklist /FI "IMAGENAME eq ollama.exe" 2>NUL | find /I "ollama.exe" >NUL
if "%ERRORLEVEL%"=="0" (
    echo Ollama is already running. Skipping launch. >> %USERPROFILE%\nova_startup.log
) else (
    echo Starting Ollama... >> %USERPROFILE%\nova_startup.log
    start "Ollama" /min cmd /c "C:\Users\dixon\AppData\Local\Programs\Ollama\ollama.exe run llama3 >> %USERPROFILE%\ollama.log 2>&1"
    
    REM Give Ollama time to boot up
    timeout /t 10 > nul

    REM Re-check Ollama status
    tasklist /FI "IMAGENAME eq ollama.exe" 2>NUL | find /I "ollama.exe" >NUL
    if "%ERRORLEVEL%"=="0" (
        echo Ollama launched successfully. >> %USERPROFILE%\nova_startup.log
    ) else (
        echo ERROR: Ollama failed to launch. Check %USERPROFILE%\ollama.log >> %USERPROFILE%\nova_startup.log
    )
)

REM Play spoken greeting with Irish voice
echo Speaking greeting... >> %USERPROFILE%\nova_startup.log
start /min "" cmd /c "C:\Users\dixon\AppData\Local\Programs\Python\Python313\python.exe C:\NOVA\greet.py"

REM Start NOVA assistant
echo Launching NOVA... >> %USERPROFILE%\nova_startup.log
start "NOVA" /min cmd /c "C:\Users\dixon\AppData\Local\Programs\Python\Python313\python.exe C:\NOVA\nova_assistant.py >> %USERPROFILE%\nova.log 2>&1"

echo Startup script completed at %DATE% %TIME% >> %USERPROFILE%\nova_startup.log
endlocal
