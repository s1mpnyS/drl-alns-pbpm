@echo off
rem irace target runner for scenario "alns-reaction" (Windows). Set BPM_PYTHON to the environment interpreter if needed.
setlocal
pushd "%~dp0..\.."
if "%BPM_PYTHON%"=="" set "BPM_PYTHON=python"
"%BPM_PYTHON%" BPM_Irace_Target.py --algorithm alns --iterations 200 --log-dir tuning/irace/results-alns-reaction/evaluations %*
set "CODE=%ERRORLEVEL%"
popd
exit /b %CODE%
