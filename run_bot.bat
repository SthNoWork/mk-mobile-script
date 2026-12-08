@echo off
setlocal
pushd "D:\Github\mk-mobile-script\mk_bot" || exit /b 1
python bot.py %*
set "exitCode=%ERRORLEVEL%"
popd
exit /b %exitCode%
