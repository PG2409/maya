@echo off
rem Opens Maya in its own window. The first start asks where your models are.
cd /d "%~dp0"
start "Maya" /min sri.exe app
