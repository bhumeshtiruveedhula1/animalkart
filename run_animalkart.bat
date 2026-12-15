@echo off

if %PROCESSOR_ARCHITECTURE%==AMD64 (
Pushd "%~dp0\stk-code\build-x86_64\bin\"
animalkart.exe
popd
) else (
echo AnimalKart x86_64 build requires a 64-bit Windows environment.
)
