@echo off
setlocal
cd /d "%~dp0.."
set "ARCH=120"
if not "%~1"=="" set "ARCH=%~1"
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if not exist "%VSWHERE%" (echo Visual Studio C++ Build Tools required.& exit /b 1)
for /f "usebackq tokens=*" %%i in (`"%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VSDIR=%%i"
call "%VSDIR%\Common7\Tools\VsDevCmd.bat" -arch=x64 -host_arch=x64
if errorlevel 1 exit /b %errorlevel%
cmake -S . -B build-release -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=%ARCH% -DSTRATA_PORTABLE=ON -DSTRATA_ENABLE_CUDA=ON -DSTRATA_GGML_CUDA=ON -DSTRATA_GGML_DIR="%CD%/deps/kllama" -DILLAMA_WITH_LLAMA=ON -DILLAMA_CLUSTER_BINARY_NAME=illama -DSTRATA_CLUSTER_SM120_MMQ=ON -DSTRATA_BUILD_TESTS=OFF
if errorlevel 1 exit /b %errorlevel%
cmake --build build-release --target ds41_cluster --parallel 2
exit /b %errorlevel%
