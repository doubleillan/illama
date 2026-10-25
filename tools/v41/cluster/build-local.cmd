@echo off
setlocal
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 exit /b 1
cd /d "%~dp0..\..\.."
set "PATH=C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja;%PATH%"
set "TEMP=%CD%\build-temp"
set "TMP=%TEMP%"
if not exist "%TEMP%" mkdir "%TEMP%"
set "CLUSTER_BUILD=build-illama-cpu"
set "CLUSTER_CUDA=OFF"
if /I "%~1"=="cuda" set "CLUSTER_BUILD=build-illama-cuda"
if /I "%~1"=="cuda" set "CLUSTER_CUDA=ON"
cmake -S . -B "%CLUSTER_BUILD%" -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTRATA_BUILD_TESTS=OFF -DSTRATA_PORTABLE=ON -DSTRATA_ENABLE_CUDA=%CLUSTER_CUDA% -DSTRATA_GGML_CUDA=%CLUSTER_CUDA% -DCMAKE_CUDA_ARCHITECTURES=120 -DSTRATA_CLUSTER_SM120_MMQ=%CLUSTER_CUDA% -DSTRATA_GGML_DIR="%CD%/deps/kllama" -DILLAMA_WITH_LLAMA=ON -DILLAMA_CLUSTER_BINARY_NAME=illama -DSTRATA_DSV41_FQ_OP=ON -DSTRATA_DSV41_HC_MIX=ON
if errorlevel 1 exit /b 1
if /I "%~2"=="configure" exit /b 0
cmake --build "%CLUSTER_BUILD%" --target ds41_cluster test_ds41_cluster_features -j 6
exit /b %ERRORLEVEL%
