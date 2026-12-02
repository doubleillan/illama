$ErrorActionPreference = 'Stop'
$taskStatePath = Join-Path $PSScriptRoot 'raon-server.json'
if (-not (Test-Path -LiteralPath $taskStatePath)) { Write-Output 'No managed Raon server.'; exit 0 }
$taskState = Get-Content -LiteralPath $taskStatePath -Raw | ConvertFrom-Json
$taskProc = Get-Process -Id $taskState.pid -ErrorAction SilentlyContinue
if (-not $taskProc) { Write-Output 'Raon is already stopped.'; exit 0 }
$taskExpected = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot 'build-cuda\bin\llama-server.exe'))
if ($taskProc.Path -ne $taskExpected -or [Math]::Abs(($taskProc.StartTime.ToUniversalTime()-([DateTime]$taskState.start_utc).ToUniversalTime()).TotalSeconds) -gt 1) {
    throw 'Process identity changed; no process was stopped.'
}
Stop-Process -Id $taskProc.Id
Write-Output 'Raon stopped.'
