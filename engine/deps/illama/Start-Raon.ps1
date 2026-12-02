param([ValidateSet('base','dflash')][string]$Mode = 'dflash', [int]$Port = 8032)
$ErrorActionPreference = 'Stop'
$taskRoot = $PSScriptRoot
$taskExe = Join-Path $taskRoot 'build-cuda\bin\llama-server.exe'
$taskModel = Join-Path $taskRoot 'models\raon\raon-1-mini-preview-Q4_K_M.gguf'
$taskDraft = Join-Path $taskRoot 'models\raon\dflash-raon-1-mini-preview-Q8_0.gguf'
foreach ($taskFile in @($taskExe,$taskModel)) { if (-not (Test-Path -LiteralPath $taskFile)) { throw "Missing: $taskFile" } }
if ($Mode -eq 'dflash' -and -not (Test-Path -LiteralPath $taskDraft)) { throw "Missing: $taskDraft" }
if ([Net.NetworkInformation.IPGlobalProperties]::GetIPGlobalProperties().GetActiveTcpListeners().Port -contains $Port) {
    throw "Port $Port is already in use. Use Stop-Raon.cmd before switching Raon mode."
}
$taskLogs = Join-Path $taskRoot 'logs'
New-Item -ItemType Directory -Path $taskLogs -Force | Out-Null
$taskStamp = Get-Date -Format 'yyyyMMdd-HHmmss'
$taskPrefix = Join-Path $taskLogs "$Mode-$taskStamp"
$env:PATH = 'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.2\bin;C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.2\bin\x64;' + $env:PATH
$taskAlias = if ($Mode -eq 'dflash') { 'raon-1-mini-q4-dflash' } else { 'raon-1-mini-q4' }
$taskArgs = @('--model',$taskModel,'--host','127.0.0.1','--port',"$Port",'--alias',$taskAlias,
    '--ctx-size','262144','--parallel','1','--batch-size','512','--ubatch-size','512',
    '--cache-type-k','q8_0','--cache-type-v','q8_0','--flash-attn','on','--gpu-layers','999','--fit','off',
    '--n-predict','32768','--temp','1.0','--top-p','0.95','--top-k','20','--min-p','0.0',
    '--repeat-penalty','1.0','--frequency-penalty','0.0','--presence-penalty','1.5','--reasoning','on','--log-verbosity','4')
if ($Mode -eq 'dflash') {
    $taskArgs += @('--model-draft',$taskDraft,'--spec-type','draft-dflash','--spec-draft-n-max','7',
        '--spec-draft-sampling','probabilistic','--cache-type-k-draft','q8_0','--cache-type-v-draft','q8_0')
}
$taskProc = Start-Process -FilePath $taskExe -ArgumentList $taskArgs -WorkingDirectory $taskRoot -WindowStyle Hidden -RedirectStandardOutput ($taskPrefix+'.stdout.log') -RedirectStandardError ($taskPrefix+'.stderr.log') -PassThru
$taskState = [ordered]@{pid=$taskProc.Id;start_utc=$taskProc.StartTime.ToUniversalTime().ToString('o');mode=$Mode;port=$Port;executable=$taskExe;stdout=$taskPrefix+'.stdout.log';stderr=$taskPrefix+'.stderr.log';arguments=$taskArgs}
$taskState | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath (Join-Path $taskRoot 'raon-server.json') -Encoding UTF8
Write-Output "Raon $Mode starting. PID: $($taskProc.Id)"
Write-Output "Web: http://127.0.0.1:$Port/"
Write-Output "OpenAI API: http://127.0.0.1:$Port/v1"
Write-Output "Log: $taskPrefix.stderr.log"
