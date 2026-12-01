param([ValidateRange(1,3600)][int]$Interval=10,[switch]$Once,[int]$Steps=100000)
$root=Split-Path -Parent $PSScriptRoot
function Read-Json($path) { try { Get-Content -LiteralPath $path -Raw -ErrorAction Stop | ConvertFrom-Json -ErrorAction Stop } catch { $null } }
do {
    if (-not $Once) { Clear-Host }
    Write-Host "PA-SFIR monitor | $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')"
    if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) { & nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader }
    $rows=foreach($s in 4,8,16) { foreach($model in 'SwinIR-S','PA-SFIR') {
        $run=Join-Path $root "runs/pasfir_x${s}_${model}_${Steps}steps"
        $status=Read-Json (Join-Path $run 'status.json')
        $latest=Get-ChildItem -LiteralPath (Join-Path $run 'validation') -Filter 'step_*' -Directory -ErrorAction SilentlyContinue | Where-Object { Test-Path (Join-Path $_.FullName 'summary.json') } | Sort-Object Name -Descending | Select-Object -First 1
        $summary=if($latest){Read-Json (Join-Path $latest.FullName 'summary.json')}else{$null}
        $test=Read-Json (Join-Path $run 'test/summary.json')
        [PSCustomObject]@{Condition=if($s -eq 16){'x16-deg.'}else{"x$s"};Model=$model;State=if($status){$status.state}else{'Not started'};Step=[int]$status.step;ValPSNR=if($summary){'{0:F4}' -f $summary.metrics.psnr}else{'-'};TestPSNR=if($test){'{0:F4}' -f $test.metrics.psnr}else{'-'}}
    }}
    $rows | Format-Table -AutoSize
    if (-not $Once) { Start-Sleep -Seconds $Interval }
} while (-not $Once)
