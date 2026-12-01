param(
    [Parameter(Mandatory=$true)][ValidateSet(4,8,16)][int]$Scale,
    [Parameter(Mandatory=$true)][ValidateSet('SwinIR-S','PA-SFIR')][string]$Model,
    [int]$Steps = 100000,
    [switch]$Resume
)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$python = Join-Path $root 'src/.venv/Scripts/python.exe'
$env:TRITON_CACHE_DIR = Join-Path $root 'src/.triton-cache'
$env:TORCHINDUCTOR_CACHE_DIR = Join-Path $root 'src/.inductor-cache'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$variant = if ($Model -eq 'SwinIR-S') { 'baseline' } else { 'pa-convattn-centered-wavelet-w32' }
$patch = if ($Model -eq 'SwinIR-S') { 64 } elseif ($Scale -eq 8) { 128 } else { 256 }
$condition = if ($Scale -eq 16) { @('--bicubic-degraded-factor','16') } else { @('--native-scale',"$Scale") }
$dataset = if ($Scale -eq 16) { 'ffhq_lightweight_x4_bicubic_x16_degraded' } else { "ffhq_lightweight_x$Scale" }
$runName = "pasfir_x${Scale}_${Model}_${Steps}steps"
$trainArgs = @('--name',$runName,'--model',$variant,'--steps',"$Steps",'--batch','1','--precision','bf16', '--patch-size',"$patch",'--manifest',(Join-Path $root 'dataset/ffhq_hf_split_seed42_1000_125_125.json'),'--images',(Join-Path $root 'dataset/ffhq_1024'),'--lr-images',(Join-Path $root "dataset/$dataset"),'--val-every','10000','--save-every','5000','--archive-every','10000','--log-every','500','--test-at-last') + $condition
if ($Resume) { $trainArgs += '--resume' }
& $python (Join-Path $root 'src/train_lightweight.py') @trainArgs
exit $LASTEXITCODE
