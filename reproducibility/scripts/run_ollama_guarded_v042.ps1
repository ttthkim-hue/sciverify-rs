$ErrorActionPreference = "Stop"
$env:CUDA_VISIBLE_DEVICES = "1"
$env:OLLAMA_NUM_GPU = "999"
$env:OLLAMA_HOST = "127.0.0.1:11434"
$env:OLLAMA_MAX_LOADED_MODELS = "1"

Write-Output "=== PRE-FLIGHT GPU ==="
nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,temperature.gpu --format=csv,noheader

$g1Temp = [int]((nvidia-smi -i 1 --query-gpu=temperature.gpu --format=csv,noheader).Trim())
if ($g1Temp -gt 78) {
    throw "GPU 1 too hot ($g1Temp C > 78 C); refusing to launch Ollama to protect active QE job"
}

$ollamaExe = "C:\Users\ttthk\AppData\Local\Programs\Ollama\ollama.exe"
$proc = Start-Process -FilePath $ollamaExe -ArgumentList "serve" -WindowStyle Hidden -PassThru
Write-Output "Started ollama serve PID=$($proc.Id) pinned to CUDA_VISIBLE_DEVICES=1"

try {
    $ready = $false
    for ($i = 0; $i -lt 30; $i++) {
        Start-Sleep -Seconds 1
        try {
            $r = Invoke-RestMethod -Uri "http://127.0.0.1:11434/api/tags" -TimeoutSec 2
            if ($r.models) { $ready = $true; break }
        } catch {}
    }
    if (-not $ready) { throw "Ollama server did not become ready within 30s" }
    Write-Output "=== OLLAMA READY (v0.4.2 SYMMETRIC 48 TRAJ) ==="
    python "C:\AI-Native\workspaces\P8_CAREER_PORTFOLIO_HUB\sciverify_full_q1_ssot\experiments_v042\run_ollama_symmetric_v042.py"
    Write-Output "=== POST GPU ==="
    nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,temperature.gpu --format=csv,noheader
}
finally {
    Write-Output "=== SHUTTING DOWN OLLAMA ==="
    if ($proc -and -not $proc.HasExited) { Stop-Process -Id $proc.Id -Force -ErrorAction SilentlyContinue }
    Get-Process -Name "*ollama*" -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
    Start-Sleep -Seconds 2
    $left = Get-Process -Name "*ollama*" -ErrorAction SilentlyContinue
    if ($left) {
        Write-Output "WARNING: OLLAMA STILL RUNNING: $($left.Id)"
    } else {
        Write-Output "OLLAMA_FULLY_STOPPED"
    }
    nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,temperature.gpu --format=csv,noheader
}
