# Monitor Training Progress Remotely
# Run this when you SSH/RDP to check status

param(
    [string]$LogType = "latest"  # latest, vanilla, distillation, comparison
)

# Find latest experiment folder
$latestExp = Get-ChildItem -Path "experiments" -Directory | 
             Where-Object { $_.Name -like "ucf101_*" } | 
             Sort-Object CreationTime -Descending | 
             Select-Object -First 1

if (-not $latestExp) {
    Write-Host "No experiments found!" -ForegroundColor Red
    exit 1
}

Write-Host "="*80 -ForegroundColor Cyan
Write-Host "Monitoring Experiment: $($latestExp.Name)" -ForegroundColor Green
Write-Host "="*80 -ForegroundColor Cyan
Write-Host ""

# Show pipeline status
$pipelineLog = Join-Path $latestExp.FullName "logs\pipeline.log"
if (Test-Path $pipelineLog) {
    Write-Host "Pipeline Status:" -ForegroundColor Yellow
    Get-Content $pipelineLog | Select-Object -Last 10
    Write-Host ""
}

# Determine which log to monitor
switch ($LogType) {
    "vanilla" {
        $logFile = Join-Path $latestExp.FullName "logs\vanilla_training.log"
        $title = "Vanilla SNN Training"
    }
    "distillation" {
        $logFile = Join-Path $latestExp.FullName "logs\distillation_training.log"
        $title = "Distillation Training"
    }
    "comparison" {
        $logFile = Join-Path $latestExp.FullName "logs\comparison.log"
        $title = "Comparison"
    }
    default {
        # Auto-detect latest log with content
        $vanillaLog = Join-Path $latestExp.FullName "logs\vanilla_training.log"
        $distilLog = Join-Path $latestExp.FullName "logs\distillation_training.log"
        $compLog = Join-Path $latestExp.FullName "logs\comparison.log"
        
        if (Test-Path $compLog) {
            $logFile = $compLog
            $title = "Comparison (Latest)"
        } elseif (Test-Path $distilLog) {
            $logFile = $distilLog
            $title = "Distillation Training (Latest)"
        } elseif (Test-Path $vanillaLog) {
            $logFile = $vanillaLog
            $title = "Vanilla Training (Latest)"
        }
    }
}

if (-not (Test-Path $logFile)) {
    Write-Host "Log file not found: $logFile" -ForegroundColor Red
    exit 1
}

Write-Host "="*80 -ForegroundColor Cyan
Write-Host "Monitoring: $title" -ForegroundColor Green  
Write-Host "Log File: $logFile" -ForegroundColor Gray
Write-Host "="*80 -ForegroundColor Cyan
Write-Host ""
Write-Host "Press Ctrl+C to stop monitoring" -ForegroundColor Yellow
Write-Host ""

# Show last 50 lines and follow
Get-Content $logFile -Tail 50 -Wait
