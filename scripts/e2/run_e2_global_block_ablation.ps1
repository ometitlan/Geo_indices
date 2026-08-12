param(
    [string]$PythonExe = "C:\ProgramData\Anaconda3\envs\pytorch\python.exe",
    [int]$Epochs = 50,
    [int]$BatchSize = 64,
    [string]$Device = "cuda"
)

$ErrorActionPreference = "Stop"

$ProjectRoot = Resolve-Path (Join-Path $PSScriptRoot "..\..")
$FoldSource = "outputs\e2\cross_validation\e2_6class_token_groupkfold_v1\folds.json"
$GlobalFeatureDir = "data\processed\e2\features\e2_6class_dinov3_vitl14_enhanced"
$OutputRoot = "outputs\e2\cross_validation"

$Experiments = @(
    [pscustomobject]@{
        Name = "e2_6class_token_global_gate_pooler_e50"
        Blocks = "pooler"
        Label = "Gate pooler"
    },
    [pscustomobject]@{
        Name = "e2_6class_token_global_gate_mean_e50"
        Blocks = "mean"
        Label = "Gate mean"
    },
    [pscustomobject]@{
        Name = "e2_6class_token_global_gate_mean_std_e50"
        Blocks = "mean,std"
        Label = "Gate mean+std"
    },
    [pscustomobject]@{
        Name = "e2_6class_token_global_gate_all_e50"
        Blocks = "pooler,mean,max,std"
        Label = "Gate all blocks"
    }
)

Push-Location $ProjectRoot
try {
    foreach ($Experiment in $Experiments) {
        Write-Host ""
        Write-Host "=== Training $($Experiment.Name) | blocks=$($Experiment.Blocks) ==="
        & $PythonExe scripts\e2\run_e2_token_groupkfold.py `
            --experiment-name $Experiment.Name `
            --folds-from $FoldSource `
            --global-feature-dir $GlobalFeatureDir `
            --global-fusion channel_gate `
            --global-feature-blocks $Experiment.Blocks `
            --global-max-scale 0.25 `
            --global-initial-scale 0.05 `
            --epochs $Epochs `
            --batch-size $BatchSize `
            --device $Device `
            --resume

        Write-Host ""
        Write-Host "=== Comparing $($Experiment.Name) against token-only baseline ==="
        & $PythonExe scripts\e2\compare_e2_global_context_oof.py `
            --candidate (Join-Path $OutputRoot $Experiment.Name) `
            --candidate-label $Experiment.Label
    }
}
finally {
    Pop-Location
}
