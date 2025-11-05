#!/usr/bin/env powershell
# Complete Pipeline: Build → Train → Sample → Export
# MOF Diffusion Model Workflow

Write-Host "================================================================" -ForegroundColor Cyan
Write-Host "          MOF DIFFUSION - COMPLETE PIPELINE" -ForegroundColor Cyan
Write-Host "================================================================" -ForegroundColor Cyan
Write-Host ""

# ============================================================================
# STEP 0: GPU SETUP (REQUIRED FOR FAST TRAINING)
# ============================================================================

Write-Host "STEP 0: GPU Setup" -ForegroundColor Yellow
Write-Host "================================================================" -ForegroundColor Yellow
Write-Host ""

Write-Host "Checking GPU availability..." -ForegroundColor White
python scripts/check_gpu.py

Write-Host ""
Write-Host "If GPU is not detected, run:" -ForegroundColor Magenta
Write-Host "  python scripts/install_gpu_pytorch.py" -ForegroundColor Cyan
Write-Host ""
Write-Host "Press Enter to continue, or Ctrl+C to abort..." -ForegroundColor Yellow
$null = Read-Host

# ============================================================================
# STEP 1: VERIFY INSTALLATION
# ============================================================================

Write-Host ""
Write-Host "STEP 1: Verify Installation" -ForegroundColor Yellow
Write-Host "================================================================" -ForegroundColor Yellow
Write-Host ""

Write-Host "Running unit tests..." -ForegroundColor White
pytest src/tests/ -v

if ($LASTEXITCODE -eq 0) {
    Write-Host "✓ All tests passed!" -ForegroundColor Green
} else {
    Write-Host "✗ Tests failed! Fix errors before continuing." -ForegroundColor Red
    exit 1
}

Write-Host ""
Write-Host "Testing algorithm implementations..." -ForegroundColor White
python scripts/test_algorithms.py

if ($LASTEXITCODE -eq 0) {
    Write-Host "✓ Algorithm tests passed!" -ForegroundColor Green
} else {
    Write-Host "✗ Algorithm tests failed!" -ForegroundColor Red
    exit 1
}

# ============================================================================
# STEP 2: PREPARE DATA (IF YOU HAVE CIF FILES)
# ============================================================================

Write-Host ""
Write-Host "STEP 2: Data Preparation" -ForegroundColor Yellow
Write-Host "================================================================" -ForegroundColor Yellow
Write-Host ""

Write-Host "Do you have CIF files to preprocess? (y/n): " -ForegroundColor Cyan -NoNewline
$hasCifs = Read-Host

if ($hasCifs -eq 'y') {
    Write-Host ""
    Write-Host "Edit configs/paths.local.yaml to point to your CIF directories" -ForegroundColor Magenta
    Write-Host "Press Enter when ready..." -ForegroundColor Yellow
    $null = Read-Host
    
    Write-Host ""
    Write-Host "Step 2a: Create CIF inventory..." -ForegroundColor White
    python scripts/inventory.py --root ./cifs --out data/splits/all_files.csv
    
    Write-Host ""
    Write-Host "Step 2b: Sanitize CIF files..." -ForegroundColor White
    python scripts/sanitize_cifs.py `
        --in data/splits/all_files.csv `
        --out data/splits/cleaned.csv `
        --quarantine ./data/quarantine
    
    Write-Host ""
    Write-Host "Step 2c: Preprocess to graph tensors..." -ForegroundColor White
    python scripts/preprocess.py `
        --config configs/preprocess.yaml `
        --paths configs/paths.local.yaml
    
} else {
    Write-Host ""
    Write-Host "⚠️  No CIF files - will use synthetic data for demo" -ForegroundColor Yellow
    Write-Host "For real training, you need actual MOF CIF files." -ForegroundColor Yellow
    Write-Host ""
}

# ============================================================================
# STEP 3: TRAIN MODEL
# ============================================================================

Write-Host ""
Write-Host "STEP 3: Train Diffusion Model" -ForegroundColor Yellow
Write-Host "================================================================" -ForegroundColor Yellow
Write-Host ""

Write-Host "Training Options:" -ForegroundColor Cyan
Write-Host "  1. Quick test (2 epochs, CPU-friendly)" -ForegroundColor White
Write-Host "  2. Full training (100 epochs, GPU recommended)" -ForegroundColor White
Write-Host "  3. Resume from checkpoint" -ForegroundColor White
Write-Host "  4. Skip training" -ForegroundColor White
Write-Host ""
Write-Host "Choose option (1-4): " -ForegroundColor Cyan -NoNewline
$trainOption = Read-Host

switch ($trainOption) {
    "1" {
        Write-Host ""
        Write-Host "Starting quick test training (2 epochs)..." -ForegroundColor Green
        python scripts/train.py `
            --config configs/train_atomistic.yaml `
            --max_epochs 2 `
            --verbose
    }
    "2" {
        Write-Host ""
        Write-Host "Starting full training (100 epochs)..." -ForegroundColor Green
        Write-Host "This will take ~8-12 hours on GPU, or days on CPU!" -ForegroundColor Yellow
        python scripts/train.py `
            --config configs/train_atomistic.yaml `
            --verbose
    }
    "3" {
        Write-Host ""
        Write-Host "Enter checkpoint path: " -ForegroundColor Cyan -NoNewline
        $ckpt = Read-Host
        Write-Host "Resuming from checkpoint..." -ForegroundColor Green
        python scripts/train.py `
            --config configs/train_atomistic.yaml `
            --chk $ckpt `
            --verbose
    }
    "4" {
        Write-Host ""
        Write-Host "Skipping training..." -ForegroundColor Yellow
    }
    default {
        Write-Host ""
        Write-Host "Invalid option. Skipping training." -ForegroundColor Red
    }
}

# ============================================================================
# STEP 4: SAMPLE NEW STRUCTURES
# ============================================================================

Write-Host ""
Write-Host "STEP 4: Generate New MOF Structures" -ForegroundColor Yellow
Write-Host "================================================================" -ForegroundColor Yellow
Write-Host ""

Write-Host "Do you want to sample new structures? (y/n): " -ForegroundColor Cyan -NoNewline
$doSample = Read-Host

if ($doSample -eq 'y') {
    Write-Host ""
    Write-Host "How many structures to generate? " -ForegroundColor Cyan -NoNewline
    $numSamples = Read-Host
    
    if ([string]::IsNullOrWhiteSpace($numSamples)) {
        $numSamples = "10"
    }
    
    Write-Host ""
    Write-Host "Checkpoint options:" -ForegroundColor Cyan
    Write-Host "  1. Best model (outputs/checkpoints/model_best.ckpt)" -ForegroundColor White
    Write-Host "  2. Final model (outputs/checkpoints/model_final.ckpt)" -ForegroundColor White
    Write-Host "  3. Custom path" -ForegroundColor White
    Write-Host ""
    Write-Host "Choose option (1-3): " -ForegroundColor Cyan -NoNewline
    $ckptOption = Read-Host
    
    $checkpointPath = ""
    switch ($ckptOption) {
        "1" { $checkpointPath = "outputs/checkpoints/model_best.ckpt" }
        "2" { $checkpointPath = "outputs/checkpoints/model_final.ckpt" }
        "3" {
            Write-Host "Enter checkpoint path: " -ForegroundColor Cyan -NoNewline
            $checkpointPath = Read-Host
        }
        default { $checkpointPath = "outputs/checkpoints/model_best.ckpt" }
    }
    
    Write-Host ""
    Write-Host "Generating $numSamples structures..." -ForegroundColor Green
    python scripts/sample.py `
        --config configs/sample.yaml `
        --checkpoint $checkpointPath `
        --num $numSamples `
        --outdir outputs/samples `
        --verbose
}

# ============================================================================
# STEP 5: EXPORT TO CIF
# ============================================================================

Write-Host ""
Write-Host "STEP 5: Export Structures to CIF Format" -ForegroundColor Yellow
Write-Host "================================================================" -ForegroundColor Yellow
Write-Host ""

if ($doSample -eq 'y') {
    Write-Host "Exporting structures to CIF format..." -ForegroundColor White
    python scripts/export.py `
        --input outputs/samples/ `
        --out outputs/cif/
    
    Write-Host ""
    Write-Host "✓ CIF files saved to: outputs/cif/" -ForegroundColor Green
}

# ============================================================================
# STEP 6: EVALUATE (OPTIONAL)
# ============================================================================

Write-Host ""
Write-Host "STEP 6: Evaluate Generated Structures (Optional)" -ForegroundColor Yellow
Write-Host "================================================================" -ForegroundColor Yellow
Write-Host ""

Write-Host "Do you want to evaluate the structures? (y/n): " -ForegroundColor Cyan -NoNewline
$doEval = Read-Host

if ($doEval -eq 'y') {
    Write-Host ""
    Write-Host "Running evaluation metrics..." -ForegroundColor White
    python scripts/evaluate.py `
        --input outputs/cif/ `
        --report outputs/evaluation_report.json
}

# ============================================================================
# COMPLETE!
# ============================================================================

Write-Host ""
Write-Host "================================================================" -ForegroundColor Green
Write-Host "                 🎉 PIPELINE COMPLETE! 🎉" -ForegroundColor Green
Write-Host "================================================================" -ForegroundColor Green
Write-Host ""

Write-Host "Output Files:" -ForegroundColor Cyan
Write-Host "  - Model checkpoints: outputs/checkpoints/" -ForegroundColor White
Write-Host "  - Generated samples: outputs/samples/" -ForegroundColor White
Write-Host "  - CIF files: outputs/cif/" -ForegroundColor White
if ($doEval -eq 'y') {
    Write-Host "  - Evaluation report: outputs/evaluation_report.json" -ForegroundColor White
}

Write-Host ""
Write-Host "Next Steps:" -ForegroundColor Cyan
Write-Host "  - View structures in VESTA, Mercury, or Avogadro" -ForegroundColor White
Write-Host "  - Analyze structures with pymatgen" -ForegroundColor White
Write-Host "  - Run property predictions (porosity, stability, etc.)" -ForegroundColor White

Write-Host ""
Write-Host "================================================================" -ForegroundColor Cyan
