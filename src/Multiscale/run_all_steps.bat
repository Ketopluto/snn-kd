@echo off
REM ============================================================
REM Automatic Training Pipeline for Remote Execution
REM Runs all steps sequentially with tqdm visible
REM ============================================================

cd /d %~dp0

REM Create timestamped experiment folder
set timestamp=%date:~-4%%date:~3,2%%date:~0,2%_%time:~0,2%%time:~3,2%%time:~6,2%
set timestamp=%timestamp: =0%
set output_dir=experiments\ucf101_%timestamp%
mkdir %output_dir%
mkdir %output_dir%\logs
mkdir %output_dir%\checkpoints

echo ============================================================ > %output_dir%\logs\pipeline.log
echo Full Pipeline Started: %date% %time% >> %output_dir%\logs\pipeline.log
echo ============================================================ >> %output_dir%\logs\pipeline.log
echo.

REM ============================================================
REM STEP 1: Train Vanilla SNN
REM ============================================================
echo.
echo ============================================================
echo STEP 1/4: Training Vanilla SNN (Baseline)
echo Started: %date% %time%
echo ============================================================
echo.

python training/train_vanilla.py --config configs/ucf101_config.yaml --dataset ucf101 2>&1 | tee %output_dir%\logs\vanilla_training.log

if %ERRORLEVEL% NEQ 0 (
    echo.
    echo [FAILED] Vanilla training failed at %date% %time%
    echo [FAILED] Vanilla training failed at %date% %time% >> %output_dir%\logs\pipeline.log
    echo Check logs: %output_dir%\logs\vanilla_training.log
    exit /b 1
)

echo.
echo [SUCCESS] Vanilla SNN training completed at %date% %time%
echo [SUCCESS] Vanilla SNN training completed at %date% %time% >> %output_dir%\logs\pipeline.log

REM Copy vanilla checkpoints
xcopy /E /I /Y checkpoints\vanilla_ucf101 %output_dir%\checkpoints\vanilla >nul 2>&1

REM ============================================================
REM STEP 2: Fine-tune MViT Teacher (its UCF-101 head starts untrained)
REM ============================================================
echo.
echo ============================================================
echo STEP 2/4: Fine-tuning MViT Teacher
echo Started: %date% %time%
echo ============================================================
echo.

python training/train_teacher.py --config configs/ucf101_config.yaml --dataset ucf101 2>&1 | tee %output_dir%\logs\teacher_finetuning.log

if %ERRORLEVEL% NEQ 0 (
    echo.
    echo [FAILED] Teacher fine-tuning failed at %date% %time%
    echo [FAILED] Teacher fine-tuning failed at %date% %time% >> %output_dir%\logs\pipeline.log
    echo Check logs: %output_dir%\logs\teacher_finetuning.log
    exit /b 1
)

echo.
echo [SUCCESS] Teacher fine-tuning completed at %date% %time%
echo [SUCCESS] Teacher fine-tuning completed at %date% %time% >> %output_dir%\logs\pipeline.log

REM ============================================================
REM STEP 3: Train Distilled SNN
REM ============================================================
echo.
echo ============================================================
echo STEP 3/4: Training Distilled SNN (Knowledge Distillation)
echo Started: %date% %time%
echo ============================================================
echo.

python training/train_distillation.py --config configs/ucf101_config.yaml --dataset ucf101 --teacher-checkpoint checkpoints\teacher_ucf101\best_model.pth 2>&1 | tee %output_dir%\logs\distillation_training.log

if %ERRORLEVEL% NEQ 0 (
    echo.
    echo [FAILED] Distillation training failed at %date% %time%
    echo [FAILED] Distillation training failed at %date% %time% >> %output_dir%\logs\pipeline.log
    echo Check logs: %output_dir%\logs\distillation_training.log
    exit /b 1
)

echo.
echo [SUCCESS] Distillation training completed at %date% %time%
echo [SUCCESS] Distillation training completed at %date% %time% >> %output_dir%\logs\pipeline.log

REM Copy distilled checkpoints
xcopy /E /I /Y checkpoints\distilled_ucf101 %output_dir%\checkpoints\distilled >nul 2>&1

REM ============================================================
REM STEP 4: Run Comparison
REM ============================================================
echo.
echo ============================================================
echo STEP 4/4: Running Model Comparison
echo Started: %date% %time%
echo ============================================================
echo.

python examples/run_comparison.py ^
    --vanilla %output_dir%\checkpoints\vanilla\best_model.pth ^
    --distilled %output_dir%\checkpoints\distilled\best_model.pth ^
    --config configs/ucf101_config.yaml ^
    --dataset ucf101 ^
    --output %output_dir%\results 2>&1 | tee %output_dir%\logs\comparison.log

if %ERRORLEVEL% NEQ 0 (
    echo.
    echo [FAILED] Comparison failed at %date% %time%
    echo [FAILED] Comparison failed at %date% %time% >> %output_dir%\logs\pipeline.log
    exit /b 1
)

echo.
echo [SUCCESS] Comparison completed at %date% %time%
echo [SUCCESS] Comparison completed at %date% %time% >> %output_dir%\logs\pipeline.log

REM Copy plots
xcopy /E /I /Y outputs\comparison %output_dir%\plots >nul 2>&1

REM ============================================================
REM Generate Summary
REM ============================================================
echo.
echo ============================================================
echo Generating Summary Report...
echo ============================================================

echo # SNN Knowledge Distillation - Experiment Report > %output_dir%\SUMMARY.md
echo. >> %output_dir%\SUMMARY.md
echo **Completed:** %date% %time% >> %output_dir%\SUMMARY.md
echo **Output Directory:** %output_dir% >> %output_dir%\SUMMARY.md
echo. >> %output_dir%\SUMMARY.md
echo ## Results >> %output_dir%\SUMMARY.md
echo. >> %output_dir%\SUMMARY.md
echo All training completed successfully! >> %output_dir%\SUMMARY.md
echo. >> %output_dir%\SUMMARY.md
echo ### Files: >> %output_dir%\SUMMARY.md
echo - Logs: `%output_dir%\logs\` >> %output_dir%\SUMMARY.md
echo - Checkpoints: `%output_dir%\checkpoints\` >> %output_dir%\SUMMARY.md
echo - Results: `%output_dir%\results\` >> %output_dir%\SUMMARY.md
echo - Plots: `%output_dir%\plots\` >> %output_dir%\SUMMARY.md

echo.
echo ============================================================
echo *** PIPELINE COMPLETED SUCCESSFULLY ***
echo ============================================================
echo Finished: %date% %time%
echo ============================================================ >> %output_dir%\logs\pipeline.log
echo Pipeline completed: %date% %time% >> %output_dir%\logs\pipeline.log
echo ============================================================ >> %output_dir%\logs\pipeline.log
echo.
echo All results saved to: %output_dir%
echo Summary: %output_dir%\SUMMARY.md
echo.

pause
