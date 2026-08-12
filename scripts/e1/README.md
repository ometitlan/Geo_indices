# E1 Scripts

E1 predicts one land-cover proportion vector per NAIP chip.

## Commands

Build the chip manifest:

```powershell
C:\ProgramData\Anaconda3\envs\pytorch\python.exe scripts\e1\build_e1_chip_manifest.py
```

Summarize target balance:

```powershell
C:\ProgramData\Anaconda3\envs\pytorch\python.exe scripts\e1\summarize_e1_manifest.py
```

Train a new E1 run:

```powershell
C:\ProgramData\Anaconda3\envs\pytorch\python.exe scripts\e1\train_e1_enhanced.py --output-dir outputs\e1\runs\<run_name> --epochs 5 --batch-size 16
```

Evaluate an archived run:

```powershell
C:\ProgramData\Anaconda3\envs\pytorch\python.exe scripts\e1\evaluate_e1_run.py --run-dir outputs\e1\runs\e1_reference_78regions_5ep_region_split_balanced
```

Serious E1 runs should use a geographic split, a completed dataset, and at
least 100 epochs or explicit early stopping:

```powershell
C:\ProgramData\Anaconda3\envs\pytorch\python.exe scripts\e1\train_e1_enhanced.py --output-dir outputs\e1\runs\<serious_run_name> --epochs 100 --batch-size 16 --balanced-sampler --val-regions <regions> --test-regions <regions>
```

## Boundary

Do not add E2/E3 logic here. E1 is chip-level proportion regression only.
