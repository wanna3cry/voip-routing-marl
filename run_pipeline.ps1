# Повний прогін експериментів магістерської роботи (~2-3 год на CPU; чутливість іде у 4 паралельних процесах).
# Запуск з кореня проєкту:  powershell -ExecutionPolicy Bypass -File run_pipeline.ps1
# Лог: results\pipeline_log.txt
$ErrorActionPreference = "Continue"
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $root

# Інтерпретатор: .venv проєкту, інакше python з PATH
$py = Join-Path $root ".venv\Scripts\python.exe"
if (-not (Test-Path $py)) { $py = "python" }

# Без цього кирилиця у виводі Python при перенаправленні у файл падає з UnicodeEncodeError
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUTF8 = "1"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8   # PowerShell декодує вивід python як UTF-8

New-Item -ItemType Directory -Force -Path (Join-Path $root "results") | Out-Null
$log = Join-Path $root "results\pipeline_log.txt"
"Старт: $(Get-Date)  інтерпретатор: $py" | Out-File $log -Encoding utf8

function Run-Step($stepArgs) {
    "`n=== python $($stepArgs -join ' ')   [$(Get-Date -Format HH:mm:ss)]" | Out-File $log -Append -Encoding utf8
    & $py @stepArgs 2>&1 | Out-File $log -Append -Encoding utf8
    if ($LASTEXITCODE -ne 0) { "!!! крок завершився з кодом $LASTEXITCODE" | Out-File $log -Append -Encoding utf8 }
}

$steps = @(
    @("-m", "pytest", "tests", "-q", "-p", "no:cacheprovider"),
    @("experiments\generate_dataset.py"),          # ~2 хв, 1M рядків call log
    @("experiments\compare_algorithms.py"),        # ~10 хв, один напрямок
    @("experiments\marl_baseline_reference.py"),   # ~1 хв, евристики під конкуренцією
    @("experiments\train_marl.py"),                # ~20 хв, IPPO seed 42
    @("experiments\marl_stats.py"),                # секунди, тести значущості
    @("experiments\train_marl.py", "400", "7"),    # ~20 хв, перевірка стійкості (seed 7)
    @("experiments\marl_extensions.py"),           # ~15 хв, IDQN і незалежні бандити, 200 епізодів (п.1.9)
    @("experiments\scenarios.py"),                 # ~15 хв, сценарії і механізми СППР (п.3.1)
    @("experiments\walk_forward.py")               # ~15 хв, walk-forward (п.3.3)
)
foreach ($s in $steps) { Run-Step $s }

# Чутливість (п.3.6): 15 конфігурацій, 4 паралельні процеси по ~15 хв на конфігурацію
"`n=== чутливість, 4 процеси   [$(Get-Date -Format HH:mm:ss)]" | Out-File $log -Append -Encoding utf8
$groups = @(
    "default penalty_0 pdd_0 gamma_0.5",
    "penalty_5 penalty_10 lr_0.00015 entropy_0.0",
    "penalty_40 pdd_3 lr_0.0015 clip_0.1",
    "gamma_0.99 entropy_0.05 clip_0.3"
)
$procs = @()
for ($i = 0; $i -lt $groups.Count; $i++) {
    $out = Join-Path $root "results\sensitivity_log_$i.txt"
    $procs += Start-Process -FilePath $py -ArgumentList ("experiments\sensitivity.py " + $groups[$i]) `
        -RedirectStandardOutput $out -RedirectStandardError "$out.err" -NoNewWindow -PassThru
}
$procs | Wait-Process
Run-Step @("experiments\sensitivity.py", "summary")
Run-Step @("experiments\pareto.py")                # ~5 хв, Парето-фронт (п.3.7)
Run-Step @("experiments\benchmark_throughput.py")  # ~1 хв, пропускна здатність (п.4.7)

"`nГотово: $(Get-Date)" | Out-File $log -Append -Encoding utf8
